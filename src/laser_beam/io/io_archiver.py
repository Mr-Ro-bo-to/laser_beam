"""Load archived PV time series from the Phoebus JSON archive proxies (Cassandra PV Archiver)."""

import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ['ARCHIVER_PROXIES', 'find_archiver_channels', 'load_pv_from_archiver']


# archive proxies, same as org.csstudio.trends.databrowser3/urls in the Phoebus settings
ARCHIVER_PROXIES = {
    'l1': 'http://10.78.0.64:8080/l1proxy/archive-access/api/1.0',
    'l2': 'http://10.78.0.64:8080/l2proxy/archive-access/api/1.0',
    'fct': 'http://10.78.0.64:8080/fctproxy/archive-access/api/1.0',
}

ARCHIVE_KEY = 1                     # each proxy serves one archive: key 1, "Cassandra"
LOCAL_TIMEZONE = 'Europe/Prague'    # naive start/stop times are read as this zone


# download a url and decode the json answer
def _get_json(url: str, timeout: float = 30.0):
    """
    Send a GET request and return the decoded JSON answer.

    Parameters
    ----------
    url : str
        Full request url, query string included.

    timeout : float, default=30.0
        Seconds to wait for the server before giving up.

    Returns
    -------
    answer : list or dict
        The decoded JSON answer.
    """
    with urllib.request.urlopen(url, timeout=timeout) as response:
        text = response.read().decode('utf-8')

    answer = json.loads(text)

    return answer


# convert a user time to nanoseconds since 1970 (UTC), as the archiver expects
def _to_epoch_ns(time) -> int:
    """
    Convert a time to integer nanoseconds since the Unix epoch (UTC).

    Parameters
    ----------
    time : str, datetime or pd.Timestamp
        E.g. '2026-10-09 13:30'. A time without timezone is read as LOCAL_TIMEZONE.

    Returns
    -------
    epoch_ns : int
        Nanoseconds since 1970-01-01 00:00 UTC.
    """
    timestamp = pd.Timestamp(time)

    # attach the local timezone to naive times
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(LOCAL_TIMEZONE)

    epoch_ns = int(timestamp.value)

    return epoch_ns


# list the archived channel names that match a pattern
def find_archiver_channels(pattern: str, proxy: str = 'l1') -> list:
    """
    Search the archive for channel (PV) names.

    The search is case-insensitive and supports the wildcards '*' and '?'.

    Parameters
    ----------
    pattern : str
        Glob pattern, e.g. '*PM91*'.

    proxy : str, default='l1'
        Key into ARCHIVER_PROXIES: 'l1', 'l2' or 'fct'.

    Returns
    -------
    channels : list of str
        Matching channel names, e.g. ['L1-MP-PM91:VAL_CAL', 'L1-MP-PM91:VAL_RAW'].

    Examples
    --------
    find_archiver_channels('*pm91*')
    """
    base_url = ARCHIVER_PROXIES[proxy]
    pattern_quoted = urllib.parse.quote(pattern, safe='')
    url = f'{base_url}/archive/{ARCHIVE_KEY}/channels-by-pattern/{pattern_quoted}'

    channels = _get_json(url)

    return channels


# load one PV between start and stop as a time series DataArray
def load_pv_from_archiver(
    pv: str,
    start,
    stop,
    proxy: str = 'l1',
    count: int = None,
) -> xr.DataArray:
    """
    Load an archived scalar PV between two times.

    Parameters
    ----------
    pv : str
        Full channel name ('L1-MP-PM91:VAL_CAL') or a short name ('pm91').

    start : str, datetime or pd.Timestamp
        Begin of the time window, e.g. '2026-10-09 08:00' (local time if no timezone).

    stop : str, datetime or pd.Timestamp
        End of the time window.

    proxy : str, default='l1'
        Key into ARCHIVER_PROXIES: 'l1', 'l2' or 'fct'.

    count : int, default=None
        None returns every raw sample. A number asks the server for about that
        many decimated samples (mean value plus 'minimum'/'maximum' coords),
        which is much faster for long time windows.

    Returns
    -------
    data : xr.DataArray
        1D array along dim 'time' (local time, timezone naive), with 'units' from the archive.
        The first sample can lie before start and the last one after stop: the
        archive adds the nearest stored sample on each side of the window, so the
        value at the window edges is known. PVs that are archived only on change
        can therefore return samples far outside the window.

    Examples
    --------
    data = load_pv_from_archiver('pm91', '2026-10-09 08:00', '2026-10-09 12:00')

    data = load_pv_from_archiver(
        pv='L1-MP-PM91:VAL_CAL',
        start='2026-10-01',
        stop='2026-10-09',
        count=1000,
    )
    """
    # find the archived channels the user might mean
    matches = find_archiver_channels(f'*{pv}*', proxy=proxy)
    if len(matches) == 0:
        raise ValueError(f"No archived channel matches '{pv}' on proxy '{proxy}'.")

    # pick exactly one channel out of the matches
    channel = None

    # a full name wins (the search ignores case, so compare without case)
    for match in matches:
        if match.lower() == pv.lower():
            channel = match

    # otherwise accept a short name only if it is unambiguous
    if channel is None:
        if len(matches) == 1:
            channel = matches[0]
        else:
            raise ValueError(f"'{pv}' matches several channels, please be more specific: {matches}")

    # build the sample request
    start_ns = _to_epoch_ns(start)
    stop_ns = _to_epoch_ns(stop)
    if stop_ns <= start_ns:
        raise ValueError(f'stop ({stop}) must be later than start ({start}).')

    base_url = ARCHIVER_PROXIES[proxy]
    channel_quoted = urllib.parse.quote(channel, safe='')
    url = f'{base_url}/archive/{ARCHIVE_KEY}/samples/{channel_quoted}?start={start_ns}&end={stop_ns}'
    if count is not None:
        url = url + f'&count={int(count)}'

    # download
    samples = _get_json(url, timeout=120.0)
    if len(samples) == 0:
        raise ValueError(f"'{channel}' has no samples between {start} and {stop}.")

    # unpack the samples into plain lists
    times_ns = []
    values = []
    minimums = []
    maximums = []
    for sample in samples:
        # samples without a value (e.g. IOC disconnected) become NaN
        if not sample['severity']['hasValue']:
            times_ns.append(sample['time'])
            values.append(np.nan)
            minimums.append(np.nan)
            maximums.append(np.nan)
            continue

        if len(sample['value']) != 1:
            raise ValueError(f"'{channel}' is an array PV ({len(sample['value'])} elements); only scalar PVs are supported.")

        times_ns.append(sample['time'])
        values.append(float(sample['value'][0]))
        minimums.append(float(sample.get('minimum', np.nan)))   # only present in decimated samples
        maximums.append(float(sample.get('maximum', np.nan)))

    # convert epoch ns to local, timezone-naive datetimes (plot friendly)
    times = pd.to_datetime(times_ns, unit='ns', utc=True)
    times = times.tz_convert(LOCAL_TIMEZONE).tz_localize(None)

    # units are in the metadata of every sample, take them from the first one
    units = samples[0].get('metaData', {}).get('units', '')

    # build the DataArray
    data = xr.DataArray(
        np.array(values),
        dims=['time'],
        coords={'time': ('time', times.values, {'long_name': 'Time', 'timezone': LOCAL_TIMEZONE})},
        name=channel,
        attrs={
            'units': units,
            'long_name': channel,
            'label': channel,
            'proxy': proxy,
            'source': base_url,
        },
    )

    # decimated samples also carry the min / max of each bin
    if count is not None:
        data = data.assign_coords(
            minimum=('time', np.array(minimums), {'units': units}),
            maximum=('time', np.array(maximums), {'units': units}),
        )

    return data


if __name__ == '__main__':

    import matplotlib.pyplot as plt

    print(find_archiver_channels('*pm91*'))

    data = load_pv_from_archiver('pm91', '2026-10-09 12:00', '2026-10-09 13:00')
    print(data)

    data.plot()
    plt.show()
