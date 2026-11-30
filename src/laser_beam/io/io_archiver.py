"""
Load archived PV time series: live from the Phoebus JSON archive proxies (Cassandra PV
Archiver), or from a CSS Data Browser export (txt).
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ['ARCHIVER_PROXIES', 'find_archiver_channels', 'load_archiver_pv', 'load_archiver_export']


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
def load_archiver_pv(
    pv: str,
    start,
    stop,
    proxy: str = 'l1',
    count: int = None,
    units: str = None,
    long_name: str = None,
    label: str = None,
) -> xr.DataArray:
    """
    Load an archived scalar PV between two times.

    Author: Claude
    Date: 23.10.2026 (renamed from load_pv_from_archiver, 't' in seconds)

    Parameters
    ----------
    pv : str
        Full channel name, ex. 'L1-MP-PM91:VAL_CAL' (case ignored).
        Look names up with find_archiver_channels('*pm91*').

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

    units : str, default=None
        None takes the units from the archive. A string replaces them (relabel
        only, the values are not converted), ex. 'mJ' for a raw channel.

    long_name : str, default=None
        Physical quantity, used for the y axis label, ex. 'Energy'.
        None uses the channel name.

    label : str, default=None
        Name of this trace, used for the legend (and as plot title if none
        is given), ex. 'SHG'. None uses the channel name.

    Returns
    -------
    data : xr.DataArray
        1D array along dim 't' in seconds, 0 at start. The coordinate
        'timestamp' along 't' holds the local clock time (timezone naive).
        The first sample can lie before start (negative t) and the last one
        after stop: the archive adds the nearest stored sample on each side of
        the window, so the value at the window edges is known. PVs that are
        archived only on change can therefore return samples far outside the window.

    Examples
    --------
    data = load_archiver_pv('L1-MP-PM91:VAL_RAW', '2026-10-09 08:00', '2026-10-09 12:00')

    data = load_archiver_pv(
        pv='L1-MP-PM91:VAL_CAL',
        start='2026-10-01',
        stop='2026-10-09',
        count=1000,
        long_name='Energy',
    )
    """
    # ask for exactly this name, the server ignores case and returns the name as archived
    matches = find_archiver_channels(pv, proxy=proxy)
    if len(matches) != 1:
        raise ValueError(f"No archived channel named '{pv}' on proxy '{proxy}'. "
                         f"Look names up with lb.find_archiver_channels('*{pv}*').")
    channel = matches[0]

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

    # seconds since start, the numeric axis for crop / plot / fit
    start_time = pd.to_datetime(start_ns, unit='ns', utc=True).tz_convert(LOCAL_TIMEZONE).tz_localize(None)
    seconds = (times - start_time).total_seconds().to_numpy()

    # units: the archive's, unless given (relabel only, no conversion)
    if units is None:
        units = samples[0].get('metaData', {}).get('units', '')    # same in every sample, take the first

    if long_name is None:
        long_name = channel

    if label is None:
        label = channel

    # build the DataArray
    data = xr.DataArray(
        np.array(values),
        dims=['t'],
        coords={
            't': ('t', seconds, {'units': 's', 'long_name': 'Time'}),
            'timestamp': ('t', times.values, {'long_name': 'Time', 'timezone': LOCAL_TIMEZONE}),
        },
        name=channel,
        attrs={
            'units': units,
            'long_name': long_name,
            'label': label,
            'proxy': proxy,
            'source': base_url,
        },
    )

    # decimated samples also carry the min / max of each bin
    if count is not None:
        data = data.assign_coords(
            minimum=('t', np.array(minimums), {'units': units}),
            maximum=('t', np.array(maximums), {'units': units}),
        )

    return data


# load one channel of a CSS Data Browser export as a time series DataArray
def load_archiver_export(
    file,
    channel: str = None,
    units: str = None,
    long_name: str = None,
    label: str = None,
) -> xr.DataArray:
    """
    Load one channel of a CSS Data Browser export (TAB-delimited txt).

    Same output as load_archiver_pv. The exporter writes a '#'-commented header
    (creation note, time span, archived channels), one column header line
    '# Time <tab> <channel> Value ...', then one row per sample. With several
    channels the rows are merged onto one time axis, and a channel without a
    value yet is written as '#N/A'.

    Author: Claude
    Date: 23.10.2026 (from load_archiver_to_dataset in scripts/2026_09_SHG_heating)

    Parameters
    ----------
    file : str or Path
        Path to the exported file, any or no extension.

    channel : str, default=None
        Full channel name, ex. 'L1-PL5-PM107:VAL_RAW' (case ignored).
        None takes the only channel of the file.

    units : str, default=None
        The export has no units. None leaves them empty, ex. 'mJ'.

    long_name : str, default=None
        Physical quantity, used for the y axis label, ex. 'Energy'.
        None uses the channel name.

    label : str, default=None
        Name of this trace, used for the legend (and as plot title if none
        is given), ex. 'SHG'. None uses the channel name.

    Returns
    -------
    data : xr.DataArray
        1D array along dim 't' in seconds, 0 at the header's 'Start Time'.
        The coordinate 'timestamp' along 't' holds the clock time. '#N/A' rows
        are dropped. As with load_archiver_pv, the first / last sample can lie
        far outside the window (nearest stored sample at each edge).

    Examples
    --------
    data = load_archiver_export('Data/2026_09_22_PLST7_MP SHG long term energy')

    data = load_archiver_export(
        file='Data/2026_09_09_PLST7_MP SHG long term energy',
        channel='L1-PL5-PM107:VAL_RAW',
        units='mJ',
        long_name='Energy',
    )
    """
    file = Path(file)

    # read the header
    lines = file.read_text(encoding='utf-8', errors='replace').splitlines()
    header, channels, columns, data_start = _read_export_header(lines)

    # pick exactly one channel: the only one, or the full name (case ignored)
    if channel is None:
        if len(channels) != 1:
            raise ValueError(f"{file.name} has several channels, please pick one: {channels}")
        channel = channels[0]
    else:
        found = None
        for name in channels:
            if name.lower() == channel.lower():
                found = name
        if found is None:
            raise ValueError(f"No channel named '{channel}' in {file.name}, available: {channels}")
        channel = found

    # the exporter appends ' Value' to every channel name in the column header
    column = f'{channel} Value'
    if column not in columns:
        raise ValueError(f"Column '{column}' not found in {file.name}, available: {columns[1:]}")

    # read the data block, '#N/A' marks a channel without a value yet
    table = pd.read_csv(
        file,
        sep='\t',
        skiprows=data_start,
        names=columns,
        usecols=[columns[0], column],
        na_values=['#N/A'],
        encoding='utf-8',
        encoding_errors='replace',
    )

    # drop the '#N/A' rows, sort, remove duplicate times
    table = table.dropna(subset=[column])
    table = table.sort_values(columns[0]).drop_duplicates(subset=columns[0])

    times = pd.to_datetime(table[columns[0]])
    values = table[column].to_numpy(dtype=float)

    # seconds since the export's start time, the numeric axis for crop / plot / fit
    start_time = pd.to_datetime(header['Start Time'])
    seconds = (times - start_time).dt.total_seconds().to_numpy()

    if units is None:
        units = ''

    if long_name is None:
        long_name = channel

    if label is None:
        label = channel

    # build the DataArray
    data = xr.DataArray(
        values,
        dims=['t'],
        coords={
            't': ('t', seconds, {'units': 's', 'long_name': 'Time'}),
            'timestamp': ('t', times.to_numpy(), {'long_name': 'Time'}),
        },
        name=channel,
        attrs={
            'units': units,
            'long_name': long_name,
            'label': label,
            'header': header,
            'source': str(file),
        },
    )

    return data


# --- internal helpers ---

# key-value entries kept from the export header, '# Key : Value'
EXPORT_HEADER_KEYS = ('Start Time', 'End Time', 'Source', 'Format')


# read the '#' header of a CSS Data Browser export
def _read_export_header(lines: list) -> tuple:
    """
    Read the '#'-commented header of a CSS Data Browser export.

    Author: Claude
    Date: 23.10.2026

    Parameters
    ----------
    lines : list of str
        All lines of the file.

    Returns
    -------
    header : dict
        Entries of EXPORT_HEADER_KEYS plus 'Created by', values as text,
        ex. {'Start Time': '2026-09-22 09:29:14.512', ...}.

    channels : list of str
        Archived channel names, ex. ['L1-PL5-PM107:VAL_RAW'].

    columns : list of str
        Column names, ex. ['Time', 'L1-PL5-PM107:VAL_RAW Value'].

    data_start : int
        Index of the first data line.
    """
    header = {}
    channels = []
    columns = None
    data_start = None

    for index, line in enumerate(lines):
        text = line.strip()

        # skip empty lines
        if text == '':
            continue

        # the first line that is not a comment starts the data
        if not text.startswith('#'):
            data_start = index
            break

        text = text.lstrip('#').strip()

        # column header, ex. 'Time <tab> L1-PL5-PM107:VAL_RAW Value'
        if text.startswith('Time') and '\t' in text:
            columns = []
            for name in text.split('\t'):
                columns.append(name.strip())
            continue

        # archived channel, ex. 'Channel: L1-PL5-PM107:VAL_RAW'
        if text.startswith('Channel:'):
            channels.append(text.split(':', 1)[1].strip())
            continue

        # 'Created by CSS Data Browser Version ...' has no ':'
        if text.startswith('Created by'):
            header['Created by'] = text[len('Created by'):].strip()
            continue

        # 'Start Time : 2026-09-22 09:29:14.512', the value itself contains ':'
        if ':' in text:
            key, value = text.split(':', 1)
            key = key.strip()
            if key in EXPORT_HEADER_KEYS:
                header[key] = value.strip()

    if columns is None or data_start is None:
        raise ValueError('No column header / data rows found, not a CSS Data Browser export?')

    return header, channels, columns, data_start


if __name__ == '__main__':

    import matplotlib.pyplot as plt

    print(find_archiver_channels('*pm91*'))

    data = load_archiver_pv('L1-MP-PM91:VAL_RAW', '2026-10-09 12:00', '2026-10-09 13:00')
    print(data)

    data.plot()
    plt.show()
