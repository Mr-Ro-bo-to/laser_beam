"""
Load Ophir log files as DataArrays:
    load_ophir_meter_log      power / energy meter (StarLab compatible .txt, e.g. from Centauri)
    load_ophir_profiler_log   beam profiler (BeamGage results .csv)

Author: Claude
Date: 23.10.2026
Modified: Claude, 30.10.2026 (added load_ophir_profiler_log, renamed load_ophir_log -> load_ophir_meter_log)
"""

from pathlib import Path

import pandas as pd
import xarray as xr

__all__ = ['load_ophir_meter_log', 'load_ophir_profiler_log']


# BeamGage: last word of a column header -> units, extend when new columns show up
PROFILER_UNITS = {
    'μm': 'μm',
    'mm': 'mm',
    'cnts': 'a.u.',
}


# load one channel of an Ophir StarLab log file as a time series DataArray
def load_ophir_meter_log(
    file,
    channel: str = 'A',
    absolute_time: bool = False,
    title: str = None,
    label: str = None,
) -> xr.DataArray:
    """
    Load one channel of an Ophir power / energy meter log file (StarLab compatible .txt).

    Author: Claude
    Date: 23.10.2026
    Modified: Claude, 30.10.2026 (renamed from load_ophir_log)

    Parameters
    ----------
    file : str or Path
        Path to the log file.

    channel : str, default='A'
        Channel letter, as in the column 'Channel A'.

    absolute_time : bool, default=False
        False: 't' in seconds, starting at 0 with the first pulse.
        True: 't' as datetimes, starting at 'First Pulse Arrived' (local time of the meter).

    title : str, default=None
        Title of the measurement (attrs['title'], used as plot title).
        None uses the file name without extension.

    label : str, default=None
        Name of this trace, used for the legend, ex. 'SHG'.
        None uses the sensor name.

    Returns
    -------
    da : xr.DataArray
        1D along dim 't', 'units' from the header (e.g. 'W').
        The header (sensor, settings, statistics, first pulse) is in attrs.

    Examples
    --------
    da = load_ophir_meter_log('2026_10_22_PLST7 MP Power long duration.txt')

    da = load_ophir_meter_log(
        file='measurement.txt',
        channel='A',
        absolute_time=True,
        title='MP long duration',
    )
    """
    file = Path(file)
    channel_name = f'Channel {channel}'

    # read the header
    with open(file, 'r', encoding='latin-1') as f:
        lines = f.readlines()
    header, channels, data_start = _read_header(lines)

    if channel_name not in channels:
        raise ValueError(f"'{channel_name}' not found in {file.name}, available: {list(channels)}")
    channel_header = channels[channel_name]

    # read the data block (tab separated, a trailing tab adds an empty column)
    table = pd.read_csv(file, sep='\t', skiprows=data_start, encoding='latin-1')
    table.columns = table.columns.str.strip()

    seconds = pd.to_numeric(table['Timestamp'], errors='coerce').values
    values = pd.to_numeric(table[channel_name], errors='coerce').values    # text like 'Over' becomes NaN

    # start time, e.g. 'First Pulse Arrived : 22/10/2026 at 08:37:05.461432'
    first_pulse = pd.to_datetime(header['First Pulse Arrived'], format='%d/%m/%Y at %H:%M:%S.%f')

    # time axis: seconds from 0, or absolute datetimes
    if absolute_time:
        t = (first_pulse + pd.to_timedelta(seconds, unit='s')).values
        t_attrs = {'long_name': 'Time'}
    else:
        t = seconds
        t_attrs = {'long_name': 'Time', 'units': 's'}

    # title defaults to the file name
    if title is None:
        title = file.stem

    # names from the channel header
    sensor_name = channel_header['details'].get('Name', channel_name)
    measuring = channel_header['settings'].get('Measuring', 'Power')

    if label is None:
        label = sensor_name

    # build the DataArray
    da = xr.DataArray(
        values,
        dims=['t'],
        coords={'t': ('t', t, t_attrs)},
        name=sensor_name,
        attrs={
            'units': channel_header['details'].get('Units', ''),
            'long_name': measuring,
            'label': label,
            'title': title,
            'sensor': channel_header['sensor'],
            'first_pulse': str(first_pulse),
            'settings': channel_header['settings'],
            'statistics': channel_header['statistics'],
            'logged': header.get('Logged', ''),
            'notes': header.get('Notes', ''),
            'source': str(file),
        },
    )

    return da


# read a BeamGage results log into one DataArray per column
def load_ophir_profiler_log(
    file,
    absolute_time: bool = False,
    title: str = None,
) -> dict:
    """
    Load an Ophir beam profiler log file (BeamGage results .csv).

    Author: Claude
    Date: 26.10.2026
    Modified: Claude, 30.10.2026 (moved from local script into laser_beam)
    Modified: Claude, 27.11.2026 (skip the BeamGage statistics block at the end of the file)

    Parameters
    ----------
    file : str or Path
        Path to the .csv file.

    absolute_time : bool, default=False
        False: 't' in seconds, starting at 0 with the first frame.
        True: 't' as datetimes (local time of the PC).

    title : str, default=None
        Title of the measurement (attrs['title'], used as plot title).
        None sets no title.

    Returns
    -------
    data_arrays : dict
        name -> xr.DataArray along dim 't', one entry per column,
        e.g. 'Total', 'Centroid_X', 'D4σX'. Same layout as load_excel.

    Examples
    --------
    data = load_ophir_profiler_log('2026_09_25_PLST7 MP SHG far field 9mJ M2 setup_0001.results.csv')

    data = load_ophir_profiler_log(
        file='measurement.results.csv',
        absolute_time=True,
        title='SHG far field',
    )
    """
    file = Path(file)

    # utf-8-sig drops the BOM in front of 'Date'
    table = pd.read_csv(file, encoding='utf-8-sig')

    # BeamGage can append a statistics block (Name, Mean, StdDev) below the frames,
    # keep only the frame rows, statistics are recalculated from the data if needed
    table = table[table['Date'].str.match(r'\d{2}\.\d{2}\.\d{4}$', na=False)]

    # time axis, date is month first, e.g. '09.25.2026' '15:13:34.846'
    time = pd.to_datetime(table['Date'] + ' ' + table['Time'], format='%m.%d.%Y %H:%M:%S.%f')

    if absolute_time:
        t = time.values
        t_attrs = {'long_name': 'Time'}
    else:
        t = (time - time.iloc[0]).dt.total_seconds().values
        t_attrs = {'long_name': 'Time', 'units': 's'}

    # one DataArray per remaining column
    data_arrays = {}
    for column in table.columns.drop(['Date', 'Time']):
        long_name, units = _split_unit(column)
        name = long_name.replace(' ', '_')

        attrs = {'units': units, 'long_name': long_name, 'source': str(file)}
        if title is not None:
            attrs['title'] = title

        data_arrays[name] = xr.DataArray(
            table[column].astype(float).values,
            dims=['t'],
            coords={'t': ('t', t, t_attrs)},
            name=name,
            attrs=attrs,
        )

    return data_arrays


# --- internal helpers ---

# read the ';key:value' header of a StarLab log file
def _read_header(lines: list) -> tuple:
    """
    Read the header block (lines starting with ';' or '!') of a StarLab log file.

    Author: Claude
    Date: 23.10.2026

    Parameters
    ----------
    lines : list of str
        All lines of the file.

    Returns
    -------
    header : dict
        General entries, e.g. {'Logged': ..., 'Notes': ..., 'First Pulse Arrived': ...}.

    channels : dict
        One dict per channel, keyed 'Channel A', 'Channel B', ..., each with
        'sensor' (str) and the dicts 'details', 'settings', 'statistics'.
        Values are kept as text, e.g. statistics {'Average': '424.4W', ...}.

    data_start : int
        Index of the line with the column names ('Timestamp  Channel A ...').
    """
    header = {}
    channels = {}
    target = header         # dict the next entries go into
    channel = None          # dict of the current channel block
    data_start = None

    for index, line in enumerate(lines):
        line = line.strip()

        # skip empty lines and warnings
        if line == '' or line.startswith('!'):
            continue

        # the column names line ends the header
        if not line.startswith(';'):
            data_start = index
            break

        text = line[1:]

        # ';--------------------' ends the channel blocks
        if text.startswith('---'):
            target = header
            continue

        # split ';key:value' at the first ':'
        if ':' not in text:
            continue
        key, value = text.split(':', 1)
        key = key.strip()
        value = value.strip()

        # ';Channel A:...' starts or switches a channel block
        if key.startswith('Channel'):
            if key not in channels:
                channels[key] = {'sensor': '', 'details': {}, 'settings': {}, 'statistics': {}}
            channel = channels[key]

            if value == 'Details':
                target = channel['details']
            elif value == 'Statistics':
                target = channel['statistics']
            else:
                channel['sensor'] = value       # ';Channel A:Centauri Thermopile ...'
            continue

        # ';Settings:Range:AUTO' -> settings {'Range': 'AUTO'}
        if key == 'Settings' and channel is not None and ':' in value:
            setting, setting_value = value.split(':', 1)
            channel['settings'][setting.strip()] = setting_value.strip()
            continue

        target[key] = value

    if data_start is None:
        raise ValueError('No data block found in the file.')

    return header, channels, data_start


# split a BeamGage column header into name and units
def _split_unit(column: str) -> tuple:
    """
    Split a BeamGage column header into name and units.

    Author: Claude
    Date: 26.10.2026

    Parameters
    ----------
    column : str
        Column header, e.g. 'Centroid X μm'.

    Returns
    -------
    name : str
        Header without units, e.g. 'Centroid X'.

    units : str
        Units from PROFILER_UNITS, e.g. 'μm'. 'a.u.' if the header has no known units.

    Examples
    --------
    _split_unit('Centroid X μm')    # ('Centroid X', 'μm')
    _split_unit('Total cnts')       # ('Total', 'a.u.')
    """
    name, _, last = column.strip().rpartition(' ')

    if last in PROFILER_UNITS:
        return name, PROFILER_UNITS[last]

    return column.strip(), 'a.u.'
