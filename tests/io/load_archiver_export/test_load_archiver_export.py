"""
Test load_archiver_export on two short CSS Data Browser exports (first lines of real files).

Author: Claude
Date: 23.10.2026
"""

from pathlib import Path

import laser_beam as lb

here = Path(__file__).parent

# one channel: channel=None takes it
one = lb.load_archiver_export(here / 'one_channel.txt', units='mJ', long_name='Energy')
print(one)

assert one.name == 'L1-PL5-PM107:VAL_RAW'
assert one.dims == ('t',)
assert one['t'].attrs['units'] == 's'
assert one.attrs['units'] == 'mJ'
assert one.attrs['long_name'] == 'Energy'
assert one.attrs['header']['Start Time'] == '2026-09-22 09:29:14.512'
assert 'timestamp' in one.coords
assert one['t'].values[0] < 0       # nearest sample before the window, from the day before

# two channels: channel=None must raise
try:
    lb.load_archiver_export(here / 'two_channels.txt')
    print('ERROR: two channels without channel= did not raise')
except ValueError as error:
    print(f'ok, raised: {error}')

# only full names are accepted, a short name must raise
try:
    lb.load_archiver_export(here / 'two_channels.txt', channel='pm91')
    print('ERROR: short name did not raise')
except ValueError as error:
    print(f'ok, raised: {error}')

# full name (case ignored) picks one channel, the '#N/A' row is dropped
pm91 = lb.load_archiver_export(here / 'two_channels.txt', channel='l1-mp-pm91:val_cal')
print(pm91)

assert pm91.name == 'L1-MP-PM91:VAL_CAL'
assert not pm91.isnull().any()
assert len(pm91) == 36              # 37 data rows, the first one is '#N/A' for PM91

pm107 = lb.load_archiver_export(here / 'two_channels.txt', channel='L1-PL5-PM107:VAL_RAW')
assert len(pm107) == 37

# unknown channel must raise
try:
    lb.load_archiver_export(here / 'two_channels.txt', channel='pm999')
    print('ERROR: unknown channel did not raise')
except ValueError as error:
    print(f'ok, raised: {error}')

print('all ok')
