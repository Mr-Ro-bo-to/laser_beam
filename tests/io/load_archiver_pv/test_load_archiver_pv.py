import matplotlib.pyplot as plt

import laser_beam as lb

# needs the ELI network: the archive proxies live on 10.78.0.64

# list what the archive has for pm91
channels = lb.find_archiver_channels('*pm91*')
print(channels)

# only full names are accepted, a short name must raise
for short_name in ['pm91', 'pm91:val_raw']:
    try:
        lb.load_archiver_pv(short_name, '2026-10-09 12:00', '2026-10-09 13:00')
        print(f"ERROR: short name '{short_name}' did not raise")
    except ValueError as error:
        print(f'ok, short name raised: {error}')

# raw samples, 1.5 hours (VAL_RAW is stored only on change), full name in lower case
raw = lb.load_archiver_pv(
    pv='l1-mp-pm91:val_raw',
    start='2026-10-09 13:00',
    stop='2026-10-09 14:30',
)
print(raw)

assert raw.name == 'L1-MP-PM91:VAL_RAW'
assert raw.dims == ('t',)
assert raw.attrs['units'] == 'V'
assert raw['t'].attrs['units'] == 's'
assert raw.indexes['t'].is_monotonic_increasing
assert 'timestamp' in raw.coords
# note: the first / last sample may lie outside the window (nearest stored values at the edges, t < 0 or t > 5400 s)

# units / long_name given: relabel only, the values stay the same
relabeled = lb.load_archiver_pv(
    pv='L1-MP-PM91:VAL_RAW',
    start='2026-10-09 13:00',
    stop='2026-10-09 14:30',
    units='mJ',
    long_name='Energy',
)
assert relabeled.attrs['units'] == 'mJ'
assert relabeled.attrs['long_name'] == 'Energy'
assert (relabeled.fillna(0) == raw.fillna(0)).all()

# decimated samples, one week
week = lb.load_archiver_pv(
    pv='L1-MP-PM91:VAL_RAW',
    start='2026-10-02',
    stop='2026-10-09',
    count=500,
)
print(week)

# plot
fig, axes = plt.subplots(2, 1, figsize=(8, 6))

# steps: an on-change PV keeps its value until the next sample
minutes = raw['t'].values / 60
axes[0].step(minutes, raw.values, where='post')
axes[0].set_xlim(0, 90)
axes[0].set_xlabel('Time (min)')
axes[0].set_title('raw, 1.5 hours')

hours = week['t'].values / 3600
axes[1].fill_between(hours, week['minimum'].values, week['maximum'].values, alpha=0.3, label='min / max')
axes[1].plot(hours, week.values, label='mean')
axes[1].set_xlabel('Time (h)')
axes[1].set_title('decimated, one week')
axes[1].legend()

plt.tight_layout()
plt.show()
