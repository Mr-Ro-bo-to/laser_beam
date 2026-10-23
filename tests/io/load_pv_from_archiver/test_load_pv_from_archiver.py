import matplotlib.pyplot as plt
import pandas as pd

import laser_beam as lb

# needs the ELI network: the archive proxies live on 10.78.0.64

# list what the archive has for pm91
channels = lb.find_archiver_channels('*pm91*')
print(channels)

# a short name that matches several channels must raise
try:
    lb.load_pv_from_archiver('pm91', '2026-10-09 12:00', '2026-10-09 13:00')
    print('ERROR: ambiguous name did not raise')
except ValueError as error:
    print(f'ok, ambiguous name raised: {error}')

# raw samples, 1.5 hours (VAL_RAW is stored only on change)
raw = lb.load_pv_from_archiver(
    pv='pm91:val_raw',
    start='2026-10-09 13:00',
    stop='2026-10-09 14:30',
)
print(raw)

assert raw.name == 'L1-MP-PM91:VAL_RAW'
assert raw.dims == ('time',)
assert raw.attrs['units'] == 'V'
assert raw.indexes['time'].is_monotonic_increasing
# note: the first / last sample may lie outside the window (nearest stored values at the edges)

# decimated samples, one week
week = lb.load_pv_from_archiver(
    pv='L1-MP-PM91:VAL_RAW',
    start='2026-10-02',
    stop='2026-10-09',
    count=500,
)
print(week)

# plot
fig, axes = plt.subplots(2, 1, figsize=(8, 6))

# steps: an on-change PV keeps its value until the next sample
raw.plot(ax=axes[0], drawstyle='steps-post')
axes[0].set_xlim(pd.Timestamp('2026-10-09 13:00'), pd.Timestamp('2026-10-09 14:30'))
axes[0].set_title('raw, 1.5 hours')

axes[1].fill_between(week['time'].values, week['minimum'].values, week['maximum'].values, alpha=0.3, label='min / max')
week.plot(ax=axes[1], label='mean')
axes[1].set_title('decimated, one week')
axes[1].legend()

plt.tight_layout()
plt.show()
