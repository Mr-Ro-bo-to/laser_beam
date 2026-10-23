"""
Check that labels drop the brackets when a beam carries no printable unit.

'' is dimensionless and None is missing metadata, both used to render as
'Intensity ()' and 'Intensity (None)'. A real unit and 'arb.u.' still get
their brackets, the latter because an unknown scale is worth showing.
"""
from pathlib import Path

import matplotlib.pyplot as plt

import laser_beam as lb
from laser_beam.visualize import label_with_units

# figures go next to this script, whatever the working directory is
FIG_DIR = Path(__file__).resolve().parent / 'Figures'
FIG_DIR.mkdir(exist_ok=True)

# the unit cases, with the label each one should produce
CASES = [
    ('W/cm²', 'Intensity (W/cm²)'),
    ('arb.u.', 'Intensity (arb.u.)'),
    ('', 'Intensity'),
    (None, 'Intensity'),
]

# --- the helper on its own ---
print("label_with_units:")
for units, expected in CASES:
    result = label_with_units('Intensity', units)
    status = 'ok' if result == expected else f"FAIL, expected {expected!r}"
    print(f"  units={units!r:9s} -> {result!r:22s} {status}")

# --- the same cases through plot_2D and plot_1D ---
print("\nplot_1D y label:")
fig, axes = plt.subplots(2, len(CASES), figsize=(4 * len(CASES), 7))

for column, (units, expected) in enumerate(CASES):

    # build a beam carrying this unit
    beam = lb.create_beam_xy(
        type='Gauss',
        func_params={'width_x': 20, 'width_y': 20},
        axis_unit='mm',
        label=f"units={units!r}",
        units=units,
    )

    # 2D map, the unit shows up on the colorbar
    lb.plot_2D(beam, ax=axes[0, column])

    # lineout, the unit shows up on the y axis
    lineout = lb.cross_section(beam, y=(-1, 1, 'mm'), label=f"units={units!r}")
    lb.plot_1D(lineout, ax=axes[1, column])

    # compare the label the plot ended up with against the expectation
    result = axes[1, column].get_ylabel()
    status = 'ok' if result == expected else f"FAIL, expected {expected!r}"
    print(f"  units={units!r:9s} -> {result!r:22s} {status}")

fig.suptitle("label_with_units: no brackets when there is no unit to print")
fig.tight_layout(rect=[0, 0, 1, 0.96])

# save figure
path = FIG_DIR / 'label_with_units.png'
fig.savefig(path, dpi=130)
print(f"\nsaved {path}")

plt.show()
