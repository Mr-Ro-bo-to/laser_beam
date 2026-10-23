# example: combine_beams — arithmetic between two beams, unit aware and grid checked.
# two figures, an aperture applied to a beam and a separable I(x,y) * I(t),
# plus a console section on unit algebra, grid reconciliation and the guards.
# needs PYTHONIOENCODING=utf-8 on windows for the unit strings.

from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import laser_beam as lb

# figures go next to this script, whatever the working directory is
FIG_DIR = Path(__file__).resolve().parent / 'Figures'
FIG_DIR.mkdir(exist_ok=True)


# =====================================================================
# 1. an aperture applied to a beam: the units have to survive
# =====================================================================

# gaussian beam carrying a real intensity
beam = lb.create_beam_xy(
    type='Gauss',
    func_params={
        'width_x': 12,
        'width_y': 12,
    },
    label='Input beam',
    name='Intensity',
    units='W/cm²',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)

# square aperture as a dimensionless transmission, 0 outside and 1 inside
aperture = lb.create_beam_xy(
    type='SuperGaussSquare',
    func_params={
        'width_x': 10,
        'width_y': 14,
        'order': 8,
    },
    label='Aperture',
    name='Transmission',
    units='',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)

# 'W/cm²' * '' -> 'W/cm²'. Plain xarray would drop the units attribute here,
# because the two operands disagree on it
beam_clipped = lb.combine_beams(beam, aperture,
    operation='*',
    label='Clipped beam',
    name='Intensity',
)

# --- figure 1 ---
fig_mask, axes_mask = plt.subplots(1, 3, figsize=(15, 4.2))

for ax, component in zip(axes_mask, [beam, aperture, beam_clipped]):
    lb.plot_2D(component,
        ax=ax,
        cmap='jet',
        title=component.attrs['label'],
    )

fig_mask.suptitle("combine_beams: I(x, y) · T(x, y) — 'W/cm²' × '' → 'W/cm²'")
fig_mask.tight_layout()

# save figure
path_mask = FIG_DIR / 'combine_beams_aperture.png'
fig_mask.savefig(path_mask, dpi=130)


# =====================================================================
# 2. the separable product: I(x, y) * I(t) -> I(x, y, t)
# =====================================================================

# temporal envelope as a dimensionless shape on its own dimension
envelope = lb.create_beam_1D(
    type='Gauss',
    func_params={'width': 120},
    label='Envelope',
    name='Intensity',
    units='',
    dim='t',
    axis_unit='fs',
    axis_pixelsize=2.0,
    axis_N=201,
)

# the two beams share no dimension, so the outer product has to be asked for:
# an accidental dimension naming mistake looks exactly the same from here
beam_xyt = lb.combine_beams(beam_clipped, envelope,
    operation='*',
    label='Pulsed beam',
    broadcast=True,
)

# on-axis slice through y, giving the I(x, t) map of the result
beam_xt = beam_xyt.sel(y=0, method='nearest')

# --- figure 2 ---
fig_sep, axes_sep = plt.subplots(1, 3, figsize=(15, 4.2))

lb.plot_2D(beam_clipped,
    ax=axes_sep[0],
    cmap='jet',
    title='I(x, y)   spatial',
)

lb.plot_1D(envelope,
    ax=axes_sep[1],
    title='I(t)   temporal',
    legend_show=False,
)

# aspect_match compares the two axis units, and 'mm' against 'fs' is not a ratio
lb.plot_2D(beam_xt,
    ax=axes_sep[2],
    cmap='jet',
    aspect_match=False,
    title='I(x, t)   at y = 0',
)

fig_sep.suptitle(f"combine_beams(broadcast=True): {dict(beam_clipped.sizes)} × "
                 f"{dict(envelope.sizes)} → {dict(beam_xyt.sizes)}")
fig_sep.tight_layout()

# save figure
path_sep = FIG_DIR / 'combine_beams_separable.png'
fig_sep.savefig(path_sep, dpi=130)


# =====================================================================
# 3. what combine_beams resolves that plain xarray does not
# =====================================================================

# build a flat 1D beam, so the cases below stay short
def line(value, units, coord_units='mm', coord=None, name='Intensity', dim='x'):
    coord = np.linspace(-1, 1, 401) if coord is None else coord

    da = xr.DataArray(
        np.full(coord.size, float(value)),
        dims=[dim],
        coords={dim: coord},
        name=name,
        attrs={'units': units},
    )
    da.coords[dim].attrs['units'] = coord_units

    return da


print("\n--- unit algebra: xarray drops a disagreeing attribute, combine_units resolves it ---")
for units_1, operation, units_2 in [
    ('W',      '*', '1/cm²'),
    ('W/cm²',  '*', ''),
    ('W/cm²',  '*', 'cm²'),
    ('W/cm²',  '+', 'kW/cm²'),
    ('V/m',    '/', 'V/m'),
]:
    out = lb.combine_beams(line(2.0, units_1), line(4.0, units_2), operation)
    plain = (line(2.0, units_1) * line(4.0, units_2)).attrs.get('units')
    print(f"  {units_1:8s} {operation} {units_2:8s} -> {out.attrs['units']!r:12s} "
          f"name {str(out.name):10s} (plain xarray: {plain!r})")

print("\n--- grid reconciliation: the same grid written in other units ---")
x_mm = np.linspace(-1, 1, 401)
for units_2, factor in [('m', 1e-3), ('cm', 0.1), ('um', 1e3), ('inch', 1 / 25.4)]:
    out = lb.combine_beams(
        line(1.0, 'W/cm²', 'mm', x_mm),
        line(1.0, '', units_2, x_mm * factor),
        '*',
    )
    print(f"  mm × {units_2:5s} -> {out.sizes['x']:3d}/401 points kept, "
          f"coordinate in {out.coords['x'].attrs['units']!r}")

print("\n--- the two guards ---")
for description, call in [
    ('grid does not match',
     lambda: lb.combine_beams(line(1.0, '', 'mm', x_mm), line(1.0, '', 'mm', x_mm + 0.5), '*')),
    ('no shared dimension',
     lambda: lb.combine_beams(line(1.0, '', 'mm'), line(1.0, '', 'fs', dim='t'), '*')),
]:
    try:
        call()
        print(f"  {description:22s} -> NO ERROR")
    except ValueError as error:
        print(f"  {description:22s} -> {str(error)[:96]}")

print(f"\nsaved {path_mask}")
print(f"saved {path_sep}")

plt.show()
