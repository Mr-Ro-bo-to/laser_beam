# test M2 fitting
# mirrors scripts/2026_M2/2026_M2.py, but on a single sheet that sits next to
# this script, so the test runs without the Cases folder structure

import laser_beam as lb

from pathlib import Path
import matplotlib.pyplot as plt


# --- paths (relative to this script, so CWD doesn't matter) ---
here = Path(__file__).parent

# --- the measurement ---
# PLST7 M2 @ 430mJ, second run, before DFM incident
# exclude: bad frames to leave out of the fit, per axis, as {axis: [position, ...]}.
# Done here and not in the xlsx so the raw measurement stays as measured, and so a
# bad point on one axis doesn't throw away the good point on the other at the same z.
file = '2026_09_10_PLST7 M2 430mJ.xlsx'
wavelength = 1030  # in nm
exclude = {'X': [105], 'Y': [105]}  # both jump up against their neighbours at 103 and 109

# load the sheet to one DataArray per value column, keyed by its 'name_unique'.
# Each one carries the axis it is measured against plus the meta data of the
# sheet: labels, units, title, ...
das = lb.load_excel(here / file)


# --- processing data ---

# waist -> radius (assume column names are 'X' and 'Y')
x = das['X'] / 2
y = das['Y'] / 2

# the sheet measures the waist, half of it is the radius
x.attrs['long_name'] = 'Radius'
y.attrs['long_name'] = 'Radius'

# load_excel hands the rows over in sheet order, sort them along the axis
x = x.sortby(x.dims[0])
y = y.sortby(y.dims[0])


# drop measurements at the given coordinate values
def drop_points(da, positions):
    """
    Drop measurements at the given coordinate values.

    Attributes and units survive, so the result still plots and fits like the
    full DataArray.

    Parameters
    ----------
    da : xarray.DataArray
        One measured axis, with a single coordinate along its one dimension.

    positions : list or None
        Coordinate values to remove. None or empty leaves the data untouched.

    Returns
    -------
    da : xarray.DataArray
        The measurement without the listed points.

    Examples
    --------
    x = drop_points(x, [105])
    """
    # nothing listed for this axis, hand the data straight back
    if not positions:
        return da

    # build a mask that is False wherever the coordinate is on the exclude list
    coord = list(da.coords)[0]
    keep = ~da[coord].isin(positions)

    # warn if a listed position isn't in the data, usually a typo in exclude
    dropped = int((~keep).sum())
    if dropped != len(positions):
        print(f"Warning: not all excluded positions {positions} found in '{da.name}'")

    print(f"excluding from {da.name}: {positions}")

    return da.where(keep, drop=True)


x = drop_points(x, exclude.get('X'))
y = drop_points(y, exclude.get('Y'))


# --- fitting ---
x_fit = lb.fit_m2(x, wavelength=wavelength * 1e-9)
y_fit = lb.fit_m2(y, wavelength=wavelength * 1e-9)


# --- print results ---
lb.print_m2_result(x_fit)
lb.print_m2_result(y_fit)


# --- plotting ---
# the header block of the sheet reaches every column, so any of them has the title
titel = x.attrs.get('title', Path(file).stem)

fig, ax = plt.subplots(1)

# plot_1D takes one DataArray + one style dict, so loop over the pairs onto the same ax.
# STYLE_M2_FIT is the 4 matching styles in the order [x, y, x_fit, y_fit].
for da, style in zip([x, y, x_fit, y_fit], lb.STYLE_M2_FIT):
    lb.plot_1D(da,
        ax=ax,
        plot_style=style,
        title=titel,
        overlays_label_show=False,
        legend_kwargs={'loc': 'upper center', 'ncol': 2},
        )

plt.tight_layout()

# --- save figure ---
# next to the sheet it was made from, named after it
out = here / f'{Path(file).stem}_M2.png'
fig.savefig(out, dpi=300)
print(f'\nfigure saved to: {out}')

plt.show()
