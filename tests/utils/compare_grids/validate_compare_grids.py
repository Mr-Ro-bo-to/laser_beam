# check compare_grids on hand-built grids, expected against actual.
# run as a script, every check prints what it got and what it wanted.

import numpy as np
import xarray as xr

import laser_beam as lb


# build a DataArray of zeros from dim=(values, units) pairs
def grid(**coords):
    # the dims come out in the order the keywords were given
    dims = {dim: values for dim, (values, _) in coords.items()}
    da = xr.DataArray(
        np.zeros([values.size for values in dims.values()]),
        dims=list(dims),
        coords=dims,
    )

    # tag every coordinate with its units
    for dim, (_, units) in coords.items():
        da.coords[dim].attrs['units'] = units

    return da


# report one check, floats compare with a tolerance, everything else exactly
def check(label, got, want):
    if isinstance(got, float) or isinstance(want, float):
        ok = np.isclose(got, want, rtol=1e-9)
    else:
        ok = got == want

    print(f"  {'OK  ' if ok else 'FAIL'}  {label:34s} got {got!r:<40} want {want!r}")

    return ok


results = []

# reference grid, 5 points across 2 mm and 4 points across 10 fs
x_mm = np.linspace(-1, 1, 5)
t_fs = np.linspace(0, 10, 4)
reference = grid(x=(x_mm, 'mm'), t=(t_fs, 'fs'))

# --- the same physical grid written in different units ---
# x is given in m instead of mm, which must still be recognised as one grid
print("\n=== same grid, different units ===")
same = grid(x=(x_mm * 1e-3, 'm'), t=(t_fs, 'fs'))
report = lb.compare_grids(reference, same)
results.append(check('compatible', report['compatible'], True))
results.append(check('x matches', report['shared_dims']['x']['match'], True))
results.append(check('x scale m -> mm', report['shared_dims']['x']['scale'], 1000.0))
results.append(check('x reason', report['shared_dims']['x']['reason'], None))
results.append(check('t matches', report['shared_dims']['t']['match'], True))
results.append(check('t scale, units equal', report['shared_dims']['t']['scale'], 1))

# the scale must be the factor that brings da_2 onto da_1, so applying it to
# the coordinate of da_2 has to reproduce the coordinate of da_1
scaled = same.coords['x'].values * report['shared_dims']['x']['scale']
results.append(check('scale is applied by *', float(np.max(np.abs(scaled - x_mm))), 0.0))

# --- the three ways a grid can differ ---
print("\n=== mismatches ===")

# same range, different number of points
coarse = grid(x=(np.linspace(-1, 1, 7), 'mm'))
report = lb.compare_grids(reference, coarse)
results.append(check('length, compatible', report['compatible'], False))
results.append(check('length, reason', report['shared_dims']['x']['reason'], 'length mismatch'))
results.append(check('length, no scale', report['shared_dims']['x']['scale'], None))

# a length against a time, which have no conversion between them
wrong_units = grid(x=(x_mm, 'fs'))
report = lb.compare_grids(reference, wrong_units)
results.append(check('units, compatible', report['compatible'], False))
results.append(check('units, reason', report['shared_dims']['x']['reason'],
                     'units mm and fs are not compatible'))
results.append(check('units, no scale', report['shared_dims']['x']['scale'], None))

# matching units and length, but the grid is shifted off centre
shifted = grid(x=(x_mm + 0.5, 'mm'))
report = lb.compare_grids(reference, shifted)
results.append(check('values, compatible', report['compatible'], False))
results.append(check('values, reason', report['shared_dims']['x']['reason'], 'values do not match'))
results.append(check('values, scale kept', report['shared_dims']['x']['scale'], 1))

# --- dimensions that are not shared ---
# these broadcast rather than clash, so they must not make the grids incompatible
print("\n=== unique dimensions ===")
other = grid(y=(x_mm, 'mm'))
report = lb.compare_grids(reference, other)
results.append(check('disjoint, compatible', report['compatible'], True))
results.append(check('disjoint, none shared', report['shared_dims'], {}))
results.append(check('disjoint, unique 1', report['unique_dims_1'], ['x', 't']))
results.append(check('disjoint, unique 2', report['unique_dims_2'], ['y']))

# a dimension missing on one side only
partial = grid(x=(x_mm, 'mm'))
report = lb.compare_grids(reference, partial)
results.append(check('partial, compatible', report['compatible'], True))
results.append(check('partial, shared', list(report['shared_dims']), ['x']))
results.append(check('partial, unique 1', report['unique_dims_1'], ['t']))

# --- reporting order ---
# the records follow the axis order of da_1, not the hash order of a set
print("\n=== order ===")
swapped = grid(t=(t_fs, 'fs'), x=(x_mm, 'mm'))
report = lb.compare_grids(reference, swapped)
results.append(check('keys follow da_1', list(report['shared_dims']), ['x', 't']))

# --- undecided cases ---
print("\n=== edge cases ===")
# TODO(human)

print(f"\n{'=' * 62}")
print(f"{sum(1 for r in results if r)}/{len(results)} checks passed")
