"""
Test save_da / load_da: round trips of DataArrays and Datasets, attribute
types, file mode, path handling and errors.

Run as a script (each check prints 'ok'), or later with pytest. All files are
written to a temporary folder that is deleted afterwards.

Author: Claude
Date: 06.11.2026
"""

import copy
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xarray as xr

import laser_beam as lb


# =====================================================================
# test data
# =====================================================================

# complex field with every kind of coordinate and attribute
def make_field() -> xr.DataArray:
    """
    Complex DataArray along 't': NaN in the data, a datetime, a scalar and a
    string coordinate, and nested dict attributes holding floats, None, a
    bool and a complex number.

    Author: Claude
    Date: 06.11.2026
    """
    timestamps = pd.date_range('2026-11-05 10:00', periods=5, freq='1s').values

    field = xr.DataArray(
        np.array([1 + 2j, np.nan, 3, 4, 5j]),
        dims='t',
        name='E',
        coords={
            't': ('t', np.arange(5.0), {'units': 's', 'long_name': 'Time'}),
            'timestamp': ('t', timestamps, {'long_name': 'Time'}),
            'wavelength': ((), 1030.0, {'units': 'nm'}),
            'label': ('t', ['a', 'b', 'c', 'd', 'e']),
        },
        attrs={
            'units': 'V/m',
            'visible': True,
            'spacing': np.array([1.0, 2.0]),
            'plot_style': {'color': 'k', 'linewidth': 1.5, 'marker': None},
            'fit_results': {
                'c1': {'value': 0.1 + 0.2, 'units': 'K/s'},
                'E0': {'value': 1 + 1j, 'units': 'V/m'},
            },
        },
    )

    return field


# =====================================================================
# tests
# =====================================================================

# DataArrays come back identical: values, dtype, coordinates, attributes, name
def test_round_trip_dataarray():
    field = make_field()

    # one DataArray per case, the name None and a name equal to a coordinate included
    cases = {
        'complex': field,
        'real': field.real.rename('I'),
        'bool_mask': (field.real > 2).rename('mask'),
        'name_none': field.rename(None),
        'name_is_coord': field.rename('t'),
    }

    with tempfile.TemporaryDirectory() as folder:
        for label, data in cases.items():
            file_path = lb.save_da(data, Path(folder) / label)
            back = lb.load_da(file_path)

            assert isinstance(back, xr.DataArray), label
            xr.testing.assert_identical(data, back)

    print('ok  round trip DataArray (complex, real, bool, name None, name = coordinate)')


# a Dataset comes back as a Dataset, file attributes included
def test_round_trip_dataset():
    field = make_field()
    ds = xr.Dataset(
        {'E': field, 'I': abs(field) ** 2},
        attrs={'title': 'test', 'settings': {'n': 3}},
    )

    with tempfile.TemporaryDirectory() as folder:
        back = lb.load_da(lb.save_da(ds, Path(folder) / 'dataset'))

    assert isinstance(back, xr.Dataset)
    xr.testing.assert_identical(ds, back)

    print('ok  round trip Dataset')


# documented type changes of attributes: equal values, different python type
def test_attribute_types():
    data = xr.DataArray(
        [1.0],
        dims='x',
        attrs={
            'tuple': (1, 2),
            'array_2d': np.ones((2, 2)),
            'flag': np.bool_(True),
            'complex': 1 - 2j,
        },
    )

    with tempfile.TemporaryDirectory() as folder:
        attrs = lb.load_da(lb.save_da(data, Path(folder) / 'attrs')).attrs

    # tuple and 2D array come back as lists
    assert attrs['tuple'] == [1, 2]
    assert attrs['array_2d'] == [[1.0, 1.0], [1.0, 1.0]]

    # bool comes back as a python bool, complex as a python complex
    assert attrs['flag'] is True
    assert attrs['complex'] == 1 - 2j

    print('ok  attribute types (tuple and 2D array -> list, bool, complex)')


# saving does not change the caller's DataArray
def test_caller_unchanged():
    field = make_field()
    before = copy.deepcopy(field)

    with tempfile.TemporaryDirectory() as folder:
        lb.save_da(field, Path(folder) / 'field')

    xr.testing.assert_identical(field, before)

    print('ok  caller unchanged')


# without complex data the file is standard NetCDF4: no complex or bool types inside
def test_file_mode():
    field = make_field()

    with tempfile.TemporaryDirectory() as folder:
        file_real = lb.save_da(field.real, Path(folder) / 'real')
        file_complex = lb.save_da(field, Path(folder) / 'complex')

        # real: float data, the bool attribute stored as JSON text
        with h5py.File(file_real) as f:
            assert f['lb_dataarray'].dtype == np.float64
            assert f['lb_dataarray'].attrs['visible'] == 'true'

        # complex: stored natively
        with h5py.File(file_complex) as f:
            assert f['lb_dataarray'].dtype == np.complex128

    print('ok  file mode (real: standard NetCDF4, complex: native complex128)')


# '.nc' is appended, missing folders are created
def test_paths():
    data = xr.DataArray([1.0], dims='x')

    with tempfile.TemporaryDirectory() as folder:
        file_dot = lb.save_da(data, Path(folder) / 'sub' / 'beam_1.5mm')
        file_nc = lb.save_da(data, Path(folder) / 'beam.nc')

        assert file_dot.name == 'beam_1.5mm.nc'
        assert file_dot.exists()
        assert file_nc.name == 'beam.nc'

        # load_da takes the name with or without '.nc'
        lb.load_da(Path(folder) / 'sub' / 'beam_1.5mm')
        lb.load_da(Path(folder) / 'beam.nc')

    print('ok  paths (.nc appended, folders created)')


# an existing file is only replaced with overwrite=True
def test_overwrite():
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'data'
        lb.save_da(xr.DataArray([1.0], dims='x'), file)

        _check_raises(FileExistsError, lb.save_da, xr.DataArray([2.0], dims='x'), file)

        lb.save_da(xr.DataArray([2.0], dims='x'), file, overwrite=True)
        assert lb.load_da(file).values[0] == 2.0

    print('ok  overwrite')


# clear errors for wrong input
def test_errors():
    data = xr.DataArray([1.0], dims='x')

    with tempfile.TemporaryDirectory() as folder:
        _check_raises(TypeError, lb.save_da, np.ones(3), Path(folder) / 'array')
        _check_raises(ValueError, lb.save_da, data, Path(folder) / ('x' * 300))
        _check_raises(ValueError, lb.save_da, xr.Dataset(attrs={'lb_type': 1}), Path(folder) / 'reserved')
        _check_raises(ValueError, lb.save_da, data.assign_attrs(lb_json_attrs='x'), Path(folder) / 'reserved')
        _check_raises(FileNotFoundError, lb.load_da, Path(folder) / 'missing')

    print('ok  errors (type, path length, reserved names, missing file)')


# a NetCDF file not written by save_da comes back as a plain Dataset
def test_foreign_file():
    data = xr.DataArray([1.0], dims='x', name='v', attrs={'units': 'px'})

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / 'foreign.nc'
        data.to_netcdf(file, engine='h5netcdf')
        back = lb.load_da(file)

    assert isinstance(back, xr.Dataset)
    assert back['v'].attrs == {'units': 'px'}

    print('ok  foreign file')


# =====================================================================
# helpers
# =====================================================================

# check that a call raises the expected error
def _check_raises(error_type, function, *args, **kwargs):
    """
    Call function(*args, **kwargs) and fail unless it raises error_type.

    Author: Claude
    Date: 06.11.2026
    """
    try:
        function(*args, **kwargs)
    except error_type:
        return

    raise AssertionError(f'{function.__name__} did not raise {error_type.__name__}')


# =====================================================================
# run as a script
# =====================================================================

if __name__ == '__main__':
    test_round_trip_dataarray()
    test_round_trip_dataset()
    test_attribute_types()
    test_caller_unchanged()
    test_file_mode()
    test_paths()
    test_overwrite()
    test_errors()
    test_foreign_file()

    print('all ok')
