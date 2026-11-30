"""
Save and load DataArrays and Datasets as NetCDF4 files (.nc), the native file
format of xarray.

A round trip gives back what was saved: values, dtype, coordinates (datetimes
included) and attributes.

    format      NetCDF4 (HDF5 underneath), written with h5netcdf.

    compression always on, lossless: gzip + shuffle on every variable,
                coordinates included. Measured 06.11.2026 (1000x1000 float64):
                noisy data 1.1-1.5x, complex field 2.5x, clipped gauss 11x,
                square beam 140x smaller.

    complex     stored natively as complex128 (h5netcdf invalid_netcdf mode),
                only files with complex data use that mode. xarray, h5py and
                Matlab h5read read them, strict NetCDF tools (Panoply, ncview,
                Matlab ncread) do not. Files without complex data are standard
                NetCDF4, readable everywhere.

    attributes  NetCDF only stores strings, numbers and 1D numeric arrays.
                Everything else (dict, list, tuple, None, bool, complex) is written
                as a JSON string and decoded again on load, ex. plot_style,
                fit_results, overlays. The file records which keys these are.
                Changed types: tuple and arrays inside a dict come back as list.

Author: Claude
Date: 06.11.2026
"""

import json
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

__all__ = ['save_da', 'load_da']


# bookkeeping attributes written by save_da, removed again by load_da
LB_TYPE = 'lb_type'                 # 'DataArray' or 'Dataset'
LB_NAME = 'lb_name'                 # name of a saved DataArray, JSON (may be None)
LB_JSON_ATTRS = 'lb_json_attrs'     # keys of the attributes stored as JSON, per variable
LB_DATAARRAY = 'lb_dataarray'       # variable name of a saved DataArray in the file

COMPRESSION = {'compression': 'gzip', 'shuffle': True}
MAX_PATH_LENGTH = 259               # Windows MAX_PATH (260) minus the terminating null


# save a DataArray or Dataset to a NetCDF file
def save_da(
    data,
    file,
    overwrite: bool = False,
) -> Path:
    """
    Save a DataArray or Dataset to a NetCDF4 file, load it again with load_da.

    Always compressed (gzip + shuffle, lossless). A DataArray is stored under
    the variable name 'lb_dataarray', its own name in the file attributes, so
    any name works (also None, or the name of one of its coordinates).

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    data : xr.DataArray or xr.Dataset
        Data to save. Not changed by the call.

    file : str or Path
        File path, ex. folder / 'beam'. '.nc' is added if missing.
        Missing folders are created.

    overwrite : bool, default=False
        False raises FileExistsError if the file exists, so saved data is
        never replaced by accident.

    Returns
    -------
    file_path : Path
        The written file.

    Examples
    --------
    save_da(beam, 'beam')

    file_path = save_da(
        data=beam,
        file=case_folder / 'data' / 'beam',
        overwrite=True,
    )
    """
    # file path, checked before anything is written; the length counts the full
    # path on disk, a short relative path can still be too long
    file_path = _nc_path(file)
    full_path = str(file_path.absolute())

    if len(full_path) > MAX_PATH_LENGTH:
        raise ValueError(f"Path has {len(full_path)} characters, Windows allows {MAX_PATH_LENGTH}: {full_path}")

    if file_path.exists() and not overwrite:
        raise FileExistsError(f"File exists, pass overwrite=True to replace it: {file_path}")

    # shallow copy (new attrs, same values), so the caller's data stays untouched
    if isinstance(data, xr.DataArray):
        ds = data.copy(deep=False).to_dataset(name=LB_DATAARRAY)
        ds.attrs[LB_TYPE] = 'DataArray'
        ds.attrs[LB_NAME] = json.dumps(data.name, default=_json_default)
    elif isinstance(data, xr.Dataset):
        ds = data.copy(deep=False)
        for key in (LB_TYPE, LB_NAME, LB_JSON_ATTRS):
            if key in ds.attrs:
                raise ValueError(f"The attribute name '{key}' is reserved for save_da.")
        ds.attrs[LB_TYPE] = 'Dataset'
    else:
        raise TypeError(f"save_da takes a DataArray or a Dataset, got {type(data).__name__}.")

    # attributes NetCDF can store, of every variable (coordinates included) and of the file
    for variable in ds.variables.values():
        variable.attrs = _encode_attrs(variable.attrs)

    ds.attrs = _encode_attrs(ds.attrs)

    # compress every variable; scalars cannot be compressed in HDF5. The encoding
    # carried over from a loaded file is dropped, so it cannot clash with this one
    encoding = {}
    for name, variable in ds.variables.items():
        variable.encoding = {}
        if variable.ndim > 0:
            encoding[name] = COMPRESSION

    # complex data needs the non-standard mode, without it the file is standard NetCDF4
    has_complex = False
    for variable in ds.variables.values():
        if np.iscomplexobj(variable):
            has_complex = True

    # write, the warning about the non-standard mode is expected here
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='You are writing invalid netcdf features')
        ds.to_netcdf(file_path, engine='h5netcdf', invalid_netcdf=has_complex, encoding=encoding)

    return file_path


# load a DataArray or Dataset from a NetCDF file
def load_da(file):
    """
    Load a NetCDF file written by save_da, as the DataArray or Dataset that
    was saved.

    The file is read completely and closed again, so it is not locked (OneDrive
    sync, saving it again). A NetCDF file not written by save_da comes back as
    a plain Dataset.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    file : str or Path
        File path, ex. folder / 'beam'. '.nc' is added if missing.

    Returns
    -------
    data : xr.DataArray or xr.Dataset
        Whichever was saved, attributes decoded.

    Examples
    --------
    beam = load_da('beam')

    beam = load_da(case_folder / 'data' / 'beam')
    """
    file_path = _nc_path(file)

    if not file_path.exists():
        raise FileNotFoundError(f"No such file: {file_path.absolute()}")

    # read everything and close the file
    ds = xr.load_dataset(file_path, engine='h5netcdf')

    # decode the attributes of every variable (coordinates included) and of the file,
    # the encoding remembers how the file stored them (compression), not needed anymore
    for variable in ds.variables.values():
        variable.attrs = _decode_attrs(variable.attrs)
        variable.encoding = {}

    ds.attrs = _decode_attrs(ds.attrs)

    # what was saved: a DataArray, a Dataset, or a file not written by save_da
    saved_type = ds.attrs.pop(LB_TYPE, None)

    if saved_type == 'DataArray':
        data = ds[LB_DATAARRAY]
        data.name = json.loads(ds.attrs.pop(LB_NAME), object_hook=_json_object_hook)
    else:
        data = ds

    return data


# =====================================================================
# helpers
# =====================================================================

# file path with the '.nc' suffix
def _nc_path(file) -> Path:
    """
    Path of file, '.nc' appended unless it already ends with it.

    Appended rather than replaced: in 'beam_1.5mm' python reads '.5mm' as
    the suffix, which must stay part of the name.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    file : str or Path

    Returns
    -------
    file_path : Path

    Examples
    --------
    _nc_path('beam_1.5mm')      # Path('beam_1.5mm.nc')
    _nc_path('beam.nc')         # Path('beam.nc')
    """
    file_path = Path(file)

    if file_path.suffix != '.nc':
        file_path = file_path.with_name(file_path.name + '.nc')

    return file_path


# replace the attributes NetCDF cannot store by JSON strings
def _encode_attrs(attrs: dict) -> dict:
    """
    Copy of attrs that NetCDF can store, non-native values as JSON strings.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    attrs : dict
        Attributes of one variable, coordinate or of the file.

    Returns
    -------
    attrs_encoded : dict
        Native values unchanged, the others as JSON strings, and the list of
        their keys under LB_JSON_ATTRS (only if there are any).

    Examples
    --------
    _encode_attrs({'units': 'px', 'plot_style': {'color': 'k'}})
    # {'units': 'px', 'plot_style': '{"color": "k"}', 'lb_json_attrs': '["plot_style"]'}
    """
    # the bookkeeping key must not overwrite a real attribute
    if LB_JSON_ATTRS in attrs:
        raise ValueError(f"The attribute name '{LB_JSON_ATTRS}' is reserved for save_da.")

    # copy, native values as they are, the others as JSON strings
    attrs_encoded = {}
    json_keys = []

    for key, value in attrs.items():
        if _is_native_attr(value):
            attrs_encoded[key] = value
        else:
            attrs_encoded[key] = json.dumps(value, default=_json_default)
            json_keys.append(key)

    # remember which keys to decode on load
    if json_keys:
        attrs_encoded[LB_JSON_ATTRS] = json.dumps(json_keys)

    return attrs_encoded


# check if NetCDF can store an attribute value as it is
def _is_native_attr(value) -> bool:
    """
    True if standard NetCDF4 stores the value as it is: a string, a number
    (int, float) or a 1D array of numbers.

    Everything else goes to JSON: dict, list, tuple, None, bool, complex,
    arrays with more than one dimension or of bool / strings / complex
    numbers. NetCDF4 has no bool type, JSON gives back a python bool.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    value : any
        One attribute value.

    Returns
    -------
    native : bool

    Examples
    --------
    _is_native_attr('px')                       # True
    _is_native_attr(np.array([1.0, 2.0]))       # True
    _is_native_attr({'color': 'k'})             # False
    """
    # text
    if isinstance(value, str):
        return True

    # bool first, in python a bool is also an int
    if isinstance(value, (bool, np.bool_)):
        return False

    # number, python or numpy
    if isinstance(value, (int, float, np.integer, np.floating)):
        return True

    # 1D array of numbers, dtype kinds: i int, u unsigned int, f float
    if isinstance(value, np.ndarray):
        if value.ndim == 1 and value.dtype.kind in 'iuf':
            return True

    return False


# decode the JSON string attributes written by _encode_attrs
def _decode_attrs(attrs: dict) -> dict:
    """
    Reverse of _encode_attrs: decode the keys listed under LB_JSON_ATTRS.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    attrs : dict
        Attributes as read from the file.

    Returns
    -------
    attrs_decoded : dict
        Attributes with the JSON values decoded, LB_JSON_ATTRS removed.
        Unchanged copy if there is no LB_JSON_ATTRS (file not from save_da).

    Examples
    --------
    _decode_attrs({'units': 'px', 'plot_style': '{"color": "k"}', 'lb_json_attrs': '["plot_style"]'})
    # {'units': 'px', 'plot_style': {'color': 'k'}}
    """
    # copy, the caller's attributes stay as they are
    attrs_decoded = dict(attrs)

    # nothing to decode
    if LB_JSON_ATTRS not in attrs_decoded:
        return attrs_decoded

    # the keys stored as JSON, the bookkeeping entry itself is removed
    json_keys = json.loads(attrs_decoded.pop(LB_JSON_ATTRS))

    # decode them, complex numbers rebuilt by _json_object_hook
    for key in json_keys:
        if key not in attrs_decoded:
            raise KeyError(f"Attribute '{key}' is listed in '{LB_JSON_ATTRS}' but missing, the file is damaged.")

        attrs_decoded[key] = json.loads(attrs_decoded[key], object_hook=_json_object_hook)

    return attrs_decoded


# convert the values json cannot handle itself, used as json.dumps(default=...)
def _json_default(value):
    """
    Convert one value json.dumps cannot handle to one it can.

    json.dumps calls this for every such value, also inside dicts and lists,
    and converts the returned value again. Floats need no help: json writes
    the shortest text that reads back to the same float, no precision is lost.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    value : any
        Value json.dumps could not convert.

    Returns
    -------
    converted : bool, int, float, list or dict
        A value json.dumps can convert. Complex numbers become
        {'__complex__': [real, imag]}, rebuilt by _json_object_hook.

    Examples
    --------
    json.dumps({'E0': 1 + 2j, 'n': np.int64(3)}, default=_json_default)
    # '{"E0": {"__complex__": [1.0, 2.0]}, "n": 3}'
    """
    # complex number (python or numpy), marked so _json_object_hook can rebuild it
    if isinstance(value, (complex, np.complexfloating)):
        return {'__complex__': [float(value.real), float(value.imag)]}

    # numpy scalars to python numbers
    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    # numpy array to (nested) list, json converts its elements again
    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(f"Cannot save the attribute value {value!r} of type {type(value).__name__}.")


# rebuild the values marked by _json_default, used as json.loads(object_hook=...)
def _json_object_hook(d: dict):
    """
    Reverse of _json_default: turn {'__complex__': [real, imag]} back into a
    complex number, leave every other dict as it is.

    Author: Claude
    Date: 06.11.2026

    Parameters
    ----------
    d : dict
        One decoded JSON object, json.loads calls this for every one of them.

    Returns
    -------
    value : complex or dict
        The complex number, or d unchanged.

    Examples
    --------
    json.loads('{"E0": {"__complex__": [1.0, 2.0]}}', object_hook=_json_object_hook)
    # {'E0': (1+2j)}
    """
    # only a dict that is exactly the marker, a real dict with that key stays a dict
    if list(d.keys()) == ['__complex__']:
        real, imag = d['__complex__']
        return complex(real, imag)

    return d
