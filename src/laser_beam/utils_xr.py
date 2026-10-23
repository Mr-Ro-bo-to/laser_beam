# collection of small helper functions specifically for xarray (Datarrays, Datasets)

import numpy as np
import xarray as xr
from typing import Optional, Any

from laser_beam.utils import rescale_by_units

__all__ = ['add_singleton_dim',
           'append_coordinate',
           'create_coord_da',
           'rescale_data_da',
           'rescale_coord_da',
           'real', 'imag', 'amplitude', 'phase',
           ]

# add singleton dimension to dataarray
def add_singleton_dim(
    beam: xr.DataArray,
    dim: str,
    value: float | int,
    units: str,
    long_name: str = None,
) -> xr.DataArray:

    """
    Expand Dataarray with a named singleton dimension and attach units attribute
    Example
    beam = add_singleton_dim(beam, dim='wavelength', long_name = 'λ', value = 1000, units = 'nm')
    """

    # expand with new singleton dimension
    beam_new = beam.expand_dims({dim: [value]})

    # add units attribute
    beam_new.coords[dim].attrs['units'] = units

    # add long_name (for plotting), optional
    if long_name:
        beam_new.coords[dim].attrs['long_name'] = long_name
    
    return beam_new

# rescale data in dataarray to new units
def rescale_data_da(
    data_da: xr.DataArray, 
    unit_new: str, 
    angular_frequency: bool = False
) -> xr.DataArray:
    """Rescales the core values of a distribution DataArray, keeping coords structurally unchanged."""
    
    # get old units
    unit_old = data_da.attrs.get('units')
    if not unit_old:
        raise ValueError("DataArray is missing 'units' attribute.")

    # rescale data    
    rescaled_values = rescale_by_units(
        data=data_da.data, 
        unit_old=unit_old, 
        unit_new=unit_new,
        angular_frequency=angular_frequency
    )
    
    # Shallow copy keeps the original coords intact, but updates the main data array
    new_da = data_da.copy(data=rescaled_values)
    new_da.attrs['units'] = unit_new
    return new_da

# rescale coordinate dataarray to new units
def rescale_coord_da(
    coord: xr.DataArray, 
    unit_new: str, 
    angular_frequency: bool = False
) -> xr.DataArray:
    """Rescales a pure 1D coordinate axis DataArray."""
    
    unit_old = coord.attrs.get('units')
    if not unit_old:
        raise ValueError(f"Coordinate DataArray '{coord.name}' is missing 'units' attribute.")
        
    values_scaled = rescale_by_units(
        data=coord.values, 
        unit_old=unit_old, 
        unit_new=unit_new,
        angular_frequency=angular_frequency
    )
    
    # Rebuild a clean, independent 1D coordinate axis
    coord_new = create_coord_da(
        values=values_scaled,
        dim=coord.dims[0],
        units=unit_new,
        long_name=coord.attrs.get('long_name')
    )

    return coord_new 



# append new coordinates to DataArray (Check: maybe not necessary)
def append_coordinate(da: xr.DataArray, name: str, dim: str, data: np.array, units: str, long_name = None) -> xr.DataArray:
    # assign mandatory attributes
    attrs = {"units": units}

    # conditionally add long_name if it's provided
    if long_name is not None:
        attrs["long_name"] = long_name

    # assign new coordinate using prepared attrs
    da = da.assign_coords({name: (dim, data, attrs)}) 

    return da


def create_coord_da(
    values: Any, 
    dim: str, 
    units: str, 
    long_name: Optional[str] = None
) -> xr.DataArray:
    """
    Creates a 1D DataArray representing a pure coordinate axis.
    
    This function sets up a "dimension coordinate" (an indexed coordinate 
    axis where the dimension name matches the variable name). It cleanly 
    seals metadata into both the DataArray container and its internal Index.
    
    Parameters:
    -----------
    values : array-like
        The coordinate tick marks/values (e.g., np.linspace, list).
    dim : str
        The name of the dimension and coordinate axis (e.g., 'x', 'z', 'wavelength').
    units : str
        The physical units of the coordinate (e.g., 'm', 'nm', 'rad/m').
    long_name : str, optional
        A descriptive label for plotting (e.g., 'Propagation Distance').
        
    Returns:
    --------
    xr.DataArray
        A 1D DataArray tailored for mathematical broadcasting and coordinate tracking.
    """
    
    # build the metadata dictionary
    attrs = {'units': units}
    if long_name:
        attrs['long_name'] = long_name

    # fix some dimensionality=0 issue dim 0 -> dim 1 for scalar
    values = np.atleast_1d(values)
    
    # generate coordinate DataArray
    coord = xr.DataArray(
        data=values,
        dims=[dim],
        name=dim,          # Explicitly naming it ensures clean extraction via .coords
        coords={dim: values},  # Registers 'dim' as a Dimension Coordinate index
        attrs=attrs
    )

    return coord


# --- component extraction: real, imag, amplitude, phase ---

# attributes that are derived from the input and therefore stale after a component extraction
_STALE_ATTRS = ('center', 'spread', 'fit_results')

# shared metadata bookkeeping for the component functions
def _component(
    da: xr.DataArray,
    values: np.ndarray,
    name_template: str,
    long_name_template: str = None,
    units: str = None,
    name: str = None,
) -> xr.DataArray:
    """
    Wrap component values back into a DataArray with corrected metadata.

    The public component functions do the maths and hand the result here,
    so that all of them label and clean up identically. Coordinates and
    their attributes are carried over unchanged; only the data attributes
    are touched.

    Three things happen: the name and long_name are derived from the
    templates unless an explicit name is given, the units are overridden if
    the component changed the physical quantity, and the attributes that
    described the input values are dropped.

    Parameters
    ----------
    da : xr.DataArray
        Input beam, used as the container and the source of the metadata.

    values : np.ndarray
        The extracted component, same shape as da.

    name_template : str
        Template for the new name, with '{name}' standing for the input
        name, ex. 'Re({name})'.

    long_name_template : str, default=None
        Template for the new long_name, with '{long_name}' standing for the
        input long_name. If None, the long_name is left unchanged.

    units : str, default=None
        Units of the component. If None the input units are kept, which is
        right for every component except the phase.

    name : str, default=None
        Explicit name for the result, overriding name_template.

    Returns
    -------
    output : xr.DataArray
        The component, with metadata describing it rather than the input.

    Examples
    --------
    _component(da=beam_E, values=np.abs(beam_E.values), name_template='|{name}|')
    """

    # make new DataArray with new values but same coordinates and attributes
    da = da.copy(data=values)

    # capture the input metadata before overwriting it, the templates read from it
    name_in = da.name
    long_name_in = da.attrs.get('long_name', da.name)

    # set name, use template if no explicit name is given, leave an unnamed beam unnamed
    if name is not None:
        da.name = name
    elif name_in is not None:
        da.name = name_template.format(name=name_in)

    # set long_name, but skip a template that would substitute a name we do not have
    if long_name_template is not None:
        if long_name_in is not None or '{long_name}' not in long_name_template:
            da.attrs['long_name'] = long_name_template.format(long_name=long_name_in)

    if units is not None:
        da.attrs['units'] = units

    # drop stale attributes
    for attr in _STALE_ATTRS:
        if attr in da.attrs:
            del da.attrs[attr]

    return da


# real part of a beam
def real(da: xr.DataArray, name: str = None) -> xr.DataArray:
    """
    Take the real part of a beam, keeping its units.

    Parameters
    ----------
    da : xr.DataArray
        Input beam, real or complex.

    name : str, default=None
        Name for the result. If None it is derived as 'Re(<name>)'.

    Returns
    -------
    output : xr.DataArray
        The real part, in the units of the input.

    Examples
    --------
    real(da=beam_E)
    """
    # cartesian component, the units are unchanged
    return _component(
        da=da,
        values=da.values.real,
        name_template='Re({name})',
        long_name_template='Re({long_name})',
        name=name,
    )

# imaginary part of a beam
def imag(da: xr.DataArray, name: str = None) -> xr.DataArray:
    """
    Take the imaginary part of a beam, keeping its units.

    Parameters
    ----------
    da : xr.DataArray
        Input beam, real or complex. A real input gives zeros.

    name : str, default=None
        Name for the result. If None it is derived as 'Im(<name>)'.

    Returns
    -------
    output : xr.DataArray
        The imaginary part, in the units of the input.

    Examples
    --------
    imag(da=beam_E)
    """
    # cartesian component, the units are unchanged
    return _component(
        da=da,
        values=da.values.imag,
        name_template='Im({name})',
        long_name_template='Im({long_name})',
        name=name,
    )

# magnitude of a beam
def amplitude(da: xr.DataArray, name: str = None) -> xr.DataArray:
    """
    Take the magnitude of a beam, keeping its units.

    The polar partner of `phase`. Plain `abs(da)` computes the same values
    but leaves the name and the stale statistics attributes in place.

    Parameters
    ----------
    da : xr.DataArray
        Input beam, real or complex.

    name : str, default=None
        Name for the result. If None it is derived as '|<name>|'.

    Returns
    -------
    output : xr.DataArray
        The magnitude, in the units of the input.

    Examples
    --------
    amplitude(da=beam_E)
    """
    # polar component, the units are unchanged
    return _component(
        da=da,
        values=np.abs(da.values),
        name_template='|{name}|',
        long_name_template='|{long_name}|',
        name=name,
    )

# phase angle of a beam
def phase(da: xr.DataArray, unwrap: str = None, name: str = None) -> xr.DataArray:
    """
    Take the phase angle of a beam, in radians.

    The polar partner of `amplitude`, and the only component that changes
    the physical quantity: whatever the input was measured in, an angle is
    in 'rad'. A phase is therefore absolutely scaled even for a beam in
    arbitrary units.

    `np.angle` wraps into (-pi, pi]. A spectral phase that is going to be
    fitted for GD/GDD/TOD has to be unwrapped first, which needs to know
    along which dimension.

    Parameters
    ----------
    da : xr.DataArray
        Input beam, real or complex.

    unwrap : str, default=None
        Dimension to unwrap the phase along, ex. 'omega'. If None the phase
        stays wrapped.

    name : str, default=None
        Name for the result. If None it is derived as 'phase(<name>)'.

    Returns
    -------
    output : xr.DataArray
        The phase angle in 'rad', with long_name 'φ'.

    Examples
    --------
    phase(da=beam_E)

    spectral_phase = phase(
        da=spectrum,
        unwrap='omega',
    )
    """
    # wrapped phase angle in radians
    values = np.angle(da.values)

    # unwrap along the requested dimension, ex. before a taylor fit
    if unwrap is not None:
        if unwrap not in da.dims:
            raise ValueError(f"unwrap='{unwrap}' is not a dimension of the beam, found {da.dims}")
        unwrap_axis = da.get_axis_num(unwrap)
        values = np.unwrap(values, axis=unwrap_axis)

    # an angle, no matter what the input was measured in
    return _component(
        da=da,
        values=values,
        name_template='phase({name})',
        long_name_template='φ',
        units='rad',
        name=name,
    )


# Testing/Developing:

if __name__ == "__main__":


    import laser_beam as lb # run __init_.py to import other modules and set up units
    import matplotlib.pyplot as plt

    # --- Define Beam ---
    beam = lb.create_beam_xy(
        type="Gauss",
        func_params={
            'width_x': 10,
            'width_y': 10,
        },
        axis_unit="mm",
        axis_pixelsize=0.1,
    )

    # --- Stuff to test ---
    beam = add_singleton_dim(beam,
        dim='wavelength',
        long_name = 'λ',
        value = 1000,
        units = 'nm',
    )


    # --- Figurs ---
    lb.plot_2D(beam)

    plt.tight_layout()
    plt.show()