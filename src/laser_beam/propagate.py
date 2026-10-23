# beam propagation functions: 
# main functions: beam aftre propagating certain distance, beam at focus
# helper functions: fourier transform and coordinate handling m->1/m->kx, urad and back

import warnings
import numpy as np
import xarray as xr

from typing import Sequence, Union

from laser_beam.constants import c0, eps_0
from laser_beam.utils import (pixel_size_coord, rescale_by_units, convert_frequency_2_wavelength,
                              units_compatible, real_non_negative, ARBITRARY_UNITS)
from laser_beam.utils_xr import append_coordinate, rescale_coord_da, create_coord_da


__all__ = ['fft_1d','fft_xy','propagate',
           'Int_to_Efield','Efield_to_Int',
           'append_coord_frequency', 'append_coord_wavelength',
           'append_coord_theta', 'append_coord_focus_spatial',
           'append_secondary_rec_coordinates',
           ]

# unit handling lives in utils.py, which owns the pint registry
# --- main functions ---

# calculate 1D fourier transform
def fft_1d(
    beam: xr.DataArray,
    dim: str = None,
    direction: str = 'forward',
    angular_frequency: bool | None = None,
    #spatial: bool = None,  # None -> auto-detect by dim name
    label: str = None,
    debug: bool = False,
) -> xr.DataArray:
    """
    1D FFT along one dimension of an N-dim beam type DataArray (units attributes)

    spatial dimensionality with ex. unit = 'mm':
        'mm' -> 'rad/mm' for forward, 'rad/mm' -> 'mm' for inverse
    non-spatial dimensionality with ex. unit = 'ns':
        'ns' -> '1/ns' for forward, '1/ns' -> 'ns (maybe to 'Hz' in the future)'

    Parameters
    ----------
    beam : xr.DataArray (beam type)
    dim : str, optional
        Dimension to transform. Defaults to first non-singleton dim.
    direction : str
        'forward' or 'inverse'
    angular_frequency: bool | None, optional
        If True, coords scaled by 2pi ('rad/unit').
    label : str, optional
        Override label in attrs.
    """

    # --- resolve dim ---
    if dim is None:
        dim = next(d for d in beam.dims if beam.sizes[d] > 1)


    # get axis index for numpy
    axis = beam.dims.index(dim)

    # calcuate fourier transform 
    data_new = fft_1d_data(
        beam.data,
        axis=axis,
        direction=direction,
    )

    # transform coordinate
    coord_new = fft_coord(
        beam.coords[dim],
        direction=direction,
        angular_frequency=angular_frequency,
        debug= debug,
    )

    dim_new = coord_new.dims[0]

    # coordinates dict: replace old dim with new dim, keep other dims the same
    coords_new = {}
    for d in beam.dims:
        if d == dim:
            coords_new[dim_new] = coord_new
        else:
            coords_new[d] = beam.coords[d]
    
    # attributes: copy and update label
    attrs_new = beam.attrs.copy()
    if label is None:
        label = beam.attrs.get('label', beam.name)
    attrs_new['label'] = label

    # dims: replace transformed dim ---
    dims_new = [dim_new if d == dim else d for d in beam.dims]

    beam_new = xr.DataArray(
        data_new,
        dims=dims_new,
        coords=coords_new,
        name=beam.name,
        attrs=attrs_new,
    )

    return beam_new

# calculate N-dim Fourier transform
def fft_nd(
    beam: xr.DataArray,
    dims: Sequence[str],
    directions: Union[str, Sequence[str]],
    angular_frequencies: Union[bool, Sequence[bool]],
    label: str = None,
) -> xr.DataArray:
    """
    Behold, the N-dimensional universal Fourier Transform! 
    Unitaware: yes, forward backwards mixed: yees!, rad/s or Hz: yeees!
    """

    # Broadcast single string/bool inputs into sequences matching the length of dims
    if isinstance(directions, str):
        directions = [directions] * len(dims)
    if isinstance(angular_frequencies, bool):
        angular_frequencies = [angular_frequencies] * len(dims)

    # validate that dims, directions, and angular_frequencies have same length
    if len(dims) != len(directions) or len(dims) != len(angular_frequencies):
        raise ValueError(f"The lengths of dims={len(dims)}, directions={len(directions)}, and angular_frequencies={len(angular_frequencies)} must match.")
    
    # 
    beam_out = beam.copy(deep=False)

    for dim, direction, angular_frequency in zip(dims, directions, angular_frequencies):
        beam_out = fft_1d(
            beam=beam_out,
            dim=dim,
            direction=direction,
            angular_frequency=angular_frequency,
            label = label,
        )
    
    return beam_out

def fft_1d_data(
    data: np.ndarray,
    axis: int,
    direction: str,
    norm: str = 'ortho',
) -> np.ndarray:
    """
    Apply a 1D FFT or inverse FFT to a numpy array.

    Applies ifftshift before and fftshift after the transform, so that
    zero-frequency is centered in both input and output.

    Parameters
    ----------
    data : np.ndarray
        Input array to transform.

    axis : int
        Axis along which the FFT is computed.

    direction : str
        Direction of the transform. 'forward' applies fft, 'inverse' applies ifft.

    norm : str, default='ortho'
        Normalization mode passed to numpy. 'ortho' makes the transform
        symmetric and energy-preserving. See np.fft.fft for all options.

    Returns
    -------
    data_new : np.ndarray
        Transformed array, same shape as input.
    """
        # --- FFT ---
    if direction == 'forward':
        data_new = np.fft.ifftshift(data, axes=axis)
        data_new = np.fft.fft(data_new, axis=axis, norm=norm)
        data_new = np.fft.fftshift(data_new, axes=axis)
    elif direction == 'inverse':
        data_new = np.fft.ifftshift(data, axes=axis)
        data_new = np.fft.ifft(data_new, axis=axis, norm=norm)
        data_new = np.fft.fftshift(data_new, axes=axis)
    else:
        raise ValueError(f"Invalid direction '{direction}', options=['forward', 'inverse']")
    
    return data_new
    
def fft_coord(
    coord: xr.DataArray, 
    direction: str, 
    angular_frequency: bool | None = None,
    debug: bool = False,
) -> xr.DataArray:
    """
    Notes
    -----
    angular_frequency = True uses scaling factor of 2pi
    units are handled internaly explicitly, if not specified otherwise with 'rec_units' attribute
    Important: when specifying units, ensure they match the angular_frequency attribute: 
       ex: angulare_frequencies = True, 'mm' -> 'rad/mm' (default) or 'rad/mm' (specified)
    automatic unit conversions ignores! 'rad': 'mm' -> 'rad/mm' and 'rad/mm' -> 'mm' are treated as 'mm' -> '1/mm' and '1/mm' -> 'mm', with scaling factor of 2pi applied separately for angular frequency. This is because handling 'rad' in unit conversions can be tricky, and it's more robust to handle it separately with a clear scaling factor.
    

    """
    # validate direction
    if direction not in ['forward', 'inverse']:
        raise ValueError(f"Invalid direction '{direction}', options=['forward','inverse']")
    
    # unpack coordinate information
    dim = coord.dims[0]
    units = coord.attrs.get('units', '')
    n = coord.sizes[dim]
    dx = pixel_size_coord(coord.values)
    
    # auto-detect spatial dimensionality based on units and direction
    fft_type = 'generic'
    #scale_rad = 1.0
    scale_unit_factor = 1.0

    # ---Determine fft_type ---
    # detect spatial vs temporal coordinates based on units and direction

    # check dimensionality based on units and direction
    if direction == 'forward':
        if units_compatible(units, 'm'):
            fft_type = 'spatial'
        elif units_compatible(units, 's'):
            fft_type = 'temporal'

    elif direction == 'inverse':
        if units_compatible(units, '1/m'):
            fft_type = 'spatial'
        elif units_compatible(units, '1/s'):
            fft_type = 'temporal'


    # set angular fequency
    if angular_frequency is None: # if not explicity set by user
        if fft_type == 'spatial':   # use angualar fequency (k-vector) as default ('rad/m')
            angular_frequency = True
        else:                       # otherwise use freuqncies ('1/{units})
            angular_frequency = False



    # Set dim/units based on fft_type and direction ---
    if direction == 'forward':
        if fft_type == 'spatial':
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or f'k_{dim}'
                unit_new = coord.attrs.get('rec_units') or f'rad/{units}'
                long_name_new = coord.attrs.get('rec_long_name') or f'$k_{dim}$'
            else:
                dim_new = coord.attrs.get('rec_dim') or f'f_{dim}'
                unit_new = coord.attrs.get('rec_units') or f'1/{units}'
                long_name_new = coord.attrs.get('rec_long_name') or f'$f_{dim}$'
        
        elif fft_type == 'temporal':
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or 'omega'  # only 'omega' not 'omega_{dim}' = omega_t, otherwise specify ex.: attrs.rec_dim = omega_1
                unit_new = coord.attrs.get('rec_units') or f'rad/{units}'
                long_name_new = coord.attrs.get('rec_long_name') or 'ω'
            else:
                dim_new = coord.attrs.get('rec_dim') or 'f'
                unit_new = coord.attrs.get('rec_units') or 'Hz'
                long_name_new = coord.attrs.get('rec_long_name') or 'f'
        
        else:  # generic
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or f'omega_{dim}'
                unit_new = coord.attrs.get('rec_units') or f'rad/{units}'
            else: 
                dim_new = coord.attrs.get('rec_dim') or f'f_{dim}'
                unit_new = coord.attrs.get('rec_units') or f'1/{units}'
            long_name_new = coord.attrs.get('rec_long_name')

    elif direction == 'inverse':
        if fft_type == 'spatial':
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or  dim[2:]        # if not set in attrs strip 'k_'
                unit_new = coord.attrs.get('rec_units') or units[4:]    # if not set in attrs strip 'rad/'
            else:
                dim_new = coord.attrs.get('rec_dim') or  dim[2:]        # if not set in attrs strip 'f_'
                unit_new = coord.attrs.get('rec_units') or units[2:]    # if not set in attrs strip '1/'
            long_name_new = coord.attrs.get('rec_long_name')
        
        elif fft_type == 'temporal':
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or 't'             # default 'omega' -> 't'
                unit_new = coord.attrs.get('rec_units') or units[4:]    # if not set in attrs strip 'rad/'
            else:
                dim_new = coord.attrs.get('rec_dim') or 't'             # default: 'f' -> 't'
                unit_new = coord.attrs.get('rec_units') or 's'          # fefault: 'Hz' -> s (can't strip the '1/' from 'Hz')
            long_name_new = coord.attrs.get('rec_long_name')
        
        else:  # generic
            if angular_frequency:
                dim_new = coord.attrs.get('rec_dim') or dim.removeprefix('omega_')   # if not set in attrs strip 'omega_'
                unit_new = coord.attrs.get('rec_units') or units[4:]    # if not set in attrs strip 'rad/'
            else:
                dim_new = coord.attrs.get('rec_dim') or dim[2:]         # strip 'f_' if not already set in attributes
                unit_new = coord.attrs.get('rec_units') or units[2:]    # strip '1/' if not already set in attributes
            long_name_new = coord.attrs.get('rec_long_name')

    # rescale units to target units (this doesn't handle 'rad', handled separately by scale_rad)
    try:
        #scale_unit_factor = rescale_by_units(1, f'1/({units})', unit_new, debug=True)
        scale_unit_factor = rescale_by_units(
            data = 1,
            unit_old=f'1/({units})',
            unit_new = unit_new,
            angular_frequency=angular_frequency,
            debug=debug,
        )
        #print(f"Rescaling units from '1/({units})' to '{unit_new}' with scale factor {scale_unit_factor:.4e}.")
    except Exception as e:
        warnings.warn(
            f"With direction '{direction}' and type '{fft_type}':  {e}",
            RuntimeWarning,
            )
        scale_unit_factor = 1.0

    # # Set scaling factor for angular frequency
    # if angular_frequency:
    #     scale_rad = 2 * np.pi
    # else:
    #     scale_rad = 1.0

    # debugg:
    if debug:
        if fft_type == 'spatial':
            print(f"Auto-detected spatial coordinates for dim '{dim}' with units '{units}' in direction '{direction}'.")
        elif fft_type == 'temporal':
            print(f"Auto-detected temporal coordinates for dim '{dim}' with units '{units}' in direction '{direction}'. ")
        else:
            print(f"Could not auto-detect spatial or temporal coordinates for dim '{dim}' with units '{units}' in direction '{direction}'. ")  

        # set scaling to radians for spatial coordinates, no scaling for non-spatial coordinates
        
    # # calculate new coordinate

    data_new = fft_coord_data(n=n, dx=dx, direction=direction)


    # # scale by 2pi for angular frequency and apply unit conversion factor
    #data_new = scale_rad * scale_unit_factor * data_new  
    data_new = scale_unit_factor * data_new  

    
    attrs = {
        'units': unit_new,
        'rec_dim': dim, # original dim becomes reciprocal dim for when going back
        'rec_units': units,
    }

    if long_name_new is not None:
        attrs['long_name'] = long_name_new

    if 'long_name' in coord.attrs:
        attrs['rec_long_name'] = coord.attrs['long_name']
        
    coord_new = xr.DataArray(
        data_new,
        dims=dim_new,
        attrs=attrs
    )

    return coord_new

def fft_coord_data(
    n: int,
    dx: float,
    direction: str,
) -> np.ndarray:
    """
    Compute the 1D reciprocal space coordinate array for a FFT or inverse FFT.

    Returns a centered coordinate array in reciprocal space, scaled by the
    total length of the input array. For even n, forward and inverse grids
    are intentionally asymmetric to ensure correct round-trip reconstruction.

    Parameters
    ----------
    n : int
        Number of points in the original array.

    dx : float
        Spacing between points in the original array, in original space units.

    direction : str
        Direction of the transform. 'forward' computes the reciprocal space
        grid after fft, 'inverse' computes the grid after ifft.

    Returns
    -------
    coord_new : np.ndarray
        Reciprocal space coordinate array of length n, centered around zero.

    Raises
    ------
    ValueError
        If direction is not 'forward' or 'inverse'.

    Notes
    -----
    For even n, the forward and inverse grids differ by a half-pixel offset.
    This asymmetry is required for correct round-trip reconstruction and must
    not be changed.

    Assumes data was transformed with the shift convention used in fft_1d_data():
        ifftshift -> fft/ifft -> fftshift
    """
    
    if direction not in ['forward', 'inverse']:
        raise ValueError(f"Invalid direction '{direction}', options=['forward','inverse']")

    if n % 2 == 0:
        if direction == 'forward':
            data_new = np.linspace(-n / 2, n / 2 - 1, n) # integer center
        else:
            data_new = np.linspace(-(n - 1) / 2,(n - 1) / 2,n) # half-pixel offset
    else: # odd n: symmetric for both directions
        data_new = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) 
    
    return data_new / (n * dx) # scale by total length to get correct units in reciprocal space

def fft_xy(
    beam: xr.DataArray,
    direction: str = 'forward',
    angular_frequency: bool = True,
    label: str = None,
) -> xr.DataArray:
    """
    wrapper around fft_ND
    """
    if direction == 'forward':
        dims = ['x','y']
    else:
        dims = ['k_x','k_y']
    
    beam_out = fft_nd(beam,
        dims = dims,
        directions=direction,
        angular_frequencies=angular_frequency,
        label=label,
        )
    
    return beam_out

# calculate 2D fourier transform
def fft_xy_obs(da: xr.DataArray,
    direction: str = 'forward',
    label: str = None,
    ) -> xr.DataArray:
    """
    2D fourier transforms the first 2 dimensions of da

    forward (space -> reciprocal space):
    - fft: (x,y)[units] -> (k_x,k_y)[1/units]
    - assumes dims and coord to be ['x','y'] with units to be 'units' ex. 'm', 'mm', or 'px'
    inverse (reciprocal space -> space):
    - ifft: (k_x,k_y)[rad/units] -> (x,y)[units]
    - assumes dims and coord to be ['k_x','k_y'] with units to be 'rad/units' ex. 'rad/m', 'rad/mm', 'rad/px'
    
    
    Parameters
    ----------
    da : xr.DataArray
        Explanation of da.

    direction : str, default='forward', options={'forward', 'inverse'}
        'forward': space -> reciprocal space
        'inverse': reciprocal space ->  space

    Returns
    -------
    output : xr.DataArray
        DataArray with fourier transformed data, dimensions, coordinates, and units
    """

    # calculate fourier transform of data for reciprocal and spatial space (watch the magic order of ifftshift, fft2/ifft2, and fftshift to conserve sum)
    if direction == 'forward':
        dim_1 = 'x'
        dim_2 = 'y'
        # # FFT ishift / fft2 (sum conserved) / fftshfit
        data_new = np.fft.ifftshift(da.values)
        data_new = np.fft.fft2(data_new, norm='ortho')
        data_new = np.fft.fftshift(data_new)
    elif direction == 'inverse':
        dim_1 = 'k_x'
        dim_2 = 'k_y'
        # # iFFT ishift / ifft2 (sum conserved) / fftshfit
        data_new = np.fft.ifftshift(da.values)
        data_new = np.fft.ifft2(data_new, norm='ortho')
        data_new = np.fft.fftshift(data_new)
    else:
        raise ValueError(f"Invalid direction '{direction}', options=['forward','inversere']")

    # handle coordinates
    coord_1 = da.coords[dim_1]
    coord_2 = da.coords[dim_2]

    # size and spacing of coordinate
    n_1= np.size(coord_1.data)
    n_2= np.size(coord_2.data)
    dx_1 = pixel_size_coord(coord_1.data)
    dx_2 = pixel_size_coord(coord_2.data)

    # calculate coordinates for reciprocal and spatial space
    if direction == 'forward':
        # dimension 'x' -> 'k_x'
        dim_1_new = 'k_x'
        dim_2_new = 'k_y'
        # units: 'mm' -> 'rad/mm'
        unit_1_new = f'rad/{coord_1.units}'
        unit_2_new = f'rad/{coord_2.units}'
        # calculate reciprocal coordinate data
        coord_1_data_new = 2 * np.pi * np.fft.fftfreq(n_1, d=dx_1)
        coord_2_data_new = 2 * np.pi * np.fft.fftfreq(n_2, d=dx_2)
        coord_1_data_new = np.fft.fftshift(coord_1_data_new)
        coord_2_data_new = np.fft.fftshift(coord_2_data_new)
    elif direction == 'inverse':
        # dimension  'k_x' -> 'x'
        dim_1_new = 'x'
        dim_2_new = 'y'
        # units:  'rad/mm' -> 'mm' (strip 'rad/')
        unit_1_new = coord_1.units[4:].strip()
        unit_2_new = coord_2.units[4:].strip()
        # calculate spatial coordinate data
        coord_1_data_new = 2 * np.pi * np.fft.fftfreq(n_1, d=dx_1)
        coord_2_data_new = 2 * np.pi * np.fft.fftfreq(n_2, d=dx_2)
        coord_1_data_new = np.fft.fftshift(coord_1_data_new)
        coord_2_data_new = np.fft.fftshift(coord_2_data_new)

    else:
        raise ValueError(f"How did I even get here")

    # assigne name to 
    if label is None:
        label = da.attrs.get('label', da.name)  
    
    # handle beam attributes: copy and update label
    attrs_copy = da.attrs.copy()
    attrs_copy['label'] = label

    # create new DataArray
    da_2 = xr.DataArray(
        data_new,
        dims=[dim_1_new,dim_2_new],
        coords={
            dim_1_new: (dim_1_new, coord_1_data_new, {'units': unit_1_new}),
            dim_2_new: (dim_2_new, coord_2_data_new, {'units': unit_2_new}),
        },
        name=da.name,
        attrs = attrs_copy,
    )

    return da_2

# calculate phase shift for propagation over distance (Fresnel approximation)
def propagate(beam: xr.DataArray, distance: xr.DataArray, label = None, paraxial_aprox = False) -> xr.DataArray:
    """
    work in progress: cange from fct(da, value) -> fct(da, da_coord_value).

    Longer description if needed.

    Parameters
    ----------
    da : xr.DataArray
        DataArray with dimensions and coordinates ('k_x','k_y') and units 'rad/m' (or convertible to 'rad/m')

    paraxial_aprox : bool, default=False
        If True, use paraxial approximation (Fresnel approximation)

    Returns
    -------
    output : xr.DataArray
        DataArray with same dimensions and coordinates but updated data (phase shifted)
    """
    
    # validation: check if k_x and k_y dimensions and coordinates exist
    if 'k_x' not in beam.dims or 'k_y' not in beam.dims:
        raise ValueError(f"Dimensions 'k_x' and 'k_y' must exist. Found: {beam.dims}")

    if 'k_x' not in beam.coords or 'k_y' not in beam.coords:
        raise ValueError(f"Coordinates 'k_x' and 'k_y' must exist. Found: {beam.coords}")
    
    if 'wavelength' not in beam.coords:
        raise ValueError(f"Coordinates 'wavelength' must exist. Found: {beam.coords}")
    
    if not isinstance(distance, xr.DataArray):
            raise TypeError("distance_da must be an xr.DataArray")

    k_x = beam.coords['k_x']
    print(k_x)
    k_y = beam.coords['k_y']
    wl = beam.coords['wavelength']

    # convert units (carefull: handles treats 'rad/m' same as '1/m')
    k_x_scaled = rescale_coord_da(k_x, unit_new ='rad/m', angular_frequency=True)
    k_y_scaled = rescale_coord_da(k_y, unit_new ='rad/m', angular_frequency=True)
    wl_scaled = rescale_coord_da(wl, unit_new ='m')
    distance_scaled = rescale_coord_da(distance, unit_new ='m')


    # calculate wavenumber
    # Drop down to pure NumPy values but keep their shapes aligned via Xarray broadcasting structures
    # We use .variable to allow Xarray to calculate the 3D/4D grid shapes via dimension NAMES,
    # without carrying over the SI coordinate ticks that would clash with the original beam.
    k0 = 2 * np.pi / wl_scaled.variable

    # calculate phase shift: Non-Paraxial (Exact) Angular Spectrum
    if paraxial_aprox == False:
        kz = np.sqrt(k0**2 - k_x_scaled.variable**2 - k_y_scaled.variable**2) # uses da.coords and broadcasting -> 3D array: k(k0(wl), kx, ky) with N_k0(wl) x N_kx x N_ky
    
    # calculate phase shift: Fresnel Approximation (Paraxial)
    else: 
        kz = k0 - (k_x_scaled.variable**2 + k_y_scaled.variable**2) / (2 * k0)
    
    phase_shift = kz * distance_scaled.variable
    phase_factor = np.exp(1j * phase_shift)

    # apply phase shift to data (creates new beam object)
    beam_new = beam * phase_factor


    # Bring along the original distance coordinate axis
    # Since beam_new now expanded into a new dimension (e.g., 'z'), we attach the original unscaled distance to it.
    z_dim = distance.dims[0]
    beam_new = beam_new.assign_coords({z_dim: distance})

    # update label
    if label is not None:
        beam_new.attrs['label'] = label

    return beam_new

# calculate secondary coordinate: frequency from angular frequency
def append_coord_frequency(beam: xr.DataArray, dim: str = 'omega', units: str = 'Hz') -> xr.DataArray:
    """
    Add the cyclic frequency 'f' as a secondary coordinate on an angular frequency dimension.

    The engine works on the angular frequency ('omega'), 'f' is added for
    reading and plotting. The 2pi is handled by the angular aware unit conversion
    ('rad/s' -> 'Hz'), not by an explicit factor.

    Parameters
    ----------
    beam : xr.DataArray
        Beam with an angular frequency dimension.

    dim : str, default='omega'
        Name of the angular frequency dimension.

    units : str, default='Hz'
        Units of the new frequency coordinate.

    Returns
    -------
    beam : xr.DataArray
        Beam with the additional coordinate 'f'.

    Examples
    --------
    beam = append_coord_frequency(beam)

    beam = append_coord_frequency(
        beam,
        dim='omega',
        units='THz',
    )
    """
    # check the dimension exists
    if dim not in beam.coords:
        raise KeyError(f"Coordinate '{dim}' not found in the beam object.")

    coord_omega = beam.coords[dim]

    # convert 'rad/s' -> 'Hz', angular_frequency=True applies the 1/2pi
    values = rescale_by_units(
        data=coord_omega.values,
        unit_old=coord_omega.attrs.get('units'),
        unit_new=units,
        angular_frequency=True,
    )

    beam = append_coordinate(beam, name='f', dim=dim, data=values, units=units, long_name='f')

    return beam

# calculate secondary coordinate: wavelength from angular frequency
def append_coord_wavelength(beam: xr.DataArray, dim: str = 'omega', units: str = 'nm') -> xr.DataArray:
    """
    Add the wavelength as a secondary coordinate on an angular frequency dimension.

    The wavelength is calculated from the cyclic frequency (lambda = c0/f), so the
    dimension must be an absolute frequency axis. A baseband axis (centered at zero,
    as it comes out of an FFT of an envelope) gives 'inf' at zero and negative
    wavelengths below it, a warning is raised in that case.

    Parameters
    ----------
    beam : xr.DataArray
        Beam with an angular frequency dimension.

    dim : str, default='omega'
        Name of the angular frequency dimension.

    units : str, default='nm'
        Units of the new wavelength coordinate.

    Returns
    -------
    beam : xr.DataArray
        Beam with the additional coordinate 'wavelength'.

    Examples
    --------
    beam = append_coord_wavelength(beam)

    beam = append_coord_wavelength(
        beam,
        dim='omega',
        units='μm',
    )
    """
    # check the dimension exists
    if dim not in beam.coords:
        raise KeyError(f"Coordinate '{dim}' not found in the beam object.")

    coord_omega = beam.coords[dim]

    # convert to 'Hz' first, the 2pi is handled by the angular aware unit conversion
    frequency = rescale_by_units(
        data=coord_omega.values,
        unit_old=coord_omega.attrs.get('units'),
        unit_new='Hz',
        angular_frequency=True,
    )

    # warn about a baseband axis, the wavelength of a zero or negative frequency is not physical
    if np.any(frequency <= 0):
        warnings.warn(
            f"Dimension '{dim}' contains zero or negative frequencies, it looks like a baseband axis. "
            "The wavelength is only meaningful on an absolute frequency axis (add the carrier first).",
            RuntimeWarning,
        )

    # calculate wavelength in 'm', then convert to target units
    with np.errstate(divide='ignore'):
        wavelength = convert_frequency_2_wavelength(frequency)
    wavelength = rescale_by_units(wavelength, 'm', units)

    beam = append_coordinate(beam, name='wavelength', dim=dim, data=wavelength, units=units, long_name='λ')

    return beam

# calculate secondary coordinates for reciprocal space (angle and focus size)
def append_coord_theta(beam: xr.DataArray, axis='k_x') -> xr.DataArray:
    """Computes theta for a given axis ('k_x' or 'k_y') and adds it to the beam coordinates."""
    
    #Explicitly copy the object so modifications don't leak to the outer scope
    #beam = beam.copy(deep=False)
    
    # check if 'x' or 'y'
    if axis not in ['k_x', 'k_y']:
        raise ValueError("Axis must be 'k_x' or 'k_y'")

    # extract the suffix ('x' or 'y') by removing 'k_'
    suffix = axis[2:]
    # 
    coord_k_name = axis
    coord_theta_name = f'theta_{suffix}'
    #coord_theta_long_name = f'θ_{suffix}'
    coord_theta_long_name = f'$\\theta_{suffix}$' # italic and subscript

    # Ensure the k coordinate exists
    if coord_k_name not in beam.coords:
        raise KeyError(f"Coordinate '{coord_k_name}' not found in the beam object.")
    
    # check wavelength exists. Check: later maybe use either 'wavelength' or 'frequency'
    if 'wavelength' not in beam.coords:
        raise KeyError("Coordinate 'wavelength' not found in the beam object.")

    # get k coordinate
    coord_k = beam.coords[coord_k_name] # Note: difference to beam[coord_name]?  -> This also work on DS
    # rescale coordinate (if units = μrad/m -> rad/m')
    coord_k_scaled = rescale_coord_da(coord_k, unit_new ='rad/m', angular_frequency=True) # make new coord object

    # get wavelength coordinate
    coord_wl = beam.coords['wavelength']
    coord_wl_scaled = rescale_coord_da(coord_wl, unit_new ='m') # make new coord object

    # calculate theta in μrad
    # xarray automatically handles broadcasting (1D or 2D) based on wavelength shape (works for wavelength is single value or array)
    coord_theta = coord_k_scaled.variable * coord_wl_scaled.variable / (2 * np.pi) * 1e6 # to μrad
    
    # Clear any inherited attributes
    coord_theta.attrs = {}

    # set new attributes
    coord_theta.attrs['long_name'] = coord_theta_long_name
    coord_theta.attrs['units'] = 'μrad'

    beam = beam.assign_coords({coord_theta_name: coord_theta}) # make new beam object
    
    return beam

# calculate secondary coordinates for reciprocal space (angle and focus size)
def append_coord_focus_spatial(beam: xr.DataArray, axis='k_x') -> xr.DataArray:
    """Computes the focal plane spatial coordinate (x_focus or y_focus) for a given axis 
    ('k_x' or 'k_y') using 'wavelength' and 'focal_length' coordinates,  and adds it to the beam coordinates.
    """
    
    # check if 'x' or 'y'
    if axis not in ['k_x', 'k_y']:
        raise ValueError("Axis must be 'k_x' or 'k_y'")

    # extract the suffix ('x' or 'y') by removing 'k_'
    suffix = axis[2:]
    # 
    coord_k_name = axis
    coord_focus_name = f'{suffix}_focus'
    coord_focus_long_name = f"${suffix}_{{\\mathrm{{focus}}}}$" # {suffix} in italic, and 'focus' in text subscript

    # Ensure the k coordinate exists
    if coord_k_name not in beam.coords:
        raise KeyError(f"Coordinate '{coord_k_name}' not found in the beam object.")
    
    # check wavelength exists. Check: later maybe use either 'wavelength' or 'frequency'
    if 'wavelength' not in beam.coords:
        raise KeyError("Coordinate 'wavelength' not found in the beam object.")
    
    # check focal_length exists
    if 'focal_length' not in beam.coords:
        raise KeyError("Coordinate 'focal_length' not found in the beam object.")

    # get k coordinate
    coord_k = beam.coords[coord_k_name] # Note: difference to beam[coord_name]?  -> This also work on DS
    # rescale coordinate (if units = μrad/m -> rad/m')
    coord_k_scaled = rescale_coord_da(coord_k, unit_new ='rad/m', angular_frequency=True) # make new coord object

    # get wavelength coordinate
    coord_wl = beam.coords['wavelength']
    coord_wl_scaled = rescale_coord_da(coord_wl, unit_new ='m') # make new coord object

    # get focal length coordinate
    coord_fl = beam.coords['focal_length']
    coord_fl_scaled = rescale_coord_da(coord_fl, unit_new ='m') # make new coord object

    # calculate theta in μrad
    # xarray automatically handles broadcasting (1D or 2D) based on wavelength shape (works for wavelength is single value or array)
    coord_focus = coord_fl_scaled.variable * coord_k_scaled.variable * coord_wl_scaled.variable / (2 * np.pi) * 1e6 # to μm
    
    # Clear any inherited attributes
    coord_focus.attrs = {}

    # set new attributes
    coord_focus.attrs['long_name'] = coord_focus_long_name
    coord_focus.attrs['units'] = 'μm'

    beam_new = beam.assign_coords({coord_focus_name: coord_focus}) # make new beam object
    
    return beam_new

def append_secondary_rec_coordinates(da: xr.DataArray, wavelength: float, focal_length: float = None) -> xr.DataArray:
    """
    Short summary line.

    Longer description if needed.

    Parameters
    ----------
    wavelengh : float, units 'm'
        Wavelngth of the beam

    foacal_lengh : float, default='None', units 'm'
        Focal length of the lens, if None, only angle coordinates are calculated

    Returns
    -------
    output : float
        Explanation of the returned value.
    """

    # ToDo: 
    # 1) generalize to single coordinate (1D vs 2D), 
    # 2) specify case: f_x, theta, spot size
    # 3) adjust visualize accordingly
    
    #validation: check if first 2 dimensins are 'k_x' and 'k_y'
    if da.dims[:2] == ('k_x','k_y'):
        pass
    else:
        raise ValueError(f"dims {da.dims} must be ('k_x','k_y')")

    coord_1_data = da.coords['k_x'].data
    coord_2_data = da.coords['k_y'].data

    coord_1_units = da.coords['k_x'].units
    coord_2_units = da.coords['k_y'].units

    # convert units (carefull: handles treats 'rad/m' same as '1/m')
    coord_1_data = rescale_by_units(coord_1_data, coord_1_units, 'rad/m')
    coord_2_data = rescale_by_units(coord_2_data, coord_2_units, 'rad/m')

    # calculate angle (Check: conversion factor)
    angle_1 = wavelength * coord_1_data / (2 * np.pi)
    angle_2 = wavelength * coord_2_data / (2 * np.pi)

    # convert to from 'rad' -> 'μrad'
    angle_1 = angle_1 * 1e6
    angle_2 = angle_2 * 1e6

    # append new secondary coordinates
    da = append_coordinate(da,name='theta_x',dim='k_x',data=angle_1,units='μrad',long_name=r'$\theta_x$')
    da = append_coordinate(da,name='theta_y',dim='k_y',data=angle_2,units='μrad',long_name=r'$\theta_y$')

    if focal_length is not None:
        # calculate spatial coordinates at focus
        x_1 = focal_length * np.tan(angle_1 * 1e-6) # convert back to rad
        x_2 = focal_length * np.tan(angle_2 * 1e-6)

        # convert to from 'm' -> 'μm'
        x_1 = x_1 * 1e6
        x_2 = x_2 * 1e6

        # append new secondary coordinates
        da = append_coordinate(da,name='x_focus',dim='k_x',data=x_1,units='μm',long_name=r'x_{\text{focus}}')
        da = append_coordinate(da,name='y_focus',dim='k_y',data=x_2,units='μm',long_name=r'y_{\text{focus}}')

    return da

# names accepted as intensity or field, used for labelling only, never for physics
INTENSITY_NAMES = ('Intensity', 'Int', 'I')
FIELD_NAMES = ('E-Field', 'E_field', 'Efield', 'E')

# convert from Intensity to E-Field
def Int_to_Efield(
    da: xr.DataArray,
    n: float = 1.0,
    units_out: str = 'V/m',
    debug: bool = False,
) -> xr.DataArray:
    """
    Convert an intensity beam into an electric field amplitude.

    The branch is chosen from the dimensionality of `attrs['units']`, not from
    the name, since the name is only a label. Any intensity unit ('W/cm²',
    'GW/cm²', 'W/m²', ...) is converted physically via

        E = sqrt(2 * I / (n * eps_0 * c0)),

    the inverse of the convention used throughout the package,
    I = 1/2 * n * eps_0 * c0 * |E|², so E is the peak amplitude of a complex
    envelope, not an RMS or instantaneous real field.

    Arbitrary units fall back to a plain sqrt() and keep their units. Any
    other physical unit raises, so a fluence in 'J/cm²' is never silently
    mistaken for an intensity.

    Parameters
    ----------
    da : xr.DataArray
        Beam holding an intensity, with the unit in `attrs['units']`.

    n : float, default=1.0
        Refractive index of the medium the intensity is defined in.

    units_out : str, default='V/m'
        Unit of the returned field, ex. 'MV/cm' or 'kV/cm'. Ignored for
        arbitrary units.

    debug : bool, default=False
        Print the unit conversion factors.

    Returns
    -------
    da_new : xr.DataArray
        Beam holding the field amplitude, with `name`, `units` and
        `long_name` updated.

    Examples
    --------
    Int_to_Efield(da=beam_I)

    beam_E = Int_to_Efield(
        da=beam_I,
        n=1.45,
        units_out='MV/cm',
    )
    """
    units_in = da.attrs.get('units')

    # intensity is real and non-negative, guard the sqrt against noise
    intensity = real_non_negative(da.values, name='Intensity')

    # physical branch: convert via SI, then to the requested field unit
    if units_compatible(units_in, 'W/m²'):
        intensity_si = rescale_by_units(intensity, units_in, 'W/m²', debug=debug)
        field_si = np.sqrt(2 * intensity_si / (n * eps_0 * c0))
        data = rescale_by_units(field_si, 'V/m', units_out, debug=debug)
        units_new = units_out

    # arbitrary branch: no physical scale, keep the units
    elif units_in in ARBITRARY_UNITS or units_in is None:
        data = np.sqrt(intensity)
        units_new = units_in

    # any other unit is one we must not guess at
    else:
        if units_compatible(units_in, 'J/m²'):
            hint = " This is a fluence, use 'set_peak_intensity' on it first."
        elif units_compatible(units_in, 'V/m'):
            hint = " This is already a field, did you mean 'Efield_to_Int'?"
        else:
            hint = ''
        raise ValueError(
            f"Can't convert units '{units_in}' to a field: neither an "
            f"intensity unit nor arbitrary units.{hint}"
        )

    # build the output, renaming only if the input carried an intensity name
    da_new = da.copy(data=data)
    da_new.attrs['units'] = units_new
    if da.name in INTENSITY_NAMES:
        da_new.name = 'E-Field'
        da_new.attrs['long_name'] = 'E-Field'
    else:
        warnings.warn(
            f"DataArray name '{da.name}' is not one of {INTENSITY_NAMES}, "
            f"'name' and 'long_name' are left unchanged.",
            RuntimeWarning,
        )

    return da_new

# convert from E-Field to Intensity
def Efield_to_Int(
    da: xr.DataArray,
    n: float = 1.0,
    units_out: str = 'W/cm²',
    debug: bool = False,
) -> xr.DataArray:
    """
    Convert an electric field amplitude into a cycle-averaged intensity.

    Inverse of `Int_to_Efield`, using the same convention

        I = 1/2 * n * eps_0 * c0 * |E|²,

    so that the two round trip. Any field unit ('V/m', 'MV/cm', ...) is
    converted physically, arbitrary units fall back to |E|² and keep their
    units, and any other physical unit raises.

    Parameters
    ----------
    da : xr.DataArray
        Beam holding a real or complex field amplitude, with the unit in
        `attrs['units']`.

    n : float, default=1.0
        Refractive index of the medium the field propagates in.

    units_out : str, default='W/cm²'
        Unit of the returned intensity, ex. 'GW/cm²' or 'W/m²'. Ignored for
        arbitrary units.

    debug : bool, default=False
        Print the unit conversion factors.

    Returns
    -------
    da_new : xr.DataArray
        Beam holding the intensity, with `name`, `units` and `long_name`
        updated.

    Examples
    --------
    Efield_to_Int(da=beam_E)

    beam_I = Efield_to_Int(
        da=beam_E,
        n=1.45,
        units_out='GW/cm²',
    )
    """
    units_in = da.attrs.get('units')

    # |E|² = E * conj(E), already real and non-negative for real and complex input
    abs_E_sq = np.abs(da.values) ** 2

    # physical branch: scale |E|² by the squared unit factor, then to SI
    if units_compatible(units_in, 'V/m'):
        # the unit factor applies to E, so it enters |E|² squared. It is a
        # positive real, so it needs no conjugate of its own
        scale_field = rescale_by_units(1.0, units_in, 'V/m', debug=debug)
        intensity_si = 0.5 * n * eps_0 * c0 * abs_E_sq * scale_field ** 2
        data = rescale_by_units(intensity_si, 'W/m²', units_out, debug=debug)
        units_new = units_out

    # arbitrary branch: no physical scale, keep the units
    elif units_in in ARBITRARY_UNITS or units_in is None:
        data = abs_E_sq
        units_new = units_in

    # any other unit is one we must not guess at
    else:
        if units_compatible(units_in, 'W/m²'):
            hint = " This is already an intensity, did you mean 'Int_to_Efield'?"
        else:
            hint = ''
        raise ValueError(
            f"Can't convert units '{units_in}' to an intensity: neither a "
            f"field unit nor arbitrary units.{hint}"
        )

    # build the output, renaming only if the input carried a field name
    da_new = da.copy(data=data)
    da_new.attrs['units'] = units_new
    if da.name in FIELD_NAMES:
        da_new.name = 'Intensity'
        da_new.attrs['long_name'] = 'Intensity'
    else:
        warnings.warn(
            f"DataArray name '{da.name}' is not one of {FIELD_NAMES}, "
            f"'name' and 'long_name' are left unchanged.",
            RuntimeWarning,
        )

    return da_new

# --- helper functions ---






# test and debugg
if __name__ == "__main__":
    import laser_beam as lb
  
    import matplotlib.pyplot as plt

    # --- Define Beam ---
    beam_nf_I = lb.create_beam_xy(
        type="Gauss",
        label="Near Field",
        name = "Intensity",
        units = "arb.u.",
        func_params={
            'width_x': 1,
            'width_y': 1,
        },
        axis_unit="mm",
        axis_pixelsize=0.05,
        axis_x_N=101,
        axis_y_N=101,
    )

    beam_nf_I = lb.add_singleton_dim(beam_nf_I,
        dim = 'wavelength',
        value = 1030,
        units = 'nm',
        long_name = 'λ',
    )

    distance = lb.create_coord_da(
        values =100, 
        dim = 'z', 
        units= 'mm', 
        long_name = 'Propagation',
    )

    


    # --- Calculations ---
    # convert from Intensity to E-Field
    beam_nf_E = Int_to_Efield(beam_nf_I)

    # calculate far-field by fourier transform
    beam_ff_E = fft_xy(beam_nf_E,label="Far-Field")
    # append secondary coordinates to far-field (angle and focus size)

    beam_ff_E = lb.add_singleton_dim(beam_ff_E,
        dim = 'focal_length',
        value = 100,
        units = 'mm',
    )
    # ToDo: fix
    #beam_ff_E = append_secondary_rec_coordinates(beam_ff_E,wavelength=1030e-9,focal_length=100-3)
    beam_ff_E = append_coord_theta(beam_ff_E, axis='k_x')
    beam_ff_E = append_coord_theta(beam_ff_E, axis='k_y')
    beam_ff_E = append_coord_focus_spatial(beam_ff_E, axis='k_x')
    beam_ff_E = append_coord_focus_spatial(beam_ff_E, axis='k_y') 
    
    # convert from E-Field to Intensity
    beam_ff_I = Efield_to_Int(beam_ff_E)
    
    # propagate far-field over distance
    beam_ff_E_2 = propagate(beam_ff_E, distance, label='Propagation')
    
    # calculate near-field by inverse fourier transform
    beam_nf_E_2 = fft_xy(beam_ff_E_2,direction='inverse',label='Propagated')
    beam_nf_I_2 = Efield_to_Int(beam_nf_E_2)



    # --- Figures ---

    fig,ax = plt.subplots(2, 3,figsize=(12,6))

    lb.plot_2D(beam_nf_I, ax=ax[0,0])
    lb.plot_2D(beam_ff_I, ax=ax[0,1])
    lb.plot_2D(beam_nf_I_2, ax=ax[0,2])
    
    lb.plot_2D(beam_nf_E, ax=ax[1,0])
    lb.plot_2D(beam_ff_E, ax=ax[1,1],
        x='x_focus',
        y='theta_y'
    )
    #ax[1,1].set_aspect('equal')
    ax[1,1].set_box_aspect(1)

    lb.plot_2D(beam_nf_E_2, ax=ax[1,2])


    plt.tight_layout()
    plt.show()

