"""
Docstring for laser_beam.create
"""
import numpy as np
import xarray as xr


from scipy.ndimage import gaussian_filter

# import all functions from all modules in laser_beam
from laser_beam.utils import gauss_2D, supergauss_round_2D, supergauss_square_2D, square_2D, ellipse_2D, serrated_aperture, squircle_2D
from laser_beam.utils import gauss_1D, supergauss_1D, tophat_1D, sinusoid_1D, hyperbola_1D, poly_1D
from laser_beam.utils import rescale_by_units, pixel_size_coord
from laser_beam.constants import c0, eps_0

# the field conversion and the FFT live in propagate.py, which does not import
# this module, so the dependency is one way
from laser_beam.propagate import Int_to_Efield, fft_1d

#from laser_beam.utils import convert_wavelength_2_frequency
#from laser_beam.visualize import plot_2D

__all__ = ['create_beam_1D','create_beam_xy','create_beam_2D',
           'make_pulsed_beam',
           'add_noise',
           'get_da_coord_dict',
           ]

# create beam with 2 dimensions
def create_beam_1D(
    label: str = "My Laser Beam",
    type = "Gauss",
    function = None,
    func_params = {},

    name = "Intensity",
    units = "arb.u.",

    axis_N: int = 100,
    axis_unit: str = "px",
    axis_pixelsize: float = 1.0,
    axis_long_name: str = None,
    dim = 'x',      
    ) -> xr.DataArray:
    """
    Parameters
    ----------

    type : str, default 'Gauss', options {'Gauss'}.
        Identifier for the 2D profile generatorr

    dim : str, default 'x'
        Name of the  dimension in the xarray object.

    Example:
    beam = create_beam_1D(type = 'Gauss', func_params={'width': 2})
    """

    # Define coordinate arrays
    axis = axis_pixelsize * (np.arange(axis_N) - (axis_N - 1) / 2)

    # calculate data based on type
    if type == 'Gauss':
        data = gauss_1D(axis, **func_params)
    elif type == 'SuperGauss':
        data = supergauss_1D(axis, **func_params)
    elif type == 'TopHat':
        data = tophat_1D(axis, **func_params)
    elif type == 'Cosine':
        data = sinusoid_1D(axis, **func_params)
    elif type == 'Hyperbola':
        data = hyperbola_1D(axis, **func_params)
    elif type == 'Poly':
        data = poly_1D(axis, **func_params)

    elif type == 'Custom':
        if not callable(function):
            raise TypeError("'function' must be callable for Custom type")
        data = function(axis, **func_params)
    else:
        raise ValueError(f"Unknown beam type: {type}")
    
    coord_attrs = {'units': axis_unit}
    if axis_long_name is not None:
        coord_attrs['long_name'] = axis_long_name
        
    beam = xr.DataArray(
        data,
        dims=[dim,],
        coords={
            dim: (dim, axis, coord_attrs), # {'coordinate name': (dimension name, values, metadata(ex. long_name for axis label))}
        },
        name=name,
        attrs={'units': units,
               'label': label,
        },
    )
    return beam

# create beam with coordinates x and y
def create_beam_xy(
    type= "Gauss",
    label="My Beam",
    func_params = {},
    name = "Intensity",
    units = "arb.u.",
    axis_unit="px",
    axis_pixelsize=1.0,
    axis_x_N: int =100,
    axis_y_N: int =100,
    # wavelength: float = None,
    ) -> xr.DataArray:
    """
    Wrapper around create_beam_2D
    
    Parameters
    ----------
    
    type : str, default 'Gauss', options {'Gauss', 'SuperGaussRound', 'SuperGaussSquare', 'Elipse', 'Square', 'Squircle', 'SerratedAperture'}.
        Identifier for the 2D profile generatorr

    wavelength
    """
    

    beam = create_beam_2D(
        label = label,
        type = type,
        func_params = func_params,
        name = name,
        units = units,
        axis_1_N = axis_x_N,
        axis_2_N = axis_y_N,
        axis_1_unit = axis_unit,
        axis_2_unit = axis_unit,
        axis_1_pixelsize = axis_pixelsize,
        axis_2_pixelsize =axis_pixelsize,
        dim_1 = 'x',        
        dim_2 = 'y',
        dim_1_label = '$x$',
        dim_2_label = '$y$',
    )


    return beam

# create beam with 2 dimensions
def create_beam_2D(
    label: str = "My Laser Beam",
    type = "Gauss",
    func_params = {},

    name = "Intensity",
    units = "arb.u.",

    axis_1_N: int = 100,
    axis_2_N: int = 100,
    axis_1_unit: str = "px",
    axis_2_unit: str = "px",
    axis_1_pixelsize: float = 1.0,
    axis_2_pixelsize: float = 1.0,
    dim_1 = 'x',       
    dim_2 = 'y',
    dim_1_label = None,
    dim_2_label = None,
    ) -> xr.DataArray:
    """
    Parameters
    ----------

    type : str, default 'Gauss', options {'Gauss', 'SuperGaussRound', 'SuperGaussSquare', 'Ellipse', 'Square', 'SeratedAperture'}.
        Identifier for the 2D profile generatorr

    dim_1 : str, default 'x'
        Name of the first spatial dimension in the xarray object (many functions expect 'x').

    dim_2 : str, default 'y'
        Name of the second spatial dimension in the xarray object (many functions expect 'y').
    """

    # Define coordinate arrays
    # define x and y axis
    axis_1 = axis_1_pixelsize * (np.arange(axis_1_N) - (axis_1_N - 1) / 2)
    axis_2 = axis_2_pixelsize * (np.arange(axis_2_N) - (axis_2_N - 1) / 2)

    # create meshgrid
    X, Y = np.meshgrid(axis_1, axis_2,indexing='ij')  # note the indexing='ij' for x,y order

    # calculate data based on type
    if type == "Gauss":
        data = gauss_2D(X, Y, **func_params)
    elif type == "SuperGaussRound":
        data = supergauss_round_2D(X, Y, **func_params)
    elif type == "SuperGaussSquare":
        data = supergauss_square_2D(X, Y, **func_params)
    elif type == "Ellipse_2D":
        data = ellipse_2D(X,Y,**func_params)
    elif type == "Square": # ToDo: decide naming 'Square' vs 'Rectangular'
        data = square_2D(X,Y,**func_params)
    elif type == "Squircle":
        data = squircle_2D(X,Y, **func_params)
    elif type == "SerratedAperture":
        data = serrated_aperture(X,Y,**func_params)
    else:
        raise ValueError(f"Unknown beam type: {type}")
    
    # define your base coordinate dictionaries
    coord_1_attrs = {'units': axis_1_unit}
    coord_2_attrs = {'units': axis_2_unit}

    # conditionally add 'long_name' if the labels are provided
    if dim_1_label is not None:
        coord_1_attrs['long_name'] = dim_1_label

    if dim_2_label is not None:
        coord_2_attrs['long_name'] = dim_2_label

    # assemble the coords mapping
    coords_dict = {
        dim_1: (dim_1, axis_1, coord_1_attrs),
        dim_2: (dim_2, axis_2, coord_2_attrs),
    }
    
    # create the beam DataArray
    beam = xr.DataArray(
        data,
        dims=[dim_1, dim_2],
        coords=coords_dict,
        name=name,
        attrs={'units': units,
               'label': label,
        },
    )
    return beam


# combine a spatial and a temporal profile into a pulsed beam E(x, y, omega)
def make_pulsed_beam(
    beam_xy: xr.DataArray,
    beam_t: xr.DataArray,
    wavelength: float,
    energy: float = None,
    label: str = 'Pulsed beam',
    ) -> xr.DataArray:
    """
    Build a pulsed beam E(x, y, omega) from a spatial and a temporal profile.

    The two inputs are intensity profiles, as produced by create_beam_xy and
    create_beam_1D. They are converted to a field amplitude, multiplied into a
    separable E(x, y, t), and transformed onto the *absolute* angular frequency
    axis that propagate_nonlinear expects, with the carrier on the centre bin
    of the grid - the bin that solver reads back as its reference frequency.

    Only the shape of the two profiles is used, their units are not carried:
    the absolute scale comes from `energy`, which makes the result a real
    E-field in 'V/m', a fully defined beam. That field is the one in vacuum;
    what happens to it inside a medium is the propagator's business, told by
    its index_in=. Without an energy the result is a shape in 'arb.u.', which
    is enough to plot but not to propagate nonlinearly.

    The time step of `beam_t` sets the frequency span and its length sets the
    resolution, so a narrowband pulse needs a long time window to give the
    spectrum enough bins - that, rather than the pulse duration, is what sets
    the sample count.

    Parameters
    ----------
    beam_xy : xr.DataArray
        Spatial intensity profile with dimensions 'x' and 'y'.

    beam_t : xr.DataArray
        Temporal intensity profile with dimension 't'. The grid must be
        uniform, and its coordinate a time.

    wavelength : float
        Carrier wavelength in 'm'.

    energy : float, default=None
        Pulse energy in 'J', in vacuum. None leaves the beam in arbitrary
        units.

    label : str, default='Pulsed beam'
        Label carried on the returned beam.

    Returns
    -------
    output : xr.DataArray
        Complex field with dimensions ('x', 'y', 'omega'), omega absolute in
        'rad/s', in 'V/m' when an energy was given.

    Examples
    --------
    make_pulsed_beam(beam_xy, beam_t, wavelength=800e-9, energy=5e-6)

    beam = make_pulsed_beam(
        beam_xy=beam_xy,
        beam_t=beam_t,
        wavelength=800e-9,
        energy=5e-6,
        label='Input',
    )
    """
    # validate the dimensions, they are what makes the product separable
    for dim in ('x', 'y'):
        if dim not in beam_xy.dims:
            raise ValueError(
                f"beam_xy needs the dimensions 'x' and 'y', found "
                f"{tuple(beam_xy.dims)}."
            )
    if 't' not in beam_t.dims:
        raise ValueError(
            f"beam_t needs the dimension 't', found {tuple(beam_t.dims)}."
        )

    # intensity -> field amplitude, separately in space and in time
    field_xy = Int_to_Efield(beam_xy)
    field_t = Int_to_Efield(beam_t)

    # separable product, xarray broadcasts on the dimension names
    field_xyt = (field_xy * field_t).transpose('x', 'y', 't')
    field_xyt.name = 'E-Field'
    units_field = 'arb.u.'

    # set the absolute scale from the energy, using the vacuum intensity
    # I = eps0 c |E|^2 / 2. done in the time domain, where the intensity lives
    if energy is not None:
        d_volume = 1.0
        for dim, unit_si in (('x', 'm'), ('y', 'm'), ('t', 's')):
            coord = field_xyt.coords[dim]
            d_volume *= pixel_size_coord(
                rescale_by_units(coord.values, coord.attrs['units'], unit_si))

        int_sum = float(np.sum(np.abs(field_xyt.values) ** 2))
        if int_sum <= 0:
            raise ValueError(
                "The profiles carry no energy, the scale cannot be set."
            )
        energy_now = eps_0 * c0 / 2 * int_sum * d_volume
        field_xyt = field_xyt * np.sqrt(energy / energy_now)
        units_field = 'V/m'

    field_xyt.attrs = {'units': units_field, 'label': label}

    # to the frequency domain, angular so the axis comes back as 'omega' in
    # 'rad/s'. the transform is unitary, so the scale set above survives it
    beam_w = fft_1d(field_xyt, dim='t', angular_frequency=True, label=label)

    # the axis comes back as a baseband offset, add the carrier to make it
    # absolute. on an absolute axis the beam is self describing, which is what
    # lets propagate_nonlinear work without being told a carrier
    coord = beam_w.coords['omega']
    output = beam_w.assign_coords(
        omega=('omega', coord.values + 2 * np.pi * c0 / wavelength,
               dict(coord.attrs)))
    return output


ValUnit = tuple[float, str]  # (size, unit)

# add noice
def add_noise(
    beam: xr.DataArray,
    label: str = None,
    amplitude: float = 0.1,
    amplitude_type: str = "relative",
    **dim_grain_size, #: ValUnit
    ) -> xr.DataArray:
    """
    return new 'noisy' dataarray (beam)

    Parameters:
        da (xr.Datarray): Input beam to derive shape and pixel size
        amplitude (float): Amplitude of the noise
        amplitude_type (str): "absolute" for same noise level everywhere, "relative" for noise relative to the input beam's intensity
        dim_grain_size (ValUnit=[float, string], optional): ex.: x=(2, 'cm') for each dimension, Grain size as value unit pair, defaults to pixel size 

    Returns:
        da: New da with noise added

    Example:
        beam_noise = add_noise(beam, x=(1, 'mm'), y=(1,'mm'))
        beam_noise = add_noise(beam, x=(1, 'mm'), f=(5,'THz'))
    """

    # validation:
    if amplitude_type not in {"absolute", "relative"}:
        raise ValueError(f"Amplitude type '{amplitude_type}' not supported")

    # grain size: Build sigma list aligned to da.dims
    sigmas = []
    for dim in beam.dims:
        if dim not in dim_grain_size:
            sigmas.append(0)  # no filtering for unspecified dims
        else:
            size, unit = dim_grain_size[dim]
            if size < 0:
                raise ValueError(f"Grain size must be positive for dim '{dim}', got {size}")
            
            # convert to coordinate units
            size = rescale_by_units(size, unit, beam[dim].attrs.get('units'))
            
            # get pixel size
            pixel_size = pixel_size_coord(beam.coords[dim])

            # normalize to pixel size
            size_px = size / pixel_size

            # add to grain size array
            sigmas.append(size_px)

    # noise
    noise = np.random.normal(0, 1, beam.shape)

    # add noise (does nothing with sigma=0, 'white' noise)
    noise = gaussian_filter(noise, sigma=sigmas)

    # Normalize back to std = 1 (after gaussian filter)
    noise_std = np.std(noise)
    if noise_std != 0: # catch devision by 0
        noise = noise / np.std(noise)

    # Determine amplitude
    if amplitude_type == "absolute":
        noise = noise * amplitude
    elif amplitude_type == "relative":
        # Check what to do if values < 0 (fringe case)
        amplitude_envelope = amplitude * beam.values / beam.values.max()
        noise = noise * amplitude_envelope

    # copy beam instance (get all attributes and coordinates)
    beam_new = beam.copy()

    # reasign values
    beam_new.values = beam.values + noise

    # add label if set
    # set label of new beam
    if label is not None:
        beam_new.attrs["label"] = label

    return beam_new
# --- helper fcts

# get coordinate info as dictionary, more readable, 
def get_da_coord_dict(da: xr.DataArray) -> dict:
    coord_dict = {}

    # loop through coordinates
    for name, coord in da.coords.items():
        data = coord.values

        # check if equal spacing
        diffs = np.diff(data.astype(float))
        equal_spacing = bool(np.allclose(diffs, diffs[0], rtol=1e-5, atol=0))

        # write dictionary
        coord_dict[name] = {
            **coord.attrs,
            "data": data,
            "dims": coord.dims,        # tuple of associated dim(s)
            "n":    len(data),
            "delta":   float(diffs[0]) if equal_spacing else None,
            "equal_spacing": equal_spacing,
        }

    return coord_dict

if __name__ == "__main__":
    # test laser_beam.create module
    print("Testing laser_beam.create module...")

    import laser_beam as lb
    import matplotlib.pyplot as plt

    def my_weird_beam(x, a=1, b=1):
        return b* np.cos(a*x)/x

    beam_1D = create_beam_1D(
        label = 'Voltage Distribution',
        type = 'Cosine',
        func_params={
            'omega': 0.1,
        }
    )

    lb.plot_1D(
        beam_1D,
        legend_show=False)

    beam = create_beam_xy(
        type="Squircle",
        label="Test Rounded Polygone ",
        func_params={
            'width_x': 4,
            'width_y': 4,
            'radius': 1,
            # 'orientation': 20,
            # 'x0': 1,
            # 'inverted': True,
        },
        axis_unit="mm",
        axis_pixelsize=0.1,
    )
    beam_coord_dict = get_da_coord_dict(beam)
    print(f'{beam_coord_dict}')
    
    # lb.plot_2D(beam)

    #print(beam)

    plt.tight_layout()
    plt.show()