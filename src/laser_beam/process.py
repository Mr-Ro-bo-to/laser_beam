
import warnings

import numpy as np
import pint
import xarray as xr
from scipy.ndimage import gaussian_filter, uniform_filter

from laser_beam.units import ureg
from laser_beam.utils import rescale_by_units, pixel_size_coord, set_statistics
from laser_beam.utils import compare_grids, combine_units
from laser_beam.utils import ARBITRARY_UNITS
from laser_beam.visualize import add_rectangle_overlay

__all__ = [
    'crop', 'cross_section',
    'beam_arithmetic',
    'combine_beams',
    'integrate', 'normalize',
    'set_energy', 'set_peak_intensity',
    'smooth', 'add_noise',
    ]

# crop laser beam along given dimensions and ranges
def crop(beam,
    label = None,
    overlay_add=True,
    overlay_label = None,
    calc_statistics=True,
    **kwargs):
    """
    Crop an xarray object along multiple dimensions with unit awareness.

    add overlay to source (optionally): used for visualizaion 
    
    Example: crop(da, wavelength=(400, 700, 'nm'), x=(0, 5, 'cm'))
    """
    # make copy of beam for output
    beam_out = beam.copy()
    beam_out.attrs = dict(beam.attrs)

    # remove existing overlays, not relevant for new beam
    beam_out.attrs.pop("overlays", None)
    
    # overlay: collect dimension ranges here
    overlay_dims = {}
    

    for dim, params in kwargs.items():
        #print(f"  {dim}: {params}")
        # unpack params

        params = tuple(params)
        # (start, stop, unit)
        if len(params) == 3:
            start, stop, unit = params
            center = False
        # (start, stop, unit, 'center')
        elif len(params) == 4:
            start, stop, unit, center_str  = params
            if center_str == 'center':
                center = True
            else:
                raise ValueError(f"Params for '{dim}' must be (start, stop, 'unit', 'center') but got ({start}, {stop}, '{unit}', '{center_str}')")                  
        else:
            raise ValueError(f"Params for '{dim}' must be (start, stop, unit) or (start, stop, 'unit', 'center')  but got ({start}, {stop}, '{unit}', '{center_str}')")

        if dim not in beam.dims:
            raise ValueError(f"Dimension '{dim}' not found in the xarray object.")
        
        # check unit compatibility
        if unit == beam.coords[dim].units:
            # print(f"unit match for dimension '{dim}': {unit}")
            pass
        else:
            start = rescale_by_units(start, unit, beam.coords[dim].units)
            stop = rescale_by_units(stop, unit, beam.coords[dim].units)
            # print(f"converted units for dimension '{dim}': {unit} -> {beam.coords[dim].units}")

        # print(f"Cropping dimension '{dim}' from {start} to {stop} {beam.coords[dim].units}")

        # ToDo: handle if range is larger than coordinate axis
        # ToDo: handle reversed ranges

        # crop:
        beam_out = beam_out.sel(
            {dim: slice(start, stop)}
        )

        # shift coordinate axis so midpoint becomes zero
        if center:
            coord = beam_out[dim].values
            midpoint = (coord[0] + coord[-1]) / 2
            beam_out[dim] = beam_out[dim] - midpoint
            beam_out[dim].attrs['center_offset'] = float(midpoint)

        # calculate statistics:
        if calc_statistics:
            beam_out = set_statistics(beam_out)

        # set label of new beam
        if label is None:
            beam_out.attrs["label"] = f"{beam.attrs['label']}: cropped"

        else:
            beam_out.attrs["label"] = label
        
    
        # overlay: store overlay info per dimension
        overlay_dims[dim] = {
            "start": start,
            "stop": stop,
            "units": beam.coords[dim].units,
        }

    # append overlay to input beam
    if overlay_add == True:

        if overlay_label is None:
            overlay_label = f"{beam_out.attrs.get('label')}"

        # add overlay meta data to da, use default style
        add_rectangle_overlay(beam, 
            overlay_dims = overlay_dims, 
            label = overlay_label,
        )

    return beam_out


# reduce/project along one dimesion using certain range
def cross_section(
    beam: xr.DataArray,
    method: str ="mean",
    label=None,
    overlay_add=True,
    overlay_label=None,
    calc_statistics = True,
    **kwargs
):
    """
    Make a cross-section of a DataArray along one dimension within a specified range.

    Parameters
    ----------
    method : str, default='mean', options='mean','sum'
        Explanation of method

    Note
    ----------
    define dimension for cross section in **kwars
    x=(-4, 4, 'cm') <-> dim=(start, stop, unit)

    Example
    ----------
        cross_section(da, x=(-4, 4, 'cm'), method="mean")
    """
    
    # --- Step 1: validate kwargs ---
    if len(kwargs) == 0:
        raise ValueError("No dimension specified. Provide one dimension like x=(start, stop, unit).")
    
    if len(kwargs) > 1:
        raise ValueError("Only one dimension can be reduced at a time.")
    
    # extract dimension and params
    dim, params = next(iter(kwargs.items())) # such syntax, wow, 

    # validate params
    if not isinstance(params, (tuple, list)) or len(params) != 3:
        raise ValueError(
            f"Expected (start, stop, unit) for dimension '{dim}', got {params}"
        )
    
    start, stop, unit = params

    # validate dimension exists
    if dim not in beam.dims:
        raise ValueError(f"Dimension '{dim}' not found in DataArray.")

    #print(f"Cross section: '{dim}' from {start} to {stop} {unit} using '{method}'")

    # --- Step 2: copy input (same pattern as crop) ---
    da_out = beam.copy()
    da_out.attrs = dict(beam.attrs)

    # remove existing overlays, not relevant for new beam
    da_out.attrs.pop("overlays", None)

    # --- Step 3: unit handling ---
    coord = beam.coords[dim]

    if not hasattr(coord, "units"):
        raise AttributeError(f"Coordinate '{dim}' has no 'units' attribute.")

    coord_unit = coord.units

    if unit == coord_unit:
        # print(f"Unit match for dimension '{dim}': {unit}")
        pass
    else:
        start = rescale_by_units(start, unit, coord_unit)
        stop = rescale_by_units(stop, unit, coord_unit)
        print(f"Converted units for '{dim}': {unit} -> {coord_unit}")

    #print(f"Selecting range {start} to {stop} {coord_unit} along '{dim}'")

    # --- Step 4: slice ---
    da_sel = da_out.sel({dim: slice(start, stop)})

    # --- Step 5: reduction ---
    if method == "mean":
        beam_cross_section = da_sel.mean(dim=dim)
    elif method == "sum":
        beam_cross_section = da_sel.sum(dim=dim)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'mean' or 'sum'.")
    
    # calculate statistics:
    if calc_statistics:
        beam_cross_section = set_statistics(beam_cross_section)

    # set label of new beam
    if label is None:
        beam_cross_section.attrs["label"] = f"{beam.attrs['label']}: cross section"

    else:
        beam_cross_section.attrs["label"] = label


    # append attributes describing reduction 
    beam_cross_section.attrs["cross section"] = {
        "dim": dim,
        "start": start,
        "stop": stop,
        "units": coord_unit,
        "method": method,
    }
        # --- Step 6: add overlay to original DataArray ---
    if overlay_add:
        # add overlay attribute if not there yet
        if "overlays" not in beam.attrs:
            beam.attrs["overlays"] = []

        # set dimensions
        overlay_dims = {}

        overlay_dims[dim] = {
            "start": start,
            "stop": stop,
            "units": coord_unit,
        }
        
        if overlay_label is None:
            overlay_label = f"{beam_cross_section.attrs.get('label')}"

        # add overlay meta data to da, use default style
        add_rectangle_overlay(beam, 
            overlay_dims = overlay_dims, 
            label = overlay_label,
        )

    return beam_cross_section 

# def apply_coordinate_center_shift(da, dim):
#     """Shift coordinate so the midpoint of dim becomes zero."""
#     coord = da[dim].values
#     midpoint = (coord[0] + coord[-1]) / 2
#     da[dim] = da[dim] - midpoint
#     # propagate to attrs if you store the physical offset
#     da[dim].attrs['center_offset'] = float(midpoint)
#     return da

def integrate(
    beam: xr.DataArray,
    dims: list[str] | None = None,
    unit: str | None = None,
    angular_frequency: bool = False, 
    ):

    """
    Integrate the beam over specified dimensions, taking into account pixel sizes and units.

    Decide:
    - handle 'arb.u.' units (return sum or raise error?)
    - handle angular units (ex. 'rad/s' for frequency)
    """
    
    # --- validate dims ---

    # get all dimensions with size > 1 if dims is None
    if dims is None:
        dims = [d for d in beam.dims if beam.sizes[d] > 1]
    else:
        # check that all specified dims are in beam.dims
        missing_dims = set(dims) - set(beam.dims)
        if missing_dims:
            raise ValueError(f"Dimensions {missing_dims} not found in DataArray: {beam.dims}")
        
        # check for singleton dimensions (size = 1)
        singleton = [d for d in dims if beam.sizes[d] == 1]
        if singleton:
            raise ValueError(
                f"Cannot integrate over singleton dimension(s) {singleton}: "
                "pixel size is undefined for a single point."
            )
        
    # --- validate units ---
    beam_units = beam.attrs.get('units')
    if beam_units is None:
        raise ValueError("beam has no 'units' attribute")
    
    if beam_units in ARBITRARY_UNITS:
        raise ValueError(f"beam has arbitrary units '{beam_units}', cannot integrate")
    
    # --- calculate pixel area and units ---
    pixel = ureg.Quantity(1.0, '')
    for dim in dims:
        coord = beam[dim]
        coord_units  = coord.attrs.get('units')

        # check if units attribute exists
        if coord_units is None:
            raise ValueError(f"Coordinate '{dim}' has no 'units' attribute")
        
        # check if units are not arbitrary
        if coord_units in ARBITRARY_UNITS:
            raise ValueError(f"coordinate '{dim}' has arbitrary units '{coord_units}', cannot integrate")
        
        # validate that coord_units is a valid physical units
        try:
            ureg.Unit(coord_units)
        except pint.errors.UndefinedUnitError as e:
            raise ValueError(f"Coordinate '{dim}' has invalid units '{coord_units}'") from e
        
        # 'expand' pixel size by this dimension 
        pixel = pixel * ureg.Quantity(pixel_size_coord(coord), coord_units)

    # --- calculate integral ---
    # sum sum sum
    sum_values = beam.sum(dim=dims).values

    # combine sum with pixel area and units
    integral_qt = ureg.Quantity(sum_values, beam_units) * pixel

    # reduce units (ex. J/cm² * mm² = J * 10^-2)
    reduced = integral_qt.to_reduced_units()

    # dequantify: get magnitude and units as string
    integral_value = reduced.magnitude
    integral_units = str(reduced.units)

    # rescale to user-specified unit if given
    if unit is not None:
        integral_value = rescale_by_units(integral_value, integral_units, unit, angular_frequency)
        integral_units = unit

    return integral_value, integral_units



def normalize(
    beam: xr.DataArray,
    value: float,              
    units: str,                 # unit of the integral value, ex. 'mJ', 'J', 'W/cm²'
    dims: list[str] | None = None,
    angular_frequency: bool = False,
    label: str | None = None,
    ) -> xr.DataArray:

    """
    Scale values such that the integral gives the integral_value

    ToDo/Check: 
    - how to handle anything in angular units. Ex dim='w' with coordinate units = 'rad/s' but da.units 'J/Hz'
    - fix 'arb.u.' 
    """

    # make truely new instance of beam to not overwrite input object
    beam = beam.copy(deep=True)
    
    # remove singleton dimension (length = 1)
    beam = beam.squeeze()

    integral, _ = integrate(beam, dims=dims, unit=units, angular_frequency=angular_frequency)

    if np.size(integral) == 1:
        scaling_factor = value / integral
    else: 
        # ToDo handle case where integral returns multiple values
        raise ValueError(f"Integral returned multiple values {integral}, expected a single value.")
    
    beam.values = beam.values * scaling_factor

    if label is not None:
        beam.attrs['label'] = label

    return beam

    # # if dims argument not given, use all beam dimensions
    # if dims is None:
    #     dims = beam.dims
    
    # # get dims that are part of dims but not parts of beam.dims
    # missing_dims = set(dims) - set(beam.dims)

    # if missing_dims:
    #     raise ValueError(
    #         f" Dimensions {missing_dims} not found in Datarray: {beam.dims}"
    #     )
    

    # # initialize n-dim pixel area and unit
    # pixel_area = 1
    # pixel_units = ''

    # # loop through dimensions
    # for dim in dims:
    #     coordinate = beam[dim]
        
    #     # get pixel size of coordinate, raise error if not equaly spaced
    #     pixel_size_coordinate = pixel_size_coord(coordinate)
        
    #     pixel_area *= pixel_size_coordinate

    #     coord_units = coordinate.attrs['units']

    #     # validate coord_units is valid pint (unit library) unit
    #     try:
    #         ureg.Unit(coord_units)
    #     except Exception as e:
    #         raise ValueError(f"Coordinate '{dim}' has invalid units '{coord_units}': {e}")

    #     pixel_units = str(ureg.Unit(pixel_units) * ureg.Unit(coord_units))

    
    # # unit stuff

    # # units of input beam
    # units_input = beam.attrs['units']

    # # target units
    # if target_units is None:
    #     target_units = units_input
    
    # # if beam units = 'arb.u'
    # if units_input in ARBITRARY_UNITS:
    #     unit_combined = target_units
    # else:
    #     unit_combined = ureg.Unit(units_input) * ureg.Unit(pixel_units)

    # # units of the integral from units from beam.units and all coordiante.units (ex.: [Fluence] x [Area] = J/cm2 * cm2 = J)

    # # bit of pint unit magic:

    # # multiply unit pint unit objects
    

    # # create a quantity from this unit
    # q = ureg.Quantity(1.0,unit_combined)

    # # simplify
    # q = q.to_reduced_units()

    # scaling_units = q.magnitude
    # integral_units_input = str(q.units)

    # print(f"scaling factor during unit simplification from {unit_combined} -> {integral_units_input}: {scaling_units}")


    
    # # scaling factor: units of the integral of the input beam vs function argument
    # scaling_integral_units = rescale_by_units(scaling_units,integral_units_input, units)     # what have I done!


    
    # print(f'units of integral: {integral_units_input}')


    # print(f"pixel area: {pixel_area} in '{integral_units_input}'")

    
    # integral_input = beam.sum(dim=dims) * pixel_area * scaling_integral_units

    # scaling_integral = value / integral_input

    # beam = beam * scaling_integral

    # # rescale unit to value_target_units
    # beam = beam * rescale_by_units(1,beam.attrs['units'], target_units)
    # beam.attrs['units']= target_units

    # # check:
    # integral_output = beam.sum(dim=dims) * pixel_area * scaling_integral_units
    # print(f"Integral of the output {integral_output} '{units}'")

    # return beam


# ToDo: type hint for xarray
def set_energy(beam,
    energy,
    unit_energy,
    #unit_Fluence = "J/cm2",
    ):

    """
    
    """

    # validate dimensions
    
    # make truely new instance of beam to not overwrite input object
    beam = beam.copy(deep=True)

    # convert Energy to Joule
    energy = rescale_by_units(energy, unit_energy, 'J')

    # get x and y coordinate (checkes that they exists)
    coord_x = beam["x"]
    coord_y = beam["y"]

    # get pixel size (also checks equality)
    pixel_size_x = pixel_size_coord(coord_x)
    pixel_size_y = pixel_size_coord(coord_y)

    # convert to 'cm' (checks that coordinate unit needs to be unit of length)
    pixel_size_x = rescale_by_units(pixel_size_x,coord_x.attrs['units'],'cm')
    pixel_size_y = rescale_by_units(pixel_size_y,coord_y.attrs['units'],'cm')

    # pixel area
    pixel_area = pixel_size_x * pixel_size_y

    # normalization
    beam.values  = beam.values * energy / np.sum(beam.values) / pixel_area

    # set data array unit
    beam.attrs['units']='J/cm²' #\u00b2'

    return beam

# ToDo: type hint for xarray
def set_peak_intensity(beam,
    duration: float,
    duration_unit: float,
    name: str = 'Intensity',
    intensity_unit: str = 'GW/cm²',
    debug: bool = False,
    ):

    """calculate peak itensity for gaussian pulse of given duration"""

    # make truely new instance of beam so not overwrite input object
    beam = beam.copy(deep=True)

    # scaling factor for Fluence to SI (will fail if units are not compatible)
    scaling_fluence = rescale_by_units(1,beam.attrs['units'],'J/m²', debug=debug)

    # convert duration to SI (will fail if units are not compatible)
    duration = rescale_by_units(duration, duration_unit, 'second', debug=debug)

    # calculate: sqrt(4 * ln(2) / pi) ≈ 0.939437
    scaling_fl_2_int = np.sqrt(4 * np.log(2) / np.pi)

    # scale intensity from SI to target intensity units 
    scaling_intensiy = rescale_by_units(1,'W/m²', intensity_unit, debug=debug)

    # combine all scaling factors
    scaling_factor = scaling_fluence * scaling_fl_2_int * scaling_intensiy

    if debug:
        print(f"debugging 'set_peak_intensity': scaling factor: {scaling_factor}")

    # calculate peak intensity
    beam.values  = beam.values * scaling_factor / duration

    # set attributes
    beam.name = name
    beam.attrs['units']=intensity_unit

    return beam

# ToDo: add other operations
def beam_arithmetic(da: xr.DataArray, operation: str, operand: float = None, label: str = None) -> xr.DataArray:
    """
    Perform arithmetic operation on the data of an xarray DataArray and update the label.
    

    """
    # perform operation
    if operation == 'normalize_peak':
        if operand is None:
            operand = 1 
        data_new = operand * da.values / np.max(da.values)
    else:
        raise ValueError(f"Unsupported operation '{operation}'. Use 'normalize_peak'.")
    
    # new data array
    da_new = da.copy(data=data_new)
    if label is not None:
        da_new.attrs['label'] = label
    
    return da_new

# --- arithmetic between two beams ---

# attributes that describe the operands and are stale for their combination
_STALE_ATTRS_COMBINE = ('center', 'spread', 'fit_results', 'func_params', 'overlays')

# combine two beams arithmetically, resolving units and checking grids
def combine_beams(
    da_1: xr.DataArray,
    da_2: xr.DataArray,
    operation: str = '*',
    target_units: str = None,
    label: str = None,
    name: str = None,
    broadcast: bool = False,
) -> xr.DataArray:
    """
    Combine two beams arithmetically, resolving units and grids.

    Wraps plain xarray arithmetic with the two things it does not do.

    Unit algebra, via `combine_units`: resolves 'W' * '1/cm²' to 'W/cm²'.

    A grid check, via `compare_grids`. Coordinates that disagree otherwise
    inner-join silently, to a shorter axis or to nothing at all.
    Question, Claude: Let's discuss this

    Dimensions only one operand carries broadcast, so the separable product
    I(x, y) * I(t) -> I(x, y, t) is a valid call. Shared dimensions must
    describe the same sampling points; where they agree only after a unit
    conversion, da_2 is brought onto the coordinates of da_1.

    To use one component of a complex beam, compose with the component
    functions rather than passing a flag:
    `combine_beams(real(e_1), amplitude(e_2), '*')`. They carry their own
    units, so a phase arrives already in 'rad'.

    A division by zero yields inf rather than raising, since a beam with zero
    wings is normal. Note `set_statistics` returns a nan centre on data
    holding inf, so statistics are not carried over onto the result.

    Parameters
    ----------
    da_1 : xr.DataArray
        First operand. Its coordinates define the frame of the result.

    da_2 : xr.DataArray
        Second operand, brought onto the coordinates of da_1.

    operation : str, default='*'
        Operator, one of '*', '/', '+', '-'.

    target_units : str, default=None
        Units for the result. If None, '*' and '/' use the natural
        combination, ex. 'W' * '1/cm²' -> 'W/cm²', and '+' and '-' use the
        units of da_1.

    label : str, default=None
        Legend/title label. If None, only a label both operands agree on
        survives.

    name : str, default=None
        Name of the result. If None it is derived from the operand names:
        two beams of the same name keep it, ex. the separable
        'Intensity' * 'Intensity' -> 'Intensity', except under '/' where the
        result is a dimensionless 'Ratio'.

    broadcast : bool, default=False
        Allow two beams that share no dimension at all to combine into their
        outer product, ex. the separable I(x, y) * I(t) -> I(x, y, t). Off by
        default because the accidental case looks identical: a mask built on
        'x'/'y' against a field on 'k_x'/'k_y' shares nothing either, and
        silently produces a 4D array instead of a filtered field.

    Returns
    -------
    output : xr.DataArray
        The combined beam, carrying the resolved units and the attributes
        both operands agree on.

    Examples
    --------
    combine_beams(da_1=e_far_field, da_2=mask)

    beam_xyt = combine_beams(
        da_1=beam_xy,
        da_2=beam_t,
        operation='*',
        label='Pulsed beam',
    )
    """

    _VALID_OPERATIONS = ('*', '/', '+', '-')

    # validate the operator
    if operation not in _VALID_OPERATIONS:
        raise ValueError(f"operation='{operation}' must be one of {_VALID_OPERATIONS}")

    # compare the grids dimension by dimension, unit aware
    report = compare_grids(da_1, da_2)

    # two beams sharing no dimension combine into an outer product. That is the
    # separable construction when it is meant, and a dimension naming mistake
    # otherwise, ex. a mask on 'x'/'y' against a field on 'k_x'/'k_y'. The two
    # are indistinguishable from the dimensions alone, so it has to be asked for
    if not report['shared_dims'] and not broadcast:
        raise ValueError(
            f"da_1 {tuple(da_1.dims)} and da_2 {tuple(da_2.dims)} share no dimension, "
            f"combining them would give the outer product {tuple(da_1.dims) + tuple(da_2.dims)}. "
            f"Pass broadcast=True if that is intended, ex. a separable I(x, y) * I(t); "
            f"otherwise the dimension names do not match up."
        )

    # report the mismatching dimension rather than the whole report
    for dim, record in report['shared_dims'].items():
        if record['match'] is False:
            raise ValueError(
                f"Shared dimension '{dim}' does not match: {record['reason']}. "
                f"da_1 has {da_1.sizes[dim]} points in '{da_1[dim].attrs.get('units')}', "
                f"da_2 has {da_2.sizes[dim]} points in '{da_2[dim].attrs.get('units')}'."
            )

    # adopt the coordinates of da_1 on every shared dimension. compare_grids has
    # already confirmed they describe the same points, and rescaling da_2 instead
    # would leave them differing by ~1e-16 — enough for xarray to inner-join them
    # to a shorter axis, silently. This also carries the units and long_name of da_1
    da_2 = da_2.assign_coords({dim: da_1.coords[dim] for dim in report['shared_dims']})


    # resolve the units of the result and the factors to apply before combining
    units_out, scale_1, scale_2 = combine_units(
        da_1.attrs.get('units'),
        da_2.attrs.get('units'),
        operation,
        target_units,
    )

    # apply the operation, xarray handles broadcasting, alignment and dtypes
    da_1 = da_1 * scale_1
    da_2 = da_2 * scale_2
    if operation == '*':
        da_out = da_1 * da_2
    elif operation == '/':
        da_out = da_1 / da_2
    elif operation == '+':
        da_out = da_1 + da_2
    elif operation == '-':
        da_out = da_1 - da_2

    # carry over the attributes the operands agree on: keep a key only one of
    # them has, drop a key they disagree on
    attrs = {**da_1.attrs, **da_2.attrs}
    for key in set(da_1.attrs) & set(da_2.attrs):
        if not np.array_equal(da_1.attrs[key], da_2.attrs[key]):
            attrs.pop(key)

    # drop what described the operands rather than the result
    for key in _STALE_ATTRS_COMBINE:
        attrs.pop(key, None)

    # the resolved units win over anything the operands agreed on
    attrs['units'] = units_out
    da_out.attrs = attrs

    # derive a name unless one is given: same-named beams keep the name,
    # dividing two of them gives a dimensionless ratio
    # Comment, Claude: Int +/- Int -> Int, Int * Int -> Int * Int or Int2 (needs user to set name), Int / Int -> Ratio
    if name is None:
        if da_1.name == da_2.name:
            name = 'Ratio' if operation == '/' else da_1.name
        elif da_1.name is not None and da_2.name is not None:
            name = f'{da_1.name} {operation} {da_2.name}'
    da_out.name = name

    # set the label if one is given
    if label is not None:
        da_out.attrs['label'] = label

    return da_out


ValUnit = tuple[float, str]  # (size, unit)

# smooth beam along given dimensions with a boxcar or gaussian kernel
def smooth(
    beam: xr.DataArray,
    label: str = None,
    type: str = 'gaussian',
    mode: str = 'reflect',
    **dim_smoothing_width,
) -> xr.DataArray:
    """
    Smooth the beam along the given dimensions.

    The width is the FWHM of the smoothing kernel for both filter types, so
    the same width smooths by a comparable amount whichever type is used.
    Dimensions not named are not smoothed. Works on uniform grids only:
    pixel_size_coord raises on a non-uniform axis, ex. a spectrometer's
    wavelength grid.

    Parameters
    ----------
    beam : xr.DataArray
        Input beam.

    label : str, default=None
        Legend/title label of the smoothed beam. If None, the label is kept.

    type : str, default='gaussian'
        Filter type:
        'gaussian' : gaussian kernel, sigma = FWHM / 2.355
        'boxcar'   : sliding average, window rounded up to an odd number of
                     pixels so it stays centred

    mode : str or list of str, default='reflect'
        What the kernel sees beyond the edge, passed on to scipy.ndimage
        (see the gaussian_filter docs). For an edge 'a b c d':
        'reflect'  : d c b a | a b c d   mirror, keeps the sum
        'mirror'   : d c b | a b c d     mirror without the edge pixel
        'nearest'  : a a a a | a b c d   edge pixel extended
        'constant' : 0 0 0 0 | a b c d   zeros, energy leaks out
        'wrap'     : a b c d | a b c d   periodic
        A list sets one mode per dimension, in the order of beam.dims.

    **dim_smoothing_width : ValUnit
        FWHM of the kernel per dimension as value-unit pair, ex. x=(1, 'mm').

    Returns
    -------
    beam_new : xr.DataArray
        Smoothed beam, same coordinates and attributes as the input.

    Examples
    --------
    smooth(beam, x=(1, 'mm'), y=(1, 'mm'))

    spectrum_smooth = smooth(
        spectrum,
        type='boxcar',
        Frequency=(0.5, 'THz'),
    )
    """
    # --- validation ---
    # filter type
    if type not in {'boxcar', 'gaussian'}:
        raise ValueError(f"Filter type '{type}' not supported, use 'boxcar' or 'gaussian'")

    # validate smoothing widths
    for dim, (size, unit) in dim_smoothing_width.items():
        if size < 0:
            raise ValueError(f"Smoothing width must be zero or positive for dim '{dim}', got {size}")

    # check that all specified dims are in beam.dims
    unknown_dims = set(dim_smoothing_width) - set(beam.dims)
    if unknown_dims:
        raise ValueError(f"Unknown dimensions {unknown_dims} for beam with dims {beam.dims}")

    # smoothing width in pixels, aligned to beam.dims
    smoothing_widths = []
    for dim in beam.dims:
        if dim not in dim_smoothing_width:
            smoothing_widths.append(0)  # no filtering for unspecified dims
        else:
            size, unit = dim_smoothing_width[dim]

            # convert to coordinate units
            size = rescale_by_units(size, unit, beam[dim].attrs.get('units'))

            # get pixel size
            pixel_size = pixel_size_coord(beam.coords[dim])

            # normalize to pixel size
            size_px = size / pixel_size

            # add to smoothing width array
            smoothing_widths.append(size_px)
    
    # apply boxcar smoothing using uniform_filter
    if type == 'boxcar':

        # round smoothing width to odd integer for uniform_filter
        width_px = []
        for w in smoothing_widths:
            size_px = int(round(w))
            if size_px % 2 == 0:
                size_px += 1  # make it odd
        
            width_px.append(size_px)

        # apply uniform_filter (sliding average) with the calculated width
        smoothed_values = uniform_filter(beam.values, size=width_px, mode=mode)
    
    elif type == 'gaussian':

        # convert FWHM to sigma for gaussian_filter (np.array to divide element-wise)
        sigma = np.array(smoothing_widths) / 2.355    # 2.355 = 2·√(2·ln 2)
        
        # apply gaussian smoothing using gaussian_filter
        smoothed_values = gaussian_filter(beam.values, sigma=sigma, mode=mode)

    # copy beam instance (get all attributes and coordinates)
    beam_new = beam.copy()

    # reasign values
    beam_new.values = smoothed_values

    # set label of new beam
    if label is not None:
        beam_new.attrs["label"] = label

    return beam_new


# add noise, optionally with a grain size per dimension
def add_noise(
    beam: xr.DataArray,
    label: str = None,
    amplitude: float = 0.1,
    amplitude_type: str = "relative",
    **dim_grain_size, #: ValUnit
    ) -> xr.DataArray:
    """
    Return a copy of the beam with random noise added.

    The noise is normally distributed. With a grain size it is smoothed by a
    gaussian kernel of that FWHM (same convention as smooth), then scaled
    back to std = 1 before the amplitude is applied. Dimensions not named get
    white noise, one value per pixel. Meant for illustration: the grain size
    is the FWHM of the kernel, not the measured speckle size of the result.

    Parameters
    ----------
    beam : xr.DataArray
        Input beam, sets shape and pixel size of the noise.

    label : str, default=None
        Legend/title label of the noisy beam. If None, the label is kept.

    amplitude : float, default=0.1
        Standard deviation of the noise.

    amplitude_type : str, default='relative'
        'absolute' : same noise level everywhere
        'relative' : noise scaled by the beam, amplitude relative to its peak

    **dim_grain_size : ValUnit
        Grain size per dimension as FWHM, value-unit pair, ex. x=(2, 'cm').

    Returns
    -------
    beam_new : xr.DataArray
        Beam with noise added, same coordinates and attributes as the input.

    Examples
    --------
    add_noise(beam, amplitude=0.02)

    beam_noise = add_noise(
        beam,
        x=(1, 'mm'),
        Frequency=(5, 'THz'),
    )
    """

    # --- validation ---
    # amplitude_type
    if amplitude_type not in {"absolute", "relative"}:
        raise ValueError(f"Amplitude type '{amplitude_type}' not supported")

    # validate grain sizes
    for dim, (size, unit) in dim_grain_size.items():
        if size < 0:
            raise ValueError(f"Grain size must be zero or positive for dim '{dim}', got {size}")

    # check that all specified dims are in beam.dims
    unknown_dims = set(dim_grain_size) - set(beam.dims)
    if unknown_dims:
        raise ValueError(f"Unknown dimensions {unknown_dims} for beam with dims {beam.dims}")

    # grain size: Build sigma list aligned to da.dims
    sigmas = []
    for dim in beam.dims:
        if dim not in dim_grain_size:
            sigmas.append(0)  # no filtering for unspecified dims
        else:
            size, unit = dim_grain_size[dim]

            # convert to coordinate units
            size = rescale_by_units(size, unit, beam[dim].attrs.get('units'))

            # get pixel size
            pixel_size = pixel_size_coord(beam.coords[dim])

            # normalize to pixel size
            size_px = size / pixel_size

            # convert FWHM to sigma for gaussian_filter
            sigma = size_px / 2.355    # 2.355 = 2·√(2·ln 2)

            # add to grain size array
            sigmas.append(sigma)

    # noise (random, normal distribution)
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


if __name__ == "__main__":
    import laser_beam as lb

    import matplotlib.pyplot as plt

    # define beam
    beam = lb.create_beam_xy(
        type = "Gauss",
        func_params={
            'width_x': 20,
            'width_y': 20,
        },
        axis_unit="mm",
        label='Gauss',
        units = 'W/cm²'
    )

    # process beam
    beam_cropped = crop(beam,
        x=(-10, 10, 'mm'),
        y=(-20, 20, 'mm'),
    )
    
    # make cross section
    beam_lineout = cross_section(beam, 
        y = (-1,1,'mm'),
        label = 'Lineout: Gauss',
    )


    # plot
    fig, ax  = plt.subplots(1, 3,figsize=(15,4))
    
    lb.plot_2D(beam,
        ax = ax[0],
        plot_unit_x='cm',
    )
    lb.plot_2D(beam_cropped,
        ax = ax[1],
        plot_unit_y='cm',
        plot_unit_z='W/inch²',
        #plot_unit_z='W inch^-3'
    )
    lb.plot_1D(beam_lineout,
        ax = ax[2],
        y_plot_units='W/mm²',
        legend_show=False,
    )

    plt.show()

