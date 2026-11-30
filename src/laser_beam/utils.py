"""
Docstring for laser_beam.utils
"""
import xarray as xr
import numpy as np
import pint
import warnings
import re
import time

from scipy.special import factorial

import matplotlib.pyplot as plt
from matplotlib.path import Path

# Define the public API of the module (what gets imported with *)
__all__ = [
    'hello_world', 
    'info', 
    'gauss_1D', 'supergauss_1D', 'tophat_1D', 'sinusoid_1D', 'hyperbola_1D', 'poly_1D',
    'gauss_2D', 'supergauss_round_2D', 'supergauss_square_2D', 'square_2D', 'ellipse_2D', 'squircle_2D', 'serrated_aperture_points',
    'define_1D_array',
    'rescale_by_units',
    'units_compatible', 'ARBITRARY_UNITS',
    'real_non_negative',
    'compare_grids', 'combine_units',
    'rescale_to_compact_units', 'rescale_coord_by_units', 'rescale_beam_by_units',
    'convert_wavelength_2_frequency', 'convert_frequency_2_wavelength',
    'c0',
    'pixel_size_coord',
    'set_statistics',
    'get_units',
    'print_time',
    ]

# the unit registry lives in units.py, which owns the only one in the package
from laser_beam import units
from laser_beam.units import ureg

# unit strings that carry no physical scale,
# some pint can't parse, other have unitended meaning (ex px=1/96inch, ct= 1 karat = 0.2g)
ARBITRARY_UNITS = ('arb.u.', 'arb.', 'arb', 'a.u.', 'au','px',  'pixel',  'pixels', 'ct', 'cts')

# physical constants live in constants.py, re-exported here for backwards
# compatibility with `from laser_beam.utils import c0`
from laser_beam.constants import c0


def hello_world():
    print("Hello from Laser Beam!")

# title
def template(arg_1:float, arg_2:str='Label') -> float:
    """
    Short summary line.

    Longer description if needed.

    Parameters
    ----------
    arg_1 : float
        Explanation of arg_1.

    arg_2 : str, default='Label'
        Explanation of arg_2.

    Returns
    -------
    output : float
        Explanation of the returned value.

    Examples
    --------
    template(arg_1=1.0)

    output = template(
        arg_1=1.0,
        arg_2='Label',
    )
    """
    output = arg_1 * 1
    return output

# 1D distributions:

# gauss:
def gauss_1D(x, amplitude=1.0, x0=0.0, width=10.0) -> np.ndarray:
    """
    Generate 1D Gaussian distribution.
    
    Parameters:
    - x: 1D array of x coordinates
    - amplitude: Peak amplitude
    - x0: Center position
    - width: width at 1/e^2 intensity (D4sigma)
    
    Returns:
    - 1D array of Gaussian values
    """
    s = width / 4  # convert D4sigma to standard deviation
    return amplitude * np.exp(-((x-x0) / np.sqrt(2) / s) ** 2)

def supergauss_1D(x, amplitude=1.0, x0=0.0, width=10.0, order=4, inverted=False) -> np.ndarray:
    """
    Generate 1D Super-Gaussian distribution.
    
    Parameters:
    - x: 1D array of x coordinates
    - amplitude: Peak amplitude
    - x0: Center position
    - width: Full width at half maximum (FWHM)
    - order: Order of the super-Gaussian
    - inverted: If True, invert the distribution
    
    Returns:
    - 1D array of Super-Gaussian values
    """
    n = order
    scaling_factor = 2 * (np.log(2))**(1/(2*n))
    w = width / scaling_factor

    # abs() keeps a non-integer order (e.g. while fitting) defined left of x0
    data = amplitude * np.exp(-np.abs((x-x0) / w)**(2*n))

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

# cosine:
def sinusoid_1D(x, amplitude=1.0, omega = 1, phase = 0, offset = 0) -> np.ndarray:
    """
    Generate a 1D sinusoidal wave using radians.

    Parameters:
    - x (array-like): 1D array of input coordinates (independent variable).
    - amplitude (float): Peak amplitude (A) of the sine wave.
    - omega (float): Angular frequency (ω) in radians per unit of x.
                         Note: ω = 2π * f if using frequency in cycles per unit.
    - phase (float): Phase shift (φ) in radians (0-2pi).
    - offset (float): Vertical offset (C).

    Returns:
    - np.ndarray: 1D array of cosine values computed as:
                  A * cos(ωx + φ) + C
    """
    data = amplitude * np.cos(omega * x + phase) + offset

    return data

# hyperbola:
def hyperbola_1D(x, w0=10.0, x0=0.0, slope= 1.0) -> np.ndarray:
    """
    Generate 1D hyperbolic distribution.
    
    Parameters:
    - x: 1D array of x coordinates
    - w0: minimum width at focus (x0)
    - x0: center position
    - slope: slope of the hyperbola
    
    Returns:
    - 1D array of hyperbolic values
    """
    z = x - x0
    return w0 * np.sqrt(1 + (z * slope / w0) ** 2)

# polynomial:
def poly_1D(x, coeffs, x0=0.0, taylor=False) -> np.ndarray:
    """
    Generate 1D polynomial distribution.

    Evaluates y = c[0] + c[1]*(x-x0) + c[2]*(x-x0)^2 + ...
    The polynomial order is given by the length of coeffs.

    With taylor=True the coefficients are read as derivatives at x0 and are
    divided by n!, i.e. y = d[0] + d[1]*(x-x0) + d[2]/2!*(x-x0)^2 + ...
    This is the usual form of expansions given as derivatives, e.g. the
    spectral phase (CEP, group delay, GDD, TOD, ...).

    Parameters
    ----------
    x : array-like
        1D array of x coordinates.

    coeffs : array-like
        Polynomial coefficients in ascending order (constant term first),
        derivatives at x0 if taylor=True.

    x0 : float, default=0.0
        Center position, the polynomial is evaluated in (x - x0).

    taylor : bool, default=False
        If True, treat coeffs as taylor derivatives and scale them by 1/n!.

    Returns
    -------
    data : np.ndarray
        1D array of polynomial values.

    Examples
    --------
    poly_1D(x, coeffs=[0.0, 1.0])

    data = poly_1D(
        x=np.linspace(-10, 10, 100),
        coeffs=[1.0, 0.0, 0.5],
        x0=2.0,
    )

    data = poly_1D(
        x=np.linspace(-10, 10, 100),
        coeffs=[0.0, 0.0, 100.0],   # GDD only
        x0=2.0,
        taylor=True,
    )
    """
    coeffs = np.atleast_1d(np.asarray(coeffs, dtype=float))

    if coeffs.ndim != 1:
        raise ValueError("'coeffs' must be 1D")
    if coeffs.size == 0:
        raise ValueError("'coeffs' must contain at least one coefficient")

    # taylor derivatives to polynomial coefficients
    if taylor:
        coeffs = coeffs / factorial(np.arange(coeffs.size))

    # polyval expects coefficients in ascending order (constant term first)
    data = np.polynomial.polynomial.polyval(np.asarray(x, dtype=float) - x0, coeffs)

    return data

# top-hat:
def tophat_1D(x, amplitude=1, x0 = 0, width = 1, inverted = False) -> np.ndarray:
    """1D top-hat (rectangular) function"""

    data = np.where(np.abs(x - x0) <= 0.5 * width, amplitude, 0)
    
    # invert data
    if inverted == True:
        data = amplitude - data
    
    return data


# 2D distributions:
def gauss_2D(X, Y, amplitude=1.0, width_x=40.0, width_y=40.0, x0=0.0, y0=0.0, orientation=0, inverted = False) -> np.ndarray:
    """
    Generate 2D Gaussian beam profile.
    
    Parameters:
    - X, Y: 2D meshgrid arrays
    - amplitude: Peak amplitude
    - x0, y0: Center positions
    - width_x, width_y: width at 1/e^2 intensity (D4sigma)
    - orientation: rotate clockwise in deg
    - inverted: amplitude->0 & 0->amplitude
    
    Returns:
    - 2D array of Gaussian values
    """

    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)


    # convert D4sigma (1/e^2) to standard deviation
    s_x = width_x / 4
    s_y = width_y / 4

    data = amplitude * np.exp(-
        ((X-x0) / np.sqrt(2) / s_x) ** 2 -
        ((Y-y0) / np.sqrt(2) / s_y) ** 2
    )

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

def supergauss_square_2D(X, Y, amplitude=1.0, width_x=40.0, width_y=40.0, order=4.0, x0=0.0, y0=0.0, orientation=0, inverted = False) -> np.ndarray:
    """
    Generate 2D Super-Gaussian beam profile (square).
    
    Parameters:
    - X, Y: 2D meshgrid arrays
    - amplitude: Peak amplitude
    - x0, y0: Center positions
    - width_x, width_y: Full width at half maximum (FWHM)
    - order: Order of the super-Gaussian
    - orientation: rotate clockwise in deg
    - inverted: amplitude->0 & 0->amplitude
    
    Returns:
    - 2D array of Super-Gaussian values
    """
    
    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    n = order
    scaling_factor = 2 * (np.log(2))**(1/(2*n))
    w_x = width_x / scaling_factor
    w_y = width_y / scaling_factor
    data = amplitude * np.exp(
        - ((X-x0) / w_x)**(2*n) -
        ((Y-y0) / w_y)**(2*n)
    )

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

def supergauss_round_2D(X, Y, amplitude=1.0, width_x=40.0, width_y=40.0, order=4.0, x0=0.0, y0=0.0, orientation=0, inverted = False) -> np.ndarray:
    """
    Generate 2D Super-Gaussian beam profile (round).
    
    Parameters:
    - X, Y: 2D meshgrid arrays
    - amplitude: Peak amplitude
    - x0, y0: Center positions
    - width_x, width_y: Full width at half maximum (FWHM)
    - order: Order of the super-Gaussian
    - orientation: rotate clockwise in deg
    - inverted: amplitude->0 & 0->amplitude
    
    Returns:
    - 2D array of Super-Gaussian values
    """

    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    n = order
    scaling_factor = 2 * (np.log(2))**(1/(2*n))
    w_x = width_x / scaling_factor
    w_y = width_y / scaling_factor
    data = amplitude * np.exp(
        - (((X-x0) / w_x)**2 +
        ((Y-y0) / w_y)**2)**n
    )

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

def square_2D(X, Y, amplitude=1.0, width_x=40.0, width_y=40.0, x0=0.0, y0=0.0, orientation=0, inverted = False):
    """
    Docstring for square_2D
    
    :param X: Description
    :param Y: Description
    :param amplitude: Description
    :param x0: Description
    :param y0: Description
    :param width_x: Description
    :param width_y: Description
    :param orientation: Description
    :inverted: amplitude->0 & 0->amplitude
    """
    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    data = np.where(
        (np.abs(X - x0) <= 0.5 * width_x) & (np.abs(Y - y0) <= 0.5 * width_y),
        amplitude,  # Inside the square, intensity = amplitude
        0           # Outside the square, intensity = 0
    )

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

def ellipse_2D(X, Y, amplitude=1.0, width_x=40.0, width_y=40.0, x0=0.0, y0=0.0, orientation=0, inverted = False):
    """
    Docstring for square_2D
    
    :param X: Description
    :param Y: Description
    :param amplitude: Description
    :param x0: Description
    :param y0: Description
    :param width_x: Description
    :param width_y: Description
    :param orientation: Description
    :inverted: amplitude->0 & 0->amplitude
    """
    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    # check if (x,y) lies inside or outside of ellipse
    data = np.where(
        ((X - x0) ** 2 / (0.5 * width_x) ** 2) + ((Y - y0) ** 2 / (0.5 * width_y) ** 2) <= 1,
        amplitude,  # Inside the square, intensity = A
        0   # Outside the square, intensity = 0
    )

    # invert data
    if inverted == True:
        data = amplitude - data
        
    return data

def squircle_2D(X, Y,  amplitude=1.0, width_x=40.0, width_y=40.0, radius = 10.0, x0=0.0, y0=0.0, orientation=0, inverted = False):
    """
    Generate a 2D squircle (rectangle with rounded corners).

    :param X: 2D array of x coordinates
    :param Y: 2D array of y coordinates
    :param amplitude: value inside the squircle (default 1.0)
    :param x0: x-coordinate of squircle center (default 0.0)
    :param y0: y-coordinate of squircle center (default 0.0)
    :param width_x: total width of the rectangle (default 1.0)
    :param width_y: total height of the rectangle (default 1.0)
    :param radius: radius of the rounded corners (fillet, default 0.1)
    :param orientation: rotation angle in radians (default 0)
    :param inverted: if True, invert amplitude (default False)
    :return: 2D array of same shape as X/Y with amplitude inside the squircle
    """

    R = radius

    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    # distance to nearest rectangle edge (clamped)
    dx = np.clip(np.abs(X) - (width_x/2 - R), 0, None)
    dy = np.clip(np.abs(Y) - (width_y/2 - R), 0, None)

    # inside squircle if inside rectangle body or inside corner radius
    mask = dx**2 + dy**2 <= R**2

    data  = mask.astype(float) * amplitude

    # invert data
    if inverted == True:
        data = amplitude - data

    return data

def serrated_aperture(X, Y, amplitude=1.0, size=40.0, radius=10.0, depth=10.0, n_edge=4, n_corner=2, 
                      x0=0.0, y0=0.0, orientation=0.0, inverted=False):
    
    # rotate meshgrid
    X, Y = rotate_meshgrid_XY(X,Y,x0,y0,orientation)

    # 2. Generate the points in the local frame (centered at 0,0)
    # Note: size, r, and depth are relative to the local frame
    points = serrated_aperture_points(size=size, n_e=n_edge, n_c=n_corner, r=radius, depth=depth)

    # 3. Shift the points to the world center (x0, y0)
    # This aligns the (0,0) of the aperture with the (x0, y0) of the rotated grid
    points[:, 0] += x0
    points[:, 1] += y0

    # 4. Generate the Mask
    # Flatten the rotated grid for the path algorithm
    grid_points = np.column_stack((X.ravel(), Y.ravel()))
    
    path = Path(points)
    mask = path.contains_points(grid_points).reshape(X.shape)

    # 5. Apply Amplitude and Inversion
    data = mask.astype(float) * amplitude
    
    if inverted:
        data = amplitude - data

    return data

def serrated_aperture_points(size=40.0, r=10.0, depth=10.0, n_e=4, n_c=2):
    """
    Generates a set of (x, y) coordinates defining a serrated square aperture
    with rounded corners.
    
    The shape is constructed by defining one quadrant (one edge and one corner)
    and rotating it four times. The serrations are created by alternating 
    offsets relative to the nominal boundary.

    Parameters
    ----------
    size : float
        The side length of the square aperture (edge to edge).
    n_e : int
        Number of serration "teeth" along each straight edge. 
        Will be cast to an integer.
    n_c : int
        Number of serration "teeth" along each 90-degree corner arc.
        Will be cast to an integer.
    r : float
        The nominal radius of the corners. If r=0, corners are sharp.
        If r=size/2, the aperture becomes a serrated circle.
    depth : float
        The peak-to-peak depth of the serrations. A positive value 
        creates teeth alternating between +/- depth/2.

    Returns
    -------
    points : ndarray
        An (N, 2) array of coordinates defining the closed path of the 
        aperture, suitable for use with matplotlib.path or cv2.fillPoly.

    Raises
    ------
    ValueError
        If n_e or n_c are negative.
    """

    # some validation
    if n_e < 0:
        raise ValueError(f"Number of points (n_e={n_e}) must be non-negative.")
    if n_c < 0:
        raise ValueError(f"Number of points (n_c={n_c}) must be non-negative.")
    
    # Cast to int to ensure array sizing works
    n_e, n_c = int(n_e), int(n_c)


    # 1. Create the alternating "serration" offsets
    # Using tile to create [depth/2, -depth/2, depth/2, ...]
    edge_offsets = np.tile([depth/2, -depth/2], n_e + 1)[:2 * n_e + 1]
    corner_offsets = np.tile([-depth/2, depth/2], n_c + 1)[:2 * n_c + 1]

    # 2. Build the bottom edge (Edge 1)
    x_e = np.linspace(-(size/2 - r), (size/2 - r), 2 * n_e + 1)
    edge_template = np.column_stack((x_e, -size/2 + edge_offsets))

    # 3. Build the bottom-right corner (Corner 1)
    # Angle spans 0 to 90 degrees (pi/2)
    angles = np.linspace(0, np.pi/2, 2 * n_c + 1)
    r_coords = r + corner_offsets
    
    # Center of the corner arc is at (size/2 - r, -size/2 + r)
    cx, cy = (size/2 - r), -(size/2 - r)
    corner_template = np.column_stack((
        cx + r_coords * np.sin(angles),
        cy - r_coords * np.cos(angles)
    ))

    # 4. Combine into one side (Quadrant)
    side = np.vstack((edge_template, corner_template))

    # 5. Rotate and collect
    # 90-degree rotation matrix
    m_rot = np.array([[0, 1], [-1, 0]])
    
    all_points = []
    current_side = side
    for _ in range(4):
        all_points.append(current_side)
        current_side = current_side @ m_rot
        
    return np.vstack(all_points)


def rotate_meshgrid_XY(X ,Y, x0, y0, rotation):
    """
    Docstring for rotate_meshgrid_XY
    
    :param X: meshgrid X
    :param Y: Meshgrid Y
    :param x0: point of rotation along x
    :param y0: point of rotation along y
    :param rotation: rotate in deg
    """
    rotation *= -1 # clockwise rotation
    rotation = rotation * np.pi / 180  # convert to radians
    
    # shift point of rotation
    Xc = X - x0
    Yc = Y - y0

    # rotate coordinates
    Xr = Xc * np.cos(rotation) + Yc * np.sin(rotation)
    Yr = -Xc * np.sin(rotation) + Yc * np.cos(rotation)
    
    # shift back
    X = Xr + x0
    Y = Yr + y0

    return X, Y

# helper function to define coordinate:
def define_1D_array(*, N=None, delta=None, center=None, start=None, stop=None):
    """
    Define coordinate array 
    """
    # Count which parameters are provided
    params = {'N': N, 'delta': delta, 'center': center, 'start': start, 'stop': stop}
    provided = {k: v for k, v in params.items() if v is not None}

    # Option 1: N, delta, center
    if set(provided.keys()) == {'N', 'delta', 'center'}:
        length = N * delta
        start = center - length / 2
        array = np.arange(N) * delta + start

    # Option 2: N, delta, start
    elif set(provided.keys()) == {'N', 'delta', 'start'}:
        array = np.arange(N) * delta + start

    # Option 3: start, stop, N
    elif set(provided.keys()) == {'start', 'stop', 'N'}:
        array = np.linspace(start, stop, N)

    # Option 4: start, stop, delta
    elif set(provided.keys()) == {'start', 'stop', 'delta'}:
        N_calc = int(np.floor((stop - start) / delta)) + 1
        array = np.arange(N_calc) * delta + start

    else:
        # Generate helpful error message
        valid_combinations = [
            "N, delta, center",
            "N, delta, start",
            "start, stop, N",
            "start, stop, delta"
        ]
        raise ValueError(
            f"Invalid parameter combination: {', '.join(provided.keys())}\n"
            f"Valid combinations are:\n  - " + "\n  - ".join(valid_combinations)
        )


    return array

# helper function to rescale data by units using pint
def rescale_by_units(
    data,
    unit_old: str, 
    unit_new: str, 
    angular_frequency: bool = False, 
    debug: bool = False
):


    # if same units: do nothing. ex: 'arb.u.' -> 'arb.u.' would crash pint 
    if unit_old == unit_new:
        return data
    
    # handle arbitrary units: 
    is_arbitrary_old = unit_old in ARBITRARY_UNITS
    is_arbitrary_new = unit_new in ARBITRARY_UNITS

    # both units are arbitrary: OK, do nothing
    if is_arbitrary_old and is_arbitrary_new:
        return data
    # only one unit is arbitrary: error, can't convert
    elif is_arbitrary_old or is_arbitrary_new:
        raise ValueError(f"Can't convert '{unit_old}' to '{unit_new}' because one of them is arbitrary units.")

    # treat rad as angular frequency. ex rad/s -> Hz
    if angular_frequency:
        unit_old_temp = re.sub(r'(radians|radian|rad)\b', '(1/turn)', unit_old) # pint thinks as rad=1, trick: substitue with turn=2pi)
        unit_new_temp = re.sub(r'(radians|radian|rad)\b', '(1/turn)', unit_new)
    else:
        unit_old_temp = unit_old
        unit_new_temp = unit_new

    # attempt uni conversion using pint library
    try:
        quantity = data * ureg(unit_old_temp)
        converted = quantity.to(unit_new_temp)
    
        data_new = converted.magnitude

    # error message
    except (pint.errors.DimensionalityError, pint.errors.UndefinedUnitError) as e:
        raise ValueError(f"Can't convert '{unit_old}' to '{unit_new}'") from e
    
    # debugging
    if debug:
        factor = ureg.convert(1, unit_old_temp, unit_new_temp)
        if angular_frequency:
            print(f"Using Angular Frequencies (rad = 2pi):")
            print(f"converting '{unit_old}' as '{unit_old_temp}' to '{unit_new}' as '{unit_new_temp}' with converting factor {factor}")
        else:
            print(f"Using SI rad=1:")
            print(f"converting '{unit_old_temp}' to '{unit_new_temp}' with converting factor {factor}")    
    
    return data_new


# check if a unit matches a reference dimensionality
def units_compatible(units: str, units_reference: str) -> bool:
    """
    Test whether a unit string has the same dimensionality as a reference.

    Answers "is this a length / an intensity / a field?" without caring about
    the prefix, so 'GW/cm²', 'W/m²' and 'mW/mm²' all match a reference of
    'W/m²'. Returns False instead of raising for units pint can't parse,
    including arbitrary units and None, so it is safe to use for branching.

    Parameters
    ----------
    units : str
        Unit string to test, ex. taken from `da.attrs['units']`. May be None
        or one of ARBITRARY_UNITS.

    units_reference : str
        Reference unit defining the dimensionality, ex. 'W/m²' or 'm'.

    Returns
    -------
    output : bool
        True if both units describe the same physical dimensionality.

    Notes
    -----
    pint treats 'rad' as dimensionless, so 'rad/m' matches a reference of
    '1/m'. Squared units need '²', '^2' or '**2': 'W/cm2' does not parse.

    Examples
    --------
    units_compatible(units='GW/cm²', units_reference='W/m²')

    output = units_compatible(
        units='MV/cm',
        units_reference='V/m',
    )
    """
    # arbitrary units carry no dimensionality
    if units in ARBITRARY_UNITS:
        return False

    # convert both strings to pint Unit objects
    try:
        unit_obj = ureg.Unit(units)
        unit_obj_reference = ureg.Unit(units_reference)
    except (pint.errors.UndefinedUnitError, TypeError):
        return False

    # compare dimensionality
    return unit_obj.is_compatible_with(unit_obj_reference)

# force data to be real and non-negative
def real_non_negative(values: np.ndarray, name: str = 'data') -> np.ndarray:
    """
    Return an array as real and non-negative.

    Discards an imaginary part and clips negative values, both of which show
    up after interpolation or filtering, warning in either case. Keeps a
    following sqrt() from producing NaN.

    Parameters
    ----------
    values : np.ndarray
        Input array, possibly complex or slightly negative.

    name : str, default='data'
        Quantity name used in the warning message.

    Returns
    -------
    output : np.ndarray
        Real array with all values >= 0.

    Examples
    --------
    real_non_negative(values=da.values, name='Intensity')
    """
    # drop an imaginary part, keeping the magnitude
    if np.iscomplexobj(values):
        warnings.warn(
            f"'{name}' is complex, using its magnitude.",
            RuntimeWarning,
        )
        values = np.abs(values)

    # clip negative values, ex. interpolation undershoot
    if np.any(values < 0):
        warnings.warn(
            f"'{name}' has negative values, clipping them to 0.",
            RuntimeWarning,
        )
        values = np.clip(values, 0, None)

    return values

# check whether two DataArrays live on the same grid
def compare_grids(da_1: xr.DataArray, da_2: xr.DataArray) -> dict:
    """
    Compare the grids of two DataArrays dimension by dimension.

    Reports which dimensions the two arrays share, and for each shared one
    whether the coordinates describe the same sampling points. Units are
    taken into account, so an 'x' in mm matches the same grid given in m.

    Two grids can differ in three ways, reported per dimension as 'reason':
    a different number of points ('length mismatch'), units of different
    dimensionality ('units ... are not compatible'), or matching units but
    different sampling points ('values do not match').

    Dimensions present in only one array are not a mismatch, they broadcast,
    and are listed separately. 'compatible' therefore only reflects the
    shared dimensions, and is True for two arrays that share none at all.

    Parameters
    ----------
    da_1 : xr.DataArray
        First DataArray, whose units the comparison is carried out in.

    da_2 : xr.DataArray
        Second DataArray, brought onto the units of da_1 before comparing.

    Returns
    -------
    output : dict
        'compatible' : bool
            True if every shared dimension matches.

        'shared_dims' : dict
            One record per shared dimension, keyed by dimension name and in
            the axis order of da_1, each holding 'match' (bool), 'scale'
            (conversion from the units of da_1 to those of da_2, so the
            coordinate of da_2 is divided by it to reach da_1, None if the
            units are incompatible) and 'reason' (why it did not match, None
            if it did).

        'unique_dims_1' : list
            Dimensions only present in da_1.

        'unique_dims_2' : list
            Dimensions only present in da_2.

    Examples
    --------
    compare_grids(da_1=beam_1.Intensity, da_2=beam_2.Intensity)

    report = compare_grids(
        da_1=intensity_mm,
        da_2=intensity_m,
    )
    if not report['compatible']:
        print(report['shared_dims'])
    """

    # get dimensions of both DataArrays
    dims_1 = set(da_1.dims)
    dims_2 = set(da_2.dims)

    # split the dimensions into shared and unique ones
    shared = dims_1.intersection(dims_2)
    unique_dims_1 = [dim for dim in da_1.dims if dim not in shared]
    unique_dims_2 = [dim for dim in da_2.dims if dim not in shared]

    # one comparison record per shared dimension, keyed by dimension name
    shared_dims = {}
    compatible = True

    # go through shared dimensions in the axis order of da_1 and check if coordinates match
    for dim in [dim for dim in da_1.dims if dim in shared]:
        # get 'primary' coordinates for each dimension (stick to primary coordinates, decide later how to handle secondary coordinates)
        coordinate_1 = da_1.coords[dim].values
        coordinate_2 = da_2.coords[dim].values

        # check if coordinate lengths match
        if coordinate_1.size != coordinate_2.size:
            compatible = False
            shared_dims[dim] = {'match': False, 'scale': None, 'reason': 'length mismatch'}
            continue
        
        # get units for each coordinate
        units_1 = da_1.coords[dim].attrs.get('units', None)
        units_2 = da_2.coords[dim].attrs.get('units', None)

        # check if units are compatible, get scaling factor if they are
        try:
            scale = rescale_by_units(1, units_2, units_1)
            coordinate_2 = coordinate_2 * scale
        except ValueError:
            compatible = False
            shared_dims[dim] = {'match': False, 'scale': None, 'reason': f'units {units_1} and {units_2} are not compatible'}
            continue  
        
        # set absolute tolerance based on the scale of the coordinate
        atol = np.max(np.abs(coordinate_1)) * 1e-8
        
        # check if values are equal after rescaling
        matched = np.allclose(coordinate_1, coordinate_2, rtol=1e-5, atol=atol)
        if matched:
            shared_dims[dim] = {'match': True, 'scale': scale, 'reason': None}
        else:
            compatible = False
            shared_dims[dim] = {'match': False, 'scale': scale, 'reason': 'values do not match'}

    # return a dictionary with the results
    result = {
        'compatible': compatible,
        'shared_dims': shared_dims,
        'unique_dims_1': unique_dims_1,
        'unique_dims_2': unique_dims_2,
    }

    return result

# combine two units
def combine_units(
    units_1: str,
    units_2: str,
    operator: str = '*',
    target_units: str = None,
) -> tuple[str, float, float]:
    """
    Resolve the units of an arithmetic operation between two quantities.

    xarray keeps attributes that are identical in both operands and drops the
    ones that conflict, so 'W' * '1/cm²' loses the unit entirely instead of
    yielding 'W/cm²'. pint does that algebra, this wraps it.

    For '*' and '/' the units are combined and simplified, ex.
    'W/cm²' * 'cm²' -> 'W'. For '+' and '-' both operands are brought onto a
    common unit, which also validates that they are compatible at all.

    The returned scaling factors are meant to be applied to the data before
    the operation, so that the result carries the returned units. Under '*'
    and '/' the operands have other dimensions than the result, so any
    conversion to target_units is carried entirely by scale_1.

    Arbitrary units carry no physical scale: two of them combine into an
    arbitrary result, mixing one with a real unit raises. Note that '' is not
    arbitrary, it is the dimensionless unit.

    Parameters
    ----------
    units_1 : str
        Units of the first operand, ex. 'W'.

    units_2 : str
        Units of the second operand, ex. '1/cm²'.

    operator : str, default='*'
        Arithmetic operator, one of '*', '/', '+', '-'.

    target_units : str, default=None
        Units the result should carry. If None, '*' and '/' use the natural
        combination of both units, '+' and '-' use units_1.

    Returns
    -------
    output : tuple[str, float, float]
        (target_units, scale_1, scale_2): the units of the result, and the
        factors to apply to the first and second operand before combining
        them.

    Examples
    --------
    combine_units(units_1='W', units_2='1/cm²')

    units_out, scale_1, scale_2 = combine_units(
        units_1='W/cm²',
        units_2='kW/cm²',
        operator='+',
        target_units='kW/cm²',
    )
    """

    # validate operator
    _VALID_OPERATORS = {'*', '/', '+', '-'}
    if operator not in _VALID_OPERATORS:
        raise ValueError(f"Invalid operator '{operator}'. Must be one of {_VALID_OPERATORS}.")

    # both arbitrary, the result has no physical scale either
    if units_1 in ARBITRARY_UNITS and units_2 in ARBITRARY_UNITS:
        if target_units is None:
            target_units = units_1
        return target_units, 1.0, 1.0
    
    # only one arbitrary, the combination has no defined scale
    if units_1 in ARBITRARY_UNITS or units_2 in ARBITRARY_UNITS:
        raise ValueError(f"Cannot combine units '{units_1}' and '{units_2}' because only one of them is arbitrary.")

    if operator in {'+', '-'}:
        # default to the first unit if no target is specified
        if target_units is None:
            target_units = units_1
        
        # scale factors from input units to target units / validate compatibility
        scale_1 = rescale_by_units(1.0, units_1, target_units)
        scale_2 = rescale_by_units(1.0, units_2, target_units)

    elif operator in {'*', '/'}:
        # combine units naturally
        if operator == '*':
            units_natural = str(ureg.Unit(units_1) * ureg.Unit(units_2)) # handles this: 'W/cm²' * 'cm²' → 'W'
        else:
            units_natural = str(ureg.Unit(units_1) / ureg.Unit(units_2)) # handles this: W / (1/cm²) → cm²·W

        # no target unit is give, the combined unit is the result
        if target_units is None:
            target_units = units_natural
            scale_1 = 1.0
            scale_2 = 1.0

        # one scaling factor carries the conversion to the target unit, the other is 1.0
        else:
            scale_1 = rescale_by_units(1, units_natural, target_units)
            scale_2 = 1.0

    return target_units, scale_1, scale_2

# rescale data to new units
def rescale_by_units_obsolete(data, unit_data, unit_target, debug=False):
    """
    Convert a value or array from one unit to another using pint.
    Carefull: pint doesn't handle rad: 'rad' = 1

    Parameters
    ----------
    data : float or array-like
    unit_data : str
        The unit of the input data
    unit_target : str
        The target unit for conversion  
    """

    # factor = 1.0
    # if 'rad' in unit_data:
    #     factor /= 2 * np.pi
    # if 'rad' in unit_target:
    #     factor *= 2 * np.pi

        
    try:
        quantity = data * ureg(unit_data)
        converted = quantity.to(unit_target)
        data_new = converted.magnitude
        
        # Calculate conversion factor safely
        # We use 1 * unit_data to find the ratio independently of the 'data' values
        #factor = ureg.convert(1, unit_data, unit_target)
        if debug:
            factor = ureg.convert(1, unit_data, unit_target)
            print(f"Converting '{unit_data}' to '{unit_target}' with converting factor {factor}")
    
    except Exception as e:
        raise ValueError(f"Can't convert '{unit_data}' to '{unit_target}'") from e
    
    return data_new

# rescale data to compact unit
def rescale_to_compact_units(data, unit_data: str):
    """
    Rescale data to the most readable SI-prefixed unit.
    Uses the maximum absolute value as the representative magnitude.

    Parameters
    ----------
    data : float or array-like
        The data values to rescale.
    unit_data : str
        The unit of the input data (e.g. 'Hz', 'm', 's').

    Returns
    -------
    data_new : array-like
        The rescaled data.
    unit_new : str
        The compact unit string (e.g. 'THz', 'nm').

    Notes
    -----
    pint doesn't handle 'rad': 'rad' = 1.
    """
    try:
        representative = np.max(np.abs(data))
        compact_qty = (representative * ureg(unit_data)).to_compact()
        unit_new = f'{compact_qty.units:~P}'
        data_new = rescale_by_units(data, unit_data, unit_new)
        
        return data_new, unit_new

    except Exception as e:
        warnings.warn(
            f"Couldn't determine compact unit for '{unit_data}', "
            f"using original unit instead. ({e})",
            RuntimeWarning,
        )
        return data, unit_data

    

# rescale coordinate to new units
def rescale_coord_by_units(da, coord_name, target_unit):
    """
    Convert a coordinate to a target unit using its own metadata.

    Returns:
        da (updated or original)
    """
    if target_unit is None:
        return da

    coord = da.coords[coord_name]
    current_unit = coord.attrs.get('units')

    if current_unit is None:
        print(f"No unit found for {coord_name}, skipping conversion.")
        return da

    try:
        new_values = rescale_by_units(coord.values, current_unit, target_unit)

        new_coord = coord.copy(data=new_values)
        new_coord.attrs['units'] = target_unit  # only field that actually changes

        da = da.assign_coords({coord_name: new_coord})

        # Carefull, derived metadata is coppied too, How to andle this?
        # DoDo: define globally 'primary' vs 'derived' attributes  COORD_ATTR_TYPES = {'primary': {'long_name,'units'}, 'derived': {}'mean', 'varianc'}


        # long_name = coord.attrs.get('long_name')
        
        # # assign updated coordinate
        # da = da.assign_coords({
        #     coord_name: (coord.dims, new_values)
        # })

        # # update metadata
        # da.coords[coord_name].attrs['long_name'] = long_name
        # da.coords[coord_name].attrs['units'] = target_unit

        # skip derived metadata
        # DoDo: define globally 'primary' vs 'derived' attributes  COORD_ATTR_TYPES = {'primary': {'long_name,'units'}, 'derived': {}'mean', 'varianc'}

        return da

    except Exception as e:
        print(f"Conversion failed for {coord_name}: {e}")
        return da
    
# rescale coordinate to new units
def rescale_beam_by_units(
    beam: xr.DataArray,
    target_unit: str
) -> xr.DataArray:
    """
    Convert values/data of 'beam' to target units

    Returns:
        beam (updated or original)
    """

    if target_unit is None:
        return beam

    current_unit = beam.attrs.get('units')

    if current_unit is None:
        print(f"No unit found for {beam.attrs.get('label')}, skipping conversion.")
        return beam

    try:
        new_values = rescale_by_units(beam.values, current_unit, target_unit)

        beam.values = new_values
        beam.attrs['units'] = target_unit  # only field that actually changes



        # Carefull, derived metadata is coppied too, How to andle this?
        # DoDo: define globally 'primary' vs 'derived' attributes  COORD_ATTR_TYPES = {'primary': {'long_name,'units'}, 'derived': {}'mean', 'varianc'}

        return beam

    except Exception as e:
        print(f"Conversion failed for {beam.attrs.get('label')}: {e}")
        return beam

# helper function: get units (Todo: check if still used anywhere)
def get_units(da):
    return da.attrs.get("units")

#
def convert_wavelength_2_frequency(wavelength):
    """
    Convert wavelength in units of 'm' to frequency in units of '1/s' or 'Hz'
    
    Parameters
    ----------
    wavelength : float, 
        wavelength in units of 'm'
    
    Returns
    -------
    frequency : float
        Frequency in units of '1/s' or 'Hz'
    
    """
    # calculate frequency
    frequency = c0/wavelength
    return frequency

def convert_frequency_2_wavelength(frequency):
    """
    Convert frequency in units of '1/s' or 'Hz' to wavelength in units of 'm
    
    Parameters
    ----------
    frequency : float
        Frequency in units of '1/s' or 'Hz'
    
    Returns
    -------
    wavelength : float, 
        wavelength in units of 'm'
    """
    # calculate wavelength
    wavelength = c0/frequency
    return wavelength

def set_statistics(da: xr.DataArray) -> xr.DataArray:

    da_new = da.copy() # create a copy to avoid modifying the original data
    total_sum = da.sum(skipna=True)

    for coord_name in da.coords:
        # 1. Get the coordinate as a DataArray (not .values)
        coord = da[coord_name]

        # skip non-numeric coordinates, ex. a datetime 'timestamp' (Claude, 23.10.2026)
        if not np.issubdtype(coord.dtype, np.number):
            continue

        # 2. Alignment: Ensure coord has the same dimensions as the data
        # This allows (data * coord) to work regardless of dimensionality
        weighted_coord = da * coord
        
        # 3. Calculate Center (Weighted Average)
        center = weighted_coord.sum(skipna=True) / total_sum
        
            # # 4. Calculate Spread (Weighted Standard Deviation)
            # # Formula, efficient: sqrt(mean(x^2) - mean(x)^2)
            # weighted_coord_sq = da * (coord**2)
            # mean_sq = weighted_coord_sq.sum() / total_sum
            # spread = np.sqrt(mean_sq - center**2)

        # 4. Calculate Spread (Weighted Standard Deviation)
        # Formula, conventional: sqrt(sum(w_i * (x_i - center)^2) / sum(w_i))
        deviation_sq = (coord - center)**2
        variance = (da * deviation_sq).sum(skipna=True) / total_sum
        spread = np.sqrt(variance)
        
        # 2. Add to the coordinate attributes
        da_new.coords[coord_name].attrs['center'] = center.item()       # .item() converts 0-dim DataArray to scalar
        da_new.coords[coord_name].attrs['spread'] = spread.item()

    return da_new


# helper function: get pixel size of 1D array, can bee coordinate
def pixel_size_coord(array):
    """
    Return pixel size for a 1D xarray coordinate after checking uniformity.

    Parameters
    ----------
    coord : xr.DataArray or array-like
        1D coordinate

    Returns
    -------
    float
        Pixel size (signed)
    """
    # get values from array
    if isinstance(array, xr.DataArray): # coordinate ins DataArray is itself a DataArray
        values = array.values
    else:
        values = np.asarray(array)
    pass

    # check dimension
    if values.ndim != 1:
        raise ValueError("Coordinate must be 1D")
    
    # calc difference between all values 
    diffs = np.diff(values)

    if diffs.size == 0:
        raise ValueError("Coordinate must have at least two values")
    
    abs_diffs = np.abs(diffs)       # use abs in case of decending order
    size = abs_diffs[0]             # use first elemen

    # check that all pixel size are the same
    if not np.allclose(abs_diffs, size, rtol=1e-9, atol=0.0): # rel tollerance >0, absolute tollerance = 0, (femto seconds vs GW, atol meaning less)
        raise ValueError("Coordinate is not uniformly spaced")
    
    return size


# benchmarking:

def print_time(string, timer = None):
    
    timer_new = time.perf_counter()
    
    # first one
    if timer == None:
        print(f"{string}")
    else:
        duration = timer_new - timer
        print(f"{string}: {duration:.4e} seconds!")

    return timer_new

# print info about the laser beam
def info(xa):
    print(f"laser beam:")
    print(f"  name: {xa.attrs['label']}")
    print("  variable:")
    print(f"    - {xa.name}[{xa.attrs['units']}]")

    # print coordinates
    print("  Coordinates:")
    for dim in xa.dims:
        print(f"    - {dim}[{xa.coords[dim].attrs['units']}], N={xa.coords[dim].size}")
    

if __name__ == "__main__":

    timer = print_time('start')

    import laser_beam as lb # run __init_.py to import other modules and set up units
    import matplotlib.pyplot as plt
    #ureg = pint_xarray.unit_registry

    timer = print_time('loading', timer)

    # test functions
    hello_world()

    # test unit conversion
        #W/cm²
    unit_in =  'W/cm²'
    unit_out =  'W/mm²'
    scale = lb.rescale_by_units(1, unit_in, unit_out)
    print(f"unitconversion: '{unit_in}'/'{unit_out}' = {scale}")

    # test wavelength conversion:
    wavelength_nm = 1030
    frequency = convert_wavelength_2_frequency(wavelength_nm*1e-9)
    print(f"Frequency of {wavelength_nm}nm: f={frequency:.3e}'Hz'")

    # Create a laser beam
    beam = lb.create_beam_xy(
        type="SuperGaussSquare",
        name="Test Gaussian Beam",
        func_params={
            'width_x': 3,
            'width_y': 3,
            'amplitude': 100,
        },
        axis_unit="mm",
        axis_pixelsize=0.1,
    )

    timer = print_time('calculations', timer)

    print(f"pixel size along x: {pixel_size_coord(beam["x"])}{beam["x"].attrs['units']}")
    
    #fig, axes = plt.subplots(2,1, figsize=(6,8))

    lb.plot_2D(beam)
    # lb.plot_2D(beam,ax=axes[1])
    timer = print_time('plotting', timer)

    # print info
    info(beam)

    #beam.plot()

    #print(beam)
    plt.tight_layout()
    plt.show()

    