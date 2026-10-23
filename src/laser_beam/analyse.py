import numpy as np
import xarray as xr
from scipy.optimize import curve_fit
from scipy.special import factorial

from laser_beam.utils import gauss_1D, supergauss_1D, hyperbola_1D, poly_1D, rescale_by_units
from laser_beam.visualize import add_rectangle_overlay

__all__ = [
    'fit_beam_1D',
    'print_fit_results',
    'print_m2_result',
    'fit_m2',
]

# Claude, title
def check_func_params(func_params: dict, allowed, type: str):
    """
    Raise if func_params contains keys the model doesn't know.

    Parameters
    ----------
    func_params : dict
        Fixed (non-fitted) model arguments.

    allowed : iterable of str
        Keys the model accepts.

    type : str
        Name of the model, used for the error message.
    """
    unknown = sorted(set(func_params) - set(allowed))
    if unknown:
        raise ValueError(
            f"Unknown func_params {unknown} for type '{type}'. "
            f"Allowed: {sorted(allowed)}"
        )

# title 
def poly_coeff_units(units_y: str, units_x: str, i: int) -> str:
    """
    Units of the i-th polynomial coefficient: y/x^i.

    Parameters
    ----------
    units_y : str
        Units of the data (y axis).

    units_x : str
        Units of the coordinate (x axis).

    i : int
        Index of the coefficient (0 = constant term).

    Returns
    -------
    units : str
        Units of the coefficient.

    Examples
    --------
    poly_coeff_units('W', 'mm', 2)
    """
    if i == 0 or not units_x:
        return units_y
    if i == 1:
        return f"{units_y}/{units_x}"
    return f"{units_y}/{units_x}^{i}"

# Claude, title
def fit_1D(
        x,
        y,
        type='gauss',
        start_params = None,
        func_params = None,
):
    """
    Fit 1D data with a model function.

    Parameters
    ----------
    x, y : array-like
        1D arrays of the same length.

    type : str, default='gauss', options {'gauss', 'supergauss', 'hyperbola', 'poly'}
        Model function to fit.

    start_params : tuple, optional
        Starting values of the fit parameters, estimated from the data if None.

    func_params : dict, optional
        Fixed (non-fitted) arguments of the model function, same idea as
        'func_params' in create_beam_1D. Used by:
        - 'poly': {'order': int, default=2, 'x0': float, default=0.0,
          'taylor': bool, default=False}

    Returns
    -------
    fit_results : dict
        Fit parameters {name: value}. For type='poly' the coefficients are
        named 'c0', 'c1', ... in ascending order, they are the derivatives
        at x0 if taylor=True. For type='gauss' 'width' is the 1/e^2 (D4 sigma)
        diameter, for type='supergauss' it is the FWHM and 'order' is fitted
        too (1 = gaussian, larger = flatter top).
    """

    # some validation:
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be 1D arrays of the same length")

    func_params = {} if func_params is None else dict(func_params)

    # gauss:
    if type == 'gauss':
        check_func_params(func_params, [], type)
        model = gauss_1D
        param_names = ['amplitude', 'x0', 'width']
        if start_params is None:
            amplitude_start = np.max(y)
            x0_start = np.sum(x * y) / np.sum(y)                                    # center of mass
            width_start = np.sqrt(np.sum(y * (x - x0_start)**2) / np.sum(y))        # standard deviation
            start_params = (amplitude_start, x0_start, width_start)
        lower_bounds = (0, -np.inf, 0)          # amplitude must be positive, width must be positive, x0 can be anywhere
        upper_bounds = (np.inf, np.inf, np.inf)

    # super-gaussian (width = FWHM, order fitted as well):
    elif type == 'supergauss':
        check_func_params(func_params, [], type)
        model = supergauss_1D
        param_names = ['amplitude', 'x0', 'width', 'order']
        if start_params is None:
            amplitude_start = np.max(y)
            x0_start = np.sum(x * y) / np.sum(y)                                    # center of mass
            sigma_start = np.sqrt(np.sum(y * (x - x0_start)**2) / np.sum(y))        # standard deviation
            width_start = 2.355 * sigma_start                                       # FWHM of a gaussian with that sigma
            order_start = 1.0                                                       # start as a gaussian
            start_params = (amplitude_start, x0_start, width_start, order_start)
        lower_bounds = (0, -np.inf, 0, 0.5)     # order below 0.5 is a sharp spike, not a beam
        upper_bounds = (np.inf, np.inf, np.inf, 20)

    # hyperbola:
    elif type == 'hyperbola':
        check_func_params(func_params, [], type)
        model = hyperbola_1D
        param_names = ['w0', 'x0', 'slope']
        if start_params is None:
            w0_start = np.min(y)
            # choose x0_start as the x position of the minimum (w0) value
            idx = np.argmin(y)
            x0_start = x[idx]
            slope = 1.0
            start_params = (w0_start, x0_start, slope)
        lower_bounds = (0, -np.inf, 0)          # w0 must be positive, slope must be positive, x0 can be anywhere
        upper_bounds = (np.inf, np.inf, np.inf)

    # polynomial:
    elif type == 'poly':
        check_func_params(func_params, ['order', 'x0', 'taylor'], type)
        order = int(func_params.get('order', 2))
        x0 = func_params.get('x0', 0.0)
        taylor = bool(func_params.get('taylor', False))
        if order < 0:
            raise ValueError(f"Polynomial order (order={order}) must be non-negative")

        param_names = [f'c{i}' for i in range(order + 1)]

        # curve_fit passes the parameters as scalars, poly_1D expects a list of coefficients
        def model(x, *coeffs):
            return poly_1D(x, coeffs, x0=x0, taylor=taylor)

        if start_params is None:
            # polyfit already gives the exact least squares solution, more efficient and reliable than curve_fit
            start_params = np.polynomial.polynomial.polyfit(x - x0, y, order)

            # polyfit returns polynomial coefficients, scale them up to taylor derivatives
            if taylor:
                start_params = start_params * factorial(np.arange(start_params.size))

        lower_bounds = tuple(-np.inf for _ in param_names)   # coefficients can be anywhere
        upper_bounds = tuple(np.inf for _ in param_names)

    else:
        raise ValueError(f"Unknown type '{type}'. Use 'gauss', 'supergauss', 'hyperbola' or 'poly'.")

    fit_para, _ = curve_fit(model,x, y, p0=start_params, bounds=(lower_bounds, upper_bounds))

    fit_results = {name: val for name, val in zip(param_names, fit_para)} # python magic: create dict from two lists

    return fit_results

# fit a 1D profile of the beam with a specified model
def fit_beam_1D(
    beam: xr.DataArray,
    type: str,
    start_params = None,
    func_params = None,
    n_points_fit = None,
    label = None,
    ):
    """
    Fit a 1D profile of the beam with a specified model.

    Parameters
    ----------
    beam : xr.DataArray
        1D beam to fit.

    type : str, options {'gauss', 'supergauss', 'hyperbola', 'poly'}
        Model function to fit.

    start_params : tuple, optional
        Starting values of the fit parameters, estimated from the data if None.

    func_params : dict, optional
        Fixed (non-fitted) arguments of the model function, see fit_1D.
        Stored in beam_fit.attrs['func_params'].

    n_points_fit : int, optional
        Number of points of the fit curve, same axis as the data if None.

    label : str, optional
        Label of the returned DataArray.

    Returns
    -------
    beam_fit : xr.DataArray
        The fitted curve, with attrs['fit_results'] and attrs['func_params'].

    Examples
    --------
    beam_fit = fit_beam_1D(beam, type='gauss')

    beam_fit = fit_beam_1D(
        phase,
        type='poly',
        func_params={'order': 4, 'x0': omega0, 'taylor': True},
    )
    """

    # Ensure 1D
    if beam.ndim != 1:
        raise ValueError("DataArray must be 1D")

    # extract x and y data:
    x_data = beam.coords[beam.dims[0]].values
    y_data = beam.values

    func_params = {} if func_params is None else dict(func_params)

    # fit the data:
    fit_results = fit_1D(
        x=x_data,
        y=y_data,
        type=type,
        start_params=start_params,
        func_params=func_params,
    )

    
    # get units for x and y axes
    units_x = beam.coords[beam.dims[0]].attrs.get('units', '')
    units_y = beam.attrs.get('units', '')

    # create x values for the fit curve:
    if n_points_fit is None:
        # same x axeis for fit as for data
        x_fit = x_data
    else:
        # make x axis with N points
        x_fit = np.linspace(x_data.min(), x_data.max(), n_points_fit)

    # fitting
    if type == 'gauss':
        y_fit = gauss_1D(x_fit, **fit_results)
        # amplitude has same units as y, x0 has same units as x, width has same units as x
        fit_units = [units_y, units_x, units_x]
    elif type == 'supergauss':
        y_fit = supergauss_1D(x_fit, **fit_results)
        # as gauss, plus the order, which has no units
        fit_units = [units_y, units_x, units_x, '']
    elif type == 'hyperbola':
        y_fit = hyperbola_1D(x_fit, **fit_results)
        # w0 has same units as y, x0 has same units as x, slope has units of dy/dx
        fit_units = [units_y, units_x, f"{units_y}/{units_x}"]
    elif type == 'poly':
        # fit_results holds c0, c1, ... in ascending order
        coeffs = list(fit_results.values())
        y_fit = poly_1D(x_fit, coeffs, x0=func_params.get('x0', 0.0), taylor=func_params.get('taylor', False))
        # c_i has units of y/x^i, for taylor derivatives too (d_i = i! * c_i)
        fit_units = [poly_coeff_units(units_y, units_x, i) for i in range(len(coeffs))]
    else:
        raise ValueError(f"Unknown type '{type}'. Use 'gauss', 'supergauss', 'hyperbola' or 'poly'.")


    dim = beam.dims[0]
    
    # create new DataArray for fit:
    beam_fit = xr.DataArray(y_fit, coords={dim: x_fit}, dims=[dim])

    # --- set attributes of fit beam
    # label
    if label is None:
        #beam_fit.attrs['label'] = f"{type} fit"
        beam_fit.attrs['label'] = f"{beam.attrs['label']}, fit, {type}"
    else:
        beam_fit.attrs['label'] = label

    
    # the physical quantiy of y axis (name and long_name)
    beam_fit.name = beam.name # the physical quantiy of y axis
    if 'long_name' in beam.attrs:
        beam_fit.attrs['long_name'] = beam.attrs['long_name']
    
    # unit of y axis
    beam_fit.attrs['units'] = beam.attrs.get('units', '')

    # unit of x axis
    coord_unit = beam.coords[dim].attrs.get('units', '')
    beam_fit.coords[dim].attrs['units'] = coord_unit

    # name of x axis, so data and fit on one axes share the axis label
    if 'long_name' in beam.coords[dim].attrs:
        beam_fit.coords[dim].attrs['long_name'] = beam.coords[dim].attrs['long_name']

    # Store fit_results as a nested dict
    fit_results_with_units = {
        name: {'value': val, 'units': unit}
        for name, val, unit in zip(fit_results.keys(), fit_results.values(), fit_units)
    }
    beam_fit.attrs["fit_results"] = fit_results_with_units

    # Store the fixed (non-fitted) model arguments separately
    beam_fit.attrs["func_params"] = func_params

    return beam_fit

def print_fit_results(beam_fit: xr.DataArray):
    
    print(f"Results: {beam_fit.attrs['label']}")
    for param, value in beam_fit.attrs["fit_results"].items():
        print(f"  {param}: {value['value']:.4f} {value['units']}")

    # fixed (non-fitted) model arguments
    func_params = beam_fit.attrs.get("func_params")
    if func_params:
        print("  fixed:")
        for param, value in func_params.items():
            print(f"    {param}: {value}")

# fit M2
def fit_m2(
    beam: xr.DataArray,
    wavelength: float,
    n_ok = 3,
    n_point_fit: int = 100,
    label: str = None,
    ):

    if label is None:
        label = beam.attrs['label']

    beam_fit = fit_beam_1D(beam,
        type='hyperbola',
        n_points_fit=n_point_fit,
        label=label,
        )
    
    fit_results = beam_fit.attrs['fit_results']

    # get fit values
    x0 = fit_results['x0']['value']
    waist = fit_results['w0']['value']
    divergence = fit_results['slope']['value']

    # get units
    x_unit = fit_results['x0']['units']
    waist_unit = fit_results['w0']['units']
    divergence_unit = fit_results['slope']['units']
    

    # convert to SI
    waist = rescale_by_units(waist, waist_unit, 'm')
    divergence = rescale_by_units(divergence, divergence_unit, 'dimensionless')  # ex: 'μm/mm' -> scaling 1e-3 

    # calucalte M2
    m2 = waist * divergence * np.pi / wavelength

    # calculate Railigh length considering M2
    rayleigh_length = np.pi * waist**2 / (m2 * wavelength)

    # convert back to x axis unit
    rayleigh_length = rescale_by_units(rayleigh_length,'m',x_unit)

    x_data = beam.coords[beam.dims[0]].values

    # count data points within raileigh length
    low, high = x0 - rayleigh_length, x0
    n_waist_l = np.sum((x_data >= low) & (x_data <= high))
    ok_waist_l = n_waist_l >= n_ok

    low, high = x0, x0 + rayleigh_length
    n_waist_r = np.sum((x_data > low) & (x_data <= high))
    ok_waist_r = n_waist_r >= n_ok

    low = x0 - 2* rayleigh_length
    n_slope_l = np.sum(x_data <= low)
    ok_slope_l = n_waist_l >= n_ok

    high = x0 + 2* rayleigh_length
    n_slope_r = np.sum(x_data >= high)
    ok_slope_r = n_waist_l >= n_ok

    # --- anotate beam_fit --- 
    # (keep in mind that fit_results still points to beam_fit.attrs['fit_results'])

    # add M2 result to label (plot in legend)
    label = beam_fit.attrs['label']
    #label = f"{label} fit, M2={m2:.3f}"
    #label = f"{label}$_{{fit}}$, $M^2$={m2:.3f}"
    label = f'{label}$_{{\\mathrm{{fit}}}}, M^2={m2:.3f}$'
    beam_fit.attrs['label'] = label

    fit_results['wavelength'] = {
        'value': wavelength * 1e9,
        'units': 'nm'
    }
    
    fit_results['rayleigh_length'] = {
        'value': rayleigh_length,
        'units': x_unit,
    }

    fit_results['m2'] = {
        'value': m2,
        'units': ''
    }

    # set dictionary for data coverate fit_results['data_coverage']['wais_l']['n']/['ok']
    fit_results['data_coverage'] = {}

    fit_results['data_coverage'].update({
        'waist_l': {'n': n_waist_l, 'ok': ok_waist_l},
        'waist_r': {'n': n_waist_r, 'ok': ok_waist_r},
        'slope_l': {'n': n_slope_l, 'ok': ok_slope_l},
        'slope_r': {'n': n_slope_r, 'ok': ok_slope_r},
    })

    # add overlays
    dim = beam.dims[0]

    ranges = [
        (x0 - rayleigh_length, x0 + rayleigh_length, 'waist'),
        (np.min(x_data), x0 - 2* rayleigh_length, 'slope left'),
        (x0 + 2* rayleigh_length, np.max(x_data),'slope right'),
    ]
    rect_style={
        'edgecolor': 'none',
        "facecolor": (0.5, 0.5, 0.5, 0.03),  # light grey with transparency
        # "linewidth": 0.5,
        # 'linestyle': "--",
    }

    label_style = {
        "fontsize": 9,
        "color": "black",
        "ha": "left",
        "va": "bottom",
        "bbox": {
            "facecolor": (1, 1, 1, 0.6),  # soft white, semi-transparent
            "edgecolor": "none",
            "pad": 1,
        },
    }

    for start, stop, label in ranges:
        overlay_dims = {
            dim: {
                "start": start,
                "stop": stop,
                "units": x_unit,
            }
        }
        add_rectangle_overlay(beam_fit, overlay_dims, label, rect_style= rect_style, label_style=label_style)

    return beam_fit

# print m2 fit results to schreen
def print_m2_result(da: xr.DataArray):
    r = da.attrs["fit_results"]
    
    print(f"Fit Results: {da.label}")
    print(f"  wavelength      : {r['wavelength']['value']:.0f} {r['wavelength']['units']}\n")
    
    print("fit parameter")
    print(f"  w0              : {r['w0']['value']:.3f} {r['w0']['units']}")
    print(f"  x0              : {r['x0']['value']:.3f} {r['x0']['units']}")
    print(f"  slope           : {r['slope']['value']:.3f} {r['slope']['units']}")
    print(f"  rayleigh_length : {r['rayleigh_length']['value']:.3f} {r['rayleigh_length']['units']}")
    print(f"  M2              : {r['m2']['value']:.3f}")
    
    dc = r["data_coverage"]
    print("\n  data_coverage:")
    print(f"    waist_l : n={dc['waist_l']['n']}, ok={dc['waist_l']['ok']}")
    print(f"    waist_r : n={dc['waist_r']['n']}, ok={dc['waist_r']['ok']}")
    print(f"    slope_l : n={dc['slope_l']['n']}, ok={dc['slope_l']['ok']}")
    print(f"    slope_r : n={dc['slope_r']['n']}, ok={dc['slope_r']['ok']}")


# Example usage:
if __name__ == "__main__":
    import laser_beam as lb
    import matplotlib.pyplot as plt
    
    beam = lb.create_beam_xy(
        type = "Gauss",
        func_params={
            'width_x': 40,
            'width_y': 40,
        },
        axis_unit='mm',
        axis_x_N=100,
        axis_y_N=100,
    )

    beam_red = lb.cross_section(beam,
        y=(-1,1,'mm'),
        label = 'Lineout',
    )

    beam_fit = fit_beam_1D(beam_red, type='gauss')
    print_fit_results(beam_fit)

    #beam_fit.plot()
    lb.plot_1D(beam_fit)

    plt.tight_layout()
    plt.show()