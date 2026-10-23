import xarray as xr
import numpy as np
import warnings
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
#from mpl_toolkits.axes_grid1 import make_axes_locatable     # handles positioning of colorbar
import matplotlib.colors as colors

# import all functions from all modules in laser_beam
from laser_beam.utils import rescale_by_units, rescale_coord_by_units, rescale_beam_by_units, get_units
from laser_beam.utils_xr import real, imag, amplitude, phase

__all__ = ['plot_2D', 'plot_1D', 'plot_1D_obs',
            'add_rectangle_overlay',
            'label_with_units',
            'STYLE_POINTS', 'STYLE_FIT',
            'STYLE_M2_FIT',
            ]

# plot_complex options mapped onto the component functions, which carry the
# metadata with them: a phase comes back in 'rad' and labelled 'φ', so the
# colourbar describes what is actually plotted. 'abs' and 'angle' are the
# older spellings of 'amplitude' and 'phase', kept so existing calls still work
_COMPLEX_COMPONENTS = {
    'real': real,
    'imag': imag,
    'abs': amplitude,
    'amplitude': amplitude,
    'angle': phase,
    'phase': phase,
}




def plot_1D(
    beam: xr.DataArray,
    plot_style: dict =None,
    title: str = None,
    title_show: bool = True,
    coord: str = None,
    plot_complex = 'amplitude',     # options: 'abs'/'amplitude', 'angle'/'phase', 'real', 'imag'
    x_plot_units: str = None,
    x_label_show: bool = True,
    x_label: str = None,
    y_plot_units: str = None,
    y_label_show: bool = True,
    y_label: str = None,
    legend_show: bool = True,
    legend_label: str = None,
    legend_kwargs=None,
    plot_units_brackets = ('(',')'),
    overlays_show: bool = True,
    overlays_label_show: bool = True,
    ax=None,
    **kwargs
    ) -> Axes:

    # validate input: either a single DataArray or a list of DataArrays
    if not isinstance(beam, xr.DataArray):
        raise ValueError("Input must be an xarray DataArray.")

    
    # Copy to avoid mutating the caller's DataArray
    beam = beam.copy(deep=True)

    # ToDo: check shape of beam

    # prepare plot styles and merge with existing ones in beam.attrs
    beam = prepare_da_plot_style(beam, plot_style)



    # remove singleton dimensions (ex.: a single wavelength or a single propagation distance)
    beam = beam.squeeze()

    # ---- reduce a complex beam to the requested component ---
    # must happen before the target units are stamped onto the axes below,
    # a phase comes back in 'rad' and has to be stamped as 'rad'
    # check if the requested component is valid (even if not complex, fail early)
    if plot_complex not in _COMPLEX_COMPONENTS:
        raise ValueError(f"Invalid plot_complex value: {plot_complex}. Must be one of {_COMPLEX_COMPONENTS.keys()}.")

    # only if the DataArray is complex, extract the requested component (amplitude, phase, real, imag)
    if np.iscomplexobj(beam):
        # extract the requested component from the complex DataArray
        beam = _COMPLEX_COMPONENTS[plot_complex](beam)

    # ToDo: handle more than one non-singleton dimension (select or loop), same open point as in plot_2D
    non_singleton_dims = [dim for dim in beam.dims if beam.sizes[dim] > 1]

    if len(non_singleton_dims) < 1:
        raise ValueError(f"DataArray needs at least 1 non-singleton dimension to plot, found: {beam.dims}")

    # determin target unis for plotting, use first DataArray as reference, convert others if necessary
    x_dim = non_singleton_dims[0]

    # x axis: the dimension coordinate by default, or a secondary coordinate on that dimension (ex.: 'wavelength' on 'omega')
    coord_x_name = x_dim if coord is None else coord

    if coord_x_name not in beam.coords:
        raise KeyError(f"Coordinate '{coord_x_name}' not found. Available: {list(beam.coords)}")

    coord_x = beam.coords[coord_x_name]

    if coord_x.dims != (x_dim,):
        raise ValueError(f"Coordinate '{coord_x_name}' must be 1D along '{x_dim}', found dims {coord_x.dims}")

    if ax is None:
        ax = plt.gca()
    
    # Check if the axis already has a target unit stored
    x_target_units = getattr(ax, '_target_x_units', None)

    # If no axis units are defined yet, check the user override or the coordinate attributes
    if x_target_units is None:
        if x_plot_units:
            x_target_units = x_plot_units
        else:
            x_target_units = coord_x.attrs.get("units")
            
        # Stamp the finalized target unit onto the axis for subsequent calls
        ax._target_x_units = x_target_units

    # Check if the axis already has a target unit stored
    y_target_units = getattr(ax, '_target_y_units', None)

    # If no axis units are defined yet, check the user override or the coordinate attributes
    if y_target_units is None:
        if y_plot_units:
            y_target_units = y_plot_units
        else:
            y_target_units = beam.attrs.get('units')
            
        # Stamp the finalized target unit onto the axis for subsequent calls
        ax._target_y_units = y_target_units


    # rescale x coordinate and adjust units
    if coord_x.attrs.get("units") != x_target_units:
        beam = rescale_coord_by_units(beam, coord_x_name, x_target_units)
        coord_x = beam.coords[coord_x_name]

    # rescale y axis and adjsut units
    if beam.attrs.get('units') != y_target_units:
        beam.values = rescale_by_units(beam.values, beam.attrs.get('units'), y_target_units)
        beam.attrs['units'] = y_target_units

    # handle multiple coordinate names (ex.: 'Length, Distance (mm))
    x_name = coord_x.attrs.get('long_name', x_dim)
    x_names_list = getattr(ax, '_x_names_list', [])
    if x_name not in x_names_list:
        x_names_list.append(x_name)
    ax._x_names_list = x_names_list

    y_name = beam.attrs.get('long_name', beam.name)
    y_names_list = getattr(ax, '_y_names_list', [])
    if y_name not in y_names_list:
        y_names_list.append(y_name)
    ax._y_names_list = y_names_list


    # legend
    # append legend label (1. fct. arg. legend_label -> 2. beam.attrs[label] -> 3. beam.name)
    # Resolve your label priority cleanly
    if legend_label is None:
        legend_label = beam.attrs.get('label', beam.name)



    # get plot style for this da
    plot_style = beam.attrs.get("plot_style", {}).copy() # .copy() so that pop below doesn't modify original dict

    # determin the "kind" of plot (default to line)
    plot_kind = plot_style.pop("kind", "line")

    # Dispatch Matplotlib
    if plot_kind == 'line':
        ax.plot(coord_x.values, beam.values, label = legend_label, **plot_style, **kwargs) # label is used for legend
    #ToDo: implement this properly with plot styles and kwargs, needed for histogramm
    elif plot_kind == 'bar':
        print(f"Plotting '{beam.name}' as bar plot")
        ax.bar(coord_x.values, beam.values, legend = legend_label) # ToDo: add plot_styles
    else:
        raise ValueError(f"Unsupported plot kind: '{plot_kind}'. Supported kinds are 'line' and 'bar'.")

    # overlays are positioned in dimension coordinates, they don't apply to a secondary coordinate
    if overlays_show and coord_x_name != x_dim and beam.attrs.get('overlays'):
        warnings.warn(
            f"Overlays are skipped: they are positioned along '{x_dim}', the plot uses the coordinate '{coord_x_name}'.",
            RuntimeWarning,
        )
        overlays_show = False

    # plot overlays
    if overlays_show == True:
        apply_overlays(ax, beam,
            x_dim, beam.name,
            x_target_units, y_target_units,
            show_labels = overlays_label_show,
            )

    # --- set labels ----

    # use title from first plotting call
    if title_show and ax.get_title() == '':
        if title is None:
            # 'title' names the whole measurement, 'label' only this trace
            if 'title' in beam.attrs:
                title = beam.attrs['title']
            elif 'label' in beam.attrs:
                title = beam.attrs['label']
            else:
                title = beam.name
        ax.set_title(title)

    # x axis label
    if x_label_show:
        if x_label is None:
            x_label = label_with_units(', '.join(x_names_list), x_target_units, plot_units_brackets)
        ax.set_xlabel(x_label)

    # y axis label
    if y_label_show:
        if y_label is None:
            y_label = label_with_units(', '.join(y_names_list), y_target_units, plot_units_brackets)
        ax.set_ylabel(y_label)

    # only draw/update the legend if legend_show is True
    if legend_show:
        # uses labels attached in ax.plot(... label = legend_label)
        ax.legend(**(legend_kwargs or {}))

    return ax 


def plot_1D_obs(
    da,
    plot_styles=None,
    title = None,
    title_show = True,
    x_plot_units = None,
    x_label_show = True,
    x_label = None,
    y_plot_units = None,
    y_label_show = True,
    y_label = None,
    legend_show = True,
    legend_kwargs=None,
    plot_units_brackets = ('(',')'),
    overlays_show = True,
    overlays_label_show = True,
    ax=None,
    **kwargs
    ):

    # validate input: either a single DataArray or a list of DataArrays
    if isinstance(da, xr.DataArray):
        da_list = [da]
    elif isinstance(da, list) and all(isinstance(d, xr.DataArray) for d in da):
        da_list = da
    elif isinstance(da, xr.Dataset):
        # take all data variables from dataset
        da_list = list(da.data_vars.values())
        if title is None:
            title =da.attrs.get('title',None)
            print(f"title in plot: {title}")

    else:
        raise ValueError("Input must be an xarray DataArray.")
    
    # Normalize styles to a list of dicts
    if plot_styles is None:
        plot_styles = [{}] * len(da_list)
    elif isinstance(plot_styles, dict):
        plot_styles = [plot_styles] * len(da_list)
    elif isinstance(plot_styles, list):
        # Optional: check if lengths match
        if len(plot_styles) != len(da_list):
            print(f"Warning: styles length ({len(plot_styles)}) != da_list length ({len(da_list)})")
    else:
        raise ValueError("plot_styles must be a dict, a list of dicts, or None.")
    
    # copy to avoid mutating the caller's DataArray
    da_list = [da.copy() for da in da_list]

    # prepare plot styles and merge with existing ones in da.attrs
    da_list = [prepare_da_plot_style(da, style) for da, style in zip(da_list, plot_styles)]

    # determin target unis for plotting, use first DataArray as reference, convert others if necessary
    first_coord = da_list[0].coords[da_list[0].dims[0]]
    first_units = get_units(first_coord)
    first_units_y = da_list[0].units


    x_target_units = x_plot_units if x_plot_units is not None else first_units
    y_target_units = y_plot_units if y_plot_units is not None else first_units_y

    coord_x_names = []
    coord_y_names = []

    # get dimensions, coordinates and units
    for idx, da in enumerate(da_list):
        # x axis
        dim = da.dims[0]
        coord = da.coords[dim]
                
        x_units = get_units(coord)
        y_units = da.units
        coord_x_name = coord.attrs.get('long_name', dim)  # get long name if exists otherwise use dim name
        coord_y_name = da.attrs.get('long_name', da.name)  # get long name if exists otherwise use da name

        #print(f"da: {da.name}, corrd_y_name: {coord_y_name}")
        
        # convert units if necessary
        if x_units != x_target_units:

            new_coord = rescale_by_units(coord.values, x_units, x_target_units)

            da = da.assign_coords({dim: (coord.dims, new_coord)})   
            da.coords[dim].attrs['units'] = x_target_units
        
            # write back to list
            da_list[idx] = da
            x_units = x_target_units
        
        if y_units != y_target_units:

            da = da.copy(data=rescale_by_units(da.values, y_units, y_target_units))
            da.attrs['units'] = y_target_units

            # write back to list
            da_list[idx] = da
            y_units = y_target_units

        # get all coordinate names for labeling
        if coord_x_name not in coord_x_names:
            coord_x_names.append(coord_x_name)


        # # --- y axis --- da.units and da.name
        # # check units (ToDo: conversion if necessary)
        # if da.units != first_units_y:
        #     raise ValueError(f"not using the same units: '{first_units_y}' & '{da.units}'")

        if coord_y_name not in coord_y_names:
            coord_y_names.append(coord_y_name)

     # --- plotting ---
    if ax is None:
        ax = plt.gca()

    for da in da_list:
        # extact coordinate for x axis
        dim = da.dims[0]
        coord = da.coords[dim]

        # get plot style for this da
        plot_style = da.attrs.get("plot_style", {})

        # determin the "kind" of plot (default to line)
        plot_kind = plot_style.pop("kind", "line")

        # Dispatch Matplotlib
        if plot_kind == 'line':
            ax.plot(coord.values, da.values, **plot_style, **kwargs)
        #ToDo: implement this properly with plot styles and kwargs, needed for histogramm
        elif plot_kind == 'bar':
            print(f"Plotting '{da.name}' as bar plot")
            ax.bar(coord.values, da.values) # ToDo: add plot_styles
        else:
            raise ValueError(f"Unsupported plot kind: '{plot_kind}'. Supported kinds are 'line' and 'bar'.")
    
    # plot overlays
    if overlays_show == True:
        for da in da_list:
            dim = da.dims[0]
            apply_overlays(ax, da, 
                dim, da.name, 
                x_target_units, y_target_units, 
                show_labels = overlays_label_show,
                )

    # --- set labels ----
    # title
    if title_show:
        if title is None:
            # 'title' names the whole measurement, 'label' only this trace
            if 'title' in da.attrs:
                title = da.attrs['title']
            elif 'label' in da.attrs:
                title = da.attrs['label']
            else:
                title = da.name
        ax.set_title(title)

    # get brackets for units
    left_br, right_br = plot_units_brackets

    # x axis label
    if x_label_show:
        if x_label is None:
            x_label = f"${', '.join(coord_x_names)}$ {left_br}{x_target_units}{right_br}"
        ax.set_xlabel(x_label)

    # y axis label
    if y_label_show:
        if y_label is None:
            y_label = f"${', '.join(coord_y_names)}$ {left_br}{y_target_units}{right_br}"
        ax.set_ylabel(y_label)

    # set legend
    if legend_show:
        legend_labels = [da.attrs.get('label', da.name) for da in da_list]
        ax.legend(legend_labels,**(legend_kwargs or {}))

    return ax 



def plot_2D(
    da: xr.DataArray,
    x = None,                       # dim or coordinate to plot as x axis
    y = None,                       # dim or coordinate to plot as y axis
    log_scale = False,
    value_range = None,            # options: None or (vmin, vmax)
    coord_range = None,            # 
    plot_complex = 'amplitude',           # opions: 'abs'/'amplitude', 'angle'/'phase', 'real', 'imag'
    title = None,
    title_show = True,
    x_label_show = True,
    y_label_show = True,
    #secondary_axis = None,          # options: ('None','angle', 'focus size')
    plot_unit_x = None,
    plot_unit_y = None,
    plot_unit_z = None,
    plot_units_brackets = ('(',')'),
    cbar_show = True,
    cbar_label_show = True,
    cmap="jet", # 'viridis'
    overlays_show = True,
    overlays_label_show = True,
    aspect_match = True,  # handled by units
    ax=None,
    **kwargs):
    
    """
    Docstring for plot_2D
    
    """ 

    # Copy to avoid mutating the caller's DataArray
    da = da.copy()

    da = da.squeeze()

    # ---- reduce a complex beam to the requested component ---
    # check if the requested component is valid (even if not complex, fail early)
    if plot_complex not in _COMPLEX_COMPONENTS:
            raise ValueError(f"Invalid plot_complex value: {plot_complex}. Must be one of {_COMPLEX_COMPONENTS.keys()}.")
    
    # only if the DataArray is complex, extract the requested component (amplitude, phase, real, imag)
    if np.iscomplexobj(da):        
        # extract the requested component from the complex DataArray
        da = _COMPLEX_COMPONENTS[plot_complex](da)

    # --- Get dims, coords and units
    # ToDo: handle higher dimensions, maybe first 2 non-singleton dimensions
    # remove singleton dimensions 
    non_singleton_dims = [dim for dim in da.dims if da.sizes[dim] > 1]

    if len(non_singleton_dims) < 2:
            raise ValueError(f"DataArray needs at least 2 dimensions to plot, found: {da.dims}")

    if x is None:
        x_name = non_singleton_dims[0]
    else:
        x_name = x
    if y is None:
        y_name = non_singleton_dims[1]
    else: 
        y_name = y

    # # --- ADD THIS SWAP BLOCK HERE ---
    # # If x_name or y_name are coordinates but not yet primary dimensions, swap them
    # if x_name in da.coords and x_name not in da.dims:
    #     da = da.swap_dims({da[x_name].dims[0]: x_name})
    # if y_name in da.coords and y_name not in da.dims:
    #     da = da.swap_dims({da[y_name].dims[0]: y_name})

    # ToDo: validate the squezing

    # Validate that the chosen coordinates/dimensions actually exist in the data
    if x_name not in da.coords and x_name not in da.dims:
        raise ValueError(f"Coordinate/Dimension '{x_name}' not found in DataArray.")
    if y_name not in da.coords and y_name not in da.dims:
        raise ValueError(f"Coordinate/Dimension '{y_name}' not found in DataArray.")


    # x_dim, y_dim = non_singleton_dims[:2]
    # coord_x_name = x_dim
    # coord_y_name = y_dim

    #coord_names = list(da.coords.keys())

    # # handle secondary axes
    # if secondary_axis == 'angle':
    #     # check if angle_x and y secondary coordinates excists
    #     if 'θ_x' in da.coords and 'θ_y' in da.coords:
    #         coord_x_name = 'θ_x'
    #         coord_y_name = 'θ_y'
    #         #print(f"coordinates 'θ_x' and 'θ_y' are part of coordinates: {coord_names}")
    #     else:
    #         print(f"coordinates 'θ_x' and 'θ_y' are not part of coordinates: {coord_names}")
    # elif secondary_axis == 'focus size':
    #     if'x_focus' in da.coords and 'y_focus' in da.coords:
    #         coord_x_name = 'x_focus'
    #         coord_y_name = 'y_focus'
    #         #print(f"coordinates 'x_focus' and 'y_focus' are part of coordinates: {coord_names}")
    # else:
    #     pass
    #     #print(f"Using primary coordinates: {coord_x_name} and {coord_y_name}")

    # Attempt unit conversion if requested
    da = rescale_coord_by_units(da, x_name, plot_unit_x)
    da = rescale_coord_by_units(da, y_name, plot_unit_y)
    da = rescale_beam_by_units(da, plot_unit_z)

    coord_x = da.coords[x_name]
    coord_y = da.coords[y_name]



    # get 
    unit_x = get_units(coord_x)
    unit_y = get_units(coord_y)

    # print(f"x: 'plot unit' {plot_unit_x} -> 'unit' {unit_x}")
    # print(f"y: 'plot unit' {plot_unit_y} -> 'unit' {unit_y}")
    



    # coordinate label
    if da.attrs.get('long_name') is not None:
        cbar_name = da.attrs['long_name']
    else:
        cbar_name = da.name
    if coord_x.attrs.get('long_name') is not None:
        coord_x_label = coord_x.attrs['long_name']
    else:
        coord_x_label = x_name

    if coord_y.attrs.get('long_name') is not None:
        coord_y_label = coord_y.attrs['long_name']
    else:
        coord_y_label = y_name



    # handle range of coordinates
    if coord_range is not None and np.isscalar(coord_range):
        # symmetric range around 0
        coord_range = [-coord_range, coord_range,-coord_range, coord_range]




    # lin vs log scale

    if log_scale == True:

        # Log scale requires strictly positive values, set's negative values to NaN
        da = da.where(da > 0)
        
        if value_range is None:
            kwargs["norm"] = colors.LogNorm()
        else: # set vmin and vmax for log scale
            kwargs["norm"] = colors.LogNorm(vmin=value_range[0], vmax=value_range[1])


    if ax is None:
        # make new figure
        fig, ax = plt.subplots()

    # print(da.dims)
    # for d in da.dims:
    #     print(d, da.coords[d].values)

    # note that da.plot() handles centering of pixels extends range by pixel_size/2 to each side
    # common cryptic error if ax[0] is passed instead of ax[0,0] with subplots

    # 1. Squeeze out the length-1 dimensions from theta
    # theta_1d = da[x_name].squeeze()

    # # 2. Attach it to your main DataArray (let's call it ds or da)
    # da = da.assign_coords(x_name=theta_1d)

    # da = da.assign_coords({x_name: da[x_name].squeeze()})
    # da = da.assign_coords({y_name: da[y_name].squeeze()})

    # if da.assign_coords[x_name].ndim > 1:
    #     raise ValueError(
    #         f"Coordinate '{x_name}' is multidimensional {da.assign_coords[x_name].dims}. "
    #         f"Please slice your data or interpolate onto a shared grid before calling plot_2D."
    #     )

    plot_obj = da.plot(
        x = x_name,
        y = y_name,
        cmap = cmap,
        add_colorbar=False, # add colorbar manually (correct position)
        ax = ax,
        **kwargs
    )

    # handle coordinate range
    if coord_range is not None:
        ax.set_xlim(coord_range[0], coord_range[1])
        ax.set_ylim(coord_range[2], coord_range[3])

    # handle aspect ratio when not defined (this really wasn't fun)
    if aspect_match:
        if unit_x == unit_y:
            ax.set_aspect('equal')
            
            #print("units x/y are same -> aspect = 1")
        else:
            # if units are compatible, set aspect using unit conversion
            try:
                # get data range
                x_range = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
                y_range = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
                # get ratio of units
                aspect = rescale_by_units(1, unit_y, unit_x)
                # rescale box instead of setting aspect (doesn't work if = 10, aspect OK, but size off)
                ax.set_box_aspect(y_range / x_range * aspect)
            
            except ValueError as e:
                print(f"With aspect_match: {e}")


    # colorbar positioning magic
    if cbar_show:
        cax = ax.inset_axes([1.05, 0, 0.05, 1])  # [x, y, width, height] in axes coords
        cbar = plt.colorbar(plot_obj, cax=cax)

    # set color bar label
    if cbar_show == True and cbar_label_show == True:
        label = label_with_units(cbar_name, get_units(da), plot_units_brackets)
        cbar.set_label(label)

    # set x and y label
    if x_label_show == True:    
        label = label_with_units(coord_x_label, unit_x, plot_units_brackets)
        ax.set_xlabel(label)
    else:
        ax.set_xlabel("")
    if y_label_show == True:
        label = label_with_units(coord_y_label, unit_y, plot_units_brackets)
        ax.set_ylabel(label)
    else:
        ax.set_ylabel("")


    # set title
    if title_show:
        if title is None:
            # 'title' names the whole measurement, 'label' only this trace
            if 'title' in da.attrs:
                title = da.attrs['title']
            elif 'label' in da.attrs:
                title = da.attrs['label']
            else:
                title = da.name
        ax.set_title(title)

    # plot overlays:
    if overlays_show == True:
        apply_overlays(ax, da,
            x_name, y_name,         # not sure what happens when using seconday coordinates coord.name != dim.name
            #x_dim, y_dim, 
            unit_x, unit_y, 
            show_labels = overlays_label_show,
        )
        

    return ax, plot_obj

# some helper functions

# build an axis label from a quantity name and its units
def label_with_units(name: str, units: str,
    brackets: tuple = ('(', ')'),
    ) -> str:
    """
    Join a quantity name and its units into an axis or colorbar label.

    Formats as 'Intensity (W/cm²)'. Units that carry no symbol to print need
    special care, otherwise the label ends up as 'Intensity ()' for a
    dimensionless quantity or 'Intensity (None)' when the attribute is
    missing entirely. Those two cases mean different things: '' is
    deliberately dimensionless, None is absent metadata.

    Parameters
    ----------
    name : str
        Quantity name, ex. 'Intensity' or the contents of 'long_name'.

    units : str
        Unit string, ex. 'W/cm²'. May be '' (dimensionless) or None (unset).

    brackets : tuple, default=('(', ')')
        Left and right bracket placed around the units.

    Returns
    -------
    output : str
        Label ready for set_xlabel, set_ylabel or set_label.

    Examples
    --------
    label_with_units(name='Intensity', units='W/cm²')

    label = label_with_units(
        name='x',
        units='mm',
        brackets=('[', ']'),
    )
    """
    left_br, right_br = brackets

    # units is dimensionless or absent
    if units in ('', None):
        label = name  # no units to print
    # unit is present
    else:
        label = f"{name} {left_br}{units}{right_br}"
    
    return label


# apend rectangle over lay
def add_rectangle_overlay(beam, overlay_dims, label, rect_style=None, label_style=None):
    if "overlays" not in beam.attrs:
        beam.attrs["overlays"] = []

    rect_style_default = {
        "edgecolor": "r",
        "facecolor": (1, 0, 0, 0.4),
        "linewidth": 1,
    }

    label_style_default = {
        "fontsize": 10,
        "color": "red",
        "ha": "left",
        "va": "bottom",
        "bbox": {
            "facecolor": "white",
            "alpha": 0.5,
            "edgecolor": "none",
            "pad": 1,
        },
    }

    beam.attrs["overlays"].append({
        "type": "rectangle",
        "dims": overlay_dims,
        "label": label,
        "rect_style": {**rect_style_default, **(rect_style or {})},
        "label_style": {**label_style_default, **(label_style or {})},
    })

# (obselete, subset of rectangle) helper function to draw 
def draw_box(ax, overlay, x_params, y_params, show_label):
    """Logic specifically for rendering a box and its label."""
    dims = overlay.get("dims", {})
    style = overlay.get("style", {})
    
    # --- X Bounds ---
    if x_params['dim_name'] in dims:
        d = dims[x_params['dim_name']]
        x0, x1 = rescale_by_units([d["start"], d["stop"]], d['units'], x_params['units'])
    else:
        x0, x1 = ax.get_xlim()

    # --- Y Bounds ---
    if y_params['dim_name'] in dims:
        d = dims[y_params['dim_name']]
        y0, y1 = rescale_by_units([d["start"], d["stop"]], d['units'], y_params['units'])
    else:
        y0, y1 = ax.get_ylim()

    # --- Geometry Calculation ---
    x_plot, y_plot = min(x0, x1), min(y0, y1)
    width, height = abs(x1 - x0), abs(y1 - y0)

    # Add the Rectangle
    rect = Rectangle((x_plot, y_plot), width, height, **style)
    ax.add_patch(rect)

    # --- Label Logic ---
    # ToDo: add label style
    label = overlay.get("label")
    if show_label and label:
        # Calculate offset (2% of current view)
        dx = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        dy = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        
        ax.text(
            x_plot + dx, y_plot + dy, label,
            fontsize=10, color='red',
            horizontalalignment='left', verticalalignment='bottom',
            bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1)
        )

# draw rectangle
def draw_rect(ax, overlay, x_params, y_params, show_label):
    """
    Unified renderer for:
      - boxes (both x & y dims present)
      - axvspan-like (only x dim present)
      - axhspan-like (only y dim present)
      - full-axes fallback (no dims)
    """

    dims = overlay.get("dims", {})
    rect_style = overlay.get('rect_style', {})
    label_style = overlay.get('label_style',{})

    # -------------------------
    # X bounds
    # -------------------------
    if x_params["dim_name"] in dims:
        d = dims[x_params["dim_name"]]
        x0, x1 = rescale_by_units(
            [d["start"], d["stop"]],
            d["units"],
            x_params["units"]
        )
    else:
        x0, x1 = ax.get_xlim()

    # -------------------------
    # Y bounds
    # -------------------------
    if y_params["dim_name"] in dims:
        d = dims[y_params["dim_name"]]
        y0, y1 = rescale_by_units(
            [d["start"], d["stop"]],
            d["units"],
            y_params["units"]
        )
    else:
        y0, y1 = ax.get_ylim()

    # -------------------------
    # Geometry
    # -------------------------
    x_plot, y_plot = min(x0, x1), min(y0, y1)
    width = abs(x1 - x0)
    height = abs(y1 - y0)

    rect = Rectangle((x_plot, y_plot), width, height, **rect_style)
    ax.add_patch(rect)

    # -------------------------
    # Label
    # -------------------------
    label = overlay.get("label")
    if show_label and label:
        dx = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        dy = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])

        # split bbox from text kwargs
        text_kwargs = {k: v for k, v in label_style.items() if k != "bbox"}
        bbox_kwargs = label_style.get("bbox", None)

        ax.text(
            x_plot + dx,
            y_plot + dy,
            label,
            bbox=bbox_kwargs,
            **text_kwargs,
        )

# helper function to apply helper functions
def apply_overlays(ax, da, x_dim, y_dim, unit_x, unit_y, show_labels):
    """
    Dispatcher to handle different overlay types.
    Can be called from plot_1D or plot_2D.
    """
    # pack dimension and unit for the x and y axes
    x_params = {'dim_name': x_dim, 'units': unit_x}
    y_params = {'dim_name': y_dim, 'units': unit_y}

    # Map overlay types to their respective drawing functions
    dispatch_map = {
        "box": draw_box,
        'rectangle': draw_rect,
        # "line": draw_line,  # Future expansion
    }

    # loop through overlays:
    for overlay in da.attrs.get("overlays", []):
        overlay_type = overlay.get("type")
        
        if overlay_type in dispatch_map:
            # Call the specific function (e.g., draw_box)
            dispatch_map[overlay_type](ax, overlay, x_params, y_params, show_label=show_labels)
        else:
            print(f"Warning: overlay type '{overlay_type}' not defined.")

def prepare_da_plot_style(da, plot_style=None):
    # Copy to avoid mutating the caller's DataArray
    da_ready = da.copy()

    # merge plot style with existing one in da.attrs
    style_base = da_ready.attrs.get("plot_style", {})
    if plot_style:
        style_base.update(plot_style)

    # write back to da_ready
    da_ready.attrs["plot_style"] = style_base

    return da_ready


STYLE_POINTS = {
    'kind': 'line',
    'linestyle': 'None',
    'marker': 'o',
    'markerfacecolor': 'none',   # makes it hollow
}

STYLE_FIT = {
    'kind': 'line',
    'linestyle': '-',
    'marker': 'None',
    'linewidth': 1,  # Thin line
    'alpha': 0.8,    # Slightly transparent so data pops
}

# colors I like
color1 = '#ec0868'
color2 = '#fc2f00'
color3 = '#ec7d10'
color4 = '#ffbc0a'


# some style template
STYLE_M2_FIT = [STYLE_POINTS| {"color": color2},
                STYLE_POINTS| {"color": color4},
                STYLE_FIT| {"color": color2},
                STYLE_FIT| {"color": color4},
                ]
# some testing
if __name__ == "__main__":
     
    print("running visualize.py as main")
    print("break here")

    import laser_beam as lb

    beam_1 = lb.create_beam_xy(
        label = 'Beam 1',
        name='Height',
        units='miles',
        func_params={
            'width_x': 10,
            'width_y': 15,
            'amplitude': 1,
        },
        axis_unit='mm',
        axis_pixelsize=0.1,
        axis_x_N=200,
        axis_y_N=200,
    )

    beam_2 = lb.create_beam_xy(
        label = 'Beam 2',
        name='Altitude',
        units='m',
        func_params={
            'width_x': 1,
            'width_y': 1.5,
            'amplitude': 1600,
        },
        axis_unit='cm',
        axis_pixelsize=0.01,
        axis_x_N=200,
        axis_y_N=200,
    )
    
    lineout_1 = lb.cross_section(beam_1,
        y=(-1,1,'mm'),
        label = 'Lineout 1',
        overlay_label='',
    )

    lineout_2 = lb.cross_section(beam_2,
        x=(-0.2,+0.1,'cm'),
        label = 'Lineout 2',
        overlay_label='LO 2',
    )

    
    
    fig,ax = plt.subplots(1, 3,figsize=(15,4))
    
    plot_2D(beam_1,ax=ax[0])
    plot_2D(beam_2,
        plot_unit_x='inch',
        overlays_label_show=False,
        ax=ax[1],
        )
    # plot_1D([lineout_1, lineout_2],
    #     y_plot_units='cm',
    #     ax=ax[2],
    #     )
    ax[2] = plot_1D(lineout_1,
        ax=ax[2])
    
    plot_1D(lineout_2,legend_label='Special Lineout',
        ax=ax[2])
    
    #plot_1D(lineout_1, ax=ax[2])

    plt.tight_layout()
    plt.show()

