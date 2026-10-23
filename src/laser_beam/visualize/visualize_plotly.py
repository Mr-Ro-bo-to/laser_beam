"""
Plotly backend, the interactive counterpart to visualize_mpl.

Same idea as the matplotlib version: call the function repeatedly with the
same figure and it keeps adding traces, rescaling each new one to the units
the figure settled on during the first call.

Where matplotlib has 'ax', plotly has 'fig'. The target units are stamped onto
the figure object exactly like they are stamped onto the axes in
visualize_mpl (fig._target_x_units and friends).

To look at a figure:

    fig = lb.plot_1D_plotly(beam)
    fig.write_html("beam.html", auto_open=True)
"""

import xarray as xr
import numpy as np
import warnings
import plotly.graph_objects as go
import matplotlib.pyplot as plt          # only used to sample colormaps like 'jet'
import matplotlib.colors as mcolors      # only used to translate colour specs

# import all functions from all modules in laser_beam
from laser_beam.utils import rescale_by_units, rescale_coord_by_units, rescale_beam_by_units, get_units
from laser_beam.utils_xr import real, imag, amplitude, phase

__all__ = ['plot_1D_plotly', 'plot_2D_plotly',
            'save_html_plotly',
            'label_with_units_plotly',
            'mpl_cmap_to_plotly', 'mpl_color_to_plotly',
            'STYLE_POINTS_PLOTLY', 'STYLE_FIT_PLOTLY',
            'STYLE_M2_FIT_PLOTLY',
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




# plot a 1D DataArray as an interactive plotly trace
def plot_1D_plotly(
    beam: xr.DataArray,
    plot_style: dict = None,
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
    legend_kwargs = None,
    plot_units_brackets = ('(', ')'),
    overlays_show: bool = True,
    overlays_label_show: bool = True,
    fig: go.Figure = None,
    **kwargs
    ) -> go.Figure:
    """
    Plot a 1D DataArray into a plotly figure.

    The plotly analogue of plot_1D. Pass the returned figure back in as 'fig'
    to add further traces: the figure remembers the units it was built with
    and rescales every later trace to match.

    Parameters
    ----------
    beam : xr.DataArray
        The data to plot. Must have at least one non-singleton dimension.

    plot_style : dict, default=None
        Plotly trace keywords, ex. STYLE_POINTS_PLOTLY. Merged into
        beam.attrs['plot_style_plotly']. The key 'kind' selects the trace
        type ('line' or 'bar') and is not passed to plotly.

    title : str, default=None
        Figure title. Taken from beam.attrs['title'] or ['label'] if None.

    title_show : bool, default=True
        Set the title only if the figure does not have one yet.

    coord : str, default=None
        Name of a secondary coordinate to use for the x axis, ex. 'wavelength'
        on the 'omega' dimension. Defaults to the dimension coordinate.

    plot_complex : str, default='amplitude'
        Which component of a complex beam to plot.

    x_plot_units : str, default=None
        Target units for the x axis. Only honoured on the first call, later
        calls are rescaled to whatever the figure settled on.

    x_label_show : bool, default=True
        Write the x axis label.

    x_label : str, default=None
        Explicit x axis label, built from the coordinate metadata if None.

    y_plot_units : str, default=None
        Target units for the y axis, same rules as x_plot_units.

    y_label_show : bool, default=True
        Write the y axis label.

    y_label : str, default=None
        Explicit y axis label, built from the beam metadata if None.

    legend_show : bool, default=True
        Show the legend.

    legend_label : str, default=None
        Name of this trace in the legend. Falls back to beam.attrs['label'],
        then to beam.name.

    legend_kwargs : dict, default=None
        Passed to fig.update_layout(legend=...).

    plot_units_brackets : tuple, default=('(', ')')
        Brackets placed around the units in the axis labels.

    overlays_show : bool, default=True
        Draw the rectangle overlays stored in beam.attrs['overlays'].

    overlays_label_show : bool, default=True
        Draw the overlay labels.

    fig : go.Figure, default=None
        Figure to add the trace to. A new one is made if None.

    **kwargs
        Extra keywords passed straight to the plotly trace.

    Returns
    -------
    fig : go.Figure
        The figure the trace was added to.

    Examples
    --------
    fig = plot_1D_plotly(beam=beam)

    fig = plot_1D_plotly(beam=beam_data, plot_style=STYLE_POINTS_PLOTLY)
    fig = plot_1D_plotly(beam=beam_fit, plot_style=STYLE_FIT_PLOTLY, fig=fig)
    fig.write_html("fit.html", auto_open=True)
    """
    # validate input: a single DataArray
    if not isinstance(beam, xr.DataArray):
        raise ValueError("Input must be an xarray DataArray.")

    # copy to avoid mutating the caller's DataArray
    beam = beam.copy(deep=True)

    # merge the plotly plot style with the one already stored on the beam
    style_base = beam.attrs.get("plot_style_plotly", {}).copy()
    if plot_style:
        style_base.update(plot_style)
    beam.attrs["plot_style_plotly"] = style_base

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
        beam = _COMPLEX_COMPONENTS[plot_complex](beam)

    # pick the dimension to plot along
    non_singleton_dims = [dim for dim in beam.dims if beam.sizes[dim] > 1]

    if len(non_singleton_dims) < 1:
        raise ValueError(f"DataArray needs at least 1 non-singleton dimension to plot, found: {beam.dims}")

    x_dim = non_singleton_dims[0]

    # x axis: the dimension coordinate by default, or a secondary coordinate on that dimension (ex.: 'wavelength' on 'omega')
    if coord is None:
        coord_x_name = x_dim
    else:
        coord_x_name = coord

    if coord_x_name not in beam.coords:
        raise KeyError(f"Coordinate '{coord_x_name}' not found. Available: {list(beam.coords)}")

    coord_x = beam.coords[coord_x_name]

    if coord_x.dims != (x_dim,):
        raise ValueError(f"Coordinate '{coord_x_name}' must be 1D along '{x_dim}', found dims {coord_x.dims}")

    # make a new figure unless we are adding to an existing one
    if fig is None:
        fig = go.Figure()

    # check if the figure already has a target unit stored
    x_target_units = getattr(fig, '_target_x_units', None)

    # if no figure units are defined yet, check the user override or the coordinate attributes
    if x_target_units is None:
        if x_plot_units:
            x_target_units = x_plot_units
        else:
            x_target_units = coord_x.attrs.get("units")

        # stamp the finalized target unit onto the figure for subsequent calls
        fig._target_x_units = x_target_units

    # check if the figure already has a target unit stored
    y_target_units = getattr(fig, '_target_y_units', None)

    # if no figure units are defined yet, check the user override or the beam attributes
    if y_target_units is None:
        if y_plot_units:
            y_target_units = y_plot_units
        else:
            y_target_units = beam.attrs.get('units')

        # stamp the finalized target unit onto the figure for subsequent calls
        fig._target_y_units = y_target_units

    # rescale x coordinate and adjust units
    if coord_x.attrs.get("units") != x_target_units:
        beam = rescale_coord_by_units(beam, coord_x_name, x_target_units)
        coord_x = beam.coords[coord_x_name]

    # rescale y axis and adjust units
    if beam.attrs.get('units') != y_target_units:
        beam.values = rescale_by_units(beam.values, beam.attrs.get('units'), y_target_units)
        beam.attrs['units'] = y_target_units

    # handle multiple coordinate names (ex.: 'Length, Distance (mm)')
    x_name = coord_x.attrs.get('long_name', x_dim)
    x_names_list = getattr(fig, '_x_names_list', [])
    if x_name not in x_names_list:
        x_names_list.append(x_name)
    fig._x_names_list = x_names_list

    y_name = beam.attrs.get('long_name', beam.name)
    y_names_list = getattr(fig, '_y_names_list', [])
    if y_name not in y_names_list:
        y_names_list.append(y_name)
    fig._y_names_list = y_names_list

    # append legend label (1. fct. arg. legend_label -> 2. beam.attrs[label] -> 3. beam.name)
    if legend_label is None:
        legend_label = beam.attrs.get('label', beam.name)

    # get plot style for this beam, .copy() so the pop below does not modify the stored dict
    plot_style = beam.attrs.get("plot_style_plotly", {}).copy()

    # determine the "kind" of plot (default to line)
    plot_kind = plot_style.pop("kind", "line")

    # dispatch plotly
    if plot_kind == 'line':
        # plotly guesses 'lines+markers' for short traces, be explicit instead
        plot_style.setdefault('mode', 'lines')
        fig.add_trace(go.Scatter(
            x = coord_x.values,
            y = beam.values,
            name = legend_label,
            **plot_style,
            **kwargs,
        ))
    elif plot_kind == 'bar':
        fig.add_trace(go.Bar(
            x = coord_x.values,
            y = beam.values,
            name = legend_label,
            **plot_style,
            **kwargs,
        ))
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
        apply_overlays_plotly(fig, beam,
            x_dim, beam.name,
            x_target_units, y_target_units,
            show_labels = overlays_label_show,
        )

    # --- set labels ----

    # use title from first plotting call
    if title_show and fig.layout.title.text is None:
        if title is None:
            # 'title' names the whole measurement, 'label' only this trace
            if 'title' in beam.attrs:
                title = beam.attrs['title']
            elif 'label' in beam.attrs:
                title = beam.attrs['label']
            else:
                title = beam.name
        fig.update_layout(title_text = title)

    # x axis label
    if x_label_show:
        if x_label is None:
            x_label = label_with_units_plotly(', '.join(x_names_list), x_target_units, plot_units_brackets)
        fig.update_xaxes(title_text = x_label)

    # y axis label
    if y_label_show:
        if y_label is None:
            y_label = label_with_units_plotly(', '.join(y_names_list), y_target_units, plot_units_brackets)
        fig.update_yaxes(title_text = y_label)

    # legend, plotly builds it from the trace names set above
    fig.update_layout(showlegend = legend_show)
    if legend_kwargs:
        fig.update_layout(legend = legend_kwargs)

    return fig


# plot a 2D DataArray as an interactive plotly heatmap
def plot_2D_plotly(
    da: xr.DataArray,
    x = None,                       # dim or coordinate to plot as x axis
    y = None,                       # dim or coordinate to plot as y axis
    log_scale = False,
    value_range = None,             # options: None or (vmin, vmax), always in linear units
    coord_range = None,             # options: None, scalar, or (x0, x1, y0, y1)
    plot_complex = 'amplitude',     # options: 'abs'/'amplitude', 'angle'/'phase', 'real', 'imag'
    title = None,
    title_show = True,
    x_label_show = True,
    y_label_show = True,
    plot_unit_x = None,
    plot_unit_y = None,
    plot_unit_z = None,
    plot_units_brackets = ('(', ')'),
    cbar_show = True,
    cbar_label_show = True,
    cmap = "jet",
    overlays_show = True,
    overlays_label_show = True,
    aspect_match = True,
    fig: go.Figure = None,
    **kwargs
    ) -> go.Figure:
    """
    Plot a 2D DataArray as a plotly heatmap.

    The plotly analogue of plot_2D. Unlike an echarts heatmap, plotly takes the
    values as a real 2D array, so a full resolution beam profile stays usable.

    Note that plotly has no logarithmic colour axis. With log_scale=True the
    values are log10'd here and the colourbar label says so.

    Parameters
    ----------
    da : xr.DataArray
        The data to plot. Must have at least two non-singleton dimensions.

    x : str, default=None
        Dimension or coordinate for the x axis. First non-singleton dim if None.

    y : str, default=None
        Dimension or coordinate for the y axis. Second non-singleton dim if None.

    log_scale : bool, default=False
        Take log10 of the values. Values <= 0 become NaN.

    value_range : tuple, default=None
        (vmin, vmax) for the colour scale, in linear units even when log_scale.

    coord_range : scalar or tuple, default=None
        Axis limits. A scalar gives a symmetric range around 0 on both axes,
        a tuple is (x0, x1, y0, y1).

    plot_complex : str, default='amplitude'
        Which component of a complex beam to plot.

    title : str, default=None
        Figure title. Taken from da.attrs['title'] or ['label'] if None.

    title_show : bool, default=True
        Write the title.

    x_label_show : bool, default=True
        Write the x axis label.

    y_label_show : bool, default=True
        Write the y axis label.

    plot_unit_x : str, default=None
        Target units for the x coordinate.

    plot_unit_y : str, default=None
        Target units for the y coordinate.

    plot_unit_z : str, default=None
        Target units for the values.

    plot_units_brackets : tuple, default=('(', ')')
        Brackets placed around the units in the labels.

    cbar_show : bool, default=True
        Show the colourbar.

    cbar_label_show : bool, default=True
        Write the colourbar label.

    cmap : str, default='jet'
        Name of a matplotlib colormap, sampled into a plotly colorscale.

    overlays_show : bool, default=True
        Draw the rectangle overlays stored in da.attrs['overlays'].

    overlays_label_show : bool, default=True
        Draw the overlay labels.

    aspect_match : bool, default=True
        Lock the y axis scale to the x axis so a round beam looks round.

    fig : go.Figure, default=None
        Figure to add the heatmap to. A new one is made if None.

    **kwargs
        Extra keywords passed straight to go.Heatmap.

    Returns
    -------
    fig : go.Figure
        The figure the heatmap was added to.

    Examples
    --------
    fig = plot_2D_plotly(da=beam)

    fig = plot_2D_plotly(
        da=beam,
        log_scale=True,
        cmap='viridis',
    )
    fig.write_html("beam.html", auto_open=True)
    """
    # copy to avoid mutating the caller's DataArray
    da = da.copy()

    da = da.squeeze()

    # ---- reduce a complex beam to the requested component ---
    # check if the requested component is valid (even if not complex, fail early)
    if plot_complex not in _COMPLEX_COMPONENTS:
        raise ValueError(f"Invalid plot_complex value: {plot_complex}. Must be one of {_COMPLEX_COMPONENTS.keys()}.")

    # only if the DataArray is complex, extract the requested component (amplitude, phase, real, imag)
    if np.iscomplexobj(da):
        da = _COMPLEX_COMPONENTS[plot_complex](da)

    # --- get dims, coords and units ---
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

    # validate that the chosen coordinates/dimensions actually exist in the DataArray
    if x_name not in da.coords and x_name not in da.dims:
        raise ValueError(f"Coordinate/Dimension '{x_name}' not found in DataArray.")
    if y_name not in da.coords and y_name not in da.dims:
        raise ValueError(f"Coordinate/Dimension '{y_name}' not found in DataArray.")

    # attempt unit conversion if requested
    da = rescale_coord_by_units(da, x_name, plot_unit_x)
    da = rescale_coord_by_units(da, y_name, plot_unit_y)
    da = rescale_beam_by_units(da, plot_unit_z)

    coord_x = da.coords[x_name]
    coord_y = da.coords[y_name]

    unit_x = get_units(coord_x)
    unit_y = get_units(coord_y)

    # colourbar and axis labels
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

    # handle range of coordinates, a scalar means a symmetric range around 0
    if coord_range is not None and np.isscalar(coord_range):
        coord_range = [-coord_range, coord_range, -coord_range, coord_range]

    # plotly wants z as rows along y and columns along x, so transpose onto the
    # dimensions the chosen coordinates live on
    x_dim = da[x_name].dims[0]
    y_dim = da[y_name].dims[0]
    z_values = da.transpose(y_dim, x_dim).values

    # lin vs log scale, plotly has no log colour axis so do it on the values
    if log_scale == True:
        # log requires strictly positive values, everything else becomes NaN
        z_values = np.where(z_values > 0, z_values, np.nan)
        z_values = np.log10(z_values)
        cbar_name = f"log10({cbar_name})"

    # colour limits, given in linear units so log them too when needed
    z_min = None
    z_max = None
    if value_range is not None:
        z_min = value_range[0]
        z_max = value_range[1]
        if log_scale == True:
            z_min = np.log10(z_min)
            z_max = np.log10(z_max)

    # make a new figure unless we are adding to an existing one
    if fig is None:
        fig = go.Figure()

    # translate the matplotlib colormap name into a plotly colorscale
    colorscale = mpl_cmap_to_plotly(cmap)

    # colourbar label, log_scale already folded into cbar_name above.
    # side='right' rotates it alongside the bar, the way matplotlib writes it
    colorbar_settings = {}
    if cbar_show == True and cbar_label_show == True:
        cbar_label = label_with_units_plotly(cbar_name, get_units(da), plot_units_brackets)
        colorbar_settings['title'] = {'text': cbar_label, 'side': 'right'}

    fig.add_trace(go.Heatmap(
        x = coord_x.values,
        y = coord_y.values,
        z = z_values,
        colorscale = colorscale,
        zmin = z_min,
        zmax = z_max,
        showscale = cbar_show,
        colorbar = colorbar_settings,
        **kwargs,
    ))

    # handle coordinate range
    if coord_range is not None:
        fig.update_xaxes(range = [coord_range[0], coord_range[1]])
        fig.update_yaxes(range = [coord_range[2], coord_range[3]])

    # lock the y axis scale to the x axis so a round beam looks round.
    # constrain='domain' makes plotly shrink the plotting area to satisfy that
    # lock. Without it plotly widens the x *range* instead and the data ends up
    # as a small island in a sea of empty axis
    if aspect_match:
        if unit_x == unit_y:
            aspect = 1
        else:
            # if the units are compatible, one y unit is this many x units
            aspect = None
            try:
                aspect = rescale_by_units(1, unit_y, unit_x)
            except ValueError as e:
                print(f"With aspect_match: {e}")

        if aspect is not None:
            fig.update_xaxes(constrain = 'domain')
            fig.update_yaxes(scaleanchor = 'x', scaleratio = aspect, constrain = 'domain')

    # set x and y label
    if x_label_show == True:
        label = label_with_units_plotly(coord_x_label, unit_x, plot_units_brackets)
        fig.update_xaxes(title_text = label)
    else:
        fig.update_xaxes(title_text = "")

    if y_label_show == True:
        label = label_with_units_plotly(coord_y_label, unit_y, plot_units_brackets)
        fig.update_yaxes(title_text = label)
    else:
        fig.update_yaxes(title_text = "")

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
        fig.update_layout(title_text = title)

    # plot overlays
    if overlays_show == True:
        apply_overlays_plotly(fig, da,
            x_name, y_name,
            unit_x, unit_y,
            show_labels = overlays_label_show,
        )

    return fig


# some helper functions

# write a figure to html and open it in the browser
def save_html_plotly(fig: go.Figure, filename: str, auto_open: bool = True) -> str:
    """
    Write a plotly figure to a standalone html file and open it.

    A thin wrapper around fig.write_html that sets two flags you want every
    time and would otherwise have to remember:

    include_mathjax='cdn'
        The 'long_name' attributes in this library are LaTeX, ex. '$x$'.
        Plotly can render that, but only if MathJax is loaded, and
        write_html does not load it by default. Without this flag the axis
        label reads literally '$x$ (px)'.

    include_plotlyjs=True
        plotly.js is written into the file, so it also works offline. This
        costs about 4.8 MB per file. Switch to 'cdn' by editing this helper
        if you are writing many files and always have internet.

    Parameters
    ----------
    fig : go.Figure
        The figure to write, ex. the return of plot_2D_plotly.

    filename : str
        Path of the html file to write.

    auto_open : bool, default=True
        Open the file in the default browser after writing.

    Returns
    -------
    output : str
        The filename that was written.

    Examples
    --------
    save_html_plotly(fig=fig, filename='beam.html')

    save_html_plotly(
        fig=fig,
        filename='beam.html',
        auto_open=False,
    )
    """
    fig.write_html(
        filename,
        include_plotlyjs = True,
        include_mathjax = 'cdn',
        auto_open = auto_open,
    )

    output = filename

    return output


# build an axis label from a quantity name and its units
def label_with_units_plotly(name: str, units: str,
    brackets: tuple = ('(', ')'),
    ) -> str:
    """
    Join a quantity name and its units into an axis or colourbar label.

    Same rules as label_with_units in visualize_mpl: '' means deliberately
    dimensionless and gets no brackets, None means the metadata is missing
    and also gets no brackets.

    One extra job compared to the matplotlib version. Some 'long_name'
    attributes are LaTeX, ex. '$x$' or r'$\theta_x$'. Plotly hands a label
    containing '$' to MathJax and throws away everything outside the math,
    so '$x$ (px)' renders as a bare 'x' and the units vanish without warning.
    The units therefore have to be moved inside the math group.

    A name that mixes plain words and math, ex. 'Energy $E$', loses its
    spaces because the whole label ends up in math mode. Write such names
    fully in LaTeX or fully in unicode to avoid that.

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
        Label ready for update_xaxes(title_text=...).

    Examples
    --------
    label_with_units_plotly(name='Intensity', units='W/cm²')

    label_with_units_plotly(name='$x$', units='px')
    # -> '$x \\; \\mathrm{(px)}$'
    """
    # a missing name is still better than the string 'None' on the axis
    if name is None:
        name = ''

    name = str(name)

    # no units to show, return the bare name
    if units is None or units == '':
        return name

    # a name holding a '$' is LaTeX, the units have to go inside the math
    # group or MathJax drops them. '$x$, $y$' from a joined name list is
    # flattened to one group, commas render fine in math mode
    if '$' in name:
        math_name = name.replace('$', '')
        output = f"${math_name} \\; \\mathrm{{{brackets[0]}{units}{brackets[1]}}}$"
    else:
        output = f"{name} {brackets[0]}{units}{brackets[1]}"

    return output


# translate a matplotlib colour spec into a plotly rgba string
def mpl_color_to_plotly(color, alpha: float = None) -> str:
    """
    Turn any matplotlib colour spec into the 'rgba(r, g, b, a)' string plotly wants.

    Handles the three spellings used in the overlay styles: a short name like
    'r', a hex string like '#ec0868', and an RGBA tuple like (1, 0, 0, 0.4).

    Parameters
    ----------
    color : str or tuple
        Any matplotlib colour spec.

    alpha : float, default=None
        Override the alpha channel. The colour's own alpha is kept if None.

    Returns
    -------
    output : str
        Colour string in the form 'rgba(255, 0, 0, 0.400)'.

    Examples
    --------
    mpl_color_to_plotly(color='r')

    mpl_color_to_plotly(
        color='#ec0868',
        alpha=0.4,
    )
    """
    # normalize whatever came in into floats between 0 and 1
    red, green, blue, opacity = mcolors.to_rgba(color)

    # let an explicit alpha win over the colour's own
    if alpha is not None:
        opacity = alpha

    output = f"rgba({red * 255:.0f}, {green * 255:.0f}, {blue * 255:.0f}, {opacity:.3f})"

    return output


# sample a matplotlib colormap into a plotly colorscale
def mpl_cmap_to_plotly(cmap_name: str, n_steps: int = 32) -> list:
    """
    Turn a matplotlib colormap name into a plotly colorscale.

    Plotly does not know 'jet' or 'viridis', it wants a list of
    [position, colour] pairs. Sampling the matplotlib colormap keeps the
    plotly figures looking like the matplotlib ones.

    Parameters
    ----------
    cmap_name : str
        Name of any matplotlib colormap, ex. 'jet' or 'viridis'.

    n_steps : int, default=32
        How many colours to sample. 32 is smooth enough for a heatmap.

    Returns
    -------
    output : list
        List of [position, 'rgb(r, g, b)'] pairs, ready for go.Heatmap.

    Examples
    --------
    mpl_cmap_to_plotly(cmap_name='viridis')
    """
    cmap = plt.get_cmap(cmap_name)

    # walk the colormap from 0 to 1 and record one colour per step
    output = []
    for step in range(n_steps):
        position = step / (n_steps - 1)
        red, green, blue, opacity = cmap(position)
        output.append([position, f"rgb({red * 255:.0f}, {green * 255:.0f}, {blue * 255:.0f})"])

    return output


# draw rectangle
def draw_rect_plotly(fig, overlay, x_params, y_params, show_label):
    """
    Unified renderer for:
      - boxes (both x & y dims present)
      - axvspan-like (only x dim present)
      - axhspan-like (only y dim present)
      - full-figure fallback (no dims)

    Where matplotlib reads the current axis limits to span the whole plot,
    plotly has 'paper' coordinates that run 0..1 over the plotting area. That
    is better: the shape keeps spanning the plot when the user zooms.
    """
    dims = overlay.get("dims", {})
    rect_style = overlay.get('rect_style', {})
    label_style = overlay.get('label_style', {})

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
        x_ref = 'x'
    else:
        # span the full width of the plotting area
        x0, x1 = 0, 1
        x_ref = 'paper'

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
        y_ref = 'y'
    else:
        # span the full height of the plotting area
        y0, y1 = 0, 1
        y_ref = 'paper'

    # -------------------------
    # Geometry
    # -------------------------
    x_low, x_high = min(x0, x1), max(x0, x1)
    y_low, y_high = min(y0, y1), max(y0, y1)

    # translate the matplotlib rectangle style into plotly keywords
    line_settings = {}
    if 'edgecolor' in rect_style:
        line_settings['color'] = mpl_color_to_plotly(rect_style['edgecolor'])
    if 'linewidth' in rect_style:
        line_settings['width'] = rect_style['linewidth']

    fill_color = None
    if 'facecolor' in rect_style:
        fill_color = mpl_color_to_plotly(rect_style['facecolor'])

    fig.add_shape(
        type = 'rect',
        xref = x_ref,
        yref = y_ref,
        x0 = x_low,
        x1 = x_high,
        y0 = y_low,
        y1 = y_high,
        line = line_settings,
        fillcolor = fill_color,
    )

    # -------------------------
    # Label
    # -------------------------
    label = overlay.get("label")
    if show_label and label:
        # translate the matplotlib text style into plotly annotation keywords
        font_settings = {}
        if 'fontsize' in label_style:
            font_settings['size'] = label_style['fontsize']
        if 'color' in label_style:
            font_settings['color'] = mpl_color_to_plotly(label_style['color'])

        # matplotlib 'ha'/'va' become plotly anchors, which also removes the
        # need for the 2% offset the matplotlib version applies by hand
        x_anchor = label_style.get('ha', 'left')
        y_anchor = label_style.get('va', 'bottom')

        # the bbox behind the text
        bbox = label_style.get('bbox', {})
        background_color = None
        border_color = None
        if 'facecolor' in bbox:
            background_color = mpl_color_to_plotly(bbox['facecolor'], alpha = bbox.get('alpha'))
        if 'edgecolor' in bbox and bbox['edgecolor'] != 'none':
            border_color = mpl_color_to_plotly(bbox['edgecolor'])

        fig.add_annotation(
            xref = x_ref,
            yref = y_ref,
            x = x_low,
            y = y_low,
            text = label,
            showarrow = False,
            xanchor = x_anchor,
            yanchor = y_anchor,
            font = font_settings,
            bgcolor = background_color,
            bordercolor = border_color,
            borderpad = bbox.get('pad', 1),
        )


# helper function to apply helper functions
def apply_overlays_plotly(fig, da, x_dim, y_dim, unit_x, unit_y, show_labels):
    """
    Dispatcher to handle different overlay types.
    Can be called from plot_1D_plotly or plot_2D_plotly.
    """
    # pack dimension and unit for the x and y axes
    x_params = {'dim_name': x_dim, 'units': unit_x}
    y_params = {'dim_name': y_dim, 'units': unit_y}

    # map overlay types to their respective drawing functions
    dispatch_map = {
        'rectangle': draw_rect_plotly,
        # 'box' is the obsolete matplotlib-only spelling, not ported
    }

    # loop through overlays
    for overlay in da.attrs.get("overlays", []):
        overlay_type = overlay.get("type")

        if overlay_type in dispatch_map:
            dispatch_map[overlay_type](fig, overlay, x_params, y_params, show_label = show_labels)
        else:
            print(f"Warning: overlay type '{overlay_type}' not defined for the plotly backend.")


# colors I like (duplicated from visualize_mpl so the two backends stay independent)
color1 = '#ec0868'
color2 = '#fc2f00'
color3 = '#ec7d10'
color4 = '#ffbc0a'


# TODO(human): fill in the two plotly style dictionaries below.
#
# These are the plotly counterparts of STYLE_POINTS and STYLE_FIT in
# visualize_mpl.py. The matplotlib keys do not carry over, so this is a
# translation, not a copy:
#
#   matplotlib                        plotly (go.Scatter)
#   ----------------------------------------------------------------
#   linestyle='None', marker='o'      mode='markers'
#   linestyle='-',    marker='None'   mode='lines'
#   markerfacecolor='none'            marker={'symbol': 'circle-open'}
#   linewidth=1                       line={'width': 1}
#   alpha=0.8                         opacity=0.8
#   color='#fc2f00'                   line={'color': ...} / marker={'color': ...}
#
# 'kind' is read by plot_1D_plotly and popped before the rest is handed to
# plotly, so leave it in. Everything else must be a valid go.Scatter keyword.

# measured data: hollow markers, no connecting line
STYLE_POINTS_PLOTLY = {
    'kind': 'line',
}

# fitted curve: thin line, no markers
STYLE_FIT_PLOTLY = {
    'kind': 'line',
}


# some style template
STYLE_M2_FIT_PLOTLY = [
    STYLE_POINTS_PLOTLY | {'marker': {'color': color2}},
    STYLE_POINTS_PLOTLY | {'marker': {'color': color4}},
    STYLE_FIT_PLOTLY | {'line': {'color': color2}},
    STYLE_FIT_PLOTLY | {'line': {'color': color4}},
]
