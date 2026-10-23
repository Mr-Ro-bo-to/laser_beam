"""
Try out the plotly backend. Run this file, three HTML files open in the browser.

Written as a plain script, not as pytest: the point is to look at the plots.
"""
import os
import laser_beam as lb

# write the html next to this file
out_dir = os.path.dirname(os.path.abspath(__file__))


# --- build a test beam -------------------------------------------------------

beam = lb.create_beam_xy(
    label='Beam 1',
    name='Intensity',
    units='W/cm^2',
    func_params={
        'width_x': 10,
        'width_y': 15,
    },
)


# --- 2D heatmap --------------------------------------------------------------

fig_2d = lb.plot_2D_plotly(beam)
fig_2d.write_html(os.path.join(out_dir, "plotly_2D.html"), auto_open=True)


# --- 2D on a log colour scale ------------------------------------------------
# plotly has no logarithmic colour axis, so plot_2D_plotly takes log10 of the
# values itself and says so in the colourbar label

fig_2d_log = lb.plot_2D_plotly(
    beam,
    log_scale=True,
    value_range=(1e-4, 1),
    cmap='viridis',
)
fig_2d_log.write_html(os.path.join(out_dir, "plotly_2D_log.html"), auto_open=True)


# --- 1D, two traces on one figure --------------------------------------------
# the second call rescales itself to the units the figure settled on in the
# first call, same accumulator behaviour as plot_1D with a shared ax

cut_x = beam.isel(y=beam.sizes['y'] // 2)
cut_y = beam.isel(x=beam.sizes['x'] // 2)

fig_1d = lb.plot_1D_plotly(cut_x, legend_label='cut along x')
fig_1d = lb.plot_1D_plotly(cut_y, legend_label='cut along y', fig=fig_1d)
fig_1d.write_html(os.path.join(out_dir, "plotly_1D.html"), auto_open=True)


# --- overlays ----------------------------------------------------------------
# cross_section stamps a rectangle overlay onto the source beam, marking where
# the cut was taken. plot_2D_plotly draws it as a plotly shape + annotation

cross = lb.cross_section(beam, y=(-20, 20, 'px'), method='mean')

fig_overlay = lb.plot_2D_plotly(beam)
print(f"shapes: {len(fig_overlay.layout.shapes)}, annotations: {len(fig_overlay.layout.annotations)}")
fig_overlay.write_html(os.path.join(out_dir, "plotly_2D_overlay.html"), auto_open=True)
