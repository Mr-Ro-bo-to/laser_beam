"""
Render the plotly figures to PNG next to this file, so the layout can be
checked without opening a browser.

Needs kaleido (pip install kaleido). For the interactive versions run
test_plotly.py instead.
"""
import os
import laser_beam as lb

# write the png next to this file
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
fig_2d.write_image(os.path.join(out_dir, "check_2D.png"), width=1000, height=600)
print("wrote check_2D.png")


# --- 2D on a log colour scale ------------------------------------------------

fig_2d_log = lb.plot_2D_plotly(
    beam,
    log_scale=True,
    value_range=(1e-4, 1),
    cmap='viridis',
)
fig_2d_log.write_image(os.path.join(out_dir, "check_2D_log.png"), width=1000, height=600)
print("wrote check_2D_log.png")


# --- 1D, two traces on one figure --------------------------------------------
# the second call rescales itself to the units the figure settled on in the
# first call, same accumulator behaviour as plot_1D with a shared ax

cut_x = beam.isel(y=beam.sizes['y'] // 2)
cut_y = beam.isel(x=beam.sizes['x'] // 2)

fig_1d = lb.plot_1D_plotly(cut_x, legend_label='cut along x')
fig_1d = lb.plot_1D_plotly(cut_y, legend_label='cut along y', fig=fig_1d)
fig_1d.write_image(os.path.join(out_dir, "check_1D.png"), width=1000, height=600)
print("wrote check_1D.png")


# --- 1D with the point and fit styles ----------------------------------------
# thinned down to every 5th point so the markers stay readable

points = cut_x.isel(x=slice(None, None, 5))

fig_1d_style = lb.plot_1D_plotly(points, plot_style=lb.STYLE_POINTS_PLOTLY, legend_label='measured')
fig_1d_style = lb.plot_1D_plotly(cut_x, plot_style=lb.STYLE_FIT_PLOTLY, legend_label='fit', fig=fig_1d_style)
fig_1d_style.write_image(os.path.join(out_dir, "check_1D_style.png"), width=1000, height=600)
print("wrote check_1D_style.png")


# --- 2D with an overlay ------------------------------------------------------
# cross_section stamps a rectangle overlay onto the source beam

cross = lb.cross_section(beam, y=(-20, 20, 'px'), method='mean')

fig_overlay = lb.plot_2D_plotly(beam)
fig_overlay.write_image(os.path.join(out_dir, "check_2D_overlay.png"), width=1000, height=600)
print("wrote check_2D_overlay.png")
