# normalize four beams to a target energy or power, plot before/after.

import matplotlib.pyplot as plt

import laser_beam as lb


# --- 1. generate beams ---
# super-Gaussian pulse in time
pulse_t = lb.create_beam_1D(
    type='SuperGauss',
    func_params={'width': 30, 'order': 6},
    label='Pulse',
    name='Power',
    units='W',
    axis_N=401,
    axis_unit='fs',
    axis_pixelsize=0.5,
    axis_long_name='$t$',
    dim='t',
)

# Gaussian spectrum on an angular frequency axis
spectrum = lb.create_beam_1D(
    type='Gauss',
    func_params={'width': 0.1},
    label='Spectrum',
    name='Spectral energy density',
    units='J/Hz',
    axis_N=401,
    axis_unit='rad/fs',
    axis_pixelsize=0.002,
    axis_long_name=r'$\omega$',
    dim='omega',
)

# round super-Gaussian, pulsed
beam_pulsed = lb.create_beam_xy(
    type='SuperGaussRound',
    func_params={'width_x': 10, 'width_y': 10, 'order': 6},
    label='Pulsed beam',
    name='Fluence',
    units='J/cm²',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)

# square super-Gaussian, cw
beam_cw = lb.create_beam_xy(
    type='SuperGaussSquare',
    func_params={'width_x': 10, 'width_y': 6, 'order': 8},
    label='cw beam',
    name='Intensity',
    units='W/cm²',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)


# --- 2. normalize ---
pulse_t_norm = lb.normalize(pulse_t, value=10, units='mJ', label='Pulse: 10 mJ')
spectrum_norm = lb.normalize(spectrum, value=10, units='mJ', angular_frequency=True, label='Spectrum: 10 mJ')
beam_pulsed_norm = lb.normalize(beam_pulsed, value=500, units='mJ', label='Pulsed beam: 500 mJ')
beam_cw_norm = lb.normalize(beam_cw, value=100, units='W', label='cw beam: 100 W')


# --- 3. plot: top row before, bottom row after ---
fig, ax = plt.subplots(2, 4, figsize=(18, 8))

lb.plot_1D(pulse_t, ax=ax[0, 0],legend_show=False)
lb.plot_1D(spectrum, ax=ax[0, 1],legend_show=False)
lb.plot_2D(beam_pulsed, ax=ax[0, 2])
lb.plot_2D(beam_cw, ax=ax[0, 3])

lb.plot_1D(pulse_t_norm, ax=ax[1, 0], legend_show=False)
lb.plot_1D(spectrum_norm, ax=ax[1, 1], legend_show=False)
lb.plot_2D(beam_pulsed_norm, ax=ax[1, 2])
lb.plot_2D(beam_cw_norm, ax=ax[1, 3])

plt.tight_layout()
plt.show()
