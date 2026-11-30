"""
Example: smooth a noisy beam with a gaussian or a boxcar kernel.

The width is the FWHM of the kernel for both types, so the same width
smooths by a comparable amount. Dimensions not named are not smoothed.

Author: Claude
Date: 30.11.2026
"""

import matplotlib.pyplot as plt

import laser_beam as lb


# --- 2D beam on x / y ---

# noisy input
beam_xy = lb.create_beam_xy(
    type = 'SuperGaussSquare',
    label = 'Noisy input',
    func_params={
        'width_x': 40,
        'width_y': 40,
    },
    axis_unit='mm',
)
beam_xy = lb.add_noise(beam_xy, amplitude=0.2, amplitude_type='absolute')

# same width, two kernel types
smooth_gauss = lb.smooth(
    beam_xy,
    label = 'Gaussian, FWHM 3 mm',
    x=(3, 'mm'),
    y=(3, 'mm'),
)

smooth_boxcar = lb.smooth(
    beam_xy,
    label = 'Boxcar, width 3 mm',
    type = 'boxcar',
    x=(3, 'mm'),
    y=(3, 'mm'),
)


# --- 1D lineout to compare the kernels ---

beam_1D = lb.create_beam_1D(
    type = 'Gauss',
    label = 'Noisy input',
    func_params={'width': 10},
    axis_N=500,
    axis_pixelsize=0.1,
    axis_unit='mm',
)
beam_1D = lb.add_noise(beam_1D, amplitude=0.05, amplitude_type='absolute')

smooth_1D_gauss = lb.smooth(beam_1D, label='Gaussian, FWHM 2 mm', x=(2, 'mm'))
smooth_1D_boxcar = lb.smooth(beam_1D, label='Boxcar, width 2 mm', type='boxcar', x=(2, 'mm'))


# --- mixed dimensions: smooth along Frequency only ---

beam_mixed = lb.create_beam_2D(
    type = 'SuperGaussRound',
    label = 'Noisy input',
    func_params={
        'width_x': 40,
        'width_y': 40,
    },
    dim_1 = 'x',
    dim_2 = 'Frequency',
    axis_1_unit='mm',
    axis_2_unit='THz',
    axis_1_N=100,
    axis_2_N=150,
)
beam_mixed = lb.add_noise(beam_mixed, amplitude=0.2, amplitude_type='absolute')

smooth_mixed = lb.smooth(
    beam_mixed,
    label = 'Smoothed along Frequency only',
    Frequency=(5, 'THz'),
)


# --- plotting ---
fig, ax = plt.subplots(2, 3, figsize=(12, 8))

# row 1: 2D beam, input and both kernels
lb.plot_2D(beam_xy, ax=ax[0, 0])
lb.plot_2D(smooth_gauss, ax=ax[0, 1])
lb.plot_2D(smooth_boxcar, ax=ax[0, 2])

# row 2, left: 1D, input and both kernels in one plot
lb.plot_1D(beam_1D, ax=ax[1, 0])
lb.plot_1D(smooth_1D_gauss, ax=ax[1, 0])
lb.plot_1D(smooth_1D_boxcar, ax=ax[1, 0])
ax[1, 0].set_box_aspect(1)  # height equals width visually

# row 2, middle and right: mixed dimensions, before and after
lb.plot_2D(beam_mixed, aspect_match=False, ax=ax[1, 1])
ax[1, 1].set_box_aspect(1)  # height equals width visually

lb.plot_2D(smooth_mixed, aspect_match=False, ax=ax[1, 2])
ax[1, 2].set_box_aspect(1)

plt.tight_layout()
plt.show()
