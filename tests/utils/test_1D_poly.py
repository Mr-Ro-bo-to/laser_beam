# test creating a 1D polynomial distribution

import matplotlib.pyplot as plt

import laser_beam as lb

# constant: y = 2
beam_const = lb.create_beam_1D(
    label = 'Constant',
    type = 'Poly',
    func_params={
        'coeffs': [2.0],
    },
    axis_N=201,
    axis_pixelsize=0.1,
    axis_unit='mm',
)

# linear: y = 1 + 0.5 * x
beam_lin = lb.create_beam_1D(
    label = 'Linear',
    type = 'Poly',
    func_params={
        'coeffs': [1.0, 0.5],
    },
    axis_N=201,
    axis_pixelsize=0.1,
    axis_unit='mm',
)

# parabola, shifted center: y = 1 + 0.5 * (x - 2)^2
beam_quad = lb.create_beam_1D(
    label = 'Quadratic, x0=2mm',
    type = 'Poly',
    func_params={
        'coeffs': [1.0, 0.0, 0.5],
        'x0': 2.0,
    },
    axis_N=201,
    axis_pixelsize=0.1,
    axis_unit='mm',
)

# cubic: y = 0 + 1*x + 0*x^2 - 0.2*x^3
beam_cubic = lb.create_beam_1D(
    label = 'Cubic',
    type = 'Poly',
    func_params={
        'coeffs': [0.0, 1.0, 0.0, -0.2],
    },
    axis_N=201,
    axis_pixelsize=0.1,
    axis_unit='mm',
)

# print info
lb.info(beam_quad)

# plotting
fig, ax = plt.subplots(2, 2, figsize=(10, 8))

lb.plot_1D(beam_const, ax=ax[0, 0])
lb.plot_1D(beam_lin, ax=ax[0, 1])
lb.plot_1D(beam_quad, ax=ax[1, 0])
lb.plot_1D(beam_cubic, ax=ax[1, 1])

plt.tight_layout()
plt.show()