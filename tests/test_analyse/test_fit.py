# test fitting 1D beams: gauss, hyperbola and polynomial

import numpy as np
import matplotlib.pyplot as plt

import laser_beam as lb

# --- gauss ---
beam_gauss = lb.create_beam_1D(
    label = 'Gauss',
    type = 'Gauss',
    func_params={
        'amplitude': 5.0,
        'x0': 2.0,
        'width': 8.0,
    },
    axis_N=101,
    axis_pixelsize=0.2,
    axis_unit='mm',
)
beam_gauss = lb.add_noise(beam_gauss, amplitude=0.02)

fit_gauss = lb.fit_beam_1D(
    beam_gauss,
    type='gauss',
)

# --- polynomial: y = 1 + 0.5*x - 0.02*x^2 ---
coeffs = [1.0, 0.5, -0.02]

beam_poly = lb.create_beam_1D(
    label = 'Poly',
    type = 'Poly',
    func_params={
        'coeffs': coeffs,
    },
    axis_N=101,
    axis_pixelsize=0.2,
    axis_unit='mm',
)
beam_poly = lb.add_noise(beam_poly, amplitude=0.02)

fit_poly = lb.fit_beam_1D(
    beam_poly,
    type='poly',
    func_params={
        'order': 2,
    },
)

# --- polynomial with shifted center: order 3, x0 = 5 mm ---
fit_poly_x0 = lb.fit_beam_1D(
    beam_poly,
    type='poly',
    func_params={
        'order': 3,
        'x0': 5.0,
    },
    label = 'Poly, order=3, x0=5mm',
)

# --- print results ---
lb.print_fit_results(fit_gauss)
print()
lb.print_fit_results(fit_poly)
print()
lb.print_fit_results(fit_poly_x0)

# check the fitted coefficients against the input
print("\ninput coeffs :", coeffs)
fitted = [fit_poly.attrs['fit_results'][f'c{i}']['value'] for i in range(len(coeffs))]
print("fitted coeffs:", [f"{c:.4f}" for c in fitted])
print("close        :", np.allclose(fitted, coeffs, rtol=0, atol=0.05))

# --- plotting ---
fig, ax = plt.subplots(1, 3, figsize=(14, 4))

lb.plot_1D(beam_gauss, ax=ax[0], linestyle='none', marker='.')
lb.plot_1D(fit_gauss, ax=ax[0])

lb.plot_1D(beam_poly, ax=ax[1], linestyle='none', marker='.')
lb.plot_1D(fit_poly, ax=ax[1])

lb.plot_1D(beam_poly, ax=ax[2], linestyle='none', marker='.')
lb.plot_1D(fit_poly_x0, ax=ax[2])

plt.tight_layout()
plt.show()