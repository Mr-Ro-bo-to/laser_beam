# example: split a complex field into real, imag, amplitude and phase, and plot them.
# two cases, a curved wavefront in 2D and a chirped spectrum in 1D.
# needs PYTHONIOENCODING=utf-8 on windows, the phase long_name is 'φ'.

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import laser_beam as lb

# figures go next to this script, whatever the working directory is
FIG_DIR = Path(__file__).resolve().parent / 'Figures'
FIG_DIR.mkdir(exist_ok=True)


# =====================================================================
# 1. spatial: a gaussian beam on a curved wavefront
# =====================================================================

# gaussian near field, 8 mm wide on a 20 mm aperture
i_nf = lb.create_beam_xy(
    type='Gauss',
    func_params={
        'width_x': 8,
        'width_y': 8,
    },
    label='Curved wavefront',
    axis_unit='mm',
    axis_pixelsize=0.1,
    axis_x_N=201,
    axis_y_N=201,
)

# I -> E, the amplitude is still real at this point
e_nf = lb.Int_to_Efield(i_nf)

# defocus phase of a wavefront with a 16 m radius of curvature at 1030 nm
wavelength_mm = 1030e-6
radius_mm = 16e3
k_wave = 2 * np.pi / wavelength_mm
phase_curved = k_wave * (e_nf.coords['x'] ** 2 + e_nf.coords['y'] ** 2) / (2 * radius_mm)

# apply the phase, xarray drops the attrs of a binary operation so they are restored by hand
# (this is exactly the gap combine_beams is meant to close)
e_curved = e_nf * np.exp(1j * phase_curved)
e_curved.name = e_nf.name
e_curved.attrs = dict(e_nf.attrs)

# split into the cartesian and the polar pair, each with a colour map that suits it:
# diverging and symmetric for the signed pair, cyclic for the wrapped phase
components_2D = [
    (lb.real(e_curved), dict(cmap='seismic', vmin=-1.0, vmax=1.0)),
    (lb.imag(e_curved), dict(cmap='seismic', vmin=-1.0, vmax=1.0)),
    (lb.amplitude(e_curved), dict(cmap='jet')),
    (lb.phase(e_curved), dict(cmap='twilight', vmin=-np.pi, vmax=np.pi)),
]

# --- figure 1 ---
fig_2D, axes_2D = plt.subplots(2, 2, figsize=(11, 9))

for ax, (component, style) in zip(axes_2D.flat, components_2D):
    lb.plot_2D(component,
        ax=ax,
        # workaround: value_range is only honoured on a log scale, vmin/vmax
        # reach the plot call through **kwargs
        title=component.name,          # label is shared, the name is what distinguishes them
        **style,
    )

fig_2D.suptitle('E(x, y) on a curved wavefront')
fig_2D.tight_layout()

# save figure
path_2D = FIG_DIR / 'components_wavefront_2D.png'
fig_2D.savefig(path_2D, dpi=130)


# =====================================================================
# 2. spectral: a chirped pulse, where the phase is the point
# =====================================================================

# gaussian spectrum on a baseband angular frequency axis
spectrum = lb.create_beam_1D(
    type='Gauss',
    func_params={'width': 0.15},
    label='Chirped pulse',
    dim='omega',
    axis_unit='rad/fs',
    axis_pixelsize=0.003,
    axis_N=201,
)

# S -> E, so that the spectral phase can be attached to an amplitude
e_spectrum = lb.Int_to_Efield(spectrum)

# pure second order phase, 200 fs² of GDD: phi = 1/2 * GDD * omega²
gdd_fs2 = 200.0
phase_chirp = 0.5 * gdd_fs2 * e_spectrum.coords['omega'] ** 2

# apply the chirp, restoring the attrs as above
e_chirped = e_spectrum * np.exp(1j * phase_chirp)
e_chirped.name = e_spectrum.name
e_chirped.attrs = dict(e_spectrum.attrs)

# the amplitude is untouched by the chirp, the phase carries all of it
amplitude_chirped = lb.amplitude(e_chirped)
phase_wrapped = lb.phase(e_chirped)
phase_unwrapped = lb.phase(e_chirped, unwrap='omega')

# --- figure 2 ---
# each panel gets its own axes, plot_1D cannot mix 'arb.u.' and 'rad' on one
fig_1D, axes_1D = plt.subplots(1, 3, figsize=(15, 4))

lb.plot_1D(amplitude_chirped,
    ax=axes_1D[0],
    title='Amplitude is unchanged by the chirp',
)

lb.plot_1D(phase_wrapped,
    ax=axes_1D[1],
    title='Wrapped into (-π, π]',
)

lb.plot_1D(phase_unwrapped,
    ax=axes_1D[2],
    title=f'Unwrapped, a parabola of {gdd_fs2:.0f} fs²',
)

# the unwrapped phase is the quantity a taylor fit reads GD/GDD/TOD off.
# np.unwrap removes the jumps but not the absolute offset: it starts from the
# wrapped first sample, so the result is the true parabola plus an arbitrary
# multiple of 2pi. That constant is the CEP, the c0 of the taylor expansion,
# so the analytic curve is referenced to the same offset before comparing
omega = phase_unwrapped.coords['omega'].values
phase_offset = float(phase_unwrapped.sel(omega=0.0, method='nearest'))

axes_1D[2].plot(
    omega,
    0.5 * gdd_fs2 * omega ** 2 + phase_offset,
    'k--', lw=1, label='1/2 GDD ω² + CEP',
)
axes_1D[2].legend()

fig_1D.suptitle('E(ω) of a chirped pulse')
fig_1D.tight_layout()

# save figure
path_1D = FIG_DIR / 'components_chirp_1D.png'
fig_1D.savefig(path_1D, dpi=130)


# =====================================================================
# 3. what the components carry
# =====================================================================

print(f"{'name':18s} {'long_name':14s} {'units':8s} label")
print('-' * 66)
for component in [c for c, _ in components_2D] + [amplitude_chirped, phase_wrapped]:
    print(f"{str(component.name):18s} "
          f"{str(component.attrs.get('long_name')):14s} "
          f"{str(component.attrs.get('units')):8s} "
          f"{component.attrs.get('label')}")

print(f"\nsaved {path_2D}")
print(f"saved {path_1D}")

plt.show()
