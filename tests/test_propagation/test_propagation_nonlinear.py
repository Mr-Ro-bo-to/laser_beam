# user facing walkthrough of propagate_nonlinear
#
# builds a pulsed beam the way a user would - a spatial profile from
# create_beam_xy, a temporal profile from create_beam_1D, combined into
# E(x, y, omega) by make_pulsed_beam - propagates it through bulk glass, and
# plots the result with plot_1D/plot_2D.
#
# 100 fs at 800 nm, 5 uJ, 1 mm Gaussian (1/e^2 width, so w0 = 0.5 mm) through
# 100 mm of fused silica.
#
# the parameters are chosen so self focusing and dispersion are comparable:
#   - the peak power is ~19x critical for fused silica, putting the Marburger
#     collapse distance at ~150 mm, so over 100 mm self focusing is strong but
#     does not collapse. it shows as the on axis fluence climbing over the
#     second half of the beam evolution panel.
#   - 100 fs rather than 30 fs keeps dispersion at ~1.4x over this length. a
#     shorter pulse would stretch so fast that the Kerr term dies in the first
#     few mm and only dispersion would be left.
#
# the grid is kept small so the walkthrough runs in seconds, and the transverse
# one is small enough to matter:
#   - 49 x 49 samples at 20 um is a +/-0.48 mm window, barely one w0. the
#     Gaussian is therefore truncated at ~16% of its peak, and ~10% of its
#     energy falls outside the grid. the energy is normalized over what is on
#     the grid, so the printed numbers are self consistent, but this is a
#     demonstration of the interface, not a converged run - widen the window
#     before reading a fluence off it.
#   - a 100 fs pulse only has ~9 nm of bandwidth, so the time *window* has to be
#     long (1.5 ps) to give the spectrum enough bins, and long enough that the
#     dispersed pulse does not wrap around. that sets nt, not the pulse length.

from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import laser_beam as lb
from laser_beam.constants import c0, eps_0

# figures go next to the repo root, whatever the working directory is
FIG_DIR = Path(__file__).resolve().parents[2] / 'Figures'

# --- 1. spatial intensity profile ---
# gauss_2D takes the 1/e^2 (D4sigma) width, unlike supergauss_round_2D which
# takes the FWHM. the figure title is built from these, so it cannot drift
PROFILE_XY = 'Gauss'
WIDTH_XY = 1.0      # 1/e^2 width in 'mm', so the radius w0 is half of it
DX_XY = 0.02        # transverse pixel size in 'mm'
N_XY = 49           # samples per transverse axis
beam_xy = lb.create_beam_xy(
    type=PROFILE_XY,
    label='Input',
    func_params={'width_x': WIDTH_XY, 'width_y': WIDTH_XY},
    axis_unit='mm',
    axis_pixelsize=DX_XY,
    axis_x_N=N_XY,
    axis_y_N=N_XY,
)

# --- 2. temporal intensity profile ---
# gauss_1D takes the 1/e^2 width (D4sigma), FWHM = 0.5887 * width.
# the time step must stay coarser than pi/omega_carrier (1.33 fs at 800 nm)
TAU_FWHM = 100e-15
beam_t = lb.create_beam_1D(
    type='Gauss',
    label='Input',
    func_params={'width': TAU_FWHM / 0.5887},
    dim='t',
    axis_unit='s',
    axis_pixelsize=15e-15,
    axis_N=99,
)

# --- 3. combine into E(x, y, omega) ---
# the energy goes in here, so the beam that reaches the solver is a real field
# in 'V/m' and nothing downstream has to guess at a scale
WAVELENGTH = 800e-9
ENERGY = 5e-6
beam_in = lb.make_pulsed_beam(
    beam_xy, beam_t, 
    wavelength=WAVELENGTH,
    energy=ENERGY, 
    label='Input',
)

print('input beam')
print('  dims      :', dict(beam_in.sizes))
print('  units     :', beam_in.attrs['units'])
print(f"  wavelength: {2 * np.pi * c0 / beam_in.omega.values[-1] * 1e9:.0f} .. "
      f"{2 * np.pi * c0 / beam_in.omega.values[0] * 1e9:.0f} nm")

# --- 4. propagate ---
# index_in stays at its default: the beam above is a vacuum field, and the
# solver converts it to the field inside the glass at constant pulse energy
beam_out, run = lb.propagate_nonlinear(
    beam_in,
    distance=100e-3,
    material='fused_silica',
    Nz=200,
    store_z=30,
    diagnostics=True,
    label='Output',
    progress=True,
)

print('\nrun')
for key in ('material', 'wavelength_ref', 'n_ref', 'phi_nl_step',
            'energy_ratio', 'distance', 'Nz'):
    print(f"  {key:18s} {run.attrs[key]}")
# phi_nl_step is evaluated on the input intensity, so this is an upper bound:
# dispersion stretches the pulse as it goes and the real B is smaller
print(f"  B upper bound      "
      f"{run.attrs['phi_nl_step'] * run.attrs['Nz']:.2f} rad")

# --- 5. back to the time domain for the temporal plots ---
to_time = lambda b: lb.fft_1d(b, dim='omega', direction='inverse',
                              angular_frequency=True, label=b.attrs.get('label'))
beam_in_t = to_time(beam_in)
beam_out_t = to_time(beam_out)


axis = dict(x=beam_in.sizes['x'] // 2, y=beam_in.sizes['y'] // 2)


# input and output are both real fields in 'V/m', so they convert to a physical
# intensity and need no normalization to be compared. each lives in its own
# medium though - the input is still the vacuum field, the output is the field
# inside the glass - which is the same bookkeeping index_in does for the solver
def on_axis_intensity(beam, index, label):
    beam = lb.Efield_to_Int(beam.isel(**axis), n=index, units_out='GW/cm²')
    return beam.assign_attrs(label=label)


int_in_t = on_axis_intensity(beam_in_t, 1.0, 'input')
int_out_t = on_axis_intensity(beam_out_t, run.attrs['n_ref'], 'output')


# the spectra stay normalized: |E(omega)|^2 is a spectral density, and nothing
# in the package applies the density Jacobian yet, so an absolute intensity
# label on it would be a lie. only the shape is read off this panel
def on_axis_spectrum(beam, label):
    beam = np.abs(beam.isel(**axis)) ** 2
    beam = beam / beam.max()
    beam.name = 'Spectral intensity'
    beam.attrs = {'units': 'arb.u.', 'label': label,
                  'long_name': 'Spectral intensity'}
    return beam


int_in_w = on_axis_spectrum(beam_in, 'input')
int_out_w = on_axis_spectrum(beam_out, 'output')

# beam evolution along z, straight out of the diagnostics: trace_x is the
# fluence along the x cut through the axis, recorded at every step rather than
# only at the stored planes. it carries an absolute scale in 'J/m^2', so unlike
# the on-axis profiles above these two need no normalization to be compared
lineout_xz = run.trace_x
lineout_xz.name = 'Fluence'

lineout_in = lineout_xz.isel(z=0, drop=True).assign_attrs(label='input')
lineout_out = lineout_xz.isel(z=-1, drop=True).assign_attrs(label='output')

# --- 6. plot ---
fig, ax = plt.subplots(2, 3, figsize=(15, 8))

# top row: lineouts before and after
lb.plot_1D(lineout_in, ax=ax[0, 0], x_plot_units='mm',
           legend_label='input', title='Lineout in x')
lb.plot_1D(lineout_out, ax=ax[0, 0], x_plot_units='mm',
           legend_label='output', title='Lineout in x')

lb.plot_1D(int_in_t, ax=ax[0, 1], x_plot_units='fs',
           legend_label='input', title='On axis, temporal')
lb.plot_1D(int_out_t, ax=ax[0, 1], x_plot_units='fs',
           legend_label='output', title='On axis, temporal')

# spectra against wavelength as a secondary coordinate on 'omega'.
# the engine works in omega, wavelength is only for reading
int_in_w = lb.append_coord_wavelength(int_in_w, units='nm')
int_out_w = lb.append_coord_wavelength(int_out_w, units='nm')
lb.plot_1D(int_in_w, ax=ax[0, 2], coord='wavelength',
           legend_label='input', title='On axis, spectrum')
lb.plot_1D(int_out_w, ax=ax[0, 2], coord='wavelength',
           legend_label='output', title='On axis, spectrum')

# the grid spans far more bandwidth than the pulse fills, so zoom onto the part
# carrying signal, taken from the broader of the two spectra
lam_nm = int_out_w.coords['wavelength'].values
lit = lam_nm[int_out_w.values > 1e-3]
pad = 0.12 * (lit.max() - lit.min())
lam_lim = (lit.min() - pad, lit.max() + pad)
ax[0, 2].set_xlim(*lam_lim)

# bottom row: the same three quantities resolved along z.
# aspect_match is off throughout, the two axes are not the same quantity
lb.plot_2D(lineout_xz, x='z', y='x', ax=ax[1, 0], aspect_match=False,
           plot_unit_x='mm', plot_unit_y='mm', title='Beam evolution')

lb.plot_2D(run.trace_t, x='z', y='t', ax=ax[1, 1], aspect_match=False,
           plot_unit_x='mm', plot_unit_y='fs', title='Temporal evolution')
ax[1, 1].set_ylim(-250, 250)

spectrum_lam = lb.append_coord_wavelength(run.spectrum, units='nm')
lb.plot_2D(spectrum_lam, x='z', y='wavelength', ax=ax[1, 2], aspect_match=False,
           plot_unit_x='mm', title='Spectral evolution')
ax[1, 2].set_ylim(*lam_lim)

# the title reads the input parameters and the run attributes rather than
# repeating them, so changing a parameter above relabels the figure
fig.suptitle(
    f"{TAU_FWHM * 1e15:.0f} fs at {WAVELENGTH * 1e9:.0f} nm, "
    f"{ENERGY * 1e6:.0f} uJ, {WIDTH_XY:.1f} mm {PROFILE_XY} (1/e^2) on a "
    f"+/-{(N_XY - 1) * DX_XY / 2:.2f} mm window, through "
    f"{run.attrs['distance'] * 1e3:.0f} mm "
    f"{run.attrs['material'].replace('_', ' ')}   |   "
    f"B < {run.attrs['phi_nl_step'] * run.attrs['Nz']:.1f} rad, "
    f"energy ratio {run.attrs['energy_ratio']:.6f}", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.95])
path = FIG_DIR / 'propagate_nonlinear_walkthrough.png'
fig.savefig(path, dpi=130)
print(f"\nsaved {path}")

plt.show()