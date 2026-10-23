# Author: Claude Code

# test: specify a spectrum in wavelength, add a spectral phase, transform to the time domain
#
# the grid is uniform in angular frequency ('omega', the fft needs that), the spectrum is
# specified against the 'wavelength' coordinate that hangs off it.
# the fft builds a zero centered reciprocal axis, so the array centre acts as the carrier:
# the result is the pulse ENVELOPE, the carrier is not resolved. That is why dt can be coarse.
#
# units: omega in 'rad/fs' and t in 'fs', so the phase derivatives are in fs, fs^2, fs^3.

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import laser_beam as lb


# --- input parameters ------------------------------------------------------

lambda_0 = 1030.0           # nm, centre wavelength
delta_lambda = 40.0         # nm, FWHM of the spectrum
N = 256                     # number of grid points
dt = 4.0                    # fs, time resolution (only the envelope, no carrier)

# spectral phase as derivatives at omega_0: [CEP 'rad', GD 'fs', GDD 'fs^2', TOD 'fs^3']
coeffs_phase = [0.0, 0.0, 1000.0, 5000.0]

# treat the specified spectrum as a spectral density (per nm) -> apply the jacobian
spectrum_is_density = True


# --- local helper functions (move to the library later) --------------------

# combine amplitude and phase to a complex field
def combine_amplitude_phase(amplitude: xr.DataArray, phase: xr.DataArray, label: str = None) -> xr.DataArray:
    """
    Combine an amplitude and a phase into a complex field.

    Calculates field = amplitude * exp(i * phase). The metadata (name, units,
    coordinates) is taken from the amplitude, the phase only contributes its values.

    Parameters
    ----------
    amplitude : xr.DataArray
        Real amplitude, ex. the output of Int_to_Efield.

    phase : xr.DataArray
        Phase on the same grid, units 'rad' or 'deg'.

    label : str, optional
        Label of the returned DataArray, taken from the amplitude if None.

    Returns
    -------
    field : xr.DataArray
        Complex field with the amplitude's metadata.

    Examples
    --------
    field = combine_amplitude_phase(amplitude, phase)
    """
    # validate matching grids
    if amplitude.dims != phase.dims:
        raise ValueError(f"dims mismatch: amplitude={amplitude.dims}, phase={phase.dims}")
    if amplitude.shape != phase.shape:
        raise ValueError(f"shape mismatch: amplitude={amplitude.shape}, phase={phase.shape}")

    # convert the phase to 'rad'
    units_phase = phase.attrs.get('units', 'rad')
    values_phase = lb.rescale_by_units(phase.values, units_phase, 'rad') if units_phase != 'rad' else phase.values

    # complex field
    field = amplitude.copy(data=amplitude.values * np.exp(1j * values_phase))

    if label is not None:
        field.attrs['label'] = label

    return field

# measure the full width at half maximum of a 1D beam
def fwhm_1D(beam: xr.DataArray, coord: str = None) -> float:
    """
    Measure the FWHM of a 1D distribution by linear interpolation.

    Parameters
    ----------
    beam : xr.DataArray
        1D beam, single peak.

    coord : str, optional
        Coordinate to measure along, the dimension coordinate if None.
        Same idea as 'coord' in plot_1D, ex. 'wavelength' on an 'omega' dimension.

    Returns
    -------
    width : float
        Full width at half maximum, in units of the coordinate.

    Examples
    --------
    width = fwhm_1D(beam)

    width = fwhm_1D(beam, coord='wavelength')
    """
    x = beam.coords[beam.dims[0] if coord is None else coord].values
    y = beam.values

    # find the samples above half maximum
    half = 0.5 * np.nanmax(y)
    above = np.flatnonzero(y >= half)

    if above.size < 2:
        raise ValueError("Not enough points above half maximum to measure a width")

    i_left, i_right = above[0], above[-1]

    # interpolate the crossing on both edges
    x_left = np.interp(half, [y[i_left - 1], y[i_left]], [x[i_left - 1], x[i_left]]) if i_left > 0 else x[i_left]
    x_right = np.interp(half, [y[i_right + 1], y[i_right]], [x[i_right + 1], x[i_right]]) if i_right < x.size - 1 else x[i_right]

    width = abs(x_right - x_left)

    return width

# build the complex field and transform it to the time domain
def spectrum_2_time(spectrum: xr.DataArray, coeffs: list, omega_0: float, label: str = 'Pulse'):
    """
    Apply a spectral phase to a spectrum and transform it to the time domain.

    Parameters
    ----------
    spectrum : xr.DataArray
        Spectral intensity on an 'omega' dimension.

    coeffs : list
        Phase derivatives at omega_0 in ascending order ['rad', 'fs', 'fs^2', ...].

    omega_0 : float
        Carrier angular frequency ['rad/fs'], the expansion point of the phase.

    label : str, default='Pulse'
        Label of the returned time domain intensity.

    Returns
    -------
    field_spectrum : xr.DataArray
        Complex field in the frequency domain.

    intensity_time : xr.DataArray
        Envelope intensity in the time domain.

    Examples
    --------
    field, intensity = spectrum_2_time(spectrum, [0.0, 0.0, 1000.0], omega_0=1.83)
    """
    omega = spectrum.coords['omega'].values

    # spectral phase as a taylor expansion around the carrier
    phase = lb.poly_1D(omega, coeffs=coeffs, x0=omega_0, taylor=True)

    phase_beam = xr.DataArray(
        phase,
        dims=['omega'],
        coords={'omega': spectrum.coords['omega']},
        name='Phase',
        attrs={'units': 'rad', 'label': f'{label}, phase'},
    )

    # amplitude is the square root of the spectral intensity
    amplitude = lb.Int_to_Efield(spectrum)

    # complex field in the frequency domain
    field_spectrum = combine_amplitude_phase(amplitude, phase_beam, label=f'{label}, field')

    # transform to the time domain (omega -> t), the array centre acts as the carrier
    field_time = lb.fft_1d(field_spectrum, direction='inverse', angular_frequency=True, label=label)

    # envelope intensity
    intensity_time = lb.Efield_to_Int(field_time)
    intensity_time.attrs['label'] = label

    return field_spectrum, phase_beam, intensity_time


# --- build the frequency grid ---------------------------------------------

# carrier angular frequency ['rad/fs']
omega_0 = 2 * np.pi * lb.convert_wavelength_2_frequency(lambda_0 * 1e-9) * 1e-15

# the time resolution sets the spectral span, the number of points sets the resolution
omega_span = 2 * np.pi / dt
t_window = N * dt
delta_omega = omega_span / N

# guard: the grid must stay at positive frequencies, otherwise the wavelength is not physical
# (this is the same condition as dt > half an optical cycle, i.e. don't try to resolve the carrier)
if omega_span >= 2 * omega_0:
    raise ValueError(
        f"dt={dt} fs is too small: the omega grid would cross zero "
        f"(span={omega_span:.3f} rad/fs, omega_0={omega_0:.3f} rad/fs). "
        f"Use dt > {np.pi / omega_0:.2f} fs."
    )

# uniform grid in angular frequency, centered on the carrier
omega = lb.define_1D_array(N=N, delta=delta_omega, center=omega_0)

coord_omega = lb.create_coord_da(values=omega, dim='omega', units='rad/fs', long_name='ω')

# empty spectrum on the omega grid, the data needs the wavelength coordinate first
spectrum = xr.DataArray(
    np.zeros(N),
    dims=['omega'],
    coords={'omega': coord_omega},
    name='Intensity',
    attrs={'units': 'arb.u.', 'label': 'Spectrum'},
)

# add the secondary coordinates: cyclic frequency and wavelength
spectrum = lb.append_coord_frequency(spectrum, units='THz')
spectrum = lb.append_coord_wavelength(spectrum, units='nm')


# --- specify the spectrum in wavelength -----------------------------------

wavelength = spectrum.coords['wavelength'].values

# gaussian in wavelength, supergauss_1D with order=1 takes the FWHM directly
data = lb.supergauss_1D(wavelength, amplitude=1.0, x0=lambda_0, width=delta_lambda, order=1)

# spectral density per nm -> per rad/fs: S_omega = S_lambda * |dlambda/domega| = S_lambda * lambda^2/(2 pi c)
# only the shape matters here, the constants drop out with the normalization below
if spectrum_is_density:
    data = data * wavelength**2

# normalize the peak
spectrum.values = data / np.max(data)


# --- transform to the time domain ----------------------------------------

# transform limited reference and the chirped pulse
_, _, intensity_time_0 = spectrum_2_time(spectrum, [0.0], omega_0, label='Transform limited')
field_spectrum, phase_beam, intensity_time = spectrum_2_time(spectrum, coeffs_phase, omega_0, label='Chirped')


# --- checks ---------------------------------------------------------------

print(f"\n--- grid ---")
print(f"  omega_0        : {omega_0:.4f} rad/fs  ({lambda_0} nm)")
print(f"  dt             : {dt} fs (half optical cycle: {np.pi / omega_0:.2f} fs)")
print(f"  t window       : {t_window:.0f} fs")
print(f"  omega span     : {omega_span:.3f} rad/fs")
print(f"  wavelength     : {wavelength.min():.0f} ... {wavelength.max():.0f} nm")

# spectral bandwidth as a frequency ['1/fs']: delta_nu = c * delta_lambda / lambda^2
delta_nu = lb.c0 * delta_lambda * 1e-9 / (lambda_0 * 1e-9)**2 * 1e-15

# sampling: points across the spectral and temporal features
print(f"\n--- sampling ---")
print(f"  points across the spectral FWHM : {2 * np.pi * delta_nu / delta_omega:.1f}")
print(f"  points across the temporal FWHM : {fwhm_1D(intensity_time) / dt:.1f}")

# analytic duration: transform limited and stretched by the GDD
tau_0_analytic = 0.4413 / delta_nu
gdd = coeffs_phase[2] if len(coeffs_phase) > 2 else 0.0
tod = coeffs_phase[3] if len(coeffs_phase) > 3 else 0.0
tau_analytic = tau_0_analytic * np.sqrt(1 + (4 * np.log(2) * gdd / tau_0_analytic**2)**2)

print(f"\n--- pulse duration ---")
print(f"  spectral FWHM         : {fwhm_1D(spectrum, coord='wavelength'):.1f} nm = {delta_nu * 1e3:.2f} THz")
print(f"  transform limited     : {fwhm_1D(intensity_time_0):.1f} fs  (analytic {tau_0_analytic:.1f} fs)")
print(f"  with GDD={gdd:.0f} fs^2   : {fwhm_1D(intensity_time):.1f} fs  (analytic {tau_analytic:.1f} fs)")
print(f"  time bandwidth product: {delta_nu * fwhm_1D(intensity_time_0):.3f}  (0.441 for a gaussian)")

# the analytic stretch assumes a gaussian spectrum and pure GDD
if tod != 0.0:
    print(f"  note: TOD={tod:.0f} fs^3 reshapes the pulse, the analytic value only holds for pure GDD")

# energy conservation: fft with norm='ortho' preserves the sum of |E|^2
energy_spectrum = np.sum(np.abs(field_spectrum.values)**2)
energy_time = np.sum(intensity_time.values)
print(f"\n--- energy ---")
print(f"  sum |E(omega)|^2 : {energy_spectrum:.6f}")
print(f"  sum |E(t)|^2     : {energy_time:.6f}")
print(f"  conserved        : {np.isclose(energy_spectrum, energy_time)}")

# measure the spectral phase back from the complex field and fit it
phase_measured = np.unwrap(np.angle(field_spectrum.values))

# only fit where there is signal, the phase of the empty wings is noise
mask = spectrum.values > 0.01 * np.max(spectrum.values)

phase_fit_beam = xr.DataArray(
    phase_measured[mask],
    dims=['omega'],
    coords={'omega': lb.create_coord_da(values=omega[mask], dim='omega', units='rad/fs', long_name='ω')},
    name='Phase',
    attrs={'units': 'rad', 'label': 'Measured phase'},
)

fit = lb.fit_beam_1D(
    phase_fit_beam,
    type='poly',
    func_params={'order': 3, 'x0': omega_0, 'taylor': True},
)

print(f"\n--- spectral phase, fitted back from the complex field ---")
print(f"  {'':4} {'input':>12} {'fitted':>12}")
names = ['CEP', 'GD', 'GDD', 'TOD']
for i, name in enumerate(names):
    value_in = coeffs_phase[i] if i < len(coeffs_phase) else 0.0
    value_fit = fit.attrs['fit_results'][f'c{i}']['value']
    print(f"  {name:4} {value_in:12.3f} {value_fit:12.3f}")
print(f"  the CEP is only recovered modulo 2pi, np.unwrap sets an arbitrary offset")


# --- figures --------------------------------------------------------------

fig, ax = plt.subplots(1, 3, figsize=(14, 4))

# spectrum against the wavelength coordinate
lb.plot_1D(spectrum, ax=ax[0], coord='wavelength')

# spectral phase against omega
lb.plot_1D(phase_beam, ax=ax[1])
lb.plot_1D(fit, ax=ax[1], plot_style=lb.STYLE_FIT)

# envelope intensity in the time domain
lb.plot_1D(intensity_time_0, ax=ax[2])
lb.plot_1D(intensity_time, ax=ax[2])

plt.tight_layout()
plt.show()