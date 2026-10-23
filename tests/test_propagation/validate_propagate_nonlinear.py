# validation ladder for propagate_nonlinear
# each rung isolates one operator, so a failure points at a single term.
# the solver takes the beam on the absolute angular frequency axis (x, y, omega),
# so no carrier is passed anywhere in here.
# run as a script, every check prints its computed value against a reference.

import numpy as np
import xarray as xr

import laser_beam as lb
from laser_beam.constants import c0, eps_0


# build a Gaussian pulsed beam on the absolute angular frequency axis
def make_beam(w0=1e-3, tau_fwhm=100e-15, wl=1030e-9, nx=96, nt=64,
              x_half=5e-3, t_half=1e-12, energy=1e-3):
    """Gaussian beam in (x, y, omega), built with make_pulsed_beam."""
    x = np.linspace(-x_half, x_half, nx)
    y = np.linspace(-x_half, x_half, nx)
    t = np.linspace(-t_half, t_half, nt, endpoint=False)
    t0 = tau_fwhm / 1.6651

    # transform limited Gaussian intensity profiles. the field amplitude the
    # builder takes the square root of is exp(-r^2/w0^2) exp(-t^2/2 t0^2)
    beam_xy = xr.DataArray(
        np.exp(-2 * (x[:, None] ** 2 + y[None, :] ** 2) / w0 ** 2),
        dims=('x', 'y'),
        coords={'x': ('x', x, {'units': 'm'}), 'y': ('y', y, {'units': 'm'})},
        name='Intensity', attrs={'units': 'arb.u.'})
    beam_t = xr.DataArray(
        np.exp(-t ** 2 / t0 ** 2), dims='t',
        coords={'t': ('t', t, {'units': 's'})},
        name='Intensity', attrs={'units': 'arb.u.'})

    # the solver needs a fully defined beam, so the energy is set here. it is
    # the vacuum energy, the propagator converts to the field in the material
    return lb.make_pulsed_beam(beam_xy, beam_t, wavelength=wl, energy=energy,
                               label='test')


# the conjugate time domain envelope, same convention the solver uses
def to_time(beam):
    v = np.fft.ifftshift(beam.transpose('x', 'y', 'omega').values, axes=(0, 1, 2))
    v = np.fft.ifft(v, axis=2, norm='ortho')
    return np.fft.fftshift(v, axes=(0, 1, 2))


# the implied time axis of an omega grid
def time_axis(beam):
    w = beam.coords['omega'].values
    nt = w.size
    dt = 2 * np.pi / (nt * (w[1] - w[0]))
    return (np.arange(nt) - nt // 2) * dt


# 1/e^2 radius from the second moment of the on-peak time slice
def radius_2nd_moment(beam):
    field = to_time(beam)
    profile = np.abs(field[:, :, beam.sizes['omega'] // 2]) ** 2
    x = beam.coords['x'].values
    p = profile.sum(axis=1)
    return 2 * np.sqrt((p * x ** 2).sum() / p.sum())


# FWHM by linear interpolation on a single peaked trace
def fwhm(t, y):
    y = y / y.max()
    idx = np.where(y >= 0.5)[0]
    lo, hi = idx[0], idx[-1]

    # interpolate the two half maximum crossings
    if lo > 0:
        f = (0.5 - y[lo - 1]) / (y[lo] - y[lo - 1])
        t_lo = t[lo - 1] + f * (t[lo] - t[lo - 1])
    else:
        t_lo = t[lo]
    if hi < len(t) - 1:
        f = (0.5 - y[hi]) / (y[hi + 1] - y[hi])
        t_hi = t[hi] + f * (t[hi + 1] - t[hi])
    else:
        t_hi = t[hi]

    return t_hi - t_lo


# report one check, a zero target uses an absolute tolerance
def check(label, got, want, tol, unit=''):
    err = abs(got - want) if want == 0 else abs(got - want) / abs(want)
    ok = err <= tol
    print(f"  {label:34s} {got:12.5g} {want:12.5g} {unit:8s} "
          f"{'OK' if ok else 'FAIL'}")
    return ok


results = []

# --- 0. the beam is self describing, no carrier anywhere ---
print("\n=== 0. absolute omega axis, no carrier supplied ===")
w0, wl = 1e-3, 1030e-9
beam = make_beam(w0=w0, wl=wl)
print('  dims      :', beam.dims)
print(f"  omega span: {beam.omega.values[0]:.4e} .. "
      f"{beam.omega.values[-1]:.4e} rad/s")
_, ds0 = lb.propagate_nonlinear(beam, distance=0.1, material='vacuum', Nz=5,
                                diagnostics=True)
# the reference frequency must come back as the grid centre, i.e. the carrier
results.append(check('reference wavelength recovered',
                     ds0.attrs['wavelength_ref'] * 1e9, wl * 1e9, 1e-9, 'nm'))

# a baseband axis must be refused rather than silently misinterpreted
try:
    bad = beam.assign_coords(
        omega=('omega', beam.omega.values - 2 * np.pi * c0 / wl,
               {'units': 'rad/s'}))
    lb.propagate_nonlinear(bad, distance=0.1, material='vacuum', Nz=5)
    ok = False
except ValueError as exc:
    ok = 'baseband' in str(exc)
print(f"  {'baseband axis is refused':34s} {'ValueError':>12s} "
      f"{'ValueError':>12s} {'':8s} {'OK' if ok else 'FAIL'}")
results.append(ok)

# a beam that carries only a shape must be refused too: the Kerr term has no
# strength without a real field, and the solver no longer scales anything itself
try:
    lb.propagate_nonlinear(beam.assign_attrs(units='arb.u.'), distance=0.1,
                           material='vacuum', Nz=5)
    ok = False
except ValueError as exc:
    ok = 'V/m' in str(exc)
print(f"  {'arb.u. field is refused':34s} {'ValueError':>12s} "
      f"{'ValueError':>12s} {'':8s} {'OK' if ok else 'FAIL'}")
results.append(ok)

# --- 1. diffraction only, vacuum, against the analytic Gaussian w(z) ---
print("\n=== 1. diffraction only, vacuum: Gaussian w(z) ===")
zr = np.pi * w0 ** 2 / wl
out = lb.propagate_nonlinear(beam, distance=zr, material='vacuum', Nz=20)
results.append(check('w(zr)/w0', radius_2nd_moment(out) / w0, np.sqrt(2), 0.02))

# --- 2. against the existing linear propagate() ---
# the two must agree where their physics overlaps: vacuum, no Kerr, no dispersion
print("\n=== 2. against the existing linear propagate() ===")
nl = lb.propagate_nonlinear(beam, distance=0.5, material='vacuum', Nz=10)
mid = beam.sizes['omega'] // 2

slice_in = xr.DataArray(
    to_time(beam)[:, :, mid], dims=('x', 'y'),
    coords={'x': beam.coords['x'], 'y': beam.coords['y']},
    name='E-Field', attrs={'units': 'V/m'})
ff = lb.fft_xy(slice_in)

# fft_1d rebuilds coords from dims only, and propagate() needs the wavelength
# as a size-1 dimension rather than a scalar coordinate
ff = lb.add_singleton_dim(ff, dim='wavelength', value=wl, units='m')
dist = lb.create_coord_da(values=0.5, dim='z', units='m')
lin = lb.fft_xy(lb.propagate(ff, dist), direction='inverse')

prof_nl = np.abs(to_time(nl)[:, :, mid]) ** 2
prof_li = np.abs(lin.squeeze().values) ** 2
dev = np.max(np.abs(prof_nl / prof_nl.max() - prof_li / prof_li.max()))
results.append(check('max profile deviation', dev, 0.0, 2e-3))

# --- 3. dispersion only, against the analytic GDD broadening ---
# dt must stay coarser than pi/omega_ref (1.33 fs at 800 nm), 2 fs here
print("\n=== 3. dispersion only: GDD broadening in fused silica ===")
tau, L = 20e-15, 5e-3
beam_d = make_beam(w0=1e-3, tau_fwhm=tau, wl=800e-9, nx=16, nt=256,
                   t_half=256e-15)
out_d = lb.propagate_nonlinear(beam_d, distance=L, material='fused_silica',
                               Nz=50, diffraction=False, kerr=False)

t = time_axis(beam_d)
trace = np.abs(to_time(out_d)[8, 8, :]) ** 2
gdd = float(lb.gvd(800e-9, 'fused_silica')) * L
want = tau * np.sqrt(1 + (4 * np.log(2) * gdd / tau ** 2) ** 2)
results.append(check('output FWHM', fwhm(t, trace) * 1e15, want * 1e15, 0.02, 'fs'))

# --- 4. Kerr only ---
print("\n=== 4. Kerr only ===")
beam_k = make_beam(w0=1e-3, tau_fwhm=100e-15, wl=800e-9, nx=16, nt=256,
                   t_half=500e-15)
kw = dict(distance=1e-3, material='fused_silica', Nz=200,
          diffraction=False, dispersion=False)
out_k = lb.propagate_nonlinear(beam_k, self_steepening=False, **kw)

# with the Kerr coefficient frozen at the reference the step is a pure phase
# rotation, so the temporal intensity must come back untouched
i_in = np.abs(to_time(beam_k)[8, 8, :]) ** 2
i_in = i_in / i_in.max()
i_out = np.abs(to_time(out_k)[8, 8, :]) ** 2
i_out = i_out / i_out.max()
results.append(check('shape change, frozen coefficient',
                     np.max(np.abs(i_out - i_in)), 0.0, 1e-12))


# the omega dependence of the Kerr coefficient scales with fractional bandwidth.
# doubling the pulse length and the energy together holds the peak intensity,
# and so the B-integral, fixed while halving the bandwidth
def steepening_effect(tau, energy):
    b = make_beam(w0=1e-3, tau_fwhm=tau, wl=800e-9, nx=16, nt=256,
                  t_half=500e-15, energy=energy)
    o = lb.propagate_nonlinear(b, distance=1e-3, material='fused_silica',
                               Nz=200, diffraction=False,
                               dispersion=False, self_steepening=True)
    ref = np.abs(to_time(b)[8, 8, :]) ** 2
    got = np.abs(to_time(o)[8, 8, :]) ** 2
    return np.max(np.abs(got / got.max() - ref / ref.max()))


e1 = steepening_effect(100e-15, 1e-3)
e2 = steepening_effect(200e-15, 2e-3)
print(f"  effect at 100 fs / 200 fs        {e1:.5g} / {e2:.5g}")
results.append(check('halving bandwidth halves effect', e1 / e2, 2.0, 0.10))

# --- 5. energy conservation ---
# the linear operators are unitary and the frozen Kerr step is a phase
# rotation, so nothing here may change the energy
print("\n=== 5. energy conservation ===")
_, ds_k = lb.propagate_nonlinear(beam_k, self_steepening=False,
                                 diagnostics=True, **kw)
results.append(check('kerr energy ratio', float(ds_k.energy[-1]), 1.0, 1e-12))
_, ds_lin = lb.propagate_nonlinear(beam, distance=0.5, material='vacuum',
                                   Nz=20, diagnostics=True)
results.append(check('vacuum energy ratio', float(ds_lin.energy[-1]), 1.0, 1e-12))

# --- 6. diagnostics dataset ---
print("\n=== 6. diagnostics dataset ===")
beam_e = make_beam(w0=w0, wl=wl, energy=1e-3)
_, ds = lb.propagate_nonlinear(beam_e, distance=0.01, material='fused_silica',
                               Nz=40, store_z=10, diagnostics=True)
print('  sizes    :', dict(ds.sizes))
print('  z_store  :', ds.z_store.values, ds.z_store.attrs['units'])
print('  vars     :', list(ds.data_vars))

# the beam carries 1 mJ in vacuum, and entering the material conserves the
# pulse energy, so the stored input plane must still carry 1 mJ when measured
# with the material index. with the 'ortho' convention Parseval holds, so the
# sum may be taken over omega
dV = (float(ds.x[1] - ds.x[0]) * float(ds.y[1] - ds.y[0])
      * float(ds.t[1] - ds.t[0]))
e_stored = (eps_0 * c0 * ds.attrs['n_ref'] / 2
            * float(np.sum(np.abs(ds.field_z.isel(z_store=0).values) ** 2)) * dV)
results.append(check('energy of stored input plane', e_stored * 1e3, 1.0, 1e-6, 'mJ'))
results.append(check('z_store count', ds.sizes['z_store'], 5, 0))

# the transverse traces are the fluence along a cut through the axis, so they
# must reproduce the time integral of the stored planes. Parseval again lets the
# integral be a sum over omega
fluence = (eps_0 * c0 * ds.attrs['n_ref'] / 2 * float(ds.t[1] - ds.t[0])
           * (np.abs(ds.field_z) ** 2).sum('omega'))
cut_in = fluence.isel(z_store=0, y=ds.sizes['y'] // 2).values
err_in = np.max(np.abs(ds.trace_x.isel(z=0).values - cut_in)) / cut_in.max()
results.append(check('trace_x vs stored input plane', err_in, 0.0, 1e-10))

# at the output plane the two differ by half a linear step: the traces are taken
# inside the loop, where the field runs dz/2 ahead, the stored planes are pulled
# back onto the plane
cut_out = fluence.isel(z_store=-1, y=ds.sizes['y'] // 2).values
err_out = np.max(np.abs(ds.trace_x.isel(z=-1).values - cut_out)) / cut_out.max()
results.append(check('trace_x vs stored output plane', err_out, 0.0, 1e-3))

# absolute check on the prefactor: a Gaussian of energy E and 1/e^2 radius w0
# peaks at 2E/(pi w0^2). the on-axis pixel of an even grid sits half a pixel off
# centre, in both x and y, so the sampled peak lands ~1% low
f_peak = 2 * 1e-3 / (np.pi * w0 ** 2)
results.append(check('peak fluence of the input plane',
                     float(ds.trace_x.isel(z=0).max()), f_peak, 2e-2, 'J/m^2'))

# --- 6b. index_in ---
# the same field declared as already being inside the material carries n times
# the intensity, since I = n eps0 c |E|^2 / 2 with nothing rescaled
print("\n=== 6b. index_in: which medium the input field is in ===")
_, ds_n = lb.propagate_nonlinear(beam_e, distance=0.01,
                                 material='fused_silica', Nz=40,
                                 index_in=ds.attrs['n_ref'],
                                 diagnostics=True)
ratio = float(ds_n.trace_x.isel(z=0).max() / ds.trace_x.isel(z=0).max())
results.append(check('fluence ratio vs index_in=1', ratio,
                     ds.attrs['n_ref'], 1e-12))

# --- 7. a size-1 extra dimension survives the round trip ---
print("\n=== 7. size-1 extra dimension (add_singleton_dim) ===")
b_sd = lb.add_singleton_dim(make_beam(w0=1e-3, wl=1030e-9, nx=32, nt=32),
                            dim='shot', value=1, units='')
o_sd = lb.propagate_nonlinear(b_sd, distance=0.5, material='vacuum', Nz=5)
print('  in dims  :', b_sd.dims, '->  out dims:', o_sd.dims)
results.append(check('output dims preserved', int(o_sd.dims == b_sd.dims), 1, 0))

print(f"\n{'=' * 62}")
print(f"{sum(1 for r in results if r)}/{len(results)} checks passed")