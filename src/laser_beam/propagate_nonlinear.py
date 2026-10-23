"""Nonlinear beam propagation for laser_beam.

Split-step solver for a broadband pulse E(x, y, omega) propagating through a
bulk medium, including diffraction (non-paraxial angular spectrum evaluated per
frequency), material dispersion, and the Kerr nonlinearity.

The beam is given on the *absolute* angular frequency axis. That makes it self
describing: k(omega) = n(omega) omega / c and the Kerr coefficient
i omega n(omega) eps0 / 2 both follow from the axis itself, with no carrier to
supply. In the envelope form the same Kerr coefficient reads
i omega_c n eps0/2 (1 + omega_bb/omega_c), where the carrier cancels - the
self steepening factor is only omega_abs/omega_c written out.

A reference frequency still appears internally, as the origin of the moving
frame and the split point of the Kerr step, but it is read off the centre of
the supplied grid rather than asked for. It is a numerical choice, not physics:
changing it only slides the pulse within the implied time window and moves the
boundary between the exact and the perturbative half of the Kerr step.

Unlike `propagate`, which is a stateless operator broadcast over a whole z
coordinate at once, this is a marching solver: step q+1 depends on step q,
because the Kerr term depends on the instantaneous field. The propagation
therefore takes a step count and returns the field at the output plane, with
the z resolved behaviour available as diagnostics.

The module is two layers. `_split_step_core` is a plain numpy kernel working in
SI units and native FFT order, with no xarray or pint in the loop.
`propagate_nonlinear` is the wrapper that converts a beam to SI, calls the
kernel, and rebuilds a beam. Keeping unit handling out of the loop matters, it
is thousands of pint round trips over a run.
"""

import warnings

import numpy as np
import xarray as xr

# scipy's pocketfft wrapper is about twice as fast as numpy's on these grids
try:
    from scipy.fft import fftn as _fftn, ifftn as _ifftn, fft as _fft, ifft as _ifft
except ImportError:
    from numpy.fft import fftn as _fftn, ifftn as _ifftn, fft as _fft, ifft as _ifft

from laser_beam.constants import c0, eps_0
from laser_beam.materials import (refractive_index, group_velocity,
                                  nonlinear_index)
from laser_beam.utils import rescale_by_units, pixel_size_coord

__all__ = ['propagate_nonlinear']


# resolve which step indices get a stored field snapshot
def _resolve_store_indices(store_z, Nz: int, dz: float) -> np.ndarray:
    """
    Turn the store_z argument into an array of step indices in 0..Nz.

    The first and last plane are always included, so that isel(z_store=0) and
    isel(z_store=-1) are reliably the input and output field.

    Parameters
    ----------
    store_z : None, int or array_like
        None stores the endpoints only. An int stores every n-th step. An array
        is taken as z positions in 'm' and snapped to the nearest step.

    Nz : int
        Number of propagation steps.

    dz : float
        Step size in 'm'.

    Returns
    -------
    output : np.ndarray
        Sorted, unique step indices.

    Examples
    --------
    _resolve_store_indices(store_z=None, Nz=1000, dz=1e-5)

    output = _resolve_store_indices(
        store_z=100,
        Nz=1000,
        dz=1e-5,
    )
    """
    # endpoints only
    if store_z is None:
        idx = np.array([0, Nz])

    # every n-th step
    elif np.isscalar(store_z):
        step = int(store_z)
        if step < 1:
            raise ValueError(f"store_z as a step count must be >= 1, got {step}")
        idx = np.arange(0, Nz + 1, step)

    # explicit z positions, snapped to the nearest step
    else:
        z_want = np.atleast_1d(np.asarray(store_z, dtype=float))
        idx = np.round(z_want / dz).astype(int)
        idx = np.clip(idx, 0, Nz)

    # always keep both endpoints
    output = np.unique(np.concatenate([idx, [0, Nz]]))
    return output


# numpy kernel, SI units and native FFT order throughout
def _split_step_core(f, kx, ky, omega_bb, omega_abs, k, n_omega, k_ref, n_ref,
                     omega_ref, vg, n2, dz, dt, Nz, diffraction, self_steepening,
                     store_idx, progress):
    """
    Symmetrized split-step marching loop on plain numpy arrays.

    Operates in native (unshifted) FFT order on all three axes. The frame moves
    at vg, so the pulse stays put in the time window.

    Parameters
    ----------
    f : np.ndarray
        Complex field of shape (nx, ny, nt) in 'V/m', native FFT order.

    kx, ky : np.ndarray
        Transverse wavenumbers in 'rad/m', native FFT order.

    omega_bb : np.ndarray
        Angular frequency relative to the reference, in 'rad/s', native FFT
        order. This is what the moving frame is built from.

    omega_abs : np.ndarray
        Absolute angular frequency in 'rad/s', native FFT order.

    k : np.ndarray
        Wavenumber at each absolute frequency, in 'rad/m'.

    n_omega : np.ndarray
        Refractive index at each absolute frequency.

    k_ref : float
        Wavenumber at the reference frequency, in 'rad/m'.

    n_ref : float
        Refractive index at the reference frequency.

    omega_ref : float
        Reference angular frequency in 'rad/s'. Only the moving frame and the
        split of the Kerr term depend on it, the physics does not.

    vg : float
        Group velocity of the moving frame, in 'm/s'.

    n2 : float
        Nonlinear index in 'm^2/W', zero disables the Kerr term.

    dz : float
        Step size in 'm'.

    dt : float
        Time step in 's', only used to turn the time integrated intensity of
        the transverse traces into a fluence.

    Nz : int
        Number of steps.

    diffraction : bool
        Include the transverse wavenumber dependence in the propagator.

    store_idx : np.ndarray
        Step indices at which to store a field snapshot.

    progress : bool
        Print progress during the run.

    Returns
    -------
    output : dict
        'field' the output field, 'snapshots' of shape (n_store, nx, ny, nt),
        and the per step diagnostics 'energy', 'intensity_peak', 'trace_t',
        'spectrum', 'trace_x', 'trace_y', each with Nz+1 entries, plus
        'phi_nl_step'.
    """
    nx, ny, nt = f.shape
    ax3 = (0, 1, 2)

    # spectral phase per step, non-paraxial angular spectrum per frequency
    if diffraction:
        kz = np.sqrt((k[None, None, :] ** 2
                      - kx[:, None, None] ** 2
                      - ky[None, :, None] ** 2).astype(complex))
    else:
        kz = np.broadcast_to(k[None, None, :].astype(complex), (nx, ny, nt))

    # subtract the reference piston and move at the group velocity
    lin_phase = (kz - k_ref) - omega_bb[None, None, :] / vg
    lin_half = np.exp(0.5j * dz * lin_phase)
    lin_full = np.exp(1j * dz * lin_phase)
    lin_half_inv = np.exp(-0.5j * dz * lin_phase)

    # on an absolute frequency axis the Kerr operator is simply
    #   i * omega * n(omega) * eps0/2   acting on n2|E|^2 E
    # the carrier that appears in the envelope form cancels out. the part that
    # is flat across the spectrum is an exact phase rotation applied
    # analytically, which preserves |E| to machine precision, and the
    # frequency dependent remainder is applied spectrally to first order.
    # dropping self steepening means freezing omega at the reference.
    w_eff = omega_abs if self_steepening else np.full_like(omega_abs, omega_ref)
    A = omega_ref * n_ref * eps_0 / 2
    resid = (w_eff * n_omega / (omega_ref * n_ref) - 1.0)[None, None, :]
    has_resid = bool(np.any(np.abs(resid) > 1e-14))

    # nonlinear phase per step, the splitting degrades once this approaches 1 rad
    phi_nl_step = float(dz * A * abs(n2) * np.max(np.abs(f) ** 2))
    if phi_nl_step > 0.5:
        warnings.warn(
            f"Nonlinear phase per step is {phi_nl_step:.3g} rad (dz = {dz:.3g} m). "
            f"The operator splitting is only accurate for a small phase per step, "
            f"increase Nz to at least {int(np.ceil(Nz * phi_nl_step / 0.1))} "
            f"for 0.1 rad per step.",
            RuntimeWarning,
        )

    # on axis pixel for the traces, the grid is centred so index 0 is the axis
    # in native FFT order
    ic = jc = 0

    # diagnostic storage, index 0 holds the input plane
    energy = np.zeros(Nz + 1)
    intensity_peak = np.zeros(Nz + 1)
    trace_t = np.zeros((Nz + 1, nt))
    spectrum = np.zeros((Nz + 1, nt))
    trace_x = np.zeros((Nz + 1, nx))
    trace_y = np.zeros((Nz + 1, ny))
    snapshots = np.zeros((len(store_idx), nx, ny, nt), dtype=f.dtype)
    store_lookup = {int(s): i for i, s in enumerate(store_idx)}

    # intensity prefactor, using the index at the reference frequency
    i_pref = eps_0 * c0 * n_ref / 2

    # record the input plane. the time integral of |E|^2 doubles as the energy
    # reduction and as the fluence map the transverse traces are cut from
    a2 = np.abs(f) ** 2
    a2_t = a2.sum(axis=2)
    e_init = a2_t.sum()
    energy[0] = 1.0
    intensity_peak[0] = i_pref * a2.max()
    trace_t[0] = a2[ic, jc, :]
    spectrum[0] = np.abs(np.fft.fft(f[ic, jc, :])) ** 2
    trace_x[0] = i_pref * dt * a2_t[:, jc]
    trace_y[0] = i_pref * dt * a2_t[ic, :]
    if 0 in store_lookup:
        snapshots[store_lookup[0]] = f

    # leading half step, the loop then merges the trailing and leading halves
    # of consecutive steps into one full step
    F = _fftn(f, axes=ax3)
    F *= lin_half
    f = _ifftn(F, axes=ax3)

    for q in range(Nz):
        # nonlinear substep, in x, y, t space
        if n2 != 0.0:
            a2 = np.abs(f) ** 2

            # frequency dependent remainder, evaluated at the substep start
            corr = None
            if has_resid:
                nl = n2 * a2 * f
                corr = (1j * A * dz) * _ifft(resid * _fft(nl, axis=2), axis=2)

            # exact phase rotation for the spectrally flat part of the Kerr
            # term, this preserves |E| to machine precision
            f = f * np.exp(1j * (A * n2 * dz) * a2)
            if corr is not None:
                f += corr

        # full linear step, then back to x, y, t
        F = _fftn(f, axes=ax3)
        F *= lin_full
        f = _ifftn(F, axes=ax3)

        # f now runs half a linear step ahead of the plane z = (q+1)*dz. energy
        # is unitary under the linear step so it does not care, the traces are
        # off by half a step of linear propagation, the same order as the
        # splitting error itself, and the stored fields get the correction
        # applied
        a2 = np.abs(f) ** 2
        a2_t = a2.sum(axis=2)
        energy[q + 1] = a2_t.sum() / e_init
        intensity_peak[q + 1] = i_pref * a2.max()
        trace_t[q + 1] = a2[ic, jc, :]
        spectrum[q + 1] = np.abs(np.fft.fft(f[ic, jc, :])) ** 2
        trace_x[q + 1] = i_pref * dt * a2_t[:, jc]
        trace_y[q + 1] = i_pref * dt * a2_t[ic, :]

        if (q + 1) in store_lookup:
            snapshots[store_lookup[q + 1]] = _ifftn(F * lin_half_inv, axes=ax3)

        if progress and ((q + 1) % max(1, Nz // 10) == 0):
            print(f"  {100 * (q + 1) / Nz:5.1f}%   energy = {energy[q + 1]:.6f}")

    # undo the half step overshoot to land exactly on the output plane
    f_out = _ifftn(F * lin_half_inv, axes=ax3)

    output = {'field': f_out, 'snapshots': snapshots, 'energy': energy,
              'intensity_peak': intensity_peak, 'trace_t': trace_t,
              'spectrum': spectrum, 'trace_x': trace_x, 'trace_y': trace_y,
              'phi_nl_step': phi_nl_step}
    return output


# propagate a pulsed beam through a nonlinear medium
def propagate_nonlinear(
    beam: xr.DataArray,
    distance,
    material: str,
    Nz: int,
    index_in: float = 1.0,
    n2: float = None,
    store_z=None,
    diffraction: bool = True,
    dispersion: bool = True,
    kerr: bool = True,
    self_steepening: bool = True,
    diagnostics: bool = False,
    label: str = None,
    progress: bool = False,
):
    """
    Propagate a pulsed beam through a bulk medium with a split-step solver.

    Diffraction is a non-paraxial angular spectrum evaluated separately for
    every frequency, and dispersion enters through k(omega) from the material
    Sellmeier equation. The Kerr term is split: the part that is flat across
    the spectrum is an exact phase rotation applied analytically, so it
    preserves |E| to machine precision, and the frequency dependent remainder
    (index variation and self steepening) is applied spectrally to first order.
    The frame moves at the group velocity of the grid centre, so the pulse
    stays put in the implied time window.

    The Kerr term acts on |E(t)|^2, so the solver marches in the time domain
    internally and transforms back on return. That conversion uses the 'ortho'
    convention, matching fft_1d, so a beam built with it round trips exactly.

    Parameters
    ----------
    beam : xr.DataArray
        Complex E-field with dimensions 'x', 'y' and 'omega', where 'omega' is
        the *absolute* angular frequency in 'rad/s', not a baseband offset. On
        an absolute axis the beam is self describing: both k(omega) and the
        Kerr coefficient follow from it, so no carrier has to be supplied.
        Field units must be convertible to 'V/m': the Kerr term has no defined
        strength on a beam that only carries a shape, so the absolute scale is
        set when the beam is built, not here.

    distance : float or xr.DataArray
        Propagation length. A bare float is read as 'm', a DataArray is
        converted from its own units.

    material : str
        Material name, see laser_beam.materials.list_materials().

    Nz : int
        Number of propagation steps. This is a numerical parameter, not a
        physical one, and it is load bearing: the Kerr stage diverges when the
        nonlinear phase per step approaches a few radians. A warning is raised
        when it exceeds 0.5 rad.

    index_in : float, default=1.0
        Refractive index of the medium the *input field* is defined in, the
        same meaning as `n` in Int_to_Efield / Efield_to_Int. A beam built
        outside the sample is a vacuum field, which is the default; pass the
        material index to say the field is already the one inside it. Only the
        amplitude is converted, as sqrt(index_in / n_ref), which is what leaves
        the pulse energy unchanged. No interface is modelled, the Fresnel loss
        of ((n - 1)/(n + 1))^2 at an uncoated surface is the caller's business.

    n2 : float, default=None
        Nonlinear index in 'm^2/W', overriding the material table. Useful for
        materials with no tabulated value.

    store_z : None, int or array_like, default=None
        Which planes to keep the full field at. None keeps the endpoints, an int
        keeps every n-th step, an array is read as z positions in 'm'. Only
        relevant when diagnostics is True. Each stored plane costs
        nx*ny*nt*16 bytes.

    diffraction : bool, default=True
        Include transverse diffraction.

    dispersion : bool, default=True
        Include material dispersion. When False, k(omega) is linearized about
        the reference, so group delay survives and all higher orders vanish.

    kerr : bool, default=True
        Include the Kerr nonlinearity.

    self_steepening : bool, default=True
        Use the full omega dependence of the Kerr coefficient rather than
        freezing it at the reference frequency. With
        it the Kerr step reshapes the temporal envelope, by a relative amount of
        roughly the fractional bandwidth. Without it the Kerr step is a pure
        phase rotation leaving |E(t)| untouched, which is the textbook SPM
        limit and a useful check.

    diagnostics : bool, default=False
        Also return the z resolved diagnostics as an xr.Dataset: 'energy' and
        'intensity_peak' over 'z', the on-axis 'trace_t' and 'spectrum', the
        transverse fluence cuts 'trace_x' and 'trace_y', and the stored planes
        'field_z'. Everything but 'field_z' is recorded at every step and costs
        nothing worth counting.

    label : str, default=None
        Label for the returned beam. None keeps the input label.

    progress : bool, default=False
        Print progress during the run.

    Returns
    -------
    output : xr.DataArray, or tuple
        The field at the output plane, same dimensions and coordinates as the
        input. With diagnostics=True, a tuple of that beam and an xr.Dataset
        holding the z resolved quantities.

    Examples
    --------
    propagate_nonlinear(beam, distance=1e-3, material='fused_silica', Nz=500)

    beam_out, run = propagate_nonlinear(
        beam,
        distance=10e-3,
        material='fused_silica',
        Nz=1000,
        store_z=100,
        diagnostics=True,
    )
    """
    # --- validate dimensions ---
    for dim in ('x', 'y', 'omega'):
        if dim not in beam.dims:
            raise ValueError(
                f"Dimension '{dim}' is required, found {tuple(beam.dims)}. "
                f"This solver works on a pulsed beam (x, y, omega), with omega "
                f"the absolute angular frequency."
            )

    dims_in = beam.dims

    # a scalar attached with add_singleton_dim is a size-1 dimension rather
    # than a scalar coordinate, accept both and reduce to the scalar form
    beam_w = beam
    for dim in beam.dims:
        if dim in ('x', 'y', 'omega'):
            continue
        if beam.sizes[dim] != 1:
            raise ValueError(
                f"Unexpected dimension '{dim}' of size {beam.sizes[dim]}. "
                f"Only 'x', 'y', 'omega' and size-1 dimensions are supported."
            )
        beam_w = beam_w.squeeze(dim, drop=False)

    beam_w = beam_w.transpose('x', 'y', 'omega')

    # --- coordinates to SI ---
    def _coord_si(name, unit_si):
        coord = beam_w.coords[name]
        units = coord.attrs.get('units')
        if units is None:
            raise ValueError(f"Coordinate '{name}' has no 'units' attribute.")
        return rescale_by_units(coord.values, units, unit_si)

    x = _coord_si('x', 'm')
    y = _coord_si('y', 'm')
    dx = pixel_size_coord(x)
    dy = pixel_size_coord(y)
    nx, ny, nt = beam_w.sizes['x'], beam_w.sizes['y'], beam_w.sizes['omega']

    # --- propagation distance to SI ---
    if isinstance(distance, xr.DataArray):
        Z = float(rescale_by_units(distance.values,
                                   distance.attrs.get('units', 'm'), 'm'))
    else:
        Z = float(distance)
    if Z <= 0:
        raise ValueError(f"distance must be positive, got {Z} m")
    if int(Nz) < 1:
        raise ValueError(f"Nz must be >= 1, got {Nz}")
    Nz = int(Nz)
    dz = Z / Nz

    # --- frequency grid ---
    # an absolute frequency axis is self describing: k(omega) and the Kerr
    # coefficient both follow from it, so no carrier has to be supplied
    omega_axis = _coord_si('omega', 'rad/s')
    if np.any(omega_axis <= 0):
        raise ValueError(
            "The 'omega' coordinate reaches zero or negative values, it looks "
            "like a baseband axis. This solver needs the absolute angular "
            "frequency, add the carrier to the coordinate first."
        )
    d_omega = pixel_size_coord(omega_axis)
    dt = 2 * np.pi / (nt * d_omega)

    # native FFT order. the reference frequency is whatever lands on the DC bin,
    # it fixes the moving frame and the split of the Kerr term, nothing physical
    omega_abs = np.fft.ifftshift(omega_axis)
    omega_ref = float(omega_abs[0])
    omega_bb = omega_abs - omega_ref
    wavelength_ref = 2 * np.pi * c0 / omega_ref
    t = (np.arange(nt) - nt // 2) * dt

    # --- material properties at the reference frequency ---
    n_ref = float(refractive_index(wavelength_ref, material))
    k_ref = n_ref * omega_ref / c0
    vg = float(group_velocity(wavelength_ref, material))
    if n2 is None:
        n2 = nonlinear_index(material)
    if not kerr:
        n2 = 0.0

    # dispersion off linearizes k about the reference, keeping the group delay
    if dispersion:
        n_omega = refractive_index(2 * np.pi * c0 / omega_abs, material)
        k = n_omega * omega_abs / c0
    else:
        n_omega = np.full(nt, n_ref)
        k = k_ref + omega_bb / vg

    # --- field to the time domain, in native FFT order ---
    # the Kerr term is evaluated on |E(t)|^2, so the kernel marches in time.
    # 'ortho' matches fft_1d, so a beam built with it round trips exactly
    data = np.fft.ifftshift(np.asarray(beam_w.values, dtype=complex),
                            axes=(0, 1, 2))
    data = _ifft(data, axis=2, norm='ortho')

    # --- check the absolute scale ---
    # the beam has to arrive as a real E-field, a Kerr strength computed from
    # arbitrary units is meaningless
    units_field = beam_w.attrs.get('units', beam.attrs.get('units'))
    try:
        data = rescale_by_units(data, units_field, 'V/m')
    except Exception as exc:
        raise ValueError(
            f"Field units '{units_field}' are not convertible to 'V/m', so the "
            f"Kerr term has no defined strength. Set the absolute scale when "
            f"building the beam, ex. from its pulse energy, and say which "
            f"medium that field is defined in with index_in=."
        ) from exc

    # the field is given in some medium, vacuum unless told otherwise, and the
    # solver works with the field inside the material. n|E|^2 is the invariant,
    # so the amplitude converts as sqrt(n_in/n_ref) and the pulse energy is
    # carried across unchanged. no interface, no Fresnel loss
    if index_in != n_ref:
        data = data * np.sqrt(index_in / n_ref)

    # --- transverse wavenumbers, native FFT order ---
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dy)

    # --- which planes to keep ---
    store_idx = _resolve_store_indices(store_z, Nz, dz)

    # --- run ---
    core = _split_step_core(
        f=data, kx=kx, ky=ky, omega_bb=omega_bb, omega_abs=omega_abs, k=k,
        n_omega=n_omega, k_ref=k_ref, n_ref=n_ref, omega_ref=omega_ref, vg=vg,
        n2=n2, dz=dz, dt=dt, Nz=Nz, diffraction=diffraction,
        self_steepening=self_steepening, store_idx=store_idx, progress=progress,
    )

    # --- back to the frequency domain and centred order ---
    field_out = np.fft.fftshift(_fft(core['field'], axis=2, norm='ortho'),
                                axes=(0, 1, 2))

    # --- rebuild the beam, keeping the input coordinates and attributes ---
    beam_out = beam_w.copy(data=field_out)
    beam_out.attrs['units'] = 'V/m'
    if label is not None:
        beam_out.attrs['label'] = label

    # restore any size-1 dimensions squeezed on the way in, so the output has
    # the same shape as the input
    missing = [d for d in dims_in if d not in beam_out.dims]
    if missing:
        beam_out = beam_out.expand_dims(missing)
    beam_out = beam_out.transpose(*dims_in)

    if not diagnostics:
        return beam_out

    # --- diagnostics dataset ---
    # z carries every step, z_store only the saved planes. xarray allows one
    # length per dimension name, so the two samplings need two names
    z = np.arange(Nz + 1) * dz
    z_store = store_idx * dz

    # the stored planes come back in the same domain as the input beam
    snapshots = np.fft.fftshift(_fft(core['snapshots'], axis=3, norm='ortho'),
                                axes=(1, 2, 3))

    coord_z = xr.DataArray(z, dims='z', attrs={'units': 'm', 'long_name': 'z'})
    coord_zs = xr.DataArray(z_store, dims='z_store',
                            attrs={'units': 'm', 'long_name': 'z'})
    coord_t = xr.DataArray(t, dims='t', attrs={'units': 's', 'long_name': 't'})

    ds = xr.Dataset(
        {
            'energy': ('z', core['energy'],
                       {'units': '', 'long_name': 'Energy (normalized)'}),
            'intensity_peak': ('z', core['intensity_peak'],
                               {'units': 'W/m^2', 'long_name': 'Peak intensity'}),
            # the kernel works in native FFT order, the coordinates are centred
            'trace_t': (('z', 't'), np.fft.fftshift(core['trace_t'], axes=1),
                        {'units': 'V^2/m^2', 'long_name': 'On-axis power'}),
            'spectrum': (('z', 'omega'),
                         np.fft.fftshift(core['spectrum'], axes=1),
                         {'units': 'arb.u.', 'long_name': 'On-axis spectrum'}),
            'trace_x': (('z', 'x'), np.fft.fftshift(core['trace_x'], axes=1),
                        {'units': 'J/m^2', 'long_name': 'Fluence (x cut)'}),
            'trace_y': (('z', 'y'), np.fft.fftshift(core['trace_y'], axes=1),
                        {'units': 'J/m^2', 'long_name': 'Fluence (y cut)'}),
            'field_z': (('z_store', 'x', 'y', 'omega'), snapshots,
                        {'units': 'V/m', 'long_name': 'E-Field'}),
        },
        coords={
            'z': coord_z, 'z_store': coord_zs, 't': coord_t,
            'x': beam_w.coords['x'], 'y': beam_w.coords['y'],
            'omega': beam_w.coords['omega'],
        },
        attrs={
            'material': material,
            'n2': float(n2),
            'n_ref': n_ref,
            'index_in': float(index_in),
            'wavelength_ref': wavelength_ref,
            'omega_ref': omega_ref,
            'group_velocity': vg,
            'distance': Z,
            'Nz': Nz,
            'dz': dz,
            'phi_nl_step': core['phi_nl_step'],
            'energy_ratio': float(core['energy'][-1]),
            'diffraction': int(diffraction),
            'dispersion': int(dispersion),
            'kerr': int(kerr),
            'self_steepening': int(self_steepening),
        },
    )

    return beam_out, ds