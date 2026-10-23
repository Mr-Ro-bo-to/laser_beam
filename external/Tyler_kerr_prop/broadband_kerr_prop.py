"""
Python translation of the MATLAB broadband Kerr propagation code in this folder.

Translated from:
    broadband_kerr_prop_script.m   -> simulate() and plot_results()
    n_ellipse.m                    -> n_ellipse()
    k_build_1wave.m                -> k_build_1wave()
    find_vg.m                      -> find_vg()
    nonlinear_prop.m               -> nonlinear_prop()

Split-step solver for a broadband pulse E(x, y, t) propagating along z through a
bulk medium, including diffraction (non-paraxial angular spectrum, evaluated per
frequency), full material dispersion, and the Kerr nonlinearity.

All dimensions in units of m. Arrays are kept in native (unshifted) FFT order
internally, exactly as in the MATLAB original, and are only fftshift-ed for
plotting.

Deviations from the MATLAB original
-----------------------------------
The nested `for n=1:N, for m=1:N` loops around the 1D/2D transforms are replaced
by vectorized `fftn`/`ifftn` over all three axes. This is the same transform.

The four Runge-Kutta stages are summed in x, y, T space and transformed once,
rather than transformed separately and then summed. The FFT is linear and the
coefficient is common to all four stages, so the result is identical to floating
point rounding, and it removes three of the four transforms per step.

The linear propagator `exp(1i*dz*(phasemesh - omega/vg))` is constant in z, so it
is precomputed once instead of being rebuilt every step.

Transforms go through `scipy.fft` where available, which is roughly twice as fast
as `numpy.fft` on grids this size, with a fall back to `numpy.fft`.

`nonlinear_prop` returns a dict rather than a 6-tuple, so every key is always
defined (the MATLAB version leaves `tau_rec` undefined for fused silica and air,
where it assigns `tau_tec` instead).

The unused `kerr_coef` variable, the live progress plot, and the `getframe`
movie capture are not carried over.

Known quirks kept for faithfulness
----------------------------------
`c = 3e8` rather than the exact speed of light, as in the original.

`on_off_material=0` selects material 10 (YAG), not vacuum (material 0). This
looks like a slip in the original but is reproduced here.

The RK4 stages evaluate `n2*|f|^2*f` and the coefficient `1i*omega*n*eps0/2` is
applied only afterwards, so the intermediate stages are not stepped along the
true derivative. Reproduced as written.

The split-step takes a leading half linear step but no trailing one, so the
output sits half a step beyond Z. Reproduced as written.

The spectral-evolution plots keep the original y limits of
`lambda_carrier +/- (-500, +3000) nm`, which is much wider than the simulated
band.
"""

import warnings

import numpy as np

# scipy's pocketfft wrapper is about twice as fast as numpy's on the small
# transforms used here, fall back to numpy if scipy is unavailable
try:
    from scipy.fft import fftn as _fftn, ifftn as _ifftn, ifft2 as _ifft2, ifft as _ifft
except ImportError:
    from numpy.fft import fftn as _fftn, ifftn as _ifftn, ifft2 as _ifft2, ifft as _ifft


# --- physical constants (values as used by the original script) ---
C_LIGHT = 3e8           # m/s
MU_0 = 12.566e-7        # H/m
EPS_0 = 8.854e-12       # F/m
ETA_0 = np.sqrt(MU_0 / EPS_0)


# index of the centre element, replicating MATLAB's round(n/2)
def mat_center_index(n: int) -> int:
    """
    Zero-based index matching MATLAB's `round(n/2)` on a 1-based array.

    MATLAB rounds halves away from zero, numpy's round() rounds to even, so the
    two disagree for odd n. This reproduces the MATLAB choice.

    Parameters
    ----------
    n : int
        Length of the array.

    Returns
    -------
    output : int
        Zero-based centre index.

    Examples
    --------
    mat_center_index(n=32)

    output = mat_center_index(
        n=256,
    )
    """
    output = int(np.floor(n / 2 + 0.5)) - 1
    return output


# principal refractive indices from Sellmeier equations
def n_ellipse(material: int, wavelength: np.ndarray) -> tuple:
    """
    Principal indices of refraction of the index ellipsoid for a range of materials.

    Sellmeier equations are evaluated in microns internally, the wavelength is
    given in metres on input.

    Parameters
    ----------
    material : int
        Material selector. 0 vacuum, 1 air, 2 KNbO3, 3 BBO, 4 LBO, 5 LBO in the
        XY plane, 6 BiBO, 7 MgO:LiNbO3, 8 LiNbO3, 9 DKDP, 10 YAG, 11 fused silica.

    wavelength : np.ndarray
        Wavelength in 'm'.

    Returns
    -------
    output : tuple of np.ndarray
        The three principal indices (nx, ny, nz), each the shape of wavelength.

    Examples
    --------
    n_ellipse(material=11, wavelength=830e-9)

    nx, ny, nz = n_ellipse(
        material=11,
        wavelength=np.linspace(600e-9, 1200e-9, 128),
    )
    """
    # work in microns, as the Sellmeier coefficients are tabulated
    lam = np.asarray(wavelength, dtype=float) * 1e6
    lam2 = lam ** 2

    # vacuum
    if material == 0:
        nx = np.ones_like(lam)
        ny = np.ones_like(lam)
        nz = np.ones_like(lam)

    # air
    elif material == 1:
        n = 1 + 0.05792105 / (238.0185 - lam2) + 0.00167917 / (57.362 - lam2)
        nx, ny, nz = n, n.copy(), n.copy()

    # KNbO3
    elif material == 2:
        nx = np.sqrt(4.4208 + 0.10044 / (lam2 - 0.054084) - 0.019592 * lam2)
        ny = np.sqrt(4.8355 + 0.12839 / (lam2 - 0.056342) - 0.025379 * lam2)
        nz = np.sqrt(4.9873 + 0.15149 / (lam2 - 0.064143) - 0.028775 * lam2)

    # BBO
    elif material == 3:
        nx = np.sqrt(2.7359 + 0.01878 / (lam2 - 0.01822) - 0.01354 * lam2)
        ny = nx.copy()
        nz = np.sqrt(2.3753 + 0.01224 / (lam2 - 0.01667) - 0.01516 * lam2)

    # LBO
    elif material == 4:
        nx = np.sqrt(2.4542 + 0.0113 / (lam2 - 0.0114) - 0.0139 * lam2)
        ny = np.sqrt(2.539 + 0.0128 / (lam2 - 0.0119) - 0.0185 * lam2)
        nz = np.sqrt(2.5865 + 0.0131 / (lam2 - 0.0122) - 0.0186 * lam2)

    # LBO, XY plane only (axes permuted, theta measured from the actual x axis,
    # phi must be zero). the original also carries two commented-out alternative
    # coefficient sets, only the active one is translated here
    elif material == 5:
        nz = np.sqrt(2.4542 + 0.01125 / (lam2 - 0.011350) - 0.01388 * lam2)
        nx = np.sqrt(2.5390 + 0.01277 / (lam2 - 0.01189) - 0.01848 * lam2)
        ny = np.sqrt(2.5865 + 0.01310 / (lam2 - 0.01223) - 0.01861 * lam2)

    # BiBO
    elif material == 6:
        nx = np.sqrt(3.07317 + 0.03292 / (lam2 - 0.03011) - 0.01257 * lam2)
        ny = np.sqrt(3.16383 + 0.04007 / (lam2 - 0.02545) - 0.01535 * lam2)
        nz = np.sqrt(3.64825 + 0.05458 / (lam2 - 0.02952) - 0.02019 * lam2)

    # MgO:LiNbO3 (the original flags these coefficients as uncertain)
    elif material == 7:
        nx = np.sqrt(5.653 + 0.1185 / (lam2 - 0.2091)
                     + 89.61 / (lam2 - 10.85 ** 2) - 1.97e-2 * lam2)
        ny = nx.copy()
        nz = np.sqrt(5.756 + 0.0983 / (lam2 - 0.2020)
                     + 189.32 / (lam2 - 12.52 ** 2) - 1.32e-2 * lam2)

    # LiNbO3
    elif material == 8:
        nx = np.sqrt(4.9048 + 0.11768 / (lam2 - 0.04750) - 2.7169e-2 * lam2)
        ny = nx.copy()
        nz = np.sqrt(4.582 + 0.099169 / (lam2 - 0.04443) - 2.1950e-2 * lam2)

    # DKDP
    elif material == 9:
        nx = np.sqrt(2.240921 + 0.009676393 / (lam2 - 0.015620153)
                     + 2.2469564 * lam2 / (lam2 - 126.920659))
        ny = nx.copy()
        nz = np.sqrt(2.126019 + 0.008578409 / (lam2 - 0.011991324)
                     + 0.7844043 * lam2 / (lam2 - 123.403407))

    # YAG
    elif material == 10:
        n = np.sqrt(1 + 2.282 * lam2 / (lam2 - 0.01185)
                    + 3.27644 * lam2 / (lam2 - 282.734))
        nx, ny, nz = n, n.copy(), n.copy()

    # fused silica
    elif material == 11:
        n = np.sqrt(1
                    + 0.6961663 * lam2 / (lam2 - 0.0684043 ** 2)
                    + 0.4079426 * lam2 / (lam2 - 0.1162414 ** 2)
                    + 0.8974794 * lam2 / (lam2 - 9.896161 ** 2))
        nx, ny, nz = n, n.copy(), n.copy()

    else:
        raise ValueError(f"Unknown material '{material}', options=[0..11]")

    output = (nx, ny, nz)
    return output


# refractive index and wavevector along a propagation direction
def k_build_1wave(theta: float, phi: float, material: int,
                  omega: np.ndarray, f_or_s: int = 1) -> tuple:
    """
    Solve the index ellipsoid for the index and wavevector along a direction.

    Takes the full angular frequency vector and returns the fast or slow index
    for each frequency, together with the corresponding wavenumber. For an
    isotropic material both branches collapse onto the same value.

    Parameters
    ----------
    theta : float
        Polar angle of propagation in 'deg'. Not a vector.

    phi : float
        Azimuthal angle of propagation in 'deg'.

    material : int
        Material selector, see n_ellipse.

    omega : np.ndarray
        Absolute angular frequency in 'rad/s'.

    f_or_s : int, default=1
        Index branch. 0 selects the fast index, 1 the slow index.

    Returns
    -------
    output : tuple
        (n, k) with the refractive index and the wavenumber in 'rad/m', each the
        shape of omega.

    Examples
    --------
    k_build_1wave(theta=0, phi=0, material=11, omega=2.27e15)

    n, k = k_build_1wave(
        theta=0,
        phi=0,
        material=11,
        omega=np.linspace(1.5e15, 3.0e15, 256),
        f_or_s=1,
    )
    """
    # angles arrive in degrees
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)

    omega = np.asarray(omega, dtype=float)
    lam = 2 * np.pi * C_LIGHT / omega

    # principal indices of the crystal frame
    nx, ny, nz = n_ellipse(material, lam)

    # unit vector along kz expressed in the crystal basis
    s = np.array([np.sin(theta) * np.cos(phi),
                  np.sin(theta) * np.sin(phi),
                  np.cos(theta)])

    # quadratic in 1/n^2 from the index ellipsoid
    B = (s[0] ** 2 * (1 / ny ** 2 + 1 / nz ** 2)
         + s[1] ** 2 * (1 / nx ** 2 + 1 / nz ** 2)
         + s[2] ** 2 * (1 / ny ** 2 + 1 / nx ** 2))
    C = (s[0] ** 2 / (ny ** 2 * nz ** 2)
         + s[1] ** 2 / (nx ** 2 * nz ** 2)
         + s[2] ** 2 / (ny ** 2 * nx ** 2))

    # solve in complex to tolerate the tiny negative discriminant of the
    # isotropic case, then take the real part as the original does
    disc = np.sqrt((B ** 2 - 4 * C).astype(complex))
    n_fast = np.sqrt(2 / (B + disc))
    n_slow = np.sqrt(2 / (B - disc))

    # select branch
    if f_or_s == 0:
        n = np.real(n_fast)
    elif f_or_s == 1:
        n = np.real(n_slow)
    else:
        raise ValueError(f"Invalid f_or_s '{f_or_s}', options=[0, 1]")

    k = 2 * np.pi * n / lam

    output = (n, k)
    return output


# group velocity at the carrier wavelength
def find_vg(lambda_center: float, theta: float, phi: float,
            material: int, f_or_s: int = 0) -> float:
    """
    Group velocity at the carrier wavelength from a finite-difference dn/dlambda.

    The index is sampled on a +/-5% wavelength grid around the carrier in steps
    of 0.1%, and vg = c / (n - lambda * dn/dlambda) is evaluated at the centre.

    Parameters
    ----------
    lambda_center : float
        Carrier wavelength in 'm'.

    theta : float
        Polar angle of propagation in 'deg'.

    phi : float
        Azimuthal angle of propagation in 'deg'.

    material : int
        Material selector, see n_ellipse.

    f_or_s : int, default=0
        Index branch. 0 selects the fast index, 1 the slow index.

    Returns
    -------
    output : float
        Group velocity in 'm/s'.

    Examples
    --------
    find_vg(lambda_center=830e-9, theta=0, phi=0, material=11)

    output = find_vg(
        lambda_center=830e-9,
        theta=0,
        phi=0,
        material=11,
        f_or_s=0,
    )
    """
    # angles arrive in degrees
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)

    # wavelength grid spanning +/-5% of the carrier in 0.1% steps
    lam = (0.95 + 0.001 * np.arange(101)) * lambda_center

    # principal indices of the crystal frame
    nx, ny, nz = n_ellipse(material, lam)

    # unit vector along kz expressed in the crystal basis
    s = np.array([np.sin(theta) * np.cos(phi),
                  np.sin(theta) * np.sin(phi),
                  np.cos(theta)])

    # quadratic in 1/n^2 from the index ellipsoid
    B = (s[0] ** 2 * (1 / ny ** 2 + 1 / nz ** 2)
         + s[1] ** 2 * (1 / nx ** 2 + 1 / nz ** 2)
         + s[2] ** 2 * (1 / ny ** 2 + 1 / nx ** 2))
    C = (s[0] ** 2 / (ny ** 2 * nz ** 2)
         + s[1] ** 2 / (nx ** 2 * nz ** 2)
         + s[2] ** 2 / (ny ** 2 * nx ** 2))

    disc = np.sqrt((B ** 2 - 4 * C).astype(complex))
    n_fast = np.sqrt(2 / (B + disc))
    n_slow = np.sqrt(2 / (B - disc))

    # select branch
    if f_or_s == 0:
        n = np.real(n_fast)
    elif f_or_s == 1:
        n = np.real(n_slow)
    else:
        raise ValueError(f"Invalid f_or_s '{f_or_s}', options=[0, 1]")

    # forward difference of n with respect to lambda, last point copies the previous
    dndl = np.empty_like(n)
    dndl[:-1] = np.diff(n) / np.diff(lam)
    dndl[-1] = dndl[-2]

    # evaluate at the grid point closest to the carrier
    idx = int(np.argmin(np.abs(lam - lambda_center)))

    output = C_LIGHT / (n[idx] - lambda_center * dndl[idx])
    return output


# nonlinear and plasma properties of common materials
def nonlinear_prop(material: int) -> dict:
    """
    Table of nonlinear properties for common materials.

    The plasma entries (neutral density, collision and recombination times,
    inverse Bremsstrahlung cross section, bandgap) are carried for future use,
    only n2 is consumed by the propagation.

    Parameters
    ----------
    material : int
        Material selector. 0 dispersionless test, 1 air, 10 YAG, 11 fused silica.

    Returns
    -------
    output : dict
        Keys 'n2' in 'm^2/W', 'rho_nt' in 'm^-3', 'tau_col' in 's', 'sigma' in
        'm^2', 'tau_rec' in 's', 'Ug' in 'J'.

    Examples
    --------
    nonlinear_prop(material=11)

    output = nonlinear_prop(
        material=10,
    )
    """
    # defaults, so every key is always present
    output = {'n2': 0.0, 'rho_nt': 0.0, 'tau_col': 0.0,
              'sigma': 0.0, 'tau_rec': 0.0, 'Ug': 0.0}

    # YAG, Galinis PRA 92 033857 2015
    if material == 10:
        output['n2'] = 6.5e-20
        output['rho_nt'] = 2.1e22 * 100 ** 3
        output['tau_col'] = 0.1e-15
        output['sigma'] = 5.6e-22
        output['tau_rec'] = 1e-12
        output['Ug'] = 6.5 * 1.69e-19

    # fused silica
    elif material == 11:
        output['n2'] = 3e-20

    # dispersionless test case
    elif material == 0:
        output['n2'] = 0.0

    # air
    elif material == 1:
        output['n2'] = 3.6e-23

    else:
        raise ValueError(f"No nonlinear properties for material '{material}'")

    return output


# split-step propagation of a broadband pulse with diffraction, dispersion and Kerr
def simulate(
    w0x: float = 10e-3,
    w0y: float = None,
    lambda_carrier: float = 830e-9,
    Tfwhm: float = 12e-15,
    Eo: float = 30e-3,
    Z: float = 0.01,
    material: int = 11,
    Nt: int = 2 ** 8,
    N: int = 2 ** 5,
    Nz: int = 1000,
    on_off_diff: int = 1,
    on_off_material: int = 1,
    on_off_kerr: int = 1,
    print_every: int = 100,
) -> dict:
    """
    Propagate a broadband pulse through a bulk medium with a split-step solver.

    Diffraction is treated as a non-paraxial angular spectrum evaluated
    separately for every frequency, dispersion enters through k(omega) from the
    material Sellmeier equations, and the Kerr term is stepped with a fourth
    order Runge-Kutta. The frame moves at the group velocity of the carrier.

    Parameters
    ----------
    w0x : float, default=10e-3
        Initial beam x radius in 'm'.

    w0y : float, default=None
        Initial beam y radius in 'm'. None uses w0x.

    lambda_carrier : float, default=830e-9
        Carrier wavelength defining the moving frame, in 'm'.

    Tfwhm : float, default=12e-15
        Temporal intensity FWHM in 's'.

    Eo : float, default=30e-3
        Initial pulse energy in 'J'.

    Z : float, default=0.01
        Propagation distance in 'm'.

    material : int, default=11
        Material selector, see n_ellipse. Only isotropic materials are meaningful
        here, as the propagation direction is fixed to theta = phi = 0.

    Nt : int, default=256
        Number of frequency components. A power of two is efficient for the FFT.

    N : int, default=32
        Number of points in x and in y.

    Nz : int, default=1000
        Number of propagation steps.

    on_off_diff : int, default=1
        Diffraction. 0 drops the transverse k dependence from the propagator.

    on_off_material : int, default=1
        Material dispersion. 0 overrides the material selector with 10.

    on_off_kerr : int, default=1
        Kerr nonlinearity. 0 sets n2 to zero.

    print_every : int, default=100
        Progress is reported every this many steps. 0 silences it.

    Returns
    -------
    output : dict
        Grids ('x', 'y', 'X', 'Y', 'T', 'omega', 'wavelength', 'z'), fields
        ('f_initial', 'f_final') of shape (N, N, Nt) in native FFT order along
        the time axis, and diagnostics along z ('fplot', 'Fplot',
        'p_track_GWcm2', 'e_conserved'), plus scalars ('n0', 'k0', 'vg', 'n2',
        'Pcr', 'Pin', 'zr', 'zc', 'init_intensity_GWcm2', 'idx_peak_t').

    Examples
    --------
    simulate()

    output = simulate(
        material=11,
        Z=0.01,
        Nz=200,
        on_off_kerr=1,
    )
    """
    # square beam by default
    if w0y is None:
        w0y = w0x

    # the original maps "no material" onto YAG rather than vacuum, kept as is
    if on_off_material == 0:
        material = 10

    # derived pulse parameters
    To = Tfwhm / 1.665
    Tmax = To * 70
    omega_carrier = 2 * np.pi * C_LIGHT / lambda_carrier

    # time grid and matching FFT-ordered baseband angular frequency
    dT = (2 * Tmax) / Nt
    T = (np.arange(-Nt // 2, Nt // 2)) * dT
    omega = (np.pi / Tmax) * np.concatenate([np.arange(0, Nt // 2),
                                             np.arange(-Nt // 2, 0)])

    # propagation grid
    z = np.linspace(0, Z, Nz)
    dz = z[1] - z[0]

    # transverse grids spanning three beam radii either side
    x = np.linspace(-3 * w0x, 3 * w0x, N)
    y = np.linspace(-3 * w0y, 3 * w0y, N)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dA = dx * dy
    X, Y = np.meshgrid(x, y)

    # FFT-ordered transverse wavenumbers
    kx = np.fft.fftfreq(N, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(N, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)

    # wavevectors across the spectrum and at the carrier
    wavelength = 2 * np.pi * C_LIGHT / (omega + omega_carrier)
    ind, k = k_build_1wave(0, 0, material, omega + omega_carrier, f_or_s=1)
    ind_0, k0 = k_build_1wave(0, 0, material, omega_carrier, f_or_s=1)
    ind_0 = float(ind_0)
    k0 = float(k0)

    # group velocity of the moving frame
    vg = find_vg(lambda_carrier, 0, 0, material, f_or_s=0)

    # nonlinear index and self-focusing reference numbers
    n2 = nonlinear_prop(material)['n2']
    Pcr = 3.77 * np.pi * ind_0 / (2 * k0 ** 2 * n2) if n2 != 0 else np.inf
    Pin = 0.94 * Eo / Tfwhm
    zr = k0 * w0x ** 2 / 2
    with np.errstate(invalid='ignore'):
        zc = 0.367 * zr / np.sqrt((np.sqrt(Pin / Pcr) - 0.852) ** 2 - 0.0219)
    if on_off_kerr == 0:
        n2 = 0.0

    # temporal and spatial profiles, normalized into energy distributions
    ftemp = np.exp(-0.5 * T ** 2 / To ** 2)
    prof_init = np.exp(-((X ** 2 + Y ** 2) / w0x ** 2))
    Edist_s = np.abs(prof_init) ** 2 / np.sum(np.abs(prof_init) ** 2) * Eo
    Edist_t = np.abs(ftemp) ** 2 / np.sum(np.abs(ftemp) ** 2)

    # build the field so that the peak intensity matches the pulse energy
    amp = np.sqrt(2 * ETA_0 / ind_0 / dA * Edist_s * np.max(Edist_t) / dT)
    f = (amp[:, :, None] * ftemp[None, None, :]).astype(complex)
    f_initial = f.copy()
    init_intensity_GWcm2 = np.max(EPS_0 * C_LIGHT * ind_0 / 2
                                  * np.abs(f_initial) ** 2) / 1e9 / 100 ** 2

    # total pulse integral, used to detect numerical loss
    e_init = np.sum(np.abs(f) ** 2)

    # spectral phase accounting for diffraction at every frequency
    if on_off_diff == 1:
        kz = np.sqrt((k[None, None, :] ** 2
                      - KX[:, :, None] ** 2
                      - KY[:, :, None] ** 2).astype(complex))
        phasemesh = kz - k0
    else:
        phasemesh = np.broadcast_to((k - k0)[None, None, :], (N, N, Nt)).copy()

    # linear propagator is constant in z, so build it once for the half and full step
    lin_phase = phasemesh - omega[None, None, :] / vg
    lin_half = np.exp(0.5j * dz * lin_phase)
    lin_full = np.exp(1j * dz * lin_phase)

    # coefficient turning the Kerr term into a spectral source, the factor
    # (1 + omega/omega_carrier) is the self-steepening correction
    NL_K_coeff = (1j * omega_carrier * ind * EPS_0 / 2
                  * (1 + omega / omega_carrier))[None, None, :]

    # nonlinear phase acquired per step. the splitting is only accurate while
    # this stays well below 1 rad, and because the RK4 stages truncate what
    # should be a phase rotation, the loop diverges outright above a few rad
    phi_nl_step = (dz * np.max(np.abs(NL_K_coeff)) * n2
                   * np.max(np.abs(f) ** 2))
    if phi_nl_step > 0.5:
        warnings.warn(
            f"Nonlinear phase per step is {phi_nl_step:.3g} rad "
            f"(dz = {dz:.3g} m). The RK4 Kerr step is unstable here, increase "
            f"Nz to at least {int(np.ceil(Nz * phi_nl_step / 0.5))}.",
            RuntimeWarning,
        )

    # fold the constant RK weight into the coefficient, it never changes
    NL_rk_coeff = dz / 6 * NL_K_coeff

    # leading half step of linear dispersion and diffraction
    F = _fftn(f, axes=(0, 1, 2))
    F *= lin_half
    f = _ifftn(F, axes=(0, 1, 2))

    # diagnostic storage
    fplot = np.zeros((Nz, Nt))
    Fplot = np.zeros((Nz, Nt))
    p_track_GWcm2 = np.zeros(Nz)
    e_conserved = np.zeros(Nz)

    # centre pixel used for the on-axis traces
    ic = mat_center_index(N)

    # main propagation loop
    for q in range(Nz):
        # Kerr term in x, y, T space, stepped with fourth order Runge-Kutta.
        # Couairon and Galinis agree the Kerr term reduces to
        # 1i * omega_carrier * n0 * n2 * epsilon / 2 * |E|^2 E
        NL_K1 = n2 * np.abs(f) ** 2 * f
        g = f + 0.5 * dz * NL_K1
        NL_K2 = n2 * np.abs(g) ** 2 * g
        g = f + 0.5 * dz * NL_K2
        NL_K3 = n2 * np.abs(g) ** 2 * g
        g = f + dz * NL_K3
        NL_K4 = n2 * np.abs(g) ** 2 * g

        # combine the stages while still in x, y, T space, then transform once.
        # the FFT is linear and the coefficient is common to all four stages, so
        # this is identical to the four separate transforms the original takes
        NL_K1 += 2 * NL_K2
        NL_K1 += 2 * NL_K3
        NL_K1 += NL_K4
        F += NL_rk_coeff * _fftn(NL_K1, axes=(0, 1, 2))

        # full linear step, then back to x, y space
        F *= lin_full
        Ftemp = _ifft2(F, axes=(0, 1))

        # back to x, y, T space
        f = _ifft(Ftemp, axis=2)

        # diagnostics
        e_conserved[q] = np.sum(np.abs(f) ** 2) / e_init
        fplot[q, :] = np.abs(f[ic, ic, :]) ** 2
        Fplot[q, :] = np.abs(np.fft.fftshift(Ftemp[ic, ic, :])) ** 2
        p_track_GWcm2[q] = (EPS_0 * C_LIGHT * ind_0 / 2
                            * np.max(np.abs(f) ** 2)) * 1e-9 / 100 ** 2

        # progress
        if print_every and ((q + 1) % print_every == 0 or q == Nz - 1):
            print(f"  {100 * (q + 1) / Nz:5.1f}%   "
                  f"energy = {e_conserved[q]:.6f}   "
                  f"peak = {p_track_GWcm2[q]:.4g} GW/cm^2")

    # time slice carrying the global intensity maximum
    idx_peak_t = int(np.argmax(np.max(np.abs(f) ** 2, axis=(0, 1))))

    output = {
        'x': x, 'y': y, 'X': X, 'Y': Y, 'T': T, 'z': z,
        'omega': omega, 'omega_carrier': omega_carrier, 'wavelength': wavelength,
        'f_initial': f_initial, 'f_final': f,
        'fplot': fplot, 'Fplot': Fplot,
        'p_track_GWcm2': p_track_GWcm2, 'e_conserved': e_conserved,
        'n0': ind_0, 'k0': k0, 'vg': vg, 'n2': n2,
        'Pcr': Pcr, 'Pin': Pin, 'zr': zr, 'zc': zc,
        'init_intensity_GWcm2': init_intensity_GWcm2,
        'phi_nl_step': phi_nl_step,
        'idx_peak_t': idx_peak_t,
        'lambda_carrier': lambda_carrier, 'Z': Z, 'N': N, 'Nt': Nt,
    }
    return output


# output diagnostics of a completed run
def plot_results(result: dict) -> None:
    """
    Reproduce the diagnostic figures of the original script.

    Draws the initial and final on-axis temporal and spectral profiles, the peak
    intensity along z, the input and output near-field profiles, and the
    temporal and spectral evolution maps.

    Parameters
    ----------
    result : dict
        Output of simulate().

    Returns
    -------
    output : None
        The figures are drawn, nothing is returned.

    Examples
    --------
    plot_results(result=simulate())

    plot_results(
        result=simulate(Nz=200),
    )
    """
    import matplotlib.pyplot as plt

    # unpack
    T = result['T']
    z = result['z']
    X, Y = result['X'], result['Y']
    f_i, f_f = result['f_initial'], result['f_final']
    N, Nt = result['N'], result['Nt']
    lam_nm = np.fft.fftshift(result['wavelength']) * 1e9
    lam_c_nm = result['lambda_carrier'] * 1e9
    ic = mat_center_index(N)
    it = mat_center_index(Nt)
    idx_peak_t = result['idx_peak_t']

    # on-axis traces, normalized to their own peak
    trace_i = np.abs(f_i[ic, ic, :]) ** 2
    trace_f = np.abs(f_f[ic, ic, :]) ** 2
    spec_i = np.fft.fftshift(np.abs(np.fft.fft(f_i[ic, ic, :])) ** 2)
    spec_f = np.fft.fftshift(np.abs(np.fft.fft(f_f[ic, ic, :])) ** 2)

    # initial pulse and spectrum
    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    ax[0].plot(T * 1e12, trace_i / trace_i.max())
    ax[0].set_xlabel('T (ps)')
    ax[0].set_ylabel('Power')
    ax[0].set_title('Initial pulse')
    ax[1].plot(lam_nm, spec_i / spec_i.max())
    ax[1].set_xlabel(r'$\lambda$ (nm)')
    ax[1].set_ylabel('Power')
    fig.tight_layout()

    # initial against final, in time and in wavelength
    fig, ax = plt.subplots(2, 1, figsize=(7, 6))
    ax[0].plot(T * 1e12, trace_i / trace_i.max(), label='Initial')
    ax[0].plot(T * 1e12, trace_f / trace_f.max(), label='Final')
    ax[0].set_xlabel('T (ps)')
    ax[0].set_ylabel('Power')
    ax[0].legend()
    ax[1].plot(lam_nm, spec_i / spec_i.max(), label='Initial')
    ax[1].plot(lam_nm, spec_f / spec_f.max(), label='Final')
    ax[1].set_xlabel(r'$\lambda$ (nm)')
    ax[1].set_ylabel('Power')
    ax[1].legend()
    fig.tight_layout()

    # peak intensity along the propagation
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(z, result['p_track_GWcm2'])
    ax.set_title('Peak intensity')
    ax.set_xlabel('z (m)')
    ax.set_ylabel(r'Peak intensity (GW/cm$^2$)')
    fig.tight_layout()

    # near-field profiles, input at the pulse centre and output at the pulse peak
    prof_i = np.abs(f_i[:, :, it]) ** 2
    prof_f = np.abs(f_f[:, :, idx_peak_t]) ** 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    im0 = ax[0].pcolormesh(X * 1e3, Y * 1e3, prof_i / prof_i.max(), shading='auto')
    ax[0].set_title('Initial profile')
    ax[0].set_xlabel('X (mm)')
    ax[0].set_ylabel('Y (mm)')
    fig.colorbar(im0, ax=ax[0])
    im1 = ax[1].pcolormesh(X * 1e3, Y * 1e3, prof_f / prof_f.max(), shading='auto')
    ax[1].set_title(f"Output profile at pulse peak after {result['Z']} m")
    ax[1].set_xlabel('X (mm)')
    ax[1].set_ylabel('Y (mm)')
    fig.colorbar(im1, ax=ax[1])
    fig.tight_layout()

    # temporal evolution along z
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.pcolormesh(z, T, result['fplot'].T, shading='auto')
    ax.set_title('Temporal evolution')
    ax.set_xlabel('z (m)')
    ax.set_ylabel('T (s)')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    # spectral evolution along z, log and linear. the y limits are the original
    # ones and are much wider than the simulated band
    for scale in ['log', 'linear']:
        data = result['Fplot'].T
        if scale == 'log':
            with np.errstate(divide='ignore'):
                data = np.log10(data)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        im = ax.pcolormesh(z, lam_nm, data, shading='auto')
        title = 'Spectral evolution'
        ax.set_title(f'{title} ($\\log_{{10}}$ scale)' if scale == 'log'
                     else f'{title} (linear scale)')
        ax.set_xlabel('z (m)')
        ax.set_ylabel(r'$\lambda$ (nm)')
        ax.set_ylim(lam_c_nm - 500, lam_c_nm + 3000)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()

    plt.show()

    output = None
    return output


# test and debugg
if __name__ == "__main__":
    import time

    tic = time.perf_counter()

    # beam parameters, as in the original script
    result = simulate(
        w0x=10e-3,              # initial beam x radius
        lambda_carrier=830e-9,  # wavelength for frame of pulse
        Tfwhm=12e-15,           # temporal duration
        Eo=30e-3,               # initial pulse energy
        Z=0.01,                 # distance to travel
        material=11,            # choose material (for now only use isotropic)
        Nt=2 ** 8,              # number of frequency components
        N=2 ** 5,               # number of points in x and y
        Nz=1000,                # number of points in z
        on_off_diff=1,          # diffraction
        on_off_material=1,      # use given material or propagate in vacuum
        on_off_kerr=1,          # Kerr nonlinearity
    )

    # reference numbers
    print(f"\nn0                   = {result['n0']:.6f}")
    print(f"k0                   = {result['k0']:.6g} rad/m")
    print(f"vg                   = {result['vg']:.6g} m/s")
    print(f"critical power       = {result['Pcr']:.4g} W")
    print(f"input peak power     = {result['Pin']:.4g} W")
    print(f"Rayleigh range       = {result['zr']:.4g} m")
    print(f"collapse distance zc = {result['zc']:.4g} m")
    print(f"initial intensity    = {result['init_intensity_GWcm2']:.4g} GW/cm^2")
    print(f"final energy ratio   = {result['e_conserved'][-1]:.6f}")
    print(f"\nelapsed: {time.perf_counter() - tic:.1f} s")

    plot_results(result)