# check the Sellmeier table and the derived dispersion quantities against
# published reference values (refractiveindex.info unless noted).
# run as a script, every check prints its computed value against a reference.

import numpy as np

import laser_beam as lb
from laser_beam.constants import c0, eps_0, mu_0, eta_0


# report one check, a zero target uses an absolute tolerance
def check(label, got, want, tol, unit=''):
    err = abs(got - want) if want == 0 else abs(got - want) / abs(want)
    ok = err <= tol
    print(f"  {label:32s} {got:12.6g} {want:12.6g} {unit:8s} "
          f"{'OK' if ok else 'FAIL'}")
    return ok


results = []

# --- constants ---
print("\n=== constants ===")
results.append(check('c0', c0, 299792458.0, 0, 'm/s'))
results.append(check('eps_0', eps_0, 8.8541878128e-12, 1e-8, 'F/m'))
results.append(check('eta_0', eta_0, 376.730313668, 1e-8, 'ohm'))
results.append(check('mu_0 = 1/(eps_0 c0^2)', mu_0, 1 / (eps_0 * c0 ** 2), 1e-12))

# --- refractive index ---
print("\n=== refractive index ===")
results.append(check('fused_silica n(800nm)',
                     float(lb.refractive_index(800e-9, 'fused_silica')),
                     1.45332, 2e-5))
results.append(check('fused_silica n(1030nm)',
                     float(lb.refractive_index(1030e-9, 'fused_silica')),
                     1.45000, 5e-4))
results.append(check('yag n(1064nm)',
                     float(lb.refractive_index(1064e-9, 'yag')), 1.81485, 5e-4))
results.append(check('air n(633nm)',
                     float(lb.refractive_index(633e-9, 'air')), 1.000276, 1e-5))
results.append(check('vacuum n', float(lb.refractive_index(1e-6, 'vacuum')), 1.0, 0))

# uniaxial crystals: 'x' and 'y' give n_o, 'z' gives n_e.
# note the BBO coefficients are one of several published sets, n_e differs by
# ~0.2% between them, so the tolerance here is loose on purpose
print("\n=== birefringence ===")
results.append(check('bbo n_o(1064nm)',
                     float(lb.refractive_index(1064e-9, 'bbo', 'x')), 1.65510, 1e-3))
results.append(check('bbo n_e(1064nm)',
                     float(lb.refractive_index(1064e-9, 'bbo', 'z')), 1.54254, 3e-3))
nx, ny, nz = lb.refractive_index_principal(1064e-9, 'bbo')
results.append(check('bbo nx == ny (uniaxial)', float(nx - ny), 0.0, 0))

# --- dispersion ---
# the group index and GVD come from numerical derivatives of the Sellmeier fit
print("\n=== dispersion ===")
results.append(check('fused_silica n_g(800nm)',
                     float(lb.group_index(800e-9, 'fused_silica')), 1.46708, 1e-4))
results.append(check('fused_silica v_g(800nm)',
                     float(lb.group_velocity(800e-9, 'fused_silica')),
                     c0 / 1.46708, 1e-4, 'm/s'))
results.append(check('fused_silica GVD(800nm)',
                     float(lb.gvd(800e-9, 'fused_silica')) / 1e-27,
                     36.11, 5e-3, 'fs^2/mm'))

# zero dispersion wavelength of fused silica, GVD crosses zero near 1270 nm.
# compare against 36 fs^2/mm at 800 nm, so 0.5 is genuinely "near zero" here
results.append(check('fused_silica GVD(1270nm) ~ 0',
                     float(lb.gvd(1270e-9, 'fused_silica')) / 1e-27,
                     0.0, 0.5, 'fs^2/mm'))

# vacuum must be perfectly dispersionless
results.append(check('vacuum n_g', float(lb.group_index(1e-6, 'vacuum')), 1.0, 1e-12))
results.append(check('vacuum GVD', float(lb.gvd(1e-6, 'vacuum')) / 1e-27,
                     0.0, 1e-12, 'fs^2/mm'))

# --- nonlinear index and the registry ---
print("\n=== nonlinear index / registry ===")
results.append(check('n2 fused_silica',
                     lb.nonlinear_index('fused_silica') / 1e-20, 3.0, 1e-9, 'e-20 m2/W'))
results.append(check('n2 yag',
                     lb.nonlinear_index('yag') / 1e-20, 6.5, 1e-9, 'e-20 m2/W'))
results.append(check('n2 vacuum', lb.nonlinear_index('vacuum'), 0.0, 0))
print('  materials:', lb.list_materials())

# materials without a tabulated n2 must say so rather than return a wrong number
try:
    lb.nonlinear_index('bbo')
    ok = False
except KeyError:
    ok = True
print(f"  {'missing n2 raises':32s} {'KeyError':>12s} {'KeyError':>12s} "
      f"{'':8s} {'OK' if ok else 'FAIL'}")
results.append(ok)

# unknown materials must name the valid options
try:
    lb.refractive_index(1e-6, 'unobtainium')
    ok = False
except KeyError as exc:
    ok = 'Available' in str(exc)
print(f"  {'unknown material raises':32s} {'KeyError':>12s} {'KeyError':>12s} "
      f"{'':8s} {'OK' if ok else 'FAIL'}")
results.append(ok)

# --- array input ---
print("\n=== array input ===")
wl = np.linspace(600e-9, 1200e-9, 64)
n = lb.refractive_index(wl, 'fused_silica')
results.append(check('array shape preserved', n.shape[0], 64, 0))
results.append(check('index decreases with wavelength',
                     int(np.all(np.diff(n) < 0)), 1, 0))

print(f"\n{'=' * 62}")
print(f"{sum(1 for r in results if r)}/{len(results)} checks passed")