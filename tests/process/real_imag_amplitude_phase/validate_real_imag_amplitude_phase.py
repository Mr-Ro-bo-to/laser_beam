# check real/imag/amplitude/phase on hand-built beams, expected against actual.
# run as a script, every check prints what it got and what it wanted.
# needs PYTHONIOENCODING=utf-8 on windows, the phase long_name is 'φ'.

import numpy as np
import xarray as xr

import laser_beam as lb


# build a complex 1D beam, attrs given as keywords so each case states only what it carries
def beam(values, name=None, **attrs):
    da = xr.DataArray(
        np.asarray(values),
        dims=['x'],
        coords={'x': np.arange(np.size(values), dtype=float)},
        name=name,
        attrs=attrs,
    )

    # the coordinate carries its own units, they must survive the component
    da.coords['x'].attrs['units'] = 'mm'
    da.coords['x'].attrs['long_name'] = 'Position'

    return da


# report one check, floats compare with a tolerance, everything else exactly
def check(label, got, want):
    if isinstance(got, float) or isinstance(want, float):
        ok = np.isclose(got, want, rtol=1e-9)
    else:
        ok = got == want

    print(f"  {'OK  ' if ok else 'FAIL'}  {label:34s} got {got!r:<28} want {want!r}")

    return ok


# report that a call raises the expected error
def check_raises(label, call, error=ValueError):
    try:
        call()
    except error:
        ok = True
        got = error.__name__
    except Exception as exc:
        ok = False
        got = type(exc).__name__
    else:
        ok = False
        got = 'no error'

    print(f"  {'OK  ' if ok else 'FAIL'}  {label:34s} got {got!r:<28} want {error.__name__!r}")

    return ok


results = []

# reference beam, a constant 1+1j so every component has a known value
E = beam(
    (1 + 1j) * np.ones(4),
    name='E',
    units='V/m',
    long_name='E-field',
    label='Far-field',
    center=0.5,
    spread=2.0,
)

# --- the values themselves ---
# 1+1j has real 1, imag 1, magnitude sqrt(2) and phase pi/4
print("\n=== values ===")
results.append(check('real', float(lb.real(E).values[0]), 1.0))
results.append(check('imag', float(lb.imag(E).values[0]), 1.0))
results.append(check('amplitude', float(lb.amplitude(E).values[0]), np.sqrt(2)))
results.append(check('phase', float(lb.phase(E).values[0]), np.pi / 4))

# a component is real, so the complex input must not survive into the dtype
results.append(check('real drops complex dtype', lb.real(E).dtype == np.float64, True))
results.append(check('phase drops complex dtype', lb.phase(E).dtype == np.float64, True))

# --- metadata on a fully described beam ---
# name and long_name are wrapped, only the phase overrides the units
print("\n=== metadata, name and long_name present ===")
results.append(check('real name', lb.real(E).name, 'Re(E)'))
results.append(check('imag name', lb.imag(E).name, 'Im(E)'))
results.append(check('amplitude name', lb.amplitude(E).name, '|E|'))
results.append(check('phase name', lb.phase(E).name, 'phase(E)'))

results.append(check('real long_name', lb.real(E).attrs.get('long_name'), 'Re(E-field)'))
results.append(check('amplitude long_name', lb.amplitude(E).attrs.get('long_name'), '|E-field|'))
results.append(check('phase long_name', lb.phase(E).attrs.get('long_name'), 'φ'))

results.append(check('real keeps units', lb.real(E).attrs.get('units'), 'V/m'))
results.append(check('amplitude keeps units', lb.amplitude(E).attrs.get('units'), 'V/m'))
results.append(check('phase units are rad', lb.phase(E).attrs.get('units'), 'rad'))

# --- attributes that describe the input values ---
# center and spread came from set_statistics and mean nothing for a component
print("\n=== stale and kept attributes ===")
for name, func in [('real', lb.real), ('phase', lb.phase)]:
    attrs = func(E).attrs
    results.append(check(f'{name} drops center', 'center' in attrs, False))
    results.append(check(f'{name} drops spread', 'spread' in attrs, False))

    # label is the legend/title string, it stays
    results.append(check(f'{name} keeps label', attrs.get('label'), 'Far-field'))

# --- metadata that the input does not carry ---
# a beam with a name but no long_name falls back to the name for the axis label
print("\n=== metadata, long_name missing ===")
E_no_long = beam((1 + 1j) * np.ones(4), name='E', units='V/m')
results.append(check('amplitude long_name', lb.amplitude(E_no_long).attrs.get('long_name'), '|E|'))
results.append(check('phase long_name', lb.phase(E_no_long).attrs.get('long_name'), 'φ'))

# an unnamed beam stays unnamed, '|None|' would look like a value
print("\n=== metadata, name and long_name missing ===")
E_bare = beam((1 + 1j) * np.ones(4), units='arb.u.')
results.append(check('amplitude name', lb.amplitude(E_bare).name, None))
results.append(check('phase name', lb.phase(E_bare).name, None))
results.append(check('amplitude no long_name', 'long_name' in lb.amplitude(E_bare).attrs, False))

# the phase long_name is absolute, so it lands even with nothing to substitute
results.append(check('phase long_name', lb.phase(E_bare).attrs.get('long_name'), 'φ'))
results.append(check('phase units on arb.u.', lb.phase(E_bare).attrs.get('units'), 'rad'))

# --- an explicit name overrides the template ---
print("\n=== explicit name ===")
results.append(check('amplitude', lb.amplitude(E, name='Envelope').name, 'Envelope'))
results.append(check('phase', lb.phase(E, name='Spectral phase').name, 'Spectral phase'))
results.append(check('on an unnamed beam', lb.amplitude(E_bare, name='Envelope').name, 'Envelope'))

# --- what must not change ---
# the coordinate and its attributes are carried through untouched
print("\n=== coordinates and input ===")
out = lb.phase(E)
results.append(check('coord values kept', float(out.coords['x'].values[-1]), 3.0))
results.append(check('coord units kept', out.coords['x'].attrs.get('units'), 'mm'))
results.append(check('coord long_name kept', out.coords['x'].attrs.get('long_name'), 'Position'))

# the input beam is a caller's object, dropping attrs from it would be a side effect
for func in (lb.real, lb.imag, lb.amplitude, lb.phase):
    func(E)
results.append(check('input name untouched', E.name, 'E'))
results.append(check('input keeps center', E.attrs.get('center'), 0.5))
results.append(check('input keeps units', E.attrs.get('units'), 'V/m'))

# --- unwrapping ---
# a linear phase of 3 rad per point wraps, unwrap along 'x' must recover the ramp
print("\n=== unwrap ===")
ramp = 3.0 * np.arange(6, dtype=float)
E_ramp = beam(np.exp(1j * ramp), name='E', units='V/m')

wrapped = lb.phase(E_ramp).values
results.append(check('wrapped stays in (-pi, pi]', bool(np.all(np.abs(wrapped) <= np.pi)), True))
results.append(check('wrapped differs from ramp', bool(np.allclose(wrapped, ramp)), False))

unwrapped = lb.phase(E_ramp, unwrap='x').values
results.append(check('unwrap recovers the ramp', float(np.max(np.abs(unwrapped - ramp))), 0.0))
results.append(check('unwrap keeps units', lb.phase(E_ramp, unwrap='x').attrs.get('units'), 'rad'))

# a dimension that does not exist is a caller mistake, not something to guess at
results.append(check_raises('unwrap on unknown dim', lambda: lb.phase(E_ramp, unwrap='t')))

# --- undecided cases ---
print("\n=== edge cases ===")
# TODO(human)

print(f"\n{'=' * 62}")
print(f"{sum(1 for r in results if r)}/{len(results)} checks passed")
