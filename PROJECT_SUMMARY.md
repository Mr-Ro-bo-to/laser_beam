# laser_beam — project summary

Working document. Living reference for the design decisions, the function inventory, the
known problems and the open ToDos. Update it as things change.

Last updated: 2026-10-14


## 1. What this is

A python library for describing and simulating laser beams and pulses, built on
**xarray**: a beam is an `xr.DataArray` whose values are intensity or complex E-field and
whose coordinates carry `units` and `long_name` attributes. Units are handled with
**pint** (`rescale_by_units`), so beams can be rescaled and plotted in whatever units are
convenient.

What it covers today:

- **create** — analytic beam profiles in 1D and 2D (gauss, super-gauss, top-hat, square,
  ellipse, squircle, serrated aperture, polynomial), plus noise.
- **process** — cropping, cross sections, energy/peak-intensity normalization, arithmetic
  between beams.
- **propagate** — unit-aware FFTs (spatial and temporal, cyclic or angular), angular
  spectrum propagation, reciprocal-space secondary coordinates (frequency, wavelength,
  angle, focus size), intensity <-> E-field.
- **analyse** — 1D fits (gauss, hyperbola, polynomial/taylor) and M² evaluation.
- **io** — package: images (png), Ophir camera `bgData`, excel tables, archived PVs.
- **visualize** — 1D and 2D plotting with unit-aware axes and overlays.


## 2. Data model and conventions

### 2.1 Frequency is the source of truth

The physics engine (propagation, FFT, broadband SHG/OPA, dispersion) works in the
**frequency domain**, and the dimension is the **angular** quantity. Everything else hangs
off it as a secondary coordinate on the same dimension:

    dim = 'omega'   coords: omega (rad/s), f (Hz), wavelength (nm)
    dim = 'k_x'     coords: k_x (rad/µm), f_x (1/µm), theta_x (µrad), x_focus (µm)

Wavelength is **never** a dimension inside the engine.

Why angular and not cyclic: it makes temporal and spatial one rule (spatial already
defaults to `k` in `rad/m`), and it keeps 2π out of the engine — `k0 = ω/c`, dispersion is
`dⁿφ/dωⁿ`, `n(ω)` as written in the literature. `f` and `wavelength` exist as coordinates
for the human side (reading, selecting, plotting), because nobody thinks in `291 THz`.

Why not wavelength as a dimension: `ω₃ = ω₁ + ω₂` mixing lands exactly on a uniform `f`
grid (SHG/OPA as an FFT convolution), FFT to/from `t` and Parseval need uniform `f`, and a
Taylor expansion of the phase is only meaningful in ω. None of that works on a λ grid.

A user who only ever looks at spectra may keep a wavelength dimension — io, crop, plot and
statistics don't care. Entering the engine requires an explicit conversion (see ToDo
`to_frequency`); nothing converts silently.

### 2.2 Uniform spacing is a per-operation requirement

Not a property of the dimension:

| operation | uniform grid needed? |
|---|---|
| propagation, dispersion phase, anything per-frequency | no |
| spectral phase fit | no |
| integrate over the axis (fluence, energy) | no, but needs bin widths |
| **FFT t <-> omega** | **yes** |
| **broadband SHG / OPA** | **yes** |

So propagating 1030 + 515 + 343 nm together on a 3-point grid is fine. **Uniform ω is the
price of entering the time domain.**

### 2.3 Naming: ASCII names, symbols in long_name

Dimension and coordinate *names* are ASCII; the pretty form goes into `long_name`:

    'omega'       long_name 'ω'
    'wavelength'  long_name 'λ'
    'theta_x'     long_name '$\theta_x$'

Names get grepped, typed as keyword arguments (`beam.sel(omega=...)`) and used as dict
keys — unicode there is hard to type and invites duplicate spellings. Note the console on
this machine (cp1250) cannot even print `'ω'` without `PYTHONIOENCODING=utf-8`.

### 2.4 Attributes carried on a beam

- data: `units`, `label` (legend/title), optional `long_name`, `plot_style`, `overlays`,
  `fit_results`, `func_params`
- coordinates: `units`, `long_name`, optional `center`/`spread` (from `set_statistics`),
  optional `rec_dim`/`rec_units`/`rec_long_name` (override what an FFT names the
  reciprocal axis)

### 2.5 The FFT is a baseband transform

`fft_coord_data(n, dx, direction)` builds the reciprocal axis from `n` and `dx` **only** —
the absolute offset of the input coordinate is discarded and the array centre is treated as
zero. Consequences:

- Transforming an absolute-ω field gives the **complex envelope** in time, with the array
  centre acting as the carrier ω₀. Carrier oscillations are not represented.
- On an absolute ω grid the span is `ω_span = 2π/dt`, so keeping the grid at positive
  frequencies (needed for `wavelength` to be physical) is *exactly* the condition
  `dt > half an optical cycle`. "Envelope only" and "λ stays physical" are the same
  constraint. See `tests/test_propagation/test_spectrum_to_time.py`.

### 2.6 Polynomials and taylor expansions

There is one `poly_1D(x, coeffs, x0=0.0, taylor=False)`. With `taylor=True` the
coefficients are read as derivatives at `x0` and divided by `n!`. There is deliberately no
separate taylor function and no named-coefficient machinery: fit results are
`c0, c1, c2, ...` and the caller knows that on an ω axis they mean CEP, GD, GDD, TOD.

With ω in `rad/fs` and `t` in `fs`, the phase derivatives come out directly in
`rad, fs, fs², fs³` — no `1e-30` factors. Recommended working units for pulses.

### 2.7 Units are strings in attrs, pint is a calculator

Units live as plain strings in `attrs['units']`. pint is called to *compute* with them —
conversion factors (`rescale_by_units`), dimensionality tests (`units_compatible`), unit
algebra (`combine_units`) — but never wraps the data. Arrays stay plain numpy.

`pint-xarray`, which does wrap the data, was evaluated and rejected. It is still listed in
`pyproject.toml` and imported nowhere. Three reasons, in order of weight:

- **`rad` is dimensionless in pint**, so `rad/s -> Hz` and `rad/m -> 1/m` both give a factor
  of 1 instead of 1/2π. pint-xarray inherits this, and pint's own `spectroscopy` context
  has the same error (800 nm -> `'rad/s'` returns 3.75e14, not 2.35e15). Since every engine
  dim is an angular reciprocal pair (2.1), this is the main road, not a corner case.
  `rescale_by_units(angular_frequency=True)` substitutes `rad -> 1/turn`, which pint *does*
  treat as 2π, and gets the right factor. That substitution has to exist either way.
- **`np.fft` refuses pint quantities** (`TypeError: no implementation found`). A
  transform-centric library would dequantify and requantify at every step.
- **Arbitrary units do not survive.** `'arb.u.'` and `'arb.'` do not parse at all, and
  `'a.u.'` parses *silently* as `unified_atomic_mass_unit * year` — a wrong answer, not an
  error. Hence the `ARBITRARY_UNITS` whitelist, checked before pint ever sees the string.

What the manual approach gives up: pint would carry units through a derivation and catch a
dropped constant — `sqrt(2I/(n·ε₀·c))` yields `MV/cm` on its own, and raises when `c` is
omitted. Worth having *locally*, inside a physics function; tracked under ToDo → Library.

For scale, unit handling is ~530 of ~7400 lines, about 7%, concentrated in `propagate.py`,
`utils.py` and `visualize.py` at roughly 10% each.


## 3. Function inventory

Exposed = in the module's `__all__`, so reachable as `lb.<name>` (`__init__.py` does
`from .<module> import *`).

### utils.py — maths, distributions, units
- constants: `c0` (speed of light, m/s)
- 1D distributions: `gauss_1D`, `supergauss_1D`, `tophat_1D`, `sinusoid_1D`,
  `hyperbola_1D`, `poly_1D`
- 2D distributions: `gauss_2D`, `supergauss_round_2D`, `supergauss_square_2D`,
  `square_2D`, `ellipse_2D`, `squircle_2D`, `serrated_aperture_points`
- axes: `define_1D_array`, `pixel_size_coord`
- units: `rescale_by_units`, `rescale_to_compact_units`, `rescale_coord_by_units`,
  `rescale_beam_by_units`, `get_units`
- conversions: `convert_wavelength_2_frequency`, `convert_frequency_2_wavelength`
- misc: `set_statistics`, `info`, `print_time`, `hello_world`
- internal: `template` (docstring template), `serrated_aperture`, `rotate_meshgrid_XY`,
  `rescale_by_units_obsolete`

Note: `gauss_1D`'s `width` is the D4σ (1/e²) width, while `supergauss_1D`'s `width` is the
**FWHM** — `supergauss_1D(..., order=1)` is the convenient way to specify a gaussian by
FWHM.

### utils_xr.py — xarray helpers
- exposed: `add_singleton_dim`, `append_coordinate`, `create_coord_da`, `rescale_data_da`,
  `rescale_coord_da`
- components: `real`, `imag`, `amplitude`, `phase`; internal `_component`, `_STALE_ATTRS`
- `real`/`imag`/`amplitude` are thin wrappers over `da.real`, `da.imag` and `abs(da)`,
  which already keep coords and attrs. What they add is the metadata: the name is wrapped
  (`E` -> `Re(E)`, `|E|`), `long_name` likewise for the axis label, and `center`/`spread`/
  `fit_results` are dropped because they describe the input values. `phase` is the only one
  that changes the quantity — units `'rad'`, `long_name` `'φ'` — and the only one that needs
  a function at all, since `np.angle` is not a ufunc and drops out of xarray into a bare
  ndarray. It takes `unwrap=<dim>` for a spectral phase headed for a taylor fit; `np.unwrap`
  fixes the jumps but not the absolute offset, so the result is the true phase plus an
  arbitrary multiple of 2π (the CEP, `c0` in §2.6).
- They live here rather than in `process.py` so that `visualize.py` can use them:
  `process.py` already imports `visualize` for `add_rectangle_overlay`, so the reverse edge
  would be a cycle, while `utils_xr` only depends on `utils`.

### create.py — beam construction
- exposed: `create_beam_1D`, `create_beam_xy`, `create_beam_2D`, `make_pulsed_beam`,
  `add_noise`, `get_da_coord_dict`
- `create_beam_xy` always names its dimensions `x`/`y` — that is what it is for. A beam on
  any other axis needs `create_beam_2D`, which takes `dim_1`/`dim_2` (`create_beam_1D`
  takes `dim`). This matters more than it looks: `combine_beams` matches dimensions **by
  name**, so a far-field mask built with `create_beam_xy(axis_unit='rad/mm', ...)` carries
  `x`/`y` and shares nothing with a field on `k_x`/`k_y`. Instead of masking it, the two
  broadcast into a 4D outer product — 385 GiB in `test_propagation.py`, which is what the
  `broadcast` guard now catches. Build reciprocal-axis beams with
  `create_beam_2D(..., dim_1='k_x', dim_2='k_y')`.
- `make_pulsed_beam(beam_xy, beam_t, wavelength, energy=None)` combines a spatial and a
  temporal intensity profile into `E(x, y, omega)` on the absolute frequency axis, carrier
  on the centre bin. Only the shapes of the inputs are used; `energy` (the vacuum pulse
  energy) sets the absolute scale and makes the result a real field in `'V/m'`, which is
  what `propagate_nonlinear` requires. It imports `Int_to_Efield` and `fft_1d` from
  `propagate.py` — the one dependency that runs against the module order in `__init__.py`,
  harmless because `propagate.py` does not import `create.py`.

### process.py — manipulation
- exposed: `crop`, `cross_section`, `set_energy`, `set_peak_intensity`,
  `beam_arithmetic`, `combine_beams`; internal `_STALE_ATTRS_PAIR`
- `combine_beams(da_1, da_2, operation, target_units, label, name, broadcast)` replaces
  the old `da_arithmetic_pair`. Operators are the symbols `'*'`, `'/'`, `'+'`, `'-'`; the
  word spellings are gone. It wraps plain xarray arithmetic with the two things xarray
  does not do:
  - **unit algebra**, via `combine_units`. xarray can only keep an attribute both operands
    agree on or drop it. `'W'` × `'1/cm²'` therefore comes out with no `units` at all, and
    — worse — `'V/m'` ÷ `'V/m'` comes out *claiming* `'V/m'`, because both agreed. Now
    `'W/cm²'` and `''`.
  - **a grid check**, via `compare_grids`. A shared dimension that does not match raises,
    naming the dimension and the reason. One that matches only after a unit conversion is
    reconciled by *adopting the coordinate of `da_1`* rather than rescaling `da_2`: a
    rescale reproduces the grid to ~1e-16, which passes `compare_grids` but fails xarray's
    bitwise inner join — measured, a 401-point axis silently joined to 125 points across
    `mm`/`inch`. Adopting also carries `da_1`'s coordinate `units` and `long_name`.
- `broadcast=False` by default. Two beams sharing *no* dimension form an outer product,
  which is either the separable `I(x, y) * I(t) -> I(x, y, t)` or a dimension naming
  mistake — the two are indistinguishable from the dimensions alone, so it has to be asked
  for. This replaces the old `shape` guard, which forbade the separable case outright.
  Partial overlap, ex. `(x, y) * (x)`, needs no opt-in.
- Attributes are merged rather than taken from one operand (the old `attrs_source`): a key
  only one operand carries is kept, a key they disagree on is dropped, then
  `_STALE_ATTRS_PAIR` (`center`, `spread`, `fit_results`, `func_params`, `overlays`) is
  removed because it described the operands. The name is derived unless given —
  same-named beams keep the name, so the separable `'Intensity' * 'Intensity'` stays
  `'Intensity'`, except under `'/'` which gives `'Ratio'`.
- The component flags are gone too. Compose instead:
  `combine_beams(real(e_1), amplitude(e_2), '*')` — the components carry their own units,
  so a phase arrives already in `'rad'` and `combine_units` sees the truth.
- Dividing by zero yields `inf` rather than raising, since zero wings are normal.
  Plotting handles `inf` fine; `set_statistics` does not (it returns a nan centre), which
  is why the statistics attributes are dropped from the result.

### propagate.py — transforms and propagation
- FFT: `fft_1d`, `fft_xy` (exposed); `fft_nd`, `fft_1d_data`, `fft_coord`,
  `fft_coord_data`, `fft_xy_obs` (internal)
- propagation: `propagate` (angular spectrum, paraxial optional)
- secondary coordinates: `append_coord_frequency`, `append_coord_wavelength`,
  `append_coord_theta`, `append_coord_focus_spatial`,
  `append_secondary_rec_coordinates` (older, superseded by the two `append_coord_*`)
- field: `Int_to_Efield`, `Efield_to_Int`

### propagate_nonlinear.py — split-step nonlinear propagation
- exposed: `propagate_nonlinear` (marching solver: diffraction per frequency, material
  dispersion, Kerr); internal: `_split_step_core` (numpy kernel), `_resolve_store_indices`
- takes a **fully defined** beam: `E(x, y, omega)` on the absolute angular frequency axis,
  in units convertible to `'V/m'`. There is no `energy=` — a shape in `'arb.u.'` gives the
  Kerr term no strength, so the scale is set when the beam is built (`make_pulsed_beam`).
- `index_in` (default 1.0) says which medium that field is defined in. The amplitude is
  converted as `sqrt(index_in / n_ref)`, which conserves the pulse energy; no interface and
  no Fresnel loss is modelled.
- `diagnostics=True` returns a Dataset: `energy`, `intensity_peak` over `z`, the on-axis
  `trace_t` and `spectrum`, the transverse fluence cuts `trace_x` / `trace_y` (in `'J/m^2'`,
  time integrated, through the axis), and `field_z` at the `store_z` planes. Everything but
  `field_z` is recorded every step. The per-step traces sit half a linear step ahead of
  their plane (~1e-3 relative), `field_z` is corrected back onto it.

### analyse.py — fitting
- exposed: `fit_beam_1D` (entrypoint), `print_fit_results`, `fit_m2`, `print_m2_result`
- internal: `fit_1D` (array-level), `check_func_params`, `poly_coeff_units`
- models: `'gauss'` (`width` = 1/e² diameter), `'supergauss'` (`width` = FWHM, `order`
  fitted too, 1 = gaussian, bounded to 0.5 .. 20), `'hyperbola'`, `'poly'` (with
  `func_params` = `{'order', 'x0', 'taylor'}`)
- `supergauss_1D` takes `abs()` before the power, so a non-integer `order` stays defined
  left of `x0` (needed for fitting it; integer orders are unchanged)

### visualize.py — plotting
- exposed: `plot_1D`, `plot_2D`, `add_rectangle_overlay`, `plot_1D_obs` (obsolete),
  styles `STYLE_POINTS`, `STYLE_FIT`, `STYLE_M2_FIT`
- internal: `apply_overlays`, `draw_box`, `draw_rect`, `prepare_da_plot_style`,
  `_COMPLEX_COMPONENTS`
- `plot_1D(beam, coord='wavelength')` plots against a secondary coordinate
- both `plot_1D` and `plot_2D` take `plot_complex=` (`'amplitude'`/`'abs'`,
  `'phase'`/`'angle'`, `'real'`, `'imag'`, default `'amplitude'`) and dispatch through
  `_COMPLEX_COMPONENTS` onto the `utils_xr` component functions. Two consequences: the
  colourbar/y-axis label follows the component, so a phase reads `φ (rad)` instead of the
  field's units; and the reduction is guarded on `np.iscomplexobj`, so **real** data passes
  through with its sign intact. The reduction runs immediately after `squeeze()`, before
  anything reads the units — `rescale_beam_by_units` and the axis-level unit stamping both
  have to see `'rad'`, not the units of the field.
- Note `plot_1D` stamps the target units onto the axes on the first call, so an amplitude
  (`'arb.u.'`) and a phase (`'rad'`) still cannot share one axes — same limitation as the
  mixed-units overlay in the Plotting ToDos.

### io/ — load and save
One module per data source, all re-exported through `io/__init__.py` as `lb.<name>`.
- `io_image.py`: `load_image_as_dataarray`, `save_dataarray_as_png`,
  `load_bgdata_ophir_as_dataarray`
- `io_excel.py`: `load_excel` — the laser_beam table format (`header` / `columns` /
  `data` blocks in column A), one DataArray per value column. Replaced the old
  `load_table_to_*` / `flat_dict_*` family, which was removed together with its excel
  writer (see ToDo → Library for `save_excel`).
- `io_archiver.py`: `find_archiver_channels`, `load_pv_from_archiver`
- `io_camera_archiver.py`: `list_camera_images_in_archiver`, `find_camera_image_in_archiver`,
  `load_camera_image_from_archiver` — camera frames from the image archive on `T:`, by
  camera name and time. Camera details (full scale, pixel size, ...) come from
  `io/config/camera_config.json`, which is private and has to move out of the library
  before publishing. The png reading is very similar to the `eli_camera` case of
  `load_image_as_dataarray`; unifying the two is open (see section 6).

### units.py
Empty (contains no functions). The unit registry lives in `utils.py` and `__init__.py`.


## 4. Known bugs and warts

### Code
1. **`Int_to_Efield` raises `UnboundLocalError`** when `da.name != 'Intensity'`: `name_new`
   is only assigned in the `if` branch, then used unconditionally. Workaround: name the
   beam `'Intensity'`. (`propagate.py:947`)
2. **Stray debug print**: `propagate.py:607` does `print(k_x)` inside `propagate`, dumping
   a whole coordinate on every call. Also `process.py:331` prints a debugging line in
   `set_peak_intensity`.
3. **`ureg` is created three times** — in `__init__.py`, `utils.py` and `propagate.py`.
   Quantities from different pint registries cannot be combined; it works today only
   because registries are not mixed. Should be one registry.
4. **`plot_1D` / `plot_2D` cannot handle more than one non-singleton dimension.** Both
   squeeze singletons and then take the first dims; there is a `ToDo` in the code.
5. **Overlays are skipped when plotting against a secondary coordinate** (with a warning) —
   they are positioned in dimension coordinates only.
6. **`'arb.u.'` breaks unit conversion**, so the generic FFT path emits
   `RuntimeWarning: Can't convert '1/(arb.u.)' to 'rad/arb.u.'`. Harmless but noisy.
7. **A stale test script**: `test_utils/benchmark_utils_set_stats.py` calls
   `create_beam_xy(variable_name=...)`, which is not a parameter. (The other one,
   `process/test_arithmetic_pair.py`, was repaired onto `combine_beams`.)
9. **Obsolete functions still present**: `rescale_by_units_obsolete`, `fft_xy_obs`,
   `plot_1D_obs`, `append_secondary_rec_coordinates`, `rescale_by_units_obsolete`.
10. **`curve_fit` emits `OptimizeWarning`** (covariance not estimable) whenever a fit is
    exact — e.g. fitting a synthetic polynomial phase. Cosmetic.
11. **`fit_beam_1D` raises on NaN**: it hands `curve_fit` the values unmasked, so any gap
    in the data gives `ValueError: array must not contain infs or NaNs`. Archived control
    system data has gaps in almost every channel. Workaround: `.dropna(dim=...)` before
    fitting.
12. **`fit_1D` discards the fit uncertainty**: `fit_para, _ = curve_fit(...)` throws away
    `pcov`, so no fit reports an error bar, and nothing computes R² either. Both have to
    be recomputed from the residuals by the caller. (`analyse.py:170`)
13. ~~**`fit_beam_1D` copies only `units` to the fit coordinate**, not `long_name`~~ — fixed
    2026-10-14: `long_name` is copied too (when the input coordinate has one), so data and
    fit on the same axes share one axis label instead of `Time, time (min)`.
14. **`plot_2D` ignores `value_range` on a linear scale.** It is only read inside the
    `log_scale=True` branch, where it becomes a `LogNorm`; on a linear scale the argument
    is accepted and silently dropped, so the colour limits stay auto-scaled. Workaround:
    pass `vmin`/`vmax` through `**kwargs`, which reach the plot call. (`visualize.py:560`)
15. **`rescale_by_units` does not guard arbitrary units**, unlike `units_compatible` and
    `combine_units`, which both check `ARBITRARY_UNITS` before touching pint. `'a.u.'` is on
    that whitelist but *also* parses in pint, as `unified_atomic_mass_unit * year`, so
    `rescale_by_units(1.0, 'a.u.', 'kg*year')` returns `1.66e-27` instead of raising. The
    equal-units early return covers `'arb.u.' -> 'arb.u.'`, and a genuine mismatch like
    `'arb.u.' -> 'W/cm²'` raises on the undefined unit, so only the `'a.u.'` spelling
    reaches pint as something real. (`utils.py:646`)

### Physics / numerics
1. **No spectral-density handling.** Nothing anywhere applies the Jacobian
   `S_λ = S_f · c/λ²`. Converting between a λ and an `f`/`omega` representation of a
   *density* is not just a coordinate change. Unresolved: whether values are a density
   (per Hz) or per-bin energy. Intended discriminator is the `units` attribute
   (`'W/Hz'` vs `'W'`), with `'arb.u.'` — the default — as the ambiguous case.
2. **`set_statistics` ignores coordinate spacing.** It computes
   `sum(data·coord)/sum(data)`, which is only the true centroid on a *uniform* grid. On a
   secondary coordinate such as `wavelength` (non-uniform by construction) the centre and
   spread are biased.
3. **Legacy converters are unit-naive.** `convert_wavelength_2_frequency` and
   `convert_frequency_2_wavelength` require m and Hz, silently give nonsense for nm, and
   have no angular (`2π`) option.
4. ~~**`Int_to_Efield` / `Efield_to_Int` do not handle physical units**~~ — stale, both
   convert physically now: any intensity unit goes through
   `E = sqrt(2I/(n eps0 c))` and back, with `n=` for the medium, arbitrary units fall back
   to `sqrt` / `|E|²`, and anything else raises. Still open: intensity vs fluence is not
   distinguished, and `|E(omega)|²` is treated as an intensity although it is a spectral
   density (see item 1).
5. **Phase coefficient units are formally right but unreadable**: a phase fit on an ω axis
   reports `rad/(rad/fs)^2` rather than `fs²`.
6. **`append_coord_wavelength` on a baseband axis** gives `inf` at DC and negative
   wavelengths below it. It warns; it cannot be meaningful without a carrier offset.
7. **Fit coefficients against a `degC` axis are pint-hostile.** `poly_coeff_units` builds
   the units mechanically as `y/x^i`, so a linear fit of temperature over time reports
   `c1` in `'degC/s'`, and pint refuses offset units inside a compound
   (`OffsetUnitCalculusError`) — that string can never be rescaled or put on an axis. A
   temperature *difference* in °C is K, so the domain layer has to rewrite the rate to
   `'K/s'`. Same trap for any rate, gradient or slope taken on a °C axis.


## 5. ToDo

### Next

The immediate thread: finish the unit-aware arithmetic helpers, then build the pulsed-beam
split on top of them. The helpers are done — `combine_units` and `compare_grids` in
`utils.py`, and `combine_beams` in `process.py` on top of both. What remains is the split
itself.

- [x] `check_same_grid(da_1, da_2)` in `utils.py`. Landed as `compare_grids`, which
      *reports* rather than raises: `{'compatible', 'shared_dims', 'unique_dims_1',
      'unique_dims_2'}`, one record per shared dimension holding `match`, `scale` and
      `reason`. Raising is left to the caller, so `combine_beams` can name the offending
      dimension. Note `xr.align(join='exact')` would not have done: it has no tolerance and
      no unit awareness, so an `x` in mm against the same `x` in m is a mismatch to it.
- [x] Review the need for `da_arithmetic_pair` in `process.py`. Deleted, replaced by
      `combine_beams` (see the process.py inventory in section 3). No deprecated wrapper:
      once the word spellings went, the only thing left to forward was the name. The three
      callers were migrated.
- [ ] Split `make_pulsed_beam` in `create.py` into the two steps it really is, now
      unblocked (see the Discussion entry in section 6):
      - `I(x, y) * I(t) -> I(x, y, t)` — this is `combine_beams(..., broadcast=True)`, so
        the step may be a call rather than a function.
      - `I(x, y, t) -> E(x, y, omega)` — the sqrt and the transform onto the absolute
        frequency axis.
- [ ] A validator for `combine_beams` in `tests/process/combine_beams/`, next to the
      example that is already there. The example exercises unit algebra, grid
      reconciliation and both guards, but asserts nothing.

### Library
- [x] Add an `x`-over-`z` (and `y`-over-`z`) cut to the `propagate_nonlinear` diagnostics,
      alongside `trace_t` and `spectrum`: a transverse profile per step, on the mid-`t` /
      integrated-over-`t` slice. Gives the beam-size evolution at every step without paying
      for the full `field_z` snapshots. Done as `trace_x` / `trace_y`, the fluence in
      `'J/m^2'` along the axis cut through the other transverse coordinate. Integrated over
      `t` rather than taken at mid-`t`, because the time integral of `|E|^2` is the sum the
      energy diagnostic already needs — the traces are free, only the two cuts are new.
- [ ] `create_beam_like(beam, type, func_params, ...)` in `create.py`: generate a profile
      on the grid of an existing beam, for masks, apertures and filters. Takes the
      dimensions, coordinates, coordinate units and `long_name`s from the reference and
      generates the profile onto them, so the caller never restates a grid.
      Two reasons, and the second is the real one:
      - It removes ~13 lines of coordinate plumbing per mask. Compare the far-field mask in
        `tests/test_propagation/test_propagation.py`, which threads `n`, `delta`, the unit,
        the dim name and the dim label through `get_da_coord_dict` by hand.
      - **It makes the coordinates bitwise identical.** Rebuilding a grid from `(n, delta)`
        reproduces it only to ~1e-16, which is enough for xarray to inner-join two beams to
        a shorter axis without a word — measured at 125 of 401 points across `mm`/`inch`.
        Copying `beam.coords` verbatim makes that structurally impossible, so
        `combine_beams` has nothing left to reconcile. Same lesson as its `assign_coords`
        step.
      It also inverts the failure mode behind the 385 GiB bug: a mask that never names its
      dimensions cannot name them wrongly, so `broadcast=False` becomes a backstop rather
      than the only defence.
      Open questions:
      - Units of the result. A mask is dimensionless `''`, but the other constructors
        default to `'arb.u.'`, and inheriting the reference's `'W/cm²'` would be wrong.
        Probably `''` here, deliberately inconsistent with the others.
      - Which dimensions, when the reference has more than the profile. A mask for
        `E(x, y, omega)` is usually 2D over `(x, y)` and broadcast over `omega`, so a
        `dims=('x', 'y')` selector is needed, defaulting to all of them.
      - Where the profile is centred when the reference axis is not centred on zero. Ties
        into the `axis_center=` item below.
      - The name: `create_beam_like` follows numpy's `zeros_like`; `create_mask_like` is
        narrower than the capability.
      Related but a different function: resampling an *existing* beam onto another's grid
      is interpolation, and runs into the density question of section 4.
      If this lands, `get_da_coord_dict` loses its main caller and goes back to being an
      inspection helper.
- [ ] `to_frequency()` / spectrum resampling helpers: resample a λ-gridded spectrum onto a
      uniform ω grid, with the density Jacobian. Explicit, user-applied, never silent.
      Decide the `density=True/False` vs infer-from-units question first.
- [ ] Decide the density vs per-bin representation, then teach plotting (line vs stem) and
      integration (trapezoid vs sum) to respect it.
- [ ] Move the helpers from `tests/test_propagation/test_spectrum_to_time.py` into the
      library once they settle: `combine_amplitude_phase` (A·exp(iφ), complex, unit-checked
      phase), `fwhm_1D(beam, coord=None)`, and possibly `spectrum_2_time`.
- [x] Move `make_pulsed_beam` from `tests/test_propagation/test_propagation_nonlinear.py`
      into `create.py`. It builds `E(x, y, omega)` on an absolute frequency axis from a
      spatial and a temporal intensity profile — the step every pulsed-beam script
      otherwise repeats. `propagate_nonlinear` deliberately does not invent a grid, so
      this is the piece that fills the gap. Done, with `energy=` folded in: it is the one
      place that turns a shape into a real `'V/m'` field, which is what let
      `propagate_nonlinear` drop its own `energy=` and demand a fully defined beam.
- [ ] Unit-aware wavelength/frequency conversion (accept `'nm'`, `'THz'`, `'rad/s'`, with
      an angular flag), replacing the legacy pair.
- [ ] `sel_wavelength(beam, 515, 'nm')` — xarray cannot `.sel()` on a non-index
      coordinate, so selecting by wavelength on an `omega` dimension needs a helper.
- [ ] `add_wavelength(beam, 1030, 'nm')` — singleton `omega` dim + `wavelength` coordinate,
      replacing the `add_singleton_dim(dim='λ')` shortcut.
- [ ] Add an offset/centre parameter to the data-generating functions (e.g.
      `create_beam_1D(axis_center=...)`); `define_1D_array` already supports `center=`,
      `create_beam_1D` just doesn't expose it.
- [ ] Proper unit handling in `Int_to_Efield` / `Efield_to_Int`, using a pint `Quantity`
      *locally* for the derivation: build `sqrt(2*I/(n*eps_0*c))` as a quantity, then
      `.to(units_out)`. Units enter and leave as strings, the quantity lives for three
      lines, so none of the FFT/quantify friction of 2.7 applies. Replaces the current
      `units_compatible` dispatch plus two `rescale_by_units` calls, and turns a dropped
      constant into a `DimensionalityError` instead of a silently wrong number. The
      arbitrary-units branch stays as it is — pint cannot express it.
- [ ] Make unit-setting atomic. `rescale_by_units` returns bare numbers, so every caller has
      to remember to write `attrs['units']` afterwards and nothing checks that it did —
      data and units can silently disagree. `rescale_data_da` / `rescale_coord_da` in
      `utils_xr.py` already do both in one call; spread that pattern to the ~40 bare
      `rescale_by_units` call sites, densest in `visualize.py` and `propagate.py`. This is
      the one safety property pint-xarray has over strings-in-attrs (2.7), at a fraction of
      its cost.
- [ ] Target-unit formatting for fit coefficients (`fs²` instead of `rad/(rad/fs)^2`),
      probably in the plotting/printing layer.
- [ ] Decide the fate of the obsolete functions: delete or keep with a deprecation note.
- [ ] Return `pcov` from `fit_1D` and store `<name>_error` entries plus `r_squared` in
      `fit_beam_1D`, so every fit reports how well it is determined. Needed to say whether
      a number is limited by the fit or by the input constants; currently every caller
      recomputes it from the residuals (known bug 12).
- [x] Rework the excel table import. Done as `load_excel` in `io/io_excel.py`: an `axis`
      row marks coordinate columns, every value column attaches to the nearest axis on its
      left, and the result is a dict of DataArrays, so x and y may sit on different
      positions. The old `load_table_to_*` / `flat_dict_*` functions were removed and
      their callers migrated.
- [ ] `save_excel(data_arrays, path)` into `io/io_excel.py`: write the laser_beam table
      format (`header` / `columns` / `data`), so a sheet round-trips through `load_excel`.
      Replaces the removed `flat_dict_to_excel`. Needed by the planned streamlit table
      block ("save as Excel" / template download).
- [ ] `load_archiver_to_dataset()` into `io.py`: a control system archive export (CSS Data
      Browser, TAB-delimited) into a Dataset — one variable per channel, elapsed seconds as
      the dimension, absolute timestamps as a `timestamp` coordinate, `#N/A` as NaN, header
      (time span, channels, source) into `attrs`. The archiver stores no units, so they are
      passed in. Written and in use in `scripts/2026_09_SHG_heating`.
- [ ] `load_archiver_pv()` into `io.py`: pull a PV straight from the archiver instead of
      going through a hand-made CSS Data Browser export. Channel name and a time window in,
      the same shape out as `load_archiver_to_dataset()` — elapsed seconds as the dimension,
      absolute times as a `timestamp` coordinate, `units` passed in because the archive
      stores none. Open: the access route (archiver appliance REST/JSON vs reading the store
      directly), whether one call takes one channel or a list of them onto a common time
      axis, and what to do about the raw sampling — archived channels are logged on change,
      so the returned axis is non-uniform (fine per §2.2, but the two loaders should agree on
      whether they resample).
- [ ] `load_archiver_image()` into `io.py`: load a camera frame out of the archive by camera
      name and timestamp. Frames are written continuously into a nested folder tree
      (day / hour / minute / ...), so the function's real job is resolving name + timestamp
      to a path and picking the nearest frame — the file layout, not the decoding, which
      `load_image_as_dataarray` already does. Two modes:
      - single frame: a 2D beam `(x, y)` with `pixel_size_coord` axes, plus the frame's
        actual timestamp as a scalar coordinate (note `rescale_coord_da` still trips on 0-d
        coordinates, see Fixes).
      - set: every frame in a time window stacked on a `time` dimension with a `timestamp`
        coordinate. Watch the coordinate-dropping bugs — `fft_1d` and `fit_beam_1D` both
        rebuild coords from `dims` only, so `timestamp` would not survive a transform.
- [ ] `fit_heating_power(beam, heat_capacity)` into `analyse.py`, next to `fit_m2`: same
      shape — wrap `fit_beam_1D(type='poly', order=1)`, derive the physical quantity
      (P = C · dT/dt, adiabatic), extend the label, write the derived numbers back into
      `fit_results`, and attach a rectangle overlay marking the fitted window. Prototype in
      `scripts/2026_09_SHG_heating`.

### Plotting
- [ ] `plot_result()` — one function that takes the `propagate_nonlinear` diagnostics
      dataset and lays out the standard overview figure (energy and peak intensity over
      `z`, the `t` and `omega` traces, the transverse cut), so every script stops
      hand-building the same panels.
- [ ] Handle more than one non-singleton dimension in `plot_1D` and `plot_2D` (select a
      slice, or loop and overlay).
- [ ] `plot_1D` cannot overlay two beams with different `units` on one axes: the second
      call tries to rescale to the first and raises
      `ValueError: Can't convert 'V/m' to 'arb.u.'`. Hit whenever a shape-only beam
      (`'arb.u.'`) is compared with a scaled one (`'V/m'`).
      Either convert when compatible, or fall back to plotting each in its own units.
- [ ] `aspect_match=True` warns `Can't convert 'rad/s' to 'm'` whenever the two axes are
      not the same physical dimension — e.g. a (z, omega) map. It should recognise that
      case and skip matching silently instead of needing `aspect_match=False`.
- [ ] Overlays on a secondary coordinate (currently skipped with a warning).
- [ ] Settle the `long_name` style: plain unicode (`'ω'`, `'λ'`) vs mathtext (`'$k_x$'`,
      `'$\theta_x$'`) — currently mixed.
- [ ] Secondary axis on a plot (e.g. λ on top, ω on the bottom).
- [ ] `draw_rect` freezes the span of an x-only overlay: with no y dim given it takes
      `ax.get_ylim()` at draw time and bakes it into a `Rectangle`, so the overlay reaches
      the full height only if its beam is plotted last. Use an axvspan-like y transform
      (`ax.get_xaxis_transform()`) so overlay order stops mattering.
- [ ] Wall clock x axis: plot against a `datetime64` secondary coordinate, ex.
      `plot_1D(beam, coord='timestamp')` for archived data. matplotlib formats such an axis
      natively, so the data plots today, but three things are missing. The label is built
      unconditionally as `long_name (units)` and a datetime coordinate has no `units`, so
      it reads `Timestamp (None)` — omit the brackets instead of inventing a unit string,
      which would only get handed to pint. Overlays are skipped on a secondary coordinate,
      so the marked window disappears (plotting ToDo above). And the axes-level unit
      stamping sets `ax._target_x_units = None`, after which plotting a beam whose
      coordinate does carry `'s'` calls `rescale_by_units(..., None)` — a datetime axis is
      all-or-nothing per axes. Cheap route until then: a `FuncFormatter` on the elapsed
      seconds axis. Elapsed time stays the dimension either way, the fits need a float
      axis (same split as `omega` / `wavelength`, §2.1).

### Frontend (streamlit_lib)

The GUI is the sibling project `../streamlit_lib` — a block engine: each block is an entry in
`BLOCK_REGISTRY` with `input_beam_qt` / `output_beam_qt`, blocks exchange beams through
`beam_dict`, and their widget state lives in `config_block['config_values']`, saved as JSON.
Only the loaders belong in `laser_beam`; the widgets stay over there.

- [ ] `block_archiver_player` in `streamlit_lib/block_io.py` (registered as `'archiver
      player'`, `input_beam_qt: 0`, `output_beam_qt: 1`): browse an archived camera sequence
      with play / stop, small step and big step forward and back, and write the current frame
      into `beam_dict`. Because the frame goes out as a normal 2D beam, the existing `plot
      beam 2D` and `lineout` blocks display and cut it with no new plotting code — the player
      is a *source* block, like `load image`.
      Built on `load_archiver_image()` above: the loader resolves camera name + timestamp to
      a frame, the block owns the cursor, the cache and the buttons. Reuse
      `popover_image_axes_params` for pixel size and units, since archived frames carry no
      calibration either.
      Note the state splits in two: the cursor (camera name, timestamp, step sizes) belongs
      in `config_values` so a saved config reopens on the same frame, while the preloaded
      frames must **not** — they are not JSON-serializable and would bloat every config file.
      - TODO(human): decide the playback and preload mechanism — see the note below.
- [ ] Once the player works on single frames, decide whether the set mode of
      `load_archiver_image()` (a whole window stacked on `time`) gets its own block, so a
      sequence can be averaged, or reduced to a beam-size-over-time curve, rather than only
      watched frame by frame.

### Fixes
- [ ] `Int_to_Efield` `UnboundLocalError` (known bug 1).
- [ ] Remove the stray debug prints (known bug 2). `propagate()` still has a bare
      `print(k_x)` that dumps the whole coordinate array on every call.
- [ ] `fft_1d` silently drops non-dimensional coordinates: it rebuilds `coords` from
      `beam.dims` only, so a scalar `wavelength` attached to a beam is lost through any
      transform. Carry the coordinates that do not depend on the transformed dim.
- [ ] `rescale_coord_da` raises `IndexError: tuple index out of range` on a 0-d (scalar)
      coordinate, because it does `coord.dims[0]`. This makes `propagate()` require
      `wavelength` as a size-1 *dimension* rather than a scalar coordinate — accept both.
- [ ] Single pint registry (known bug 3).
- [ ] Repair or retire the remaining stale test script (known bug 7).
- [ ] Mask non-finite samples in `fit_beam_1D` before `curve_fit` and record how many were
      dropped in `fit_results` (known bug 11). Silently fitting fewer points than were
      handed in is worth reporting, and every archived measurement has gaps.
- [x] Carry `long_name` (not just `units`) onto the fit coordinate in `fit_beam_1D`
      (known bug 13).
- [ ] `fit_beam_1D` drops non-dimensional coordinates: it rebuilds the fit as
      `xr.DataArray(y_fit, coords={dim: x_fit})`, so a `timestamp` coordinate (or a scalar
      `wavelength`) is lost and the fit cannot be plotted against it — `plot_1D` raises
      `KeyError: Coordinate 'timestamp' not found`. Same class as the `fft_1d` gap above.
      Note the fit axis is resampled when `n_points_fit` is given, so a per-sample
      coordinate has to be regenerated on the new axis, not copied.

### Infrastructure
- [ ] Tests are standalone scripts that call `plt.show()`. Run them with
      `MPLBACKEND=Agg` for a non-interactive check, and `PYTHONIOENCODING=utf-8` on
      Windows for unicode output. Consider converting the numeric checks to `pytest`
      asserts (`pytest` is not currently installed) while keeping the plotting scripts as
      demos.


## 6. Discussion

Open design questions, not yet decided — no work items derived from them.

### Splitting `make_pulsed_beam`

It currently does three things in one call. They could be separate library steps:

- `I(x, y) * I(t) -> I(x, y, t)` — possibly a unit-aware generalization of the arithmetic
  pair operator, rather than a pulsed-beam-specific step.
- `I(x, y, t) -> E(x, y, omega)` — the sqrt and the transform onto the absolute frequency
  axis.
- Naming, and where the energy and the wavelength enter. Both are currently arguments of
  the combined function; the energy belongs to an intensity, the wavelength to whatever
  makes the frequency axis absolute.

The first step is now just `combine_beams(beam_xy, beam_t, '*', broadcast=True)`, so it may
not need a function of its own at all. That leaves the transform step and the open question
below.

The naming and the energy/wavelength question stay open here.

### Unifying the two ELI camera png loaders

`load_image_as_dataarray` (`io_image.py`, case `eli_camera`) and
`load_camera_image_from_archiver` (`io_camera_archiver.py`) read the same kind of file:
16-bit pngs written by the same NI camera software, with the same metadata (`MaxValue`,
`Measurements`, ...). Kept separate for now, to be decided.

How they differ:

- **Intensity scaling.** Manually saved pngs are stretched so the peak is exactly 65535, so
  `png / 65535 * MaxValue` gives counts. Archive pngs are stretched in power-of-two steps
  (peak between ~50 % and 100 % of 65535), and `MaxValue` is stuck at ~4092 for some
  cameras (BB-C01, BB-C02, CMP-C91, BL-C85, BL-C87), so the archive loader uses
  `png * Total power / png.sum()` instead.
- **Archive extras.** Shot time from the file name, camera name from the folder, and the
  `camera_config.json` lookup (intensity in % of `full_scale`, calibrated `pixel_size`).

Arguments for unifying: the `Total power` rule should be correct for both kinds of file,
since it only assumes the camera summed the pixels it saved. If so, the `MaxValue` rule in
`io_image` is the weaker one and could give wrong counts for the cameras listed above.
Open check: does a manually saved png carry `Measurements` / `Total power`?

Arguments against: the archive extras mean nothing for a manually saved file, and
`io/__init__.py` keeps one module per data source with no shared code.