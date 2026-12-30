# Changelog

Entries are added by the PR that makes the change; roadmap item numbers refer to `docs/dev/roadmap.md`.

## Unreleased

### Added
- `rng=` on `MultibandLSWithSignificance.false_alarm_probability` and `fap_rng=` on `Lightcurve.fit_LS` make bootstrap and phase-scramble FAPs reproducible, including with `n_jobs>1`; one child generator is spawned per Monte Carlo sample. `numpy>=1.25` is now required (`Generator.spawn`). Without `rng` they draw from the global `np.random` state as before (1.3).

### Changed
- The test runner is pytest (`python -m pytest -n auto`); `tests/tests.py` was split into topic files; `unittest discover` still runs the `TestCase` classes but misses the plain-function tests, the per-test seeding and the warning filter; use `python -m pytest` (1.3).
- CI runs on pull requests and pushes to `main`: tests with CPU torch wheels, `ruff check` pinned to 0.16.9 (no auto-fix commits), and a strict Sphinx build (`make -C docs html-strict`) that fails on warnings; `pip install -e .[dev]` installs the same ruff. Docstrings and notebooks were tidied so that the strict build passes (1.2).
- `pgmuvi.Lightcurve` is exported from the top-level package (1.1).
- `pyro`, `arviz` and `xarray` are optional (`pip install "pgmuvi[mcmc]"`) and imported only when `Lightcurve.mcmc()` or its result methods run; `seaborn` is no longer a dependency (1.1).
- Lower bounds declared for `numpy`, `torch`, `gpytorch`, `astropy`, `scipy`, `matplotlib`; `arviz<1` in the `mcmc` extra because `az.from_pyro` was removed in arviz 1.x (1.1).
- The bundled Betelgeuse light curve moved to `pgmuvi/datasets/AlfOriAAVSO_Vband.csv`, reachable as `pgmuvi.datasets.get_path("AlfOriAAVSO_Vband.csv")`, and is now included in wheels (1.1).

- With a `ytransform`, `yerr` is only rescaled, no longer shifted by the minimum, mean or median of `y`. The noise given to the likelihood was wrong before, so fits that used `ytransform` with `yerr` change: for the Betelgeuse light curve with a 0.05 mag error the likelihood assumed 0.13 mag (`"minmax"`) or 0.54 mag (`"zscore"`), and now assumes 0.05 mag. `variance=True` divides by the squared scale (1.5).
- `plot()` and `to_table()` give the predicted mean and confidence bounds in the units of the data instead of in transformed units (1.5).
- The noise in `set_hypers`, `set_constraint` and `get_parameters` is converted between data and transformed units as a variance (squared scale, no shift) (1.5).
- `filter_well_sampled_bands` and `filter_variable_bands` return light curves that keep the transforms and the name of the original; `filter_variable_bands` also keeps the band labels (1.5).
- `PowerLawMean` and `DustMean` are evaluated on physical wavelength when the light curve has an `xtransform`, so `exponent`, `log_tau` and `log_alpha` have the units of the data. Before, they were evaluated on the transformed wavelength: in seeded synthetic 4-band fits the `"2DPowerLawMean"` model stopped with a NaN error with `"minmax"` and `"zscore"`, and `"2DDustMean"` ran but returned other parameters (`alpha` 0.47 with `"minmax"` and 2.9 with `"zscore"` for a true 1.3; now 1.29 and 1.28). A transform that is not affine in wavelength is rejected for these models. Fits without an `xtransform` do not change (1.6).
- `wavelength_scaling="linear"` gives a prior variance proportional to the square of the physical wavelength, for every `xtransform`. Before, the linear factor was evaluated on transformed inputs, and both it and the wavelength correlation also acted on time, so these fits change with and without an `xtransform` (1.6).
- `set_hypers` and `get_parameters` convert each parameter of the mean by its meaning instead of shifting all of them like `y`: amplitudes (`weight`, `log_amplitude`) are only scaled, `exponent`, `log_tau` and `log_alpha` are left alone, and slopes (`weights`, `wavelength_slope`) use the scales of `y` and `x`. For the Betelgeuse light curve and `"1DLinear"` with `"minmax"` on both axes the reported slope was 0.79 and is now 3.7e-5 mag/day, the slope of the fitted mean. The `bias` is the level at the origin of the transformed `x`, not at `x = 0`; for the quadratic mean the linear coefficient is also the slope at that origin, so both depend on the `xtransform` (1.6).
- The `state_dict` has new entries: `wavelength_origin` and `wavelength_scale` for each `PowerLawMean`, `DustMean` and linear wavelength kernel, and, with `wavelength_scaling="linear"`, also `active_dims` for the two wavelength kernels (`covar_module.kernels.1` and `.2`). The entries of kernels appear again under `sci_kernel`. A `state_dict` saved without them does not load with `strict=True` (1.6).
- `Lightcurve.set_model` and every `Lightcurve.fit` set `wavelength_origin` and `wavelength_scale` from the `xtransform` of the light curve (0 and 1 without one). They warn when this replaces other values, set by hand, loaded from a `state_dict` or set by another light curve, unless the old values are the defaults 0 and 1. Use a separate mean instance for each light curve: sharing one between a light curve without a transform and one with changes the first model without a warning. After loading a `state_dict` from another light curve, call `set_model(lc.model)` or `fit` before predicting or plotting: until then the loaded values are used (1.6).
- `PowerLawMean` raises a `ValueError` for a wavelength that is not positive, instead of returning infinity or NaN (1.6).
- `ZScore` keeps its `mean` and `sd` with the reduced dimension (shape `(1,)` or `(1, n_columns)`), as the other transforms do; a `state_dict` saved with the old shapes does not load (1.5).

### Deprecated
- The transform name `"robust_score"`; use `"robust_zscore"` (1.5).
- `pgmuvi.models` emits a `DeprecationWarning`; import model classes from `pgmuvi.gps` (1.1).

### Removed
- `setup.py` (the build is `pyproject.toml` only) and the unmaintained `pgmuvi/test_script.py` (1.1).

### Fixed
- `plot()`, `to_table()` (1D) and `get_periods()` (2D) no longer crash with the z-score transforms (1.5).
- 2D plots with an `xtransform` evaluated the model at the untransformed wavelength (1.5).
- `set_hypers` rescales every column of 2D mixture means and scales for all transforms; before, the wavelength column was never rescaled and the time column only under `"minmax"` (1.5).
- `fit(use_best_band_init=True)` with an `xtransform` places the initial wavelength frequency inside the bounds of the mixture means, an octave from them where the interval allows. Before, it usually fell outside them and the fit raised. The bounds themselves are still shared between time and wavelength (1.5).
- `Lightcurve.transform_y` applied the x transform (1.5).
- `AchromaticGPModel` (`"2DAchromatic"`) ignored `mean_module`; it now accepts the same names and instances as `WavelengthDependentGPModel`, with a constant mean by default as before (1.6).
- `examples/separable_kernels_2d.py` imported a kernel class that no longer exists; it now uses `make_quasi_periodic_kernel` (1.1).
