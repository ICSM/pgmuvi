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
- `examples/separable_kernels_2d.py` imported a kernel class that no longer exists; it now uses `make_quasi_periodic_kernel` (1.1).
