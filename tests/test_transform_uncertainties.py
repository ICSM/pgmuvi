"""Uncertainties, predictions and hyperparameters through the data transforms."""

import warnings

import matplotlib
import numpy as np
import pytest
import torch
from astropy.table import Table
from gpytorch.constraints import Interval, Positive

from pgmuvi import transforms
from pgmuvi.initialization import interior_frequency, seed_wavelength_frequency
from pgmuvi.lightcurve import (
    Lightcurve,
    MinMax,
    RobustZScore,
    Transformer,
    ZScore,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRANSFORMERS = [MinMax, ZScore, RobustZScore]
PERIOD = 20.0
SIGMA = 0.1


def expected_scale(name, y):
    """Scale of each transform computed with numpy, independently of pgmuvi."""
    y = np.asarray(y)
    if name is MinMax:
        return y.max() - y.min()
    if name is ZScore:
        return y.std(ddof=1)
    # torch.median is the lower of the two middle values
    med = np.sort(y)[(len(y) - 1) // 2]
    return np.sort(np.abs(y - med))[(len(y) - 1) // 2]


def make_1d(transformer=None, offset=100.0, amplitude=5.0, yerr=True, **kwargs):
    gen = torch.Generator().manual_seed(1)
    t = (torch.rand(40, dtype=torch.float64, generator=gen) * 100).sort().values
    noise = SIGMA * torch.randn(40, dtype=torch.float64, generator=gen)
    y = offset + amplitude * torch.sin(2 * np.pi * t / PERIOD) + noise
    if transformer is not None:
        kwargs = {"xtransform": transformer(), "ytransform": transformer(), **kwargs}
    err = torch.linspace(0.5, 1.5, 40, dtype=torch.float64) * SIGMA
    return Lightcurve(t, y, yerr=err if yerr else None, **kwargs)


def make_2d(transformer=None, yerr=True, **kwargs):
    """Three bands, whose mean levels and amplitudes scale with wavelength."""
    gen = torch.Generator().manual_seed(2)
    t = (torch.rand(40, dtype=torch.float64, generator=gen) * 100).sort().values
    t = t.repeat(3)
    wl = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64).repeat_interleave(40)
    y = 100 + wl * torch.sin(2 * np.pi * t / PERIOD)
    y = y + SIGMA * torch.randn(120, dtype=torch.float64, generator=gen)
    if transformer is not None:
        kwargs = {"xtransform": transformer(), "ytransform": transformer(), **kwargs}
    return Lightcurve(
        torch.stack([t, wl], dim=1),
        y,
        yerr=torch.full_like(y, SIGMA) if yerr else None,
        band=np.repeat(["a", "b", "c"], 40),
        **kwargs,
    )


def fit_from_truth(lc, model, freqs):
    """Two training steps from good hyperparameters: enough to follow the data."""
    lc.fit(
        model=model,
        num_mixtures=1,
        training_iter=2,
        miniter=2,
        lr=1e-3,
        guess={
            "covar_module.mixture_means": torch.as_tensor(freqs, dtype=torch.float64),
        },
    )


# --- pure functions -------------------------------------------------------


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_uncertainty_and_variance_are_scaled_not_shifted(transformer):
    y = torch.tensor([90.0, 97.0, 100.0, 104.0, 120.0], dtype=torch.float64)
    sigma = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float64)
    tr = transformer()
    tr.transform(y)
    scale = expected_scale(transformer, y)

    out = transforms.transform_uncertainty(sigma, tr)
    torch.testing.assert_close(out, sigma / scale)
    torch.testing.assert_close(tr.inverse(out, shift=False), sigma)

    var = transforms.transform_variance(sigma**2, tr)
    torch.testing.assert_close(var, out**2)
    torch.testing.assert_close(transforms.inverse_variance(var, tr), sigma**2)


def test_no_transform_is_the_identity():
    values = torch.tensor([1.0, 2.0])
    for func in (
        transforms.transform_uncertainty,
        transforms.transform_variance,
        transforms.inverse_variance,
        transforms.inverse_values,
    ):
        assert func(values, None) is values


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_uncertainty_never_fits_the_transform(transformer):
    tr = transformer()
    with pytest.raises(RuntimeError, match="not been fitted"):
        transforms.transform_uncertainty(torch.tensor([0.1, 0.2]), tr)
    assert not list(tr.buffers())


def test_transform_without_inverse_is_rejected_with_a_reason():
    class Log(Transformer):
        def transform(self, data, **kwargs):
            return torch.log(data)

    y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    with pytest.raises(TypeError, match="must be affine"):
        Lightcurve(y, y, yerr=0.1 * y, ytransform=Log())


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_columns_are_scaled_separately(transformer):
    data = torch.tensor([[0.0, 5.0], [1.0, 25.0], [4.0, 95.0]], dtype=torch.float64)
    tr = transformer()
    tr.transform(data)
    out = transforms.transform_uncertainty(torch.ones_like(data), tr)
    for col in range(2):
        scale = expected_scale(transformer, data[:, col])
        np.testing.assert_allclose(out[:, col], 1 / scale)


# --- Lightcurve: uncertainties --------------------------------------------


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_yerr_is_invariant_under_affine_change_of_units(transformer):
    lc = make_1d(transformer)
    scaled = Lightcurve(
        lc.xdata, 3 * lc.ydata - 700, yerr=3 * lc.yerr, ytransform=transformer()
    )
    scale = expected_scale(transformer, lc.ydata)
    torch.testing.assert_close(lc._yerr_transformed, lc.yerr / scale)
    torch.testing.assert_close(scaled._yerr_transformed, lc._yerr_transformed)


@pytest.mark.parametrize("variance", [False, True])
def test_likelihood_noise_is_variance_in_transformed_units(variance):
    lc = make_1d(ZScore)
    stored = lc.yerr.clone()
    if variance:
        lc.yerr = stored**2
    lc.set_likelihood(variance=variance)
    expected = (stored / lc.ydata.std()) ** 2
    torch.testing.assert_close(lc.likelihood.noise, expected)


def test_transform_y_uses_the_y_transform():
    lc = make_1d(xtransform="minmax", ytransform="zscore")
    torch.testing.assert_close(lc.transform_y(lc.ydata), lc._ydata_transformed)
    # No x transform must not turn the y transform into a no-op returning None
    lc = make_1d(ytransform="minmax")
    torch.testing.assert_close(lc.transform_y(lc.ydata), lc._ydata_transformed)


# --- Lightcurve: hyperparameters ------------------------------------------


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_noise_hyperparameter_is_a_variance(transformer):
    lc = make_1d(transformer, yerr=False)
    lc.set_model("1D", num_mixtures=1)
    noise = torch.tensor([0.25], dtype=torch.float64)
    mean = torch.tensor(101.0, dtype=torch.float64)
    lc.set_hypers(
        {"likelihood.noise_covar.noise": noise, "mean_module.constant": mean}
    )
    expected = 0.25 / expected_scale(transformer, lc.ydata) ** 2
    assert lc.likelihood.noise.item() == pytest.approx(expected, rel=1e-5)
    pars = lc.get_parameters()
    key = next(k for k in pars if "noise" in k)
    assert pars[key].item() == pytest.approx(0.25, rel=1e-5)
    assert pars["mean_module.constant"].item() == pytest.approx(101.0, rel=1e-5)


def test_noise_constraint_is_scaled_and_stays_positive():
    lc = make_1d(ZScore, yerr=False)
    lc.set_model("1D", num_mixtures=1)
    lc.set_constraint({"noise": Interval(0.01, 4.0)})
    var = lc.ydata.var().item()
    constraint = lc.likelihood.noise_covar.raw_noise_constraint
    assert constraint.lower_bound.item() == pytest.approx(0.01 / var, rel=1e-5)
    assert constraint.upper_bound.item() == pytest.approx(4.0 / var, rel=1e-5)
    lc.set_constraint({"noise": Positive()})
    constraint = lc.likelihood.noise_covar.raw_noise_constraint
    assert constraint.lower_bound.item() == 0.0


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_2d_frequencies_are_scaled_per_column(transformer):
    lc = make_2d(transformer)
    lc.set_model("2D", num_mixtures=1)
    lc.set_hypers(
        {"covar_module.mixture_means": torch.tensor([[1 / PERIOD, 0.5]])}
    )
    got = lc.model.covar_module.mixture_means.detach().flatten()
    for col, freq in enumerate([1 / PERIOD, 0.5]):
        scale = expected_scale(transformer, lc.xdata[:, col])
        assert got[col].item() == pytest.approx(freq * scale, rel=1e-5)
    assert lc.get_periods()[0].flatten()[0].item() == pytest.approx(PERIOD, rel=1e-5)


@pytest.mark.parametrize("name", ["minmax", "zscore"])
def test_best_band_init_works_with_a_transform(name):
    """The raw wavelength frequency used to fall outside the transformed bounds."""
    lc = make_2d(xtransform=name)
    lc.fit(
        model="2D", num_mixtures=1, training_iter=2, miniter=2, use_best_band_init=True
    )
    freq = 1 / lc.get_periods()[0].flatten()[0].item()
    assert abs(freq - 1 / PERIOD) < 1 / 100  # the resolution of a 100 d baseline


# --- Lightcurve: predictions ----------------------------------------------


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_1d_plot_and_table_are_in_data_units(transformer):
    lc = make_1d(transformer)
    fit_from_truth(lc, "1D", [1 / PERIOD])

    fig = lc.plot(save=False, n_pred=200)
    ax = fig.axes[0]
    curve = ax.lines[0].get_ydata()
    band = ax.collections[0].get_paths()[0].vertices[:, 1]
    plt.close(fig)
    assert 94 < curve.min() < 97
    assert 103 < curve.max() < 106
    assert 85 < band.min() < curve.min()
    assert curve.max() < band.max() < 115

    tab = lc.to_table()
    y = lc.ydata.numpy()
    mean = tab["y_pred_mean_obs"][0]
    lower, upper = tab["y_pred_lower_obs"][0], tab["y_pred_upper_obs"][0]
    assert np.sqrt(np.mean((mean - y) ** 2)) < 3 * SIGMA
    # the bounds are mean +/- 2 sigma, and sigma is at least the measurement error
    np.testing.assert_allclose(upper - mean, mean - lower, rtol=1e-3)
    assert np.all((upper - lower) / 4 > 0.99 * lc.yerr.numpy())
    assert 94 < tab["y_pred_mean"][0].min() < 97


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_2d_plot_is_in_data_units_and_at_the_right_wavelength(transformer):
    lc = make_2d(transformer)
    fit_from_truth(lc, "2D", [[1 / PERIOD, 0.75]])
    figs = lc.plot(save=False, n_pred=200)
    assert len(figs) == 3
    for fig, wl in zip(figs, [1.0, 2.0, 3.0], strict=True):
        x, curve = fig.axes[0].lines[0].get_data()
        # amplitude is equal to the wavelength, so a wrong wavelength shows up
        truth = 100 + wl * np.sin(2 * np.pi * x / PERIOD)
        assert np.median(np.abs(curve - truth)) < 0.25
    plt.close("all")


# --- derived light curves --------------------------------------------------


@pytest.mark.parametrize("transformer", TRANSFORMERS)
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [("filter_well_sampled_bands", {}), ("filter_variable_bands", {"fvar_min": 1e-3})],
)
def test_filters_carry_transforms_name_and_band(method, kwargs, transformer):
    lc = make_2d(transformer, name="star")
    lc.ydata[:40] = 100.0  # band "a" is constant ...
    keep = torch.ones(120, dtype=torch.bool)
    keep[2:40] = False  # ... and has two points
    lc = Lightcurve(
        lc.xdata[keep],
        lc.ydata[keep],
        yerr=lc.yerr[keep],
        band=lc.band[keep.numpy()],
        xtransform=transformer(),
        ytransform=transformer(),
        name="star",
    )
    before = {k: v.clone() for k, v in lc.state_dict().items() if "transform." in k}
    child = getattr(lc, method)(**kwargs)
    assert child.xtransform is lc.xtransform
    assert child.ytransform is lc.ytransform
    assert child.name == "star"
    assert list(child.band) == ["b"] * 40 + ["c"] * 40
    # Same units as the parent, whose transform was not fitted again
    torch.testing.assert_close(child._ydata_transformed, lc._ydata_transformed[2:])
    torch.testing.assert_close(child._yerr_transformed, lc._yerr_transformed[2:])
    assert before
    for key, value in before.items():
        assert torch.equal(lc.state_dict()[key], value)


def test_band_extraction_has_no_transforms():
    lc = make_2d(MinMax)._get_best_sampled_band_lc()
    assert lc.xtransform is None
    assert lc.ytransform is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ["minmax", "zscore", "robust_zscore"])
@pytest.mark.parametrize(
    "wavelengths",
    [(0.5, 0.6, 0.7), (0.55, 1.25, 2.2), (3.6, 4.5, 8.0), (0.4, 0.9, 1.6, 2.2, 5.0)],
)
def test_best_band_wavelength_seed_is_trainable(wavelengths, name, dtype):
    """On a bound the raw parameter is infinite and the frequency never trains."""
    t = torch.linspace(0, 100, 40, dtype=dtype).repeat(len(wavelengths))
    wl = torch.tensor(wavelengths, dtype=dtype).repeat_interleave(40)
    y = wl * torch.sin(2 * np.pi * t / PERIOD) + SIGMA * torch.randn_like(t)
    x = torch.stack([t, wl], dim=1)
    lc = Lightcurve(x, y, yerr=torch.full_like(y, SIGMA), xtransform=name)
    seeds = []
    set_hypers = lc.set_hypers

    def record(hypers):
        set_hypers(hypers)
        seeds.append(lc.model.covar_module.raw_mixture_means.detach().clone())

    lc.set_hypers = record
    lc.fit(
        model="2D", num_mixtures=1, training_iter=5, miniter=5, use_best_band_init=True
    )
    raw = lc.model.covar_module.raw_mixture_means.detach()
    assert torch.isfinite(seeds[0]).all()
    assert torch.isfinite(raw).all()
    assert (raw[..., 1] - seeds[0][..., 1]).abs().item() > 1e-3


@pytest.mark.parametrize("transformer", TRANSFORMERS)
def test_wavelength_seed_inside_the_bounds_is_left_alone(transformer):
    """Frequencies scale with the transform; they are not shifted by it."""
    gen = torch.Generator().manual_seed(3)
    x = torch.rand(50, 2, dtype=torch.float64, generator=gen) * 40 + 1000
    xtransform = transformer()
    xtransform.transform(x)
    freqs = torch.tensor([[0.05, 0.3], [0.2, 0.3]], dtype=torch.float64)
    in_model_units = 1 / xtransform.transform(1 / freqs, shift=False)
    wide = Interval(in_model_units[0, 1].item() / 8, in_model_units[0, 1].item() * 8)
    torch.testing.assert_close(
        seed_wavelength_frequency(freqs, wide, xtransform), freqs
    )
    above = Interval(in_model_units[0, 1].item() * 3, in_model_units[0, 1].item() * 99)
    out = seed_wavelength_frequency(freqs, above, xtransform)
    torch.testing.assert_close(out[:, 0], freqs[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(out[:, 1], 6 * freqs[:, 1])


def test_best_band_seed_without_a_transform_is_only_clamped(monkeypatch):
    """Without an xtransform the seed stays as it was (per-column bounds: 1.7)."""
    calls = []
    monkeypatch.setattr(
        "pgmuvi.lightcurve.seed_wavelength_frequency",
        lambda *args, **kwargs: calls.append(args) or args[0],
    )
    for name in (None, "minmax"):
        lc = make_2d(xtransform=name)
        lc.fit(
            model="2D",
            num_mixtures=1,
            training_iter=2,
            miniter=2,
            use_best_band_init=True,
        )
    assert len(calls) == 1 and calls[0][2] is not None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    ("lower", "upper", "freq", "expected"),
    [
        (1.0, 1e6, 1.0, 2.0),  # on the lower bound
        (1.0, 1e6, 1e-3, 2.0),  # below it
        (1.0, 1e6, 30.0, 30.0),  # inside: unchanged
        (1.0, 1e6, 1e7, 5e5),  # above the upper bound
        (1.0, 2.25, 1.0, 1.5),  # narrow interval: middle in log frequency
        (0.0, np.inf, 0.3, 0.3),
    ],
)
def test_interior_frequency(lower, upper, freq, expected, dtype):
    out = interior_frequency(torch.tensor([freq], dtype=dtype), lower, upper)
    assert out.dtype == dtype
    assert out.item() == pytest.approx(expected, rel=1e-6)
    raw = Interval(lower, upper).inverse_transform(out) if upper < np.inf else out
    assert torch.isfinite(raw).all()


# --- transform names --------------------------------------------------------


def test_robust_zscore_name():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        lc = make_1d(xtransform="robust_zscore", ytransform="robust_zscore")
    assert isinstance(lc.xtransform, RobustZScore)
    assert isinstance(lc.ytransform, RobustZScore)


@pytest.mark.parametrize("axis", ["xtransform", "ytransform"])
def test_robust_score_is_deprecated_at_the_callers_line(axis):
    x = torch.arange(5, dtype=torch.float64)
    with pytest.warns(DeprecationWarning, match="robust_zscore") as record:
        lc = Lightcurve(x, x**2, **{axis: "robust_score"})
    assert isinstance(getattr(lc, axis), RobustZScore)
    assert record[0].filename == __file__


@pytest.mark.parametrize("loader", ["from_csv", "from_table", "concat"])
def test_robust_score_warning_through_the_loaders(loader, tmp_path):
    kwargs = {"ytransform": "robust_score"}
    table = Table({"x": np.arange(5.0), "y": np.arange(5.0) ** 2})
    path = tmp_path / "lc.csv"
    table.write(path, format="ascii.csv")
    with pytest.warns(DeprecationWarning, match="robust_zscore") as record:
        if loader == "from_csv":
            lc = Lightcurve.from_csv(path, xcol="x", ycol="y", **kwargs)
        elif loader == "from_table":
            lc = Lightcurve.from_table(table, xcol="x", ycol="y", **kwargs)
        else:
            parts = [make_2d().select_bands([b]) for b in ("a", "b")]
            lc = Lightcurve.concat(parts, **kwargs)
    assert isinstance(lc.ytransform, RobustZScore)
    ours = [w for w in record if "robust_zscore" in str(w.message)]
    assert [w.filename for w in ours] == [__file__]
