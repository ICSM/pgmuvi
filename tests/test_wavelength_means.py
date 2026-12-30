"""Wavelength means and the linear wavelength kernel use physical wavelength."""

import warnings

import gpytorch
import pytest
import torch

from pgmuvi.gps import (
    AchromaticGPModel,
    CustomLinearConstantMean,
    CustomQuadConstantMean,
    DustMean,
    PowerLawMean,
    PowerLawMeanGPModel,
    WavelengthDependentGPModel,
)
from pgmuvi.lightcurve import Lightcurve, MinMax, RobustZScore, Transformer, ZScore
from pgmuvi.transforms import (
    configure_wavelength_coordinate,
    inverse_y_parameter,
    transform_y_parameter,
    y_parameter_kind,
)

BANDS = torch.tensor([0.5, 0.8, 1.2, 2.2], dtype=torch.float64)
TRANSFORMS = [None, "minmax", "zscore", "robust_zscore"]
TRANSFORMERS = [MinMax, ZScore, RobustZScore]

POWER_LAW = {"offset": 3.0, "weight": 2.0, "exponent": -1.3}
DUST = {"offset": 1.0, "log_amplitude": 1.5, "log_tau": -0.4, "log_alpha": 0.3}


def power_law(wavelength):
    return 3.0 + 2.0 * wavelength**-1.3


def dust(wavelength):
    tau, alpha = torch.tensor([-0.4, 0.3], dtype=torch.float64).exp()
    return 1.0 + torch.tensor(1.5).double().exp() * torch.exp(-tau * wavelength**-alpha)


def make_x(n=40):
    """Times near MJD 58000 and randomly chosen bands, in physical units."""
    time = 58000.0 + torch.sort(300 * torch.rand(n, dtype=torch.float64)).values
    band = torch.cat([torch.arange(4), torch.randint(0, 4, (n - 4,))])
    return torch.stack([time, BANDS[band]], dim=1)


def make_lc(xtransform=None, ytransform=None, mean=power_law):
    x = make_x()
    y = mean(x[:, 1]) + 0.3 * torch.sin(2 * torch.pi * x[:, 0] / 60)
    yerr = torch.full_like(y, 0.05)
    lc = Lightcurve(x, y, yerr=yerr, xtransform=xtransform, ytransform=ytransform)
    return lc


def set_mean(lc, values):
    """Set mean parameters in data units."""
    lc.set_hypers(
        {
            f"mean_module.{name}": torch.as_tensor(value, dtype=torch.float64)
            for name, value in values.items()
        }
    )


def mean_in_data_units(lc, x):
    """Evaluate the mean function of the model at physical ``x``."""
    lc.model.double()
    x = x if lc.xtransform is None else lc.xtransform.transform(x)
    mean = lc.model.mean_module(x).detach()
    return mean if lc.ytransform is None else lc.ytransform.inverse(mean)


@pytest.mark.parametrize("transformer", TRANSFORMERS)
@pytest.mark.parametrize(
    ("mean_class", "values", "formula"),
    [(PowerLawMean, POWER_LAW, power_law), (DustMean, DUST, dust)],
)
def test_mean_on_transformed_input_is_the_law_on_physical_wavelength(
    mean_class, values, formula, transformer
):
    x = make_x()
    xtransform = transformer()
    x_transformed = xtransform.transform(x)
    mean = mean_class().double()
    mean.initialize(**values)
    configure_wavelength_coordinate(mean, xtransform, x_transformed)
    torch.testing.assert_close(mean(x_transformed), formula(x[:, 1]))
    # and again on physical input, once the coordinate is reset
    configure_wavelength_coordinate(mean, None, x)
    torch.testing.assert_close(mean(x), formula(x[:, 1]))


@pytest.mark.parametrize("ytransform", TRANSFORMS)
@pytest.mark.parametrize("xtransform", TRANSFORMS)
@pytest.mark.parametrize(
    ("model", "values", "formula"),
    [
        ("2DPowerLaw", POWER_LAW, power_law),
        ("2DPowerLawMean", POWER_LAW, power_law),
        ("2DDust", DUST, dust),
        ("2DDustMean", DUST, dust),
    ],
)
def test_mean_in_data_units_does_not_depend_on_the_transforms(
    model, values, formula, xtransform, ytransform
):
    lc = make_lc(xtransform, ytransform)
    lc.set_model(model, num_mixtures=1)
    lc.model.double()
    set_mean(lc, values)
    # The bands, and a wavelength and a time that are not in the data
    x = torch.stack([torch.full((5,), 57000.0).double(), torch.cat(
        [BANDS, torch.tensor([3.4], dtype=torch.float64)])], dim=1)
    torch.testing.assert_close(mean_in_data_units(lc, x), formula(x[:, 1]))


@pytest.mark.parametrize("model", ["2DPowerLawSKI", "2DDustSKI"])
def test_ski_variants_use_physical_wavelength(model):
    values, formula = (DUST, dust) if "Dust" in model else (POWER_LAW, power_law)
    lc = make_lc("minmax", "zscore")
    lc.set_model(model, num_mixtures=1, grid_size=[50, 10])
    lc.model.double()
    set_mean(lc, values)
    x = lc.xdata
    torch.testing.assert_close(mean_in_data_units(lc, x), formula(x[:, 1]))


@pytest.mark.parametrize("xtransform", ["minmax", "zscore"])
@pytest.mark.parametrize("model", ["2DPowerLawMean", "2DDustMean"])
def test_fit_with_a_transform_is_finite_and_follows_the_bands(model, xtransform):
    formula = dust if "Dust" in model else power_law
    lc = make_lc(xtransform, "zscore", mean=formula)
    period = 60 / lc.xtransform.inverse(torch.ones(1), shift=False)[0, 0].item()
    lc.set_model(model, time_kernel_type="quasi_periodic", period=period)
    lc.fit(training_iter=400, lr=0.03, stop=None)
    pars = lc.get_parameters()
    assert all(torch.isfinite(value).all() for value in pars.values())
    x = torch.stack([torch.full_like(BANDS, 58100.0), BANDS], dim=1)
    fitted = mean_in_data_units(lc, x)
    # The mean spans more than 1.5 units from band to band
    assert (fitted - formula(BANDS)).abs().max() < 0.1


def test_buffers_follow_the_dtype_and_are_in_the_state_dict():
    lc = make_lc("minmax")
    lc.set_model("2DPowerLawMean")
    mean = lc.model.mean_module
    assert mean.wavelength_origin.item() == 0.5
    assert mean.wavelength_scale.item() == pytest.approx(1.7)
    assert "mean_module.wavelength_origin" in lc.model.state_dict()
    lc.model.to(torch.float32)
    assert mean.wavelength_scale.dtype == torch.float32
    assert mean(lc._xdata_transformed.float()).dtype == torch.float32


def test_model_instance_is_configured_for_the_light_curve():
    lc = make_lc("minmax")
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = WavelengthDependentGPModel(
        lc._xdata_transformed, lc._ydata_transformed, likelihood, mean_module="dust"
    )
    lc.set_model(model)
    assert model.mean_module.wavelength_origin.item() == 0.5


def hand_set(mean_class, origin=0.44, scale=4.06):
    mean = mean_class()
    mean.initialize(wavelength_origin=origin, wavelength_scale=scale)
    return mean


def coordinate_warnings(call):
    """Run ``call`` and return its warnings about the wavelength coordinate.

    Not ``pytest.warns``: it re-emits the unrelated warnings of a fit on exit, and
    on Python 3.15 a NumPy DeprecationWarning then fails the test.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    ours = []
    for item in record:
        if "wavelength_origin" in str(item.message):
            assert (item.category, item.filename) == (UserWarning, __file__)
            ours.append(str(item.message))
    return ours


def coordinate(lc):
    mean = lc.model.mean_module
    return mean.wavelength_origin.item(), mean.wavelength_scale.item()


def without_bluest_band(lc):
    """The same data from 0.8 to 2.2, with a newly fitted min-max transform."""
    keep = lc.xdata[:, 1] > 0.6
    return Lightcurve(
        lc.xdata[keep], lc.ydata[keep], yerr=lc.yerr[keep], xtransform="minmax"
    )


@pytest.mark.parametrize("call", ["set_model", "fit"])
@pytest.mark.parametrize("xtransform", [None, "minmax"])
@pytest.mark.parametrize("mean_class", [PowerLawMean, DustMean])
def test_overwriting_the_wavelength_coordinate_warns(mean_class, xtransform, call):
    lc = make_lc(xtransform)
    mean = hand_set(mean_class)
    model = "2DWavelengthDependent"
    if call == "set_model":
        messages = coordinate_warnings(lambda: lc.set_model(model, mean_module=mean))
    else:
        messages = coordinate_warnings(
            lambda: lc.fit(model=model, mean_module=mean, training_iter=2)
        )
    assert len(messages) == 1
    assert "were 0.44 and 4.06" in messages[0]
    expected = (0.0, 1.0) if xtransform is None else (0.5, 1.7)
    assert coordinate(lc) == pytest.approx(expected)


@pytest.mark.parametrize("source", ["state_dict", "by hand"])
@pytest.mark.parametrize(
    ("model", "values", "formula"),
    [("2DPowerLawMean", POWER_LAW, power_law), ("2DDustMean", DUST, dust)],
)
def test_fit_corrects_the_coordinate_of_an_existing_model(
    model, values, formula, source
):
    other = make_lc("minmax")
    lc = without_bluest_band(other)
    lc.set_model(model)
    if source == "state_dict":
        other.set_model(model)
        # the noise has one entry per point, so only the mean is loaded
        lc.model.mean_module.load_state_dict(other.model.mean_module.state_dict())
    else:
        lc.model.mean_module.initialize(wavelength_origin=0.5, wavelength_scale=1.7)
    assert coordinate(lc) == pytest.approx((0.5, 1.7))
    messages = coordinate_warnings(lambda: lc.fit(training_iter=1))
    assert len(messages) == 1
    assert coordinate(lc) == pytest.approx((0.8, 1.4))
    lc.model.double()
    set_mean(lc, values)
    torch.testing.assert_close(
        mean_in_data_units(lc, lc.xdata), formula(lc.xdata[:, 1])
    )


@pytest.mark.parametrize("xtransform", TRANSFORMS)
@pytest.mark.parametrize("mean_module", ["power_law", "dust"])
def test_no_warning_in_ordinary_use(mean_module, xtransform):
    lc = make_lc(xtransform)
    model = "2DWavelengthDependent"
    kwargs = {"mean_module": mean_module, "wavelength_scaling": "linear"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        lc.set_model(model, **kwargs)
        lc.fit(training_iter=2)
        lc.fit(training_iter=2)
        lc.fit(model=model, training_iter=2, **kwargs)
        # the same instance again, also after a change of dtype
        lc.set_model(lc.model)
        lc.float()
        lc.fit(training_iter=2)
        lc.set_model(lc.model)
        lc.double()
        lc.fit(training_iter=2)
        lc.set_model(model, **kwargs)


@pytest.mark.parametrize("xtransform", TRANSFORMS)
@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("select_bands", (["0.8", "1.2", "2.2"],), {}),
        ("drop_bands", (["0.5"],), {}),
        ("filter_variable_bands", (), {"fvar_min": 1e-3}),
        ("filter_well_sampled_bands", (), {}),
    ],
)
def test_no_warning_when_a_child_is_fitted(method, args, kwargs, xtransform):
    x = make_x(160)  # enough points per band for the sampling check
    lc = Lightcurve(
        x,
        power_law(x[:, 1]) + torch.sin(x[:, 0] / 10),
        yerr=torch.full((len(x),), 0.05, dtype=torch.float64),
        xtransform=xtransform,
        band=[str(wavelength) for wavelength in x[:, 1].tolist()],
    )
    lc.set_model("2DPowerLawMean")
    lc.fit(training_iter=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the statistics of small bands
        child = getattr(lc, method)(*args, **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        child.fit(model="2DPowerLawMean", training_iter=2)
        lc.fit(training_iter=2)


def test_fit_rebinds_a_discarded_instance_to_the_current_transform():
    lc = make_lc("minmax")
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = PowerLawMeanGPModel(
        lc._xdata_transformed, lc._ydata_transformed, likelihood
    )
    lc.set_model(model)
    assert coordinate(lc) == pytest.approx((0.5, 1.7))

    # Replace the data and the transform by hand, and discard the model
    keep = lc.xdata[:, 1] > 0.6
    x, y, yerr = lc.xdata[keep], lc.ydata[keep], lc.yerr[keep]
    lc.xtransform = MinMax()
    lc.xdata, lc.ydata, lc.yerr = x, y, yerr
    lc.model = None
    assert len(coordinate_warnings(lambda: lc.fit(training_iter=1))) == 1
    assert lc.model is model
    assert coordinate(lc) == pytest.approx((0.8, 1.4))
    lc.model.double()
    set_mean(lc, POWER_LAW)
    torch.testing.assert_close(
        mean_in_data_units(lc, lc.xdata), power_law(lc.xdata[:, 1])
    )


def test_non_positive_wavelength():
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="positive physical wavelengths"):
        PowerLawMean()(x)
    # exp(-tau / λ^alpha) has a limit of zero, so the dust law is clamped
    assert DustMean()(x)[0].item() == 0.0


class LogTransform(Transformer):
    def transform(self, data, shift=True, **kwargs):
        return data.log()

    def inverse(self, data, shift=True, **kwargs):
        return data.exp()


def test_non_affine_transform_is_rejected_only_if_wavelength_is_needed():
    lc = make_lc(LogTransform())
    lc.set_model("2DSeparable")
    with pytest.raises(ValueError, match="not affine"):
        lc.set_model("2DPowerLawMean")


def test_degenerate_scale_is_rejected():
    x = make_x()
    x[:, 1] = 0.5
    xtransform = MinMax()
    x_transformed = xtransform.transform(x)
    with pytest.raises(ValueError, match="scale of 0"):
        configure_wavelength_coordinate(PowerLawMean(), xtransform, x_transformed)


@pytest.mark.parametrize("xtransform", TRANSFORMS)
def test_linear_scaling_variance_is_quadratic_in_physical_wavelength(xtransform):
    lc = make_lc(xtransform)
    lc.set_model("2DWavelengthDependent", wavelength_scaling="linear")
    lc.model.double()
    x = torch.stack([torch.full_like(BANDS, 58100.0), BANDS], dim=1)
    later = x + torch.tensor([100.0, 0.0], dtype=torch.float64)
    if lc.xtransform is not None:
        x, later = lc.xtransform.transform(x), lc.xtransform.transform(later)
    prior = lc.model.covar_module(x).to_dense().detach()
    assert prior[0, 0] > 0
    torch.testing.assert_close(prior.diagonal() / prior[0, 0], (BANDS / 0.5) ** 2)
    # the lazy diagonal takes another path than the dense matrix
    torch.testing.assert_close(
        lc.model.covar_module(x, diag=True).detach(), prior.diagonal()
    )
    # time enters only through the time kernel: the variance is stationary ...
    torch.testing.assert_close(
        lc.model.covar_module(later).to_dense().detach(), prior
    )
    # ... and the linear factor is proportional to the product of wavelengths
    linear = lc.model.covar_module.kernels[1]
    factor = linear(x, later).to_dense().detach()
    torch.testing.assert_close(factor / factor[0, 0], torch.outer(BANDS, BANDS) / 0.25)


@pytest.mark.parametrize("scaling", ["constant", "linear"])
@pytest.mark.parametrize("xtransform", [None, "minmax"])
def test_time_correlation_in_a_band_is_that_of_the_time_kernel(xtransform, scaling):
    lc = make_lc(xtransform)
    lc.set_model("2DWavelengthDependent", wavelength_scaling=scaling)
    lc.model.double()
    time = torch.tensor([58100.0, 58105.0, 58140.0], dtype=torch.float64)
    x = torch.stack([time, torch.full_like(time, 1.2)], dim=1)
    x = x if xtransform is None else lc.xtransform.transform(x)
    prior = lc.model.covar_module(x).to_dense().detach()
    time_kernel = lc.model.covar_module.kernels[0](x).to_dense().detach()
    torch.testing.assert_close(
        prior / prior[0, 0], time_kernel / time_kernel[0, 0], rtol=1e-6, atol=0.0
    )


def achromatic(**kwargs):
    torch.manual_seed(0)
    x = make_x()
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    return AchromaticGPModel(x, power_law(x[:, 1]), likelihood, **kwargs)


def test_achromatic_uses_the_mean_it_is_given():
    mean = CustomLinearConstantMean()
    assert achromatic(mean_module=mean).mean_module is mean
    assert isinstance(achromatic(mean_module="dust").mean_module, DustMean)
    assert isinstance(achromatic().mean_module, gpytorch.means.ConstantMean)
    with pytest.raises(ValueError, match="Unsupported mean_module"):
        achromatic(mean_module="no such mean")


def test_achromatic_through_the_light_curve():
    lc = make_lc("minmax")
    lc.set_model("2DAchromatic", mean_module="power_law")
    lc.model.double()
    set_mean(lc, POWER_LAW)
    torch.testing.assert_close(
        mean_in_data_units(lc, lc.xdata), power_law(lc.xdata[:, 1])
    )


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("likelihood.noise_covar.noise", "variance"),
        ("mean_module.constant", "level"),
        ("mean_module.raw_constant", "level"),
        ("mean_module.offset", "level"),
        ("mean_module.bias", "level"),
        ("mean_module.weight", "amplitude"),
        ("mean_module.log_amplitude", "log_amplitude"),
        ("mean_module.exponent", "dimensionless"),
        ("mean_module.log_tau", "dimensionless"),
        ("mean_module.log_alpha", "dimensionless"),
        ("mean_module.weights", "slope"),
        ("mean_module.wavelength_slope", "slope"),
    ],
)
def test_parameter_kind(name, kind):
    assert y_parameter_kind(name) == kind


def test_transformed_parameters_known_values():
    """y in [10, 14] and x columns in [0, 100] and [1, 3], scaled to [0, 1]."""
    ytransform, xtransform = MinMax(), MinMax()
    ytransform.transform(torch.tensor([10.0, 14.0], dtype=torch.float64))
    xtransform.transform(
        torch.tensor([[0.0, 1.0], [100.0, 3.0]], dtype=torch.float64)
    )

    def check(name, value, expected):
        value = torch.tensor(value, dtype=torch.float64)
        expected = torch.tensor(expected, dtype=torch.float64)
        got = transform_y_parameter(name, value, ytransform, xtransform)
        torch.testing.assert_close(got, expected)
        back = inverse_y_parameter(name, got, ytransform, xtransform)
        torch.testing.assert_close(back, value)

    check("mean_module.offset", [11.0], [0.25])
    check("mean_module.weight", [2.0], [0.5])
    check("mean_module.log_amplitude", [0.0], [-1.3862943611198906])
    check("mean_module.exponent", [-2.0], [-2.0])
    check("mean_module.weights", [[0.04], [2.0]], [[1.0], [1.0]])  # LinearMean
    check("mean_module.weights", [2.0, 2.0], [1.0, 2.0])  # λ and λ²
    check("mean_module.wavelength_slope", 2.0, 1.0)


def mean_cases():
    linear_1d = {"weights": [[0.01]], "bias": [2.0]}
    linear_2d = {"weights": [[0.01], [-1.5]], "bias": [2.0]}
    separable = "2DWavelengthDependent"
    return [
        ("1D", {}, {"constant": 2.0}),
        ("1DLinear", {}, linear_1d),
        ("1DLinearQuasiPeriodic", {}, linear_1d),
        ("2D", {}, {"constant": 2.0}),
        ("2DLinear", {}, linear_2d),
        ("2DPowerLaw", {}, POWER_LAW),
        ("2DDust", {}, DUST),
        (separable, {"mean_module": "constant"}, {"constant": 2.0}),
        (separable, {"mean_module": "linear"}, {"wavelength_slope": 0.7, "bias": 2.0}),
        (separable, {"mean_module": "quad"}, {"weights": [0.7, -0.2], "bias": 2.0}),
        (separable, {"mean_module": "power_law"}, POWER_LAW),
        (separable, {"mean_module": "dust"}, DUST),
    ]


@pytest.mark.parametrize("ytransform", TRANSFORMS)
@pytest.mark.parametrize("xtransform", TRANSFORMS)
@pytest.mark.parametrize(("model", "kwargs", "values"), mean_cases())
def test_set_then_get_returns_the_same_values(
    model, kwargs, values, xtransform, ytransform
):
    lc = make_lc(xtransform, ytransform)
    if model.startswith("1D"):
        lc = Lightcurve(
            lc.xdata[:, 0], lc.ydata, xtransform=xtransform, ytransform=ytransform
        )
    lc.set_model(model, num_mixtures=1, **kwargs)
    lc.model.double()
    set_mean(lc, values)
    pars = lc.get_parameters()
    names = {name for name in pars if name.startswith("mean_module.")}
    assert names == {f"mean_module.{name}" for name in values}
    for name, value in values.items():
        expected = torch.as_tensor(value, dtype=torch.float64).flatten()
        torch.testing.assert_close(pars[f"mean_module.{name}"].flatten(), expected)


@pytest.mark.parametrize("xtransform", TRANSFORMS)
@pytest.mark.parametrize("mean", ["linear", "quad", "2DLinear"])
def test_slopes_are_per_data_unit_from_the_transform_origin(mean, xtransform):
    """The bias is the level where the transformed input is zero."""
    lc = make_lc(xtransform, "zscore")
    if mean == "2DLinear":
        lc.set_model(mean, num_mixtures=1)
        values = {"weights": [0.01, -1.5], "bias": 2.0}  # flat, one per column
    else:
        lc.set_model("2DWavelengthDependent", mean_module=mean)
        key = "weights" if mean == "quad" else "wavelength_slope"
        values = {key: [0.7, -0.2] if mean == "quad" else 0.7, "bias": 2.0}
    lc.model.double()
    set_mean(lc, values)
    origin = torch.zeros(1, 2, dtype=torch.float64)
    if lc.xtransform is not None:
        origin = lc.xtransform.inverse(origin)
    time, wavelength = (lc.xdata - origin).T
    expected = {
        "linear": 2.0 + 0.7 * wavelength,
        "quad": 2.0 + 0.7 * wavelength - 0.2 * wavelength**2,
        "2DLinear": 2.0 + 0.01 * time - 1.5 * wavelength,
    }[mean]
    torch.testing.assert_close(mean_in_data_units(lc, lc.xdata), expected)


def test_quad_mean_class_is_the_one_with_flat_weights():
    """`weights` of LinearMean and of the quadratic mean differ by their shape."""
    assert CustomQuadConstantMean().weights.shape == (2,)
    assert gpytorch.means.LinearMean(2).weights.shape == (2, 1)
