"""Tests of the Laplace approximation against independent references."""

import copy
import math

import gpytorch
import numpy as np
import pytest
import torch
from scipy.integrate import trapezoid
from scipy.stats import lognorm

from pgmuvi import Lightcurve
from pgmuvi.gps import MaternGPModel, QuasiPeriodicGPModel, SpectralMixtureGPModel
from pgmuvi.inference import laplace_approximation, laplace_period_errors

DOUBLE = torch.float64


def softplus(r):
    return np.logaddexp(0.0, r)


def log_normal(resid, cov):
    """Log density of a zero-mean multivariate normal."""
    chol = np.linalg.cholesky(cov)
    white = np.linalg.solve(chol, resid)
    log_det = 2 * np.log(np.diag(chol)).sum()
    return -0.5 * (white @ white + log_det + len(resid) * math.log(2 * math.pi))


def draw_gp(x, cov, noise, seed=1):
    """Draw y ~ N(0, cov + noise)."""
    rng = np.random.default_rng(seed)
    total = cov + noise * np.eye(len(x))
    return rng.multivariate_normal(np.zeros(len(x)), total)


def maximise(model, likelihood, x, y):
    """Bring a float64 model to the maximum of GPyTorch's own objective."""
    model.double().train()
    model.set_train_data(x, y, strict=False)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    optimizer = torch.optim.LBFGS(
        [p for p in model.parameters() if p.requires_grad],
        max_iter=500,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-14,
    )

    def closure():
        optimizer.zero_grad()
        loss = -mll(model(x), y) * len(y)
        loss.backward()
        return loss

    optimizer.step(closure)
    model.zero_grad()


def raw_vector(model):
    return torch.cat(
        [p.detach().reshape(-1) for p in model.parameters() if p.requires_grad]
    )


def finite_difference_hessian(fn, theta, step=1e-3):
    """Fourth-order-accurate central differences of a scalar function."""
    d = len(theta)
    eye = np.eye(d) * step

    def second(i, j, h):
        a, b = eye[i] * h, eye[j] * h
        return (
            fn(theta + a + b)
            - fn(theta + a - b)
            - fn(theta - a + b)
            + fn(theta - a - b)
        ) / (4 * (step * h) ** 2)

    return np.array(
        [
            [(4 * second(i, j, 1) - second(i, j, 2)) / 3 for j in range(d)]
            for i in range(d)
        ]
    )


@pytest.fixture
def spectral_mixture():
    """One-component spectral mixture, fitted to a draw from itself."""
    x = np.sort(np.random.default_rng(2).uniform(0, 40, 80))
    tau = x[:, None] - x
    cov = np.exp(-2 * (math.pi * tau * 0.03) ** 2) * np.cos(2 * math.pi * tau * 0.25)
    y = draw_gp(x, cov, 0.05)
    x, y = torch.tensor(x), torch.tensor(y)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = SpectralMixtureGPModel(x, y, likelihood, num_mixtures=1).double()
    model.covar_module.register_prior(
        "mixture_means_prior",
        gpytorch.priors.LogNormalPrior(-1.0, 1.0),
        "mixture_means",
    )
    model.covar_module.mixture_means = 0.25
    model.covar_module.mixture_scales = 0.03
    model.covar_module.mixture_weights = 1.0
    likelihood.noise = 0.05
    maximise(model, likelihood, x, y)
    return model, likelihood, x, y


def test_hessian_matches_finite_differences_of_numpy_objective(spectral_mixture):
    model, likelihood, x, y = spectral_mixture
    tau = x.numpy()[:, None] - x.numpy()
    names = [name for name, _ in model.named_parameters()]

    def negative_log_joint(theta):
        raw = dict(zip(names, theta, strict=True))
        noise = softplus(raw["likelihood.noise_covar.raw_noise"]) + 1e-4
        weight = softplus(raw["covar_module.raw_mixture_weights"])
        freq = softplus(raw["covar_module.raw_mixture_means"])
        width = softplus(raw["covar_module.raw_mixture_scales"])
        cov = weight * np.exp(-2 * (math.pi * tau * width) ** 2)
        cov = cov * np.cos(2 * math.pi * tau * freq) + noise * np.eye(len(x))
        log_like = log_normal(y.numpy() - raw["mean_module.raw_constant"], cov)
        return -log_like - lognorm(s=1.0, scale=math.exp(-1.0)).logpdf(freq)

    result = laplace_approximation(model, likelihood, x, y)
    assert list(result.slices) == names
    expected = finite_difference_hessian(negative_log_joint, raw_vector(model).numpy())
    hessian = np.linalg.inv(result.cov_raw.numpy())
    np.testing.assert_allclose(hessian, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("model_class", [MaternGPModel, QuasiPeriodicGPModel])
def test_hessian_for_kernels_with_handwritten_gradients(model_class):
    # GPyTorch's fast path for RBF and Matern kernels has a backward pass that
    # autograd differentiates incorrectly.
    x = np.sort(np.random.default_rng(3).uniform(0, 20, 60))
    lag = np.abs(x[:, None] - x)
    cov = (1 + math.sqrt(3) * lag / 5) * np.exp(-math.sqrt(3) * lag / 5)
    if model_class is QuasiPeriodicGPModel:
        cov = np.exp(-2 * np.sin(math.pi * lag / 4) ** 2 - 0.5 * (lag / 12) ** 2)
    x, y = torch.tensor(x), torch.tensor(draw_gp(x, cov, 0.02))
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    args = {"period": 4.0} if model_class is QuasiPeriodicGPModel else {}
    model = model_class(x, y, likelihood, **args)
    maximise(model, likelihood, x, y)
    cov_raw, _ = laplace_approximation(model, likelihood, x, y)

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    params = list(model.parameters())

    def objective(theta):
        torch.nn.utils.vector_to_parameters(torch.tensor(theta), params)
        with torch.no_grad():
            return -mll(model(x), y).item() * len(y)

    expected = finite_difference_hessian(objective, raw_vector(model).numpy())
    np.testing.assert_allclose(
        np.linalg.inv(cov_raw.numpy()), expected, rtol=1e-3, atol=1e-3
    )


class ScaledRBF(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


@pytest.mark.parametrize("n", [120, 480])
@pytest.mark.parametrize("with_priors", [False, True])
def test_evidence_matches_numerical_integration(with_priors, n):
    # Two free parameters, a lengthscale small enough that the Jacobian of the
    # softplus is far from 1.
    noise = 0.01
    x = np.linspace(0, n / 4, n)
    sq = (x[:, None] - x) ** 2
    xt = torch.tensor(x)
    yt = torch.tensor(draw_gp(x, 0.5 * np.exp(-0.5 * sq / 0.4**2), noise))
    likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        torch.full((len(x),), noise, dtype=DOUBLE)
    )
    model = ScaledRBF(xt, yt, likelihood).double()
    kernel = model.covar_module
    if with_priors:
        prior = gpytorch.priors.LogNormalPrior(0.0, 1.0)
        kernel.register_prior("outputscale_prior", prior, "outputscale")
        kernel.base_kernel.register_prior("lengthscale_prior", prior, "lengthscale")
    maximise(model, likelihood, xt, yt)
    cov_raw, log_evidence = laplace_approximation(model, likelihood, xt, yt)

    def log_like(scale, lengths):
        # Batched over lengths; the same formula as log_normal.
        lengths = torch.tensor(lengths)[:, None, None]
        cov = scale * torch.exp(-0.5 * torch.tensor(sq) / lengths**2)
        chol = torch.linalg.cholesky(cov + noise * torch.eye(len(x), dtype=DOUBLE))
        white = torch.linalg.solve_triangular(
            chol, yt.expand(len(lengths), -1).unsqueeze(-1), upper=False
        )
        log_det = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        const = len(x) * math.log(2 * math.pi)
        return (-0.5 * (white.square().sum((-2, -1)) + log_det + const)).numpy()

    centre, sigma = raw_vector(model).numpy(), cov_raw.diagonal().sqrt().numpy()
    raw = [np.linspace(c - 7 * s, c + 7 * s, 31) for c, s in zip(centre, sigma)]
    scale, length = softplus(raw[0]), softplus(raw[1])
    logp = np.array([log_like(a, length) for a in scale])
    axes = raw
    if with_priors:
        # A proper prior: integrate over the constrained parameters themselves,
        # so the reference knows nothing about raw parameters.
        logp += lognorm(s=1).logpdf(scale)[:, None] + lognorm(s=1).logpdf(length)
        axes = [scale, length]
    peak = logp.max()
    inner = trapezoid(np.exp(logp - peak), axes[1], axis=1)
    expected = peak + math.log(trapezoid(inner, axes[0]))

    # The Laplace error is O(1/n): over several seeds it is at most 6/n here.
    # Leaving out the Jacobian would shift the result by 2.
    assert log_evidence == pytest.approx(expected, abs=12 / n)


def test_period_error_matches_sampling(spectral_mixture):
    model, likelihood, x, y = spectral_mixture
    result = laplace_approximation(model, likelihood, x, y)
    period, sigma = laplace_period_errors(model, result)
    draws = np.random.default_rng(4).multivariate_normal(
        raw_vector(model).numpy(), result.cov_raw.numpy(), size=100_000
    )
    column = result.slices["covar_module.raw_mixture_means"].start
    samples = 1 / softplus(draws[:, column])
    low, high = np.percentile(samples, [15.865, 84.135])
    assert period.item() == pytest.approx(np.median(samples), rel=2e-3)
    assert sigma.item() == pytest.approx((high - low) / 2, rel=0.02)

    scaled = laplace_period_errors(model, result, scale=365.25)
    assert scaled.sigma.item() == pytest.approx(365.25 * sigma.item())
    assert scaled.period.item() == pytest.approx(365.25 * period.item())
    assert scaled.names == ("covar_module.mixture_means[0]",)


@pytest.mark.parametrize(("n", "noise"), [(60, 0.1), (240, 0.1), (60, 0.02)])
def test_period_error_of_a_sinusoid(n, noise):
    # A spectral mixture of negligible width is a sinusoid of free amplitude and
    # phase, for which sigma_f = sqrt(6 / n) * noise / (pi * T * A).
    baseline, freq = 20.0, 0.4
    x = torch.linspace(0, baseline, n, dtype=DOUBLE)
    y = torch.sin(2 * math.pi * freq * x + 0.3) + noise * torch.randn(n, dtype=DOUBLE)
    likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
        torch.full((n,), noise**2, dtype=DOUBLE)
    )
    model = SpectralMixtureGPModel(x, y, likelihood, num_mixtures=1).double()
    kernel = model.covar_module
    kernel.mixture_means, kernel.mixture_weights = freq, 0.5
    kernel.mixture_scales = 1e-6
    kernel.raw_mixture_scales.requires_grad_(False)
    maximise(model, likelihood, x, y)
    result = laplace_approximation(model, likelihood, x, y)
    period, sigma = laplace_period_errors(model, result)
    expected = math.sqrt(6 / n) * noise / (math.pi * baseline) / freq**2
    assert sigma.item() == pytest.approx(expected, rel=0.1)
    assert abs(period.item() - 1 / freq) < 4 * sigma.item()


def test_away_from_the_maximum(spectral_mixture):
    model, likelihood, x, y = spectral_mixture
    cov_raw, _ = laplace_approximation(model, likelihood, x, y)
    index = 0  # the noise
    with torch.no_grad():
        likelihood.noise_covar.raw_noise += cov_raw[index, index].sqrt()
    with pytest.warns(UserWarning, match="not at a maximum"):
        laplace_approximation(model, likelihood, x, y)
    model.covar_module.mixture_means = 0.4
    with pytest.raises(torch.linalg.LinAlgError, match="negative or flat"):
        laplace_approximation(model, likelihood, x, y)


def test_prior_that_is_not_a_density_over_its_parameters(spectral_mixture):
    # One quantity, two raw parameters: there is no change of variables.
    model, likelihood, x, y = spectral_mixture
    model.covar_module.register_prior(
        "product_prior",
        gpytorch.priors.NormalPrior(0.0, 1.0),
        lambda m: m.mixture_scales * m.mixture_weights,
    )
    maximise(model, likelihood, x, y)
    with pytest.warns(UserWarning, match="log_evidence is NaN"):
        cov_raw, log_evidence = laplace_approximation(model, likelihood, x, y)
    assert math.isnan(log_evidence)
    assert torch.isfinite(cov_raw).all()


def test_flat_direction_is_an_error_naming_the_parameters():
    # Only the product of the two output scales of a separable model matters.
    t = torch.linspace(0, 20, 30).repeat(2)
    band = torch.tensor([1.0, 2.0]).repeat_interleave(30)
    y = torch.sin(t) * band + 0.1 * torch.randn(60)
    lc = Lightcurve(torch.stack([t, band], dim=1), y)
    lc.set_model("2DSeparable")
    x, y = lc._xdata_transformed.double(), lc._ydata_transformed.double()
    maximise(lc.model, lc.likelihood, x, y)
    with pytest.raises(torch.linalg.LinAlgError, match="raw_outputscale"):
        laplace_approximation(lc.model, lc.likelihood, x, y)


def test_ski_is_refused():
    x = torch.linspace(0, 10, 30)
    lc = Lightcurve(x, torch.sin(x))
    lc.set_model("1DSKI", num_mixtures=1)
    with pytest.raises(NotImplementedError, match="SKI"):
        laplace_approximation(lc.model, lc.likelihood, x, torch.sin(x))


def test_float32_model_is_untouched_and_gives_the_float64_result(spectral_mixture):
    model, likelihood, x, y = spectral_mixture
    expected = laplace_approximation(model, likelihood, x, y)
    model.float().eval()
    x32, y32 = x.float(), y.float()
    model.set_train_data(x32, y32, strict=False)
    model(x32[:5]).variance.sum()  # fills the prediction cache
    cache = model.prediction_strategy
    before = copy.deepcopy(model.state_dict())
    params = dict(model.named_parameters())

    result = laplace_approximation(model, likelihood, x32, y32)
    laplace_period_errors(model, result)

    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(before[k].dtype == after[k].dtype for k in before)
    assert all(params[k] is p for k, p in model.named_parameters())
    assert all(p.grad is None for p in params.values())
    assert model.train_inputs[0].dtype == torch.float32
    assert not model.training
    assert model.prediction_strategy is cache
    assert result.cov_raw.dtype == torch.float64
    torch.testing.assert_close(result.cov_raw, expected.cov_raw, rtol=1e-3, atol=1e-6)


def test_2d_model_from_set_model():
    t = torch.sort(torch.rand(80) * 30)[0]
    band = torch.tensor([1.0, 2.0]).repeat(40)
    y = torch.sin(2 * math.pi * t / 5) + 0.1 * torch.randn(80)
    lc = Lightcurve(torch.stack([t, band], dim=1), y, yerr=torch.full((80,), 0.1))
    lc.set_model("2D", num_mixtures=1)
    lc.set_default_priors()
    x, y = lc._xdata_transformed.double(), lc._ydata_transformed.double()
    lc.model.double()
    lc.model.covar_module.mixture_means = torch.tensor([[[0.2, 0.3]]])
    lc.model.covar_module.mixture_scales = torch.tensor([[[0.01, 0.1]]])
    maximise(lc.model, lc.likelihood, x, y)
    result = laplace_approximation(lc.model, lc.likelihood, x, y)
    period, sigma = laplace_period_errors(lc.model, result)
    assert math.isfinite(result.log_evidence)
    assert period.shape == (1,)
    assert period.item() == pytest.approx(5, abs=0.3)
    assert 0 < sigma.item() < 0.5
