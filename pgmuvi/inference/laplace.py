"""Laplace approximation for the hyperparameters of exact GP models.

The functions here are pure: they take a fitted model, work on a float64 copy
of it and leave the original untouched.
"""

import copy
import itertools
import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import gpytorch
import torch
from gpytorch.kernels import (
    GridKernel,
    InducingPointKernel,
    PeriodicKernel,
    SpectralMixtureKernel,
)
from linear_operator.utils.cholesky import psd_safe_cholesky

__all__ = [
    "LaplaceResult",
    "PeriodErrors",
    "laplace_approximation",
    "laplace_period_errors",
]

# A direction is called flat when its 1-sigma width exceeds 1000 times the size
# of the raw parameter (or 1000, if larger), i.e. curvature below 1e-6.
_MIN_CURVATURE = 1e-6
# Largest acceptable distance from the optimum, in nats of the objective.
_MAX_NEWTON_DECREMENT = 0.1


@dataclass(frozen=True)
class LaplaceResult:
    """Gaussian approximation around the fitted hyperparameters.

    Unpacks as ``cov_raw, log_evidence``.

    Attributes
    ----------
    cov_raw : torch.Tensor
        Covariance of the raw trainable parameters, float64, shape ``(d, d)``.
    log_evidence : float
        Laplace estimate of the log evidence.
    slices : dict of str to slice
        Rows of ``cov_raw`` belonging to each parameter, keyed by its name in
        ``model.named_parameters()`` and in that order.
    """

    cov_raw: torch.Tensor
    log_evidence: float
    slices: dict[str, slice]

    def __iter__(self) -> Iterator:
        return iter((self.cov_raw, self.log_evidence))


@dataclass(frozen=True)
class PeriodErrors:
    """Periods of a model and their 1-sigma errors.

    Unpacks as ``period, sigma``.

    Attributes
    ----------
    period, sigma : torch.Tensor
        Periods and errors, float64, one entry per periodic component.
    names : tuple of str
        Parameter each period comes from, e.g.
        ``"covar_module.mixture_means[0]"``.
    """

    period: torch.Tensor
    sigma: torch.Tensor
    names: tuple[str, ...]

    def __iter__(self) -> Iterator:
        return iter((self.period, self.sigma))


class _Call(torch.nn.Module):
    """Expose ``fn(model)`` as a module, as needed by ``functional_call``."""

    def __init__(self, model, fn):
        super().__init__()
        self.model = model
        self.fn = fn

    def forward(self):
        return self.fn(self.model)


def _float64_copy(model, likelihood=None):
    """Copy the model (with its likelihood) to float64, in training mode."""
    # The prediction cache holds non-leaf tensors, which cannot be deep-copied,
    # and is not needed: copy it as None.
    memo = {id(model.prediction_strategy): None}
    work, work_likelihood = copy.deepcopy((model, likelihood), memo)
    if likelihood is not None:
        work.likelihood = work_likelihood
    return work.double().train()


def _flatten(model):
    """Return the raw trainable parameters as a vector, and their slices."""
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("The model has no trainable parameters.")
    slices, start = {}, 0
    for name, param in params.items():
        slices[name] = slice(start, start + param.numel())
        start += param.numel()
    theta = torch.cat([p.detach().reshape(-1) for p in params.values()])
    return theta, slices


def _as_function(model, slices, fn):
    """Turn ``fn(model)`` into a function of the raw parameter vector."""
    named = {id(model.get_parameter(name)): name for name in slices}
    # Every place a trainable parameter is registered, visiting each module once.
    # functional_call(tie_weights=True) would do this, but it does not restore
    # modules registered under two names, as covar_module/sci_kernel are.
    places = {
        f"model.{prefix}.{key}" if prefix else f"model.{key}": (
            slices[named[id(param)]],
            param.shape,
        )
        for prefix, module in model.named_modules()
        for key, param in module.named_parameters(recurse=False)
        if id(param) in named
    }
    wrapper = _Call(model, fn)

    def of_theta(theta):
        params = {k: theta[at].reshape(shape) for k, (at, shape) in places.items()}
        return torch.func.functional_call(wrapper, params, (), tie_weights=False)

    return of_theta


def _log_joint(model, x, y):
    """Total log marginal likelihood plus log prior density, exactly."""
    # trace_mode: without it the RBF and Matern kernels use hand-written
    # backward passes, whose second derivatives are wrong.
    with gpytorch.settings.trace_mode(True):
        output = model.likelihood(model(x))
        chol = psd_safe_cholesky(output.covariance_matrix)
    resid = (y - output.mean).unsqueeze(-1)
    white = torch.linalg.solve_triangular(chol, resid, upper=False)
    log_joint = (
        -0.5 * white.square().sum()
        - chol.diagonal().log().sum()
        - 0.5 * len(y) * math.log(2 * math.pi)
    )
    for _, module, prior, closure, _ in model.named_priors():
        log_joint = log_joint + prior.log_prob(closure(module)).sum()
    return log_joint


def _log_prior_jacobian(model, theta, slices):
    """Log |d(constrained)/d(raw)| over the parameters that have a prior.

    Returns None when a prior is not a density over as many quantities as raw
    parameters it depends on, so that no change of variables exists.
    """
    total = 0.0
    done = torch.zeros(len(theta), dtype=torch.bool, device=theta.device)
    for _, module, _, closure, _ in model.named_priors():
        quantity = _as_function(
            model, slices, lambda _, m=module, c=closure: c(m).reshape(-1)
        )
        jac = torch.autograd.functional.jacobian(quantity, theta)
        # A second prior on a parameter does not add a second Jacobian.
        new = (jac != 0).any(dim=0) & ~done
        block = jac[:, new]
        block = block[(block != 0).any(dim=1)]
        if block.shape[0] != block.shape[1]:
            return None
        total += torch.linalg.slogdet(block).logabsdet.item()
        done |= new
    return total


def _element_names(model, slices):
    """Name every entry of the raw parameter vector."""
    return [
        f"{name}{list(index)}" if index else name
        for name in slices
        for index in itertools.product(*map(range, model.get_parameter(name).shape))
    ]


def laplace_approximation(
    model: gpytorch.models.ExactGP,
    likelihood: gpytorch.likelihoods.Likelihood,
    x: torch.Tensor,
    y: torch.Tensor,
) -> LaplaceResult:
    r"""Approximate the hyperparameter posterior by a Gaussian at the optimum.

    With :math:`\theta` the raw (unconstrained) trainable parameters and
    :math:`\hat\theta` their fitted values, the covariance is the inverse of

    .. math::
        H = -\nabla^2_\theta \left[\log p(y|\theta) + \log \pi(\theta)\right]

    evaluated at :math:`\hat\theta`. Here :math:`\log\pi` is the sum of the
    registered log priors, each evaluated on the quantity it was registered
    on: the objective that ``Lightcurve.fit`` maximises, but summed over the
    data rather than averaged. The evidence is

    .. math::
        \log Z = \log p(y|\hat\theta) + \log p(\hat\theta)
                 + \tfrac{d}{2}\log 2\pi - \tfrac{1}{2}\log\det H .

    Parameters
    ----------
    model : gpytorch.models.ExactGP
        Model at its maximum-likelihood or MAP parameters. Not modified.
    likelihood : gpytorch.likelihoods.Likelihood
        Its Gaussian likelihood. Not modified.
    x, y : torch.Tensor
        Training data in the units the model was fitted in.

    Returns
    -------
    LaplaceResult
        Unpacks as ``cov_raw, log_evidence``.

    Raises
    ------
    NotImplementedError
        For KISS-GP (SKI) and inducing-point kernels: GPyTorch's second
        derivatives of these are silently wrong.
    torch.linalg.LinAlgError
        If the Hessian is not positive definite, or a direction is so flat that
        the data do not constrain it: a parameter at a bound, a component with
        no weight, or a fit that is not at a maximum. The message names the
        parameters involved. Fix them with ``requires_grad_(False)`` to
        condition on their values, or refit.

    Warns
    -----
    UserWarning
        If the objective would still rise by more than 0.1 at the maximum of
        the local quadratic, i.e. the fit has not converged; or if a prior
        admits no change of variables, in which case the evidence is NaN.

    Notes
    -----
    **Priors.** GPyTorch priors are densities over constrained parameters
    :math:`\phi(\theta)`, and the fit maximises them without a Jacobian.
    ``cov_raw`` therefore has no Jacobian term either: adding one would move the
    maximum away from the fitted values. The evidence needs a density over
    :math:`\theta`, so there
    :math:`p(\hat\theta) = \pi(\hat\theta)\,|d\phi/d\theta|`. This equals the
    Laplace evidence computed in the constrained parameters, because at the
    maximum :math:`H` transforms with the same Jacobian.

    **Parameters without a prior** have an implicit flat prior of density 1 in
    raw space. With no priors at all, ``log_evidence`` is the Laplace estimate
    of the likelihood integrated over raw space. That prior is improper, so
    comparing such values between models with different parameters is not
    meaningful.

    **Precision.** Everything is computed in float64 with a dense Cholesky
    factorisation, on a copy of the model, whatever its dtype. The cost is of
    order ``d * n**3``.
    """
    if not isinstance(model, gpytorch.models.ExactGP):
        raise TypeError(
            "laplace_approximation needs an ExactGP with an exact marginal "
            f"likelihood, got {type(model).__name__}."
        )
    if any(isinstance(m, GridKernel | InducingPointKernel) for m in model.modules()):
        raise NotImplementedError(
            "KISS-GP (SKI) and inducing-point kernels are approximations whose "
            "second derivatives GPyTorch does not provide. Use the model without "
            "SKI, with the fitted parameter values."
        )
    work = _float64_copy(model, likelihood)
    x, y = x.detach().double(), y.detach().double()
    work.set_train_data(x, y, strict=False)
    theta, slices = _flatten(work)
    log_joint = _as_function(work, slices, lambda m: _log_joint(m, x, y))

    value, grad = torch.autograd.functional.vjp(log_joint, theta)
    hess = -torch.autograd.functional.hessian(log_joint, theta)
    hess = 0.5 * (hess + hess.T)

    # Work in units of each parameter's size, so that "flat" has a meaning.
    size = theta.abs().clamp_min(1.0)
    scaled = hess * size * size.unsqueeze(-1)
    if not torch.isfinite(scaled).all():
        raise torch.linalg.LinAlgError("The Hessian contains NaN or infinity.")
    curvature, directions = torch.linalg.eigh(scaled)
    if curvature[0] < _MIN_CURVATURE:
        names = _element_names(work, slices)
        worst = directions[:, 0].abs()
        involved = [names[i] for i in worst.argsort(descending=True) if worst[i] > 0.3]
        raise torch.linalg.LinAlgError(
            f"The Hessian has {int((curvature < _MIN_CURVATURE).sum())} negative or "
            f"flat direction(s); the worst has curvature {curvature[0]:.3g} and "
            f"involves {', '.join(involved)}. The Laplace approximation does not "
            "exist here: refit, or freeze these parameters with "
            "requires_grad_(False)."
        )

    chol = torch.linalg.cholesky(scaled)
    cov_raw = torch.cholesky_inverse(chol) * size * size.unsqueeze(-1)
    log_det = 2 * (chol.diagonal().log().sum() - size.log().sum())

    decrement = 0.5 * (grad @ cov_raw @ grad).item()
    if decrement > _MAX_NEWTON_DECREMENT:
        warnings.warn(
            "The model is not at a maximum of its objective: the log posterior "
            f"would rise by about {decrement:.2g}. Train for longer before "
            "relying on the Laplace approximation.",
            UserWarning,
            stacklevel=2,
        )

    log_jacobian = _log_prior_jacobian(work, theta, slices)
    if log_jacobian is None:
        warnings.warn(
            "A prior acts on a different number of quantities than the raw "
            "parameters they depend on, so it is not a density over them; "
            "log_evidence is NaN.",
            UserWarning,
            stacklevel=2,
        )
        log_jacobian = math.nan
    log_evidence = (
        value.item()
        + log_jacobian
        + 0.5 * len(theta) * math.log(2 * math.pi)
        - 0.5 * log_det.item()
    )
    return LaplaceResult(cov_raw, log_evidence, slices)


def _periods(model):
    """Collect the time-axis periods of all periodic kernels, with names."""
    periods, names = [], []
    for name, module in model.named_modules():
        if isinstance(module, SpectralMixtureKernel):
            parameter = "mixture_means"
            values = 1 / module.mixture_means[..., 0].reshape(-1)
        elif isinstance(module, PeriodicKernel):
            parameter = "period_length"
            values = module.period_length[..., 0].reshape(-1)
        else:
            continue
        if module.active_dims is not None and module.active_dims[0] != 0:
            continue  # acts on wavelength, not time
        periods.append(values)
        names += [f"{name}.{parameter}[{i}]" for i in range(len(values))]
    if not periods:
        raise ValueError("The model has no spectral-mixture or periodic kernel.")
    return torch.cat(periods), tuple(names)


def laplace_period_errors(
    model: gpytorch.models.ExactGP,
    laplace: LaplaceResult,
    *,
    scale: float = 1.0,
) -> PeriodErrors:
    r"""Propagate a Laplace covariance to 1-sigma errors on the periods.

    Periods are the inverse of the time-axis ``mixture_means`` of
    spectral-mixture kernels and the ``period_length`` of periodic kernels. The
    error is :math:`\sigma_P^2 = J C J^T` with ``J`` the derivative of the period
    with respect to the raw parameters, through the constraint transform.

    Parameters
    ----------
    model : gpytorch.models.ExactGP
        The model given to :func:`laplace_approximation`, with the same
        parameter values. Not modified.
    laplace : LaplaceResult
        Result of :func:`laplace_approximation` for that model.
    scale : float, optional
        Factor from the model's time units to data units, applied to periods
        and errors, by default 1. For a ``Lightcurve`` with
        ``xtransform="minmax"`` this is the time baseline.

    Returns
    -------
    PeriodErrors
        Unpacks as ``period, sigma``. A period whose parameter was frozen has
        an error of zero.

    Notes
    -----
    The error is linear and symmetric in period. It is not reliable when it is
    not small compared with the period, and it describes one mode only: it
    says nothing about aliases.
    """
    work = _float64_copy(model)
    theta, slices = _flatten(work)
    if slices != laplace.slices:
        raise ValueError(
            "The trainable parameters of the model do not match those of the "
            "Laplace result."
        )
    period, names = _periods(work)
    jac = torch.autograd.functional.jacobian(
        _as_function(work, slices, lambda m: _periods(m)[0]), theta
    )
    variance = ((jac @ laplace.cov_raw) * jac).sum(dim=-1)
    return PeriodErrors(
        period=period.detach() * scale,
        sigma=variance.sqrt() * abs(scale),
        names=names,
    )
