"""Pure functions that carry uncertainties and predictions through a transform.

An affine transform maps ``y`` to ``(y - shift) / scale``. Values and confidence
bounds use the shift and the scale; standard deviations use only the scale, and
variances its square. Hyperparameters of the mean follow the rule for their name,
:func:`y_parameter_kind`. The functions work with any object that has the
``inverse(data, shift=True)`` method of ``pgmuvi.lightcurve.Transformer``, and
with ``None``, which means "no transform".
"""

import math
import sys
import warnings
from typing import Any

import torch

_DEPRECATED_NAMES = {"robust_score": "robust_zscore"}

# Mean-function parameters that are not a level; see ``y_parameter_kind``.
_MEAN_PARAMETER_KINDS = {
    "weight": "amplitude",  # PowerLawMean
    "log_amplitude": "log_amplitude",  # DustMean
    "exponent": "dimensionless",  # PowerLawMean
    "log_tau": "dimensionless",  # DustMean
    "log_alpha": "dimensionless",  # DustMean
    "weights": "slope",  # LinearMean, CustomQuadConstantMean
    "wavelength_slope": "slope",  # CustomLinearConstantMean
}


def resolve_transform_name(name: str, stacklevel: int = 3) -> str:
    """Return the current name of a transform, warning if ``name`` is an old one.

    Parameters
    ----------
    name : str
        Transform name as given by the user.
    stacklevel : int, default 3
        Passed to :func:`warnings.warn`; 3 is the caller of the calling function.

    Returns
    -------
    str
        The current name; names that are not deprecated are returned unchanged.
    """
    if name not in _DEPRECATED_NAMES:
        return name
    new_name = _DEPRECATED_NAMES[name]
    warnings.warn(
        f"The transform name {name!r} is deprecated and will be removed in the "
        f"next release; use {new_name!r}.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    return new_name


def resolve_transform_kwargs(kwargs: dict, stacklevel: int = 4) -> dict:
    """Return ``kwargs`` with deprecated transform names replaced.

    For the loaders that pass their keyword arguments on to the ``Lightcurve``
    constructor, so that the warning lands on the caller of the loader.

    Parameters
    ----------
    kwargs : dict
        Keyword arguments; ``xtransform`` and ``ytransform`` are looked at if
        they are strings.
    stacklevel : int, default 4
        Passed to :func:`warnings.warn`; 4 is the caller of the calling function.

    Returns
    -------
    dict
        A new dictionary.
    """
    # A loop, not a comprehension: before Python 3.12 a comprehension has its own
    # frame, which would shift the stacklevel of the warning by one.
    resolved = dict(kwargs)
    for key in ("xtransform", "ytransform"):
        if isinstance(resolved.get(key), str):
            resolved[key] = resolve_transform_name(resolved[key], stacklevel)
    return resolved


def _scale_like(values: torch.Tensor, transform: Any) -> torch.Tensor:
    """Return the size of one transformed unit in data units, shaped as ``values``.

    The scale is read from ``inverse``, which never fits the transform.
    ``transform(..., shift=False)`` would fit an unfitted one on ``values``.
    """
    try:
        scale = transform.inverse(torch.ones_like(values), shift=False)
    except AttributeError as err:
        raise RuntimeError(
            f"{type(transform).__name__} has not been fitted. Set the data it "
            "applies to before the uncertainties."
        ) from err
    except NotImplementedError as err:
        raise TypeError(
            f"{type(transform).__name__} has no scale to apply: the transform "
            "must be affine and implement inverse(data, shift=False)."
        ) from err
    return scale.abs()


def transform_uncertainty(sigma: torch.Tensor, transform: Any = None) -> torch.Tensor:
    """Transform standard deviations: divide by the scale, never shift.

    Parameters
    ----------
    sigma : torch.Tensor
        Standard deviations in data units.
    transform : Transformer, optional
        Fitted affine transform of the data. ``None`` returns ``sigma``.

    Returns
    -------
    torch.Tensor
        Standard deviations in transformed units.

    Raises
    ------
    RuntimeError
        If the transform has not been fitted.
    TypeError
        If the transform does not implement ``inverse``.
    """
    if transform is None:
        return sigma
    return sigma / _scale_like(sigma, transform)


def transform_variance(variance: torch.Tensor, transform: Any = None) -> torch.Tensor:
    """Transform variances: divide by the squared scale.

    Parameters
    ----------
    variance : torch.Tensor
        Variances in squared data units.
    transform : Transformer, optional
        Fitted affine transform of the data. ``None`` returns ``variance``.

    Returns
    -------
    torch.Tensor
        Variances in squared transformed units.
    """
    if transform is None:
        return variance
    return variance / _scale_like(variance, transform) ** 2


def inverse_variance(variance: torch.Tensor, transform: Any = None) -> torch.Tensor:
    """Return transformed variances to squared data units.

    Parameters
    ----------
    variance : torch.Tensor
        Variances in squared transformed units.
    transform : Transformer, optional
        Fitted affine transform of the data. ``None`` returns ``variance``.

    Returns
    -------
    torch.Tensor
        Variances in squared data units.
    """
    if transform is None:
        return variance
    return variance * _scale_like(variance, transform) ** 2


def inverse_values(values: torch.Tensor, transform: Any = None) -> torch.Tensor:
    """Return transformed values (means, samples, bounds) to data units.

    Parameters
    ----------
    values : torch.Tensor
        Values in transformed units.
    transform : Transformer, optional
        Fitted transform of the data. ``None`` returns ``values``.

    Returns
    -------
    torch.Tensor
        Values in data units.
    """
    return values if transform is None else transform.inverse(values)


def prediction_in_data_units(
    prediction: Any, transform: Any = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the mean and confidence bounds of a prediction in data units.

    The bounds are inverted as values, with the shift, not as widths.

    Parameters
    ----------
    prediction : gpytorch.distributions.MultivariateNormal
        Predictive distribution in transformed units.
    transform : Transformer, optional
        Fitted, increasing transform of the data.

    Returns
    -------
    tuple of torch.Tensor
        ``(mean, lower, upper)``; the bounds are at two standard deviations.
    """
    lower, upper = prediction.confidence_region()
    return (
        inverse_values(prediction.mean, transform),
        inverse_values(lower, transform),
        inverse_values(upper, transform),
    )


def y_parameter_kind(name: str) -> str:
    """Return how a hyperparameter with ``y`` units responds to a transform.

    Parameters
    ----------
    name : str
        Full parameter name, such as ``"mean_module.exponent"``. Only the last
        component matters, and a ``raw_`` prefix is ignored.

    Returns
    -------
    str
        ``"variance"`` for a name containing ``"noise"``, ``"amplitude"``,
        ``"log_amplitude"``, ``"dimensionless"``, ``"slope"``, or ``"level"``
        for every other name (``constant``, ``offset``, ``bias``). A parameter of
        a mean function that pgmuvi does not know is therefore treated as a level.
    """
    if "noise" in name:
        return "variance"
    return _MEAN_PARAMETER_KINDS.get(
        name.rsplit(".", 1)[-1].removeprefix("raw_"), "level"
    )


def _slope_unit(value: torch.Tensor, shape: Any, xtransform: Any) -> torch.Tensor:
    """Return the size of the transformed ``x`` unit of each slope in ``value``.

    A shape ``(..., n_columns, 1)`` is a ``gpytorch.means.LinearMean``, with one
    slope per column of ``x``. Other shapes hold the coefficients of the first,
    second, ... power of the wavelength, which is the last column.
    """
    scale = _scale_like(value.new_ones(1), xtransform).flatten()
    if len(shape) >= 2:
        return scale.unsqueeze(-1).expand(shape).reshape(value.shape)
    powers = torch.arange(1, value.numel() + 1, device=scale.device)
    return (scale[-1] ** powers).reshape(value.shape)


def transform_y_parameter(
    name: str,
    value: torch.Tensor,
    transform: Any = None,
    xtransform: Any = None,
    shape: Any = None,
) -> torch.Tensor:
    """Transform a hyperparameter with ``y`` units, given its name.

    The rule for each name is that of :func:`y_parameter_kind`: a level is
    shifted and scaled, an amplitude only scaled, the logarithm of an amplitude
    is reduced by the logarithm of the scale, and a dimensionless parameter is
    left alone. A slope is scaled by ``y`` and, inversely, by its column of
    ``x``. The ``bias`` that goes with slopes is the level at the origin of the
    transformed ``x`` (the minimum, mean or median of the data), not at ``x = 0``.

    Parameters
    ----------
    name : str
        Parameter name.
    value : torch.Tensor
        Parameter in data units.
    transform : Transformer, optional
        Fitted transform of ``y``. ``None`` means no transform.
    xtransform : Transformer, optional
        Fitted transform of ``x``, used only for slopes.
    shape : torch.Size, optional
        Shape of the parameter in the model, if ``value`` may have another one
        with the same number of elements. Used only for slopes.

    Returns
    -------
    torch.Tensor
        Parameter in transformed units.
    """
    kind = y_parameter_kind(name)
    if kind == "variance":
        return transform_variance(value, transform)
    if kind == "level":
        return value if transform is None else transform.transform(value)
    if kind == "dimensionless":
        return value
    value = torch.as_tensor(value)
    if kind == "slope" and xtransform is not None:
        value = value * _slope_unit(value, shape or value.shape, xtransform)
    if transform is None:
        return value
    y_scale = _scale_like(value.new_ones(1), transform).squeeze()
    return value - y_scale.log() if kind == "log_amplitude" else value / y_scale


def inverse_y_parameter(
    name: str, value: torch.Tensor, transform: Any = None, xtransform: Any = None
) -> torch.Tensor:
    """Invert :func:`transform_y_parameter`.

    Parameters
    ----------
    name : str
        Parameter name; see :func:`y_parameter_kind`.
    value : torch.Tensor
        Parameter in transformed units, with its shape in the model.
    transform : Transformer, optional
        Fitted transform of ``y``. ``None`` means no transform.
    xtransform : Transformer, optional
        Fitted transform of ``x``, used only for slopes.

    Returns
    -------
    torch.Tensor
        Parameter in data units.
    """
    kind = y_parameter_kind(name)
    if kind == "variance":
        return inverse_variance(value, transform)
    if kind == "level":
        return inverse_values(value, transform)
    if kind == "dimensionless":
        return value
    if kind == "slope" and xtransform is not None:
        value = value / _slope_unit(value, value.shape, xtransform)
    if transform is None:
        return value
    y_scale = _scale_like(value.new_ones(1), transform).squeeze()
    return value + y_scale.log() if kind == "log_amplitude" else value * y_scale


def _user_stacklevel() -> int:
    """Return the ``stacklevel`` that attributes a warning to the user's code.

    For a function that is reached from the user through a varying number of
    pgmuvi functions: counts from the caller of this one to the first frame that
    is not in pgmuvi.
    """
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get(
        "__name__", ""
    ).startswith("pgmuvi."):
        level, frame = level + 1, frame.f_back
    return level


def configure_wavelength_coordinate(
    model: torch.nn.Module, xtransform: Any, x: torch.Tensor
) -> None:
    """Tell the parts of a model that need it how to recover physical wavelength.

    Sets the buffers ``wavelength_origin`` and ``wavelength_scale`` of every
    submodule that has them, such as :class:`pgmuvi.gps.PowerLawMean`. A model
    without such a submodule is left alone, whatever the transform.

    A ``UserWarning`` is issued if a submodule already has values that are neither
    the defaults (0 and 1) nor those of ``xtransform``: they were set by hand,
    loaded from a ``state_dict``, or set by another light curve, and are
    overwritten. Default values are replaced without a warning, also when the
    submodule is in use by a light curve without a transform.

    Parameters
    ----------
    model : torch.nn.Module
        Model that is evaluated on transformed inputs.
    xtransform : Transformer or None
        Fitted transform of the inputs. ``None`` sets the identity.
    x : torch.Tensor
        Transformed inputs, for their dtype and device.

    Raises
    ------
    TypeError
        If the transform does not implement ``inverse``.
    ValueError
        If the transform of the wavelength is not affine, or its scale is zero
        or not finite.
    """
    modules = [m for m in model.modules() if hasattr(m, "wavelength_origin")]
    if not modules:
        return
    if xtransform is None:
        origin, scale = x.new_tensor(0.0), x.new_tensor(1.0)
    else:
        # Rows are test points, with the same value for time and wavelength
        points = x.new_tensor([0.0, 1.0, -1.0, 0.5, 2.0]).unsqueeze(-1).expand(-1, 2)
        scale = _scale_like(points, xtransform)[0, 1]
        wavelength = xtransform.inverse(points)[:, 1]
        origin = wavelength[0]
        if not (torch.isfinite(wavelength).all() and scale > 0):
            raise ValueError(
                f"{type(xtransform).__name__} gives the wavelength a scale of "
                f"{scale.item():.4g}, so physical wavelength cannot be recovered. "
                "Use another xtransform for this model."
            )
        error = (wavelength - (origin + scale * points[:, 1])).abs().max()
        if error > 100 * torch.finfo(x.dtype).eps * (origin.abs() + scale):
            raise ValueError(
                f"{type(xtransform).__name__} is not affine in wavelength, but "
                "this model needs physical wavelength. Use an affine xtransform."
            )
    new = (origin.item(), scale.item())
    replaced = None
    for module in modules:
        old = (module.wavelength_origin.item(), module.wavelength_scale.item())
        # The tolerance allows for a change of dtype between the two
        same = math.isclose(old[0], new[0], rel_tol=1e-5) and math.isclose(
            old[1], new[1], rel_tol=1e-5
        )
        if old != (0.0, 1.0) and not same:
            replaced = (type(module).__name__, *old)
        module.wavelength_origin = origin.detach().clone()
        module.wavelength_scale = scale.detach().clone()
    if replaced is not None:
        warnings.warn(
            "The wavelength_origin and wavelength_scale of {} were {:.6g} and "
            "{:.6g}; they are now {:.6g} and {:.6g}, taken from the xtransform of "
            "this light curve (0 and 1 without one). If the instance is shared "
            "with another light curve, that model now uses the new values too: "
            "use a separate instance for each. Values set by hand or loaded from "
            "a state_dict are replaced.".format(*replaced, *new),
            UserWarning,
            stacklevel=_user_stacklevel(),
        )
