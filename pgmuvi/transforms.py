"""Pure functions that carry uncertainties and predictions through a transform.

An affine transform maps ``y`` to ``(y - shift) / scale``. Values and confidence
bounds use the shift and the scale; standard deviations use only the scale, and
variances its square. The functions work with any object that has the
``inverse(data, shift=True)`` method of ``pgmuvi.lightcurve.Transformer``, and
with ``None``, which means "no transform".
"""

import warnings
from typing import Any

import torch

_DEPRECATED_NAMES = {"robust_score": "robust_zscore"}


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
            f"{type(transform).__name__} cannot transform uncertainties: "
            "ytransform must be affine and implement inverse(data, shift=False)."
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


def transform_y_parameter(
    name: str, value: torch.Tensor, transform: Any
) -> torch.Tensor:
    """Transform a hyperparameter with ``y`` units, given its name.

    Parameters
    ----------
    name : str
        Parameter name. A name containing ``"noise"`` is a variance and is only
        scaled; any other parameter is transformed as a value of ``y``.
    value : torch.Tensor
        Parameter in data units.
    transform : Transformer
        Fitted transform of the data.

    Returns
    -------
    torch.Tensor
        Parameter in transformed units.
    """
    if "noise" in name:
        return transform_variance(value, transform)
    return transform.transform(value)


def inverse_y_parameter(name: str, value: torch.Tensor, transform: Any) -> torch.Tensor:
    """Invert :func:`transform_y_parameter`.

    Parameters
    ----------
    name : str
        Parameter name; see :func:`transform_y_parameter`.
    value : torch.Tensor
        Parameter in transformed units.
    transform : Transformer
        Fitted transform of the data.

    Returns
    -------
    torch.Tensor
        Parameter in data units.
    """
    if "noise" in name:
        return inverse_variance(value, transform)
    return inverse_values(value, transform)
