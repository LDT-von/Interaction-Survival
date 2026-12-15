"""Sharp interaction range for one binary outcome with unknown labels."""

from typing import NamedTuple
import math

import torch
from torch import Tensor

from .atoms import split_pid
from .evidence import _validate_pair


class InteractionRange(NamedTuple):
    lower_bits: Tensor
    upper_bits: Tensor
    signed_low: Tensor
    signed_high: Tensor
    compatible_additive: Tensor


def _observed(events, controls, unknown):
    e, c = _validate_pair(events, controls)
    if (
        not isinstance(unknown, Tensor)
        or unknown.is_complex()
        or unknown.shape != e.shape
        or unknown.device != e.device
    ):
        raise ValueError("Expected matching real [...,2,2] unknown masses")
    m = unknown.double()
    n = (e + c + m).sum((-2, -1))
    if not ((m >= 0).all() & (n > 0).all() & torch.isfinite(n).all()):
        raise ValueError("Need nonnegative unknowns and positive finite totals")
    return e, c, m


@torch.no_grad()
def missing_interaction(
    events: Tensor, controls: Tensor, unknown: Tensor
) -> InteractionRange:
    """Attainable interaction bits for a fixed binary endpoint, arbitrary missingness.

    Inputs are [...,2,2] known-event, known-control and unknown masses. No
    weighting or complete-case filtering. The interval is sharp for continuous
    population mass, not a sampling confidence interval. With integer data it
    also contains every discrete completion. Missing input cells allow only
    zero interaction. The sign uses [00,11] as the positive diagonal.
    """
    e, c, m = _observed(events, controls, unknown)
    eye = torch.eye(2, device=e.device, dtype=torch.bool)
    plus = eye * m
    minus = (~eye) * m
    neg = torch.stack((c + plus, e + minus), -1)
    pos = torch.stack((c + minus, e + plus), -1)
    low, high = split_pid(torch.stack((neg, pos))).signed_root.unbind(0)
    # Treat machine zero in the additive direction conservatively.
    tol = 64 * torch.finfo(e.dtype).eps
    low = torch.where(low.abs() < tol, 0.0, low)
    high = torch.where(high.abs() < tol, 0.0, high)
    if not (torch.isfinite(low) & torch.isfinite(high) & (high >= low - 1.0e-11)).all():
        raise FloatingPointError("Unresolved signed endpoint ordering")
    a, b = low.minimum(high), low.maximum(high)
    lower = a.maximum(-b).clamp_min(0.0).square()
    upper = a.square().maximum(b.square())
    return InteractionRange(lower, upper, a, b, (a <= 0) & (b >= 0))


@torch.no_grad()
def _confidence_counts(events, controls, unknown, *, alpha):
    from scipy.special import betaincinv

    e, c, m = _observed(events, controls, unknown)
    n = e + c + m
    if (
        not math.isfinite(alpha)
        or not 0 < alpha < 1
        or not (n <= 2**40).all()
        or any(not (v == v.round()).all() for v in (e, c, m))
    ):
        raise ValueError("Use unweighted integer counts and alpha in (0,1)")

    def limit(count):
        values = betaincinv(
            count.clamp_min(1).cpu().numpy(), (n - count + 1).cpu().numpy(), alpha / 8
        )
        lower = torch.as_tensor(values, device=count.device, dtype=torch.float64)
        return torch.where(count > 0, lower * n, 0.0)

    a, b = limit(e), limit(c)
    return a, b, (n - a - b).clamp_min(0.0)


@torch.no_grad()
def confidence_interaction(
    events: Tensor, controls: Tensor, unknown: Tensor, *, alpha: float = 0.05
) -> InteractionRange:
    """Conservative pointwise confidence range conditional on fixed cell sizes.

    For independent, identically distributed outcomes and observation patterns
    within each cell. Apply eight one-sided binomial bounds using SciPy (optional
    stats dependency). Counts must be integers. No IPCW. One table per endpoint,
    no multiplicity correction across tables or between endpoints.
    """
    return missing_interaction(
        *_confidence_counts(events, controls, unknown, alpha=alpha)
    )
