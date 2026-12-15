"""PyTorch adapters for state probabilities and discrete survival targets."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import torch
from torch import Tensor


def _probabilities(value: Tensor, name: str, ndim: int) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a floating-point tensor")
    if value.dtype == torch.float64:
        tol = 1e-9
    elif value.dtype == torch.float32:
        tol = 1e-5
    elif value.dtype == torch.float16:
        tol = 2e-3
    elif value.dtype == torch.bfloat16:
        tol = 1e-2
    else:
        raise TypeError(f"{name} must be a floating-point tensor")
    layout = "[N, K]" if ndim == 2 else "[N, K, L]"
    if value.ndim != ndim or not value.shape[0] or min(value.shape[1:]) < 2:
        raise ValueError(f"{name} must have shape {layout} with N >= 1 and each state count >= 2")
    x = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    total = x.sum(1, keepdim=True) if ndim == 2 else x.sum((1, 2), keepdim=True)
    valid = torch.isfinite(x).all() & (x >= 0).all() & ((total - 1).abs() <= tol).all()
    if not valid:
        raise ValueError(
            f"{name} must contain finite nonnegative probabilities summing to one per patient"
        )
    return x / total


def joint_gates(pathology: Tensor, rna: Tensor) -> Tensor:
    """Return [N, K, L] product gates from [N, K] and [N, L] probabilities.

    The modality axes are pathology first, RNA second. Each input must already
    represent probabilities. Half and bfloat16 inputs are promoted to float32
    for accumulation and multiplication. Gradients flow through both inputs.
    """
    p = _probabilities(pathology, "pathology", 2)
    r = _probabilities(rna, "rna", 2)
    if p.shape[0] != r.shape[0] or p.device != r.device:
        raise ValueError("pathology and rna must have matching patient counts and devices")
    return p.unsqueeze(2) * r.unsqueeze(1)


def validate_gates(gates: Tensor, shape: Sequence[int] | None = None) -> Tensor:
    """Validate joint probabilities and remove row-sum roundoff out of place.

    The input may contain dependencies between the two state axes. Supply
    shape=(K, L) to enforce a particular state layout. Negative, non-finite or
    materially unnormalized inputs raise an error instead of being clipped.
    """
    x = _probabilities(gates, "gates", 3)
    if shape is not None:
        if (
            not isinstance(shape, Sequence)
            or len(shape) != 2
            or not all(isinstance(k, Integral) and not isinstance(k, bool) for k in shape)
            or tuple(shape) != x.shape[1:]
        ):
            raise ValueError(f"Expected state shape {shape}, received {tuple(x.shape[1:])}")
    return x


def _vector(data, name: str, device: torch.device, *, binary: bool = False) -> Tensor:
    try:
        x = torch.as_tensor(data, device=device)
    except (RuntimeError, ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must be a numeric vector") from error
    if x.ndim != 1 or not x.numel() or x.is_complex() or (not binary and x.dtype == torch.bool):
        raise ValueError(f"{name} must be a nonempty real vector")
    # Convert the original sequence directly to float64. For Python floats,
    # casting via the default dtype could move a value across a time cut.
    x = torch.as_tensor(data, dtype=torch.float64, device=device)
    if binary:
        if not ((x == 0) | (x == 1)).all():
            raise ValueError(f"{name} must be binary")
        return x.bool()
    if not (torch.isfinite(x) & (x >= 0)).all():
        raise ValueError(f"{name} must contain finite nonnegative times")
    return x


def _censor_survival(time: Tensor, event: Tensor, query: Tensor) -> Tensor:
    """Kaplan-Meier estimate of Pr(C >= query), with event before censor ties."""
    cuts, counts = torch.unique(time[~event], sorted=True, return_counts=True)
    if not cuts.numel():
        return torch.ones_like(query)
    later = time.numel() - torch.searchsorted(time.sort().values, cuts, right=True)
    # At a tied time the observed events are already out of the risk set.
    factors = later.double() / (later + counts)
    after = torch.cat((time.new_ones(1), factors.cumprod(0)))
    return after[torch.searchsorted(cuts, query, right=False)]


@torch.no_grad()
def interval_targets(
    time, event, edges, *, censor_time=None, censor_event=None
) -> tuple[Tensor, Tensor]:
    """Build float64 [N, T] event labels and weights for half-open intervals.

    Supply one nonnegative observation time and binary event indicator per
    patient. Edges must start at zero and increase strictly. A patient censored
    inside an interval has zero weight there. Reaching the right endpoint is
    a known non-event for that interval, even if an event occurs at that cut.

    With both censoring reference vectors, use marginal inverse probability
    of censoring weights estimated on those training observations only.
    censor_event uses the same convention as event (1 means observed event).
    Without a reference the weights are just 0/1 eligibility indicators,
    with no censoring correction. Outputs follow the first tensor's device.
    """
    if (censor_time is None) != (censor_event is None):
        raise ValueError("Pass censor_time and censor_event together")
    args = (time, event, edges, censor_time, censor_event)
    device = next((x.device for x in args if isinstance(x, Tensor)), torch.device("cpu"))
    t = _vector(time, "time", device)
    e = _vector(event, "event", device, binary=True)
    cuts = _vector(edges, "edges", device)
    if t.shape != e.shape:
        raise ValueError("time and event must have the same length")
    if cuts.numel() < 2 or cuts[0] != 0 or not (cuts[1:] > cuts[:-1]).all():
        raise ValueError("edges must start at zero and increase strictly")
    cases = e[:, None] & (t[:, None] >= cuts[:-1]) & (t[:, None] < cuts[1:])
    controls = t[:, None] >= cuts[1:]
    y = cases.double()
    observed = cases | controls
    if censor_time is None:
        return y, observed.double()

    ct = _vector(censor_time, "censor_time", device)
    ce = _vector(censor_event, "censor_event", device, binary=True)
    if ct.shape != ce.shape:
        raise ValueError("censor_time and censor_event must have the same length")
    support = _censor_survival(ct, ce, torch.cat((t, cuts[1:])))
    g_event, g_control = support[: t.numel(), None], support[t.numel() :]
    g = torch.where(cases, g_event, torch.where(controls, g_control, 1.0))
    if not (g > 0).all():
        raise ValueError("A contributing label exceeds training censoring support")
    return y, observed.double() / g
