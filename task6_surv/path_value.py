"""Paired complete-path gain, robust amplitude fitting and held-out evidence.

One row per patient. b and h are forecasts made at entry. No IPC weights,
censoring model or outcome extrapolation enter these comparisons.
"""

from __future__ import annotations
import math
from typing import NamedTuple

import torch
from torch import Tensor


class PathBounds(NamedTuple):
    lower: Tensor
    upper: Tensor
    minimum: Tensor


class PathEvidence(NamedTuple):
    lower_observed: Tensor
    upper_observed: Tensor
    log_e: Tensor
    lower_mean_gain: Tensor
    reject: Tensor


def _forecasts(b, h):
    if any(not isinstance(t, Tensor) or not t.is_floating_point() for t in (b, h)):
        raise TypeError("Use floating patient hazard tensors")
    if (
        b.ndim < 2
        or not b.numel()
        or h.shape != b.shape
        or h.device != b.device
        or not (((b > 0) & (b < 1) & (h > 0) & (h < 1)).all())
    ):
        raise ValueError(
            "Use matching [...,patients,periods] hazards strictly in (0,1)"
        )
    return b.double(), h.double()


def _ratio(b, h):
    # Prefix survival ratios, starting at probability one, followed by
    # all first-event possibilities and one final event-free path.
    delta = torch.log1p(-h) - torch.log1p(-b)
    survival = torch.cat((torch.zeros_like(b[..., :1]), delta.cumsum(-1)), -1)
    death = survival[..., :-1] + (h.log() - b.log())
    return torch.cat((death, survival[..., -1:]), -1)


def path_gain_bounds(
    baseline: Tensor, candidate: Tensor, time: Tensor, event: Tensor, edges: Tensor
) -> PathBounds:
    """Possible full log-score improvement in nats for each independent row.

    Hazards have shape [...,N,T]. time and event have shape [...,N].
    Intervals are [left,right) on one common, strictly increasing [T+1] grid
    beginning at zero. event=0 denotes right censoring. A censored patient
    can fail after censoring in that period or in any later period, or remain
    event-free through the horizon. minimum is the input-only lower bound.
    Gradients of lower or upper can reach the candidate and the baseline.
    """
    b, h = _forecasts(baseline, candidate)
    t = b.shape[-1]
    if any(
        not isinstance(v, Tensor)
        or v.is_complex()
        or v.requires_grad
        or v.device != b.device
        for v in (time, event, edges)
    ):
        raise ValueError(
            "Use fixed real times, event flags and edges on the hazard device"
        )
    time, edges = time.double(), edges.double()
    if (
        time.shape != b.shape[:-1]
        or event.shape != time.shape
        or edges.shape != (t + 1,)
        or not (
            torch.isfinite(time).all()
            & (time >= 0).all()
            & torch.isfinite(edges).all()
            & (edges[0] == 0)
            & (edges[1:] > edges[:-1]).all()
            & ((event == 0) | (event == 1)).all()
        )
    ):
        raise ValueError(
            "Use aligned, nonnegative time, binary event and increasing edges from zero"
        )
    ratios = _ratio(b, h)
    first = torch.searchsorted(
        edges[1:].contiguous(), time.contiguous(), right=True
    ).unsqueeze(-1)
    index = torch.arange(t + 1, device=b.device)
    allowed = (index == first) | ((event == 0).unsqueeze(-1) & (index > first))
    low = ratios.masked_fill(~allowed, math.inf).amin(-1)
    high = ratios.masked_fill(~allowed, -math.inf).amax(-1)
    minimum = ratios.amin(-1).clamp_max(0.0)
    return PathBounds(low, high, minimum)


def mix_path_hazards(
    baseline: Tensor, candidate: Tensor, weight: Tensor | float
) -> Tensor:
    """Use one fixed convex weight on whole event-time laws, not on hazards.

    A scalar or one weight per leading batch is accepted. A weight of zero
    exactly returns baseline values. Keep the result in float64.
    """
    b, h = _forecasts(baseline, candidate)
    if isinstance(weight, Tensor) and weight.is_complex():
        raise ValueError("Use real mixture weights")
    w = torch.as_tensor(weight, device=b.device, dtype=torch.float64)
    if w.shape not in ((), b.shape[:-2]) or not ((w >= 0) & (w <= 1)).all():
        raise ValueError("Use a weight in [0,1] per training problem")
    w = w[..., None, None]
    delta = torch.log1p(-h) - torch.log1p(-b)
    r = torch.cat((torch.zeros_like(b[..., :1]), delta[..., :-1].cumsum(-1)), -1)
    # Scale both survivor masses by the larger one. This still works
    # after the ordinary survivor products have both underflowed to zero.
    left = (1 - w) * torch.exp((-r).clamp_max(0))
    right = w * torch.exp(r.clamp_max(0))
    denom = left + right
    denom = torch.where(denom > 0, denom, 1.0)
    # Use the nearer endpoint as the origin of the convex interpolation.
    q = torch.where(
        right <= left, b + (h - b) * (right / denom), h + (b - h) * (left / denom)
    )
    return torch.where(w == 0, b, torch.where(w == 1, h, q))


@torch.no_grad()
def fit_path_weight(
    baseline: Tensor,
    candidate: Tensor,
    time: Tensor,
    event: Tensor,
    edges: Tensor,
    *,
    max_weight: float = 0.95,
) -> Tensor:
    """Maximize the worst empirical gain on a selection sample. Never use test labels."""
    if not isinstance(max_weight, (int, float)) or not 0 < max_weight < 1:
        raise ValueError("max_weight must be strictly between 0 and 1")
    lower = path_gain_bounds(baseline, candidate, time, event, edges).lower
    pos = lower.clamp_min(0)
    plus = -torch.expm1(-pos)
    minus = torch.expm1(lower.clamp_max(0))

    def derivative(weight):
        r = weight.unsqueeze(-1)
        # Positive terms use reciprocal ratios to avoid exp(large).
        return (plus / (torch.exp(-pos) + r * plus) + minus / (1 + r * minus)).mean(-1)

    zero = torch.zeros_like(lower[..., 0])
    maximum = torch.full_like(zero, float(max_weight))
    lo, hi = zero, maximum
    for _ in range(60):
        mid = (lo + hi) * 0.5
        inc = derivative(mid) > 0
        lo, hi = torch.where(inc, mid, lo), torch.where(inc, hi, mid)
    fitted = torch.where(derivative(maximum) >= 0, maximum, (lo + hi) * 0.5)
    return torch.where(derivative(zero) <= 0, zero, fitted)


@torch.no_grad()
def path_gain_evidence(
    baseline: Tensor,
    candidate: Tensor,
    time: Tensor,
    event: Tensor,
    edges: Tensor,
    *,
    alpha: float = 0.05,
) -> PathEvidence:
    """One held-out comparison of fixed forecasts, conditional on entry data.

    Assumes independent latent event paths across patients given all fixed
    inputs. Censoring may depend arbitrarily on those paths. Tests whether
    average expected full-path NLL gain is nonpositive. The single-sided
    bound targets the conditional mean gain, in nats per enrolled patient.
    Do not apply after selection on the same outcomes or pool dependent CV
    predictions as if they came from one fixed, independently trained model.
    """
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("Use alpha strictly between zero and one")
    low, high, a = path_gain_bounds(baseline, candidate, time, event, edges)
    floor = a.mean(-1)
    excess = low - a
    rho = low.new_tensor([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 0.75, 0.9, 0.99])
    log_extra = excess.log().unsqueeze(-1) + rho.log()
    log_fixed = torch.log1p(-rho)

    def value(scale):
        positive = torch.where(scale > 0, scale, 1.0)
        terms = torch.logaddexp(log_fixed, log_extra - positive.log()[..., None, None])
        return torch.logsumexp(terms.sum(-2), dim=-1) - math.log(len(rho))

    def conservative(v):
        # Roundoff guard; no clipping of favorable or unfavorable patients.
        return v - 1.0e-12 * low.shape[-1]

    log_e = torch.where(
        floor == 0, torch.zeros_like(floor), conservative(value(-floor))
    )
    cutoff = -math.log(alpha)
    lo = torch.zeros_like(floor)
    hi = excess.mean(-1)
    for _ in range(54):
        mid = (lo + hi) * 0.5
        passed = (mid > 0) & (conservative(value(mid)) >= cutoff)
        lo, hi = torch.where(passed, mid, lo), torch.where(passed, hi, mid)
    return PathEvidence(low.mean(-1), high.mean(-1), log_e, floor + lo, log_e >= cutoff)
