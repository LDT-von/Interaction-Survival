"""Select a scalar mixing weight with one ordered calibration check.

See study/CALIBRATION.md. This protects one pre-specified direction and
one gain threshold. A model refit on calibration labels voids the result.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from .path_value import fit_path_weight, mix_path_hazards, path_gain_bounds


class CalibratedPath(NamedTuple):
    """One scalar per leading batch. The fixed threshold applies only if enabled."""

    weight: Tensor
    empirical_weight: Tensor
    certified_through: Tensor
    gain_threshold: Tensor
    enabled: Tensor

    def mix(self, baseline: Tensor, candidate: Tensor) -> Tensor:
        """Use the frozen weight without recomputing anything from new labels."""
        return mix_path_hazards(baseline, candidate, self.weight)


def _secant(log_ratio, weight):
    """log((1-a) + a exp(d)) / a, stable for small a or large d. a>0."""
    a = weight.unsqueeze(-1)
    modest = log_ratio < 30
    direct = torch.log1p(a * torch.expm1(log_ratio.clamp_max(30)))
    large = torch.logaddexp(torch.log1p(-a), a.log() + log_ratio)
    return torch.where(modest, direct, large) / a


def _ordered_score(lower, minimum, amplitude, right, threshold, counts=None):
    """Nonincreasing log evidence within a single prespecified segment."""
    floor = _secant(minimum, right)
    n = lower.shape[-1] if counts is None else counts.sum(-1)
    scale = threshold - (
        floor.mean(-1) if counts is None else (floor * counts).sum(-1) / n
    )
    extra = (_secant(lower, amplitude) - floor).clamp_min(0)
    positive_scale = torch.where(scale > 0, scale, 1.0)
    ratio = extra / positive_scale.unsqueeze(-1)
    rho = lower.new_tensor(
        [1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 0.75, 0.9, 0.99]
    )

    # Loop over the short grid to avoid allocating [problems,N,9].
    def total(r):
        values = torch.log1p(r * (ratio - 1))
        return values.sum(-1) if counts is None else (values * counts).sum(-1)

    values = torch.stack([total(r) for r in rho], -1)
    score = torch.logsumexp(values, -1) - math.log(len(rho))
    if not torch.isfinite(score).all():
        raise FloatingPointError("Path ratios exceed float64 range at this amplitude")
    return torch.where(scale > 0, score - 2e-12 * n, 0.0)


def _certified_limit(
    lower, minimum, maximum, threshold, alpha, counts=None, centering="individual"
):
    """Never skip a failed segment, even if a later endpoint would pass."""
    if centering == "common":
        observed = minimum if counts is None else minimum.masked_fill(counts == 0, 0.0)
        minimum = observed.amin(-1, keepdim=True).expand_as(minimum)
    elif centering != "individual":
        raise ValueError("Choose individual or common centering before calibration")
    cutoff = -math.log(alpha)
    done = torch.zeros_like(lower[..., 0], dtype=torch.bool)
    lo = torch.zeros_like(lower[..., 0])
    upper = torch.full_like(lo, maximum)
    for fraction in (1 / 16, 1 / 4, 1 / 2, 3 / 4, 1.0):
        right = torch.full_like(lo, fraction * maximum)
        passed = (
            _ordered_score(lower, minimum, right, right, threshold, counts) >= cutoff
        )
        upper = torch.where(~done & ~passed, right, upper)
        lo = torch.where(~done & passed, right, lo)
        done |= ~passed
        if done.all():
            break
    # lo is either zero or previously certified by the segment to its left.
    # No check at zero is needed, since it is always a valid fallback.
    if done.any():
        hi = upper
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            passed = (
                _ordered_score(lower, minimum, mid, upper, threshold, counts) >= cutoff
            )
            lo = torch.where(done & passed, mid, lo)
            hi = torch.where(done & ~passed, mid, hi)
    return lo


def _settings(alpha, max_weight, min_gain_per_weight):
    if (
        any(
            type(v) not in (float, int) or not math.isfinite(v)
            for v in (alpha, max_weight, min_gain_per_weight)
        )
        or not 0 < alpha < 1
        or not 1e-12 <= max_weight < 1
        or min_gain_per_weight < 0
    ):
        raise ValueError(
            "Need 0<alpha<1, 1e-12<=max_weight<1 and a finite nonnegative gain threshold"
        )


@torch.no_grad()
def calibrate_path_weight(
    baseline: Tensor,
    candidate: Tensor,
    time: Tensor,
    event: Tensor,
    edges: Tensor,
    *,
    alpha: float = 0.05,
    max_weight: float = 0.95,
    min_gain_per_weight: float = 0.0,
    centering: str = "individual",
) -> CalibratedPath:
    """Fit a continuous whole-path mixture on independent calibration data.

    Pre-fix the models, the comparison, alpha, cap and threshold. For each
    problem, with probability >=1-alpha, every 0<a<=certified_through has
    conditional mean path NLL gain > a*min_gain_per_weight. Inputs and target
    population are the fixed patient covariates of this calibration sample.
    Patients' latent event paths must be conditionally independent. Censoring
    can depend arbitrarily on those paths. A zero weight makes no claim.

    baseline, candidate: [...,N,T] entry forecasts. time, event: [...,N].
    edges: [T+1] increasing from zero. Separate leading problems receive
    separate (not simultaneous) guarantees. Do not pool dependent CV rows.
    Pre-fix centering='individual' or 'common'. With zero threshold and a common
    floor, cases with identical predictions contribute factors of one.
    """
    _settings(alpha, max_weight, min_gain_per_weight)
    bounds = path_gain_bounds(baseline, candidate, time, event, edges)
    empirical = fit_path_weight(
        baseline, candidate, time, event, edges, max_weight=max_weight
    )
    limit = _certified_limit(
        bounds.lower,
        bounds.minimum,
        max_weight,
        min_gain_per_weight,
        alpha,
        centering=centering,
    )
    weight = torch.minimum(empirical, limit)
    return CalibratedPath(
        weight, empirical, limit, min_gain_per_weight * weight, weight > 0
    )


class CalibratedTable(NamedTuple):
    hazards: Tensor
    weight: Tensor
    empirical_weight: Tensor
    certified_through: Tensor
    gain_threshold: Tensor
    enabled: Tensor


@torch.no_grad()
def calibrate_binary_counts(
    baseline: Tensor,
    candidate: Tensor,
    events: Tensor,
    controls: Tensor,
    unknown: Tensor,
    *,
    alpha: float = 0.05,
    max_weight: float = 0.95,
    min_gain_per_weight: float = 0.0,
    centering: str = "individual",
) -> CalibratedTable:
    """Same ordered check for a binary endpoint, grouped without expanding rows.

    Five matching [...,K,L] arrays. Counts are independent calibration
    patients, not IPC weights or pseudo counts. Use one frozen pair of
    probability tables. A common weight preserves any fixed margins already
    shared by the two tables, under their original reference measure.
    Specify the same centering options as in calibrate_path_weight.
    """
    _settings(alpha, max_weight, min_gain_per_weight)
    if (
        not isinstance(baseline, Tensor)
        or baseline.ndim < 2
        or not baseline.numel()
        or any(
            not isinstance(t, Tensor)
            or t.is_complex()
            or t.shape != baseline.shape
            or t.device != baseline.device
            or not torch.isfinite(t).all()
            for t in (baseline, candidate, events, controls, unknown)
        )
        or any(not ((v > 0) & (v < 1)).all() for v in (baseline, candidate))
    ):
        raise ValueError("Use aligned [...,K,L] arrays and interior probabilities")
    if any(
        t.requires_grad or (t < 0).any() or (t.double() != t.double().floor()).any()
        for t in (events, controls, unknown)
    ):
        raise ValueError("Use exact nonnegative integer counts of calibration patients")
    b, h = baseline.double(), candidate.double()
    yes, no = h.log() - b.log(), torch.log1p(-h) - torch.log1p(-b)
    floor = torch.minimum(yes, no)
    # Missing outcomes get the less favorable of the two scores.
    n1 = events.double() + torch.where(yes <= no, unknown.double(), 0.0)
    n0 = controls.double() + torch.where(yes > no, unknown.double(), 0.0)
    counts = torch.cat((n1.flatten(-2), n0.flatten(-2)), -1)
    n = counts.sum(-1)
    if not ((n > 0) & (n < 2**53)).all():
        raise ValueError("Need a positive exactly representable total patient count")
    lower = torch.cat((yes.flatten(-2), no.flatten(-2)), -1)
    minimum = torch.cat((floor.flatten(-2), floor.flatten(-2)), -1)
    limit = _certified_limit(
        lower,
        minimum,
        max_weight,
        min_gain_per_weight,
        alpha,
        counts,
        centering=centering,
    )
    # Independent grouped implementation of the concave empirical selector.
    # Rescale each term to avoid overflows with very small baselines.
    d = h - b

    def slope(weight):
        w = weight[..., None, None]
        prob = (1 - w) * b + w * h
        neg = (1 - w) * (1 - b) + w * (1 - h)
        return (n1 * d / prob - n0 * d / neg).sum((-2, -1))

    zero = torch.zeros_like(n)
    top = torch.full_like(n, max_weight)
    left, right = zero, top
    for _ in range(60):
        mid = 0.5 * (left + right)
        inc = slope(mid) > 0
        left, right = torch.where(inc, mid, left), torch.where(inc, right, mid)
    emp = torch.where(slope(top) >= 0, top, 0.5 * (left + right))
    emp = torch.where(slope(zero) <= 0, zero, emp)
    weight = torch.minimum(emp, limit)
    risk = b + weight[..., None, None] * d
    return CalibratedTable(
        risk, weight, emp, limit, min_gain_per_weight * weight, weight > 0
    )
