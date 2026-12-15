"""Exact 2x2 conditional likelihoods and conservative survival tests.

Independent patients within the fixed design and a common class of
additive-logit hazards under the null are required. No IPC weights.
"""

from typing import NamedTuple
import math

import torch
from torch import Tensor
from .evidence import _validate_pair, _certificate


class ConditionalEvidence(NamedTuple):
    log_e: Tensor
    lower_nats_per_patient: Tensor
    reject: Tensor
    by_period: Tensor
    p_positive: Tensor
    p_negative: Tensor
    p_two_sided: Tensor


def _prepare(events, controls, unknown):
    e, c = _validate_pair(events, controls)
    if (
        not isinstance(unknown, Tensor)
        or unknown.is_complex()
        or unknown.shape != e.shape
        or unknown.device != e.device
    ):
        raise ValueError("Expected aligned real [...,2,2] counts")
    m = unknown.double()
    if (
        any(a.requires_grad for a in (e, c, m))
        or not (
            (m >= 0)
            & (m == m.round())
            & (e == e.round())
            & (c == c.round())
            & (e + c + m <= 2**40)
        ).all()
    ):
        raise ValueError("Provide fixed nonnegative integer counts without IPCW")
    return e, c, m


def _support(e, c):
    """Normalized log probabilities of relative displacements under the null."""
    s = e.new_tensor([1.0, -1.0, -1.0, 1.0])
    a = torch.where(s > 0, e, c)
    b = torch.where(s > 0, c, e)
    low = -a.amin(-1, keepdim=True)
    high = b.amin(-1, keepdim=True)
    width = int((high - low).max().item()) + 1
    if width > 2_000_000:
        raise ValueError(
            "Exact conditional support exceeds the implementation's memory limit"
        )
    t = low + torch.arange(width, dtype=e.dtype, device=e.device)
    # The n! factors cancel. Mask padding, but never evaluate gamma on a negative count.
    logw = torch.zeros_like(t)
    for j in range(4):
        logw -= (a[:, j : j + 1] + t + 1).lgamma()
        logw -= (b[:, j : j + 1] - t + 1).clamp_min(1.0).lgamma()
    return t, logw.masked_fill(t > high, -torch.inf).log_softmax(-1)


def _chunks(e, c, m):
    n = (e + c + m).flatten(-2)
    width = int(n.amin(-1).max().item()) + 1
    size = max(1, 1_000_000 // width)
    for event, control, miss in zip(*(a.reshape(-1, 4).split(size) for a in (e, c, m))):
        plus = miss * miss.new_tensor([1.0, 0.0, 0.0, 1.0])
        minus = miss - plus
        low = _support(event + minus, control + plus)
        high = _support(event + plus, control + minus) if miss.any() else low
        yield low, high


def _score(support, theta):
    t, logw = support
    return -torch.logsumexp(logw + theta[:, None] * t, -1)


def _derivative(support, theta):
    t, logw = support
    return -((logw + theta[:, None] * t).softmax(-1) * t).sum(-1)


def _signs(low, high):
    zero = low[0].new_zeros(len(low[0]))
    return _derivative(low, zero) > 1e-12, _derivative(high, zero) < -1e-12


def _theta(theta, e):
    if (
        not isinstance(theta, Tensor)
        or not theta.is_floating_point()
        or theta.shape != e.shape[:-2]
        or theta.device != e.device
        or not torch.isfinite(theta).all()
    ):
        raise ValueError("Provide one finite floating contrast per input table")
    return theta.double().reshape(-1)


def conditional_loss(
    theta: Tensor,
    events: Tensor,
    controls: Tensor,
    unknown: Tensor,
    *,
    precision: float = 1.0,
) -> Tensor:
    """Per-table negative worst-completion log likelihood ratio plus quadratic penalty.

    Shapes are [...] for theta and [...,2,2] for the three raw count arrays.
    Differentiable in theta. At zero use the minimum-norm subgradient. A
    training loss optimized on these data is not valid as held-out evidence.
    """
    e, c, m = _prepare(events, controls, unknown)
    if not math.isfinite(precision) or precision < 0:
        raise ValueError("precision must be finite and nonnegative")
    params = _theta(theta, e)
    values = []
    start = 0
    for low, high in _chunks(e, c, m):
        a = params[start : start + len(low[0])]
        start += len(a)
        pos, neg = _signs(low, high)
        score = torch.where(
            (a > 0) | ((a == 0) & pos),
            _score(low, a),
            torch.where((a < 0) | ((a == 0) & neg), _score(high, a), a * 0.0),
        )
        values.append(-score + 0.5 * precision * a.square())
    return torch.cat(values).reshape(theta.shape)


@torch.no_grad()
def fit_conditional(
    events: Tensor, controls: Tensor, unknown: Tensor, *, precision: float = 1.0
) -> Tensor:
    """Train robust log-odds contrasts on [...,2,2] observed event, control and unknown counts.

    Returns a float64 tensor [...]. The unique optimum is zero if the
    two one-sided derivatives straddle zero. Do not use evaluation labels.
    """
    e, c, m = _prepare(events, controls, unknown)
    if not math.isfinite(precision) or precision <= 0:
        raise ValueError("A positive finite precision is required")
    results = []
    for low, high in _chunks(e, c, m):
        pos, neg = _signs(low, high)
        start = low[0].new_zeros(len(pos))
        for mask, side, positive in ((pos, low, True), (neg, high, False)):
            if not mask.any():
                continue
            t, logw = (v[mask] for v in side)
            # Since d/dtheta log E_theta is minus an expected displacement,
            # the maximizer is bracketed without a prespecified clipping threshold.
            width = t.abs().amax(1) / precision
            zero = torch.zeros_like(width)
            left, right = (zero, width) if positive else (-width, zero)
            for _ in range(54):
                mid = (left + right) * 0.5
                increasing = _derivative((t, logw), mid) > precision * mid
                left, right = (
                    torch.where(increasing, mid, left),
                    torch.where(increasing, right, mid),
                )
            start[mask] = 0.5 * (left + right)
        results.append(start)
    return torch.cat(results).reshape(e.shape[:-2])


def _tail(support, positive):
    t, logw = support
    return (logw.exp() * (t >= 0 if positive else t <= 0)).sum(-1)


@torch.no_grad()
def conditional_evidence(
    events: Tensor,
    controls: Tensor,
    unknown: Tensor,
    *,
    theta: Tensor | None = None,
    alpha: float = 0.05,
) -> ConditionalEvidence:
    """Worst-completion exact conditional e-value on [...,T,2,2] counts.

    A prior censor remains unknown in all later periods. An earlier known
    event is no longer at risk. Do not supply weighted counts. Use theta
    [...,T] chosen independently or leave it unset for the prespecified
    symmetric mixture. p-values are per period, not pooled across periods.
    Log evidence is for the entire path. Assumptions in study/CONDITIONAL.md.
    """
    e, c, m = _prepare(events, controls, unknown)
    if e.ndim < 3 or not 0 < alpha < 1:
        raise ValueError("Use [...,T,2,2] counts and alpha in (0,1)")
    n = e + c + m
    initial = n[..., 0, :, :].sum((-2, -1))
    if not (
        (initial > 0).all()
        & (n[..., 1:, :, :] == (c + m)[..., :-1, :, :]).all()
        & (m[..., 1:, :, :] >= m[..., :-1, :, :]).all()
    ):
        raise ValueError("Risk sets or cumulative unknown counts are inconsistent")
    params = None if theta is None else _theta(theta, e)
    values = []
    positive = []
    negative = []
    start = 0
    for low, high in _chunks(e, c, m):
        count = len(low[0])
        positive.append(_tail(low, True))
        negative.append(_tail(high, False))
        if params is None:
            one = e.new_ones(count)
            ratios = [one * 0.0]
            for size in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
                ratios.extend((_score(low, one * size), _score(high, -one * size)))
            score = torch.logsumexp(torch.stack(ratios), dim=0) - math.log(len(ratios))
        else:
            a = params[start : start + count]
            score = torch.where(a >= 0, _score(low, a), _score(high, a))
        values.append(score)
        start += count

    def restore(arr):
        return torch.cat(arr).reshape(e.shape[:-2])

    guard = 1.0e-12 * n.sum((-2, -1))
    periods = restore(values) - guard
    result = _certificate(periods, initial, alpha)
    p1 = (restore(positive) * (1 + guard)).clamp(torch.finfo(e.dtype).tiny, 1.0)
    p2 = (restore(negative) * (1 + guard)).clamp(torch.finfo(e.dtype).tiny, 1.0)
    return ConditionalEvidence(*result, p1, p2, (2 * p1.minimum(p2)).clamp_max(1.0))
