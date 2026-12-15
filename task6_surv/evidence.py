"""Held-out tests against all additive hazard logits on fixed finite inputs.

No IPC weights. A patient is counted exactly once in each risk set until
observed failure. After censoring their status stays unknown, including in
subsequent periods. Evidence can be weak with censoring or sparse support.
"""

from itertools import product
import math
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F


class Evidence(NamedTuple):
    log_e: Tensor
    lower_nats_per_patient: Tensor
    reject: Tensor
    by_period: Tensor


def _validate_pair(events, controls):
    args = events, controls
    if any(not isinstance(a, Tensor) or a.is_complex() for a in args):
        raise TypeError("Expected two real tensors")
    if (
        events.shape != controls.shape
        or events.device != controls.device
        or not events.numel()
        or events.shape[-2:] != (2, 2)
    ):
        raise ValueError("Expected equal nonempty [...,2,2] event and control tensors")
    e, c = events.double(), controls.double()
    if not (
        (e >= 0).all() & (c >= 0).all() & torch.isfinite((e + c).sum((-2, -1))).all()
    ):
        raise ValueError("Expected finite nonnegative counts")
    return e, c


def _entropy_shift(e, c, target=0.0):
    """Scalar event-mass shift towards the additive projection on [00,01,10,11]."""
    s = e.new_tensor([1.0, -1.0, -1.0, 1.0])
    plus = torch.where(s > 0, e, c)
    minus = torch.where(s > 0, c, e)
    left = -plus.amin(-1, keepdim=True)
    right = minus.amin(-1, keepdim=True)
    # At a nondegenerate endpoint every interior term is positive. A
    # collapsed interval (including any empty cell) needs no root search.
    for _ in range(50):
        t = (left + right) * 0.5
        increase = (minus - t).log().sum(-1, keepdim=True) + target > (
            plus + t
        ).log().sum(-1, keepdim=True)
        left, right = torch.where(increase, t, left), torch.where(increase, right, t)
    return left


def _max_entropy(e, c):
    """Use the feasible lower endpoint for a conservative value."""
    delta = _entropy_shift(e, c) * e.new_tensor([1.0, -1.0, -1.0, 1.0])
    a, b = e + delta, c - delta
    n = e + c
    return (torch.xlogy(n, n) - torch.xlogy(a, a) - torch.xlogy(b, b)).sum(-1)


@torch.no_grad()
def additive_nll(events: Tensor, controls: Tensor) -> Tensor:
    """Infimum of total unregularized additive logistic NLL on [...,2,2], nats."""
    e, c = _validate_pair(events, controls)
    return _max_entropy(e.flatten(-2), c.flatten(-2))


def _tiles(x):
    """Relax one additive null to independent 2x2 tiles, padding with zero counts."""
    rows, cols = x.shape[-2:]
    p = F.pad(x, (0, cols % 2, 0, rows % 2))
    return (
        p.reshape(*x.shape[:-2], (rows + 1) // 2, 2, (cols + 1) // 2, 2)
        .transpose(-2, -3)
        .flatten(-2)
        .flatten(-3, -2)
    )


def _worst(e, c, m, h, states):
    # Work in chunks so that even large simulation batches fit into memory.
    vertices = e.new_tensor(list(product(range(states), repeat=4)))

    def evaluate(e, c, m, h, choices=None):
        if choices is None:
            ek, ck = e, c
        else:
            ek = e[:, None] + m[:, None] * (choices == 1)
            ck = c[:, None] + m[:, None] * (choices == 0)
            h = h[:, None]
        val = _max_entropy(ek, ck) + (ek * h.log() + ck * torch.log1p(-h)).sum(-1)
        return val if choices is None else val.amin(-1)

    shape = e.shape[:-1]
    e, c, m, h = [x.reshape(-1, 4) for x in (e, c, m, h)]
    out = e.new_empty(len(e))
    for incomplete in (False, True):
        indices = torch.nonzero((m.sum(-1) > 0) == incomplete).flatten()
        if not indices.numel():
            continue
        for ix in indices.split(1024 if incomplete else 8192):
            out[ix] = evaluate(
                e[ix], c[ix], m[ix], h[ix], vertices if incomplete else None
            )
    return out.reshape(shape)


@torch.no_grad()
def additive_evidence(
    events: Tensor,
    controls: Tensor,
    unknown: Tensor,
    hazard: Tensor,
    *,
    alpha: float = 0.05,
) -> Evidence:
    """Conservative split likelihood ratio for complete or censored survival.

    Four aligned real tensors [...,T,K,L]. Counts must be integers.
    Unknown includes every patient lost to follow-up in or before this
    period. Exclude anyone with an earlier observed event. Inputs (K,L)
    stay fixed over time. Hazard is a pre-fitted, strictly interior alternative,
    one value per cell and period, independent of evaluation outcomes.
    Evaluate the original inputs to test additivity on the original scale.

    For independent conditional event paths, log_e >= log(1/alpha) rejects
    the additive-logit hazard null at level alpha. The lower bound concerns
    optimal additive path regret per initial patient at this fixed design,
    not clinical utility or a fitted-model IPCW comparison. For more than
    two states, partitions into 2x2 tiles relax the null conservatively.
    """
    args = events, controls, unknown, hazard
    if any(not isinstance(a, Tensor) or a.is_complex() for a in args):
        raise TypeError("Expected four real tensors")
    if (
        events.ndim < 3
        or not events.numel()
        or any(a.shape != events.shape or a.device != events.device for a in args)
    ):
        raise ValueError("Expected aligned nonempty [...,T,K,L] tensors")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    e, c, m, h = (a.double() for a in args)
    n = e + c + m
    initial = n[..., 0, :, :].sum((-2, -1))
    valid = (
        (
            (n >= 0)
            & (e >= 0)
            & (c >= 0)
            & (m >= 0)
            & (e == e.round())
            & (c == c.round())
            & (m == m.round())
            & (h > 0)
            & (h < 1)
        ).all()
        & ((initial > 0) & (initial <= 2**40)).all()
        & (n[..., 1:, :, :] == (c + m)[..., :-1, :, :]).all()
        & (m[..., 1:, :, :] >= m[..., :-1, :, :]).all()
    )
    if not valid:
        raise ValueError(
            "Require integer counts, persistent unknowns, valid risk sets and 0<hazard<1"
        )
    e, c, m, h = (_tiles(a) for a in (e, c, m, h))
    # Only padding can have a zero hazard.
    h = torch.where(h == 0, 0.5, h)

    def block(sl, states):
        return _worst(*(a[..., sl, :, :] for a in (e, c, m, h)), states).sum(-1)

    periods = block(slice(0, 1), 2)
    if e.shape[-3] > 1:
        periods = torch.cat((periods, block(slice(1, None), 3)), -1)
    # Guard against roundoff at equality. No gain is claimed from tiny errors.
    periods = periods - 1e-12 * n.sum((-2, -1))
    return _certificate(periods, initial, alpha)


def _certificate(periods, initial, alpha):
    log_e = periods.sum(-1)
    threshold = -math.log(alpha)
    reject = log_e >= threshold
    b = log_e.clamp_min(threshold)
    kl = alpha * (math.log(alpha) + b) + (1 - alpha) * (
        math.log1p(-alpha) - torch.log(-torch.expm1(-b))
    )
    return Evidence(
        log_e, torch.where(reject, kl.clamp_min(0) / initial, 0.0), reject, periods
    )
