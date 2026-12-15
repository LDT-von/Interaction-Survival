"""Task VI. Jointly batched PID rewards, and supervised correction of a frozen base."""

from typing import NamedTuple
import math

import torch
from torch import Tensor
from .correction import correct, Correction
from .pid import PID, _soft_pid, soft_pid


def retention_loss(s, t, y, w=None):
    """Keep both single-source and joint predictive information, in bits."""
    y, w = labels(y, w)
    values = soft_pid(s, t, y, w)
    return -_avg(values.ix + values.iz + values.joint, w)


class MainLoss(NamedTuple):
    loss: Tensor
    common: PID
    pathology: PID
    rna: PID
    agreement: Tensor


class InteractionLoss(NamedTuple):
    loss: Tensor
    pid: PID
    correction: Correction
    base_nll: Tensor
    full_nll: Tensor
    stratified_synergy: Tensor
    rewarded_synergy: Tensor


def labels(y, w):
    if not isinstance(y, Tensor) or y.ndim != 2 or min(y.shape) < 1:
        raise ValueError("Use nonempty [patients,periods] target tensors")
    w = torch.ones_like(y, dtype=torch.float64) if w is None else w
    if not isinstance(w, Tensor) or w.device != y.device or w.shape != y.shape:
        raise ValueError("Match target and weight shape and device")
    if w.requires_grad or y.requires_grad or y.is_complex() or w.is_complex():
        raise ValueError("Use fixed real labels and weights")
    w = w.double()
    if (w < 0).any() or not torch.isfinite(w.sum()) or (w.sum(0) <= 0).any():
        raise ValueError("Every interval needs positive support and finite nonnegative weights")
    y = torch.where(w > 0, y.double(), 0.0)
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Supported targets must be binary")
    return y, w


def _check_probs(y, *probs):
    for p in probs:
        if (
            not isinstance(p, Tensor)
            or p.shape != y.shape
            or p.device != y.device
            or not p.is_floating_point()
            or not ((0 <= p) & (p <= 1)).all()
        ):
            raise ValueError("Use aligned [patients,periods] probability tensors")


def _nll(p, y, w):
    p = p.double().clamp(1e-12, 1 - 1e-12)
    return -(w * (y * p.log() + (1 - y) * torch.log1p(-p))).sum(0) / w.sum(0)


def _avg(value, w):
    return (value * w.sum(0)).sum() / w.sum()


def _main(rx, rz, ux, uz, ref_x, ref_z, y, w):
    # All three PID queries in one operation. No gradient via the competitors.
    result = _soft_pid(
        torch.cat([rx, ux, ref_x.detach()], 1),
        torch.cat([rz, ref_z.detach(), uz], 1),
        y.repeat(1, 3),
        w.repeat(1, 3),
    )
    common, path, rna = (PID(*parts) for parts in zip(*(term.chunk(3) for term in result)))
    agreement = (w * (rx - rz).square()).sum(0) / w.sum(0)
    shared_loss = -common.shared + 0.5 * (common.unique_x + common.unique_z) + 0.25 * agreement
    unique_loss = -path.unique_x - rna.unique_z + 0.5 * (path.shared + rna.shared)
    return MainLoss(_avg(shared_loss + unique_loss, w), common, path, rna, agreement)


def main_loss(rx, rz, ux, uz, ref_x, ref_z, y, w=None):
    """High-state probabilities [N,T]. Each private code sees only its own modality.

    ref_x and ref_z are fixed competitors, not trainable outputs of the opposing branch.
    """
    y, w = labels(y, w)
    probs = (rx, rz, ux, uz, ref_x, ref_z)
    _check_probs(y, *probs)
    return _main(*(p.double() for p in probs), y, w)


def _strata(s, t, base, y, w):
    # Discard no observations. A zero-mass column uses the full population
    # for the arithmetic and is then multiplied by exactly zero.
    bins = (base >= 0.2).long() + (base >= 0.8).long()
    wg = torch.cat([w * (bins == j) for j in range(3)], 1)
    totals = wg.sum(0)
    wg = torch.where(totals > 0, wg, w.repeat(1, 3))
    within = _soft_pid(s.repeat(1, 3), t.repeat(1, 3), y.repeat(1, 3), wg)
    return (within.synergy * totals).view(3, -1).sum(0) / w.sum(0)


def stratified_synergy(s, t, base, y, w=None):
    """Mean within-stratum synergy. Fixed cutpoints 0.2 and 0.8, stratification detached."""
    y, w = labels(y, w)
    _check_probs(y, s, t, base)
    return _strata(s.double(), t.double(), base.detach().double(), y, w)


def _interaction(s, t, base, theta, y, w, delta, info, removal, gain, margin, stratified):
    base = base.detach()
    report = _soft_pid(s, t, y, w)
    shift = correct(s, t, base, w, theta, delta)
    old = _nll(base, y, w)
    new = _nll(shift.hazards, y, w)
    conditional = _strata(s, t, base, y, w)
    reward = (
        report.synergy - 2 * torch.relu(report.synergy - conditional)
        if stratified
        else report.synergy
    )
    objective = (
        new
        + info * (0.5 * (report.ix + report.iz) - reward)
        + removal * shift.removable
        + gain * torch.relu(new - old + margin)
    )
    return InteractionLoss(_avg(objective, w), report, shift, old, new, conditional, reward)


def _options(delta, info, removal, gain, margin):
    if any(not math.isfinite(x) or x < 0 for x in (delta, info, removal, gain, margin)):
        raise ValueError("Use finite nonnegative loss coefficients and tolerances")


def interaction_loss(
    s,
    t,
    base,
    theta,
    y,
    w=None,
    *,
    delta=0.01,
    info=0.1,
    removal=0.2,
    gain=0.25,
    margin=0.0,
    stratified=True,
):
    """Full-training-fold objective. theta is a signed vector in (-1,1), e.g. .999*tanh(raw).
    Store correction.coefficients after the final update and use apply_correction on new patients.
    """
    _options(delta, info, removal, gain, margin)
    y, w = labels(y, w)
    _check_probs(y, s, t, base)
    return _interaction(
        s.double(),
        t.double(),
        base.double(),
        theta.double(),
        y,
        w,
        delta,
        info,
        removal,
        gain,
        margin,
        stratified,
    )
