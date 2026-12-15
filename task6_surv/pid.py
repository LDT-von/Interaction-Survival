"""Exact binary-target BROJA atoms in bits for finite, possibly batched sources.

The reference optimizer is eliminated using the convex-order join of the
source posteriors. Sorting, dominance and envelope switches are piecewise
differentiable. At ties autograd follows the selected branch. Finite boundary
gradients at zero probability are numerical conventions, not true derivatives.
"""

from typing import NamedTuple

import torch
from torch import Tensor


class PID(NamedTuple):
    shared: Tensor
    unique_x: Tensor
    unique_z: Tensor
    synergy: Tensor
    ix: Tensor
    iz: Tensor
    joint: Tensor
    union: Tensor


_TINY = torch.finfo(torch.float64).tiny


def _xlogx(x):
    return x * x.clamp_min(_TINY).log2()


def _weighted_h(rows):
    """Per-row mass times binary entropy, including empty rows."""
    return _xlogx(rows.sum(-1)) - _xlogx(rows).sum(-1)


def _h(t):
    return -_xlogx(t) - _xlogx(1.0 - t)


def _posteriors(rows, prior):
    mass = rows.sum(-1)
    return torch.where(mass > 0, rows[..., 1] / mass.clamp_min(_TINY), prior[..., None])


def _binary_join(x, z, y, hx, hz):
    """Expected entropy of the join, specialized to two states per source.

    A source that spans the other's posterior interval is the join. For a
    strict crossing take the lowest and highest posterior atoms intact, one
    from each source. Their joint complement is the third join atom.
    """
    rows = torch.stack((x, z), -3)
    posterior = _posteriors(rows, y[..., 1, None])
    values, order = posterior.sort(-1)
    ordered = rows.gather(-2, order.unsqueeze(-1).expand_as(rows))
    high_x = values[..., 0, 1] > values[..., 1, 1]
    high_z = values[..., 1, 1] > values[..., 0, 1]
    low_x = values[..., 0, 0] < values[..., 1, 0]
    low_z = values[..., 1, 0] < values[..., 0, 0]
    cross = (high_x & low_z) | (high_z & low_x)
    hi = torch.where(high_x[..., None], ordered[..., 0, 1, :], ordered[..., 1, 1, :])
    lo = torch.where(low_x[..., None], ordered[..., 0, 0, :], ordered[..., 1, 0, :])
    mid = (y - (hi + lo)).clamp_min(0.0)
    crossed = _weighted_h(torch.stack((lo, mid, hi), -2)).sum(-1)
    return torch.where(cross, crossed, torch.minimum(hx, hz))


def _join(x, z, y):
    """O((K+L) log(K+L)) batched call-curve upper envelope, no grid search."""
    # Sort once. Each interval between consecutive scores has two active
    # affine calls event_mass - t * mass, given by the two running totals.
    scores = _posteriors(torch.cat((x, z), -2), y[..., 1])
    knots, order = scores.sort(-1, descending=True)
    x_rows = torch.cat((x, torch.zeros_like(z)), -2)
    z_rows = torch.cat((torch.zeros_like(x), z), -2)
    index = order.unsqueeze(-1).expand_as(x_rows)
    ax = x_rows.gather(-2, index).cumsum(-2)[..., :-1, :]
    az = z_rows.gather(-2, index).cumsum(-2)[..., :-1, :]
    mx, mz = ax.sum(-1), az.sum(-1)
    # The higher mass supplies the left slope and the lower mass the right
    # slope. Clipping their intersection gives the no-crossing cases too.
    dm = mx - mz
    de = ax[..., 1] - az[..., 1]
    hi, lo = knots[..., :-1], knots[..., 1:]
    nonparallel = dm.abs() > torch.finfo(dm.dtype).eps
    intersection = de / torch.where(nonparallel, dm, 1.0)
    cut = torch.where(nonparallel, intersection.maximum(lo).minimum(hi), hi)
    h, mid = _h(knots), _h(cut)
    left = mx.maximum(mz) * (mid - h[..., 1:])
    right = mx.minimum(mz) * (h[..., :-1] - mid)
    # Below the smallest knot the call slope is -1. Above the largest it is 0.
    return (left + right).sum(-1) + h[..., -1]


def _normalized_pid(p):
    x, z = p.sum(-2), p.sum(-3)
    y = x.sum(-2)
    h = _weighted_h(y)
    hx = _weighted_h(x).sum(-1)
    hz = _weighted_h(z).sum(-1)
    hj = _weighted_h(p.flatten(-3, -2)).sum(-1)
    hu = _binary_join(x, z, y, hx, hz) if p.shape[-3:-1] == (2, 2) else _join(x, z, y)
    # Keep raw differences. A tiny negative due to roundoff is more useful
    # for diagnosing conditioning than independently clipping all four atoms.
    return PID(
        h - hx - hz + hu, hz - hu, hx - hu, hu - hj, h - hx, h - hz, h - hj, h - hu
    )


def pid(p: Tensor) -> PID:
    """Compute per-distribution BROJA in bits from [...,K,L,2] masses or counts.

    Last axis is binary outcome (0,1). Results are float64 with shape [...].
    Positive total mass is required for each distribution. Empty states are fine.
    """
    if not isinstance(p, Tensor) or p.is_complex():
        raise TypeError("Expected a real tensor of masses")
    if p.ndim < 3 or p.shape[-1] != 2 or not p.numel():
        raise ValueError("Expected non-empty [...,K,L,2] masses")
    p = p.double()
    total = p.sum((-3, -2, -1), keepdim=True)
    if not ((p >= 0).all() & torch.isfinite(total).all() & (total > 0).all()):
        raise ValueError(
            "Expected finite nonnegative masses with positive finite totals"
        )
    return _normalized_pid(p / total)


def _soft_pid(x, z, y, w):
    """Unchecked per-period path for validated [N,T] float64 training inputs."""
    y = torch.where(w > 0, y, 0.0)
    a = torch.stack((1.0 - x, x), -1)
    b = torch.stack((1.0 - z, z), -1)
    gates = (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(-2)
    cases = torch.stack((1.0 - y, y), -1) * (w / w.sum(0)).unsqueeze(-1)
    p = torch.bmm(gates.permute(1, 2, 0), cases.transpose(0, 1))
    return _normalized_pid(p.reshape(-1, 2, 2, 2))


def soft_pid(x: Tensor, z: Tensor, y: Tensor, w: Tensor) -> PID:
    """Per-period BROJA bits from [N,T] high-state probabilities, labels and weights.

    Conditional on the row and period, each modality draws its binary state
    independently. Outcomes are binary when observed. Zero-weight labels may
    be missing. Each period is normalized separately over its own risk set.
    """
    args = x, z, y, w
    if any(not isinstance(v, Tensor) or v.is_complex() for v in args):
        raise TypeError("Expected real probability, label and weight tensors")
    if (
        x.ndim != 2
        or not x.numel()
        or any(v.shape != x.shape or v.device != x.device for v in args)
    ):
        raise ValueError("Expected aligned [N,T] tensors on one device")
    if y.requires_grad or w.requires_grad:
        raise ValueError("Labels and weights must be fixed")
    x, z, y, w = (v.double() for v in args)
    total = w.sum(0)
    valid = (
        (
            (x >= 0)
            & (x <= 1)
            & (z >= 0)
            & (z <= 1)
            & (w >= 0)
            & ((w == 0) | (y == 0) | (y == 1))
        ).all()
        & torch.isfinite(total).all()
        & (total > 0).all()
    )
    if not valid:
        raise ValueError(
            "Expected probabilities, supported binary labels and nonnegative weights with positive finite period sums"
        )
    return _soft_pid(x, z, y, w)
