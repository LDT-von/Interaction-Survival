"""Finite local-channel information audit, with a binary-target overlap bound."""

from typing import NamedTuple

import torch
from torch import Tensor
from .pid import PID, _h, _posteriors, pid


class EncodingAudit(NamedTuple):
    raw: PID
    encoded: PID
    lost_x: Tensor
    lost_z: Tensor
    lost_joint: Tensor
    overlap: Tensor
    change: Tensor
    lower: Tensor
    upper: Tensor


def _channel(channel, states, device):
    if not isinstance(channel, Tensor) or channel.is_complex():
        raise TypeError("Provide a real tensor for each local channel")
    if (
        channel.ndim < 2
        or channel.shape[-2] != states
        or not channel.numel()
        or channel.device != device
    ):
        raise ValueError("Channels must be [...,input,output] on the same device")
    rows = channel.double()
    total = rows.sum(-1, keepdim=True)
    if not ((rows >= 0).all() & torch.isfinite(total).all() & (total > 0).all()):
        raise ValueError(
            "Each channel row must have finite nonnegative mass and positive total"
        )
    return rows / total


def _overlap(x, z, u, v):
    # At t between adjacent posterior knots, the loss of a call curve is
    # intercept - t * slope_mass. Compute both affine pieces via one sort.
    batch = torch.broadcast_shapes(*(a.shape[:-2] for a in (x, z, u, v)))
    x, z, u, v = (a.expand(*batch, *a.shape[-2:]) for a in (x, z, u, v))
    rows = torch.cat((x, z, u, v), -2)
    knots, order = _posteriors(rows, x[..., :, 1].sum(-1)).sort(-1, descending=True)
    a = torch.cat((x, torch.zeros_like(z), -u, torch.zeros_like(v)), -2)
    b = torch.cat((torch.zeros_like(x), z, torch.zeros_like(u), -v), -2)

    def params(r):
        totals = r.gather(-2, order[..., None].expand_as(r)).cumsum(-2)[..., :-1, :]
        return totals[..., 1], totals.sum(-1)

    ea, ma = params(a)
    eb, mb = params(b)
    diff = ma - mb
    lo, hi = knots[..., 1:], knots[..., :-1]
    nonparallel = diff.abs() > torch.finfo(diff.dtype).eps
    cross = (ea - eb) / torch.where(nonparallel, diff, 1.0)
    cut = torch.where(nonparallel, cross.maximum(lo).minimum(hi), lo)
    # min(a,b) uses the smaller slope mass on the left and larger on the
    # right, even if the crossing was clipped. Boundary values of f are 0.
    h, mid = _h(knots), _h(cut)
    return (
        ma.minimum(mb) * (h[..., 1:] - mid) + ma.maximum(mb) * (mid - h[..., :-1])
    ).sum(-1)


def encoding_audit(mass: Tensor, x_channel: Tensor, z_channel: Tensor) -> EncodingAudit:
    """Change in synergy for a pair of independent local channels, in bits.

    Inputs [...,X,Z,2], [...,X,U] and [...,Z,V] are nonnegative masses.
    A channel is normalized by input row. Batch dimensions broadcast.
    Bounds apply to the supplied population, not an unobserved raw image.
    """
    raw = pid(mass)
    k = _channel(x_channel, mass.shape[-3], mass.device)
    kz = _channel(z_channel, mass.shape[-2], mass.device)
    p = mass.double()
    p = p / p.sum((-3, -2, -1), keepdim=True)
    q = torch.einsum("...xzy,...xu,...zv->...uvy", p, k, kz)
    coded = pid(q)
    dx, dz, dj = raw.ix - coded.ix, raw.iz - coded.iz, raw.joint - coded.joint
    overlap = _overlap(p.sum(-2), p.sum(-3), q.sum(-2), q.sum(-3))
    return EncodingAudit(
        raw,
        coded,
        dx,
        dz,
        dj,
        overlap,
        coded.synergy - raw.synergy,
        overlap - dj,
        dx + dz - overlap - dj,
    )
