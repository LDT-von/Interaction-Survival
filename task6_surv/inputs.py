"""Training and testing bridges for two-sided encoders and discrete survival."""

from typing import NamedTuple

import torch
from torch import Tensor

from .atoms import SplitPID, split_pid
from .objectives import _check_probs, labels


class ObservedCounts(NamedTuple):
    events: Tensor
    controls: Tensor
    unknown: Tensor


class Alignment(NamedTuple):
    loss: Tensor
    by_coordinate: Tensor
    predicted: SplitPID
    target: SplitPID


def soft_counts(x: Tensor, z: Tensor, y: Tensor, w: Tensor | None = None) -> Tensor:
    """Map [N,T] gate probabilities and labels to weighted [T,2,2,2] counts.

    Gate draws are conditionally independent given patient and period.
    Gradients reach both gate networks. Fixed weights may be zero on unknown
    labels. These are training masses, not integer inputs to exact tests.
    """
    y, w = labels(y, w)
    _check_probs(y, x, z)
    x, z = x.double(), z.double()
    g = torch.stack(((1 - x) * (1 - z), (1 - x) * z, x * (1 - z), x * z), -1)
    outcomes = torch.stack(((1 - y) * w, y * w), -1)
    return torch.bmm(
        g.transpose(0, 1).transpose(1, 2), outcomes.transpose(0, 1)
    ).reshape(-1, 2, 2, 2)


def alignment_loss(
    x: Tensor,
    z: Tensor,
    y: Tensor,
    w: Tensor | None,
    reference: Tensor,
    *,
    weights=(1.0, 1.0, 1.0, 1.0, 1.0),
) -> Alignment:
    """Match five information coordinates to a fixed reference per period.

    reference is a [T,2,2,2] training table with binary outcome last. Each
    orientation must be chosen in advance. Matching the information values
    alone cannot identify encoders; add supervised prediction loss. Use the
    entire reference population or an explicitly justified sampling design.
    """
    counts = soft_counts(x, z, y, w)
    if (
        not isinstance(reference, Tensor)
        or reference.device != counts.device
        or reference.requires_grad
        or reference.shape != counts.shape
    ):
        raise ValueError(
            "Match fixed training reference [T,2,2,2] to the learned table"
        )
    strength = torch.as_tensor(weights, device=counts.device, dtype=counts.dtype)
    if (
        strength.shape != (5,)
        or strength.requires_grad
        or not ((strength >= 0) & torch.isfinite(strength)).all()
    ):
        raise ValueError("Specify five fixed finite nonnegative loss weights")
    learned, target = split_pid(counts), split_pid(reference)
    penalty = (learned.targets() - target.targets()).square()
    return Alignment((penalty * strength).sum(-1).mean(), penalty, learned, target)


@torch.no_grad()
def observed_counts(
    x: Tensor, z: Tensor, time: Tensor, event: Tensor, edges: Tensor
) -> ObservedCounts:
    """Integer event, non-event and cumulative-unknown counts for exact tests.

    x,z are fixed binary states [N] at entry. time>=0, event=1 for observed
    failure, 0 for right censoring. Intervals are [left,right), starting
    at zero. Failure at the right endpoint counts as a completed non-event
    in that interval. Count prior censors as unknown in all later periods.
    Provide one independently sampled row per patient and no IPC weights.
    """
    args = x, z, time, event, edges
    if any(not isinstance(a, Tensor) or a.is_complex() for a in args):
        raise TypeError("Use real tensors")
    if (
        time.ndim != 1
        or not time.numel()
        or any(v.shape != time.shape for v in (x, z, event))
        or edges.ndim != 1
        or len(edges) < 2
        or any(v.device != time.device or v.requires_grad for v in args)
    ):
        raise ValueError("Use aligned fixed [N] vectors and [T+1] edges on one device")
    if not all(((v == 0) | (v == 1)).all() for v in (x, z, event)) or not (
        (time >= 0).all()
        & torch.isfinite(time).all()
        & torch.isfinite(edges).all()
        & (edges[0] == 0)
        & (edges[1:] > edges[:-1]).all()
    ):
        raise ValueError(
            "Use binary states and events, valid times, and increasing edges from zero"
        )
    idx = 2 * x.long() + z.long()
    t = time.double()[:, None]
    cuts = edges.double()
    ev = event.bool()[:, None]
    reached = t >= cuts[1:]
    cases = ev & (t >= cuts[:-1]) & ~reached
    missing = ~ev & ~reached
    gates = torch.nn.functional.one_hot(idx, 4).double()

    def aggregate(mask):
        return (mask.double().T @ gates).long().reshape(-1, 2, 2)

    return ObservedCounts(*(aggregate(mask) for mask in (cases, reached, missing)))
