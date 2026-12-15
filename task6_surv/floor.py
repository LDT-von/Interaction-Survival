"""Interaction required by *every* compatible binary-outcome completion.

The entropy-increasing flow is a mathematical witness, NOT a risk predictor.
See study/FLOOR.md. No assumption on label missingness creates a confidence
set automatically. All endpoints and reference masses are user-supplied.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


class InteractionFloor(NamedTuple):
    """Numerical bracket in bits and a witness on the normalized input mass."""

    lower_bits: float
    upper_bits: float
    flow: Tensor
    completion: Tensor
    additive: Tensor
    margin_error: float
    capacity_error: float

    @property
    def gap(self):
        return self.upper_bits - self.lower_bits


def _validate(mass, lower, upper):
    if (
        not isinstance(mass, Tensor)
        or not mass.numel()
        or mass.ndim < 2
        or any(
            not isinstance(x, Tensor)
            or x.is_complex()
            or x.requires_grad
            or x.shape != mass.shape
            or x.device != mass.device
            or not torch.isfinite(x).all()
            for x in (mass, lower, upper)
        )
        or (mass < 0).any()
        or (lower < 0).any()
        or (upper > 1).any()
        or (lower > upper).any()
    ):
        raise ValueError(
            "Supply aligned fixed nonnegative masses and 0<=lower<=upper<=1"
        )
    m = mass.double()
    n = m.sum((-2, -1), keepdim=True)
    if not ((n > 0) & torch.isfinite(n)).all() or ((m > 0) & (m / n == 0)).any():
        raise ValueError(
            "Each distribution needs a finite, positive, representable mass"
        )
    return m / n, lower.double(), upper.double()


def interval_additive_loss(
    row: Tensor,
    column: Tensor,
    mass: Tensor,
    lower: Tensor,
    upper: Tensor,
) -> Tensor:
    """Differentiable convex upper bound in bits on the ambiguity floor.

    row [...,K], column [...,L] are additive logits. Remaining tensors have
    shape [...,K,L]. Loss is per distribution. A large value after partial
    training does not establish interaction: a positive lower witness is needed.
    """
    m, lo, hi = _validate(mass, lower, upper)
    if any(
        not isinstance(x, Tensor)
        or not x.is_floating_point()
        or x.device != m.device
        or x.shape != (*m.shape[:-2], n)
        or not torch.isfinite(x).all()
        for x, n in zip((row, column), m.shape[-2:])
    ):
        raise ValueError(
            "Expected aligned finite [...,K] row and [...,L] column logits"
        )
    eta = row.double().unsqueeze(-1) + column.double().unsqueeze(-2)
    if not torch.isfinite(eta).all():
        raise FloatingPointError("Overflow in additive logits")
    # Envelope derivative, continuous even as the active face changes.
    q = eta.detach().sigmoid()
    p = q.maximum(lo).minimum(hi)
    entropy = -torch.special.xlogy(p, p) - torch.special.xlogy(1 - p, 1 - p)
    ce = p * F.softplus(-eta, threshold=40) + (1 - p) * F.softplus(eta, threshold=40)
    distance = torch.where((q < lo) | (q > hi), ce - entropy, 0.0)
    return (m * distance).sum((-2, -1)) / math.log(2.0)


def _circulation(rows, cols, candidate):
    """Extract sign-conforming cycles. Drop unbalanced paths, never add capacity."""
    import numpy as np

    start = np.where(candidate > 0, rows, cols)
    end = np.where(candidate > 0, cols, rows)
    residual = np.abs(candidate).copy()
    out = np.zeros_like(candidate)
    n = int(cols.max()) + 1
    # Each step exhausts at least one edge. A path with no successor
    # cannot contribute to a cycle at its last edge.
    while (residual > 0).any():
        active = [[] for _ in range(n)]
        for i in np.flatnonzero(residual > 0):
            active[start[i]].append(int(i))
        node = int(start[np.argmax(residual)])
        path = []
        seen = {}
        while node not in seen and active[node]:
            seen[node] = len(path)
            edge = active[node][0]
            path.append(edge)
            node = int(end[edge])
        if node not in seen:
            residual[path[-1]] = 0.0
            continue
        ids = path[seen[node] :]
        value = residual[ids].min()
        residual[ids] -= value
        out[ids] += np.sign(candidate[ids]) * value
    return out


def interaction_floor(
    mass: Tensor, lower: Tensor, upper: Tensor, *, tolerance_bits: float = 1e-8
) -> InteractionFloor:
    """Minimum necessary interaction over a [K,L] product of probability intervals.

    Uses CPU SciPy. Unsupported pairs carry zero flow. A zero lower bound is
    inconclusive unless the upper bound is also small. Outputs are numerical
    bounds, not formal interval arithmetic or sampling confidence limits.
    """
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit, entr

    m, lo, hi = _validate(mass, lower, upper)
    if (
        m.ndim != 2
        or type(tolerance_bits) not in (float, int)
        or not math.isfinite(tolerance_bits)
        or tolerance_bits <= 0
    ):
        raise ValueError("Use one [K,L] table and a finite positive tolerance")
    mask = m.cpu().numpy() > 0
    rows, cols = np.nonzero(mask)
    # Keep all indices for an additive extension to unsupported pairs.
    cols = cols + m.shape[0]
    a = np.zeros((len(rows), sum(m.shape)))
    a[np.arange(len(rows)), rows] = 1
    a[np.arange(len(rows)), cols] = 1
    w, low_edge, u = [v.cpu().numpy()[mask] for v in (m, lo, hi)]

    def entropy(x):
        return entr(x) + entr(1 - x)

    def evaluate(beta):
        eta = a @ beta
        q = expit(eta)
        p = np.clip(q, low_edge, u)
        ce = p * np.logaddexp(0.0, -eta) + (1 - p) * np.logaddexp(0.0, eta)
        value = float(w @ np.where(p == q, 0.0, ce - entropy(p)))
        return value, a.T @ (w * (q - p))

    opt = minimize(
        evaluate,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1500, gtol=1e-13, ftol=1e-15, maxls=60),
    )
    beta = opt.x
    # Refine moment balance on each active face, including nearly separated fits.
    for _ in range(80):
        value, grad = evaluate(beta)
        if np.abs(grad).max() < 5e-16:
            break
        q = expit(a @ beta)
        active = (q < low_edge) | (q > u)
        weight = w * q * (1 - q) * active
        hessian = a.T @ (weight[:, None] * a)
        step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        step /= max(1.0, float(np.abs(a @ step).max()))
        for _ in range(20):
            next_val, next_grad = evaluate(beta - step)
            if next_val <= value + 2e-15 and (
                next_val < value - 1e-14
                or np.linalg.norm(next_grad) < np.linalg.norm(grad)
            ):
                beta -= step
                break
            step *= 0.5
        else:
            break

    upper_nats, _ = evaluate(beta)
    additive = expit(beta[: m.shape[0], None] + beta[None, m.shape[0] :])
    q = additive[mask]
    p = np.clip(q, low_edge, u)
    flux = _circulation(rows, cols, w * (q - p))
    # Never enlarge an edge on an active capacity face.
    size = np.where(flux > 0, w * (1 - u), w * low_edge)
    active = flux != 0
    if active.any():
        flux *= min(1.0, float(np.min(size[active] / np.abs(flux[active]))))
    c = np.where(flux > 0, u, low_edge)
    moved = c + flux / w
    error = float(max(0.0, -moved.min(), moved.max() - 1))
    margin = float(np.abs(a.T @ flux).max())
    lower_nats = float(w @ (entropy(np.clip(moved, 0.0, 1.0)) - entropy(c)))
    if lower_nats < 0:
        flux[:] = 0.0
        lower_nats = margin = error = 0.0
    low = lower_nats / math.log(2.0)
    high = upper_nats / math.log(2.0)
    if (
        not np.isfinite([low, high, margin, error]).all()
        or error > 1e-11
        or margin > 1e-11
        or high < low - 1e-11
        or high - low > tolerance_bits
    ):
        raise FloatingPointError(
            "Could not resolve the requested entropy bracket for this table"
        )
    flow = np.zeros_like(additive)
    flow[mask] = flux
    b = torch.from_numpy(additive).to(m.device)
    return InteractionFloor(
        low,
        max(low, high),
        torch.from_numpy(flow).to(m.device),
        b.maximum(lo).minimum(hi),
        b,
        margin,
        error,
    )
