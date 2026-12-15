"""Robust margin-preserving binary prediction on a fixed support.

CPU float64 optimization with optional SciPy. A supplied interval box is a
mathematical input, not automatically a population confidence set. See
study/CYCLES.md. No gradients through the optimization or the certificate.
"""

from typing import NamedTuple

import torch
from torch import Tensor


class CycleFit(NamedTuple):
    """Primal fit, objective bounds in nats and one signed improving cycle."""

    hazards: Tensor
    lower: float
    upper: float
    witness: Tensor
    derivative: float
    margin_error: float

    @property
    def gap(self):
        return self.upper - self.lower


class CycleThreshold(NamedTuple):
    """A lower witness and upper potential for the critical missing fraction."""

    fraction: float
    witness: Tensor
    attained: float
    potential: Tensor
    max_violation: float


def _inputs(mass, baseline, *tables):
    import numpy as np

    if (
        not isinstance(mass, Tensor)
        or mass.ndim != 2
        or not mass.numel()
        or any(
            not isinstance(t, Tensor)
            or t.requires_grad
            or t.is_complex()
            or t.shape != mass.shape
            or t.device != mass.device
            or not torch.isfinite(t).all()
            for t in (mass, baseline, *tables)
        )
        or (mass < 0).any()
        or not (mass > 0).any()
        or not ((baseline > 0) & (baseline < 1)).all()
        or any(not ((p >= 0) & (p <= 1)).all() for p in tables)
    ):
        raise ValueError(
            "Supply fixed aligned [K,L] exposures, interior baseline and probability tables"
        )
    w = mass.double().cpu().numpy()
    mask = w > 0
    m = w[mask] / w.sum()
    if not (m > 0).all():
        raise FloatingPointError("Exposure normalization overflow or underflow")
    rows, cols = np.nonzero(mask)
    # Compress isolated vertices. One redundant column per component is
    # harmless for the potential, which only enters via edge differences.
    rows = np.unique(rows, return_inverse=True)[1]
    cols = np.unique(cols, return_inverse=True)[1] + int(rows.max()) + 1
    a = np.zeros((len(m), int(cols.max()) + 1))
    a[np.arange(len(m)), rows] = 1.0
    a[np.arange(len(m)), cols] = -1.0
    b, *data = [t.double().cpu().numpy()[mask] for t in (baseline, *tables)]

    def dense(value, *, fill=False):
        out = baseline.double().cpu().numpy().copy() if fill else np.zeros_like(w)
        out[mask] = value
        return torch.from_numpy(out).to(device=mass.device)

    return m, b, data, a, rows, cols, dense


def _cycle(rows, cols, left, right):
    """Bellman-Ford with a zero-cost source to every active vertex."""
    import numpy as np

    n = int(cols.max()) + 1
    potential = np.zeros(n)
    pred = [None] * n
    edges = [
        (int(x), int(z), -lo, i, 1)
        for i, (x, z, lo) in enumerate(zip(rows, cols, left))
    ]
    edges += [
        (int(z), int(x), hi, i, -1)
        for i, (x, z, hi) in enumerate(zip(rows, cols, right))
    ]
    signs = np.zeros(len(left))
    eps = 8 * np.finfo(float).eps
    for _ in range(n):
        last = None
        for u, v, cost, edge, sign in edges:
            value = potential[u] + cost
            if value < potential[v] - eps * (1 + abs(value) + abs(potential[v])):
                pred[v] = (u, edge, sign)
                potential[v] = value
                last = v
        if last is None:
            return signs, potential
    for _ in range(n):
        last = pred[last][0]
    start = last
    while True:
        last, edge, sign = pred[last]
        signs[edge] += sign
        if last == start:
            break
    return signs, potential


def _slopes(b, lo, hi):
    scale = b * (1 - b)
    return (lo - b) / scale, (hi - b) / scale


def _best_response(b, lo, hi, lower, upper, slope):
    """Argmax of per-edge worst log gain minus slope*(h-b)."""
    import numpy as np

    left, right = _slopes(b, lo, hi)
    rate = np.where(slope < left, lo, hi)
    g = np.abs(slope)
    p = np.where(slope >= 0, rate, 1 - rate)
    root = 2 * p / (1 + g + np.hypot(1 - g, 2 * np.sqrt(g) * np.sqrt(1 - p)))
    h = np.where(slope >= 0, root, 1 - root)
    return np.clip(np.where((slope >= left) & (slope <= right), b, h), lower, upper)


def _profit(m, b, lo, hi, h):
    import numpy as np

    rate = np.where(h >= b, lo, hi)
    delta = h - b
    return float(
        m @ (rate * np.log1p(delta / b) + (1 - rate) * np.log1p(-delta / (1 - b)))
    )


def fit_cycle_policy(
    mass: Tensor, baseline: Tensor, lower: Tensor, upper: Tensor, *, cap: float = 0.95
) -> CycleFit:
    """Maximize worst log gain over [lower,upper], preserving row/column risks.

    All inputs are fixed [K,L]. Zero-mass pairs retain baseline. Supported
    probabilities are constrained to [(1-cap)b, b+cap(1-b)]. Check the
    returned duality gap before interpreting an approximate optimum.
    """
    import numpy as np
    from scipy.optimize import minimize

    m, b, (lo, hi), a, rows, cols, dense = _inputs(mass, baseline, lower, upper)
    if type(cap) not in (int, float) or not 0 < cap < 1 or (lower > upper).any():
        raise ValueError("Require an ordered interval box and 0<cap<1")
    low, high = (1 - cap) * b, b + cap * (1 - b)
    if (low <= 0).any() or (high >= 1).any() or (low >= b).any() or (high <= b).any():
        raise FloatingPointError("Cap or baseline too close to a probability boundary")
    left, right = _slopes(b, lo, hi)
    witness, potential = _cycle(rows, cols, left, right)
    derivative = float(np.where(witness > 0, witness * left, witness * right).sum())

    def dual(lam):
        slope = a @ lam
        h = _best_response(b, lo, hi, low, high, slope)
        delta = m * (h - b)
        return _profit(m, b, lo, hi, h) - float(slope @ delta), -(a.T @ delta)

    if derivative > 0:
        result = minimize(
            dual,
            np.zeros(a.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-12, maxiter=1000, maxls=50),
        )
        potential = result.x
        # Near a kink the dual value can converge long before its gradient.
        # Polish the fixed active set to avoid leaking into inactive cells
        # when the final flux is projected back to exact balance.
        for _ in range(8):
            before, grad = dual(potential)
            if np.abs(grad).max() < 2e-15:
                break
            rates = _best_response(b, lo, hi, low, high, a @ potential)
            free = (rates > low) & (rates < high) & (rates != b)
            p = np.where(rates > b, lo, hi)
            curvature = p / rates**2 + (1 - p) / (1 - rates) ** 2
            hessian = a.T @ ((free * m / curvature)[:, None] * a)
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
            after, updated = dual(potential - step)
            if after > before + 1e-14 or np.linalg.norm(updated) >= np.linalg.norm(
                grad
            ):
                break
            potential -= step
    bound = float(dual(potential)[0])
    h = b.copy()
    value = 0.0
    if derivative > 0:
        rates = _best_response(b, lo, hi, low, high, a @ potential)
        delta = m * (rates - b)
        # Orthogonal projection in mass space and a single inward scaling.
        delta -= a @ np.linalg.lstsq(a, delta, rcond=None)[0]
        shift = delta / m
        shrink = max(
            1.0, float(np.maximum(shift / (high - b), -shift / (b - low)).max())
        )
        feasible = b + shift / shrink
        proposed = _profit(m, b, lo, hi, feasible)
        if proposed > 0:
            h, value = feasible, proposed
    residual = float(np.abs(a.T @ (m * (h - b))).max())
    if (
        not np.isfinite([value, bound, derivative, residual]).all()
        or (np.abs(a.T @ witness) > 0).any()
        or (h < low - 2e-14).any()
        or (h > high + 2e-14).any()
        or residual > 1e-10
        or bound < value - 1e-10
        or (h <= 0).any()
        or (h >= 1).any()
    ):
        raise FloatingPointError(
            "Unstable cycle optimization. Inspect exposures and probabilities"
        )
    return CycleFit(
        dense(h, fill=True),
        value,
        max(value, bound),
        dense(witness),
        derivative,
        residual,
    )


def cycle_threshold(
    mass: Tensor, baseline: Tensor, reference: Tensor
) -> CycleThreshold:
    """Critical uniform erasure fraction with arbitrary outcome completion.

    The input reference is a complete binary law on the supported pairs.
    Bounds are population design calculations, not sampling confidence limits.
    """
    import numpy as np
    from scipy.optimize import linprog

    _, b, (p,), a, rows, cols, dense = _inputs(mass, baseline, reference)
    w = 1 / (b * (1 - b))
    score = (p - b) * w
    # First erasure at which a single additive potential is in every box.
    result = linprog(
        np.r_[np.zeros(a.shape[1]), 1.0],
        np.r_[np.c_[-a, -p * w], np.c_[a, -(1 - p) * w]],
        np.r_[-score, score],
        bounds=[(None, None)] * a.shape[1] + [(0, 1)],
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if not result.success:
        raise FloatingPointError("Could not find a feasible threshold potential")
    f = float(result.x[-1])
    g = a @ result.x[:-1]
    left, right = _slopes(b, (1 - f) * p, (1 - f) * p + f)
    violation = float(max(0.0, (left - g).max(), (g - right).max()))
    trial = max(0.0, f - 1e-9)
    witness, _ = _cycle(
        rows, cols, *_slopes(b, (1 - trial) * p, (1 - trial) * p + trial)
    )
    benefit = float(witness @ score)
    cost = float(np.where(witness > 0, witness / (1 - b), -witness / b).sum())
    attained = benefit / (benefit + cost) if benefit > 0 else 0.0
    if (
        not np.isfinite([f, attained, violation]).all()
        or violation > 1e-8
        or abs(f - attained) > 1e-8
        or (a.T @ witness).any()
    ):
        raise FloatingPointError("Threshold witness and potential disagree")
    return CycleThreshold(f, dense(witness), attained, dense(g), violation)
