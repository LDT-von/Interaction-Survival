"""Cox fits on the training risk sets, followed by training-only Breslow calibration."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from study.survival import EDGES


def standard(a, b):
    """Constant training columns never become active on the validation fold."""
    mu, sd = a.mean(0), a.std(0)
    return tuple(
        np.divide(x - mu, sd, out=np.zeros_like(x, dtype=float), where=sd > 1e-6)
        for x in (a, b)
    )


class RiskSets:
    """Each tied death contributes the same log denominator, including tied censorings."""

    def __init__(self, frame):
        t, e = frame.time.to_numpy(float), frame.event.to_numpy(float)
        if not np.all(np.isfinite(t) & (t >= 0) & np.isin(e, [0, 1])):
            raise ValueError("Invalid training outcomes")
        self.deaths = np.flatnonzero((e == 1) & (t < EDGES[-1]))
        if not len(self.deaths):
            raise ValueError("No observed event before three years")
        times = t[self.deaths]
        self.mask = t[None, :] >= times[:, None]
        self.interval = np.searchsorted(EDGES[1:], times, side="right")

    def value_grad(self, score):
        logits = np.where(self.mask, score, -np.inf)
        den = logsumexp(logits, axis=1)
        grad = np.exp(logits - den[:, None]).sum(0)
        grad[self.deaths] -= 1
        return float((den - score[self.deaths]).mean()), grad / len(den)

    def predict(self, fitted, held):
        # No held-out centring or baseline hazard estimation. Sum one increment
        # per death, not one per distinct time. The final edge is excluded.
        den = logsumexp(np.where(self.mask, fitted, -np.inf), axis=1)
        base = np.array([
            logsumexp(-den[self.interval == j]) for j in range(len(EDGES) - 1)
        ])
        h = np.exp(np.minimum(held[:, None] + base, 6.0))
        return np.clip(-np.expm1(-h), 1e-8, 1 - 1e-8)


def ridge(sets, a, b, penalty):
    def objective(beta):
        value, grad = sets.value_grad(a @ beta)
        return value + 0.5 * penalty * (beta @ beta), a.T @ grad + penalty * beta

    fit = minimize(objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500})
    if not fit.success or np.max(np.abs(fit.jac)) > 1e-5:
        raise ArithmeticError(f"Cox ridge convergence failure: {fit.message}")
    return sets.predict(a @ fit.x, b @ fit.x)


def elastic(sets, a, b, l1=0.15, l2=1.0):
    """Proximal gradient with quadratic backtracking and an explicit KKT check."""
    def smooth(beta):
        value, grad = sets.value_grad(a @ beta)
        return value + 0.5 * l2 * (beta @ beta), a.T @ grad + l2 * beta

    beta = v = np.zeros(a.shape[1])
    step = 1.0
    for i in range(1, 2001):
        value, grad = smooth(v)
        step = min(1.0, step * 1.2)
        for _ in range(60):
            z = v - step * grad
            new = np.sign(z) * np.maximum(0, abs(z) - step * l1)
            d = new - v
            trial, g = smooth(new)
            if trial <= value + grad @ d + (d @ d) / (2 * step) + 1e-13:
                break
            step *= 0.5
        else:
            raise ArithmeticError("Cox elastic-net line search failed")
        err = np.where(new != 0, abs(g + l1 * np.sign(new)), np.maximum(0, abs(g) - l1))
        if err.max() < 1e-5:
            return sets.predict(a @ new, b @ new), int(np.count_nonzero(new))
        v = new + (i - 1) / (i + 2) * (new - beta)
        beta = new
    raise ArithmeticError("Cox elastic-net KKT tolerance not attained")


def designs(x, z, train, valid):
    # Divide by sqrt(p) to give each modality equal expected squared norm.
    def block(raw):
        a, b = standard(raw[train], raw[valid])
        return a / np.sqrt(a.shape[1]), b / np.sqrt(a.shape[1])

    wsi, rna = block(x), block(z)
    both = tuple(np.column_stack(pair) / np.sqrt(2) for pair in zip(wsi, rna))
    return {"B1_rna": rna, "B4_mean": wsi, "B7_add": both}
