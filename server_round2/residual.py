"""Frozen WSI hazard plus a two-coefficient cross-fitted RNA/interaction correction."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from server_bench.cox import standard

L1 = 0.004
L2 = 0.08
LIMIT = 0.5


def features(train, held, base, w):
    """Residualize under the training Bernoulli loss curvature in each period."""
    a, b = standard(train, held)
    a, b = np.tanh(a), np.tanh(b)
    da = np.column_stack((np.ones(len(a)), a))
    db = np.column_stack((np.ones(len(b)), b))
    pa = np.column_stack((a[:, 1], a[:, 0] * a[:, 1]))
    pb = np.column_stack((b[:, 1], b[:, 0] * b[:, 1]))
    u = np.empty((*w.shape, 2))
    v = np.empty((len(b), w.shape[1], 2))
    curvature = w * base * (1 - base)
    error = 0.0
    for t, weight in enumerate(curvature.T):
        if not weight.sum() > 0:
            raise ValueError("No effective training support in an interval")
        root = np.sqrt(weight)
        for j in range(2):
            # RNA is orthogonal to intercept and x. The product also removes z.
            d = da[:, :2 + j]
            coef = np.linalg.lstsq(root[:, None] * d, root * pa[:, j], rcond=1e-7)[0]
            u[:, t, j] = pa[:, j] - d @ coef
            v[:, t, j] = pb[:, j] - db[:, :2 + j] @ coef
            err = np.max(np.abs(d.T @ (weight * u[:, t, j]))) / weight.sum()
            error = max(error, float(err))
    if error > 1e-6 or not np.isfinite(v).all():
        raise ArithmeticError("Training orthogonality check failed")
    return u, v, error


def fit(base, u, y, w, *, interaction):
    """Solve the two convex half-box problems so L1 can turn off the interaction."""
    offset = logit(base)
    if u.shape != (*base.shape, 2) or y.shape != base.shape or w.shape != base.shape:
        raise ValueError("Invalid residual training layout")
    if not np.isfinite(offset).all() or not (w >= 0).all() or not w.sum() > 0:
        raise ValueError("Invalid offset or censor weights")
    solutions = []
    for sign in ((1.0, -1.0) if interaction else (1.0,)):
        design = u * np.array([1.0, sign])

        def objective(magnitude):
            score = offset + design @ magnitude
            ce = (w * (np.logaddexp(0, score) - y * score)).sum() / w.sum()
            residual = w * (expit(score) - y) / w.sum()
            grad = np.einsum("nt,ntj->j", residual, design)
            penalty = L1 * magnitude.sum() + 0.5 * L2 * (magnitude @ magnitude)
            return ce + penalty, grad + L1 + L2 * magnitude

        upper = np.array([LIMIT, LIMIT if interaction else 0.0])
        solution = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                            bounds=list(zip(np.zeros(2), upper)),
                            options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 200})
        value, grad = objective(solution.x)
        kkt = solution.x - np.clip(solution.x - grad, 0, upper)
        if not solution.success or not np.max(abs(kkt)) <= 1e-6:
            raise ArithmeticError("Residual head did not converge")
        solutions.append((value, solution.x * [1.0, sign]))
    return min(solutions, key=lambda item: item[0])[1]


def apply(base, v, coef):
    if not np.any(coef):
        return base.copy()
    return np.clip(expit(logit(base) + v @ coef), 1e-8, 1 - 1e-8)


def predict(train_scores, held_scores, base_train, base_held, obs):
    u, v, error = features(train_scores, held_scores, base_train, obs.w)
    add = fit(base_train, u, obs.y, obs.w, interaction=False)
    full = fit(base_train, u, obs.y, obs.w, interaction=True)
    off = full * [1, 0]
    out = {key: apply(base_held, v, coef) for key, coef in
           (("R_add", add), ("R_full", full), ("R_off", off))}
    audit = dict(rna_add=float(add[0]), rna_full=float(full[0]), gamma=float(full[1]),
                 orthogonality_error=error,
                 interaction_rms=float(np.sqrt(np.mean((out["R_full"] - out["R_off"]) ** 2))))
    return out, audit
