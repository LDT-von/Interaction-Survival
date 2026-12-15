"""Task V. Binary hazard tables with fixed gates and margins, float64 throughout.

All optimizers work in a null space of the equality constraints. The two
endpoint entropies have curvature 4 at 1/2. Log loss uses natural logarithms.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize, nnls

POWERS = (4 / 3, 5 / 3)
SCALE = 4 / sum(2 * g * (g - 1) * 0.5 ** (g - 2) for g in POWERS)


def values(x):
    """Last axis indexes negative Shannon entropy and centered double power."""
    x = np.asarray(x, dtype=float)
    y = 1 - x
    return np.stack((x*np.log(x) + y*np.log1p(-x),
                     SCALE*sum(x**g + y**g - 1 for g in POWERS)), axis=-1)


def slopes(x):
    x = np.asarray(x, dtype=float)
    return np.stack((np.log(x) - np.log1p(-x),
                     SCALE*sum(g*(x**(g-1) - (1-x)**(g-1)) for g in POWERS)), axis=-1)


def divergence(x, y, t):
    return (values(x) - values(y) - slopes(y)*(np.asarray(x)-y)[..., None]) @ mix(t)


def mix(t):
    if not 0 <= t <= 1:
        raise ValueError("Score weight must lie in [0,1]")
    return np.array([1-t, t])


def nll(y, p):
    return -np.asarray(y)*np.log(p) - (1-np.asarray(y))*np.log1p(-p)


def gate_matrix(gates, cells):
    g = np.asarray(gates, dtype=float)
    if (g.ndim != 2 or g.shape[1] != cells or not np.isfinite(g).all()
            or (g < 0).any() or not np.allclose(g.sum(1), 1, atol=1e-10, rtol=0)):
        raise ValueError("Expected a matrix of probability rows, one per patient")
    return g


def supported(gates, labels, weights):
    g = np.asarray(gates, dtype=float)
    w = np.asarray(weights, dtype=float)
    y = np.asarray(labels, dtype=float)
    if (g.ndim != 2 or w.shape != (len(g),) or w.shape != y.shape or not np.isfinite(w).all()
            or w.min(initial=0) < 0 or not 0 < w.sum() < np.inf):
        raise ValueError("Expected aligned labels and nonnegative weights of positive total")
    use = w > 0
    if not np.isin(y[use], (0, 1)).all():
        raise ValueError("Supported outcomes must be binary")
    return gate_matrix(g[use], g.shape[1]), y[use], w[use]/w.sum()


@dataclass(frozen=True)
class Solution:
    h: np.ndarray
    t: float
    loss: float
    stationarity: float


def _optimize(x0, basis, eps, objective):
    """Minimize a convex differentiable objective (value, gradient) in the box."""
    d = basis.shape[1]
    if not d:
        return x0.copy(), 0.
    if d == 1:
        direction = basis[:, 0]
        active = np.abs(direction) > 1e-15
        a = (eps-x0[active])/direction[active]
        b = (1-eps-x0[active])/direction[active]
        lo, hi = np.minimum(a, b).max(), np.maximum(a, b).min()
        def derivative(z):
            return objective(np.clip(x0+direction*z, eps, 1-eps))[1] @ direction
        if derivative(lo) >= 0:
            z = lo
        elif derivative(hi) <= 0:
            z = hi
        else:
            z = brentq(derivative, lo, hi, xtol=1e-15)
        x = x0 + z*direction
    else:
        def evaluate(z):
            raw = x0 + basis @ z
            clipped = np.clip(raw, eps, 1-eps)
            val, grad = objective(clipped)
            # SLSQP can probe infeasible points before a step is accepted.
            return val + grad @ (raw-clipped), basis.T @ grad
        limits = np.r_[x0-eps, 1-eps-x0]
        matrix = np.vstack([basis, -basis])
        cons = dict(type="ineq", fun=lambda z: limits + matrix @ z, jac=lambda z: matrix)
        result = minimize(evaluate, np.zeros(d), jac=True, method="SLSQP",
                          constraints=[cons], options={"ftol": 1e-14, "maxiter": 500})
        if not result.success:
            raise ArithmeticError(result.message)
        x = x0 + basis @ result.x
    clipped = np.clip(x, eps, 1-eps)
    if np.max(abs(x-clipped)) > 1e-10:
        raise ArithmeticError("Box feasibility lost")
    grad = basis.T @ objective(clipped)[1]
    normals = np.vstack([basis[clipped <= eps+1e-9], -basis[clipped >= 1-eps-1e-9]])
    residual = nnls(normals.T, grad)[1] if normals.size else np.linalg.norm(grad)
    if not residual < 3e-6:
        raise ArithmeticError(f"Projected stationarity residual {residual:g}")
    return clipped, float(residual)


class Interaction:
    """A single at-risk population. All h arrays below are flattened in row order."""

    def __init__(self, mass, anchor, eps=1e-6):
        m = np.asarray(mass, dtype=float)
        if (m.ndim != 2 or min(m.shape) < 2 or not np.isfinite(m).all() or m.min() <= 0
                or abs(m.sum()-1) > 1e-9 or not 0 < eps < .5):
            raise ValueError("Expected positive normalized K by L mass and 0 < eps < 1/2")
        self.shape, self.m, self.eps = m.shape, m.flatten(), eps
        self.anchor = np.asarray(anchor, dtype=float).flatten()
        k, cols = self.shape
        self.A = np.vstack([np.repeat(np.eye(k), cols, axis=1), np.tile(np.eye(cols), k)])*self.m
        self.U = null_space(self.A, rcond=1e-12)
        if self.U.shape[1] != (k-1)*(cols-1):
            raise ArithmeticError("Mass matrix numerically rank deficient")
        self.check(self.anchor)
        self.refs = [self.reference(t) for t in (0., 1.)]
        self.offset = np.array([self.F(ref.h)[i] for i, ref in enumerate(self.refs)])
        self.center = self._saddle(self.anchor, self.U)
        self.base = float(max(self.costs(self.center.h)))

    @classmethod
    def from_training(cls, gates, y, w, shape, pseudo=1., eps=1e-6):
        """One symmetric pseudo-count of total mass pseudo per cell, training only."""
        if not np.isfinite(pseudo) or pseudo <= 0:
            raise ValueError("Use a positive smoothing mass")
        g, y, a = supported(gates, y, w)
        mass = a @ g
        if (mass <= 0).any():
            missing = np.flatnonzero(mass <= 0).tolist()
            raise ValueError(f"Zero weight in flattened cells {missing}; merge unsupported states")
        # Use original IPCW counts for smoothing, not proportions.
        s = np.sum(w)
        anchor = ((a*y) @ g*s + pseudo/2)/(mass*s + pseudo)
        return cls(mass.reshape(shape), anchor, eps)

    def check(self, h):
        x = np.asarray(h, dtype=float).reshape(-1)
        if (len(x) != len(self.m) or not np.isfinite(x).all()
                or x.min() < self.eps-1e-12 or x.max() > 1-self.eps+1e-12
                or np.max(np.abs(self.A @ (x-self.anchor))) > 1e-9):
            raise ValueError("Hazards must satisfy the box and both sets of event margins")
        return x

    def F(self, h):
        return self.m @ values(h)

    def costs(self, h):
        return self.F(self.check(h))-self.offset

    def reference(self, t):
        v = mix(t)
        def obj(x):
            return self.F(x) @ v, self.m*(slopes(x) @ v)
        x, resid = _optimize(self.anchor, self.U, self.eps, obj)
        return Solution(self.check(x), float(t), float(obj(x)[0]), resid)

    def _saddle(self, x0, basis, data=None, rho=1.):
        """Dual in the mixture weight; offsets stay at their respective endpoints."""
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("Positive penalty required")
        def target(x):
            if data is None:
                return 0., np.zeros_like(x)
            g, y, a = data
            p = g @ x
            return a @ nll(y, p), g.T @ (a*(p-y)/(p*(1-p)))
        def solve(t):
            v = mix(t)
            def obj(x):
                loss, grad = target(x)
                return (loss + rho*((self.F(x)-self.offset) @ v),
                        grad + rho*self.m*(slopes(x) @ v))
            x, resid = _optimize(x0, basis, self.eps, obj)
            cost = self.costs(x)
            primal = target(x)[0] + rho*max(cost)
            return Solution(x, float(t), float(primal), resid), cost[1]-cost[0]
        left, dl = solve(0.)
        if dl <= 0:
            return left
        right, dr = solve(1.)
        if dr >= 0:
            return right
        t = brentq(lambda u: solve(u)[1], 0., 1., xtol=1e-12)
        out, diff = solve(t)
        if rho*abs(diff) > 1e-7:
            raise ArithmeticError("Mixture equalization failed")
        return out

    def fit(self, gates, y, w, rho=.1):
        """Fit a table for frozen patient gates using log loss plus worst endpoint cost."""
        data = supported(gates, y, w)
        g, _, a = data
        if g.shape[1] != len(self.m) or not np.allclose(a@g, self.m, atol=1e-9, rtol=0):
            raise ValueError("Use the same reference population as the anchor")
        opt = self._saddle(self.anchor, self.U, data, rho)
        return Solution(opt.h, opt.t, opt.loss-rho*self.base, opt.stationarity)

    def fit_single(self, gates, y, w, t, rho=.1):
        """Matched ablation with one fixed score (rho=0 permits an unpenalized fit)."""
        g, y, a = supported(gates, y, w)
        if (not np.isfinite(rho) or rho < 0 or g.shape[1] != len(self.m)
                or not np.allclose(a@g, self.m, rtol=0, atol=1e-9)):
            raise ValueError("Check penalty and reference mass")
        v = mix(t)
        bias = self.reference(t).loss
        def objective(h):
            p = g @ h
            return (a @ nll(y, p) + rho*(self.F(h) @ v - bias),
                    g.T @ (a*(p-y)/(p*(1-p))) + rho*self.m*(slopes(h) @ v))
        x, resid = _optimize(self.anchor, self.U, self.eps, objective)
        return Solution(self.check(x), float(t), float(objective(x)[0]), resid)

    def profile_min(self, h):
        """Least cost when each mixture may re-fit its own reference."""
        x = self.check(h)
        cache = {float(i): self.refs[i] for i in (0, 1)}
        def stats(t):
            if t not in cache:
                cache[t] = self.reference(t)
            delta = self.F(x)-self.F(cache[t].h)
            return float(delta @ mix(t)), float(delta[1]-delta[0])
        if stats(0.)[1] >= 0:
            t = 0.
        elif stats(1.)[1] <= 0:
            t = 1.
        else:
            t = brentq(lambda u: stats(u)[1], 0., 1., xtol=1e-12)
        return float(t), stats(t)[0]

    def decompose(self, h, gates, weights):
        """Use only reference patients with positive weight. Report per-period costs."""
        x = self.check(h)
        w = np.asarray(weights, dtype=float)
        g, _, a = supported(gates, np.zeros_like(w), w)
        if g.shape[1] != len(x) or not np.allclose(a@g, self.m, rtol=0, atol=1e-9):
            raise ValueError("Gate mass must match the reference")
        visible_map = g @ self.U
        _, sv, vh = np.linalg.svd(visible_map, full_matrices=(len(g) < self.U.shape[1]))
        rank = int((sv > 1e-11).sum())
        basis = self.U @ vh[rank:].T
        lift = self._saddle(x, basis)
        mismatch = np.max(abs(g @ (x-lift.h)))
        if mismatch > 1e-9:
            raise ArithmeticError("Numerical rank decision changed predictions")
        total = max(self.costs(x))
        required, removable = lift.loss-self.base, total-lift.loss
        lower = 2 * (a @ (g @ (x-self.center.h))**2)
        hidden_lower = 2 * (self.m @ (x-lift.h)**2)
        overlap = float(a @ (g/self.m).min(1))
        patient = a @ divergence(g @ x, g @ self.center.h, self.center.t)
        grid = self.m @ divergence(lift.h, self.center.h, self.center.t)
        if min(required-grid, (1-overlap)*grid-patient, patient-lower,
               removable-hidden_lower) < -1e-7:
            raise ArithmeticError("Strong convexity bound violated")
        return dict(endpoint=self.costs(x).tolist(), total=float(total),
                    disagreement=self.base, required=float(required), removable=float(removable),
                    required_lower=float(lower), removable_lower=float(hidden_lower),
                    patient_divergence=float(patient), overlap=overlap, lift_divergence=float(grid),
                    patient_mismatch=float(mismatch), rank=rank, hidden=basis.shape[1],
                    singular_values=sv.tolist())

    def explain(self, h, gates):
        """Per-patient signed hazard changes. A fixed reference is used at inference."""
        x = self.check(h)
        g = gate_matrix(gates, len(x))
        cells = g*(x-self.center.h)
        shifts = np.stack([g @ (x-ref.h) for ref in self.refs], axis=-1)
        return dict(risk=g@x, reference=g@self.center.h, change=cells.sum(1),
                    cells=cells.reshape((-1, *self.shape)), endpoint_changes=shifts)

    def direction_2x2(self, h, atol=1e-9):
        """Sign of diagonal minus off-diagonal interaction, over increasing links."""
        if self.shape != (2, 2):
            raise ValueError("This diagnostic requires two binary concepts")
        x = self.check(h)
        if min(x.min()-self.eps, 1-self.eps-x.max()) <= atol:
            raise ValueError("This diagnostic requires a strictly interior candidate")
        diff = np.sort(x[[0, 3]]) - np.sort(x[[1, 2]])
        if atol < 0:
            raise ValueError("Require nonnegative tolerance")
        if (diff > atol).all():
            sign = "positive"
        elif (diff < -atol).all():
            sign = "negative"
        elif diff.min() < -atol and diff.max() > atol:
            sign = "link_dependent"
        else:
            sign = "ties_or_unresolved"
        contrast = np.array([1., -1., -1., 1.]) @ slopes(x)
        return dict(sorted_differences=diff.tolist(), all_strictly_increasing=sign,
                    endpoint_contrasts=contrast.tolist())

    def tolerant_2x2(self, h, gates, weights, delta):
        """Least centered cost if reference-patient hazard RMS may change by delta."""
        if not np.isfinite(delta) or delta < 0 or self.shape != (2, 2):
            raise ValueError("Requires delta >= 0 and a 2 by 2 table")
        x = self.check(h)
        g, _, a = supported(gates, np.zeros_like(weights, dtype=float), weights)
        if g.shape[1] != 4 or not np.allclose(a@g, self.m, rtol=0, atol=1e-9):
            raise ValueError("Gate mass must match the reference")
        change = x-self.center.h
        distance = float(np.sqrt(a @ (g @ change)**2))
        fraction = 0. if distance <= max(delta, 1e-14) else 1-delta/distance
        lift = self.center.h + fraction*change
        return dict(rms_to_center=distance, fraction=fraction,
                    required=float(max(self.costs(lift))-self.base),
                    lower=2*max(0., distance-delta)**2)


def fit_survival(gates, shape, outcomes, weights, rho=.1, pseudo=1.):
    """Same pre-defined patient gates for all periods. Pass aligned n x T labels/weights."""
    y, w = np.asarray(outcomes), np.asarray(weights)
    if y.ndim != 2 or y.shape != w.shape or y.shape[0] != len(gates) or y.shape[1] < 1:
        raise ValueError("Expected one row per patient and a column per hazard interval")
    periods = []
    for yt, wt in zip(y.T, w.T):
        model = Interaction.from_training(gates, yt, wt, shape, pseudo=pseudo)
        periods.append((model, model.fit(gates, yt, wt, rho=rho)))
    return periods


def explain_survival(periods, gates):
    """Evaluate held-out gates without labels. Attribute cumulative risk at every horizon.

    Integrate along the straight line from the reference hazard vector to the fit.
    Per-horizon cell contributions sum to reference survival minus fitted survival.
    """
    if not periods:
        raise ValueError("Expected at least one fitted interval")
    rows = [m.explain(opt.h, gates) for m, opt in periods]
    h, b, d = [np.stack([r[k] for r in rows], axis=1) for k in ("risk", "reference", "cells")]
    cells = np.zeros_like(d)
    nodes, weights = np.polynomial.legendre.leggauss((len(periods)+1)//2)
    for node, weight in zip((nodes+1)/2, weights/2):
        # Differentiate 1-prod(1-p_t) recursively along the path.
        surv = np.ones(len(gates))
        attribution = np.zeros_like(d[:, 0])
        for t in range(len(periods)):
            step = 1-b[:, t]-node*(h[:, t]-b[:, t])
            attribution = step[:, None, None]*attribution + surv[:, None, None]*d[:, t]
            cells[:, t] += weight*attribution
            surv *= step
    s, s0 = np.cumprod(1-h, axis=1), np.cumprod(1-b, axis=1)
    if not np.allclose(s0-s, cells.sum(axis=(2, 3)), atol=1e-10, rtol=0):
        raise ArithmeticError("Cumulative risk reconstruction failed")
    return dict(hazards=h, reference_hazards=b, hazard_cells=d, survival=s,
                reference_survival=s0, risk_difference=s0-s, cumulative_cells=cells)
