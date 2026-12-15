"""Train or solve a single prediction against every completion's own additive oracle."""

from itertools import product
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .evidence import additive_nll
from .missing import _confidence_counts, _observed, missing_interaction

# Padding for double-precision projection and scoring, not a statistical error bar.
_PAD = 1.0e-11


def _check(t, shape, device, text):
    if (
        not isinstance(t, Tensor)
        or not t.is_floating_point()
        or t.shape != shape
        or t.device != device
        or not torch.isfinite(t).all()
    ):
        raise ValueError(text)
    return t.double()


def _prob(t, shape, device):
    p = _check(t, shape, device, "Use matching finite floating probability tables")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must be in [0,1]")
    return p


class MarginFit(NamedTuple):
    """Fixed-baseline proposal, its worst gain, and the actual gated prediction.

    flux is the proposed event-mass change in the first cell. risk is the
    final table, with zero change wherever enabled is false.
    """

    risk: Tensor
    proposal: Tensor
    flux: Tensor
    aligned: Tensor
    enabled: Tensor
    proposal_gain: Tensor
    deployed_gain: Tensor

    def predict(self, x: Tensor, z: Tensor) -> Tensor:
        """Look up hard codes [N,*batch] without pooling or refitting."""
        return _lookup(self.risk, x, z)


def _lookup(risk, x, z):
    batch = risk.shape[:-2]
    if (
        any(
            not isinstance(t, Tensor)
            or t.is_complex()
            or t.device != risk.device
            or t.ndim != len(batch) + 1
            or t.shape[1:] != batch
            or not ((t == 0) | (t == 1)).all()
            for t in (x, z)
        )
        or x.shape != z.shape
    ):
        raise ValueError("Use matching binary codes [N,*batch] on the table device")
    table = risk.flatten(-2).unsqueeze(0).expand(len(x), *batch, 4)
    return table.gather(-1, (2 * x.long() + z.long()).unsqueeze(-1)).squeeze(-1)


class RobustFit(NamedTuple):
    """Feasible predictions and simplex witnesses. Bounds are in nats per subject."""

    risk: Tensor
    weights: Tensor
    lower_nats: Tensor
    upper_nats: Tensor
    support: Tensor

    @property
    def gap(self):
        return self.upper_nats - self.lower_nats

    def select(self, baseline: Tensor, *, margin: float = 0.0) -> Tensor:
        """Use the fitted table only where its lower bound beats margin.

        Supply a fixed external risk table [...,2,2]. Unsupported cells always
        use baseline. A fallback does not inherit the fitted table's bound.
        """
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Use a finite nonnegative margin in nats")
        b = _prob(baseline, self.risk.shape, self.risk.device)
        return torch.where(
            (self.lower_nats > margin)[..., None, None] & self.support, self.risk, b
        )


def _minimize(e, c, a, tolerance, steps):
    """Solve one small dual. Only the returned simplex point is trusted."""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import xlogy

    # Collapse identical vertices when some cells have no unknown mass.
    _, idx = np.unique(np.column_stack((e, c)), axis=0, return_index=True)
    weights = np.zeros(len(a))
    if len(idx) == 1:
        weights[idx[0]] = 1.0
        return weights
    e, c, a = e[idx], c[idx], a[idx]
    n = len(idx)
    tiny = np.finfo(float).tiny

    def fg(w):
        x, y = w @ e, w @ c
        t = x + y
        lt = np.log(np.maximum(t, tiny))
        d = (
            a
            + e @ (np.log(np.maximum(x, tiny)) - lt)
            + c @ (np.log(np.maximum(y, tiny)) - lt)
        )
        val = w @ a + (xlogy(x, x) + xlogy(y, y) - xlogy(t, t)).sum()
        return val, d

    initial = np.ones(n) / n
    result = minimize(
        fg,
        initial,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * n,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1.0,
            "jac": lambda w: np.ones(n),
        },
        options={"maxiter": steps, "ftol": 1e-14},
    )
    w = np.maximum(0.0, result.x)
    if not (np.isfinite(w).all() and w.sum() > 0):
        w = initial
    w /= w.sum()
    # Work in the affine hull of active corners. Its dimension is at most
    # four, even when all 16 vertices have nonzero weights. Scale each
    # coordinate to its binary flag before testing dependence, so a rare
    # cell is not silently dropped.
    design = np.column_stack((np.ones(n), (e > e.min(0)) | (c < c.max(0))))
    for step in range(steps):
        value, d = fg(w)
        i = int(d.argmin())
        if value - d[i] <= tolerance:
            break
        active = np.flatnonzero(w > 0)
        if len(active) > 1 and step % 8 != 7:
            _, s, vt = np.linalg.svd(design[active].T)
            if (s > 1e-9).sum() < len(active):
                # Keep all four mixture probabilities unchanged and remove a
                # vertex in the direction of nonincreasing oracle cost.
                u = vt[-1]
                u[np.abs(u) < 1e-12] = 0.0
                if u @ a[active] > 0:
                    u *= -1
                k = int(
                    np.argmin(
                        np.divide(
                            w[active], -u, out=np.full(len(u), np.inf), where=u < 0
                        )
                    )
                )
                w[active] += (w[active[k]] / -u[k]) * u
                w[active[k]] = 0.0
                w = np.maximum(w, 0.0)
                w /= w.sum()
                continue
            # One restricted Newton step, truncated at the simplex face.
            # This avoids slow coordinate exchanges for very unequal masses.
            grad = d[active[1:]] - d[active[0]]
            if np.max(np.abs(grad)) > tolerance * 0.25:
                de = e[active[1:]] - e[active[0]]
                dc = c[active[1:]] - c[active[0]]
                hess = (de / np.maximum(w @ e, tiny)) @ de.T + (
                    dc / np.maximum(w @ c, tiny)
                ) @ dc.T
                change = np.linalg.lstsq(hess, -grad, rcond=1e-14)[0]
                u = np.r_[-change.sum(), change]
                descent = float(change @ grad)
                if descent < -1e-27 and np.isfinite(u).all():
                    caps = np.divide(
                        w[active], -u, out=np.full(len(u), np.inf), where=u < 0
                    )
                    k = int(caps.argmin())
                    scale = min(1.0, caps[k])
                    for _ in range(12):
                        trial = w.copy()
                        trial[active] = np.maximum(w[active] + scale * u, 0.0)
                        if scale == caps[k]:
                            trial[active[k]] = 0.0
                        trial /= trial.sum()
                        if fg(trial)[0] <= value + 0.01 * descent * scale + 2e-15:
                            w = trial
                            break
                        scale *= 0.5
                    else:
                        scale = 0.0
                    if scale > 0:
                        continue
        # Admit a new vertex or use a safe pairwise line search.
        j = int(np.where(w > 0, d, -np.inf).argmax())
        if i == j:
            break
        unit = np.zeros(n)
        unit[i], unit[j] = 1.0, -1.0
        lo, hi = 0.0, w[j]
        de, dc = e[i] - e[j], c[i] - c[j]
        x, y = w @ e, w @ c

        # Total input mass is constant, so log(total) cancels.
        def slope(t):
            return (
                a[i]
                - a[j]
                + de @ np.log(np.maximum(x + t * de, tiny))
                + dc @ np.log(np.maximum(y + t * dc, tiny))
            )

        if slope(hi) > 0:
            for _ in range(45):
                mid = (lo + hi) * 0.5
                if slope(mid) < 0:
                    lo = mid
                else:
                    hi = mid
        w += hi * unit
    weights[idx] = w / w.sum()
    return weights


class CompletionGame(nn.Module):
    """Worst excess log loss relative to the best additive logit for each completion.

    Input: fixed [...,2,2] event, control and unknown counts or masses for a
    single binary endpoint. Leading dimensions index independent problems.
    No IPCW, moving encoders, or reconstruction of unknown risk-set sizes.
    Pass alpha in (0,1) to replace empirical intervals by simultaneous
    one-sided binomial bounds within each table. This needs integer counts,
    independent iid subjects within cells and the optional stats extra.

    forward(logits) returns one differentiable worst regret per table. Train
    with game(logits).mean(). solve() uses SciPy on CPU to return bounds,
    a risk table and a feasible dual mixture on the original device. Always
    check the gap. Neither witness relies on an optimizer success flag.
    """

    def __init__(
        self,
        events: Tensor,
        controls: Tensor,
        unknown: Tensor,
        *,
        alpha: float | None = None,
    ):
        super().__init__()
        e, c, u = _observed(events, controls, unknown)
        if any(x.requires_grad for x in (e, c, u)):
            raise ValueError("Completion counts must be fixed, without gradients")
        if alpha is not None:
            e, c, u = _confidence_counts(e, c, u, alpha=alpha)
        total = (e + c + u).sum((-2, -1), keepdim=True)
        flags = e.new_tensor(list(product((0.0, 1.0), repeat=4))).reshape(16, 2, 2)
        x = (e[..., None, :, :] + flags * u[..., None, :, :]) / total[..., None, :, :]
        y = (c[..., None, :, :] + (1 - flags) * u[..., None, :, :]) / total[
            ..., None, :, :
        ]
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise FloatingPointError("Rescale the count tables")
        self.register_buffer("event_mass", x)
        self.register_buffer("control_mass", y)
        self.register_buffer("oracle_nats", additive_nll(x, y))

    @property
    def shape(self):
        return self.event_mass.shape[:-3] + (2, 2)

    def _masses(self):
        if (
            self.event_mass.dtype != torch.float64
            or self.control_mass.dtype != torch.float64
            or self.oracle_nats.dtype != torch.float64
        ):
            raise TypeError(
                "Keep the completion game in float64; cast logits if needed"
            )
        return self.event_mass, self.control_mass

    def forward(self, logits: Tensor) -> Tensor:
        """Worst regret in nats, negative when all completions improve."""
        x, y = self._masses()
        f = _check(
            logits, self.shape, x.device, "Expected finite matching floating logits"
        )
        f = f[..., None, :, :]
        loss = (x * F.softplus(-f, threshold=40) + y * F.softplus(f, threshold=40)).sum(
            (-2, -1)
        )
        return (loss - self.oracle_nats).amax(-1)

    @torch.no_grad()
    def lower(self, risk: Tensor) -> Tensor:
        """Padded lower bound for the supplied table. May be -inf at an endpoint."""
        x, y = self._masses()
        q = _prob(risk, self.shape, x.device)[..., None, :, :]
        gains = self.oracle_nats + (torch.xlogy(x, q) + torch.xlogy(y, 1.0 - q)).sum(
            (-2, -1)
        )
        return gains.amin(-1) - _PAD

    def fixed_gain(self, baseline: Tensor, risk: Tensor) -> Tensor:
        """Differentiable worst log gain against a fixed interior probability table.

        The supplied risk may depend on trainable parameters. Parameterize
        it as baseline + flux * sign / input_mass to preserve the margins.
        """
        x, y = self._masses()
        b = _prob(baseline, self.shape, x.device)
        h = _prob(risk, self.shape, x.device)
        if not ((b > 0) & (b < 1) & (h > 0) & (h < 1)).all():
            raise ValueError("Fixed comparisons require interior probabilities")
        event = (h.log() - b.log()).unsqueeze(-3)
        control = (torch.log1p(-h) - torch.log1p(-b)).unsqueeze(-3)
        return (x * event + y * control).sum((-2, -1)).amin(-1)

    @torch.no_grad()
    def fit_margin(
        self,
        baseline: Tensor,
        *,
        cap: float = 0.95,
        margin: float = 0.0,
        require_direction: bool = True,
    ) -> MarginFit:
        """Learn a one-dimensional, row/column-preserving change to a fixed table.

        The default requires both a gain over this baseline, and a matching
        strict sign of the interaction in every completion. This comparator
        is weaker than each completion's separately optimized additive oracle.
        cap limits movement as a fraction of the distance to each boundary.
        """
        x, y = self._masses()
        b = _prob(baseline, self.shape, x.device)
        if (
            not ((b > 0) & (b < 1)).all()
            or not (0 < cap < 1)
            or not math.isfinite(margin)
            or margin < 0
            or type(require_direction) is not bool
        ):
            raise ValueError(
                "Use an interior baseline, cap in (0,1), nonnegative finite margin and Boolean direction check"
            )
        m = x[..., 0, :, :] + y[..., 0, :, :]
        supported = (m > 0).all((-2, -1))
        e, c = x.amin(-3), y.amin(-3)
        u = (x.amax(-3) - e).clamp_min(0.0)
        info = missing_interaction(e, c, u)
        scale = torch.where(m > 0, m, 1.0).unsqueeze(-3)
        s = x.new_tensor([[1.0, -1.0], [-1.0, 1.0]])
        direction = torch.stack((s, -s))
        # The least favourable endpoint stays the same over each half-line.
        target = torch.where(direction > 0, e.unsqueeze(-3), x.amax(-3).unsqueeze(-3))
        p = (target / scale).clamp(0.0, 1.0)
        base = b.unsqueeze(-3)
        limit = (scale * torch.where(direction > 0, 1 - base, base)).amin(
            (-2, -1)
        ) * cap

        def uphill(step):
            h = base + direction * (step[..., None, None] / scale)
            slope = (direction * (p / h - (1 - p) / (1 - h))).sum((-2, -1))
            return (slope > 0) & ((h > 0) & (h < 1)).all((-2, -1))

        left = torch.zeros_like(limit)
        right = torch.where(supported[..., None] & uphill(left), limit, 0.0)
        for _ in range(60):
            mid = left + 0.5 * (right - left)
            up = uphill(mid)
            left, right = torch.where(up, mid, left), torch.where(up, right, mid)
        flux = left[..., 0] - left[..., 1]
        proposal = b + s * (flux[..., None, None] / scale.squeeze(-3))
        value = self.fixed_gain(b, proposal)
        aligned = ((flux > 0) & (info.signed_low > 0)) | (
            (flux < 0) & (info.signed_high < 0)
        )
        enabled = (value > margin + _PAD) & supported
        if require_direction:
            enabled = enabled & aligned
        risk = torch.where(enabled[..., None, None], proposal, b)
        return MarginFit(
            risk,
            proposal,
            flux,
            aligned,
            enabled,
            value,
            torch.where(enabled, value, 0.0),
        )

    def _mixture(self, weights):
        x, y = self._masses()
        w = _check(
            weights,
            self.oracle_nats.shape,
            x.device,
            "Expected [...,16] floating weights",
        )
        if not ((w >= 0).all() and ((w.sum(-1) - 1).abs() < 1e-6).all()):
            raise ValueError("Use nonnegative weights summing to 1")
        w = w / w.sum(-1, keepdim=True)
        a, b = ((v * w[..., :, None, None]).sum(-3) for v in (x, y))
        return w, a, b

    @torch.no_grad()
    def upper(self, weights: Tensor) -> Tensor:
        """Padded upper bound for any predictor from a feasible vertex mixture."""
        w, a, b = self._mixture(weights)
        n = a + b
        entropy = (torch.xlogy(n, n) - torch.xlogy(a, a) - torch.xlogy(b, b)).sum(
            (-2, -1)
        )
        return (w * self.oracle_nats).sum(-1) - entropy + _PAD

    @torch.no_grad()
    def solve(self, *, tolerance: float = 1e-10, steps: int = 256) -> RobustFit:
        """Return feasible primal and dual witnesses, even if the gap stays large."""
        import numpy as np

        if (
            not math.isfinite(tolerance)
            or tolerance <= 0
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError(
                "Need a positive finite tolerance and positive integer steps"
            )
        x, y = self._masses()
        ex, cy = (t.cpu().numpy().reshape(-1, 16, 4) for t in (x, y))
        aa = self.oracle_nats.cpu().numpy().reshape(-1, 16)
        sol = np.stack(
            [_minimize(e, c, a, tolerance, steps) for e, c, a in zip(ex, cy, aa)]
        )
        w, a, b = self._mixture(
            torch.as_tensor(sol, device=x.device).reshape_as(self.oracle_nats)
        )
        support = (x + y).sum(-3) > 0
        q = torch.where(support, a / (a + b), 0.5)
        # Keep the primal prediction safe even when a near-deterministic
        # mixture rounds to an endpoint. Fixed deterministic risks are exact.
        q = torch.where(x.amax(-3) > 0, q.clamp_min(1e-15), q)
        q = torch.where(y.amax(-3) > 0, q.clamp_max(1 - 1e-15), q)
        low, high = self.lower(q), self.upper(w)
        if not (torch.isfinite(low) & torch.isfinite(high) & (high >= low)).all():
            raise FloatingPointError("Invalid primal or dual bounds")
        return RobustFit(q, w, low, high, support)
