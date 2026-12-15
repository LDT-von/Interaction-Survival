"""Binary outcome tables on an arbitrary fixed, finite bipartite support.

This head uses one trainable scalar per supported pair across the additive
and residual blocks combined. See study/GRAPH.md for the identifiability
conditions, the minimal differentiable interaction dimension, and the inverse.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .atoms import _phi
from .model import Prediction
from .pid import _normalized_pid


class SupportGrid(NamedTuple):
    """[T,E] arrays on supported edges, [T,5] bits, [T,d] directed root."""

    common_logit: Tensor
    x_logit: Tensor
    z_logit: Tensor
    additive: Tensor
    hazards: Tensor
    bits: Tensor
    root: Tensor


class SupportTarget(NamedTuple):
    """A fixed training target. Layout and measure must match the learner."""

    lookup: Tensor
    mass: Tensor
    basis: Tensor
    hazards: Tensor
    bits: Tensor
    root: Tensor


class SupportObjective(NamedTuple):
    loss: Tensor
    additive_nll: Tensor
    full_nll: Tensor
    alignment: Tensor
    predicted: SupportGrid


def _layout(mask):
    """Deterministic components, reference coding and oriented cycle basis."""
    k, ncol = mask.shape
    edges = mask.nonzero()
    pairs = edges.tolist()
    e = len(pairs)
    parent = list(range(k + ncol))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = [[] for _ in parent]
    chords = []
    for j, (x, z) in enumerate(pairs):
        z += k
        a, b = find(x), find(z)
        if a != b:
            parent[b] = a
            tree[x].append((z, j))
            tree[z].append((x, j))
        else:
            chords.append((x, z, j))
    groups = {}
    for x, z in pairs:
        rows, cols = groups.setdefault(find(x), (set(), set()))
        rows.add(x)
        cols.add(z)
    cuts = [sorted(g[s])[:-1] for s in (0, 1) for g in groups.values()]
    cx = [i for a in cuts[: len(groups)] for i in a]
    cz = [i for a in cuts[len(groups) :] for i in a]
    keys = {r: i for i, r in enumerate(groups)}
    comp = torch.tensor([keys[find(x)] for x, _ in pairs], dtype=torch.long)
    c = F.one_hot(comp, num_classes=len(keys)).double()
    rx = (edges[:, 0, None] == torch.tensor(cx, dtype=torch.long)).double()
    rz = (edges[:, 1, None] == torch.tensor(cz, dtype=torch.long)).double()
    # Each non-tree edge generates a unique alternating signed cycle.
    basis = c.new_zeros((e, len(chords)))
    for j, (x, z, key) in enumerate(chords):
        pred = {x: (-1, -1)}
        todo = [x]
        while z not in pred:
            t = todo.pop()
            for h, edge in tree[t]:
                if h not in pred:
                    pred[h] = (t, edge)
                    todo.append(h)
        basis[key, j] = 1.0
        sign = -1.0
        while z != x:
            z, edge = pred[z]
            basis[edge, j] = sign
            sign *= -1
    if chords:
        basis, triangular = torch.linalg.qr(basis, mode="reduced")
        basis = basis * triangular.diag().sign()
    lookup = torch.full(mask.shape, -1, dtype=torch.long)
    lookup[mask] = torch.arange(e)
    return lookup, c, rx, rz, basis


def _gauge(v, mass, q):
    return torch.maximum(v / (mass * (1 - q)), -v / (mass * q)).amax(-1, keepdim=True)


def _info(delta, mass, q):
    shift = delta / mass
    factor = _phi(shift / q) / q + _phi(-shift / (1 - q)) / (1 - q)
    return (mass * shift.square() * factor).sum(-1, keepdim=True) / math.log(2.0)


def _factor(basis, mass, q):
    weights = 1 / (2 * math.log(2.0) * mass * q * (1 - q))
    return torch.linalg.cholesky(basis.T @ (weights.unsqueeze(-1) * basis))


def _root(basis, mass, q, u, bits):
    if not u.shape[-1]:
        return u
    factor = _factor(basis, mass, q)
    white = torch.bmm(u[:, None, :], factor).squeeze(1)
    norm = white.square().sum(-1, keepdim=True)
    # Use the limiting multiplier one in both branches of autograd at zero.
    ratio = torch.where(norm > 0, bits, 1.0) / torch.where(norm > 0, norm, 1.0)
    return white * ratio.sqrt()


def _mat(a, b):
    return torch.bmm(a, b.unsqueeze(-1)).squeeze(-1)


def _additive_fit(a, mass, p):
    """Convex projection with a separate damped Newton step per distribution."""
    beta = mass.new_zeros((len(mass), a.shape[-1]))
    at = a.transpose(1, 2)
    for _ in range(80):
        eta = _mat(a, beta)
        q = eta.sigmoid()
        grad = _mat(at, mass * (q - p))
        hess = at @ (a * (mass * q * (1 - q)).unsqueeze(-1))
        step = torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)
        size = _mat(a, step).abs().amax(-1, keepdim=True)
        if (size <= 2e-12).all():
            return beta - step
        # The logistic Hessian changes by at most exp(max |delta eta|).
        # A change <= 1 in each logit therefore guarantees objective descent.
        beta -= step / size.clamp_min(1.0)
    raise FloatingPointError(
        "Additive projection did not converge. Check support and smoothing."
    )


class SupportAtomHead(nn.Module):
    """Trainable hard-code head with one fixed support for [T,K,L] masses.

    Use nonnegative training exposure masses with identical nonzero patterns
    over periods. The [T,E] edge order is lookup >= 0 in row-major order.
    Keep this module in float64. table() computes five information terms,
    while forward() only computes the two prediction paths.
    """

    def __init__(self, mass: Tensor):
        super().__init__()
        if (
            not isinstance(mass, Tensor)
            or mass.is_complex()
            or mass.requires_grad
            or mass.ndim != 3
            or not mass.numel()
        ):
            raise ValueError("Supply fixed, real [T,K,L] training masses")
        w = mass.double()
        total = w.sum((-2, -1))
        supports = w > 0
        if not (
            (w >= 0).all()
            & (total > 0).all()
            & torch.isfinite(total).all()
            & (supports == supports[0]).all()
        ):
            raise ValueError(
                "Need a shared positive support and finite nonnegative masses"
            )
        mask = supports[0]
        m = w[:, mask] / total[:, None]
        if not (m > 0).all():
            raise FloatingPointError("Exposure mass underflow")
        with torch.device("cpu"):
            parts = _layout(mask.cpu())
        lookup, c, rx, rz, basis = (a.to(m.device) for a in parts)
        raw = torch.cat((rx, rz), -1)
        center = (c.T @ (m.unsqueeze(-1) * raw)) / (m @ c).unsqueeze(-1)
        centered = raw - c @ center
        design = torch.cat((c.expand(len(m), -1, -1), centered), -1)
        self.n_components = c.shape[-1]
        self.n_x = rx.shape[-1]
        self.register_buffer("lookup", lookup)
        self.register_buffer("mass", m)
        self.register_buffer("basis", basis)
        self.register_buffer("design", design)
        self.main = nn.Parameter(m.new_zeros((len(m), design.shape[-1])))
        self.interaction = nn.Parameter(m.new_zeros((len(m), basis.shape[-1])))

    @property
    def dimension(self):
        """Number of independent interaction coordinates per period."""
        return self.basis.shape[-1]

    def _base(self):
        if self.mass.dtype != torch.float64:
            raise TypeError("Keep SupportAtomHead in float64")
        q = _mat(self.design, self.main).sigmoid()
        if not ((q > 0) & (q < 1)).all():
            raise FloatingPointError(
                "Additive logits saturated. Rescale the main effects."
            )
        return q

    def _predict(self, theta):
        q = self._base()
        raw = theta / self.mass.shape[-1]
        v = raw @ self.basis.T
        denom = 1 + _gauge(v, self.mass, q)
        delta = v / denom
        p = q + delta / self.mass
        if not ((p > 0) & (p < 1)).all():
            raise FloatingPointError(
                "Saturated probabilities. Reduce interaction magnitude."
            )
        return q, p, delta, raw / denom

    def table(self) -> SupportGrid:
        q, p, delta, u = self._predict(self.interaction)
        parts = self.design * self.main.unsqueeze(1)
        c = self.n_components
        x = c + self.n_x
        dense = q.new_zeros((len(q), *self.lookup.shape, 2))
        dense[:, self.lookup >= 0] = self.mass.unsqueeze(-1) * torch.stack(
            (1 - q, q), -1
        )
        ref = _normalized_pid(dense)
        bits = _info(delta, self.mass, q)
        root = _root(self.basis, self.mass, q, u, bits)
        values = torch.stack((*ref[:4], bits.squeeze(-1)), -1)
        return SupportGrid(
            parts[:, :, :c].sum(-1),
            parts[:, :, c:x].sum(-1),
            parts[:, :, x:].sum(-1),
            q,
            p,
            values,
            root,
        )

    @torch.no_grad()
    def _set_delta(self, delta):
        q = self._base()
        radius = _gauge(delta, self.mass, q)
        if not (radius < 1).all():
            raise ValueError("Requested shift lies outside the interior of this table")
        raw = (delta @ self.basis) * self.mass.shape[-1] / (1 - radius)
        _, p, _, _ = self._predict(raw)
        if not torch.allclose(p, q + delta / self.mass, rtol=0, atol=2e-10):
            raise FloatingPointError(
                "Projection lost precision. Check support and smoothing."
            )
        self.interaction.copy_(raw)
        return self

    @classmethod
    @torch.no_grad()
    def from_counts(cls, counts: Tensor, *, pseudo: float = 0.5):
        """Fit [T,K,L,2] training counts. Smooth rates on supported edges only.

        This preserves raw exposure masses. A missing edge has no probability
        estimate, even with pseudo>0. Supply fixed support by design when a
        zero observation count does not imply zero population probability.
        """
        if (
            not isinstance(counts, Tensor)
            or counts.is_complex()
            or counts.requires_grad
            or counts.ndim != 4
            or counts.shape[-1] != 2
            or not counts.numel()
            or not torch.isfinite(counts).all()
            or (counts < 0).any()
            or not math.isfinite(pseudo)
            or pseudo < 0
        ):
            raise ValueError(
                "Expected fixed finite nonnegative [T,K,L,2] counts and smoothing"
            )
        w = counts.double()
        net = cls(w.sum(-1))
        y = w[:, net.lookup >= 0] + pseudo
        p = y[..., 1] / y.sum(-1)
        if not ((p > 0) & (p < 1)).all():
            raise ValueError(
                "Training needs interior probabilities. Check pseudo counts."
            )
        net.main.copy_(_additive_fit(net.design, net.mass, p))
        return net._set_delta(net.mass * (p - net._base()))

    @torch.no_grad()
    def set_hazards_(self, hazards: Tensor):
        """Install fixed [T,E] edge probabilities with the same additive projection."""
        if (
            not isinstance(hazards, Tensor)
            or hazards.is_complex()
            or hazards.shape != self.mass.shape
            or hazards.device != self.mass.device
            or not ((hazards > 0) & (hazards < 1)).all()
        ):
            raise ValueError("Expected interior [T,E] probabilities on the head device")
        delta = self.mass * (hazards.double() - self._base())
        if (delta - (delta @ self.basis) @ self.basis.T).abs().max() > 1e-11:
            raise ValueError("The proposed table changes the reference margins")
        return self._set_delta(delta)

    @torch.no_grad()
    def set_root_(self, root: Tensor):
        """Invert [T,d] directed roots with the same basis and additive fit."""
        if (
            not isinstance(root, Tensor)
            or root.is_complex()
            or root.device != self.mass.device
            or root.shape != self.interaction.shape
            or not torch.isfinite(root).all()
        ):
            raise ValueError("Expected a finite [T,d] directed root on the head device")
        if not self.dimension:
            return self
        q = self._base()
        root = root.double()
        goal = root.square().sum(-1, keepdim=True)
        size = root.abs().amax(-1, keepdim=True)
        nonzero = size > 0
        if ((goal == 0) & nonzero).any():
            raise FloatingPointError(
                "Root is below representable information precision"
            )
        direction = root / torch.where(nonzero, size, 1.0)
        factor = _factor(self.basis, self.mass, q)
        u = torch.linalg.solve_triangular(
            factor.transpose(-2, -1), direction.unsqueeze(-1), upper=True
        ).squeeze(-1)
        ray = u @ self.basis.T
        bound = _gauge(ray, self.mass, q)
        ray = ray / torch.where(nonzero, bound, 1.0)
        limit = _info(ray, self.mass, q)
        if ((goal >= limit) & nonzero).any():
            raise ValueError(
                "Root magnitude is infeasible for this direction and baseline"
            )
        # Use the local quadratic estimate to bracket tiny nonzero roots too.
        estimate = size * bound
        hi = (2 * estimate).clamp_max(1.0)
        for _ in range(64):
            more = _info(hi * ray, self.mass, q) < goal
            if not more.any():
                break
            hi = torch.where(more, (2 * hi).clamp_max(1.0), hi)
        lo = torch.zeros_like(hi)
        for _ in range(60):
            mid = (lo + hi) * 0.5
            more = _info(mid * ray, self.mass, q) < goal
            lo, hi = torch.where(more, mid, lo), torch.where(more, hi, mid)
        return self._set_delta(ray * (lo + hi) * 0.5)

    @torch.no_grad()
    def target(self) -> SupportTarget:
        """Cache a detached target once, using only training data."""
        g = self.table()
        return SupportTarget(
            self.lookup.clone(),
            self.mass.clone(),
            self.basis.clone(),
            g.hazards,
            g.bits,
            g.root,
        )

    def objective(
        self,
        target: SupportTarget,
        *,
        weights=(1.0, 1.0, 1.0, 1.0, 1.0),
        additive_weight: float = 1.0,
    ) -> SupportObjective:
        """Mean full CE plus optional additive CE and five alignment terms.

        First four terms compare bits, the fifth compares root vectors in
        square-root bits. Coefficients are training choices, not bit units.
        """
        if (
            not isinstance(target, SupportTarget)
            or any(
                not isinstance(v, Tensor)
                or v.device != self.mass.device
                or v.is_complex()
                or v.requires_grad
                or not torch.isfinite(v).all()
                for v in target
            )
            or not torch.equal(target.lookup, self.lookup)
            or target.mass.shape != self.mass.shape
            or target.mass.dtype != self.mass.dtype
            or not torch.allclose(target.mass, self.mass, rtol=1e-9, atol=0)
            or target.basis.shape != self.basis.shape
            or target.basis.dtype != self.basis.dtype
            or not torch.allclose(target.basis, self.basis, atol=1e-12, rtol=1e-12)
            or target.hazards.shape != self.mass.shape
            or not ((target.hazards >= 0) & (target.hazards <= 1)).all()
            or target.bits.shape != (len(self.mass), 5)
            or target.root.shape != self.interaction.shape
        ):
            raise ValueError(
                "Match the fixed training target, edge support, basis and masses"
            )
        w = torch.as_tensor(weights, device=self.mass.device)
        if (
            w.is_complex()
            or w.requires_grad
            or w.shape != (5,)
            or not ((w >= 0) & torch.isfinite(w)).all()
            or not math.isfinite(additive_weight)
            or additive_weight < 0
        ):
            raise ValueError("Expected fixed nonnegative finite weights")
        g = self.table()
        align = torch.cat(
            (
                (g.bits[:, :4] - target.bits[:, :4]).square(),
                (g.root - target.root).square().sum(-1, keepdim=True),
            ),
            -1,
        )

        def ce(prob):
            y = target.hazards
            return -(self.mass * (y * prob.log() + (1 - y) * torch.log1p(-prob))).sum(
                -1
            )

        ce0, ce1 = ce(g.additive), ce(g.hazards)
        loss = (ce1 + additive_weight * ce0 + (align * w.double()).sum(-1)).mean()
        return SupportObjective(loss, ce0, ce1, align, g)

    def forward_soft(
        self,
        x: Tensor,
        z: Tensor,
        *,
        enabled: bool = True,
        fallback: Tensor | None = None,
    ) -> Prediction:
        """Connect two separate softmax encoders with [N,T,K] and [N,T,L].

        Conditional on each row, draw the two codes independently. Supply
        fallback probabilities if their product can leave the support. The
        information identity is for the fixed table, not the encoder mixture.
        """
        if (
            type(enabled) is not bool
            or any(
                not isinstance(t, Tensor)
                or not t.is_floating_point()
                or t.device != self.mass.device
                or t.ndim != 3
                or t.shape[1:] != (len(self.mass), size)
                or not t.numel()
                or not ((t >= 0) & (t <= 1)).all()
                or not (t.double().sum(-1) - 1).abs().le(1e-6).all()
                for t, size in zip((x, z), self.lookup.shape)
            )
            or x.shape[0] != z.shape[0]
        ):
            raise ValueError("Use normalized [N,T,K] and [N,T,L] probabilities")
        if fallback is not None and (
            not isinstance(fallback, Tensor)
            or not fallback.is_floating_point()
            or fallback.shape != x.shape[:2]
            or fallback.device != self.mass.device
            or not ((fallback >= 0) & (fallback <= 1)).all()
        ):
            raise ValueError("Expected valid [N,T] fallback probabilities")
        x, z = x.double(), z.double()
        x, z = x / x.sum(-1, keepdim=True), z / z.sum(-1, keepdim=True)
        if enabled:
            q, p, _, _ = self._predict(self.interaction)
        else:
            q = p = self._base()

        def combine(matrix):
            # Avoid materializing a separate dense K x L table per patient.
            values = torch.bmm(x.transpose(0, 1), matrix).transpose(0, 1)
            return (values * z).sum(-1)

        unsupported = self.lookup < 0
        missing = combine(unsupported.to(x.dtype).expand(len(q), -1, -1))
        if fallback is None and (missing > 0).any():
            raise ValueError("Soft codes leave the support. Supply a fallback.")
        extra = 0.0 if fallback is None else missing * fallback.double()

        def mixture(prob):
            dense = prob.new_zeros((len(prob), *self.lookup.shape))
            dense[:, ~unsupported] = prob
            return (combine(dense) + extra).clamp(0.0, 1.0)

        base = mixture(q)
        pred = mixture(p) if enabled else base
        return Prediction(pred, (1 - pred).cumprod(1), base, pred - base)

    def forward(
        self,
        x: Tensor,
        z: Tensor,
        *,
        enabled: bool = True,
        fallback: Tensor | None = None,
    ) -> Prediction:
        """Predict with hard integer codes [N,T]. Missing edges require a fallback.

        Codes outside the declared alphabets are errors. The [N,T] fallback,
        when supplied, is used on unsupported in-alphabet pairs on both paths.
        """
        if (
            type(enabled) is not bool
            or any(
                not isinstance(a, Tensor)
                or a.dtype not in (torch.int32, torch.int64)
                or a.device != self.mass.device
                or a.ndim != 2
                or a.shape[-1] != len(self.mass)
                or not a.numel()
                or not ((a >= 0) & (a < n)).all()
                for a, n in zip((x, z), self.lookup.shape)
            )
            or x.shape != z.shape
        ):
            raise ValueError(
                "Expected matched [N,T] valid integer codes and boolean enabled"
            )
        index = self.lookup[x.long(), z.long()]
        unsupported = index < 0
        if fallback is not None:
            if (
                not isinstance(fallback, Tensor)
                or not fallback.is_floating_point()
                or fallback.shape != x.shape
                or fallback.device != self.mass.device
                or not ((fallback >= 0) & (fallback <= 1)).all()
            ):
                raise ValueError("Expected valid [N,T] fallback probabilities")
        elif unsupported.any():
            raise ValueError(
                "Unsupported pair. Provide explicit fallback probabilities."
            )
        if enabled:
            q, p, _, _ = self._predict(self.interaction)
        else:
            q = p = self._base()

        def lookup(grid):
            val = grid.gather(1, index.clamp_min(0).T).T
            return (
                val
                if fallback is None
                else torch.where(unsupported, fallback.double(), val)
            )

        base = lookup(q)
        pred = lookup(p) if enabled else base
        return Prediction(pred, (1 - pred).cumprod(1), base, pred - base)
