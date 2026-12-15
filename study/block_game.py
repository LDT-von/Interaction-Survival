"""A trainable minimax comparison with a refitted additive logit in each completion.

One fixed finite support and a Cartesian product of binary probability intervals.
The optional SciPy/NumPy dependencies are needed for construction and solving.
See study/BRIDGE.md for proofs, units and limits. This is not a confidence set.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from task6_surv.floor import _validate
from task6_surv.decision import _minimize


def _blocks(left, right):
    """Group edges linked by simple cycles, keeping each bridge separate.

    The tree path for each non-tree edge gives a fundamental cycle. Their
    alternating signed vectors span all balanced flows, including when two
    cycles share a vertex but no edge. No recursive graph traversal is needed.
    """
    forest = {}
    parent = list(range(len(left)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (x, z) in enumerate(zip(left.tolist(), right.tolist())):
        stack = [x]
        prev = {x: None}
        while stack and z not in prev:
            node = stack.pop()
            for other, edge in forest.get(node, ()):
                if other not in prev:
                    stack.append(other)
                    prev[other] = (node, edge)
        if z not in prev:
            forest.setdefault(x, []).append((z, i))
            forest.setdefault(z, []).append((x, i))
            continue
        while z != x:
            z, j = prev[z]
            parent[root(j)] = i
    result = {}
    for i in range(len(parent)):
        result.setdefault(root(i), []).append(i)
    return list(result.values())


def _vertex_oracles(design, weight, data):
    """Return lower/upper bounds on every vertex-specific additive optimum.

    The design is a signed incidence matrix with one potential fixed to 0.
    Sorting and shortening adjacent gaps to <=M bounds the necessary range
    by n*M while increasing loss by at most exp(-M), even under separation.
    A tangent inequality on that box gives an independent lower certificate.
    """
    import numpy as np
    from scipy.special import expit, entr

    d = design.shape[1]
    if d == data.shape[1]:
        cost = (entr(data) + entr(1 - data)) @ weight
        return cost, cost.copy()
    beta = np.zeros((len(data), d))
    active = np.arange(len(data))
    # A finite step cap avoids the poorly scaled part of a separating fit.
    for _ in range(96):
        eta = beta[active] @ design.T
        q = expit(eta)
        grad = ((q - data[active]) * weight) @ design
        take = np.max(np.abs(grad), axis=1) > 2e-14
        active = active[take]
        if not len(active):
            break
        q = q[take]
        h = (design.T * (q * (1 - q) * weight)[:, None, :]) @ design
        h[:, np.arange(d), np.arange(d)] += 2e-15
        move = np.linalg.solve(h, grad[take, :, None])[:, :, 0]
        largest = np.max(np.abs(move @ design.T), axis=1, keepdims=True)
        beta[active] -= move / np.maximum(1.0, largest)
    eta = beta @ design.T
    upper = (
        data * np.logaddexp(0.0, -eta) + (1 - data) * np.logaddexp(0.0, eta)
    ) @ weight
    grad = ((expit(eta) - data) * weight) @ design
    # The suppressed vertex carries minus the sum of the other gradients.
    half_l1 = 0.5 * (np.abs(grad).sum(1) + np.abs(grad.sum(1)))
    bound = upper - (grad * beta).sum(1) - (36.0 * d) * half_l1 - math.exp(-36.0)
    entropy = (entr(data) + entr(1 - data)) @ weight
    lower = np.maximum(entropy, bound)
    if not np.isfinite([lower, upper]).all() or (lower > upper + 2e-11).any():
        raise FloatingPointError("Invalid additive oracle bracket")
    return np.minimum(lower, upper), upper


def _tables(left, right, weight, lower, upper):
    """Small complete product inside one block, with repeated endpoints removed."""
    import numpy as np

    live = np.flatnonzero(lower < upper)
    bits = (np.arange(1 << len(live))[:, None] >> np.arange(len(live))) & 1
    corners = np.broadcast_to(lower, (len(bits), len(lower))).copy()
    corners[:, live] = np.where(bits, upper[live], lower[live])
    ids = np.unique(np.r_[left, right])
    design = (left[:, None] == ids[None, 1:]).astype(float) - (
        right[:, None] == ids[None, 1:]
    ).astype(float)
    costs = []
    size = max(1, min(2048, 900000 // max(len(ids) ** 2, 1)))
    for i in range(0, len(corners), size):
        costs.append(_vertex_oracles(design, weight, corners[i : i + size]))
    lo, hi = (np.concatenate(part) for part in zip(*costs))
    return corners, lo, hi


def _score(corners, weight, risk):
    """Vector of cross-entropies. Infinite scores at impossible predictions."""
    import numpy as np

    if ((risk <= 0) | (risk >= 1)).any():
        from scipy.special import xlogy

        return -(xlogy(corners, risk) + xlogy(1 - corners, 1 - risk)) @ weight
    cost = -np.log1p(-risk)
    return cost @ weight - corners @ (weight * (np.log(risk) + cost))


def _saddle(corners, weight, low, high, tolerance, steps):
    """Restricted simplex, with global worst-vertex separation at every step."""
    import numpy as np
    from scipy.special import entr

    working = [0] if len(corners) == 1 else [0, len(corners) - 1]
    lower, upper = -np.inf, np.inf
    best = witness = None
    for _ in range(steps):
        e = corners[working] * weight
        c = (1 - corners[working]) * weight
        mix = _minimize(e, c, high[working], tolerance * 0.05, 320)
        q = (mix @ corners[working]).clip(corners[0], corners[-1])
        value = mix @ high[working] - (entr(q) + entr(1 - q)) @ weight
        if value < upper:
            upper = float(value)
            witness = (np.array(working), mix.copy())
        scores = low - _score(corners, weight, q)
        worst = int(np.argmin(scores))
        if scores[worst] > lower:
            lower = float(scores[worst])
            best = q.copy()
        if upper - lower <= tolerance or worst in working:
            break
        working.append(worst)
    if (
        best is None
        or witness is None
        or not math.isfinite(lower + upper)
        or upper < lower - 1e-10
        or upper - lower > tolerance
    ):
        raise FloatingPointError(
            f"Unresolved game bounds [{lower:.10g}, {upper:.10g}]. "
            "Check the tolerance, design and iteration budget."
        )
    ids, probabilities = witness
    keep = probabilities > 0
    return best, lower, max(upper, lower), ids[keep], probabilities[keep]


class GameWitness(NamedTuple):
    """Sparse distribution on the local corner numbers of a single block."""

    flat_edges: Tensor
    corner_ids: Tensor
    probabilities: Tensor


class GraphGameFit(NamedTuple):
    """Nats per endpoint. The sparse mixture is an upper-bound witness."""

    risk: Tensor
    support: Tensor
    lower_nats: float
    upper_nats: float
    witnesses: tuple[GameWitness, ...]

    @property
    def gap(self):
        return self.upper_nats - self.lower_nats

    def select(self, baseline: Tensor, *, margin: float = 0.0) -> Tensor:
        """All-or-nothing fallback. The guarantee applies to risk, not baseline."""
        if (
            not isinstance(baseline, Tensor)
            or baseline.shape != self.risk.shape
            or baseline.device != self.risk.device
            or not baseline.is_floating_point()
            or not torch.isfinite(baseline).all()
            or ((baseline < 0) | (baseline > 1)).any()
            or type(margin) not in (int, float)
            or not math.isfinite(margin)
            or margin < 0
        ):
            raise ValueError(
                "Expected a compatible probability table and nonnegative margin"
            )
        return torch.where(
            self.support & (self.lower_nats > margin), self.risk, baseline
        )


class _Block(nn.Module):
    def __init__(self, index, weight, vertices, low, high):
        super().__init__()
        for k, t in (
            ("index", index),
            ("weight", weight),
            ("vertices", vertices),
            ("low", low),
            ("high", high),
        ):
            self.register_buffer(k, torch.from_numpy(t))


class GraphCompletionGame(nn.Module):
    """Minimax regret on a finite table of binary outcome probabilities.

    Construct from one fixed [K,L] mass table and matching lower/upper
    probability bounds. Zeros in mass remove edges. Construction uses CPU
    double precision. Total work scales with the sum over cycle blocks of
    2**(number of uncertain edges), not the total product. This is meant
    for small blocks. Bounds on allocations are checked before enumeration.

    forward(logits) accepts [...,K,L] and returns a differentiable upper bound
    on worst excess log loss, with a possible subgradient at a tie. Negative
    certifies a gain against each completion's refitted additive predictor.
    solve() returns both numerical bounds in nats and an optimal table within
    the requested tolerance. It does not provide a statistical guarantee about
    the supplied box. Never pool unknown risk sets as independent endpoints.
    """

    def __init__(
        self,
        mass: Tensor,
        lower: Tensor,
        upper: Tensor,
        *,
        max_vertices: int = 262144,
        max_entries: int = 4194304,
    ):
        import numpy as np

        super().__init__()
        m, lo, hi = _validate(mass, lower, upper)
        if m.ndim != 2 or any(
            type(v) is not int or v <= 0 for v in (max_vertices, max_entries)
        ):
            raise ValueError(
                "Supply one [K,L] table and positive integer allocation budgets"
            )
        self.register_buffer("support", m > 0)
        active = self.support.cpu().numpy()
        left, right = np.nonzero(active)
        right = right + m.shape[0]
        flat = np.flatnonzero(active)
        w, lo, hi = [x.cpu().numpy()[active] for x in (m, lo, hi)]
        groups = _blocks(left, right)
        counts = [1 << int((lo[g] != hi[g]).sum()) for g in groups]
        if (
            sum(counts) > max_vertices
            or sum(n * len(g) for n, g in zip(counts, groups)) > max_entries
            or any(len(g) ** 2 > max_entries for g in groups)
            or any(n > (1 << 60) for n in counts)
        ):
            raise ValueError(
                "Corner or design budget exceeded. Split only independent blocks."
            )
        self.blocks = nn.ModuleList()
        for g in groups:
            local = w[g]
            vertices, a, b = _tables(
                left[g], right[g], local / local.sum(), lo[g], hi[g]
            )
            self.blocks.append(_Block(flat[g].astype(np.int64), local, vertices, a, b))
        self.to(m.device)

    def _check(self):
        if any(
            t.dtype != torch.float64 for t in self.buffers() if t.is_floating_point()
        ):
            raise TypeError("Keep game buffers in float64")

    def forward(self, logits: Tensor) -> Tensor:
        self._check()
        if (
            not isinstance(logits, Tensor)
            or logits.shape[-2:] != self.support.shape
            or logits.device != self.support.device
            or not logits.is_floating_point()
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(
                "Expected finite floating [...,K,L] logits on the game device"
            )
        eta = logits.double().flatten(-2)
        losses = []
        for part in self.blocks:
            t = eta.index_select(-1, part.index)
            loss = (F.softplus(-t, threshold=40) * part.weight) @ part.vertices.T + (
                F.softplus(t, threshold=40) * part.weight
            ) @ (1 - part.vertices).T
            losses.append((loss - part.low * part.weight.sum()).max(dim=-1).values)
        return torch.stack(losses, -1).sum(-1)

    @torch.no_grad()
    def solve(self, *, tolerance_nats: float = 1e-8, steps: int = 96) -> GraphGameFit:
        """Solve the separated minimax problems. Fail closed if the bracket is loose."""
        self._check()
        if (
            type(tolerance_nats) not in (float, int)
            or not math.isfinite(tolerance_nats)
            or tolerance_nats <= 0
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError(
                "Use a positive finite tolerance and a positive step budget"
            )
        result = torch.full_like(self.support, 0.5, dtype=torch.float64)
        device = result.device
        total_lo = total_hi = 0.0
        witnesses = []
        for part in self.blocks:
            w, corners, low, high = [
                x.cpu().numpy()
                for x in (part.weight, part.vertices, part.low, part.high)
            ]
            size = float(w.sum())
            risk, lo, hi, ids, prob = _saddle(
                corners, w / size, low, high, tolerance_nats, steps
            )
            total_lo += size * lo
            total_hi += size * hi
            result.view(-1)[part.index] = torch.from_numpy(risk).to(device)
            witnesses.append(
                GameWitness(
                    part.index.clone(),
                    torch.from_numpy(ids).to(device),
                    torch.from_numpy(prob).to(device),
                )
            )
        if total_hi - total_lo > tolerance_nats:
            raise FloatingPointError("Global gap too large")
        return GraphGameFit(
            result, self.support.clone(), total_lo, total_hi, tuple(witnesses)
        )
