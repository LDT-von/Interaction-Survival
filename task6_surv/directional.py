"""Confidence bounds for a signed correction over one fixed binary endpoint.

See study/POOLED.md for the simultaneous inference argument and scope.
"""

from itertools import permutations
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .conditional import _prepare, conditional_evidence
from .decision import _check, _lookup, _prob, _PAD


class DirectionalFit(NamedTuple):
    """Final risk, guaranteed gain or zero, and evidence in (+, -) order."""

    risk: Tensor
    enabled: Tensor
    flux: Tensor
    lower_nats: Tensor
    fractions: Tensor
    by_direction: Tensor
    p_value: Tensor

    def predict(self, x: Tensor, z: Tensor) -> Tensor:
        return _lookup(self.risk, x, z)


def _lower(k, n, delta, *, heterogeneous):
    from scipy.special import betaincinv

    shape = k.shape
    n = n.expand(shape)
    vals = betaincinv(k.clamp_min(1).cpu().numpy(), (n - k + 1).cpu().numpy(), delta)
    lower = torch.as_tensor(vals, device=k.device, dtype=torch.double)
    if heterogeneous:
        # Bancal & Sekatski (2022), Eq. 5, Corollary 1, delta <= 1/4.
        # One success has a different lower bound from the iid case.
        lower = torch.where(k == 1, delta / n.clamp_min(1), lower)
    result = torch.where(k > 0, lower, 0.0)
    if not (torch.isfinite(result) & (result >= 0) & (result <= 1)).all():
        raise FloatingPointError("Unresolved confidence limit")
    return result


def _vertices(m, lower, pooled):
    """All greedy minimizers of a monotone linear objective over four cells."""
    ranks = torch.tensor(list(permutations(range(4))), device=m.device)
    head = (m.unsqueeze(-2) - lower).clamp_min(0.0)
    capacity = head[..., ranks]
    deficit = (pooled - lower.sum(-1)).clamp_min(0.0)[..., None, None]
    before = torch.cat(
        (torch.zeros_like(capacity[..., :1]), capacity.cumsum(-1)[..., :-1]), -1
    )
    filled = torch.minimum(capacity, (deficit - before).clamp_min(0.0))
    extra = torch.zeros_like(filled).scatter(-1, ranks.expand_as(filled), filled)
    return lower.unsqueeze(-2) + extra


class DirectionalPolicy(nn.Module):
    """Single-endpoint fixed-margin learning with direction and gain protection.

    Counts [...,2,2] must be unweighted, and the binary concepts and endpoint
    prespecified. Complete latent labels are independent Bernoulli given the
    cells, homogeneous within cells. Missingness can depend on the labels.
    All guarantees use the given cell weights. No validity across a search
    for cutoffs, tasks, endpoints or cohorts. Requires the stats extra.

    forward(baseline, fractions) returns differentiable lower bounds in
    [+,-] order, per fraction of the respective feasible movement. fit()
    optimizes both magnitudes by bisection. decide() may instead be used
    with the fractions of an external model. Both enforce the two checks.
    """

    @torch.no_grad()
    def __init__(
        self, events: Tensor, controls: Tensor, unknown: Tensor, *, alpha: float = 0.05
    ):
        super().__init__()
        e, c, u = _prepare(events, controls, unknown)
        n = (e + c + u).flatten(-2)
        total = n.sum(-1, keepdim=True)
        if not (total > 0).all() or not 0 < alpha < 1:
            raise ValueError("Need a positive total for each table and alpha in (0,1)")
        m = n / total
        positive = e.new_tensor([1.0, -1.0, -1.0, 1.0])
        direction = torch.stack((positive, -positive))
        k = torch.where(
            direction > 0, e.flatten(-2).unsqueeze(-2), c.flatten(-2).unsqueeze(-2)
        )
        cell = m.unsqueeze(-2) * _lower(
            k, n.unsqueeze(-2), alpha / 16, heterogeneous=False
        )
        pooled = _lower(k.sum(-1), total, alpha / 4, heterogeneous=True)
        vertices = _vertices(m, cell, pooled)
        # One artificial time axis of length one. The placeholder theta is
        # fixed at zero, only the exact conditional tail probabilities are used.
        tests = conditional_evidence(
            e.unsqueeze(-3),
            c.unsqueeze(-3),
            u.unsqueeze(-3),
            theta=torch.zeros_like(total),
            alpha=alpha,
        )
        self.register_buffer("alpha", e.new_tensor(alpha))
        self.register_buffer(
            "p_value", torch.cat((tests.p_positive, tests.p_negative), -1)
        )
        self.register_buffer("direction", direction)
        self.register_buffer("mass", m)
        self.register_buffer("vertices", vertices)

    def _inputs(self, baseline):
        if any(v.dtype != torch.float64 for v in self.buffers()):
            raise TypeError("Keep policy buffers in float64")
        b = _prob(baseline, (*self.mass.shape[:-1], 2, 2), self.mass.device)
        if not ((b > 0) & (b < 1)).all():
            raise ValueError("Use interior baseline probabilities")
        b = b.flatten(-2).unsqueeze(-2)
        room = torch.where(self.direction > 0, 1 - b, b)
        radius = (self.mass.unsqueeze(-2) * room).amin(-1)
        scale = torch.where(self.mass > 0, self.mass, 1.0).unsqueeze(-2)
        return b, radius, scale

    def _fractions(self, f):
        f = _check(
            f,
            self.p_value.shape,
            self.mass.device,
            "Use two matching floating fractions per table",
        )
        if not ((f >= 0) & (f < 1)).all():
            raise ValueError("Movement fractions must be in [0,1)")
        return f

    def _values(self, b, radius, scale, f):
        t = radius * f
        h = b + self.direction * (t[..., None] / scale)
        # Roundoff at the open boundary is handled by returning the exact
        # baseline for that direction and by recomputing its actual score.
        stable = ((h > 0) & (h < 1)).all(-1)
        h = torch.where(stable[..., None], h, b)
        a = h.log() - b.log()
        c = torch.log1p(-h) - torch.log1p(-b)
        win = torch.where(self.direction > 0, a, c)
        lose = torch.where(self.direction > 0, c, a)
        values = (self.vertices * (win - lose).unsqueeze(-2)).sum(-1)
        values = values + (self.mass.unsqueeze(-2) * lose).sum(-1, keepdim=True)
        return values, h, stable

    def forward(self, baseline: Tensor, fractions: Tensor) -> Tensor:
        """Per-direction conservative gain before the direction test, in nats."""
        return (
            self._values(*self._inputs(baseline), self._fractions(fractions))[0].amin(
                -1
            )
            - _PAD
        )

    @torch.no_grad()
    def decide(
        self, baseline: Tensor, fractions: Tensor, *, margin: float = 0.0
    ) -> DirectionalFit:
        """Check the exact submitted tables. Never pass a bound to another model."""
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Use a nonnegative finite threshold in nats")
        b, radius, scale = self._inputs(baseline)
        f = self._fractions(fractions)
        vals, h, stable = self._values(b, radius, scale, f)
        by = vals.amin(-1) - _PAD
        ok = stable & (self.p_value <= self.alpha / 2) & (by > margin) & (radius > 0)
        best, index = torch.where(ok, by, 0.0).max(-1)
        enabled = ok.any(-1)
        gather = index[..., None, None].expand(*index.shape, 1, 4)
        chosen = h.gather(-2, gather).squeeze(-2)
        risk = torch.where(enabled[..., None], chosen, b.squeeze(-2)).reshape_as(
            baseline
        )
        flux = (
            (f * radius * self.direction[:, 0]).gather(-1, index[..., None]).squeeze(-1)
        )
        return DirectionalFit(
            risk,
            enabled,
            torch.where(enabled, flux, 0.0),
            best,
            f.clone(),
            by,
            self.p_value.clone(),
        )

    @torch.no_grad()
    def fit(
        self, baseline: Tensor, *, cap: float = 0.95, margin: float = 0.0
    ) -> DirectionalFit:
        """Optimize the lower envelope on both half-lines, then apply both checks."""
        if not 0 < cap < 1:
            raise ValueError("Use a movement cap in (0,1)")
        b, radius, scale = self._inputs(baseline)
        lo = torch.zeros_like(radius)
        hi = torch.full_like(radius, cap)
        for _ in range(52):
            mid = (lo + hi) * 0.5
            vals, h, stable = self._values(b, radius, scale, mid)
            index = vals.argmin(-1)[..., None, None].expand(*mid.shape, 1, 4)
            v = self.vertices.gather(-2, index).squeeze(-2)
            q = (v / scale).clamp(0.0, 1.0)
            right = torch.where(self.direction > 0, h, 1 - h)
            wrong = torch.where(self.direction > 0, 1 - h, h)
            gradient = (q / right - (1 - q) / wrong).sum(-1)
            up = stable & (gradient > 0) & (radius > 0)
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        return self.decide(baseline, lo, margin=margin)

    @torch.no_grad()
    def project(
        self,
        baseline: Tensor,
        candidate: Tensor,
        *,
        retain: float = 0.25,
        cap: float = 0.95,
        margin: float = 0.0,
    ) -> DirectionalFit:
        """KL-project an external table without exceeding its proposed amplitude.

        Keep at least retain of the best certified gain above margin for
        the chosen direction. Reject a reversed or insufficient proposal.
        The result applies to the returned 2x2 risk table, not to the
        original encoder or to arbitrary within-cell predictions.
        """
        if not 0 < retain <= 1:
            raise ValueError("Use retain in (0,1]")
        b, radius, scale = self._inputs(baseline)
        target = (
            _prob(candidate, baseline.shape, baseline.device).flatten(-2).unsqueeze(-2)
        )
        best = self.fit(baseline, cap=cap, margin=margin)
        # On each half-line, log score under the candidate is concave.
        # Find its unrestricted maximizer before imposing the certificate.
        lo = torch.zeros_like(radius)
        hi = torch.full_like(radius, cap)
        for _ in range(52):
            mid = (lo + hi) * 0.5
            h = b + self.direction * ((mid * radius)[..., None] / scale)
            stable = ((h > 0) & (h < 1)).all(-1)
            slope = (self.direction * (target - h) / (h * (1 - h))).sum(-1)
            up = stable & (slope > 0) & (radius > 0)
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        request = lo
        # Truncate at the right end of the concave superlevel set.
        floor = margin + retain * (best.by_direction - margin)

        def bound(f):
            return self._values(b, radius, scale, f)[0].amin(-1) - _PAD

        possible = (
            (best.by_direction > margin)
            & (self.p_value <= self.alpha / 2)
            & (request > 0)
        )
        take = bound(request) >= floor
        search = possible & ~take & (request > best.fractions)
        lo = best.fractions
        hi = torch.maximum(best.fractions, request)
        if search.any():
            for _ in range(52):
                mid = (lo + hi) * 0.5
                ok = bound(mid) >= floor
                lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        chosen = torch.where(possible & take, request, torch.where(search, lo, 0.0))
        chosen = torch.where(bound(chosen) >= floor, chosen, 0.0)
        return self.decide(baseline, chosen, margin=margin)
