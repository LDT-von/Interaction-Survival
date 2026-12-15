"""Train a 2x2 interaction on an externally supplied, frozen hazard model.

Only this head's fitted offsets and cutpoints are needed at deployment.
The alternative remains a research model. Validation and the on/off choice
must be external to the cohort used to estimate the offsets.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .objectives import labels


def _sign(a):
    return a.new_tensor([1.0, -1.0, -1.0, 1.0])


def rectangle_loss(
    logits: Tensor, events: Tensor, controls: Tensor, *, pseudo: float = 0.0
) -> Tensor:
    """Conditional cross entropy per rectangle, with no marginal-logit gradient.

    Inputs [...,2,2]. Cell labels/counts must be fixed. The loss is normalized
    by the total weight of the two checkerboard outcomes in each rectangle.
    If neither pattern occurs its loss and gradient are both zero. Adding a
    row or column to the logits never changes the loss. Natural logarithms.
    """
    args = logits, events, controls
    if (
        any(not isinstance(x, Tensor) or x.is_complex() for x in args)
        or not logits.is_floating_point()
    ):
        raise TypeError("Expected floating logits and real counts")
    if (
        logits.shape[-2:] != (2, 2)
        or not logits.numel()
        or any(a.shape != logits.shape or a.device != logits.device for a in args)
    ):
        raise ValueError("Match [...,2,2] shapes and devices")
    if (
        not math.isfinite(pseudo)
        or pseudo < 0
        or events.requires_grad
        or controls.requires_grad
        or not (
            torch.isfinite(logits).all()
            & (events >= 0).all()
            & (controls >= 0).all()
            & torch.isfinite(events.double() + controls.double() + pseudo).all()
        )
    ):
        raise ValueError("Use finite logits and fixed nonnegative counts and pseudo")
    a, e, c = (v.double().flatten(-2) for v in args)
    sign = _sign(a)
    pos = (torch.where(sign > 0, e, c) + pseudo).log().sum(-1)
    neg = (torch.where(sign > 0, c, e) + pseudo).log().sum(-1)
    supported = torch.isfinite(pos) | torch.isfinite(neg)
    pi = torch.where(supported, pos - neg, 0.0).sigmoid()
    score = (a * sign).sum(-1)
    return torch.where(
        supported, F.binary_cross_entropy_with_logits(score, pi, reduction="none"), 0.0
    )


def _validate(x, z, b):
    if (
        any(not isinstance(t, Tensor) or t.is_complex() for t in (x, z, b))
        or not b.is_floating_point()
    ):
        raise TypeError(
            "Use real one-dimensional concepts and floating baseline probabilities"
        )
    if (
        b.ndim != 2
        or not b.numel()
        or any(t.device != b.device or t.shape != (len(b),) for t in (x, z))
    ):
        raise ValueError("Expected [N], [N], [N,T] on one device")
    if not (
        torch.isfinite(x).all() & torch.isfinite(z).all() & ((b > 0) & (b < 1)).all()
    ):
        raise ValueError(
            "Concepts must be finite and baseline hazards strictly between zero and one"
        )


def _index(x, z, cuts):
    return 2 * (x.double() > cuts[0]).long() + (z.double() > cuts[1]).long()


def _sum(w, g):
    return w.T @ g


def _project(logits, b, w, g, theta):
    # Solve the three independent moment equations in the span of
    # [1,x,z]. No regularization is added to the target moments.
    design = theta.new_tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    )
    offset = theta[:, None] * _sign(theta) / 4
    active = theta != 0
    w = w / w.sum(0)
    for _ in range(100):
        p = torch.sigmoid(logits + g @ offset.T)
        grad = _sum((p - b) * w, g) @ design
        todo = (grad.abs().amax(-1) > 2e-13) & active
        if not todo.any():
            return offset
        diag = _sum(w * p * (1 - p), g)[todo]
        hess = design.T @ (diag[..., None] * design)
        step = torch.linalg.solve(hess, grad[todo, ..., None]).squeeze(-1) @ design.T
        # Capped change avoids shooting past saturated cell logits.
        offset[todo] -= step / (step.abs().amax(-1, keepdim=True) / 1.5).clamp_min(1.0)
    raise RuntimeError("Moment equations did not converge. Check effective support.")


def _supervised(logits, y, w, g, precision):
    # Same one-parameter offset, fitted by ordinary weighted Bernoulli loss.
    d = (g @ _sign(y))[:, None] / 4
    lo, hi = torch.full_like(y[0], -160.0), torch.full_like(y[0], 160.0)
    for _ in range(56):
        mid = (lo + hi) / 2
        grad = (((logits + d * mid).sigmoid() - y) * w * d).sum(0) + precision * mid
        lo, hi = torch.where(grad < 0, mid, lo), torch.where(grad < 0, hi, mid)
    return (lo + hi) / 2


class OverlayFit(NamedTuple):
    theta: Tensor
    event_count: Tensor
    control_count: Tensor
    baseline_by_cell: Tensor
    precision: Tensor
    supported: Tensor
    moment_error: Tensor


class InteractionOverlay(nn.Module):
    """Closed-form conditional training and a train-only marginal calibration.

    Pass one continuous concept per side and patient, plus [N,T] out-of-fold
    hazard predictions to fit(). At prediction time use the refitted baseline.
    For binary inputs cuts=(0.5,0.5) fixes the state identities. A correction
    is disabled for each period lacking even one cell. Default fit learns
    median cuts using the fit cohort only. No patient rows enter state_dict.
    """

    def __init__(self, periods: int):
        super().__init__()
        if type(periods) is not int or periods < 1:
            raise ValueError("periods must be a positive integer")
        self.register_buffer("cuts", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("offset", torch.zeros(periods, 4, dtype=torch.float64))
        self.register_buffer("fitted", torch.tensor(False))

    def _check(self, x, z, b):
        _validate(x, z, b)
        if (
            b.size(1) != len(self.offset)
            or b.device != self.offset.device
            or self.offset.dtype != torch.float64
        ):
            raise ValueError(
                "Use matching periods and keep this head in float64 on the data device"
            )

    @torch.no_grad()
    def fit(
        self,
        x: Tensor,
        z: Tensor,
        baseline_oof: Tensor,
        y: Tensor,
        w: Tensor | None = None,
        *,
        cuts=None,
        prior_precision: float = 1.0,
        project: bool = True,
        estimator: str = "contrast",
    ) -> OverlayFit:
        """Fit on training patients only. This operation has no autograd graph.

        Weight-zero labels may be missing. Use prior_precision=0 for the
        unshrunk contrast. For the matched patient-BCE control use
        estimator="supervised". Regularization uses the supplied weight scale.
        """
        self._check(x, z, baseline_oof)
        y, w = labels(y, w)
        if y.shape != baseline_oof.shape or y.device != baseline_oof.device:
            raise ValueError("Align observations and OOF predictions")
        if (
            not math.isfinite(prior_precision)
            or prior_precision < 0
            or type(project) is not bool
            or estimator not in ("contrast", "supervised")
        ):
            raise ValueError("Check prior_precision, project and estimator")
        if cuts is None:
            cut = torch.stack([torch.quantile(v.double(), 0.5) for v in (x, z)])
        else:
            cut = torch.as_tensor(cuts, device=y.device, dtype=y.dtype)
            if cut.shape != (2,) or not torch.isfinite(cut).all():
                raise ValueError("cuts must have two finite entries")
        b = baseline_oof.double()
        logit = torch.logit(b)
        g = F.one_hot(_index(x, z, cut), num_classes=4).double()
        e, c = _sum(w * y, g), _sum(w * (1 - y), g)
        valid = ((e + c) > 0).all(-1)
        means = torch.where((e + c) > 0, _sum(w * b, g) / (e + c), 0.5)
        # Use normalized odds from the two sums separately for numerical
        # stability with very small or near-one baseline predictions.
        base_odds = torch.where(
            (e + c) > 0, _sum(w * b, g).log() - _sum(w * (1 - b), g).log(), 0.0
        )
        precision = 1 / (1 / (e + 0.5) + 1 / (c + 0.5)).sum(-1)
        if estimator == "contrast":
            raw = (((e + 0.5).log() - (c + 0.5).log() - base_odds) * _sign(y)).sum(-1)
            theta = raw * precision / (precision + prior_precision)
        else:
            theta = _supervised(logit, y, w, g, prior_precision)
        theta = torch.where(valid, theta, 0.0)
        offset = (
            _project(logit, b, w, g, theta)
            if project
            else theta[:, None] * _sign(y) / 4
        )
        if not torch.isfinite(offset).all():
            raise FloatingPointError("Invalid interaction fit")
        diff = _sum(w * ((logit + g @ offset.T).sigmoid() - b), g).reshape(-1, 2, 2)
        moment_error = torch.cat((diff.sum(1), diff.sum(2)), 1).abs().amax(-1) / w.sum(
            0
        )
        self.offset.copy_(offset)
        self.cuts.copy_(cut)
        self.fitted.fill_(True)
        return OverlayFit(theta, e, c, means, precision, valid, moment_error)

    def forward(
        self, x: Tensor, z: Tensor, baseline: Tensor, *, enabled: bool = True
    ) -> Tensor:
        """Per-patient hazards. Disabled or missing-support periods are exact identities."""
        self._check(x, z, baseline)
        if type(enabled) is not bool:
            raise TypeError("enabled must be boolean")
        if not enabled:
            return baseline
        if not self.fitted:
            raise RuntimeError("Fit the overlay or load its state before enabling it")
        idx = _index(x, z, self.cuts)
        delta = self.offset[:, idx].T
        out = (torch.logit(baseline.double()) + delta).sigmoid().to(baseline.dtype)
        return torch.where(delta == 0, baseline, out)
