"""Nested out-of-fold selection of a fixed correction to an external predictor."""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
from torch import Tensor, nn

from .overlay import InteractionOverlay, OverlayFit, _validate
from .objectives import labels


class GateFit(NamedTuple):
    """Scalar gate decision and training-only table summaries, with no patient rows."""

    enabled: bool
    gain: float
    se: float
    selection_n: int
    candidate: OverlayFit
    final: OverlayFit


FoldPredictor = Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]


def _groups(v, x):
    if (
        not isinstance(v, Tensor)
        or v.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
        or v.device != x.device
        or v.shape != x.shape
    ):
        raise ValueError("Assign one integer split per patient on the same device")
    return v.long()


def _gain(a, b, y, w):
    # Paired influence-function SE of the difference of two ratios with
    # common denominator. The independent unit is a patient, not a period.
    y, w = labels(y, w)
    total = w.sum(1)
    if (total > 0).sum() < 2:
        raise ValueError("Need at least two weighted selection patients")

    def nll(h):
        p = h.double().clamp(1e-12, 1 - 1e-12)
        return -torch.where(y.bool(), p.log(), torch.log1p(-p))

    d = ((nll(a) - nll(b)) * w).sum(1)
    delta = d.sum() / total.sum()
    se = (d - total * delta).std(unbiased=True) * len(d) ** 0.5 / total.sum()
    if not (torch.isfinite(delta) & torch.isfinite(se)):
        raise FloatingPointError("Invalid selection statistics")
    return float(delta), float(se)


class GuardedOverlay(nn.Module):
    """Fit an interaction with a held-out switch, then refit inside training.

    Input x and z are fixed entry concepts, one row per distinct patient.
    The callback fit_predict(fit_idx, predict_idx) must train a fresh baseline
    using only fit_idx and return detached (hazards, targets, weights), each
    [len(predict_idx),T] in predict_idx order. Fit nuisance models and tune
    hyperparameters only inside fit_idx. All indices refer to the supplied
    training cohort. An external test set has no role in fit.

    Fold 0 selects the correction. The remaining folds are used to fit the
    candidate by cross-fitting. Optionally provide an inner_fold assignment
    for that subset, aligned to all N rows. The final correction uses the
    whole training cohort's OOF predictions. Refit the external baseline on
    the whole training cohort before predicting new patients. This selection
    rule is a heuristic for risk, not a p-value or a test of no interaction.
    """

    def __init__(self, periods: int):
        super().__init__()
        self.overlay = InteractionOverlay(periods)
        self.register_buffer("enabled", torch.tensor(False))

    def fit(
        self,
        x: Tensor,
        z: Tensor,
        fold: Tensor,
        fit_predict: FoldPredictor,
        *,
        inner_fold: Tensor | None = None,
        cuts=None,
        prior_precision: float = 1.0,
    ) -> GateFit:
        if (
            not isinstance(x, Tensor)
            or not isinstance(z, Tensor)
            or x.ndim != 1
            or not x.numel()
            or x.shape != z.shape
            or x.is_complex()
            or z.is_complex()
            or x.requires_grad
            or z.requires_grad
            or x.device != z.device
            or x.device != self.overlay.offset.device
            or self.overlay.offset.dtype != torch.float64
            or not callable(fit_predict)
            or not (torch.isfinite(x).all() & torch.isfinite(z).all())
        ):
            raise ValueError(
                "Use fixed finite [N] concepts, a float64 head and a fold callback"
            )
        fold = _groups(fold, x)
        selector = fold == 0
        inner = fold if inner_fold is None else _groups(inner_fold, x)
        if (
            (fold < 0).any()
            or selector.sum() < 2
            or fold.unique().numel() < 3
            or (inner[~selector] < 0).any()
            or inner[~selector].unique().numel() < 2
        ):
            raise ValueError(
                "Need fold 0 with >=2 patients and >=2 other training folds"
            )
        periods = len(self.overlay.offset)
        ids = torch.arange(len(x), device=x.device)

        def predict(fit_idx, eval_idx):
            b, y, w = fit_predict(fit_idx.clone(), eval_idx.clone())
            _validate(x[eval_idx], z[eval_idx], b)
            if (
                b.requires_grad
                or b.shape != (len(eval_idx), periods)
                or any(
                    not isinstance(t, Tensor)
                    or t.requires_grad
                    or t.is_complex()
                    or t.shape != b.shape
                    or t.device != x.device
                    for t in (y, w)
                )
            ):
                raise ValueError(
                    "Return three fixed aligned [patients, periods] tensors"
                )
            # Snapshot before the next callback can reuse the same buffers.
            return tuple(t.double().clone() for t in (b, y, w))

        def cross(rows, assignment, known=None):
            local = assignment[rows]
            result = tuple(
                torch.empty((len(rows), periods), device=x.device, dtype=torch.float64)
                for _ in range(3)
            )
            for value in local.unique(sorted=True):
                held = local == value
                values = (
                    known
                    if known is not None and int(value) == 0
                    else predict(rows[~held], rows[held])
                )
                for dst, src in zip(result, values):
                    dst[held] = src
            return result

        def estimate(rows, obs):
            head = InteractionOverlay(periods).to(x.device)
            report = head.fit(
                x[rows], z[rows], *obs, cuts=cuts, prior_precision=prior_precision
            )
            return head, report

        train = ids[~selector]
        validation = ids[selector]
        inner_predictions = cross(train, inner)
        pilot, report = estimate(train, inner_predictions)
        selection = predict(train, validation)
        b, y, w = selection
        delta, se = _gain(b, pilot(x[selector], z[selector], b), y, w)
        enabled = delta > se + 1e-14
        all_predictions = cross(ids, fold, known=selection)
        _, y0, w0 = inner_predictions
        _, y1, w1 = all_predictions
        if not torch.equal((w0 > 0), (w1[train] > 0)) or not torch.equal(
            y0[w0 > 0], y1[train][w0 > 0]
        ):
            raise ValueError(
                "Patient labels or observation masks changed across splits"
            )
        final, audit = estimate(ids, all_predictions)
        self.overlay.load_state_dict(final.state_dict())
        self.enabled.fill_(enabled)
        return GateFit(enabled, delta, se, len(validation), report, audit)

    def forward(
        self, x: Tensor, z: Tensor, baseline: Tensor, *, enabled: bool | None = None
    ) -> Tensor:
        """Use the training decision unless an explicit ablation is requested."""
        if not self.overlay.fitted:
            raise RuntimeError("Fit the guarded overlay or load its state first")
        choice = bool(self.enabled) if enabled is None else enabled
        return self.overlay(x, z, baseline, enabled=choice)
