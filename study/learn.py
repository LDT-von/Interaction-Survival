"""Nested selection, cross-fitted nuisance estimates, and frozen interaction training."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import expit, logit

from task6_surv import InteractionOverlay
from .survival import Censor, Outcomes, folds, loss, nll, paired


GRID = tuple((spline, pen) for spline in (False, True) for pen in (0.5, 5.0, 50.0))
PAIR = ["til", "ifng"]
CLINICAL = ["age", "stage", "male"]


class Transform:
    """Fit all imputation, knots and scales on the training portion only."""

    def __init__(self, train, kind, spline):
        self.kind = kind
        if kind not in (
            "til",
            "ifng",
            "additive",
            "product",
            "clinical",
            "adjusted",
            "purity",
        ):
            raise ValueError(kind)
        self.cols = [kind] if kind in PAIR else [] if kind == "clinical" else PAIR
        self.clinical = CLINICAL if kind in ("clinical", "adjusted", "purity") else []
        if kind == "purity":
            self.clinical = self.clinical + ["purity"]
        self.medians = (
            train[self.clinical].median().fillna(0.0) if self.clinical else None
        )
        self.knots = (
            np.quantile(train[self.cols].to_numpy(float), [0.2, 0.5, 0.8], axis=0)
            if spline and self.cols
            else None
        )
        values = self._raw(train)
        self.mean = values.mean(0)
        sd = values.std(0)
        self.sd = np.where(sd > 1e-9, sd, 1.0)
        self.keep = sd > 1e-9

    def _raw(self, df):
        pieces = []
        for i, col in enumerate(self.cols):
            a = df[col].to_numpy(float)[:, None]
            if not np.isfinite(a).all():
                raise ValueError("Concepts cannot be missing")
            if self.knots is not None:
                a = np.column_stack([a, np.maximum(0.0, a - self.knots[:, i])])
            pieces.append(a)
        if self.kind == "product":
            x, z = pieces
            pieces.append((x[:, :, None] * z[:, None, :]).reshape(len(df), -1))
        if self.clinical:
            a = df[self.clinical]
            pieces.extend(
                [a.fillna(self.medians).to_numpy(float), a.isna().to_numpy(float)]
            )
        return np.concatenate(pieces, 1)

    def design(self, df):
        a = (self._raw(df) - self.mean) / self.sd
        return np.column_stack((np.ones(len(df)), a[:, self.keep]))


def ridge(x, o, penalty):
    """Independent IRLS fits. Add half an event and a control half at mean covariates."""
    coeff = np.zeros((o.y.shape[1], x.shape[1]))
    coeff[:, 0] = logit(((o.w * o.y).sum(0) + 0.5) / (o.w.sum(0) + 1))
    reg = np.r_[0.0, np.full(x.shape[1] - 1, penalty)]
    for _ in range(70):
        p = expit(x @ coeff.T)
        intercept = expit(coeff[:, 0])
        grad = ((p - o.y) * o.w).T @ x + coeff * reg
        grad[:, 0] += intercept - 0.5
        if np.max(abs(grad)) < 1.0e-8:
            break
        diag = (p * (1 - p) * o.w).T
        hess = x.T @ (diag[..., None] * x) + np.diag(reg)
        hess[:, 0, 0] += intercept * (1 - intercept)
        step = np.linalg.solve(hess, grad[..., None])[..., 0]
        coeff -= step / np.maximum(1.0, abs(step @ x.T).max(1, keepdims=True) / 2.0)
    else:
        raise ArithmeticError("Ridge logistic solver did not converge")
    return coeff


@dataclass
class Base:
    transform: Transform
    coef: np.ndarray
    config: tuple

    def predict(self, frame):
        return np.clip(
            expit(self.transform.design(frame) @ self.coef.T), 1e-9, 1 - 1e-9
        )


def fit_one(train, o, kind, config):
    tr = Transform(train, kind, config[0])
    return Base(tr, ridge(tr.design(train), o, config[1]), config)


class Grid:
    """Tuning and strictly out-of-sample nuisance predictions on each split."""

    def __init__(self, frame, seed, conditional=False):
        self.train = frame
        self.seed = seed
        self.conditional = conditional
        self.km = Censor(frame, conditional)
        self.risk = self.km.transform(frame)
        assignment = folds(frame, 3, seed)
        self.parts = []
        for k in range(3):
            sub = frame.iloc[assignment != k]
            test = frame.iloc[assignment == k]
            km = Censor(sub, conditional)
            self.parts.append(
                (sub, test, km.transform(sub), km.transform(test), assignment == k)
            )

    def select(self, kind):
        grid = GRID if kind != "clinical" else GRID[:3]
        scores = np.zeros(len(grid))
        for tr, te, r, t, _ in self.parts:
            for spline in sorted(set(s for s, _ in grid)):
                transform = Transform(tr, kind, spline)
                x, xt = transform.design(tr), transform.design(te)
                for j, (s, pen) in enumerate(grid):
                    if s == spline:
                        coeff = ridge(x, r, pen)
                        probs = np.clip(expit(xt @ coeff.T), 1e-9, 1 - 1e-9)
                        scores[j] += (t.w * nll(probs, t.y)).sum()
        config = grid[int(scores.argmin())]
        return fit_one(self.train, self.risk, kind, config)

    def child(self, k):
        return Grid(self.parts[k][0], self.seed + 1009 * (k + 1), self.conditional)


@dataclass
class CrossFit:
    base: Base
    oof: np.ndarray
    labels: Outcomes
    head: InteractionOverlay
    info: dict

    def predict(self, frame, enabled=True):
        b = self.base.predict(frame)
        t = torch.as_tensor
        h = self.head(
            t(frame.til.to_numpy(float)),
            t(frame.ifng.to_numpy(float)),
            t(b),
            enabled=enabled,
        )
        return h.numpy()


def overlay(train, b, o, **options):
    head = InteractionOverlay(b.shape[1])
    args = [train.til.to_numpy(float), train.ifng.to_numpy(float), b, o.y, o.w]
    info = head.fit(*map(torch.as_tensor, args), **options)
    return head, info


def _cross(grid, kind, heldout=False):
    tr = grid.train
    b = np.zeros_like(grid.risk.w)
    o = Outcomes(*(np.zeros_like(a) for a in grid.risk))
    gate = None
    for k, (_, test, _, r, loc) in enumerate(grid.parts):
        child = grid.child(k)
        if k == 0 and heldout:
            # Even the choice of spline/regularization for the gate predictor
            # is made with no access to the independent selection fold.
            candidate, _ = _cross(child, kind, heldout=False)
            b[loc] = candidate.base.predict(test)
            delta, se = paired(b[loc], candidate.predict(test), r)
            gate = dict(
                enable=bool(delta > se + 1e-14),
                gain=delta,
                se=se,
                selection_n=len(test),
            )
        else:
            b[loc] = child.select(kind).predict(test)
        for dst, part in zip(o, r):
            dst[loc] = part
    if not np.all(b > 0) or not np.array_equal(o.y, grid.risk.y):
        raise RuntimeError("Incomplete or misaligned cross-fitting")
    base = grid.select(kind)
    head, report = overlay(tr, b, o)
    refit = base.predict(tr)
    correction = CrossFit(base, b, o, head, {})
    always = correction.predict(tr)
    info = dict(
        config=list(base.config),
        supported=report.supported.tolist(),
        theta=report.theta.tolist(),
        max_moment_error=float(report.moment_error.max()),
        oof_nll=loss(b, o),
        train_refit_nll=loss(refit, grid.risk),
        train_always_nll=loss(always, grid.risk),
        calibration_shift=((o.w * (refit - b)).sum(0) / o.w.sum(0)).tolist(),
    )
    correction.info = info
    return correction, gate


def _leakage(train, test, fit, full):
    # Fit separate nonlinear probes to the frozen probability correction.
    # A training-mean predictor supplies the denominator of each test R^2.
    diff = fit.predict(train) - fit.base.predict(train)
    w = fit.labels.w
    mean = (w * diff).sum(0) / w.sum(0)
    changes = full - fit.base.predict(test)
    result = {}
    for side in PAIR:
        t = Transform(train, side, True)
        x, xt = t.design(train), t.design(test)
        ridge_pen = np.diag(np.r_[0.0, np.full(x.shape[1] - 1, 1.0)])
        coeff = np.linalg.solve(
            x.T @ (w.T[..., None] * x) + ridge_pen, ((w * diff).T @ x)[..., None]
        )[..., 0]
        pred = xt @ coeff.T
        # Return per-patient squared errors, combined using held-out weights later.
        result[side] = (pred - changes) ** 2
    result["constant"] = (changes - mean) ** 2
    return result


def run_fold(grid, test, *, controls=True, kind="additive"):
    if not grid.train.index.intersection(test.index).empty:
        raise ValueError("Train and evaluation IDs overlap")
    train = grid.train
    fit, gate = _cross(grid, kind, heldout=True)
    b = fit.base.predict(test)
    full = fit.predict(test)
    off = fit.predict(test, enabled=False)
    if not np.array_equal(off, b):
        raise RuntimeError("Disabling interaction must reproduce the additive model")
    out = {"additive": b, "always": full, "gate": full if gate["enable"] else b}
    info = dict(
        fit.info,
        **gate,
        km_min=float(grid.km.support.min()),
        n_train=len(train),
        n_test=len(test),
    )
    if controls:
        for name, options in {
            "unprojected": dict(project=False),
            "unshrunk": dict(prior_precision=0.0),
            "supervised": dict(estimator="supervised"),
        }.items():
            head, _ = overlay(train, fit.oof, fit.labels, **options)
            out[name] = CrossFit(fit.base, fit.oof, fit.labels, head, {}).predict(test)
        for name in ("til", "ifng", "product", "clinical"):
            out[name] = grid.select(name).predict(test)
    return out, info, _leakage(train, test, fit, full)
