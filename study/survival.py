"""Fixed half-open survival intervals, cross-fitted censoring and paired inference."""

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

EDGES = np.array([0.0, 365.0, 730.0, 1095.0])
HORIZONS = EDGES[1:]


class SupportError(ValueError):
    """Pre-specified training support requirement failed."""


class Outcomes(NamedTuple):
    y: np.ndarray
    w: np.ndarray
    cumulative: np.ndarray
    cumulative_w: np.ndarray
    g_obs: np.ndarray


@dataclass(frozen=True)
class KM:
    cuts: np.ndarray
    after: np.ndarray

    @classmethod
    def fit(cls, time, event):
        time = np.asarray(time, dtype=float)
        event = np.asarray(event)
        if (
            time.ndim != 1
            or not len(time)
            or time.shape != event.shape
            or not np.all(np.isfinite(time) & (time >= 0) & np.isin(event, [0, 1]))
        ):
            raise ValueError("Expected aligned, valid training outcomes")
        cuts, counts = np.unique(time[event == 0], return_counts=True)
        later = len(time) - np.searchsorted(np.sort(time), cuts, side="right")
        return cls(cuts, np.r_[1.0, np.cumprod(later / (later + counts))])

    def left(self, query):
        return self.after[np.searchsorted(self.cuts, query, side="left")]


class Censor:
    """Marginal KM, or training-age-median stratified KM for sensitivity."""

    def __init__(self, train, conditional=False):
        self.age_cut = float(train.age.median()) if conditional else None
        strata = self.groups(train)
        self.models = []
        for code in range(1 + int(conditional)):
            sub = train.loc[strata == code]
            if not len(sub):
                raise SupportError("Empty training censoring stratum")
            self.models.append(KM.fit(sub.time, sub.event))
        self.support = np.stack([model.left(HORIZONS) for model in self.models])
        if self.support.min() < 0.05:
            raise SupportError("KM at a training boundary below 0.05")
        if (self.transform(train).w.sum(0) <= 0).any():
            raise SupportError("Training period without observed outcomes")

    def groups(self, frame):
        if self.age_cut is None:
            return np.zeros(len(frame), dtype=int)
        return (frame.age.fillna(self.age_cut).to_numpy() > self.age_cut).astype(int)

    def transform(self, frame):
        t = frame.time.to_numpy(float)
        ev = frame.event.to_numpy(float)
        if not np.all(np.isfinite(t) & (t >= 0) & np.isin(ev, [0, 1])):
            raise ValueError("Use nonnegative times and binary events")
        group = self.groups(frame)
        g = np.zeros(len(frame))
        for j, km in enumerate(self.models):
            g[group == j] = km.left(t[group == j])
        control = t[:, None] >= HORIZONS
        cumulative = (ev[:, None] == 1) & ~control
        case = cumulative & (t[:, None] >= EDGES[:-1])
        weight = 1 / np.maximum(0.1, np.where(control, self.support[group], g[:, None]))
        return Outcomes(
            case.astype(float),
            weight * (case | control),
            cumulative.astype(float),
            weight * (cumulative | control),
            g,
        )


def folds(frame, n, seed, *, sites=False):
    """One row per patient. Optionally place every site wholly in one fold."""
    if not frame.index.is_unique or not 2 <= n <= len(frame):
        raise ValueError("Need unique patients and enough rows")
    rng = np.random.default_rng(seed)
    index = np.full(len(frame), -1, dtype=int)
    site = frame.site.astype(str).to_numpy()
    if sites:
        keys, counts = np.unique(site, return_counts=True)
        if len(keys) < n:
            raise SupportError("Insufficient distinct sites")
        sizes = np.zeros(n, dtype=int)
        for j in np.lexsort((rng.random(len(keys)), -counts)):
            k = rng.choice(np.where(sizes == sizes.min())[0])
            index[site == keys[j]] = k
            sizes[k] += counts[j]
    else:
        ev = frame.event.to_numpy() == 1
        stratum = np.where(
            ev, np.searchsorted(HORIZONS, frame.time.to_numpy(), side="right"), 4
        )
        sizes = np.zeros(n, dtype=int)
        for label in np.unique(stratum):
            loc = np.flatnonzero(stratum == label)
            # Cycle within sites to spread their participants over folds.
            site_codes = np.unique(site[loc], return_inverse=True)[1]
            order = rng.permutation(site_codes.max() + 1)[site_codes]
            loc = loc[np.lexsort((rng.random(len(loc)), order))]
            target = np.lexsort((rng.random(n), sizes))
            index[loc] = np.resize(target, len(loc))
            sizes += np.bincount(index[loc], minlength=n)
    if set(index) != set(range(n)):
        raise SupportError("Empty fold")
    return index


def nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def loss(p, o):
    return float((nll(p, o.y) * o.w).sum() / o.w.sum())


def paired(a, b, o):
    d = ((nll(a, o.y) - nll(b, o.y)) * o.w).sum(1)
    w = o.w.sum(1)
    delta = d.sum() / w.sum()
    se = np.std(d - delta * w, ddof=1) * np.sqrt(len(w)) / w.sum()
    return float(delta), float(se)


def summary_support(frame, o):
    observed = o.w > 0
    n = observed.sum(0)
    at = (frame.time.to_numpy()[:, None] >= EDGES[:-1]).sum(0)
    return dict(
        at_risk=at.tolist(),
        events=o.y.sum(0).astype(int).tolist(),
        censored_in_period=(at - n).tolist(),
        observed_patient_periods=n.tolist(),
        ess=(o.w.sum(0) ** 2 / (o.w**2).sum(0)).tolist(),
        max_weight=o.w.max(0).tolist(),
        at_cap=(o.w >= 10).sum(0).tolist(),
    )


def _concordance(frame, o, risk):
    # Uno concordance truncated before 1095 days. Use the same fixed
    # three-year risk for every comparable pair, excluding tied times.
    t = frame.time.to_numpy()
    events = np.flatnonzero((frame.event.to_numpy() == 1) & (t < HORIZONS[-1]))
    later = t[None, :] > t[events, None]
    order = risk[events, None] - risk[None, :]
    w = later / np.maximum(0.1, o.g_obs[events, None]) ** 2
    return (
        float((w * ((order > 0) + 0.5 * (order == 0))).sum() / w.sum())
        if w.sum()
        else None
    )


def _auc(y, w, risk):
    case = (y > 0) & (w > 0)
    non = (y == 0) & (w > 0)
    if not (case.any() and non.any()):
        return None
    d = risk[case, None] - risk[None, non]
    a = w[case, None] * w[None, non]
    return float((a * ((d > 0) + 0.5 * (d == 0))).sum() / a.sum())


def metrics(frame, o, p):
    if p.shape != o.w.shape or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid hazard predictions")
    cum = 1 - np.cumprod(1 - p, axis=1)
    w = o.cumulative_w
    observed = (w * o.cumulative).sum(0) / w.sum(0)
    expected = cum.mean(0)
    # Horvitz-Thompson Brier per initial patient, trapezoids from t=0.
    brier = (w * (cum - o.cumulative) ** 2).mean(0)
    area = np.sum(np.diff(EDGES) * (np.r_[0, brier[:-1]] + brier) / 2) / EDGES[-1]
    return dict(
        nll=loss(p, o),
        nll_period=((nll(p, o.y) * o.w).sum(0) / o.w.sum(0)).tolist(),
        brier=brier.tolist(),
        brier_mean=float(brier.mean()),
        ibs_grid=float(area),
        uno_c=_concordance(frame, o, cum[:, -1]),
        auc=[_auc(y, a, r) for y, a, r in zip(o.cumulative.T, w.T, cum.T)],
        observed_cumulative=observed.tolist(),
        predicted_cumulative=expected.tolist(),
        absolute_calibration_3y=float(abs(expected[-1] - observed[-1])),
    )


def bootstrap(
    frame, o, pred, *, seed, repetitions=4000, cluster=False, reference="additive"
):
    """Paired bootstrap numerators for all models with one denominator per resample."""
    names = tuple(pred)
    ref = nll(pred[reference], o.y)
    d = np.stack([((ref - nll(pred[k], o.y)) * o.w).sum(1) for k in names], axis=1)
    w = o.w.sum(1)
    if cluster:
        group, codes = np.unique(frame.site.to_numpy(), return_inverse=True)
        design = np.eye(len(group))[codes]
        d = design.T @ d
        w = design.T @ w
    if not np.isfinite(w).all() or w.sum() <= 0 or repetitions < 1:
        raise ValueError("Positive weights and bootstrap sample size required")
    rng = np.random.default_rng(seed)
    n = len(w)
    estimates = []
    while sum(len(a) for a in estimates) < repetitions:
        size = min(512, repetitions - sum(len(a) for a in estimates))
        freq = rng.multinomial(n, np.full(n, 1 / n), size=size)
        total = freq @ w
        estimates.append((freq[total > 0] @ d) / total[total > 0, None])
    array = np.concatenate(estimates)
    return dict(zip(names, array.T))


def interval(delta, replicates):
    bounds = np.quantile(replicates, [0.025, 0.975])
    return dict(
        gain=float(delta),
        lo=float(bounds[0]),
        hi=float(bounds[1]),
        bootstrap_se=float(np.std(replicates, ddof=1)),
    )
