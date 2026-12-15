"""WSI distribution features and a training-only smoothed comparable-pair loss."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from blca_patch.data import UNI
from server_bench.cox import RiskSets, designs, ridge, standard
from server_bench.experiment import FIXED
from study.survival import Censor, HORIZONS, folds


def patch_dispersion(data):
    """One population SD per UNI dimension, pooled over all eligible patches."""
    paths = sorted(Path(UNI).glob("*.pt"))
    digest = sha256()
    result = []
    for i, key in enumerate(data.ids):
        files = [p for p in paths if p.name[:12] == key
                 and p.name[13:15] == "01" and "-DX" in p.name]
        if not files:
            raise ValueError("Missing primary slide")
        bag = torch.cat([torch.load(p, map_location="cpu", weights_only=True).float()
                         for p in files]).contiguous()
        digest.update(len(bag).to_bytes(8, "little"))
        digest.update(bag.numpy().data)
        sd, mu = torch.std_mean(bag, dim=0, correction=0)
        if not np.allclose(mu.numpy(), data.mean[i], rtol=4e-5, atol=4e-5):
            raise ArithmeticError("Patch mean differs from the B4 feature")
        result.append(sd.numpy())
        del bag
    if digest.hexdigest() != data.signature["uni_sha256"] or not np.isfinite(result).all():
        raise ValueError("Dispersion and mean do not use identical bags")
    return np.asarray(result, float)


class PairLoss:
    def __init__(self, frame, obs):
        t = frame.time.to_numpy()
        deaths = (frame.event.to_numpy() == 1) & (t < HORIZONS[-1])
        self.left, self.right = np.nonzero(deaths[:, None] & (t[:, None] < t[None, :]))
        if not len(self.left):
            raise ValueError("No training pairs")
        w = np.maximum(0.1, obs.g_obs[self.left]) ** -2
        self.weights = w / w.sum()

    def value_grad(self, score):
        diff = score[self.right] - score[self.left]
        g = self.weights * expit(diff)
        grad = np.bincount(self.right, weights=g, minlength=len(score))
        grad -= np.bincount(self.left, weights=g, minlength=len(score))
        return self.weights @ np.logaddexp(0, diff), grad


def rank_fit(risk, pairs, a, b):
    def objective(beta):
        scores = a @ beta
        c, gc = risk.value_grad(scores)
        r, gr = pairs.value_grad(scores)
        loss = 0.75 * c + 0.25 * r + 0.5 * FIXED * (beta @ beta)
        return loss, a.T @ (0.75 * gc + 0.25 * gr) + FIXED * beta

    fit = minimize(objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500})
    if not fit.success or not np.max(abs(fit.jac)) <= 1e-5:
        raise ArithmeticError("Pair-regularized Cox fit did not converge")
    return risk.predict(a @ fit.x, b @ fit.x)


def weak_mix(first, second, weight):
    return tuple(np.column_stack((a * np.sqrt(1 - weight), b * np.sqrt(weight)))
                 for a, b in zip(first, second))


def axes(blocks, risk):
    """Relative log cumulative hazard versus the training-centroid covariate."""
    preds, scores = {}, []
    for key in ("B4_mean", "B1_rna"):
        a, b = blocks[key]
        p = ridge(risk, a, np.vstack((b, np.zeros(a.shape[1]))), FIXED)
        log_cum = np.log(-np.log1p(-p).sum(1))
        scores.append(log_cum[:-1] - log_cum[-1])
        preds[key] = p[:-1]
    return preds, np.column_stack(scores)


def crossfit(mean, rna, frame, seed):
    """Every training patient's offset and both score axes exclude that patient."""
    idx = frame.index.to_numpy()
    assignment = folds(frame, 3, seed)
    offset = np.full((len(idx), 3), np.nan)
    scores = np.full((len(idx), 2), np.nan)
    for k in range(3):
        loc = assignment == k
        a, b = idx[~loc], idx[loc]
        if np.intersect1d(a, b).size:
            raise ArithmeticError("Overlapping inner patients")
        pred, s = axes(designs(mean, rna, a, b), RiskSets(frame.loc[a]))
        offset[loc], scores[loc] = pred["B4_mean"], s
    if not (np.isfinite(scores).all() and np.isfinite(offset).all()):
        raise ArithmeticError("Incomplete cross-fit")
    return offset, scores


def fit_backbones(mean, rna, dispersion, frame, te):
    tr = frame.index.to_numpy()
    km = Censor(frame)
    obs = km.transform(frame)
    sets = RiskSets(frame)
    pair = PairLoss(frame, obs)
    blocks = designs(mean, rna, tr, te)
    out, held_scores = axes(blocks, sets)
    out["B7_add"] = ridge(sets, *blocks["B7_add"], FIXED)
    level = ((obs.w * obs.y).sum(0) + 0.5) / (obs.w.sum(0) + 1)
    out["null"] = np.tile(level, (len(te), 1))
    x, z = blocks["B4_mean"], blocks["B1_rna"]
    sd = tuple(d / np.sqrt(d.shape[1]) for d in standard(dispersion[tr], dispersion[te]))
    richer = weak_mix(x, sd, 0.25)
    out["W_sd"] = ridge(sets, *sd, FIXED)
    out["W_dist"] = ridge(sets, *richer, FIXED)
    out["W_rank"] = rank_fit(sets, pair, *x)
    out["W_dist_rank"] = rank_fit(sets, pair, *richer)
    out["W_rna10"] = ridge(sets, *weak_mix(x, z, 0.10), FIXED)
    return out, held_scores, km, obs
