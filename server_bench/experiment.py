"""Frozen reference replay, nested ridge comparison, and matched interaction fits."""

import numpy as np

from blca_patch.run import frozen
from study.native import NativeGrid
from study.survival import Censor, Outcomes, folds, metrics, nll
from .cox import RiskSets, designs, elastic, ridge, standard
from .networks import interaction, neural

PENALTIES = (0.01, 0.05, 0.25)
FIXED = 0.05


def split(frame, seed):
    labels = folds(frame, 5, seed)
    for k in range(5):
        tr, te = np.flatnonzero(labels != k), np.flatnonzero(labels == k)
        if len(set(tr) & set(te)) or not len(te):
            raise ArithmeticError("Invalid split")
        yield k, tr, te


def assemble(n, parts):
    """Require one and only one OOF row per patient for every arm."""
    seen = np.zeros(n, int)
    probs = {}
    obs = None
    for rows, values, pred in parts:
        if obs is None:
            obs = Outcomes(*(np.full((n, *v.shape[1:]), np.nan) for v in values))
            probs = {key: np.full((n, 3), np.nan) for key in pred}
        if set(pred) != set(probs) or np.any((rows < 0) | (rows >= n)):
            raise ArithmeticError("Incompatible folds")
        np.add.at(seen, rows, 1)
        for dst, src in zip(obs, values):
            dst[rows] = src
        for name, p in pred.items():
            if p.shape != (len(rows), 3) or not np.all((p > 0) & (p < 1)):
                raise ArithmeticError("Invalid prediction for " + name)
            probs[name][rows] = p
    if not np.all(seen == 1) or not all(np.isfinite(v).all() for v in obs):
        raise ArithmeticError("Incomplete or overlapping OOF coverage")
    return obs, probs


def replay(data, seed, reference):
    frame = data.c.frame
    pieces = []
    for k, tr, te in split(frame, seed):
        grid = NativeGrid(frame.iloc[tr], seed * 100 + k, data.c.native)
        held = frame.iloc[te]
        features = grid.prepare(held.drop(columns=["time", "event"]))
        s, r = frozen(grid, features)
        pieces.append((te, grid.km.transform(held), dict(shannon=s, rbf=r)))
    obs, pred = assemble(len(frame), pieces)
    errors = {}
    for key, old in (("shannon", "task5_shannon"), ("rbf", "full_input_additive_rbf")):
        m = metrics(frame, obs, pred[key])
        expected = reference["fixed_grid"][str(seed)]["metrics"][old]
        errors[key] = max(float(np.max(abs(np.asarray(m[v]) - expected[v])))
                          for v in ("uno_c", "nll", "nll_period"))
    if not all(v <= 1e-9 for v in errors.values()):
        raise ArithmeticError(("Historical parity failed", errors))
    return obs, pred, errors


def linear(data, train_frame, te, seed):
    """Inner validation selects a separate NLL-based rule. B7 stays fixed for B9."""
    tr = train_frame.index.to_numpy()
    assignment = folds(train_frame, 3, seed)
    offset = np.full((len(tr), 3), np.nan)
    costs = {}
    for k in range(3):
        a, b = tr[assignment != k], tr[assignment == k]
        training = train_frame.loc[a]
        risk = RiskSets(training)
        score = Censor(training).transform(train_frame.loc[b])
        for key, (x, y) in designs(data.mean, data.c.z, a, b).items():
            for pen in PENALTIES:
                pred = ridge(risk, x, y, pen)
                if key == "B7_add" and pen == FIXED:
                    offset[assignment == k] = pred
                pair = (key, pen)
                costs[pair] = costs.get(pair, 0.0) + float((nll(pred, score.y) * score.w).sum())
    if not np.isfinite(offset).all():
        raise ArithmeticError("Incomplete cross-fitted offset")
    best, alpha = min(costs, key=costs.get)
    sets = RiskSets(train_frame)
    blocks = designs(data.mean, data.c.z, tr, te)
    out = {key: ridge(sets, a, b, FIXED) for key, (a, b) in blocks.items()}
    out["inner_pick"] = ridge(sets, *blocks[best], alpha)
    rna = standard(data.c.z[tr], data.c.z[te])
    out["B2_elastic"], active = elastic(sets, *rna)
    if data.clinical is not None:
        a, b = standard(data.clinical[tr], data.clinical[te])
        out["B0_clinical"] = ridge(sets, a / np.sqrt(3), b / np.sqrt(3), FIXED)
    return out, offset, dict(selected=best, penalty=alpha, elastic_active=active)


def candidate_fold(data, bags, tr, te, seed, epochs=24):
    train_frame = data.c.frame.iloc[tr]
    if not np.array_equal(train_frame.index.to_numpy(), tr):
        raise ValueError("Patient index mismatch")
    out, offset, record = linear(data, train_frame, te, seed)
    out.update(neural(data, bags, RiskSets(train_frame), tr, te, seed, epochs))
    km = Censor(train_frame)
    added, audit = interaction(data, tr, te, km.transform(train_frame), offset,
                               out["B7_add"], seed)
    out.update(added)
    record.update(branch=audit, n_train=len(tr), n_eval=len(te))
    return out, record
