"""Protocol tests use synthetic identifiers and no patient files."""

import sys
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import minimize
from scipy.special import expit
import torch

pd = pytest.importorskip("pandas")
pytest.importorskip("openpyxl")

from study.cohorts import _parse_til, _stage, holdout_sites  # noqa: E402
from study.evaluate import decision, SEEDS  # noqa: E402
from study.learn import Grid, ridge, run_fold, Transform  # noqa: E402
from study.survival import (  # noqa: E402
    Censor,
    KM,
    folds,
    nll,
    loss,
    paired,
    bootstrap,
    metrics,
    EDGES,
    SupportError,
)


def frame(n=120, seed=415):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        dict(
            time=rng.integers(0, 2200, n).astype(float),
            event=rng.binomial(1, 0.5, n),
            site=rng.choice(list("ABCDEFGHIJK"), n),
            til=rng.exponential(10, n),
            ifng=rng.normal(size=n),
            age=rng.integers(20, 88, n),
            male=rng.binomial(1, 0.5, n),
            stage=rng.integers(1, 5, n),
            purity=rng.uniform(0.1, 1, n),
        )
    )
    frame.loc[frame.index[:3], "stage"] = np.nan
    return frame


def test_til_repair_rejects_wrong_shift():
    h = ["pid", "slide", "n", "clusters"] + [
        "til_percentage",
        "N_cluster",
        *list("ABCDEF"),
    ] * 2
    r = ['TEST-XX-9999, "TEST-XX-9999-01A-01-DX1"', "7", "2"] + [
        "0.1378",
        "2",
        *list("123456"),
    ] * 2
    assert _parse_til(h, r)[2] == 0.1378
    r[-8] = "2"
    with pytest.raises(ValueError):
        _parse_til(h, r)
    assert _stage("Stage IIIA", None) == 3
    assert _stage("unknown", "Stage II") == 2
    assert np.isnan(_stage("unknown", None))


def test_splits_and_site_reservation_do_not_depend_on_order():
    f = frame()
    held = holdout_sites("toy", f.site)
    assert held == holdout_sites("toy", f.site.iloc[::-1]) and 0 < len(held) <= 6
    sites = folds(f, 5, 17, sites=True)
    assert all(len(set(sites[f.site == site])) == 1 for site in f.site.unique())
    assert np.array_equal(sites, folds(f.assign(event=1 - f.event), 5, 17, sites=True))
    split = folds(f, 5, 19)
    assert np.ptp(np.bincount(split)) <= 1
    assert set(split) == set(range(5))
    with pytest.raises(ValueError):
        folds(pd.concat([f, f]), 5, 35)


def test_half_open_ties_and_km():
    km = KM.fit(np.array([1.0, 1.0, 3.0, 4.0]), np.array([0, 1, 0, 1]))
    assert_allclose(km.left([0, 1, 2, 3, 4]), [1, 1, 2 / 3, 2 / 3, 1 / 3])
    f = frame(8)
    f.time = [0, 365, 365, 730, 1095, 1500, 1501, 1502]
    f.event = [1, 0, 1, 1, 1, 0, 0, 1]
    o = Censor(f).transform(f)
    assert_allclose(o.y[:5], [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    assert_allclose(o.w[1], [1, 0, 0])
    assert o.w[2, 1] == 1 and o.w[3, 2] == pytest.approx(6 / 5)
    assert_allclose(o.cumulative[2], [0, 1, 1])
    assert_allclose(o.cumulative_w[1], [1, 0, 0])
    with pytest.raises(SupportError):
        Censor(f.assign(time=4, event=0))


def test_independent_task5_matches_including_ties():
    root = Path(__file__).resolve().parents[1]
    if not root.is_dir():
        pytest.skip("Sibling historical package not bundled")
    sys.path.insert(0, str(root))
    from task5_surv.inputs import interval_targets

    data = frame(500)
    data.loc[:7, "time"] = [0, 365, 365, 730, 730, 730, 1095, 1095]
    model = Censor(data.iloc[:400])
    assert model.support.min() > 0.1
    y, w = interval_targets(
        data.time.to_numpy(),
        data.event.to_numpy(),
        EDGES,
        censor_time=data.time.to_numpy()[:400],
        censor_event=data.event.to_numpy()[:400],
    )
    ours = model.transform(data)
    assert_allclose(ours.y, y.numpy())
    assert_allclose(ours.w, w.numpy(), atol=1e-12, rtol=1e-12)


def test_ridge_against_independent_lbfgs():
    tr = frame()
    o = Censor(tr).transform(tr)
    design = Transform(tr, "additive", True).design(tr)
    coeff = ridge(design, o, 5.0)
    for j in range(3):

        def obj(v):
            t = design @ v
            nll = (o.w[:, j] * (np.logaddexp(0, t) - o.y[:, j] * t)).sum()
            loss = nll + np.logaddexp(0, v[0]) - 0.5 * v[0] + 2.5 * (v[1:] ** 2).sum()
            grad = (
                design.T @ (o.w[:, j] * (expit(t) - o.y[:, j]))
                + np.r_[expit(v[0]) - 0.5, 5 * v[1:]]
            )
            return loss, grad

        result = minimize(
            obj,
            np.zeros(design.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-9),
        )
        assert abs(obj(coeff[j])[0] - result.fun) < 1e-9


def test_delete_outcomes_and_batch_invariance():
    torch.set_num_threads(1)
    f = frame(135)
    g = Grid(f.iloc[:110], 17)
    te = f.iloc[110:]
    a, details, _ = run_fold(g, te.drop(columns=["time", "event"]), controls=False)
    b, other, _ = run_fold(g, te.iloc[:1].assign(time=-1, event=999), controls=False)
    for k in a:
        assert_allclose(a[k][:1], b[k], rtol=1e-12, atol=1e-12)
    assert details["enable"] == other["enable"]
    assert np.array_equal(
        a["gate"], a["always"] if details["enable"] else a["additive"]
    )
    with pytest.raises(ValueError):
        run_fold(g, f.iloc[:10], controls=False)


def test_frozen_preprocessing_and_oof_independence():
    tr = frame()
    grid = Grid(tr, 123)
    sub, val, _, _, _ = grid.parts[0]
    child = grid.child(0)
    assert len(sub.index.intersection(val.index)) == 0
    assert len(child.train.index.intersection(val.index)) == 0
    x = Transform(sub, "adjusted", True)
    before = x.design(val)
    modified = val.copy()
    modified.loc[modified.index[1:], "til"] = 1.0e8
    assert_allclose(x.design(modified)[:1], before[:1])


def test_resampling_all_intervals_using_ratio():
    f = frame(37)
    o = Censor(f).transform(f)
    a = np.full_like(o.y, 0.13)
    b = np.full_like(o.y, 0.18)
    d, se = paired(a, b, o)
    assert se >= 0 and d == pytest.approx(loss(a, o) - loss(b, o))
    pred = dict(additive=a, gate=b)
    for cluster in (True, False):
        seed = 721
        reps = bootstrap(f, o, pred, seed=seed, cluster=cluster, repetitions=60)
        groups, ids = np.unique(f.site if cluster else f.index, return_inverse=True)
        freq = np.random.default_rng(seed).multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=60
        )
        expected = []
        for sample in freq:
            w = sample[ids, None] * o.w
            expected.append(((nll(a, o.y) - nll(b, o.y)) * w).sum() / w.sum())
        assert_allclose(reps["gate"], expected, atol=1e-13)
        assert_allclose(reps["additive"], 0.0)


def test_tied_and_perfect_rank_metrics():
    f = frame(12).assign(event=1, time=np.arange(12) * 110.0 + 5)
    o = Censor(f).transform(f)
    tied = metrics(f, o, np.full_like(o.y, 0.1))
    assert tied["uno_c"] == 0.5 and tied["auc"] == [0.5, 0.5, 0.5]
    p = np.linspace(0.6, 0.001, len(f))[:, None] + np.zeros_like(o.y)
    perfect = metrics(f, o, p)
    assert perfect["uno_c"] == pytest.approx(1.0)
    assert_allclose(perfect["auc"], 1.0)


def test_gate_decision_cannot_automatically_open_holdout():
    rows = {
        f"seed_{s}": dict(
            primary=dict(
                complete=True,
                gain=dict(gate=dict(lo=0.01, gain=0.02)),
                positive_cancers=3,
                calibration_change=0.0,
            )
        )
        for s in SEEDS
    }
    assert decision(rows)["passes_development"]
    assert not decision(rows)["open_reserved"]
    rows["seed_17"]["primary"]["gain"]["gate"]["lo"] = 0
    assert not decision(rows)["passes_development"]
