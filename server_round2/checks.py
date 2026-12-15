"""Run on the server before any access to BLCA data."""

from types import SimpleNamespace
import numpy as np
import pandas as pd

from server_bench.checks import check_cox
from server_bench.experiment import assemble
from study.survival import Censor, folds
from .backbones import PairLoss
from .models import fit_fold
from .residual import predict
from .scores import score


def planted():
    # Four equally populated cells. In each period the marginals are both 1/2.
    x = np.repeat([-1.0, -1.0, 1.0, 1.0], 20)
    z = np.repeat([-1.0, 1.0, -1.0, 1.0], 20)
    states = np.column_stack((x, z))
    base = np.full((len(x), 3), 0.5)
    for mechanism in ("positive", "negative", "rna", "null"):
        p = dict(positive=0.5 + 0.3 * x * z, negative=0.5 - 0.3 * x * z,
                 rna=0.5 + 0.3 * z, null=np.full(len(x), 0.5))[mechanism]
        y = (np.arange(len(x)) % 20 < np.rint(20 * p)).astype(float)
        obs = SimpleNamespace(y=np.repeat(y[:, None], 3, axis=1), w=np.ones_like(base))
        held = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
        out, info = predict(states, held, base, base[:4], obs)
        if mechanism in ("positive", "negative"):
            sign = 1 if mechanism == "positive" else -1
            contrast = sign * np.array([1, -1, -1, 1])
            if info["gamma"] * sign <= 0 or not np.all((out["R_full"][:, 0] - .5) * contrast > 0):
                raise AssertionError("Failed signed interaction check")
            np.testing.assert_allclose(out["R_add"], .5, atol=1e-8)
        elif abs(info["gamma"]) > 1e-8:
            raise AssertionError("Spurious interaction on a balanced control")
        if mechanism == "rna" and info["rna_full"] <= 0:
            raise AssertionError("Missing RNA main effect")
        if mechanism == "null":
            np.testing.assert_array_equal(out["R_full"], base[:4])


def smoke():
    check_cox()
    planted()
    rng = np.random.default_rng(628)
    n = 100
    frame = pd.DataFrame(dict(
        time=np.tile([100, 200, 400, 620, 760, 920, 980, 1200, 1250, 1400], 10),
        event=np.tile([1, 0, 1, 0, 1, 1, 0, 1, 0, 0], 10),
        site=np.arange(n) % 7,
    ))
    obs = Censor(frame).transform(frame)
    loss = PairLoss(frame, obs)
    s = rng.normal(size=n)
    d = rng.normal(size=n)
    ref = (loss.value_grad(s + 1e-5 * d)[0] - loss.value_grad(s - 1e-5 * d)[0]) / 2e-5
    np.testing.assert_allclose(loss.value_grad(s)[1] @ d, ref, atol=1e-8, rtol=0)
    labels = folds(frame, 5, 17)
    tr, te = np.flatnonzero(labels != 0), np.flatnonzero(labels == 0)
    matrices = [rng.normal(size=(n, p)) for p in (25, 32, 25)]
    many, _, _ = fit_fold(*matrices, frame.iloc[tr], te, 1700)
    altered = frame.copy()
    altered.loc[te, ["time", "event"]] = [2, 0]
    for raw in matrices:
        raw[te[1:]] = 1e3
    one, _, _ = fit_fold(*matrices, altered.iloc[tr], te[:1], 1700)
    for key, p in many.items():
        np.testing.assert_allclose(one[key], p[:1], rtol=0, atol=1e-6)
    fake = {name: rng.uniform(.1, .4, (n, 3)) for name in many}
    row = (np.arange(n), obs, fake)
    values, pred = assemble(n, [row])
    score(frame, values, pred, labels, 8)
