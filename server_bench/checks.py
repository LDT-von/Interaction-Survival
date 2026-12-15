"""Server-side gates, using only generated data. No disk reads of patient inputs."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

from blca_patch.data import Cohort
from study.survival import Censor, folds
from .cox import RiskSets, standard
from .experiment import assemble, candidate_fold
from .report import summarize


def check_cox():
    frame = pd.DataFrame(dict(time=[1, 1, 1, 365, 730, 1095], event=[1, 1, 0, 1, 1, 1]))
    risk = RiskSets(frame)
    expected = -np.expm1(-np.array([[1 / 3, 1 / 3, 1 / 2]]))
    for shift in (0.0, 40.0, -40.0):
        np.testing.assert_allclose(risk.predict(np.full(6, shift), np.array([shift])),
                                   expected, rtol=1e-12)
    x = np.linspace(-1, 1, 6)
    _, grad = risk.value_grad(x)
    delta = np.eye(6) * 1e-5
    numerical = [(risk.value_grad(x + d)[0] - risk.value_grad(x - d)[0]) / 2e-5
                 for d in delta]
    np.testing.assert_allclose(grad, numerical, atol=1e-8, rtol=0)
    a, b = standard(np.array([[1, 2], [3, 2]]), np.array([[5, 500]]))
    np.testing.assert_allclose(b, [[3, 0]])
    np.testing.assert_allclose(a, [[-1, 0], [1, 0]])


def smoke(device):
    check_cox()
    rng = np.random.default_rng(923)
    n = 100
    c = Cohort.__new__(Cohort)
    c.x = rng.normal(size=(n, 6, 12)).astype("float32")
    c.mass = np.full((n, 6), 1 / 6, "float32")
    c.z = rng.normal(size=(n, 18))
    c.frame = pd.DataFrame(dict(
        time=np.tile([100, 200, 400, 620, 760, 920, 980, 1200, 1250, 1400], 10),
        event=np.tile([1, 0, 1, 0, 1, 1, 0, 1, 0, 0], 10),
        site=np.arange(n) % 7,
    ))
    data = SimpleNamespace(c=c, mapping=np.eye(18), views=c.tensors(), mean=c.x.mean(1),
                           clinical=rng.normal(size=(n, 3)))
    bags = torch.as_tensor(c.x, device=device)
    assignment = folds(c.frame, 5, 17)
    tr, te = np.flatnonzero(assignment != 0), np.flatnonzero(assignment == 0)
    first, record = candidate_fold(data, bags, tr, te, 1700, epochs=2)
    # With a fixed split all held outcomes can be replaced without changing predictions.
    c.frame.loc[te, ["time", "event"]] = [2, 0]
    second, _ = candidate_fold(data, bags, tr, te, 1700, epochs=2)
    if not {"B0_clinical", "B5_attn", "B6_gated", "B9_full", "B9_off"} <= set(first):
        raise AssertionError("Smoke test skipped a model")
    for name, value in first.items():
        if value.shape != (len(te), 3) or not np.all((value > 0) & (value < 1)):
            raise ArithmeticError("Malformed synthetic hazards for " + name)
        np.testing.assert_allclose(value, second[name], atol=1e-7, rtol=0)
    if not max(record["branch"]["full"]["alignment_grad"]) > 0:
        raise AssertionError("No alignment gradient")
    fake = {name: rng.uniform(0.1, 0.4, (n, 3)) for name in (*first, "shannon", "rbf")}
    obs = Censor(c.frame).transform(c.frame)
    rows = np.arange(n)
    item = (rows, obs, fake)
    try:
        assemble(n, [item, item])
    except ArithmeticError:
        pass
    else:
        raise AssertionError("Duplicate predictions accepted")
    o, pred = assemble(n, [item])
    result = summarize(c.frame, o, pred, assignment, 8)
    if not result["pairs"] > 0:
        raise AssertionError("No comparable synthetic pairs")
