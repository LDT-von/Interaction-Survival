from itertools import product
from math import comb, exp, log

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar
from torch.autograd import gradcheck

from task6_surv import (
    conditional_evidence,
    conditional_loss,
    fit_conditional,
    FiniteAtomHead,
)

D = torch.float64
T = torch.as_tensor


def brute(a, b, theta):
    # No torch support calculation. Enumerate integer shifts of a completed table.
    weights = []
    s = np.array([1, -1, -1, 1])
    for t in range(-int(max(a + b)), int(max(a + b)) + 1):
        x = a + t * s
        if (x < 0).any() or (x > a + b).any():
            continue
        w = float(
            np.prod([comb(int(n), int(k)) for n, k in zip(a + b, x)], dtype=object)
        )
        weights.append((t, w))
    z = sum(w for t, w in weights)
    return (
        log(z / sum(w * exp(theta * t) for t, w in weights)),
        sum(w for t, w in weights if t >= 0) / z,
        sum(w for t, w in weights if t <= 0) / z,
    )


def test_least_favourable_tables_exhaustively():
    a = np.array([5, 2, 0, 7])
    b = np.array([3, 4, 6, 1])
    m = np.array([3, 1, 3, 2])
    parents = list(product(*(range(v + 1) for v in m)))
    for theta in (-2.0, 0.0, 0.35, 1.2):
        actual = [brute(a + k, b + m - k, theta) for k in parents]
        e, c, u = [T(t).reshape(1, 2, 2) for t in (a, b, m)]
        evidence = conditional_evidence(e, c, u, theta=T([theta]).double())
        expected = np.min([r[0] for r in actual])
        assert float(evidence.log_e) == pytest.approx(expected, abs=2e-7)
        assert float(evidence.p_positive) == pytest.approx(max(r[1] for r in actual))
        assert float(evidence.p_negative) == pytest.approx(max(r[2] for r in actual))


def test_fit_and_derivative_of_conditional_training():
    e = T([[[42, 1], [2, 37]], [[2, 23], [33, 1]], [[8, 8], [8, 8]]])
    c = T([[[5, 41], [38, 4]], [[35, 7], [8, 28]], [[8, 8], [8, 8]]])
    m = e * 0 + 1
    theta = fit_conditional(e, c, m)
    assert theta[0] > 0 and theta[1] < 0 and theta[2] == 0
    theta.requires_grad_()
    obj = conditional_loss(theta, e, c, m)
    obj.sum().backward()
    assert theta.grad.abs().max() < 1e-9
    assert gradcheck(
        lambda t: conditional_loss(t, e, c, m),
        (theta.detach().add(0.05).requires_grad_(),),
    )
    for i in range(3):

        def risk(t):
            return conditional_loss(T(t).double(), e[i], c[i], m[i]).item()

        ans = minimize_scalar(risk, bounds=(-20, 20), method="bounded")
        assert ans.x == pytest.approx(float(theta[i].detach()), abs=2.0e-3)
    net = FiniteAtomHead.from_counts(torch.stack((c, e), -1))
    before = net.table()
    net.set_log_odds_ratio(theta.detach())
    after = net.table()
    odds = torch.logit(after.hazards)
    realized = odds[:, 0, 0] + odds[:, 1, 1] - odds[:, 0, 1] - odds[:, 1, 0]
    torch.testing.assert_close(realized, theta)
    for j in (1, 2):
        torch.testing.assert_close(
            (net.mass * after.hazards).sum(j), (net.mass * before.additive).sum(j)
        )
    assert torch.equal(after.hazards[2], after.additive[2])


def test_flat_support_and_data_contracts():
    e = torch.zeros((1, 2, 2))
    c = e + 4
    m = e * 0
    assert fit_conditional(e, c, m).item() == 0
    a = conditional_evidence(e, c, m)
    assert a.p_two_sided.item() == 1 and not a.reject and abs(float(a.log_e)) < 1e-10
    with pytest.raises(ValueError):
        conditional_evidence(e, c, m + 0.2)
    with pytest.raises(ValueError):
        conditional_evidence(e, c, m, theta=T([1.0, 2.0]))
    with pytest.raises(ValueError):
        fit_conditional(e, c, m, precision=0)
    with pytest.raises(ValueError):
        conditional_evidence(e * 0, c * 0, m)
    with pytest.raises(ValueError):
        conditional_evidence(
            e.repeat(2, 1, 1),
            c.repeat(2, 1, 1),
            T([[[1, 0], [1, 0]], [[0, 0], [0, 0]]]),
        )


def test_gradient_at_conditional_kink():
    e = torch.eye(2) * 18
    c = 20 - e
    x = torch.zeros((), dtype=D, requires_grad=True)
    g = torch.autograd.grad(conditional_loss(x, e, c, e * 0 + 10), x)[0]
    assert g < 0
    g = torch.autograd.grad(conditional_loss(x, e, c, e * 0 + 20), x)[0]
    assert g == 0
