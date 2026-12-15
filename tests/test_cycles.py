"""Population thresholds, a six-cycle, primal feasibility and independent LP checks."""

import math
import pytest
import torch
from scipy.optimize import minimize_scalar

from task6_surv import SupportAtomHead, cycle_threshold, fit_cycle_policy


D = torch.float64


def test_all_rectangles_miss_one_six_cycle():
    eye = torch.eye(3, dtype=D)
    b = eye * 0 + 0.5
    lo = eye * 0.6 + eye.roll(1, 1) * 0.4
    hi = lo + eye.roll(-1, 1)
    w = torch.ones_like(b)
    for x in range(3):
        for z in range(3):
            mask = w.clone()
            mask[x] = mask[:, z] = 0
            result = fit_cycle_policy(mask, b, lo, hi)
            assert result.upper < 1e-12 and torch.equal(result.hazards, b)
    actual = fit_cycle_policy(w, b, lo, hi)
    expected = 2 / 3 * (0.6 * math.log(1.2) + 0.4 * math.log(0.8))
    assert actual.witness.abs().sum() == 6 and actual.derivative > 2.39
    assert abs(actual.lower - expected) < 1e-10 and actual.gap < 1e-10
    assert torch.allclose(actual.hazards, b + 0.1 * actual.witness, atol=1e-10)


def test_threshold_sharp_for_xor_and_acyclic_support():
    b = torch.full((2, 2), 0.5, dtype=D)
    p = b + 0.4 * (2 * torch.eye(2, dtype=D) - 1)
    m = torch.tensor([[0.1, 0.4], [0.2, 0.3]], dtype=D)
    critical = cycle_threshold(m, b, p)
    assert abs(critical.fraction - 4 / 9) < 1e-12
    assert abs(critical.attained - 4 / 9) < 1e-12 and critical.max_violation < 1e-12
    for f in (0.4, 4 / 9, 0.5):
        out = fit_cycle_policy(m, b, (1 - f) * p, (1 - f) * p + f)
        assert (out.lower > 1e-12) == (f < 4 / 9)
        assert out.gap < 1e-10
        assert out.margin_error < 1e-12
    m[0, 0] = 0
    assert cycle_threshold(m, b, p).fraction == 0
    assert torch.equal(fit_cycle_policy(m, b, p, p).hazards, b)


def test_uneven_2x2_matches_direct_scalar_optimization():
    rng = torch.Generator().manual_seed(547)
    s = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=D)
    for _ in range(20):
        m, b, lo = torch.rand((3, 2, 2), generator=rng, dtype=D) * 0.8 + 0.1
        hi = lo + 0.05
        m = m / m.sum()
        fit = fit_cycle_policy(m, b, lo, hi, cap=0.75)
        left = -0.75 * torch.where(s > 0, m * b, m * (1 - b)).min().item()
        right = 0.75 * torch.where(s > 0, m * (1 - b), m * b).min().item()

        def objective(t):
            h = b + t * s / m
            y = torch.where(h > b, lo, hi)
            return -float(
                (m * (y * (h / b).log() + (1 - y) * ((1 - h) / (1 - b)).log())).sum()
            )

        answer = minimize_scalar(
            objective, bounds=(left, right), method="bounded", options={"xatol": 1e-14}
        )
        exact = -min(0.0, answer.fun, objective(left), objective(right))
        assert abs(exact - fit.lower) < 1e-8
        assert fit.gap < 1e-8


def test_attach_preserves_four_bits_and_rejects_unbalanced():
    counts = torch.tensor([[[[1, 8], [10, 1], [3, 2]], [[12, 2], [3, 10], [2, 3]]]])
    net = SupportAtomHead.from_counts(counts).requires_grad_(False)
    g = net.table()
    b = g.additive.reshape(2, 3)
    p = g.hazards.reshape(2, 3)
    out = fit_cycle_policy(counts[0].sum(-1), b, p * 0.8, p * 0.8 + 0.2)
    net.set_hazards_(out.hazards.flatten()[None])
    assert torch.equal(net.table().bits[:, :4], g.bits[:, :4])
    assert torch.allclose(
        net.table().hazards, out.hazards.reshape(1, 6), rtol=0, atol=1e-12
    )
    assert out.lower > 0
    broken = net.table().hazards.clone()
    broken[:, 0] *= 0.5
    with pytest.raises(ValueError, match="reference margins"):
        net.set_hazards_(broken)
    assert torch.allclose(
        net.table().hazards, out.hazards.reshape(1, 6), rtol=0, atol=1e-12
    )


def test_fixed_table_validation():
    b = torch.full((2, 3), 0.5, dtype=D)
    for args in (
        (b, b, b, b - 0.1),
        (b, b, b, 2 + b),
        (b, b * 0, b, b),
        (b * 0, b, b, b),
        (b, b, b, torch.ones(2, 2)),
        (b, b, b, b.clone().requires_grad_()),
    ):
        with pytest.raises(ValueError):
            fit_cycle_policy(*args)
    with pytest.raises(ValueError):
        fit_cycle_policy(b, b, b, b, cap=1)
