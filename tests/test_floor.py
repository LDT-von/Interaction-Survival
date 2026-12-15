"""Interactions that cannot be eliminated by assigning unknown binary outcomes."""

import itertools
import math

import pytest
import torch

from task6_surv import interaction_floor, interval_additive_loss, missing_interaction


D = torch.float64


def test_no_events_identified_constant_and_exact_xor():
    w = torch.ones(2, 2, dtype=D)
    p = torch.eye(2, dtype=D)
    full = interaction_floor(w, p, p)
    assert full.lower_bits == full.upper_bits == 1.0
    assert torch.equal(full.additive, 0.5 * w)
    assert torch.allclose(full.flow, (0.5 - p) / 4)
    erased = interaction_floor(w, w * 0, w)
    assert erased.upper_bits == 0 and not erased.flow.any()
    for q in (w * 0, w, w * 0.25):
        assert interaction_floor(w, q, q).upper_bits < 1e-10


def test_binary_analytic_solution():
    gen = torch.Generator().manual_seed(805)
    e, c, u = torch.rand((3, 32, 2, 2), dtype=D, generator=gen)
    w = e + c + u
    analytic = missing_interaction(e, c, u).lower_bits
    for i in range(len(e)):
        ref = interaction_floor(w[i], e[i] / w[i], (e[i] + u[i]) / w[i])
        assert abs(ref.lower_bits - analytic[i].item()) < 1e-8
        assert ref.gap < 1e-8 and ref.margin_error < 1e-12


def test_uniform_flow_for_every_vertex_including_no_complete_rectangle():
    w = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 0.0, 3.0]], dtype=D)
    lo = 0.05 + 0.8 * torch.eye(3, dtype=D)
    hi = lo + 0.1
    fit = interaction_floor(w, lo, hi)
    assert fit.lower_bits > 0.0 and fit.capacity_error <= 1e-14
    assert fit.flow.sum(0).abs().max() < 1e-12
    assert fit.flow.sum(1).abs().max() < 1e-12
    mask = w > 0
    assert (fit.flow[~mask] == 0).all()
    weights = w[mask] / w.sum()
    choices = torch.tensor(list(itertools.product((0, 1), repeat=6)), dtype=torch.bool)
    p = torch.where(choices, lo[mask], hi[mask])
    moved = p + fit.flow[mask] / weights
    assert moved.min() >= 0 and moved.max() <= 1

    def h(y):
        return -(y * y.log2() + (1 - y) * torch.log2(1 - y))

    gains = (h(moved) - h(p)) @ weights
    assert math.isclose(float(gains.min()), fit.lower_bits, abs_tol=1e-10)


def test_convex_loss_batch_gradient_and_unobserved_cells():
    w = torch.tensor(
        [[[2.0, 1.0, 0.0], [1.0, 1.0, 3.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]],
        dtype=D,
    )
    lo = torch.full_like(w, 0.2)
    hi = lo + 0.1
    hi[0, 0, 0] = 1.0
    lo[1, 0, 1] = 0.0
    row = torch.tensor([[0.04, 0.12], [-0.1, 0.8]], dtype=D, requires_grad=True)
    col = torch.tensor(
        [[0.1, 0.4, -0.5], [0.01, -0.2, 0.03]], dtype=D, requires_grad=True
    )

    def func(r, z):
        return interval_additive_loss(r, z, w, lo, hi)

    assert torch.autograd.gradcheck(func, (row, col))
    value = func(row, col)
    dx, dz = torch.autograd.grad(value.sum(), (row, col))
    q = (row[:, :, None] + col[:, None, :]).sigmoid()
    deriv = (
        w
        * (q - torch.minimum(torch.maximum(q, lo), hi))
        / w.sum((-2, -1), keepdim=True)
        / math.log(2)
    )
    assert torch.allclose(dx, deriv.sum(-1))
    assert torch.allclose(dz, deriv.sum(-2))
    for i, bits in enumerate(value):
        assert (
            float(bits.detach())
            >= interaction_floor(w[i], lo[i], hi[i]).lower_bits - 1e-12
        )


def test_unknown_edge_behavior_tree_and_bad_shapes():
    m = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 4.0]], dtype=D)
    p = torch.tensor([[1.0, 0.0, 0.3], [0.9, 0.4, 1.0]], dtype=D)
    assert interaction_floor(m, p, p).upper_bits < 1e-8
    for args in (
        (-m, p, p),
        (m, p + 0.5, p),
        (m, p, p[:1]),
        (m, p, p * float("nan")),
        (m * 0, p, p),
        (m, p, p.clone().requires_grad_()),
    ):
        with pytest.raises(ValueError):
            interaction_floor(*args)
    with pytest.raises(ValueError):
        interval_additive_loss(m, m, m, p, p)
