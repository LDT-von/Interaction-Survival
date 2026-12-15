"""Regression, independence, fit, and failure-mode checks for the completion game."""

import math
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize
import torch
from task6_surv import CompletionGame, missing_interaction, split_pid

D = torch.double


def xor(r):
    p = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=D)
    r = torch.as_tensor(r, dtype=D)[..., None, None]
    return p * (1 - r), (1 - p) * (1 - r), torch.ones_like(p) * r


def test_one_world_equals_gap_and_is_not_a_sign_test():
    c = torch.tensor([[[43, 2], [27, 28]], [[2, 3], [3, 42]]])
    # The exact opposite direction for this particular nonuniform input law.
    mirror = torch.tensor([[[42, 3], [28, 27]], [[3, 2], [2, 43]]])
    counts = torch.stack([c, mirror])
    parts = split_pid(counts)
    for value in parts[:5]:
        assert value[0] == pytest.approx(value[1], abs=1e-13)
    assert parts.signed_root.prod() < 0
    n = counts.sum(-1)
    game = CompletionGame(counts[..., 1], counts[..., 0], torch.zeros_like(n))
    result = game.solve()
    torch.testing.assert_close(
        result.risk, counts[..., 1].double() / n, rtol=0, atol=1e-14
    )
    k = parts.interaction * math.log(2)
    assert ((result.lower_nats < k) & (result.upper_nats > k)).all()
    assert (game.lower(result.risk.flip(0)) < 0).all()


def test_every_completion_nonadditive_no_uniform_prediction():
    lo = torch.tensor([[0.55, 0.5], [0.5, 0.5]], dtype=D)
    hi = lo.clone()
    hi[0, 0] = 0.95
    counts = lo, 1 - hi, hi - lo
    game = CompletionGame(*counts)
    assert missing_interaction(*counts).lower_bits > 0
    assert game.upper(torch.ones(16) / 16) < -0.00828
    result = game.solve()
    assert result.upper_nats == pytest.approx(-0.01046258433, abs=1e-9)
    assert result.gap < 1e-8
    assert result.risk[0, 0] == pytest.approx(0.6901945, abs=1e-7)
    b = torch.full_like(lo, 0.5)
    torch.testing.assert_close(result.select(b), b)


def test_xor_the_two_thresholds_and_optimal_policy():
    counts = xor([0.0, 0.35, 0.366015, 0.366017, 0.4, 4 / 9, 1.0])
    game = CompletionGame(*counts)
    fit = game.solve()
    delta = missing_interaction(*counts).lower_bits * math.log(2.0)
    assert (fit.lower_nats <= delta + 1e-12).all()
    assert (fit.lower_nats[:3] > 0).all() and (fit.upper_nats[3:] < 0).all()
    assert delta[4] > 0.003 and (delta[5:] == 0).all()
    assert fit.gap.max() < 1e-8
    assert fit.lower_nats[1].item() == pytest.approx(0.00963652848, abs=2e-9)
    assert fit.lower_nats[4].item() == pytest.approx(-0.0233660215, abs=2e-9)
    assert fit.upper_nats[-1].item() == pytest.approx(-math.log(2))
    assert fit.risk[1, 0, 0] == pytest.approx(0.633028, abs=1e-6)
    b = torch.full_like(fit.risk, 0.4)
    torch.testing.assert_close(fit.select(b, margin=0.01)[1:], b[1:])
    torch.testing.assert_close(fit.select(b)[0:3], fit.risk[:3])
    torch.testing.assert_close(fit.lower_nats, game.lower(fit.risk))
    torch.testing.assert_close(fit.upper_nats, game.upper(fit.weights))
    torch.testing.assert_close(fit.weights.sum(-1), torch.ones(7, dtype=D))


def test_independent_primal_all_completions_and_gradient():
    # Independent unpenalized logistic fits at every vertex and interior points.
    rng = np.random.default_rng(81203)
    x = rng.uniform(1.0, 6.0, (3, 4))
    e, c, u = x
    t = x.sum()
    design = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=float)
    logits = np.array([-0.8, 0.2, -0.6, 1.4])
    game = CompletionGame(*(torch.tensor(y.reshape(2, 2)) for y in x))
    gains = []
    for k, bits in enumerate([*product([0, 1], repeat=4), *rng.random((20, 4))]):
        a, b = e + bits * u, c + (1 - np.array(bits)) * u

        def loss(f):
            return (a @ np.logaddexp(0, -f) + b @ np.logaddexp(0, f)) / t

        ref = minimize(lambda w: loss(design @ w), np.zeros(3), tol=1e-10)
        if k < 16:
            assert ref.fun == pytest.approx(game.oracle_nats[k].item(), abs=1e-9)
        gains.append(ref.fun - loss(logits))
    f = torch.tensor(logits.reshape(2, 2), requires_grad=True)
    assert min(gains) == pytest.approx(-game(f).item(), abs=2e-10)
    assert min(gains) == min(gains[:16])
    assert game.lower(f.sigmoid()) == pytest.approx(min(gains), abs=2e-10)
    assert torch.autograd.gradcheck(game, (f,))
    assert torch.isfinite(game(f.float())).all()


def test_permutation_batch_scale_and_state_dict():
    nums = torch.tensor(
        [[[4, 8], [6, 10]], [[7, 1], [4, 9]], [[2, 2], [1, 1]]], dtype=D
    )
    batch = torch.stack(
        [nums, nums.flip(1), nums.transpose(1, 2), nums[[1, 0, 2]], nums * 1e35], 1
    )
    game = CompletionGame(*batch)
    fit = game.solve()
    assert fit.gap.max() < 2e-8
    assert (fit.lower_nats - fit.lower_nats[0]).abs().max() < 2e-8
    ref = fit.risk[0]
    for risk, expected in zip(fit.risk, (ref, ref.flip(0), ref.T, 1 - ref, ref)):
        torch.testing.assert_close(risk, expected, atol=2e-6, rtol=0)
    other = CompletionGame(*(batch + 1.0))
    other.load_state_dict(game.state_dict())
    q = torch.zeros_like(fit.risk)
    torch.testing.assert_close(other(q), game(q))


def test_unsupported_or_deterministic_and_no_unknowns():
    x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    y = torch.tensor([[0.0, 3.0], [0.0, 0.0]])
    game = CompletionGame(x, y, torch.zeros_like(x))
    fit = game.solve()
    assert fit.risk[0, 0] == 0.5 and not fit.support[0, 0]
    assert abs(fit.lower_nats) < 1e-9 and fit.gap < 1e-9
    assert game.lower(1 - fit.risk).isneginf()
    f = torch.tensor([[-1000.0, -1000.0], [1000.0, 1000.0]], requires_grad=True)
    assert game(f) == 0
    game(f).backward()
    assert torch.isfinite(f.grad).all()


def test_confidence_game_contains_empirical_and_needs_integers():
    e, c, m = (torch.round(v * 1000) for v in xor(0.1))
    box = CompletionGame(e, c, m, alpha=0.05)
    emp = CompletionGame(e, c, m)
    assert (box.event_mass.amin(-3) <= emp.event_mass.amin(-3)).all()
    assert (box.control_mass.amin(-3) <= emp.control_mass.amin(-3)).all()
    assert 0 < box.solve().lower_nats < emp.solve().lower_nats
    with pytest.raises(ValueError):
        CompletionGame(e + 0.1, c, m, alpha=0.05)
    with pytest.raises(ValueError):
        CompletionGame(e, c, m, alpha=1.0)


def test_ill_scaled_and_incomplete_optimization_still_gives_both_witnesses():
    mass = torch.tensor(
        [
            [[5.7606e-5, 1.8010e-6], [0.034756, 0.013994]],
            [[676.24, 26.317], [1.3733e-6, 0.039237]],
            [[2.6002e5, 0.095071], [1.5024e4, 1024.7]],
        ],
        dtype=D,
    )
    game = CompletionGame(*mass)
    quick = game.solve(steps=1)
    exact = game.solve()
    assert quick.lower_nats <= exact.upper_nats
    assert quick.upper_nats >= exact.lower_nats
    assert exact.gap < 2e-8
    assert quick.gap > 0


def test_invalid_counts_predictions_and_options():
    e, c, m = xor(0.2)
    for x in (-e, e.clone().requires_grad_(), e[0], e * float("inf")):
        with pytest.raises(ValueError):
            CompletionGame(x, c, m)
    game = CompletionGame(e, c, m)
    for q in (e - 1, c + 1, m[0], m.long(), m * float("nan")):
        with pytest.raises(ValueError):
            game.lower(q)
    for w in (torch.ones(2), torch.zeros(16), -torch.ones(16), torch.ones(16)):
        with pytest.raises(ValueError):
            game.upper(w)
    with pytest.raises(ValueError):
        game.solve(steps=0)
    with pytest.raises(ValueError):
        game.solve(tolerance=float("nan"))
    with pytest.raises(ValueError):
        game.solve().select(c, margin=-1)
    with pytest.raises(TypeError):
        game.float()(e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_decision_cuda():
    x = xor([0.35, 0.4])
    cpu = CompletionGame(*x)
    gpu = CompletionGame(*[a.cuda() for a in x])
    f = torch.zeros(gpu.shape, device="cuda", requires_grad=True)
    gpu(f).sum().backward()
    assert torch.isfinite(f.grad).all() and f.grad.norm() > 0
    fit = gpu.solve()
    torch.testing.assert_close(fit.risk.cpu(), cpu.solve().risk, atol=1e-6, rtol=0)
    assert fit.gap.max() < 2e-8
    fixed = gpu.fit_margin(torch.full_like(fit.risk, 0.5))
    assert fixed.enabled.all() and fixed.risk.is_cuda


def test_fixed_margin_can_win_without_winning_oracle_game():
    game = CompletionGame(*xor([0.35, 0.4, 0.45]))
    b = torch.full(game.shape, 0.5, dtype=D)
    f = game.fit_margin(b)
    assert f.enabled.tolist() == [True, True, False]
    assert game.solve().upper_nats[1] < 0 < f.proposal_gain[1]
    assert f.deployed_gain[1] == pytest.approx(0.00320342210154578, abs=1e-12)
    assert f.risk[:, 0, 0].tolist() == pytest.approx([0.585, 0.54, 0.5])
    assert torch.equal(game.fixed_gain(b, f.risk), f.deployed_gain)
    x = torch.tensor([[0, 1, 0], [0, 0, 0], [1, 0, 1]])
    z = torch.tensor([[1, 1, 1], [0, 0, 1], [0, 1, 1]])
    assert torch.equal(f.predict(x, z)[0], f.predict(x[:1], z[:1])[0])
    assert f.predict(x, z)[0].tolist() == pytest.approx([0.415, 0.54, 0.5])
    assert not game.fit_margin(b, margin=0.05).enabled.any()
    assert game.fit_margin(b, cap=0.02).risk[0, 0, 0] == pytest.approx(0.51)
    with pytest.raises(ValueError):
        f.predict(x + 1, z)
    with pytest.raises(ValueError):
        f.predict(x[:1], z)


def test_fixed_margin_misspecified_additive_truth_and_direction_guard():
    p = torch.tensor([[-0.5, 1.5], [1.0, 3.0]], dtype=D).sigmoid()
    game = CompletionGame(p, 1 - p, torch.zeros_like(p))
    b = torch.full_like(p, 0.5)
    f = game.fit_margin(b)
    assert f.proposal_gain > 1e-4 and f.flux < 0
    assert not f.aligned and not f.enabled and torch.equal(f.risk, b)
    assert game.fit_margin(b, require_direction=False).enabled
    assert game.solve().upper_nats < 1e-9
    assert f.predict(torch.tensor([True]), torch.tensor([False])).item() == 0.5


def test_fixed_margin_independent_vertex_scan_and_reversals():
    gen = torch.Generator().manual_seed(888)
    data = torch.rand((3, 33, 2, 2), dtype=D, generator=gen) + 0.05
    data[2] *= 0.15
    b = torch.rand((33, 2, 2), dtype=D, generator=gen) * 0.8 + 0.1
    game = CompletionGame(*data)
    f = game.fit_margin(b, require_direction=False)
    e, c, u = data
    m = (e + c + u) / data.sum((0, 2, 3))[:, None, None]
    shift = (f.proposal - b) * m
    assert max(shift.sum(-1).abs().max(), shift.sum(-2).abs().max()) < 1e-14
    # Check maxima against an independent dense grid, with all missing
    # labels assigned according to the predicted direction of improvement.
    s = b.new_tensor([[1.0, -1.0], [-1.0, 1.0]])
    pos = torch.where(s > 0, 1 - b, b) * m
    neg = torch.where(s > 0, b, 1 - b) * m
    grid = torch.linspace(-0.95, 0.95, 1001, dtype=D)
    offset = grid[:, None] * torch.where(
        grid[:, None] >= 0, pos.amin((-1, -2)), neg.amin((-1, -2))
    )
    h = b + s * offset[:, :, None, None] / m
    a = torch.log(h / b)
    d = torch.log((1 - h) / (1 - b))
    gain = (e * a + c * d + u * torch.minimum(a, d)).sum((-2, -1)) / data.sum((0, 2, 3))
    diff = f.proposal_gain - gain.amax(0)
    assert diff.min() > -1e-12 and diff.max() < 5e-6
    rev = CompletionGame(c, e, u).fit_margin(1 - b, require_direction=False)
    torch.testing.assert_close(rev.proposal, 1 - f.proposal, rtol=0, atol=1e-12)
    torch.testing.assert_close(rev.flux, -f.flux, rtol=0, atol=1e-13)


def test_fixed_gain_gradients_invalid_and_no_support():
    nums = xor(0.35)
    game = CompletionGame(*nums)
    b = torch.full((2, 2), 0.5, dtype=D)
    h = torch.tensor([[0.57, 0.42], [0.42, 0.6]], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(lambda r: game.fixed_gain(b, r), (h,))
    for kw in (dict(cap=1.0), dict(margin=-1.0), dict(require_direction=1)):
        with pytest.raises(ValueError):
            game.fit_margin(b, **kw)
    with pytest.raises(ValueError):
        game.fixed_gain(b, 2 * b)
    with pytest.raises(ValueError):
        game.fit_margin(2 * b)
    for n in nums:
        n[0, 0] = 0
    f = CompletionGame(*nums).fit_margin(b)
    assert f.flux == 0 and not f.enabled and torch.equal(f.risk, b)
