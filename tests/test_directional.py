import pytest
import torch
import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.special import betaincinv

from task6_surv import DirectionalPolicy, CompletionGame
from task6_surv.directional import _lower

D = torch.float64
S = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=D)


def counts():
    a = torch.tensor([[75.0, 8.0], [8.0, 75.0]], dtype=D)
    return a, 83 - a, torch.full_like(a, 45.0)


def test_one_success_uses_the_heterogeneous_limit():
    k = torch.arange(0, 11, dtype=D)
    n = torch.tensor(10.0, dtype=D)
    res = _lower(k, n, 0.0125, heterogeneous=True)
    assert (res.diff() >= 0).all()
    assert res[0] == 0
    assert res[1] == pytest.approx(0.0125 / 10, abs=1e-14)
    assert res[1] < betaincinv(1, 10, 0.0125)
    np.testing.assert_allclose(
        res[2:].numpy(), betaincinv(k[2:].numpy(), 11 - k[2:].numpy(), 0.0125)
    )


def test_balanced_certificate_analytic_and_gate():
    e, c, u = counts()
    base = torch.full_like(e, 0.5)
    model = DirectionalPolicy(e, c, u)
    fit = model.fit(base)
    expected = betaincinv(300, 213, 0.0125)
    assert (
        fit.enabled and not CompletionGame(e, c, u, alpha=0.05).fit_margin(base).enabled
    )
    assert fit.lower_nats == pytest.approx(
        expected * np.log(2 * expected) + (1 - expected) * np.log(2 * (1 - expected)),
        abs=2e-11,
    )
    assert fit.risk[0, 0] == pytest.approx(expected, abs=1e-11)
    assert fit.flux == pytest.approx((expected - 0.5) / 4)
    assert fit.p_value[0] < 0.025 < fit.p_value[1]
    guarded = model.fit(base, margin=0.01)
    assert not guarded.enabled and guarded.flux == 0 and guarded.lower_nats == 0
    assert torch.equal(guarded.risk, base)
    x = torch.tensor([0, 0, 1, 1])
    z = torch.tensor([0, 1, 0, 1])
    assert torch.equal(fit.predict(x, z), fit.risk.flatten())
    assert torch.equal(fit.predict(x[:1], z[:1]), fit.predict(x, z)[:1])
    calibrated = model.decide(base, fit.fractions)
    torch.testing.assert_close(calibrated.risk, fit.risk)


def test_heterogeneous_design_independent_linear_program_and_maximum():
    n = np.array([96, 152, 77, 180])
    e = np.array([68, 10, 5, 134])
    c = np.array([15, 114, 56, 29])
    b = np.array([0.31, 0.28, 0.38, 0.35])
    m = n / n.sum()
    s = S.flatten().numpy()

    def t(a):
        return torch.tensor(a.reshape(2, 2), dtype=D)

    policy = DirectionalPolicy(t(e), t(c), t(n - e - c))
    fit = policy.fit(t(b))
    assert fit.enabled
    for i, sign in enumerate((s, -s)):
        k = np.where(sign > 0, e, c)
        lower = m * betaincinv(k, n - k + 1, 0.05 / 16)
        common = betaincinv(k.sum(), n.sum() - k.sum() + 1, 0.05 / 4)
        beta = np.where(sign > 0, b, 1 - b)
        radius = np.min(m * (1 - beta))

        def target(f):
            h = beta + f * radius / m
            log = np.log((1 - h) / (1 - beta))
            # Normalize the objective near zero movement. Otherwise HiGHS
            # may consider all cost differences below its dual tolerance.
            costs = np.log(h / beta) - log
            scale = max(1.0e-14, np.abs(costs).max())
            res = linprog(
                costs / scale,
                A_ub=-np.ones((1, 4)),
                b_ub=[-common],
                bounds=list(zip(lower, m)),
                method="highs",
                options=dict(
                    primal_feasibility_tolerance=1.0e-10,
                    dual_feasibility_tolerance=1.0e-10,
                ),
            )
            assert res.success
            return -float(costs @ res.x + m @ log)

        for fraction in (0.0, 0.052, 0.18, 0.43, 0.83):
            inp = torch.full((2,), fraction, dtype=D)
            assert policy(t(b), inp)[i] == pytest.approx(-target(fraction), abs=2e-10)
        opt = minimize_scalar(
            target, method="bounded", bounds=(0.0, 0.95), options=dict(xatol=1e-12)
        )
        best = max(-opt.fun, -target(0.0), -target(0.95))
        assert fit.by_direction[i] == pytest.approx(best, abs=1e-9)
    movement = (fit.risk - t(b)) * t(m)
    assert max(movement.sum(-1).abs().max(), movement.sum(-2).abs().max()) < 1e-14


def test_batch_nograd_state_orientation_and_empty_support():
    e, c, u = counts()
    a = torch.stack([e, c, e, torch.zeros_like(e)])
    b = torch.stack([c, e, e, torch.zeros_like(c)])
    unk = torch.stack([u, u, u, u])
    a[2, 0, 1] = b[2, 0, 1] = unk[2, 0, 1] = 0
    base = torch.full_like(a, 0.5)
    pol = DirectionalPolicy(a, b, unk)
    fit = pol.fit(base)
    assert fit.enabled.tolist() == [True, True, False, False]
    torch.testing.assert_close(fit.risk[1], 1 - fit.risk[0])
    torch.testing.assert_close(fit.risk[2:], base[2:])
    assert torch.equal(fit.risk[0], DirectionalPolicy(e, c, u).fit(base[0]).risk)
    q = DirectionalPolicy(b, a, unk, alpha=0.08)
    q.load_state_dict(pol.state_dict())
    torch.testing.assert_close(q.fit(base).lower_nats, fit.lower_nats)
    assert not fit.risk.requires_grad


def test_differentiable_amplitude_and_baseline():
    policy = DirectionalPolicy(*counts())
    b = torch.tensor([[0.49, 0.35], [0.63, 0.52]], dtype=D, requires_grad=True)
    f = torch.tensor([0.10, 0.23], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(policy, (b, f), atol=1e-6)
    loss = -policy(b, f)[0]
    loss.backward()
    assert (b.grad.abs().sum() > 0) and f.grad[0].abs() > 0
    learned = torch.nn.Parameter(torch.tensor(-1.0, dtype=D))
    opt = torch.optim.Adam([learned], lr=0.1)
    base = torch.full_like(b, 0.5)
    for _ in range(300):
        fractions = torch.stack([learned.sigmoid(), learned * 0])
        opt.zero_grad()
        (-policy(base, fractions)[0]).backward()
        opt.step()
    actual = policy.decide(base, torch.stack([learned.sigmoid(), learned * 0]))
    assert actual.enabled
    assert actual.lower_nats == pytest.approx(
        policy.fit(base).lower_nats.item(), abs=1e-9
    )


def test_strict_additive_truth_no_direction_even_if_calibration_gain_exists():
    # Exact integer data with logit-additive odds 1,4,4,16.
    e = torch.tensor([[8500.0, 13600.0], [13600.0, 16000.0]], dtype=D)
    policy = DirectionalPolicy(e, 17000.0 - e, torch.zeros_like(e))
    fit = policy.fit(torch.full_like(e, 0.5))
    assert fit.by_direction.max() > 0 and not fit.enabled
    assert (fit.p_value > 0.025).all()


def test_invalid_counts_or_external_fraction():
    e, c, u = counts()
    pol = DirectionalPolicy(e, c, u)
    b = torch.full_like(e, 0.5)
    for invalid in (e + 0.5, e.clone().requires_grad_(), -e):
        with pytest.raises(ValueError):
            DirectionalPolicy(invalid, c, u)
    with pytest.raises(ValueError):
        DirectionalPolicy(e, c, u, alpha=float("nan"))
    with pytest.raises(ValueError):
        pol.fit(b, cap=1.0)
    with pytest.raises(ValueError):
        pol.fit(b, margin=-1.0)
    for h in (b * 0, b * 2, b[0], b.long()):
        with pytest.raises(ValueError):
            pol.fit(h)
    for r in (
        torch.ones(2),
        -torch.ones(2),
        torch.zeros(3),
        torch.full((2,), float("nan")),
    ):
        with pytest.raises(ValueError):
            pol.decide(b, r)
    with pytest.raises(TypeError):
        pol.float().fit(b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_double_cpu_and_backprop():
    e, c, u = counts()
    b = torch.full_like(e, 0.5)
    cpu = DirectionalPolicy(e, c, u)
    gpu = DirectionalPolicy(e.cuda(), c.cuda(), u.cuda())
    first = gpu.fit(b.cuda())
    torch.testing.assert_close(first.risk.cpu(), cpu.fit(b).risk)
    f = torch.tensor([0.2, 0.3], device="cuda", requires_grad=True)
    (-gpu(b.cuda(), f)).sum().backward()
    assert torch.isfinite(f.grad).all() and f.grad.norm() > 0
    projected = gpu.project(b.cuda(), (b + 0.4 * S).cuda())
    torch.testing.assert_close(projected.risk.cpu(), cpu.project(b, b + 0.4 * S).risk)


def test_protected_projection_and_reversed_candidate():
    e, c, u = counts()
    p = DirectionalPolicy(e, c, u)
    b = torch.full_like(e, 0.5)
    conservative = p.fit(b)
    moved = p.project(b, b + 0.4 * S)
    assert moved.enabled and moved.flux > conservative.flux
    assert moved.lower_nats == pytest.approx(
        0.25 * conservative.lower_nats.item(), abs=1e-12
    )
    exact = p.project(b, b + 0.04 * S)
    torch.testing.assert_close(exact.risk, b + 0.04 * S, atol=1e-14, rtol=0)
    for proposal in (b, b - 0.4 * S, b + 0.001 * S):
        result = p.project(b, proposal)
        assert not result.enabled and result.lower_nats == 0 and result.flux == 0
        assert torch.equal(result.risk, b)
    f = p.project(b, b + 0.4 * S, margin=0.001, retain=0.5)
    assert f.lower_nats == pytest.approx(
        0.001 + 0.5 * (conservative.lower_nats.item() - 0.001), abs=1e-12
    )
    assert p.project(b, b + 0.4 * S, retain=1.0).lower_nats == pytest.approx(
        conservative.lower_nats.item(), abs=1e-12
    )
    assert not p.project(b, b + 0.4 * S, margin=0.2).enabled
    with pytest.raises(ValueError):
        p.project(b, b, retain=0.0)
    with pytest.raises(ValueError):
        p.project(b, b * 3)


def test_heterogeneous_candidate_closest_feasible_and_moments():
    a = torch.tensor([[154, 8], [14, 131]], dtype=D)
    b = torch.tensor([[0.32, 0.44], [0.36, 0.48]], dtype=D)
    c = torch.tensor([[12, 125], [113, 19]], dtype=D)
    p = DirectionalPolicy(a, c, torch.full_like(a, 12))
    target = torch.tensor([[0.85, 0.4], [0.05, 0.89]], dtype=D)
    fit = p.project(b, target)
    assert fit.enabled and fit.flux > 0
    candidate = (fit.risk - b) * p.mass.view(2, 2)
    assert max(candidate.sum(0).abs().max(), candidate.sum(1).abs().max()) < 1e-14
    assert fit.lower_nats >= 0.25 * p.fit(b).lower_nats - 1e-12
    # A dense one-dimensional search, independent of the KL projection solver.
    n = 1001
    pp = DirectionalPolicy(*[k.expand(n, 2, 2) for k in (a, c, torch.full_like(a, 12))])
    f = torch.zeros(n, 2, dtype=D)
    f[:, 0] = torch.linspace(0.0, 0.95, n, dtype=D)
    allowed = pp(b.expand(n, 2, 2), f)[:, 0] >= 0.25 * p.fit(b).lower_nats
    s = (torch.where(S > 0, 1.0 - b, b) * p.mass.reshape(2, 2)).min()
    h = b + S * f[:, 0, None, None] * s / p.mass.reshape(2, 2)

    def score(q):
        return (
            p.mass.reshape(2, 2) * (target * q.log() + (1 - target) * torch.log1p(-q))
        ).sum((-2, -1))

    assert allowed.any() and score(fit.risk) >= score(h)[allowed].max() - 1e-10
    assert torch.equal(fit.by_direction, p(b, fit.fractions))
