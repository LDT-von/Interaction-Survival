"""Tests for comparisons of two fixed forecasts on an entire event-time law."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
import torch

from task6_surv import (
    fit_path_weight,
    mix_path_hazards,
    path_gain_bounds,
    path_gain_evidence,
)

D = torch.float64


def setup(n=12, t=3):
    rng = torch.Generator().manual_seed(815)
    b, h = 0.03 + 0.94 * torch.rand((2, n, t), dtype=D, generator=rng)
    times = torch.arange(n, dtype=D) % (t + 1)
    event = torch.arange(n) % 2
    return b, h, times, event, torch.arange(t + 1, dtype=D)


def probs(h):
    start = torch.cat([torch.ones_like(h[..., :1]), (1 - h).cumprod(-1)], -1)
    return torch.cat([h, torch.ones_like(h[..., :1])], -1) * start


def test_exact_endpoints_shared_paths_and_right_boundaries():
    b, h, t, y, e = setup(4)
    y[1] = 0
    d = (probs(h) / probs(b)).log()
    bounds = path_gain_bounds(b, h, t, y, e)
    possibilities = [range(4), range(1, 4), range(2, 4), [3]]
    mean = torch.stack(
        [d[torch.arange(4), list(k)].mean() for k in product(*possibilities)]
    )
    torch.testing.assert_close(bounds.lower.mean(), mean.min())
    torch.testing.assert_close(bounds.upper.mean(), mean.max())
    torch.testing.assert_close(bounds.minimum, d.min(-1).values)
    seen = path_gain_bounds(b, h, t, torch.ones_like(y), e)
    torch.testing.assert_close(seen.lower, seen.upper)
    torch.testing.assert_close(seen.lower, d.diag())
    # Event-free at horizon and events thereafter are equivalent.
    late = path_gain_bounds(b, h, t + 100, y, e)
    torch.testing.assert_close(late.lower, d[:, 3])
    torch.testing.assert_close(late.upper, d[:, 3])


def test_survival_mixture_hazard_is_not_pointwise_mean():
    b, h, *_ = setup()
    q = mix_path_hazards(b, h, 0.37)
    torch.testing.assert_close(
        probs(q), 0.63 * probs(b) + 0.37 * probs(h), rtol=1e-13, atol=1e-14
    )
    assert not torch.allclose(q[:, 1:], (0.63 * b + 0.37 * h)[:, 1:])
    assert torch.equal(mix_path_hazards(b, h, 0), b)
    assert torch.equal(mix_path_hazards(b, h, 1), h)
    assert torch.equal(mix_path_hazards(b, b, 0.7), b)


def test_amplitude_matches_full_path_optimization():
    r = torch.Generator().manual_seed(945)
    b, h, t, y, e = setup(18)
    x = torch.randn(18, generator=r, dtype=D)
    y[:] = 1
    t[x > 0] = 0
    for j in range(9):
        w = fit_path_weight(b, h, t, y, e)
        pb, ph = probs(b).numpy(), probs(h).numpy()

        def loss(a):
            d = np.log(((1 - a) * pb + a * ph) / pb)
            return -np.mean(
                [d[i, int(v)] if y[i] else min(d[i, int(v) :]) for i, v in enumerate(t)]
            )

        result = minimize_scalar(loss, method="bounded", bounds=(0.0, 0.95))
        assert loss(float(w)) <= min(0.0, loss(0.95), result.fun) + 1e-11
        assert 0 <= w <= 0.95
        y[j] = 0


def test_true_interaction_gate_on_reversed_or_unseen_events_off():
    b = torch.full((96, 1), 0.5, dtype=D)
    h = torch.full_like(b, 0.89)
    y = torch.ones(96)
    t = torch.zeros_like(y)
    e = torch.tensor([0.0, 1.0])
    assert float(fit_path_weight(b, h, t, y, e)) == 0.95
    assert fit_path_weight(b, h, t, y - 1, e) == 0
    assert fit_path_weight(b, h, t + 1, y, e) == 0
    res = path_gain_evidence(b, h, t, y, e)
    assert res.reject and 0 < res.lower_mean_gain < res.lower_observed
    full = path_gain_evidence(b, h, t, y - 1, e)
    assert not full.reject and full.lower_mean_gain <= full.lower_observed <= 0
    assert res.log_e >= full.log_e


def test_conditional_null_with_heterogeneous_patients_exact():
    # First patient gains on average. Second loses enough to offset it.
    b = torch.full((2, 1), 0.5, dtype=D)
    h = torch.tensor([[0.72], [0.85]], dtype=D)
    p = torch.tensor([0.92, 0.1], dtype=D)
    events = torch.tensor(list(product((0, 1), repeat=2)), dtype=D)
    mass = torch.where(events.bool(), p, 1 - p).prod(-1)
    q = torch.where(events.bool(), h[:, 0], 1 - h[:, 0])
    delta = (mass[:, None] * (q / 0.5).log()).sum(0)
    assert delta[0] > 0 and delta.mean() < 0
    bb, hh = b.expand(4, -1, -1), h.expand(4, -1, -1)
    grid = torch.tensor([0.0, 1.0])
    known = path_gain_evidence(bb, hh, 1 - events, events, grid)
    # Reveal a favorable score, censor an unfavorable one.
    masked = path_gain_evidence(bb, hh, torch.zeros_like(events), events, grid)
    assert (masked.log_e <= known.log_e + 1e-12).all()
    assert mass @ known.log_e.exp() <= 1 + 1e-12
    assert mass @ (masked.lower_mean_gain > delta.mean()).double() <= 0.05


def test_batch_and_no_changes():
    b, h, t, y, e = setup()
    bb = torch.stack([b, b])
    hh = torch.stack([b, h])
    tt, yy = t.expand(2, -1), y.expand(2, -1)
    w = fit_path_weight(bb, hh, tt, yy, e)
    assert w[0] == 0
    assert w[1] == fit_path_weight(b, h, t, y, e)
    q = mix_path_hazards(bb, hh, w)
    assert torch.equal(q[0], b)
    out = path_gain_evidence(bb, hh, tt, yy, e)
    assert out.log_e[0] == 0 and out.lower_mean_gain[0] == 0 and not out.reject[0]
    torch.testing.assert_close(out.log_e[1], path_gain_evidence(b, h, t, y, e).log_e)


def test_robust_training_objective_gradient():
    b, h, t, y, e = setup(4, 2)
    h.requires_grad_()

    def fn(q):
        return -path_gain_bounds(b, mix_path_hazards(b, q, 0.7), t, y, e).lower.mean()

    assert torch.autograd.gradcheck(fn, (h,))
    assert torch.autograd.grad(fn(h), h)[0].abs().sum() > 0


def test_long_followup_does_not_form_unstable_path_ratios():
    b = torch.full((3, 900), 0.9999, dtype=D)
    h = 1 - b
    y = torch.zeros(3)
    t = torch.full((3,), 900.0)
    e = torch.arange(901)
    w = fit_path_weight(b, h, t, y, e)
    assert float(w) == 0.95
    assert torch.isfinite(mix_path_hazards(b, h, w)).all()
    assert torch.isfinite(path_gain_evidence(b, h, t, y, e).log_e)
    assert torch.isfinite(mix_path_hazards(h, b, 0.0)).all()


@pytest.mark.parametrize(
    "error", ["zero", "time", "event", "grid", "mismatch", "alpha", "weight", "cap"]
)
def test_bad_data_rejected(error):
    b, h, t, y, e = setup()
    with pytest.raises((ValueError, TypeError)):
        if error == "zero":
            b[0, 1] = 0
        if error == "time":
            t[1] = -1
        if error == "event":
            y[0] = 2
        if error == "grid":
            e[0] = 0.1
        if error == "mismatch":
            h = h[1:]
        if error == "alpha":
            path_gain_evidence(b, h, t, y, e, alpha=1.0)
        if error == "weight":
            mix_path_hazards(b, h, torch.zeros_like(t))
        if error == "cap":
            fit_path_weight(b, h, t, y, e, max_weight=1.0)
        path_gain_bounds(b, h, t, y, e)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_parity():
    args = setup()
    gpu = tuple(t.cuda() for t in args)
    torch.testing.assert_close(fit_path_weight(*gpu).cpu(), fit_path_weight(*args))
    for x, y in zip(path_gain_evidence(*args), path_gain_evidence(*gpu)):
        torch.testing.assert_close(x, y.cpu())
