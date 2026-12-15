import math

import pytest
import torch

from task6_surv.correction import apply_correction, correct

D = torch.float64
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def inputs(device="cpu"):
    rng = torch.Generator().manual_seed(372)
    s, t, b, w = torch.rand((4, 47, 3), dtype=D, generator=rng).to(device).unbind(0)
    weights = torch.where(w < 0.2, 0.0, 1.0 + w)
    return s, t, b, weights, torch.tensor([-0.77, 0.46, 0.55], device=device, dtype=D)


def cost(h, m):
    shannon = math.log(2) + (m * (h * h.log() + (1 - h) * torch.log1p(-h))).sum(-1)
    powers = (4 / 3, 5 / 3)
    c = 4 / sum(2 * g * (g - 1) * 0.5 ** (g - 2) for g in powers)
    power = c * (m * sum(h**g + (1 - h) ** g - 2 * 0.5**g for g in powers)).sum(-1)
    return torch.maximum(shannon, power)


@pytest.mark.parametrize("device", DEVICES)
def test_feasible_projection_costs_and_no_inference_refit(device):
    s, t, b, w, theta = inputs(device)
    s, t, theta = (v.requires_grad_() for v in (s, t, theta))
    out = correct(s, t, b, w, theta)
    assert out.grid.shape == out.coefficients.shape == out.mass.shape == (3, 4)
    assert out.hazards.shape == (47, 3)
    assert ((out.grid > 0) & (out.grid < 1)).all()
    assert ((out.hazards > 0) & (out.hazards < 1)).all()
    a = w / w.sum(0)
    change = out.hazards - b
    assert torch.max(torch.abs(out.coefficients)) <= 0.5
    for col in (torch.ones_like(s), s, t):
        assert ((a * col * change).sum(0).abs() < 1e-12).all()
    grid_change = (out.mass * (out.grid - 0.5)).reshape(3, 2, 2)
    for axis in (1, 2):
        assert grid_change.sum(axis).abs().max() < 1e-13
    rms = (a * change.square()).sum(0).sqrt()
    torch.testing.assert_close(rms, out.rms)
    torch.testing.assert_close(
        out.total, cost(out.grid, out.mass), atol=1e-13, rtol=1e-11
    )
    fraction = (1 - 0.01 / rms).clamp_min(0)
    torch.testing.assert_close(
        out.required,
        cost(0.5 + fraction[:, None] * (out.grid - 0.5), out.mass),
        atol=1e-13,
        rtol=1e-11,
    )
    assert (out.required > 0).all() and (out.removable > 0).all()
    torch.testing.assert_close(out.total, out.required + out.removable)
    torch.testing.assert_close(
        apply_correction(s[:1], t[:1], b[:1], out.coefficients), out.hazards[:1]
    )
    corners = torch.tensor(
        [[0.0001, 0.0001], [0.0001, 0.9999], [0.9999, 0.0001], [0.9999, 0.9999]],
        device=device,
        dtype=D,
    )
    prediction = apply_correction(
        corners[:, :1].expand(-1, 3),
        corners[:, 1:].expand(-1, 3),
        b[:4],
        out.coefficients,
    )
    assert ((prediction > 0) & (prediction < 1)).all()
    out.removable.sum().backward()
    for v in (s, t, theta):
        assert torch.isfinite(v.grad).all() and v.grad.abs().max() > 1e-7
    assert s.grad[w == 0].abs().max() == 0
    assert t.grad[w == 0].abs().max() == 0


def test_uniform_reference_shannon_envelope():
    # At q=1/2, matched-curvature symmetric powers cannot exceed Shannon.
    s, t, b, w, _ = inputs()
    for amplitude in (1e-7, 0.11, 0.69, 0.9999999):
        out = correct(s, t, b, w, torch.full((3,), amplitude, dtype=D))
        for grid, observed in (
            (out.grid, out.total),
            (
                0.5 + (1 - 0.01 / out.rms).clamp_min(0.0)[:, None] * (out.grid - 0.5),
                out.required,
            ),
        ):
            expected = math.log(2) + (
                out.mass * (grid * grid.log() + (1 - grid) * torch.log1p(-grid))
            ).sum(-1)
            torch.testing.assert_close(observed, expected, rtol=1e-12, atol=1e-14)


def test_tolerance_path():
    args = inputs()
    exact = correct(*args, delta=0)
    mid = correct(*args, delta=0.01)
    large = correct(*args, delta=1.0)
    torch.testing.assert_close(exact.total, exact.required)
    assert exact.removable.abs().max() == 0
    assert (exact.required > mid.required).all()
    assert large.required.abs().max() == 0
    torch.testing.assert_close(large.total, large.removable)
    torch.testing.assert_close(mid.hazards, large.hazards)


def test_effect_is_additive_on_three_patients():
    s = torch.tensor([[0.1], [0.5], [0.9]], dtype=D)
    t = torch.tensor([[0.2], [0.8], [0.2]], dtype=D)
    b = torch.full_like(s, 0.5)
    out = correct(
        s, t, b, torch.ones_like(s), torch.tensor([0.3 / 0.49], dtype=D), delta=0.0
    )
    d = torch.tensor([[0.2, -0.3, -0.2, 0.3]], dtype=D)
    g = torch.cat(((1 - s) * (1 - t), (1 - s) * t, s * (1 - t), s * t), 1)
    torch.testing.assert_close(out.grid - 0.5, d)
    torch.testing.assert_close(g @ d.T, 0.1 - 0.2 * s)
    assert out.total.item() > 0.1 and out.rms.item() < 1e-14
    assert out.required.item() == 0
    torch.testing.assert_close(out.hazards, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["same", "collapsed", "one", "zero_theta"])
def test_rank_changes_have_finite_forward_and_backward(device, kind):
    s, t, b, w, theta = inputs(device)
    if kind == "same":
        t = s.clone()
    elif kind == "collapsed":
        s = torch.full_like(s, 0.3)
        t = torch.full_like(t, 0.8)
    elif kind == "one":
        w.zero_()
        w[1] = 1.0
    else:
        theta.zero_()
    s, t, theta = (v.requires_grad_() for v in (s, t, theta))
    out = correct(s, t, b, w, theta)
    if kind != "same":
        assert out.rms.abs().max() < 1e-13
        assert out.required.abs().max() == 0
    (out.rms.sum() + out.hazards.mean() + out.removable.sum()).backward()
    for v in (s, t, theta):
        assert torch.isfinite(v.grad).all()


def test_gradcheck_including_projection_and_tolerance():
    s, t, b, w, theta = inputs()

    def f(x, z, strength):
        out = correct(x, z, b, w, strength, delta=0.007)
        return out.hazards, out.removable, out.required, out.rms

    args = tuple(v.requires_grad_() for v in (s, t, theta))
    assert torch.autograd.gradcheck(f, args, fast_mode=True)


def test_validation():
    s, t, b, w, theta = inputs()
    for args in (
        (s[:-1], t, b, w, theta),
        (s, t, b * torch.nan, w, theta),
        (s, t, b, w * 0, theta),
        (s, t, b, -w, theta),
        (s, t, b, w, theta * 0 + 1),
        (s, t, b, w, theta, -0.1),
    ):
        with pytest.raises(ValueError):
            correct(*args)
    with pytest.raises(ValueError):
        apply_correction(s, t, b, torch.ones(3, 4))
