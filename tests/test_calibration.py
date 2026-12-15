"""Calibration can use held-out outcomes for the amplitude but never to refit the arms."""

import itertools

import pytest
import torch

from task6_surv import calibrate_path_weight, calibrate_binary_counts
from task6_surv.calibrate import _ordered_score, _secant


D = torch.float64


@pytest.mark.parametrize("center", ["common", "individual"])
def test_grouped_matches_binary_paths_including_missing_and_empty(center):
    b = torch.tensor([[0.4, 0.6], [0.3, 0.5]], dtype=D)
    h = torch.tensor([[0.8, 0.25], [0.6, 0.1]], dtype=D)
    e = torch.tensor([[94, 8], [56, 0]])
    c = torch.tensor([[4, 80], [38, 0]])
    u = torch.tensor([[2, 12], [6, 0]])
    fit = calibrate_binary_counts(
        b, h, e, c, u, centering=center, min_gain_per_weight=0.005
    )
    counts = torch.stack([e, c, u], -1).flatten()
    x = b.flatten().repeat_interleave(3).repeat_interleave(counts)
    z = h.flatten().repeat_interleave(3).repeat_interleave(counts)
    status = torch.arange(3).repeat(4).repeat_interleave(counts)
    time = torch.where(status == 1, 1.0, 0.5)
    event = (status == 0).long()
    row = calibrate_path_weight(
        x[:, None],
        z[:, None],
        time,
        event,
        torch.arange(2),
        centering=center,
        min_gain_per_weight=0.005,
    )
    assert fit.enabled and fit.weight > 0
    for a, t in zip(fit[1:], row):
        assert torch.allclose(a, t, atol=1e-11, rtol=0)
    assert torch.allclose(
        row.mix(x[:, None], z[:, None])[:, 0],
        fit.hazards.flatten().repeat_interleave(3).repeat_interleave(counts),
        atol=1e-14,
        rtol=0,
    )
    assert fit.gain_threshold == fit.weight * 0.005


def test_zero_difference_rows_do_not_supply_positive_evidence():
    b = torch.full((1, 1), 0.5, dtype=D)
    h = b + 0.4
    event = torch.tensor([[25]])
    control = torch.tensor([[7]])
    unknown = torch.tensor([[0]])
    fit = calibrate_binary_counts(b, h, event, control, unknown, centering="common")
    assert 0 < fit.weight < 0.95

    def pad(x, k):
        return torch.cat((x, torch.full_like(x, k)), 1)

    padded = calibrate_binary_counts(
        pad(b, 0.25),
        pad(h, 0.25),
        pad(event, 500),
        pad(control, 500),
        pad(unknown, 500),
        centering="common",
    )
    assert torch.allclose(fit.weight, padded.weight, atol=1e-8, rtol=0)


def test_entirely_unknown_neutral_and_harmful():
    b = torch.full((16, 3), 0.4, dtype=D)
    for alt, event, time in (
        (b + 0.3, torch.zeros(16), torch.zeros(16)),
        (b + 0.3, torch.zeros(16), torch.full((16,), 3)),
        (b, torch.ones(16), torch.zeros(16)),
    ):
        fit = calibrate_path_weight(b, alt, time, event, torch.arange(4))
        assert not fit.enabled and fit.weight == 0 and fit.certified_through == 0
        assert torch.equal(fit.mix(b, alt), b)


def test_segment_score_monotone_exact_secant():
    d = torch.tensor([-0.5, 0.4, 0.0, -0.12, 0.68, 1.2], dtype=D)
    amplitude = torch.linspace(0.001, 0.9, 21, dtype=D)
    score = _ordered_score(
        d, d.clamp_max(0) - 0.05, amplitude, torch.full_like(amplitude, 0.9), 0.0
    )
    assert (score.diff() <= 1e-12).all()
    large = torch.tensor([-900.0, 0.00001, 1000.0], dtype=D)
    a = torch.tensor(0.125, dtype=D)
    assert torch.allclose(
        _secant(large, a),
        torch.logaddexp(torch.log1p(-a), a.log() + large) / a,
        rtol=1e-12,
        atol=1e-14,
    )


def test_heterogeneous_null_coarsening_domination():
    n = 6
    x = torch.tensor([0.8, 0.65, 0.3, 0.4, 0.35, 0.75], dtype=D)
    z = torch.tensor([0.1, 0.15, 0.9, 0.95, 0.99, 0.2], dtype=D)
    y = torch.tensor(list(itertools.product((0, 1), repeat=n)))
    b = x.expand(len(y), n).unsqueeze(-1)
    h = z.expand(len(y), n).unsqueeze(-1)
    full = calibrate_path_weight(b, h, 1 - y, y, torch.arange(2))
    selected = torch.where(x > z, y == 1, y == 0)
    event = torch.where(selected, 0, y)
    time = torch.where(selected, 0, 1 - y)
    partial = calibrate_path_weight(b, h, time, event, torch.arange(2))
    assert (partial.certified_through <= full.certified_through + 1e-12).all()
    probability = torch.where(y == 1, x, 1 - x).prod(-1)
    assert probability[full.enabled].sum() <= 0.05


@pytest.mark.parametrize(
    "kw",
    [
        {"max_weight": 1},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"min_gain_per_weight": -0.1},
        {"centering": "chosen_after"},
    ],
)
def test_invalid_settings(kw):
    b = torch.full((1, 2), 0.5)
    w = torch.ones_like(b)
    with pytest.raises(ValueError):
        calibrate_binary_counts(b, b, w, w, w, **kw)


def test_no_fractional_patient_counts_or_unobserved_total():
    p = torch.full((2, 2), 0.3)
    z = torch.zeros_like(p)
    for t in (p, z, p - 1, p * float("nan")):
        with pytest.raises(ValueError):
            calibrate_binary_counts(p, p, z, t, z)
