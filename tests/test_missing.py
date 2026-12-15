from itertools import product

import pytest
import torch
from task6_surv import missing_interaction, confidence_interaction, split_pid

D = torch.float64


def test_all_completions_and_extremes():
    rng = torch.Generator().manual_seed(373)
    e, c = torch.randint(0, 12, (2, 27, 2, 2), generator=rng)
    m = torch.randint(0, 4, e.shape, generator=rng)
    result = missing_interaction(e, c, m)
    # Independent enumeration of all 16 extreme vertices of each box.
    vertices = torch.tensor(list(product([0.0, 1.0], repeat=4)), dtype=D).reshape(
        16, 1, 2, 2
    )
    fill = m * vertices
    r = split_pid(torch.stack((c + m - fill, e + fill), -1)).signed_root
    torch.testing.assert_close(r.amin(0), result.signed_low)
    torch.testing.assert_close(r.amax(0), result.signed_high)
    fill = m * torch.rand(19, *e.shape, generator=rng, dtype=D)
    u = split_pid(torch.stack((c + m - fill, e + fill), -1)).interaction
    assert (u >= result.lower_bits - 1e-11).all() and (
        u <= result.upper_bits + 1e-11
    ).all()


def test_xor_nonresponse_boundary():
    s = torch.eye(2, dtype=D)
    p = 0.1 + 0.8 * s
    rho = torch.tensor([0.0, 0.444, 4 / 9, 0.445, 1.0], dtype=D)[:, None, None]
    v = missing_interaction(p * (1 - rho), (1 - p) * (1 - rho), rho.expand(-1, 2, 2))
    assert v.compatible_additive.tolist() == [False, False, True, True, True]
    assert abs(v.upper_bits[-1] - 1) < 1e-12 and v.lower_bits[-1] == 0
    assert abs(v.lower_bits[0] - v.upper_bits[0]) < 1e-12
    reverse = missing_interaction(
        (1 - p) * (1 - rho), p * (1 - rho), rho.expand(-1, 2, 2)
    )
    torch.testing.assert_close(reverse.signed_low, -v.signed_high)


def test_confidence_outside_plugin_and_validation():
    e = torch.eye(2) * 60
    c = 60 - e
    k = torch.ones(2, 2) * 3
    a = missing_interaction(e, c, k)
    b = confidence_interaction(e, c, k)
    assert 0 < b.lower_bits < a.lower_bits and a.upper_bits <= b.upper_bits + 1e-12
    b = confidence_interaction(e * 0, c * 0, k)
    assert b.lower_bits == 0 and abs(b.upper_bits - 1) < 1e-12
    with pytest.raises(ValueError):
        confidence_interaction(e + 0.1, c, k)
    with pytest.raises(ValueError):
        missing_interaction(e, c, -k)
    with pytest.raises(ValueError):
        missing_interaction(e * 0, c * 0, k * 0)


def test_missing_input_support():
    count = torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=D)
    r = missing_interaction(count, count, count)
    assert r.lower_bits == 0 and r.upper_bits == 0
    assert r.compatible_additive
