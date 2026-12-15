import io
from itertools import product
import math

import pytest
import torch
from torch.autograd import gradcheck
from task6_surv import (
    InteractionOverlay,
    rectangle_loss,
    additive_nll,
    additive_evidence,
    encoding_audit,
)

D = torch.float64


def test_bound_degenerate_duplicated_and_xor():
    copy = torch.zeros(2, 2, 2, dtype=D)
    copy[0, 0, 0] = copy[1, 1, 1] = 1
    erase = torch.ones(2, 1)
    a = encoding_audit(copy, erase, erase)
    assert a.upper == a.change == a.lower == 0
    assert a.overlap == 1
    raw = torch.zeros(4, 4, 2, dtype=D)
    for y, d in product(range(2), repeat=2):
        raw[2 * y + d, 2 * y + d, y] = 1
    a = encoding_audit(raw, torch.eye(2)[[0, 1, 1, 0]], torch.eye(2)[[0, 1, 0, 1]])
    assert a.raw.synergy == 0 and a.change == a.encoded.synergy == 1
    assert a.upper == 1 and a.lost_joint == 0
    assert a.lost_x == a.lost_z == a.overlap == 1
    b = encoding_audit(copy, torch.eye(2), torch.eye(2))
    assert b.upper == b.lower == 0


def test_bound_broadcast_and_derivative():
    rng = torch.Generator().manual_seed(93)
    p, x, z = (
        torch.rand(s, generator=rng, dtype=D, requires_grad=True)
        for s in [(3, 4, 2), (3, 3), (4, 2)]
    )

    def fn(*args):
        a = encoding_audit(*args)
        return torch.stack((a.overlap, a.change, a.upper, a.lower))

    assert gradcheck(fn, (p, x, z), atol=2e-6, rtol=1e-4)
    r = encoding_audit(p, x.expand(7, -1, -1), z)
    torch.testing.assert_close(r.overlap, fn(p, x, z)[0].expand(7))
    assert torch.all(r.lower <= r.change + 1e-12)
    assert torch.all(r.change <= r.upper + 1e-12)


@pytest.mark.parametrize(
    "channel",
    [
        torch.ones(2, 3),
        torch.zeros(3, 2),
        -torch.ones(3, 2),
        torch.full((3, 1), float("nan")),
    ],
)
def test_bound_rejects_bad_rows(channel):
    with pytest.raises(ValueError):
        encoding_audit(torch.ones(3, 4, 2), channel, torch.ones(4, 1))


def test_additive_entropy_boundaries():
    a = torch.eye(2, dtype=D) * 60
    assert abs(additive_nll(a, 60 - a).item() - 240 * math.log(2)) < 1e-11
    c = 60 - a
    c[1, 0] = 0
    assert abs(additive_nll(a, c)) < 1e-12
    assert additive_nll(a * 0, c * 0) == 0


def test_evidence_missing_all_and_complete():
    e = torch.eye(2, dtype=D)[None] * 10
    h = e * 0.08 + 0.1
    a = additive_evidence(e, 10 - e, e * 0, h)
    assert a.reject and a.lower_nats_per_patient > 0
    assert abs(float(a.log_e) - 40 * math.log(1.8)) < 1e-9
    assert not additive_evidence(e * 0, e * 0, e * 0 + 10, h).reject
    unknown = additive_evidence(e - 1 * (e > 0), (10 - e) - 1 * (e == 0), 0 * e + 1, h)
    assert unknown.log_e < a.log_e
    for p in (0.0, 1.0):
        with pytest.raises(ValueError):
            additive_evidence(e, 10 - e, 0 * e, h * 0 + p)


def test_path_censor_and_evidence_large_support():
    e = torch.zeros(2, 3, 5, dtype=D)
    c = torch.zeros_like(e)
    m = torch.zeros_like(e)
    e[0] = 1
    c[0] = 5
    m[0] = 2
    e[1] = 2
    c[1] = 2
    m[1] = 3
    h = e / 12
    a = additive_evidence(e, c, m, h)
    assert not a.reject and a.by_period.shape == (2,)
    assert a.log_e <= 0 and a.lower_nats_per_patient == 0.0
    with pytest.raises(ValueError):
        additive_evidence(e, c, torch.flip(m, [0]), h)
    with pytest.raises(ValueError):
        additive_evidence(e + 0.2, c, m, h)


def test_multi_period_adversarial_censor_dominated_by_every_path():
    e = torch.tensor([[[4, 0], [2, 5]], [[1, 3], [3, 0]]], dtype=D)
    c = torch.tensor([[[5, 6], [4, 3]], [[4, 3], [1, 3]]], dtype=D)
    m = torch.ones_like(e)
    h = torch.tensor([[[0.4, 0.2], [0.1, 0.6]], [[0.1, 0.5], [0.7, 0.3]]], dtype=D)
    b = additive_evidence(e, c, m, h)
    # Each of four patients lost in period one either fails then, fails
    # in period two or survives both. The relaxation may only lower B.
    completion = torch.tensor(list(product(range(3), repeat=4))).reshape(-1, 2, 2)
    events = e + torch.stack((completion == 0, completion == 1), 1)
    controls = c + torch.stack((completion >= 1, completion == 2), 1)
    a = additive_evidence(
        events, controls, torch.zeros_like(events), h.expand_as(events)
    )
    assert b.log_e <= a.log_e.min() + 1e-9


def test_rectangle_closed_solution_and_cancellation():
    g = torch.Generator().manual_seed(711)
    a, e, c = (torch.rand(5, 2, 2, generator=g, dtype=D) for i in range(3))
    a.requires_grad_(True)
    loss = rectangle_loss(a, e, c)
    assert gradcheck(lambda t: rectangle_loss(t, e, c), (a,))
    loss.sum().backward()
    for j in (1, 2):
        assert a.grad.sum(j).abs().max() == 0
    torch.testing.assert_close(
        loss, rectangle_loss(a + a[:, :, :1] + a[:, :1, :], e, c)
    )
    optimum = (e / c).log().requires_grad_()
    rectangle_loss(optimum, e, c).sum().backward()
    assert optimum.grad.abs().max() < 1e-12
    assert rectangle_loss(a, e * 0, c * 0).sum() == 0


def test_external_backbone_gets_cross_modal_gradients():
    rng = torch.Generator().manual_seed(23)
    x = torch.randn(2, 3, dtype=D, generator=rng, requires_grad=True)
    z = torch.randn(2, 3, dtype=D, generator=rng, requires_grad=True)
    pos = torch.eye(2, dtype=D)
    rectangle_loss(x @ z.T, pos, 1 - pos).backward()
    assert x.grad.norm() > 1e-6 and z.grad.norm() > 1e-6


@pytest.mark.parametrize("estimator", ["contrast", "supervised"])
@pytest.mark.parametrize("precision", [0.0, 1.0])
def test_overlay_integrity(estimator, precision):
    rng = torch.Generator().manual_seed(171)
    x, z = torch.randn(2, 140, dtype=D, generator=rng)
    y = (torch.rand(140, 3, generator=rng) > 0.3).double()
    b = torch.sigmoid(torch.randn(y.shape, generator=rng, dtype=D))
    w = torch.rand(y.shape, generator=rng, dtype=D)
    w[x > 0, 2] = 0
    y[w == 0] = float("nan")
    head = InteractionOverlay(3)
    with pytest.raises(RuntimeError):
        head(x, z, b)
    audit = head.fit(
        x, z, b, y, w, cuts=(0.0, 0.0), prior_precision=precision, estimator=estimator
    )
    assert audit.supported.tolist() == [True, True, False]
    assert audit.moment_error.max() < 1e-10
    out = head(x, z, b)
    assert torch.equal(head(x, z, b, enabled=False), b) and torch.equal(
        out[:, 2], b[:, 2]
    )
    assert (out[:, :2] - b[:, :2]).abs().max() > 1e-7
    for mask in (x > 0, x <= 0, z > 0, z <= 0):
        assert ((out - b) * w)[mask].sum(0).abs().max() < 1e-9
    assert torch.allclose(
        (head.offset * torch.tensor([1, -1, -1, 1])).sum(1), audit.theta
    )
    stream = io.BytesIO()
    torch.save(head.state_dict(), stream)
    stream.seek(0)
    saved = InteractionOverlay(3)
    saved.load_state_dict(torch.load(stream, weights_only=True))
    torch.testing.assert_close(
        out[:1], saved(x[:1], z[:1], b[:1]), rtol=1e-15, atol=1e-15
    )
    assert torch.equal(out, saved(x, z, b))
    assert sum(a.numel() for a in saved.state_dict().values()) == 15


def test_fit_sparse_nonfinite_and_probability_checks():
    x = torch.arange(8)
    b = torch.full((8, 1), 0.1)
    head = InteractionOverlay(1)
    head.fit(x, x, b, torch.zeros_like(b))
    assert torch.equal(head(x, x, b), b)
    for bad in (torch.zeros_like(b), b + 2, b * float("nan")):
        with pytest.raises(ValueError):
            head.fit(x, x, bad, torch.zeros_like(b))
    with pytest.raises(ValueError):
        head.fit(x, x, b, b, w=b * 0)
