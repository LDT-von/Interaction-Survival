"""Patient-free regression and equivalence checks. Run explicitly in task-vi."""

import numpy as np
import pandas as pd
import pytest
import torch

from blca_patch.data import projectors, statistics
from blca_patch.model import Branch, train, objective, ARMS, masks
from blca_patch.scores import concordance
from study.survival import Censor, metrics, Outcomes


@pytest.fixture
def batch():
    torch.set_num_threads(1)
    torch.manual_seed(334)
    n = 52
    x = torch.randn(n, 16, 14)
    m = torch.rand(n, 16).softmax(1)
    z = torch.randn(n, 21)
    w = torch.rand(n, 3, dtype=torch.double)
    y = (torch.rand(n, 3) > 0.6).double()
    base = 0.1 + 0.7 * torch.rand(n, 3, dtype=torch.double)
    views = (x, m, z)
    moments = (torch.zeros(14), torch.ones(14), torch.zeros(21), torch.ones(21))
    init, teacher = Branch.start(moments, views, y, w)
    return init, teacher, views, base, y, w


def test_all_patch_attention_and_backward(batch):
    initial = batch[0]
    bag = torch.randn(701, 14)
    token, mass, phi = statistics(bag, projectors(14))
    enc = initial.wsi
    torch.nn.init.normal_(enc.key.weight)
    with torch.no_grad():
        enc.residual.weight.normal_()
    c, weights = enc(token[None], mass[None], initial.dx)
    # Explicitly calculate every patch's attention instead of contracting first.
    g = (enc.key(token).flatten() / 14**0.5).exp()
    alpha = phi @ g
    x = (alpha @ bag) / alpha.sum()
    score = x @ initial.dx + 1.25 * (enc.residual(x) / 14**0.5).tanh()
    from blca_patch.model import code

    d = code(score)
    assert torch.allclose(c[0], d[0], atol=2.0e-6)
    assert torch.all(alpha > 0) and abs(weights.sum() - 1) < 1e-6
    grad1 = torch.autograd.grad(c[0, 0], enc.key.weight)[0]
    grad2 = torch.autograd.grad(d[0, 0], enc.key.weight)[0]
    assert grad1.norm() > 0 and torch.allclose(grad1, grad2, atol=1e-6)


def test_state_reload_and_disabled_baseline(batch):
    initial, target, x, b, y, w = batch
    net, log = train(initial, target, x, b, y, w, "full", steps=5)
    assert min(log["peak_grad"].values()) > 0
    assert torch.equal(net(x, b, enabled=False), b)
    initial.load_state_dict(net.state_dict())
    h = initial(x, b)
    assert torch.equal(net(x, b), h)
    assert torch.allclose(h[:1], net(tuple(v[:1] for v in x), b[:1]), atol=1e-6)
    assert not torch.allclose(h, net(x, b, "additive"))
    assert torch.isfinite(h).all() and ((h > 0) & (h < 1)).all()


def test_no_self_fit_at_inference(batch):
    initial, target, views, b, y, w = batch
    model, _ = train(initial, target, views, b, y, w, "full", steps=5)
    p = model.projection.clone()
    model(tuple(v.flip(0) for v in views), b)
    assert torch.equal(p, model.projection)
    x, z, i, tab, a, c, _ = model.components(views)
    assert torch.max(abs((i * w).T @ torch.cat((a, c), 1))) < 1.0e-7
    assert torch.allclose(tab.root.square().sum(1), tab.bits[:, -1], atol=1e-10)
    assert torch.allclose(
        (model(views, b, "additive").logit() - b.logit()), (x + z) * 0.5
    )


def test_training_isolation_and_masks(batch):
    initial, target, x, b, y, w = batch
    state = {k: v.clone() for k, v in initial.state_dict().items()}
    net, log = train(initial, target, x, b, y, w, "additive", steps=6)
    assert net.graph.interaction.abs().max() == 0
    assert log["peak_grad"]["graph.interaction"] == 0
    assert all(torch.equal(v, initial.state_dict()[k]) for k, v in state.items())
    assert not target.bits.requires_grad
    for arm in ARMS:
        assert len(masks(arm)) == 5
    for i, name in enumerate(["R", "Ux", "Uz", "SA", "SI"]):
        arm = "without_" + name
        full, _, terms = objective(net, x, b, y, w, target, "full")
        part = objective(net, x, b, y, w, target, arm)[0]
        assert abs(float((full - part - terms[i]).detach())) < 1e-10
        assert sum(masks(arm)) == 4 and masks(arm)[i] == 0


def test_paired_bootstrap_uses_both_members_of_pair():
    n = 32
    frame = pd.DataFrame(
        {"time": np.arange(n) * 48 + 10, "event": (np.arange(n) % 4 != 2).astype(float)}
    )
    o = Censor(frame).transform(frame)
    g = np.random.default_rng(118)
    hazards = g.random((n, 3, 2))
    hazards[:, :, 0] = 0.25
    samples = g.multinomial(n, np.ones(n) / n, 15)
    c, harrell, _ = concordance(frame, o, hazards, samples)
    assert harrell[0] == 0.5
    for i, r in enumerate(samples):
        ids = np.repeat(np.arange(n), r)
        rows = Outcomes(*(v[ids] for v in o))
        for j in (0, 1):
            explicit = metrics(frame.iloc[ids], rows, hazards[ids, :, j])["uno_c"]
            assert abs(c[i, j] - explicit) < 1e-12


def test_corrupt_patch_rejected():
    with pytest.raises(ValueError):
        statistics(torch.zeros(2, 5), projectors(5))
