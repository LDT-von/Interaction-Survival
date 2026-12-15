"""Tests of the two supervised objectives and complete training protocol."""

import pytest
import torch
from torch.nn import functional as F
from task6_surv import Task6Head, main_loss, interaction_loss, soft_pid, stratified_synergy
from study.simulate import cohort

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def random_case():
    gen = torch.Generator().manual_seed(212)
    x = torch.randn(73, 4, dtype=torch.double, generator=gen)
    z = torch.randn(73, 6, dtype=torch.double, generator=gen)
    y = torch.randint(0, 2, (73, 3), generator=gen).double()
    w = torch.rand(y.shape, dtype=torch.double, generator=gen)
    w[w < 0.25] = 0
    y[w == 0] = torch.nan
    return x, z, y, w


def test_main_objective_competitor_and_code_gradients():
    x, z, y, w = random_case()
    args = [
        a.sigmoid().detach().requires_grad_()
        for a in (x[:, :3], z[:, :3], x[:, 1:4], z[:, 3:6], x[:, 1:4] ** 2, z[:, 3:6] ** 2)
    ]
    result = main_loss(*args, y, w)
    assert result.loss.ndim == 0
    for term, u, v in [
        (result.common, args[0], args[1]),
        (result.pathology, args[2], args[5]),
        (result.rna, args[4], args[3]),
    ]:
        torch.testing.assert_close(term, soft_pid(u, v, y, w))
    result.loss.backward()
    for a in args[:4]:
        assert a.grad.isfinite().all() and a.grad.abs().max() > 0
    assert all(a.grad is None for a in args[4:])


def test_one_bit_reencoding_trap():
    d = torch.tensor([0.0, 0.0, 1.0, 1.0])[:, None]
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])[:, None]
    encrypted = (d + y) % 2
    w = torch.ones_like(y)
    assert soft_pid(d, encrypted, y, w).synergy.item() == pytest.approx(1.0)
    assert stratified_synergy(d, encrypted, 0.1 + 0.8 * y, y, w).item() == pytest.approx(0.0)
    assert stratified_synergy(d, encrypted, 0.5 + 0 * y, y, w).item() == pytest.approx(1.0)
    base = 0.1 + 0.8 * y
    args = (0.01 + 0.98 * d, 0.01 + 0.98 * encrypted, base, torch.tensor([0.1]), y, w)
    assert interaction_loss(*args).rewarded_synergy.item() < 0
    assert interaction_loss(*args, stratified=False).rewarded_synergy.item() > 0


def test_external_frozen_control_and_loss_gradients():
    x, z, y, w = random_case()
    theta = torch.tensor([0.41, -0.31, 0.52], dtype=torch.double, requires_grad=True)
    sx = x[:, :3].sigmoid().requires_grad_()
    sz = z[:, :3].sigmoid().requires_grad_()
    b = z[:, 3:].sigmoid().requires_grad_()
    loss = interaction_loss(sx, sz, b, theta, y, w)
    assert (loss.rewarded_synergy <= loss.stratified_synergy + 1e-12).all()
    loss.loss.backward()
    assert b.grad is None
    for v in (sx, sz, theta):
        assert torch.isfinite(v.grad).all() and v.grad.abs().max() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_replay_mask_and_single_side_isolation(device, tmp_path):
    data = tuple(v.to(device) for v in random_case())
    x, z, y, w = data
    before = torch.get_rng_state()
    head = Task6Head.fit(*data, main_steps=4, interaction_steps=5)
    assert torch.equal(before, torch.get_rng_state())
    assert all(not p.requires_grad for p in head.parameters())
    codes = head.codes(x, z)
    other_z = head.codes(x, z.flip(0))
    other_x = head.codes(x.flip(0), z)
    for a, b in zip(codes[::2], other_z[::2]):
        torch.testing.assert_close(a, b)
    for a, b in zip(codes[1::2], other_x[1::2]):
        torch.testing.assert_close(a, b)
    pred = head(x, z)
    assert torch.isfinite(pred.hazards).all()
    assert ((pred.hazards > 0) & (pred.hazards < 1)).all()
    assert (pred.survival.diff(dim=1) <= 0).all()
    for feature in (torch.ones_like(w), codes.sx, codes.sz):
        assert (w * pred.shift * feature).sum(0).abs().max() < 1.0e-9
    torch.testing.assert_close(head(x[:1], z[:1]).hazards, pred.hazards[:1])
    path = tmp_path / "信息分解.pt"
    head.save(path)
    loaded = Task6Head.load(path)
    for expected, actual in zip(pred, loaded(x.cpu(), z.cpu())):
        torch.testing.assert_close(expected.cpu(), actual, atol=2e-10, rtol=1e-9)
    assert all(73 not in t.shape for t in head.state_dict().values())


def test_synthetic_learning_monitors_independent_labels():
    x, z, y = cohort(512, 318)
    head = Task6Head.fit(x, z, y, seed=18, main_steps=65, interaction_steps=65)
    xx, zz, yy = cohort(1024, 319)
    c = head.codes(xx, zz)
    report = main_loss(*c[:4], *head.references(xx, zz), yy)
    pair = soft_pid(*c[-2:], yy, torch.ones_like(yy))
    assert report.common.shared[0] > 0.4
    assert report.pathology.unique_x[1] > 0.4
    assert report.rna.unique_z[2] > 0.4
    assert pair.synergy[3] > 0.4
    assert pair.synergy[4] < 0.05
    pred = head(xx, zz)
    gain = F.binary_cross_entropy(pred.base[:, 3], yy[:, 3]) - F.binary_cross_entropy(
        pred.hazards[:, 3], yy[:, 3]
    )
    assert gain > 0.25


def test_input_safety():
    x, z, y, w = random_case()
    with pytest.raises(ValueError, match="support"):
        Task6Head.fit(x, z, y, 0 * w)
    with pytest.raises(ValueError, match="binary"):
        Task6Head.fit(x, z, y)
    with pytest.raises(ValueError, match="nonnegative"):
        Task6Head.fit(x, z, y, w, delta=-0.01)
    with pytest.raises(ValueError, match="aligned"):
        Task6Head.fit(x, z, y, w, references=(z, x))
    with pytest.raises(RuntimeError, match="Fit"):
        Task6Head(4, 6, 3)(x, z)
    with pytest.raises(ValueError, match="Match"):
        Task6Head.fit(x, z[:-1], y, w)
    with pytest.raises(ValueError, match="finite"):
        Task6Head.fit(x * torch.nan, z, y, w)


def test_constant_outcome_and_degenerate_features():
    x, z, y, w = random_case()
    head = Task6Head.fit(x * 0, z * 0, torch.ones_like(y), w, main_steps=3, interaction_steps=3)
    p = head(x * 0, z * 0)
    torch.testing.assert_close(p.base, p.hazards)
    assert p.hazards.isfinite().all()
