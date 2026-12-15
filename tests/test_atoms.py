import math

import pytest
import torch
from torch.autograd import gradcheck

from task6_surv import FiniteAtomHead, atom_grid, split_pid, pid, additive_nll

D = torch.float64


def sample():
    return torch.tensor([[[[43, 2], [27, 28]], [[2, 3], [3, 42]]]], dtype=D)


def test_mixed_partial_exact():
    p = sample()
    true = split_pid(p)
    assert min(true[:5]) > 0
    assert true.interaction < 0.003 and true.additive_synergy > 0.06
    assert true.signed_root < 0
    model = FiniteAtomHead.from_counts(p, pseudo=0.0)
    t = model.table()
    torch.testing.assert_close(t.hazards, p[..., 1] / p.sum(-1))
    torch.testing.assert_close(t.atoms.targets(), true.targets())
    torch.testing.assert_close(
        t.additive, torch.tensor([[[1 / 18, 0.5], [0.5, 17 / 18]]], dtype=D)
    )
    assert model.objective(p).alignment.abs().max() < 1e-24


def test_xor_noise_redundancy_and_noisy_readings():
    i, j = torch.meshgrid(torch.arange(2), torch.arange(2), indexing="ij")
    xor = torch.eye(2, dtype=D)[i ^ j]
    copy = torch.eye(2, dtype=D)[i] * torch.eye(2, dtype=D)[..., None]
    b = torch.tensor([[0.1, 0.5], [0.5, 0.9]], dtype=D)
    noisy = torch.stack((1 - b, b), -1) * torch.tensor([[5, 3], [3, 5]])[..., None]
    p = torch.stack((xor, copy, noisy, torch.ones_like(xor)))
    res = split_pid(p)
    torch.testing.assert_close(
        res.interaction, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D), atol=1e-13, rtol=0
    )
    assert res.signed_root[0] < 0 and res.additive_synergy[2] > 0.14
    assert res.shared[1] == 1
    torch.testing.assert_close(res.signed_root, -split_pid(p.flip(-2)).signed_root)
    torch.testing.assert_close(sum(res[:5]), pid(p).joint)


def test_fixed_margins_and_no_side_atom_gradient():
    g = torch.Generator().manual_seed(3)
    codes = torch.randn(32, 3, dtype=D, generator=g, requires_grad=True)
    mass = torch.rand(32, 2, 2, dtype=D, generator=g)
    eta = torch.linspace(-3.0, 4.0, 32, dtype=D, requires_grad=True)
    result = atom_grid(codes, eta, mass)
    q = torch.stack((1 - result.hazards, result.hazards), -1) * mass[..., None]
    b = torch.stack((1 - result.additive, result.additive), -1) * mass[..., None]
    for i in (1, 2, 3):
        torch.testing.assert_close(b.sum(i), q.sum(i), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        split_pid(q).targets(), result.atoms.targets(), rtol=1e-9, atol=1e-10
    )
    assert (
        torch.autograd.grad(sum(result.atoms[:4]).sum(), eta, allow_unused=True)[0]
        is None
    )
    res = atom_grid(codes, eta * 0, mass)
    assert torch.equal(res.additive, res.hazards)


def test_signed_gradient_nonzero_at_closed_init():
    m = torch.full((1, 2, 2), 0.25, dtype=D)
    eta = torch.zeros(1, dtype=D, requires_grad=True)
    params = torch.zeros(1, 3, dtype=D)

    def f(x):
        return atom_grid(params, x, m).atoms.signed_root

    # For equal masses, r=d=1/8 and dt/deta=1/16.
    g = torch.autograd.grad(f(eta), eta)[0]
    assert abs(g.item() - math.sqrt(32 / math.log(2)) / 16) < 1e-12
    assert gradcheck(f, (eta,))
    assert (
        torch.autograd.grad(atom_grid(params, eta, m).atoms.interaction, eta)[0]
        .abs()
        .max()
        == 0
    )


def test_split_and_atom_gradients_away_from_ties():
    rng = torch.Generator().manual_seed(5)
    p = torch.rand(1, 2, 2, 2, dtype=D, generator=rng, requires_grad=True)
    assert gradcheck(lambda q: split_pid(q).targets(), (p,), atol=2e-6)
    a = torch.randn(1, 3, dtype=D, generator=rng, requires_grad=True)
    j = torch.tensor([-0.43], dtype=D, requires_grad=True)
    m = torch.rand(1, 2, 2, dtype=D, generator=rng, requires_grad=True)
    assert gradcheck(lambda *v: atom_grid(*v).atoms.targets(), (a, j, m), atol=2e-6)


def test_integrated_optimization_and_backbone_gradient():
    target = sample()
    net = FiniteAtomHead(target.sum(-1))
    result = net.objective(target)
    result.loss.backward()
    assert net.interaction.grad.abs().min() > 1e-4
    assert net.main.grad.norm() > 1e-4
    with torch.no_grad():
        net.main.copy_(torch.tensor([[-2.0, 3.0, 2.0]]))
        net.interaction.fill_(0.4)
    x = torch.linspace(0.1, 0.9, 15, dtype=D).reshape(-1, 1).requires_grad_(True)
    z = torch.tensor([[0.3]], dtype=D).expand_as(x).requires_grad_(True)
    out = net(x, z)
    out.hazards.sum().backward()
    assert x.grad.norm() > 0 and z.grad.norm() > 0
    off = net(x, z, enabled=False)
    assert torch.equal(off.hazards, out.base)
    torch.testing.assert_close(out.hazards[0], net(x[:1], z[:1]).hazards[0])


def test_closure_and_joint_bound_with_missing_states():
    p = sample()
    p[:, 1, 0, :] = 0
    a = split_pid(p)
    assert a.interaction == 0 and a.signed_root == 0
    with pytest.raises(ValueError):
        FiniteAtomHead(p.sum(-1))
    model = FiniteAtomHead.from_counts(p)
    assert torch.isfinite(model.table().hazards).all()
    with pytest.raises(ValueError):
        model.objective(p)
    assert model.objective(p + 0.5).alignment.max() < 1e-24


def test_random_channel_population_identity_and_entropy():
    rng = torch.Generator().manual_seed(53)
    p = torch.rand(1000, 2, 2, 2, dtype=D, generator=rng)
    p /= p.sum((1, 2, 3), keepdim=True)
    a = split_pid(p)
    assert torch.stack(a[:5]).min() > -1e-12
    torch.testing.assert_close(sum(a[:5]), pid(p).joint, atol=1e-12, rtol=1e-12)
    e, c = p[..., 1], p[..., 0]
    h = (torch.xlogy(e + c, e + c) - torch.xlogy(e, e) - torch.xlogy(c, c)).sum((1, 2))
    torch.testing.assert_close(
        a.interaction * math.log(2), additive_nll(e, c) - h, rtol=1e-10, atol=1e-12
    )


def test_near_endpoint_regression():
    p = torch.tensor(
        [
            3.1411e-25,
            0.34728,
            3.91e-6,
            8.4126e-16,
            0.28997,
            2.0332e-45,
            5.3558e-20,
            0.36275,
        ],
        dtype=D,
    )
    p = p.reshape(2, 2, 2)
    p = p / p.sum()
    e, c = p[..., 1], p[..., 0]
    entropy = (torch.xlogy(e + c, e + c) - torch.xlogy(e, e) - torch.xlogy(c, c)).sum()
    a = split_pid(p)
    assert torch.isfinite(a.interaction)
    assert abs((additive_nll(e, c) - entropy) / math.log(2) - a.interaction) < 1e-11
    assert a.interaction > 0 and a.signed_root > 0
