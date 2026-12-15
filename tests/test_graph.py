"""Known-answer support, identifiability, gradient and installation checks."""

import io
import math

import pytest
import torch

from task6_surv import SupportAtomHead, pid, split_pid


D = torch.float64


def draw(mask, n=4):
    mask = torch.as_tensor(mask, dtype=D)
    uniform = torch.rand(
        (n, *mask.shape, 2), dtype=D, generator=torch.Generator().manual_seed(491)
    )
    return (uniform + 0.1) * mask[None, :, :, None]


@pytest.mark.parametrize(
    "mask,components,dimension",
    [
        ([[0, 0, 0], [0, 1, 0]], 1, 0),
        ([[1, 1, 0], [0, 1, 1]], 1, 0),
        ([[1, 1, 0], [0, 1, 1], [1, 0, 1]], 1, 1),
        ([[1, 1, 0], [1, 1, 0], [0, 0, 1]], 2, 1),
        ([[1, 1, 1], [1, 1, 1], [1, 1, 1]], 1, 4),
        (
            [
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1, 1],
            ],
            2,
            4,
        ),
    ],
)
def test_graph_dimensions(mask, components, dimension):
    counts = draw(mask)
    model = SupportAtomHead.from_counts(counts, pseudo=0)
    assert model.n_components == components
    assert model.dimension == dimension
    assert model.main.numel() + model.interaction.numel() == len(counts) * sum(
        map(sum, mask)
    )
    full = pid(counts)
    grid = model.table()
    assert grid.root.shape == (4, dimension)
    assert torch.allclose(grid.bits[:, :3], torch.stack(full[:3], -1), atol=1e-12)
    assert torch.allclose(grid.bits.sum(-1), full.joint, atol=1e-12)
    assert torch.allclose(grid.bits[:, -1], grid.root.square().sum(-1), atol=1e-12)
    assert torch.allclose(grid.bits[:, 3:].sum(-1), full.synergy, atol=1e-12)
    c = counts[:, model.lookup >= 0]
    assert torch.allclose(grid.hazards, c[..., 1] / c.sum(-1), atol=1e-12)
    empty = torch.zeros_like(counts[..., 0])
    empty[:, model.lookup >= 0] = model.mass * (grid.hazards - grid.additive)
    assert empty.sum(-1).abs().max() < 1e-14 and empty.sum(-2).abs().max() < 1e-14
    assert torch.allclose(
        torch.logit(grid.additive),
        grid.common_logit + grid.x_logit + grid.z_logit,
        atol=1e-12,
    )
    group = model.design[:, :, :components]
    for effect in (grid.x_logit, grid.z_logit):
        assert (group * (effect * model.mass).unsqueeze(-1)).sum(1).abs().max() < 1e-13
    target = model.target()
    with torch.no_grad():
        model.interaction.zero_()
    assert torch.equal(model.table().bits[:, :4], target.bits[:, :4])
    assert torch.equal(model.table().hazards, grid.additive)
    model.set_root_(target.root)
    assert torch.allclose(model.table().hazards, target.hazards, atol=1e-12, rtol=0)
    assert model.objective(target).alignment.abs().max() < 1e-20


def test_exact_2x2_direction_compatibility():
    c = draw([[1, 1], [1, 1]], n=30)
    ref = split_pid(c)
    g = SupportAtomHead.from_counts(c, pseudo=0).table()
    assert torch.allclose(g.root[:, 0], ref.signed_root, atol=1e-12, rtol=0)
    assert torch.allclose(g.bits, torch.stack(ref[:5], -1), atol=1e-12, rtol=0)


def test_zero_derivative_dimension_and_directed_target():
    c = draw([[1] * 3] * 3, n=1)
    model = SupportAtomHead(c.sum(-1))
    target = SupportAtomHead.from_counts(c, pseudo=0).target()
    g = model.table()
    deriv = torch.stack(
        [
            torch.autograd.grad(v, model.interaction, retain_graph=True)[0][0]
            for v in g.root.flatten()
        ]
    )
    assert int(torch.linalg.matrix_rank(deriv)) == model.dimension == 4
    m = model.mass[0]
    q = g.additive[0]
    w = 1 / (2 * math.log(2) * m * q * (1 - q) * len(m) ** 2)
    expected = model.basis.T @ torch.diag(w) @ model.basis
    assert torch.allclose(deriv.T @ deriv, expected, atol=1e-12, rtol=1e-12)
    grad_scalar = torch.autograd.grad(
        (g.bits[:, -1] - target.bits[:, -1]).square().sum(),
        model.interaction,
        retain_graph=True,
    )[0]
    grad_vector = torch.autograd.grad(
        (g.root - target.root).square().sum(), model.interaction
    )[0]
    assert (grad_scalar == 0).all() and grad_vector.norm() > 0
    assert torch.allclose(grad_vector, -2 * target.root @ deriv)


def test_autograd_central_difference_and_trained_risk():
    counts = draw([[1, 1, 1], [0, 1, 1], [1, 1, 1]], n=2)
    target = SupportAtomHead.from_counts(counts, pseudo=0).target()
    model = SupportAtomHead(counts.sum(-1))
    rng = torch.Generator().manual_seed(765)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=rng, dtype=D) * 0.45)
    loss = model.objective(target).loss
    grads = torch.autograd.grad(loss, tuple(model.parameters()))
    with torch.no_grad():
        for p, analytic in zip(model.parameters(), grads):
            direction = torch.randn(p.shape, generator=rng, dtype=D)
            original = p.clone()
            p.copy_(original + direction * 1e-6)
            right = model.objective(target).loss
            p.copy_(original - direction * 1e-6)
            left = model.objective(target).loss
            p.copy_(original)
            assert torch.allclose(
                (right - left) / 2e-6, (analytic * direction).sum(), atol=3e-7, rtol=0
            )
    opt = torch.optim.Adam(model.parameters(), lr=0.07)
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        model.objective(target).loss.backward()
        opt.step()
    assert model.objective(target).loss < loss


def test_exact_off_unknown_pairs_single_and_batch():
    c = draw([[1, 1, 0], [1, 1, 0], [0, 0, 1]], n=2)
    net = SupportAtomHead.from_counts(c, pseudo=0)
    x = torch.tensor([[0, 1], [0, 2], [2, 0]])
    z = torch.tensor([[1, 0], [2, 2], [2, 2]])
    with pytest.raises(ValueError, match="Unsupported"):
        net(x, z)
    fallback = torch.full_like(x, 0.18, dtype=D, requires_grad=True)
    pred = net(x, z, fallback=fallback)
    missing = net.lookup[x, z] < 0
    assert torch.equal(pred[0][missing], fallback[missing])
    assert (pred[3][missing] == 0).all()
    assert torch.equal(net(x, z, fallback=fallback, enabled=False)[0], pred[2])
    assert torch.equal(pred[1], (1 - pred[0]).cumprod(1))
    assert torch.equal(net(x[:1], z[:1])[0], pred[0][:1])
    pred[0].sum().backward()
    assert torch.equal(fallback.grad, missing.double())
    assert net.main.grad.norm() > 0 and net.interaction.grad.norm() > 0
    f = io.BytesIO()
    torch.save(net.state_dict(), f)
    f.seek(0)
    fresh = SupportAtomHead(c.sum(-1))
    fresh.load_state_dict(torch.load(f, weights_only=True))
    assert torch.equal(fresh(x, z, fallback=fallback)[0], pred[0])
    with pytest.raises(ValueError):
        net(x.double(), z, fallback=fallback)
    with pytest.raises(ValueError):
        net(-1 - x, z, fallback=fallback)
    with pytest.raises(ValueError):
        net(x, z, fallback=fallback * 10)


def test_counts_smoothing_preserves_only_observed_exposures():
    c = torch.tensor([[[[1, 0], [0, 0]], [[3, 7], [0, 4]]]])
    net = SupportAtomHead.from_counts(c)
    assert net.dimension == 0 and net.lookup[0, 1] == -1
    assert torch.allclose(net.mass, torch.tensor([[1.0, 10.0, 4.0]], dtype=D) / 15)
    assert torch.allclose(
        net.table().hazards, torch.tensor([[0.25, 7.5 / 11, 4.5 / 5]], dtype=D)
    )
    with pytest.raises(ValueError):
        SupportAtomHead.from_counts(c, pseudo=0)


def test_invalid_or_incompatible_input():
    counts = draw([[1, 1], [1, 1]], n=2)
    model = SupportAtomHead.from_counts(counts, pseudo=0)
    target = model.target()
    bad = counts.clone()
    bad[1, 1, 1] = 0
    for t in (
        bad,
        -counts,
        0 * counts,
        counts * math.nan,
        counts[..., 0],
        counts.clone().requires_grad_(),
    ):
        with pytest.raises(ValueError):
            SupportAtomHead.from_counts(t)
    with pytest.raises(ValueError):
        model.objective(target._replace(mass=target.mass.flip(1)))
    with pytest.raises(ValueError):
        model.objective(target._replace(root=target.root.clone().requires_grad_()))
    with pytest.raises(ValueError):
        model.objective(target, weights=(1.0,) * 4)
    with pytest.raises(ValueError):
        model.objective(target, additive_weight=-1)
    for bad_root in (
        target.root * math.nan,
        torch.ones_like(target.root) * 3,
        target.root[:, :0],
    ):
        with pytest.raises(ValueError):
            model.set_root_(bad_root)
        assert torch.equal(model.table().hazards, target.hazards)
    with pytest.raises(TypeError):
        model.float().table()


def test_tiny_root_and_skew_mass_are_recoverable():
    m = torch.tensor([[[1.0, 2.0, 4.0], [1e-5, 0.002, 0.1]]], dtype=D)
    net = SupportAtomHead(m)
    root = torch.tensor([[1e-14, -4e-14]], dtype=D)
    net.set_root_(root)
    assert torch.allclose(net.table().root, root, rtol=1e-10, atol=1e-28)
    assert net.table().bits[0, -1] > 0
    net.set_root_(torch.zeros_like(root))
    assert net.interaction.abs().max() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_support_gradient_and_inverse():
    counts = draw([[1, 1, 0], [1, 1, 1], [0, 1, 1]], n=2)
    target = SupportAtomHead.from_counts(counts.cuda()).target()
    model = SupportAtomHead(counts.sum(-1)).cuda()
    model.objective(target).loss.backward()
    assert model.main.grad.norm() > 0 and model.interaction.grad.norm() > 0
    fitted = SupportAtomHead.from_counts(counts).cuda()
    fitted.set_root_(target.root)
    assert torch.allclose(fitted.table().hazards, target.hazards, atol=1e-11, rtol=0)


def test_soft_two_encoder_gradients_and_off_support():
    c = draw([[1, 1, 0], [1, 1, 0], [0, 0, 1]], n=2)
    model = SupportAtomHead.from_counts(c, pseudo=0)
    x = torch.tensor([[0, 1], [1, 2]])
    z = torch.tensor([[1, 0], [0, 2]])
    one = torch.nn.functional.one_hot
    assert torch.equal(
        model(x, z)[0], model.forward_soft(one(x, 3).double(), one(z, 3).double())[0]
    )
    a, b = [torch.randn(5, 2, 3, requires_grad=True) for _ in range(2)]
    x, z = a.softmax(-1), b.softmax(-1)
    with pytest.raises(ValueError, match="leave the support"):
        model.forward_soft(x, z)
    fallback = torch.full((5, 2), 0.3, requires_grad=True)
    out = model.forward_soft(x, z, fallback=fallback)
    assert torch.equal(
        model.forward_soft(x, z, fallback=fallback, enabled=False)[0], out[2]
    )
    grad = torch.autograd.grad(
        out[0].sum(), (a, b, model.main, model.interaction, fallback)
    )
    assert all(v.isfinite().all() and v.norm() > 0 for v in grad)
    with pytest.raises(ValueError):
        model.forward_soft(x * 0.9, z, fallback=fallback)
