"""Exact oracle cases, source symmetry and differentiability for the binary PID."""

import numpy as np
import pytest
import torch

from task6_surv.pid import PID, pid, soft_pid
from study.verify_math import check, entropy, envelope, information


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MIXED = [[[43, 2], [27, 28]], [[2, 3], [3, 42]]]


def cases():
    i, j = torch.meshgrid(torch.arange(2), torch.arange(2), indexing="ij")
    bits = torch.eye(2, dtype=torch.double)
    return torch.stack(
        (
            bits[:, :, None] * bits[i],
            bits[i],
            bits[j],
            bits[i ^ j],
            torch.ones(2, 2, 2, dtype=torch.double),
            bits[i * 0],
            bits[i * 0 + 1],
        )
    )


def atoms(report):
    return torch.stack(report[:4], dim=-1)


def identities(report):
    r, u, v, s = report[:4]
    assert isinstance(report, PID)
    assert torch.isfinite(torch.stack(report)).all()
    assert atoms(report).min() >= -1e-12
    for left, right in (
        (r + u, report.ix),
        (r + v, report.iz),
        (r + u + v, report.union),
        (r + u + v + s, report.joint),
        (s, report.joint - report.union),
    ):
        torch.testing.assert_close(left, right, rtol=0, atol=2e-13)


@pytest.mark.parametrize("device", DEVICES)
def test_known_pure_counts_and_tie_gradients(device):
    p = cases().to(device).requires_grad_()
    expected = torch.eye(len(p), 4, dtype=p.dtype, device=device)
    got = pid(p)
    identities(got)
    torch.testing.assert_close(atoms(got), expected, rtol=0, atol=1e-14)
    torch.stack(got).sum().backward()
    assert torch.isfinite(p.grad).all()
    padded = torch.nn.functional.pad(p.detach(), (0, 0, 1, 3, 2, 0)).requires_grad_()
    report = pid(padded)
    torch.testing.assert_close(atoms(report), expected, rtol=0, atol=1e-14)
    torch.stack(report).sum().backward()
    assert torch.isfinite(padded.grad).all()


def test_mixed_gradcheck_and_matched_primal():
    p = torch.tensor(MIXED, dtype=torch.float64, requires_grad=True)
    got = pid(p)
    assert got.union.ndim == 0
    assert min(got[:4]) > 0.05
    assert abs(got.ix - got.iz) < 1e-12
    assert got.union.item() == pytest.approx(1 - (2 * entropy(0.1) + 1) / 3, abs=1e-13)
    expected, gap = check(np.asarray(MIXED) / 150)
    np.testing.assert_allclose(atoms(got).detach().numpy(), expected, atol=2e-13)
    assert gap < 1e-10 and torch.autograd.gradcheck(pid, p)
    torch.testing.assert_close(pid(p.detach().int()), got)


@pytest.mark.parametrize("shape", [(2, 2), (1, 1), (1, 5), (3, 4), (5, 2), (6, 7)])
@pytest.mark.parametrize("device", DEVICES)
def test_batched_reference_and_symmetries(shape, device):
    rng = np.random.default_rng(2026)
    examples = rng.dirichlet(np.ones(2 * np.prod(shape)), 12).reshape(3, 4, *shape, 2)
    p = torch.tensor(examples, device=device, requires_grad=True)
    report = pid(p)
    identities(report)
    assert report.ix.shape == (3, 4)
    assert report.joint.device == p.device
    for i, j in np.ndindex(3, 4):
        table = examples[i, j]
        t, w = envelope(table.sum(1), table.sum(0))
        ix, iz = information(table.sum(1)), information(table.sum(0))
        joint = information(table)
        union = entropy(table[..., 1].sum()) - w @ entropy(t)
        np.testing.assert_allclose(
            [float(x[i, j]) for x in report[4:]],
            [ix, iz, joint, union],
            rtol=0,
            atol=2e-12,
        )
    swapped = pid(p.transpose(-3, -2))
    torch.testing.assert_close(
        atoms(report), atoms(swapped)[..., [0, 2, 1, 3]], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        report, pid(p.flip((-3, -2, -1)) * 47), rtol=0, atol=1e-12
    )
    report.union.sum().backward()
    assert torch.isfinite(p.grad).all()


def test_rectangular_gradcheck_and_binary_reduction():
    gen = torch.Generator().manual_seed(56)
    p = torch.rand(3, 4, 2, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(pid, p)
    p = torch.rand(200, 2, 2, 2, generator=gen, dtype=torch.float64, requires_grad=True)
    fast = pid(p)
    # Split one state without changing its posterior. This forces the
    # general envelope path while retaining the two-state mathematical answer.
    duplicate = torch.cat((0.25 * p[:, :1], 0.75 * p[:, :1], p[:, 1:]), 1)
    torch.testing.assert_close(pid(duplicate), fast, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_soft_gates_mask_and_gradients(device):
    rng = np.random.default_rng(50)
    data = rng.uniform(0.1, 0.9, (4, 16, 3))
    x, z, y, w = (torch.tensor(v, device=device) for v in data)
    x.requires_grad_()
    z.requires_grad_()
    y = y.round()
    w[:3, 0] = 0
    y[:3, 0] = torch.nan
    report = soft_pid(x, z, y, w)
    identities(report)
    assert report.shared.shape == (3,)
    p = torch.einsum(
        "nti,ntj,ntk,nt->tijk",
        torch.stack((1 - x, x), 2),
        torch.stack((1 - z, z), 2),
        torch.nn.functional.one_hot(y.nan_to_num().long(), 2).double(),
        w,
    )
    torch.testing.assert_close(report, pid(p), atol=1e-12, rtol=0)
    torch.testing.assert_close(report, soft_pid(x, z, y, w * 14), atol=1e-12, rtol=0)
    report.synergy.sum().backward()
    for g in (x.grad, z.grad):
        assert torch.isfinite(g).all() and g.abs().max() > 1e-8
        assert not g[:3, 0].any()
    if device == "cpu":
        assert torch.autograd.gradcheck(
            lambda a, b: soft_pid(a, b, y, w), (x, z), fast_mode=True
        )


def test_soft_pid_exact_xor_and_empty_high_state():
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).T
    b = torch.tensor([[0.0, 1.0, 0.0, 1.0]]).T
    y = (a != b).float()
    result = soft_pid(a, b, y, torch.ones_like(y))
    assert result.synergy.item() == pytest.approx(1.0)
    result = soft_pid(a, b * 0, a, torch.ones_like(y))
    assert result.unique_x.item() == pytest.approx(1.0)
    torch.testing.assert_close(
        atoms(soft_pid(a * 0, b * 0, y, torch.ones_like(y))),
        torch.zeros(1, 4, dtype=torch.float64),
    )


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(2, 2, 2),
        torch.ones(2, 2, 3),
        torch.ones(2, 2),
        -torch.ones(2, 2, 2),
        torch.full((2, 2, 2), torch.nan),
        torch.full((2, 2, 2), torch.inf),
        torch.stack((torch.zeros(2, 2, 2), torch.ones(2, 2, 2))),
    ],
)
def test_invalid_masses(bad):
    with pytest.raises(ValueError):
        pid(bad)


def test_soft_input_contract():
    a = torch.ones(4, 3)
    for inputs in (
        (a[:1], a, a, a),
        (a * 2, a, a, a),
        (a, -a, a, a),
        (a, a, a * 2, a),
        (a, a, a, -a),
        (a, a, a, 0 * a),
        (a, a, a, a * torch.nan),
        (a, a, a.clone().requires_grad_(), a),
        (a, a, a, a.clone().requires_grad_()),
    ):
        with pytest.raises(ValueError):
            soft_pid(*inputs)
