import io
import pytest
import torch

from task6_surv import (
    FiniteAtomHead,
    InteractionOverlay,
    alignment_loss,
    conditional_evidence,
    fit_conditional,
    observed_counts,
    soft_counts,
    soft_pid,
    split_pid,
    encoding_audit,
    conditional_loss,
)

D = torch.float64


def test_patient_counts_right_open_and_cumulative():
    x = torch.tensor([0, 0, 1, 1, 0, 1])
    z = torch.tensor([0, 1, 0, 1, 1, 1])
    time = torch.tensor([0, 2, 2, 3, 4, 6])
    event = torch.tensor([1, 0, 1, 0, 1, 1])
    obs = observed_counts(x, z, time, event, torch.tensor([0, 2, 4, 6]))
    assert obs.events.sum((1, 2)).tolist() == [1, 1, 1]
    assert obs.controls.sum((1, 2)).tolist() == [5, 2, 1]
    assert obs.unknown.sum((1, 2)).tolist() == [0, 2, 2]
    assert obs.unknown[:, 0, 1].tolist() == [0, 1, 1]
    assert torch.isfinite(conditional_evidence(*obs).log_e)
    for bad in (
        torch.tensor([0, 0, 0]),
        torch.tensor([0.0, 2.0, float("inf")]),
        torch.tensor([1, 2]),
    ):
        with pytest.raises(ValueError):
            observed_counts(x, z, time, event, bad)
    with pytest.raises(ValueError):
        observed_counts(x + 0.5, z, time, event, torch.tensor([0, 1]))


def test_soft_counts_and_external_encoder_alignment():
    rng = torch.Generator().manual_seed(37)
    u, v = torch.rand((2, 20, 2), generator=rng, dtype=D)
    y = torch.randint(0, 2, u.shape, generator=rng, dtype=D)
    w = torch.rand(u.shape, generator=rng, dtype=D)
    y[0, 0] = float("nan")
    w[0, 0] = 0
    ref = soft_counts((u > 0.3).double(), (v > 0.5).double(), y, w)
    u.requires_grad_()
    v.requires_grad_()
    counts = soft_counts(u, v, y, w)
    torch.testing.assert_close(counts.sum((-3, -2, -1)), w.sum(0))
    a = alignment_loss(u, v, y, w, ref)
    p = soft_pid(u, v, y, w)
    torch.testing.assert_close(
        a.predicted.interaction + a.predicted.additive_synergy, p.synergy
    )
    assert a.by_coordinate.shape == (2, 5)
    a.loss.backward()
    assert all(torch.isfinite(x.grad).all() and x.grad.norm() > 0 for x in (u, v))
    with pytest.raises(ValueError):
        alignment_loss(u, v, y, w, counts)


def test_atom_checkpoint_roundtrip():
    data = torch.arange(1, 25, dtype=D).reshape(3, 2, 2, 2)
    h = FiniteAtomHead.from_counts(data)
    stream = io.BytesIO()
    torch.save(h.state_dict(), stream)
    stream.seek(0)
    b = FiniteAtomHead(torch.ones(3, 2, 2))
    b.load_state_dict(torch.load(stream, weights_only=True))
    a = torch.linspace(0.0, 1.0, 36, dtype=D).reshape(12, 3)
    torch.testing.assert_close(h(a, a).hazards, b(a, a).hazards)
    assert torch.equal(h(a, a, enabled=False).hazards, h(a, a).base)
    assert torch.equal(h(a, a).survival, (1.0 - h(a, a).hazards).cumprod(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_device_parity_new_modules():
    gen = torch.Generator().manual_seed(7191)
    data = torch.rand(5, 2, 2, 2, generator=gen, dtype=D) + 0.2
    k = torch.rand(5, 2, 3, generator=gen, dtype=D)
    e = torch.randint(1, 34, (1, 2, 2), generator=gen)
    c = torch.randint(1, 34, (1, 2, 2), generator=gen)
    m = torch.ones_like(e)
    w = torch.ones((80, 3), dtype=D)
    x, z = torch.rand((2, 80), generator=gen, dtype=D)
    b = torch.rand((80, 3), generator=gen, dtype=D) * 0.8 + 0.1
    y = (b > 0.5).double()

    def exercise(device):
        p, u, a, d, f, s, t, r, target, q = [
            v.to(device) for v in (data, k, e, c, m, x, z, b, y, w)
        ]
        model = FiniteAtomHead.from_counts(p)
        theta = fit_conditional(a, d, f).requires_grad_()
        loss = conditional_loss(theta, a, d, f).sum()
        loss.backward()
        ev = conditional_evidence(a, d, f)
        head = InteractionOverlay(3).to(device)
        info = head.fit(s, t, r, target, q)
        return [
            split_pid(p).targets(),
            encoding_audit(p, u, u).overlap,
            model.table().hazards,
            theta,
            theta.grad,
            ev.log_e,
            info.theta,
            head(s, t, r),
        ]

    for cpu, cuda in zip(exercise("cpu"), exercise("cuda")):
        torch.testing.assert_close(cpu, cuda.cpu(), rtol=1e-8, atol=1e-10)
