"""The wrapper must fit only on its declared rows and serialize the decision."""

import io
import pytest
import torch

from task6_surv import GuardedOverlay, InteractionOverlay


def sample(device="cpu"):
    rows = torch.arange(96, device=device)
    x = (rows % 2).double()
    z = (rows // 2 % 2).double()
    fold = rows // 4 % 3
    inner = rows // 12 % 4
    y = (x != z).double()[:, None].expand(-1, 2).clone()
    w = torch.ones_like(y)
    w[::7, 1] = 0
    y[w == 0] = float("nan")
    return x, z, fold, inner, y, w


def callback(y, w, log):
    def predict(tr, te):
        assert torch.is_grad_enabled()
        assert not torch.isin(tr, te).any()
        log.append((tr.clone(), te.clone()))
        return torch.full_like(y[te], 0.5), y[te], w[te]

    return predict


@pytest.mark.parametrize("reverse", [False, True])
def test_selection_and_transport(reverse):
    x, z, f, inner, y, w = sample()
    if reverse:
        y[f == 0] = 1 - y[f == 0]
    calls = []
    g = GuardedOverlay(2)
    a = g.fit(x, z, f, callback(y, w, calls), inner_fold=inner, cuts=(0.5, 0.5))
    assert len(calls) == 7
    assert all(not (f[i] == 0).any() for pair in calls[:4] for i in pair)
    assert (f[calls[4][1]] == 0).all()
    assert all(len(tr) + len(te) == len(f) for tr, te in calls[4:])
    assert a.selection_n == 32 and a.enabled == (not reverse)
    assert (a.gain > a.se) == a.enabled
    b = torch.full_like(y, 0.5)
    manual = InteractionOverlay(2)
    manual.fit(x, z, b, y, w, cuts=(0.5, 0.5))
    assert torch.equal(g(x, z, b, enabled=True), manual(x, z, b))
    assert torch.equal(g(x, z, b), manual(x, z, b, enabled=a.enabled))
    assert torch.equal(g(x, z, b, enabled=False), b)
    assert all(v.numel() < len(y) for v in g.state_dict().values())
    buf = io.BytesIO()
    torch.save(g.state_dict(), buf)
    buf.seek(0)
    reloaded = GuardedOverlay(2)
    reloaded.load_state_dict(torch.load(buf, weights_only=True))
    assert torch.equal(reloaded(x[:1], z[:1], b[:1]), g(x, z, b)[:1])


def test_zero_evidence_and_unsupported_fallback():
    x, z, f, _, y, w = sample()
    x.zero_()
    g = GuardedOverlay(2)
    a = g.fit(x, z, f, callback(y, w, []))
    assert (a.gain, a.se, a.enabled) == (0.0, 0.0, False)
    assert not a.final.supported.any()
    b = torch.full((len(y), 2), 0.27, dtype=torch.float32)
    assert torch.equal(g(x, z, b), b)


@pytest.mark.parametrize(
    "bad",
    ["fold", "subset", "selector", "gradients", "mask", "misshapen", "nan", "partial"],
)
def test_invalid_fit_cannot_be_enabled(bad):
    x, z, f, inner, y, w = sample()
    g = GuardedOverlay(2)
    if bad == "fold":
        f = f.double()
    if bad == "subset":
        inner[:] = 0
    if bad == "selector":
        f += 1
    if bad == "mask":
        w[f == 0] = 0

    def predict(tr, te):
        b = torch.full_like(y[te], 0.25)
        if bad == "gradients":
            b.requires_grad_()
        if bad == "misshapen":
            b = b[:, :1]
        if bad == "nan":
            b[0, 0] = float("nan")
        target = y[te]
        if bad == "partial" and len(tr) + len(te) < len(y):
            target = 1 - target
        return b, target, w[te]

    with pytest.raises((TypeError, ValueError)):
        g.fit(x, z, f, predict, inner_fold=inner)
    with pytest.raises(RuntimeError):
        g(x, z, torch.full_like(y, 0.5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_guard_gpu_selection():
    x, z, f, inner, y, w = sample("cuda")
    g = GuardedOverlay(2).cuda()
    fit = g.fit(x, z, f, callback(y, w, []), inner_fold=inner)
    assert fit.enabled
    b = torch.full_like(y, 0.5)
    assert (g(x, z, b)[x == z] < 0.5).all()
