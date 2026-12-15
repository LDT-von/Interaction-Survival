import torch
from study.mixed import run
from task6_surv import retention_loss, soft_pid


def test_analytic_mixed_law_training():
    out = run()
    assert out["max_error_bits"] < 0.001
    assert min(out["retained"]) > 0.05


def test_retention_backprop_and_weighting():
    gen = torch.Generator().manual_seed(172)
    s, t = [
        torch.rand(25, 2, dtype=torch.double, generator=gen, requires_grad=True) for _ in range(2)
    ]
    y = torch.randint(0, 2, (25, 2), generator=gen).double()
    w = torch.rand(25, 2, dtype=torch.double, generator=gen)
    w[0] = 0
    y[0] = torch.nan
    p = soft_pid(s, t, y, w)
    v = retention_loss(s, t, y, w)
    torch.testing.assert_close(v, -(w * (p.ix + p.iz + p.joint)).sum() / w.sum())
    v.backward()
    for x in (s, t):
        assert x.grad.isfinite().all() and x.grad.abs().max() > 0
        assert (x.grad[0] == 0).all()
