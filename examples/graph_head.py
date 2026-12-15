"""Two separate encoders, one finite head, independent calibration, no patient data."""

import json
import torch
from torch import nn
from torch.nn import functional as F
from task6_surv import (
    SupportAtomHead,
    calibrate_binary_counts,
    fit_cycle_policy,
    cycle_threshold,
)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(5208)
    # One binary horizon, three states per side. The training labels are
    # independent of the calibration draws below.
    truth = torch.tensor(
        [[0.85, 0.15, 0.5], [0.5, 0.85, 0.15], [0.15, 0.5, 0.85]], dtype=torch.double
    )
    event = torch.binomial(torch.full_like(truth, 128), truth)
    c = torch.stack((128 - event, event), -1)[None]
    fitted = SupportAtomHead.from_counts(c)
    target = fitted.target()
    head = SupportAtomHead(c.sum(-1))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.06)
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        obj = head.objective(target)
        obj.loss.backward()
        optimizer.step()

    # Soft categorical encoders can be optimized by an ordinary patient loss.
    left = nn.Linear(5, 3)
    right = nn.Linear(7, 3)
    x = torch.randn(50, 1, 5)
    z = torch.randn(50, 1, 7)
    y = torch.randint(0, 2, (50, 1)).double()
    left_code = left(x).softmax(-1)
    right_code = right(z).softmax(-1)
    head.zero_grad(set_to_none=True)
    risk = head.forward_soft(left_code, right_code)[0]
    F.binary_cross_entropy(risk, y).backward()
    norms = [
        float(p.grad.norm())
        for p in (left.weight, right.weight, head.main, head.interaction)
    ]
    assert min(norms) > 0

    # For calibrated hard-state predictions, freeze direction before labels.
    mass = c.sum(-1)[0]
    grid = head.requires_grad_(False).table()
    b = grid.additive.reshape(3, 3)
    h = grid.hazards.reshape(3, 3)
    pressure = 0.15
    lo = (1 - pressure) * h
    policy = fit_cycle_policy(mass, b, lo, lo + pressure)
    assert policy.gap < 1e-8
    known = torch.binomial(torch.full_like(truth, 256), torch.full_like(truth, 0.90))
    e = torch.binomial(known, truth)
    cal = calibrate_binary_counts(
        b, policy.hazards, e, known - e, 256 - known, centering="common"
    )
    head.set_hazards_(cal.hazards.reshape(1, -1))
    xcode = torch.tensor([[0], [1], [2]])
    zcode = torch.tensor([[0], [2], [0]])
    pred = head(xcode, zcode)
    assert torch.equal(head(xcode[:1], zcode[:1])[0], pred[0][:1])
    assert torch.equal(head(xcode, zcode, enabled=False)[0], pred[2])
    assert torch.allclose(
        head.table().hazards, cal.hazards.reshape(1, -1), atol=1e-10, rtol=0
    )
    return dict(
        dimension=head.dimension,
        encoder_and_head_gradients=norms,
        design_threshold=cycle_threshold(mass, b, h).fraction,
        design_box_gain=policy.lower,
        optimizer_gap=policy.gap,
        calibration_weight=float(cal.weight),
        bits=head.table().bits[0].tolist(),
        batch_invariant=True,
    )


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
