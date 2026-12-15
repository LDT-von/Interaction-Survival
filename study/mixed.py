"""Finite-support recovery, not a generalization experiment."""

import json
from pathlib import Path

import torch
from task6_surv import Task6Head, main_loss, pid, soft_pid, retention_loss


def run():
    counts = torch.tensor([[[43, 2], [27, 28]], [[2, 3], [3, 42]]])
    x, z, y = torch.cartesian_prod(*[torch.arange(2)] * 3).T.double().unsqueeze(-1)
    w = counts.flatten().double()[:, None]
    truth = pid(counts)
    head = Task6Head.fit(x, z, y, w)
    c = head.codes(x, z)
    main = main_loss(*c[:4], *head.references(x, z), y, w)
    signals = [
        main.common.shared,
        main.pathology.unique_x,
        main.rna.unique_z,
        soft_pid(c.sx, c.sz, y, w).synergy,
    ]
    # Recover information on a single pair of codes. No atom labels as input.
    slope = torch.nn.Parameter(torch.tensor([0.31, -0.51], dtype=torch.double))
    bias = torch.nn.Parameter(torch.zeros_like(slope))

    def codes():
        return tuple(((v * 2 - 1) * slope[j] + bias[j]).sigmoid() for j, v in enumerate([x, z]))

    def atoms(p):
        return torch.stack(p[:4]).detach().flatten()

    before = atoms(soft_pid(*codes(), y, w))
    opt = torch.optim.Adam([slope, bias], lr=0.2)
    for _ in range(350):
        opt.zero_grad(set_to_none=True)
        loss = retention_loss(*codes(), y, w)
        loss.backward()
        opt.step()
    after = atoms(soft_pid(*codes(), y, w))
    error = float((after - atoms(truth)).abs().max())
    assert error < 0.003
    return dict(
        protocol="Known distribution with 8 support rows. Fitted and evaluated on that law, no holdout.",
        order=["R", "Ux", "Uz", "S"],
        target=atoms(truth).tolist(),
        start=before.tolist(),
        retained=after.tolist(),
        max_error_bits=error,
        separate_branches_not_one_pid=[float(v.item()) for v in signals],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_suffix(".json").write_text(report + "\n", encoding="utf-8")
    print(report)
