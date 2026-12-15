"""Supervised synthetic experiments. Independent binary targets share a tensor axis, not a timeline."""

import json
from pathlib import Path
import torch
from task6_surv import Task6Head, main_loss, soft_pid, stratified_synergy

NAMES = ("shared", "only_x", "only_z", "xor", "noise", "mixture")
ARMS = {
    "full": {},
    "raw_reward": {"stratified": False},
    "no_removal": {"removal": 0.0},
    "no_pid": {"pid_weight": 0.0, "info": 0.0},
    "supervised": {"pid_weight": 0.0, "info": 0.0, "removal": 0.0, "gain": 0.0},
}


def cohort(n, seed):
    rng = torch.Generator().manual_seed(seed)
    v = torch.randint(0, 2, (n, 6), generator=rng).double()
    x, z = v[:, [0, 1, 3]], v[:, [0, 2, 4]]
    xor = (v[:, 3] + v[:, 4]) % 2
    targets = torch.stack([v[:, 0], v[:, 1], v[:, 2], xor, v[:, 5]], 1)
    # Independent label flips. The last experiment has both main and interaction effects.
    noisy = (targets + (torch.rand(n, 5, generator=rng) < 0.04)) % 2
    prob = 0.5 + 0.07 * (2 * (targets[:, :3].sum(1)) - 3) + 0.23 * (2 * xor - 1)
    mixture = (torch.rand(n, generator=rng) < prob).double()
    return x, z, torch.column_stack([noisy, mixture])


def nll(p, y):
    return torch.nn.functional.binary_cross_entropy(p, y, reduction="none").mean(0)


@torch.no_grad()
def measure(head, data):
    x, z, y = data
    pred = head(x, z)
    c = head.codes(x, z)
    m = main_loss(*c[:4], *head.references(x, z), y)
    pair = soft_pid(c.sx, c.sz, y, torch.ones_like(y))
    within = stratified_synergy(c.sx, c.sz, pred.base, y)
    base = nll(pred.base, y)
    full = nll(pred.hazards, y)
    # A predeclared stress test: the relation for XOR alone reverses after training.
    flipped = 1 - y[:, 3]
    return dict(
        R=m.common.shared,
        Ux=m.pathology.unique_x,
        Uz=m.rna.unique_z,
        S=pair.synergy,
        S_within=within,
        base_nll=base,
        full_nll=full,
        gain=base - full,
        rms_shift=pred.shift.square().mean(0).sqrt(),
        flipped_xor_gain=nll(pred.base[:, 3], flipped) - nll(pred.hazards[:, 3], flipped),
    )


def run():
    seeds = [21, 32, 43, 54, 65]
    out = dict(
        protocol="Parallel binary targets. Independent draws of patients from the same finite support. No tuning on test samples. Four percent flips on first five columns.",
        n_train=768,
        n_test=2048,
        seeds=seeds,
        columns=NAMES,
        note="R, Ux, Uz, S are from distinct learned codes and must not be added. Gain is base NLL minus full NLL in nats.",
        results={},
    )
    for name, kw in ARMS.items():
        rows = []
        for seed in seeds:
            head = Task6Head.fit(*cohort(768, 1000 + seed), seed=seed, **kw)
            row = measure(head, cohort(2048, 2000 + seed))
            assert all(torch.isfinite(val).all() for val in row.values())
            rows.append(row)
        values = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
        mean = {k: v.mean(0).tolist() for k, v in values.items()}
        out["results"][name] = dict(
            options=kw, mean=mean, by_seed={k: v.tolist() for k, v in values.items()}
        )
        print(
            name,
            {k: [round(a, 4) for a in mean[k]] for k in ("R", "Ux", "Uz", "S", "gain")},
            flush=True,
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = run()
    Path(__file__).with_name("synthetic.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
