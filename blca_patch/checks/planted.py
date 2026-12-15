"""Post-hoc controls on known signals, without patient data or model selection."""

import json
from pathlib import Path
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from blca_patch.model import Branch, train, counts
from task6_surv import SupportAtomHead


def create(n, mechanism, g):
    def noise(*shape):
        return torch.randn(*shape, generator=g)

    a, b = (
        torch.tensor([-1.0, -1.0, 1.0, 1.0]).repeat(n // 4),
        torch.tensor([-1.0, 1.0, -1.0, 1.0]).repeat(n // 4),
    )
    if mechanism == "shared":
        b = a
    effect = {"shared": a, "wsi": a, "rna": b, "xor": a * b, "noise": 0 * a}[mechanism]
    true = (0.5 + 0.32 * effect[:, None]).expand(-1, 3).double()
    x = noise(n, 16, 1024)
    z = noise(n, 1577)
    x[:, :, :256] += a[:, None, None] * 1.5
    z[:, :256] += b[:, None] * 1.5
    mass = noise(n, 16).softmax(-1)
    labels = (torch.rand(n, 3, generator=g) < true).double()
    return (x, mass, z), true, labels


def run(mechanism, seed):
    g = torch.Generator().manual_seed(seed)
    features, _, y = create(160, mechanism, g)
    test, q, _ = create(320, mechanism, g)
    a, m, z = features
    mu = (m[:, :, None] * a).sum(1).mean(0)
    sd = (m[:, :, None] * (a - mu).square()).sum(1).mean(0).sqrt()
    moments = (mu, sd, z.mean(0), z.std(0, unbiased=False))
    w = torch.ones_like(y)
    net, target = Branch.start(moments, features, y, w)
    ref = torch.full_like(q, 0.5)
    out = {}
    for arm in ("full", "additive"):
        fit, _ = train(net, target, features, w * 0.5, y, w, arm)
        with torch.no_grad():
            pred = fit(test, ref, arm)
            out[arm] = float(
                F.binary_cross_entropy(q.new_full(q.shape, 0.5), q)
                - F.binary_cross_entropy(pred, q)
            )
            if arm == "full":
                u, v, _ = fit.encode(test)
                # Use exact conditional probabilities instead of test labels.
                table = SupportAtomHead.from_counts(
                    counts(u, v, q, torch.ones_like(q)), pseudo=0.0
                )
                out["bits"] = table.target().bits.mean(0).tolist()
    return out


def main():
    torch.set_num_threads(1)
    torch.manual_seed(61024)
    report = {}
    with threadpool_limits(limits=1):
        for case in ("shared", "wsi", "rna", "xor", "noise"):
            runs = [run(case, i) for i in (61025, 61026, 61027)]
            report[case] = {
                k: torch.tensor([r[k] for r in runs], dtype=torch.double)
                .mean(0)
                .tolist()
                for k in runs[0]
            }
            print(case, report[case], flush=True)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
