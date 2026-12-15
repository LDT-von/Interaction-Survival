"""Fixed-support experiment with no supplied additive predictor or latent bits."""

import itertools
import math

import torch
from threadpoolctl import threadpool_limits

from task6_surv import SupportAtomHead, calibrate_path_weight, pid
from .evaluate import save


D = torch.float64
SEED = 151229
REPS = 256
STEPS = 180
CALIBRATION = 24
ARMS = ("ce", "ce_add", "aligned")
DESIGNS = (
    ("original", False, 0.39, 24),
    ("crossed", True, 0.39, 24),
    ("weak", True, 0.10, 24),
    ("additive", True, 0.0, 24),
    ("small", True, 0.39, 4),
)


def truth(crossed, strength):
    d, x, z, u, v = torch.tensor(list(itertools.product([-1, 1], repeat=5)), dtype=D).T
    mu = -0.30 + 0.65 * d
    fx = torch.where(d < 0, x, 0.2 * x) if crossed else 0.65 * x
    fz = -torch.where(d < 0, 0.2 * z, z) if crossed else -0.55 * z
    q = (mu + fx + fz).sigmoid()
    p = q + strength * 2 * torch.minimum(q, 1 - q) * u * v
    perm = torch.Generator().manual_seed(81357)
    ix = torch.randperm(8, generator=perm)[((d + 1) * 2 + x + 1 + (u + 1) / 2).long()]
    iz = torch.randperm(8, generator=perm)[((d + 1) * 2 + z + 1 + (v + 1) / 2).long()]
    order = (8 * ix + iz).argsort()
    mask = torch.zeros(8, 8, dtype=torch.bool)
    mask[ix, iz] = True

    def evaluate(prob):
        counts = torch.zeros(8, 8, 2, dtype=D)
        counts[ix, iz] = torch.stack((1 - prob, prob), -1)
        return pid(counts)

    ref = evaluate(q)
    real = evaluate(p)
    atoms = torch.stack((*ref[:4], real.joint - ref.joint))
    return mask, torch.stack((mu, fx, fz, q, p))[:, order], atoms


def draw(mask, p, per_edge, gen):
    y = (torch.rand(REPS, len(p), per_edge, dtype=D, generator=gen) < p[:, None]).sum(
        -1
    )
    counts = torch.zeros(REPS, 8, 8, 2, dtype=D)
    counts[:, mask] = torch.stack((per_edge - y, y), -1).double()
    return counts


def fit(counts, target, arm):
    """No access to the law, ground truth bits, latent states or q."""
    net = SupportAtomHead(counts.sum(-1))
    opt = torch.optim.Adam(net.parameters(), lr=0.085)
    steps = {0, 19, 59, STEPS - 1}
    trace = []
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        result = net.objective(
            target,
            weights=(1.0,) * 5 if arm == "aligned" else (0.0,) * 5,
            additive_weight=float(arm != "ce"),
        )
        # Multiplication cancels the batch average. No optimizer state is
        # shared across repetitions except a common iteration count.
        (REPS * result.loss).backward()
        if step in steps:
            trace.append(
                dict(
                    step=step,
                    full_ce=float(result.full_nll.detach().mean()),
                    alignment=float(result.alignment.detach().sum(-1).mean()),
                    gradient_norms=[
                        float(a.grad.norm(dim=-1).mean())
                        for a in (net.main, net.interaction)
                    ],
                )
            )
        opt.step()
    return net.requires_grad_(False), trace


def ce(p, pred):
    return -(p * pred.log() + (1 - p) * torch.log1p(-pred)).mean(-1)


def average_and_se(v):
    return dict(mean=float(v.mean()), mc_se=float(v.std() / math.sqrt(len(v))))


def describe(ref, pred):
    error = float(((ref - pred).square().mean(-1).sqrt()).mean())
    a = ref - ref.mean()
    b = pred - pred.mean(-1, keepdim=True)
    corr = (a * b).sum(-1) / (a.norm() * b.norm(dim=-1)).clamp_min(1e-30)
    return dict(rmse=error, corr=float(corr.mean()) if a.norm() > 1e-12 else None)


def score(actual, atoms, table, target):
    mu, x, z, q, p = actual
    pred = table.hazards
    base = table.additive
    eta = table.common_logit + table.x_logit + table.z_logit
    full = ce(p, pred)
    initial = ce(p, base)
    counterfactual = {
        "common": table.common_logit - table.common_logit.mean(-1, keepdim=True),
        "x": table.x_logit,
        "z": table.z_logit,
    }
    return dict(
        mean_bits=table.bits.mean(0).tolist(),
        mae_bits=(table.bits - atoms).abs().mean(0).tolist(),
        effects={
            k: describe(t, y)
            for k, t, y in (
                ("common", mu, table.common_logit),
                ("x", x, table.x_logit),
                ("z", z, table.z_logit),
                ("shift", p - q, pred - base),
            )
        },
        remove_in_additive={
            k: float((ce(p, (eta - part).sigmoid()) - initial).mean())
            for k, part in counterfactual.items()
        },
        nll=average_and_se(full),
        base_nll=average_and_se(initial),
        gain=average_and_se(initial - full),
        gain_vs_best_additive=average_and_se(ce(p, q) - full),
        above_true_bayes_risk=float((full - ce(p, p)).mean()),
        train_rate_mae=float((target.hazards - pred).abs().mean()),
        root_mse=(table.root - target.root).square().sum(-1).mean().item(),
    ), full


def calibrate(table, p, gen, *, missing=0.0):
    """Fixed predictions. Calibration labels never enter the predictions."""
    b, h = table.additive, table.hazards
    rep = CALIBRATION
    labels = torch.rand(REPS, len(p), rep, dtype=D, generator=gen) < p[:, None]
    unknown = torch.rand(labels.shape, dtype=D, generator=gen) < missing
    t = torch.where(unknown, 0.25, torch.where(labels, 0.5, 1.0)).double().flatten(1)
    event = (labels & ~unknown).long().flatten(1)

    def expand(v):
        return v.repeat_interleave(rep, dim=1).unsqueeze(-1)

    fit_result = calibrate_path_weight(expand(b), expand(h), t, event, torch.arange(2))
    zero = torch.zeros_like(fit_result.weight)
    result = {}
    for name, a in (
        ("off", zero),
        ("full", zero + 1),
        ("empirical", fit_result.empirical_weight),
        ("certified", fit_result.weight),
        ("limit", fit_result.certified_through),
    ):
        risk = b + a[:, None] * (h - b)
        gain = ce(p, b) - ce(p, risk)
        result[name] = dict(
            active=int((a > 0).sum()),
            mean_weight=float(a.mean()),
            harm=int((gain < -1e-12).sum()),
            nonpositive_when_on=int(((a > 0) & (gain <= 1e-12)).sum()),
            gain=average_and_se(gain),
        )
    return result


def trial(crossed, strength, n, gen):
    mask, actual, atoms = truth(crossed, strength)
    q, p = actual[-2:]
    counts = draw(mask, p, n, gen)
    teacher = SupportAtomHead.from_counts(counts).requires_grad_(False)
    target = teacher.target()
    table = teacher.table()
    saturated, ll = score(actual, atoms, table, target)
    only = SupportAtomHead(counts.sum(-1))
    start = only.table()
    scalar = (start.bits[:, -1] - target.bits[:, -1]).square().sum()
    vector = (start.root - target.root).square().sum()
    grads = [
        torch.autograd.grad(s, only.interaction, retain_graph=True)[0].norm(dim=-1)
        for s in (scalar, vector)
    ]
    out = dict(
        n_train=n * 32,
        n_calibration=CALIBRATION * 32,
        reps=REPS,
        truth=dict(
            bits=atoms.tolist(),
            additive_nll=float(ce(p, q)),
            full_nll=float(ce(p, p)),
            gain=float(ce(p, q) - ce(p, p)),
        ),
        dimension=teacher.dimension,
        components=teacher.n_components,
        zero_gradients=dict(
            scalar_max=float(grads[0].max()),
            directed_mean=float(grads[1].mean()),
            directed_min=float(grads[1].min()),
        ),
        saturated=saturated,
        models={},
        calibration={},
    )
    risks = {}
    for arm in ARMS:
        net, trace = fit(counts, target, arm)
        data, risks[arm] = score(actual, atoms, net.table(), target)
        data.update(trace=trace, nll_vs_saturated=average_and_se(risks[arm] - ll))
        out["models"][arm] = data
    out["ce_minus_aligned"] = average_and_se(risks["ce"] - risks["aligned"])
    # Keep the last learned direction (aligned). No use of true labels to tune.
    final = net.table()
    out["calibration"]["same"] = calibrate(final, p, gen)
    if crossed and n == 24 and strength == 0.39:
        out["calibration"]["reversed"] = calibrate(final, 2 * q - p, gen)
        out["calibration"]["missing35"] = calibrate(final, p, gen, missing=0.35)
    return out


@torch.no_grad()
def checks():
    gen = torch.Generator().manual_seed(113827)
    maxima = {}

    def keep(k, error):
        maxima[k] = max(maxima.get(k, 0.0), float(error.abs().max()))

    dims = []
    for i in range(12):
        n = 100
        k, cols = 2 + i % 5, 2 + i % 4
        mask = torch.rand(k, cols, generator=gen) > (0.02 + 0.095 * (i % 7))
        mask[0, 0] = True
        a = torch.rand(n, k, cols, 2, generator=gen, dtype=D)
        counts = (0.05 + a.square()) * mask[None, :, :, None]
        net = SupportAtomHead.from_counts(counts, pseudo=0)
        dims.append(net.dimension)
        g = net.table()
        q, p = g.additive, g.hazards
        c = counts[:, mask]
        keep("rate", p - c[..., 1] / c.sum(-1))
        movement = a.new_zeros(n, k, cols)
        movement[:, mask] = net.mass * (p - q)
        keep("rows", movement.sum(-1))
        keep("columns", movement.sum(-2))
        keep("sum", g.bits.sum(-1) - pid(counts).joint)
        keep("root", g.root.square().sum(-1) - g.bits[:, -1])
        kl = p * torch.log2(p / q) + (1 - p) * torch.log2((1 - p) / (1 - q))
        keep("kl", (net.mass * kl).sum(-1) - g.bits[:, -1])
        keep("nonnegative", g.bits.clamp_max(0))
        keep("effect", torch.logit(q) - (g.common_logit + g.x_logit + g.z_logit))
        # Independent rank from the full, unreduced incidence matrix.
        design = torch.cat(
            [
                torch.eye(s, dtype=D)[idx]
                for s, idx in zip(mask.shape, mask.nonzero().T)
            ],
            -1,
        )
        assert net.dimension == len(design) - int(torch.linalg.matrix_rank(design))
        net.interaction.zero_()
        net.set_root_(g.root)
        keep("inverse", net.table().hazards - p)
        flip = SupportAtomHead.from_counts(counts.flip(1, 2), pseudo=0)
        keep("relabel", flip.table().bits - g.bits)
    assert max(maxima.values()) < 1e-8
    return dict(laws=1200, dimensions=dims, worst=maxima)


def bridge():
    result = []
    for eps in (0.0, 1e-6, 1e-3, 0.1):
        cell = torch.tensor([[(1 - eps) / 2, eps], [0, (1 - eps) / 2]], dtype=D)
        risk = torch.tensor([[0.1, 0.5], [0.5, 0.9]], dtype=D)
        c = cell.unsqueeze(-1) * torch.stack((1 - risk, risk), -1)
        net = SupportAtomHead.from_counts(c[None], pseudo=0)
        result.append(
            dict(
                eps=eps,
                common_components=net.n_components,
                dimension=net.dimension,
                shared=float(pid(c).shared),
            )
        )
    return result


def main():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(SEED)
    with threadpool_limits(limits=1):
        report = dict(
            seed=SEED,
            steps=STEPS,
            reps=REPS,
            unit="nats per binary outcome",
            checks=checks(),
            bridge=bridge(),
            experiments={},
        )
        for name, crossed, strength, n in DESIGNS:
            row = trial(crossed, strength, n, gen)
            print(
                name,
                row["models"]["aligned"]["gain"],
                row["calibration"]["same"]["certified"],
                flush=True,
            )
            report["experiments"][name] = row
    save("graph_study.json", report)


if __name__ == "__main__":
    main()
