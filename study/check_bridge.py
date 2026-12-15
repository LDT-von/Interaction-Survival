"""Standalone checks of the optional graph game. Synthetic inputs only."""

import json
import math

from threadpoolctl import threadpool_limits
import torch

from task6_surv import CompletionGame, interaction_floor
from .block_game import GraphCompletionGame
from .graph_study import truth


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def small():
    rng = torch.Generator().manual_seed(151235)
    counts = torch.randint(0, 18, size=(64, 3, 2, 2), generator=rng).double()
    counts[:, 0] += (counts.sum(1) == 0).double()
    e, c, u = counts.unbind(1)
    n = e + c + u
    ref = CompletionGame(e, c, u).solve()
    diff = []
    for i in range(len(n)):
        g = GraphCompletionGame(n[i], e[i] / n[i], (e[i] + u[i]) / n[i])
        result = g.solve()
        diff.append(
            max(
                abs(result.lower_nats - float(ref.lower_nats[i])),
                abs(result.upper_nats - float(ref.upper_nats[i])),
            )
        )
    check(max(diff) < 2e-8, "2x2 independent solver comparison")
    # Two squares share one vertex. Full enumeration does not assume separation.
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1]], dtype=torch.bool)
    m = torch.arange(1, 13).double().view_as(mask) * mask
    lo = 0.1 + 0.45 * torch.rand(m.shape, generator=rng, dtype=torch.double)
    hi = lo + 0.18
    game = GraphCompletionGame(m, lo, hi)
    fit = game.solve()
    check([len(t.vertices) for t in game.blocks] == [16, 16], "two blocks")
    flags = (torch.arange(256)[:, None] >> torch.arange(8)) & 1
    p = torch.where(flags.bool(), hi[mask], lo[mask])
    mass = (m / m.sum())[mask]
    h = fit.risk[mask]

    def ce(r):
        return -(p * r.log() + (1 - p) * torch.log1p(-r)) @ mass

    # Per-square additive optima use a different (2x2) implementation.
    values = ce(h)
    for ids in ([0, 1, 2, 3], [4, 5, 6, 7]):
        w = mass[ids]
        tab = p[:, ids]
        events = (w * tab).view(-1, 2, 2)
        controls = (w * (1 - tab)).view(-1, 2, 2)
        from task6_surv import additive_nll

        values -= additive_nll(events, controls)
    err = abs(float(values.max()) + fit.lower_nats)
    check(err < 1e-8, "joint product enumeration")
    point = torch.randn(
        (3, *lo.shape), generator=rng, dtype=torch.double, requires_grad=True
    )
    check(torch.autograd.gradcheck(game, (point,), atol=1e-6), "gradient mismatch")
    check(game(point).shape == (3,), "batch")
    check(torch.equal(game(point), game(point.clone())), "repeatability")
    check(
        torch.allclose(game(point), torch.stack([game(v) for v in point])),
        "batch invariance",
    )
    check(
        torch.autograd.grad(game(point).sum(), point)[0][:, ~mask].abs().max() == 0,
        "missing edges",
    )
    baseline = torch.full_like(m, 0.25)
    check(torch.equal(fit.select(baseline, margin=2.0), baseline), "fallback")
    try:
        GraphCompletionGame(m, lo, hi, max_vertices=31)
    except ValueError:
        pass
    else:
        raise AssertionError("allocation limit")
    tree = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.double)
    tree_fit = GraphCompletionGame(
        tree, torch.zeros_like(tree), torch.ones_like(tree)
    ).solve()
    check(
        abs(tree_fit.lower_nats + math.log(2)) < 1e-9, "bridges with unknown outcomes"
    )
    return dict(
        binary=len(n),
        max_difference=max(diff),
        joint_vertices=len(flags),
        joint_difference=err,
        local_vertices=sum(len(t.vertices) for t in game.blocks),
    )


def crossed(missing):
    mask, actual, _ = truth(True, 0.39)
    p = torch.zeros_like(mask, dtype=torch.float64).masked_scatter(mask, actual[-1])
    lo = (1 - missing) * p
    hi = lo + missing
    floor = interaction_floor(mask, lo, hi)
    b = floor.additive[mask]
    h = floor.completion[mask]
    worst = torch.where(h > b, lo[mask], hi[mask])
    advantage = float(
        (worst * (h / b).log() + (1 - worst) * ((1 - h) / (1 - b)).log()).mean()
    )
    margin = (floor.completion - floor.additive) * mask / mask.sum()
    imbalance = max(float(margin.sum(a).abs().max()) for a in (0, 1))
    check(imbalance < 1e-9, "paired margins")
    check(abs(advantage - floor.lower_bits * math.log(2)) < 1e-8, "paired equality")
    game = GraphCompletionGame(mask, lo, hi)
    fit = game.solve()
    check(fit.gap < 1e-8, "unresolved game")
    check(abs(float(game(fit.risk.logit())) + fit.lower_nats) < 1e-9, "re-evaluation")
    check(fit.upper_nats < 0 if missing == 0.35 else fit.lower_nats > 0, "sign")
    # Independent two-point converse. These are feasible additive predictions.
    upper_pair = []
    for y in (lo, hi):
        prob = interaction_floor(mask, y, y).additive[mask]
        upper_pair.append(
            -(y[mask] * prob.log() + (1 - y[mask]) * torch.log1p(-prob)).mean()
        )
    q = (lo[mask] + hi[mask]) / 2
    cap = float(sum(upper_pair) / 2 + (q * q.log() + (1 - q) * torch.log1p(-q)).mean())
    check(fit.lower_nats <= cap + 1e-9, "two-point upper bound")
    return dict(
        missing=missing,
        paired_nats=advantage,
        margin_error=imbalance,
        refitted_lower_nats=fit.lower_nats,
        refitted_upper_nats=fit.upper_nats,
        pair_vs_refitted_nats=-float(
            game(floor.completion.clamp(1e-12, 1 - 1e-12).logit())
        ),
        two_point_upper_nats=cap,
        vertices=[len(t.vertices) for t in game.blocks],
        mixture_sizes=[len(w.corner_ids) for w in fit.witnesses],
    )


def main():
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = dict(checks=small(), scenarios=[crossed(0.20), crossed(0.35)])
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
