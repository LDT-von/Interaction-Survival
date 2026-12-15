"""Exploratory matched contrast after seeing the primary BLCA ablation.

The Shannon anchor uses both original modalities. Refit a high-dimensional
WSI-only addition, and let RNA enter that addition only through interaction.
Keep all folds, losses, scales and training budgets unchanged. No model selection.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from study.native import NativeGrid
from study.survival import folds, Outcomes, nll, metrics
from blca_patch.run import HERE, SEEDS, subset, signature, frozen
from blca_patch.data import Cohort
from blca_patch.model import Branch, train
from blca_patch.scores import concordance


class NoRNAExtra(Branch):
    """There is no direct new RNA main effect. The fixed anchor still uses RNA."""

    @staticmethod
    def correction(parts, arm):
        if arm in ("full", "supervised"):
            return 0.5 * (parts[0] + parts[2])
        return Branch.correction(parts, arm)


def paired(frame, o, outputs, seed):
    probs = np.stack(list(outputs.values()), -1)
    names = list(outputs)
    n = len(frame)
    size = 4000 if seed == 17 else 0
    rows = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(31019).multinomial(n, np.ones(n) / n, size=size),
        ]
    )
    c, _, _ = concordance(frame, o, probs, rows)
    a = (nll(probs, o.y[:, :, None]) * o.w[:, :, None]).sum(1)
    losses = (rows @ a) / (rows @ o.w.sum(1))[:, None]
    result = {}
    for new, ref in (
        ("x_extra", "shannon"),
        ("z_extra", "shannon"),
        ("x_plus_si", "x_extra"),
        ("x_plus_ce", "x_extra"),
        ("x_plus_si", "x_plus_ce"),
        ("x_plus_si", "shannon"),
        ("x_plus_ce", "shannon"),
        ("full", "x_plus_si"),
    ):
        i, j = names.index(new), names.index(ref)
        dc = c[:, i] - c[:, j]
        gain = losses[:, j] - losses[:, i]
        rec = dict(c_delta=float(dc[0]), nll_gain=float(gain[0]))
        if size:
            rec.update(
                c_ci=np.quantile(dc[1:], [0.025, 0.975]).tolist(),
                nll_ci=np.quantile(gain[1:], [0.025, 0.975]).tolist(),
            )
        result[new + "__" + ref] = rec
    return result


def run(cohort, seed):
    frame = cohort.frame
    old = json.loads((HERE / f"seed_{seed}.json").read_text(encoding="utf-8"))
    if old["inputs"] != cohort.spec or old["code"] != signature():
        raise ValueError("Different data or implementation")
    views = cohort.tensors()
    split = folds(frame, 5, seed)
    outputs = {
        k: np.full((len(frame), 3), np.nan)
        for k in ("shannon", "x_extra", "z_extra", "full", "x_plus_si", "x_plus_ce")
    }
    for k in range(5):
        loc = split == k
        tr, te = frame.iloc[~loc], frame.iloc[loc]
        grid = NativeGrid(tr, seed * 100 + k, cohort.native)
        oof = np.full_like(grid.risk.y, np.nan)
        for j, (_, _, _, _, hold) in enumerate(grid.parts):
            child = grid.child(j)
            oof[hold] = frozen(
                child, child.prepare(tr.iloc[hold].drop(columns=["time", "event"]))
            )[0]
        outputs["shannon"][loc] = frozen(
            grid, grid.prepare(te.drop(columns=["time", "event"]))
        )[0]
        base = torch.from_numpy(outputs["shannon"][loc])
        y, w = map(torch.from_numpy, (grid.risk.y, grid.risk.w))
        inp = subset(views, ~loc)
        moments = cohort.transform(~loc)
        model, target = NoRNAExtra.start(moments, inp, y, w)
        for key, arm in (
            ("x_extra", "x_extra"),
            ("z_extra", "z_extra"),
            ("x_plus_si", "full"),
            ("x_plus_ce", "supervised"),
            ("full", "full"),
        ):
            initial = Branch.start(moments, inp, y, w)[0] if key == "full" else model
            net, record = train(initial, target, inp, torch.from_numpy(oof), y, w, arm)
            if key.startswith("x_plus") and min(record["peak_grad"].values()) <= 0:
                raise ArithmeticError("Inactive branch")
            with torch.no_grad():
                outputs[key][loc] = net(subset(views, loc), base, arm).numpy()
        obs = grid.km.transform(te)
        if k == 0:
            o = Outcomes(*(np.zeros((len(frame), *t.shape[1:])) for t in obs))
        for v, t in zip(o, obs):
            v[loc] = t
    scored = {k: metrics(frame, o, v) for k, v in outputs.items()}
    difference = max(
        abs(scored[k][m] - old["metrics"][k][m])
        for m in ("nll", "uno_c", "ibs_grid")
        for k in ("shannon", "x_extra", "z_extra", "full")
    )
    if difference > 1e-10:
        raise ArithmeticError("Did not recover main run")
    return dict(
        metrics=scored, paired=paired(frame, o, outputs, seed), parity=difference
    )


def main():
    torch.manual_seed(61019)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        cohort = Cohort()
        data = dict(
            post_hoc=True,
            source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            seeds={},
        )
        for seed in SEEDS:
            r = run(cohort, seed)
            data["seeds"][seed] = r
            print(seed, r["paired"]["x_plus_si__x_extra"], r["parity"], flush=True)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
