"""Training-only BLCA comparison. Run from the repository root with python -B -m blca_patch.run."""

import argparse
from copy import copy, deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits

from study.controls import tabular_five
from study.learn import PAIR
from study.native import NativeGrid
from study.survival import folds, metrics, Outcomes, loss
from task6_surv import SupportAtomHead
from .data import Cohort
from .model import ARMS, Branch, STEPS, train, NAMES

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43, 71, 101)
DESIGN = "dc93d59aab5907eb35ff83cbc7d2d54e68ff6497b3f451c6d487272f0d74d5c1"


def frozen(grid, features):
    """Same Task V and RBF fits as study.native, without consuming test labels."""
    x = grid.train[PAIR].to_numpy()
    mean, sd = x.mean(0), x.std(0)
    a, b = expit((x - mean) / sd), expit((features[PAIR].to_numpy() - mean) / sd)
    return (
        tabular_five(a, b, grid.risk)["task5_shannon"],
        grid.kernel_predictions(features, False),
    )


def anchors(raw, train_frame, eval_features, seed, wide):
    grid = NativeGrid(train_frame, seed, raw)
    train_base = np.full((2, len(train_frame), 3), np.nan)
    for k, (_, _, _, _, loc) in enumerate(grid.parts):
        child = grid.child(k)
        val = child.prepare(train_frame.iloc[loc].drop(columns=["time", "event"]))
        train_base[:, loc, :] = np.stack(frozen(child, val))
    if not ((train_base > 0) & (train_base < 1)).all():
        raise ValueError("Invalid OOF baseline")
    test = grid.prepare(eval_features)
    s, r = frozen(grid, test)
    out = dict(shannon=s, rbf=r)
    full_grid = copy(grid)
    full_grid.raw = wide
    for name, joint in (("wide_add", False), ("wide_joint", True)):
        out[name] = full_grid.kernel_predictions(test, joint)
    return grid, torch.from_numpy(train_base), out


def subset(views, rows):
    return tuple(v[rows] for v in views)


def save(name, values):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


@torch.no_grad()
def probe(net, initial, teacher, te, base):
    parts = net.components(te)
    v1, v2, interaction, table, x, z, attention = parts
    predictions = net(te, base)
    off = net(te, base, "additive")
    if not torch.equal(net(te, base, enabled=False), base):
        raise ArithmeticError("Base fallback")
    single = net(subset(te, slice(0, 1)), base[:1])
    storage = io.BytesIO()
    torch.save(net.state_dict(), storage)
    storage.seek(0)
    clone = deepcopy(initial)
    clone.load_state_dict(torch.load(storage, weights_only=True))
    clone.eval()
    if not torch.equal(predictions, clone(te, base)):
        raise ArithmeticError("Reload")
    err = (single - predictions[:1]).abs().max().item()
    if err > 1.0e-5:
        raise ArithmeticError("Batch dependence")
    # Whole-table interventions, keeping the graph and encoders fixed.
    alternatives = {
        "off_after_fit": off,
        "drop_x_main": (base.logit() + 0.5 * (v2 + interaction)).sigmoid(),
        "drop_z_main": (base.logit() + 0.5 * (v1 + interaction)).sigmoid(),
    }
    record = dict(
        batch_error=err,
        shift_rms=float((predictions - off).square().mean().sqrt()),
        frozen_error=0.0,
        reload_error=0.0,
        state_sd=[float(s.std(0).mean()) for s in (x, z)],
        attention_change=float((attention - te[1]).abs().sum(1).mean()),
        target_bits=teacher.bits.tolist(),
        graph_bits=table.bits.tolist(),
        root_error=float((table.root - teacher.root).square().sum(1).mean()),
        mean_components=[float(v.square().mean().sqrt()) for v in parts[:3]],
    )
    return record, alternatives, (x, z)


def code_check(state, y, w, seed):
    """Within-evaluation-fold shuffle of complete (y,w) vectors. Descriptive only."""
    x, z = state
    n = len(x)
    rng = np.random.default_rng(seed)
    order = np.stack([np.arange(n)] + [rng.permutation(n) for _ in range(199)])
    pair = torch.stack((w * (1 - y), w * y), -1)
    data = torch.einsum("ix,iz,sitc->stxzc", x, z, pair[order])
    net = SupportAtomHead.from_counts(data.flatten(0, 1))
    bits = net.target().bits.reshape(len(order), 3, 5)
    value = (bits * w.sum(0)[None, :, None]).sum(1) / w.sum()
    return dict(
        heldout=value[0].tolist(),
        shuffled=value[1:].mean(0).tolist(),
        shuffle_q95=torch.quantile(value[1:], 0.95, dim=0).tolist(),
    )


def fold(cohort, wide, views, assignment, seed, k):
    loc = assignment == k
    frame = cohort.frame
    tr, te = frame.iloc[~loc], frame.iloc[loc]
    if len(tr.index.intersection(te.index)):
        raise ValueError("Overlapping patients")
    grid, baseline, out = anchors(
        cohort.native, tr, te.drop(columns=["time", "event"]), seed * 100 + k, wide
    )
    train_x, test_x = subset(views, ~loc), subset(views, loc)
    y, w = map(torch.from_numpy, (grid.risk.y, grid.risk.w))
    initial, target = Branch.start(cohort.transform(~loc), train_x, y, w)
    detail = dict(fold=k, n_train=len(tr), n_eval=len(te), arms={})
    teacher_state = None
    for arm in (*ARMS, "rbf_full", "rbf_additive"):
        idx = int(arm.startswith("rbf_"))
        key = "rbf" if idx else "shannon"
        variant = arm.removeprefix("rbf_")
        base = torch.from_numpy(out[key])
        net, record = train(initial, target, train_x, baseline[idx], y, w, variant)
        with torch.no_grad():
            out[arm] = net(test_x, base, variant).numpy()
            if arm == "full":
                extra, alternatives, teacher_state = probe(
                    net, initial, target, test_x, base
                )
                detail["audit"] = extra
                for name, p in alternatives.items():
                    out[name] = p.numpy()
                detail["train_gain"] = loss(baseline[0].numpy(), grid.risk) - loss(
                    net(train_x, baseline[0]).numpy(), grid.risk
                )
            elif arm == "rbf_full":
                out["rbf_off_after_fit"] = net(test_x, base, "additive").numpy()
        detail["arms"][arm] = record
    o = grid.km.transform(te)
    detail["test_metrics"] = {key: metrics(te, o, p) for key, p in out.items()}
    detail["code_diagnostic"] = code_check(
        teacher_state,
        torch.from_numpy(o.y),
        torch.from_numpy(o.w),
        61020 + seed * 100 + k,
    )
    return loc, o, out, detail


def trial(cohort, wide, views, seed, reference, progress):
    from .scores import summarize

    frame = cohort.frame
    assignment = folds(frame, 5, seed)
    records = []
    for k in range(5):
        loc, obs, out, info = fold(cohort, wide, views, assignment, seed, k)
        if k == 0:
            all_pred = {key: np.full((len(frame), 3), np.nan) for key in out}
            all_obs = Outcomes(
                *(np.full((len(frame), *v.shape[1:]), np.nan) for v in obs)
            )
        for key, value in out.items():
            all_pred[key][loc] = value
        for dest, src in zip(all_obs, obs):
            dest[loc] = src
        records.append(info)
        print(
            "fold",
            seed,
            k + 1,
            "of 5",
            round(time.perf_counter() - progress, 1),
            "s",
            flush=True,
        )
    if not all(np.isfinite(v).all() for v in (*all_obs, *all_pred.values())):
        raise ArithmeticError("Evaluation not fully covered")
    result = summarize(frame, all_obs, all_pred, seed)
    parity = {}
    for new, old in (("shannon", "task5_shannon"), ("rbf", "full_input_additive_rbf")):
        a = result["metrics"][new]
        b = reference["fixed_grid"][str(seed)]["metrics"][old]
        parity[new] = max(
            abs(a["nll"] - b["nll"]),
            abs(a["uno_c"] - b["uno_c"]),
            float(np.max(abs(np.array(a["nll_period"]) - b["nll_period"]))),
        )
    if max(parity.values()) > 1e-9:
        raise ArithmeticError(("Historical parity", parity))
    result.update(folds=records, parity=parity)
    print(
        "paired",
        seed,
        {
            k: (round(a["uno_c"], 5), round(a["nll"], 5))
            for k, a in result["metrics"].items()
            if k in ("shannon", "full", "additive", "supervised", "wide_add", "rbf")
        },
        flush=True,
    )
    return result


def signature():
    files = sorted(HERE.glob("*.py")) + sorted(
        (HERE.parent / "task6_surv").glob("*.py")
    )
    files += [
        HERE.parent / "study" / (f + ".py")
        for f in ("native", "controls", "learn", "cohorts", "survival")
    ]
    files += [
        HERE.parent / "task5_surv/core.py",
        HERE.parent / "study/native.json",
    ]
    return {
        p.relative_to(HERE.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() != DESIGN:
        raise ValueError("Design changed")
    torch.set_num_threads(1)
    torch.manual_seed(61019)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        cohort = Cohort()
        wide = copy(cohort.native)
        wide.z = cohort.z
        wide.x = np.einsum(
            "nk,nkd->nd", cohort.mass.astype(float), cohort.x.astype(float)
        )
        views = cohort.tensors()
        reference = json.loads(
            (HERE.parent / "study/native.json").read_text(encoding="utf-8")
        )
        files = signature()
        info = dict(
            design=DESIGN,
            inputs=cohort.spec,
            code=files,
            steps=STEPS,
            terms=NAMES,
            seeds=SEEDS,
            torch_version=str(torch.__version__),
            numpy_version=np.__version__,
        )
        for seed in SEEDS:
            name = f"seed_{seed}.json"
            if args.resume and (HERE / name).exists():
                old = json.loads((HERE / name).read_text(encoding="utf-8"))
                if (
                    old["code"] != files
                    or old["inputs"] != cohort.spec
                    or old["design"] != DESIGN
                ):
                    raise ValueError("Cannot resume with different inputs")
                continue
            result = trial(cohort, wide, views, seed, reference, start)
            if signature() != files:
                raise RuntimeError("Code changed during replay")
            save(name, dict(**info, seed=seed, **result))


if __name__ == "__main__":
    main()
