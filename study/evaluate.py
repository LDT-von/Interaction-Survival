"""Development-only nested evaluation. Outputs contain aggregate statistics only."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .cohorts import PRIMARY, load
from .learn import Grid, run_fold
from .survival import (
    Outcomes,
    SupportError,
    folds,
    metrics,
    bootstrap,
    summary_support,
    interval,
    loss,
    paired,
    EDGES,
)

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 43, 71, 101)
BOOT = 4000


@dataclass
class CohortResult:
    report: dict
    bootstrap: dict
    clustered: dict


def digest(a):
    return sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def score(name, frame, obs, pred, seed, *, extra=None, boot=True):
    values = {k: metrics(frame, obs, p) for k, p in pred.items()}
    report = dict(
        n=len(frame),
        support=summary_support(frame, obs),
        metrics=values,
        prediction_sha256={k: digest(p) for k, p in pred.items()},
    )
    if extra:
        report.update(extra)
    report["gain"] = {
        k: dict(gain=paired(pred["additive"], p, obs)[0]) for k, p in pred.items()
    }
    patient = {}
    cluster = {}
    if boot:
        offset = seed + 10000 * int.from_bytes(
            sha256(name.encode()).digest()[:2], "little"
        )
        patient = bootstrap(frame, obs, pred, seed=offset, repetitions=BOOT)
        cluster = bootstrap(
            frame, obs, pred, seed=offset + 9001, repetitions=BOOT, cluster=True
        )
        report["gain"] = {
            k: interval(v["gain"], patient[k]) for k, v in report["gain"].items()
        }
        report["gain_tss"] = {
            k: interval(report["gain"][k]["gain"], cluster[k]) for k in pred
        }
    return CohortResult(report, patient, cluster)


def outer(
    name,
    frame,
    seed,
    *,
    sites=False,
    conditional=False,
    kind="additive",
    controls=True,
    boot=True,
    extra_models=None,
):
    split = folds(frame, 5, seed, sites=sites)
    info = []
    pred = {}
    o = None
    probe = {"constant": 0.0, "til": 0.0, "ifng": 0.0}
    for k in range(5):
        loc = split == k
        train = frame.iloc[~loc]
        test = frame.iloc[loc]
        if sites and set(train.site).intersection(test.site):
            raise RuntimeError("TSS overlap")
        grid = Grid(train, seed * 100 + k, conditional)
        # Remove evaluation outcomes before passing the frame to any predictor.
        features = test.drop(columns=["time", "event"])
        if extra_models is None:
            out, details, errors = run_fold(
                grid, features, controls=controls, kind=kind
            )
        else:
            out, details, errors = extra_models(grid, features, seed)
        held = grid.km.transform(test)
        if o is None:
            o = Outcomes(*(np.zeros((len(frame), *a.shape[1:])) for a in held))
            pred = {key: np.full((len(frame), len(EDGES) - 1), np.nan) for key in out}
        for a, val in zip(o, held):
            a[loc] = val
        if set(out) != set(pred):
            raise ValueError("Missing control predictions")
        for key, v in out.items():
            pred[key][loc] = v
        for side, sq in errors.items():
            probe[side] += float(np.sum(sq * held.w))
        details.update(
            fold=k,
            n_test=len(test),
            additive_test_nll=loss(out["additive"], held),
            heldout_nll={key: loss(v, held) for key, v in out.items()},
        )
        info.append(details)
    extra = dict(folds=info)
    if extra_models is None:
        extra.update(
            gate_folds=sum(int(a["enable"]) for a in info),
            gate_fraction_patients=sum(a["n_test"] for a in info if a["enable"])
            / len(frame),
            probe_r2={
                k: 1 - v / probe["constant"] if probe["constant"] > 1e-14 else None
                for k, v in probe.items()
                if k != "constant"
            },
        )
    return score(name, frame, o, pred, seed, extra=extra, boot=boot)


def primary(results):
    if not set(PRIMARY).issubset(results):
        return dict(complete=False)
    items = [results[key] for key in PRIMARY]
    names = set.intersection(*(set(v.report["metrics"]) for v in items))
    out = dict(
        complete=True,
        cancers=list(PRIMARY),
        n=sum(v.report["n"] for v in items),
        gain={},
        metrics={},
        gain_tss={},
    )
    for k in sorted(names):
        delta = float(np.mean([r.report["gain"][k]["gain"] for r in items]))
        out["gain"][k] = dict(gain=delta)
        if all(k in r.bootstrap for r in items):
            out["gain"][k] = interval(
                delta, np.mean([r.bootstrap[k] for r in items], axis=0)
            )
            out["gain_tss"][k] = interval(
                delta, np.mean([r.clustered[k] for r in items], axis=0)
            )
        out["metrics"][k] = {
            key: float(np.mean([r.report["metrics"][k][key] for r in items]))
            for key in (
                "nll",
                "absolute_calibration_3y",
                "ibs_grid",
                "brier_mean",
                "uno_c",
            )
            if all(r.report["metrics"][k][key] is not None for r in items)
        }
    if "gate" in names:
        out["positive_cancers"] = sum(
            r.report["gain"]["gate"]["gain"] > 0 for r in items
        )
        out["gate_folds"] = sum(r.report["gate_folds"] for r in items)
        out["calibration_change"] = (
            out["metrics"]["gate"]["absolute_calibration_3y"]
            - out["metrics"]["additive"]["absolute_calibration_3y"]
        )
    return out


def decision(experiments):
    main = experiments["seed_17"]["primary"]
    reps = [experiments[f"seed_{n}"]["primary"] for n in SEEDS[1:]]
    if not all(e["complete"] for e in (main, *reps)):
        return dict(open_reserved=False, reason="Incomplete primary comparison")
    criteria = dict(
        positive_lower_limit=main["gain"]["gate"]["lo"] > 0.0,
        two_positive_cancers=main["positive_cancers"] >= 2,
        calibration=main["calibration_change"] <= 0.01,
        three_positive_repeats=sum(e["gain"]["gate"]["gain"] > 0 for e in reps) >= 3,
    )
    return dict(
        criteria=criteria,
        passes_development=all(criteria.values()),
        open_reserved=False,
        reason="Requires separate immutable model freeze"
        if all(criteria.values())
        else "Development threshold failed",
    )


def save(name, out):
    path = HERE / name
    raw = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def main():
    torch.set_num_threads(1)
    data, audit = load()
    out = dict(
        version=1,
        grid_days=EDGES.tolist(),
        seeds=list(SEEDS),
        bootstrap=BOOT,
        primary=list(PRIMARY),
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        experiments={},
    )
    save("cohorts.json", audit)
    options = [(f"seed_{seed}", seed, {}, seed == 17) for seed in SEEDS]
    options.extend(
        [
            (title, 17, kw, False)
            for title, kw in (
                ("leave_sites", dict(sites=True)),
                ("age_censor", dict(conditional=True)),
                ("adjusted", dict(kind="adjusted")),
                ("purity", dict(kind="purity")),
            )
        ]
    )
    with threadpool_limits(limits=1):
        for title, seed, kw, controls in options:
            results = {}
            failed = {}
            for name, frame in data.items():
                if name not in PRIMARY and title not in ("seed_17", "leave_sites"):
                    continue
                try:
                    results[name] = outer(
                        name, frame, seed, controls=controls, boot=seed == 17, **kw
                    )
                except SupportError as err:
                    failed[name] = str(err)
            summary = primary(results)
            out["experiments"][title] = dict(
                primary=summary,
                failed=failed,
                cohorts={name: r.report for name, r in results.items()},
            )
            print(
                title, summary.get("gain", {}).get("gate"), "failed", failed, flush=True
            )
    out["decision"] = decision(out["experiments"])
    save("development.json", out)
    print(out["decision"])


if __name__ == "__main__":
    main()
