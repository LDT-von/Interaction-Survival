"""Audit score directions and protocol identity without patient access."""

from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from blca_patch.run import HERE, DESIGN, SEEDS, signature
from blca_patch.model import ARMS, NAMES, STEPS


def validate(t, label):
    if not t:
        raise ValueError(label)


def main():
    code = signature()
    validate(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN, "design")
    records = []
    files = {}
    for seed in SEEDS:
        p = HERE / f"seed_{seed}.json"
        files[p.name] = sha256(p.read_bytes()).hexdigest()
        r = json.loads(p.read_text(encoding="utf-8"))
        validate(r["code"] == code and r["design"] == DESIGN, "changed code")
        validate(
            r["seed"] == seed
            and r["steps"] == STEPS
            and r["repetitions"] == (4000 if seed == 17 else 0),
            "settings",
        )
        validate(
            len(r["folds"]) == 5 and sum(f["n_eval"] for f in r["folds"]) == 159,
            "coverage",
        )
        validate(max(r["parity"].values()) < 1e-9, "historical references")
        for k, d in r["paired"].items():
            a, b = [r["metrics"][name] for name in k.split("__")]
            validate(abs(a["uno_c"] - b["uno_c"] - d["c_delta"]) < 1e-12, "Uno C sign")
            validate(abs(b["nll"] - a["nll"] - d["nll_gain"]) < 1e-12, "NLL sign")
        for f in r["folds"]:
            validate(
                f["n_train"] + f["n_eval"] == 159
                and set(f["arms"]) == set((*ARMS, "rbf_full", "rbf_additive")),
                "arms",
            )
            for k, row in f["arms"].items():
                validate(row["trace"][-1]["step"] == STEPS - 1, "steps")
                if k in ("additive", "rbf_additive"):
                    validate(
                        row["peak_grad"]["graph.interaction"] == 0,
                        "disabled interaction",
                    )
                if k in ("full", "rbf_full"):
                    validate(min(row["peak_grad"].values()) > 0, "encoder gradient")
            validate(
                f["audit"]["reload_error"] == f["audit"]["frozen_error"] == 0,
                "roundtrip",
            )
        records.append(r)
    validate(all(r["inputs"] == records[0]["inputs"] for r in records), "input hashes")
    fds = [f for r in records for f in r["folds"]]
    means = {
        key: {
            m: float(np.mean([r["metrics"][key][m] for r in records]))
            for m in (
                "uno_c",
                "nll",
                "harrell_c_3y",
                "ibs_grid",
                "absolute_calibration_3y",
            )
        }
        for key in records[0]["metrics"]
    }
    pairs = {}
    for k in records[0]["paired"]:
        a, b = (
            [r["paired"][k][name] for r in records] for name in ("c_delta", "nll_gain")
        )
        pairs[k] = dict(
            mean_c=float(np.mean(a)),
            mean_nll_gain=float(np.mean(b)),
            c_better=int((np.array(a) > 0).sum()),
            nll_better=int((np.array(b) > 0).sum()),
            both=int((np.minimum(a, b) > 0).sum()),
            primary=records[0]["paired"][k],
        )
    audit = dict(
        folds=len(fds),
        fits=sum(len(f["arms"]) for f in fds),
        max_anchor_error=max(max(r["parity"].values()) for r in records),
        max_batch_error=max(f["audit"]["batch_error"] for f in fds),
        max_projection_error=max(
            a["projection_error"] for f in fds for a in f["arms"].values()
        ),
        full_training_nll_gain=float(np.mean([f["train_gain"] for f in fds])),
        attention_change=float(np.mean([f["audit"]["attention_change"] for f in fds])),
        mean_interaction_rms=float(np.mean([f["audit"]["shift_rms"] for f in fds])),
        min_peak_grad={
            k: min(f["arms"]["full"]["peak_grad"][k] for f in fds)
            for k in fds[0]["arms"]["full"]["peak_grad"]
        },
    )
    bits = {}
    for i, key in enumerate(NAMES):
        obs = np.array([f["code_diagnostic"]["heldout"][i] for f in fds])
        null = np.array([f["code_diagnostic"]["shuffled"][i] for f in fds])
        diff = (obs - null).reshape(len(SEEDS), 5).mean(1)
        grad = np.array([f["arms"]["full"]["alignment_grad"][i] for f in fds])
        bits[key] = dict(
            heldout=float(obs.mean()),
            shuffled=float(null.mean()),
            seed_above_null=int((diff > 0).sum()),
            seed_difference=diff.tolist(),
            grad_nonzero=int((grad > 1e-14).sum()),
            peak_grad_mean=float(grad.mean()),
        )
    output = dict(
        files=files,
        source=records[0]["inputs"],
        audit=audit,
        means=means,
        pairs=pairs,
        bits=bits,
    )
    path = Path(__file__).with_name("summary.json")
    path.write_text(
        json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(audit)
    for key, row in means.items():
        print(key, *(round(x, 6) for x in row.values()))
    for key, row in pairs.items():
        print(
            key,
            round(row["mean_c"], 6),
            round(row["mean_nll_gain"], 6),
            row["c_better"],
            row["nll_better"],
            row["both"],
        )
    for k, row in bits.items():
        print(
            k,
            *(
                row[s]
                for s in (
                    "heldout",
                    "shuffled",
                    "seed_above_null",
                    "grad_nonzero",
                    "peak_grad_mean",
                )
            ),
        )


if __name__ == "__main__":
    main()
