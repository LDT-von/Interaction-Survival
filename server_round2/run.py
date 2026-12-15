"""Launch on the training server from the clean repository root."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
import platform
import re
import time

from server_bench.round1 import ROOT, SEEDS, code, dump, git, write
from server_bench.experiment import assemble, split
from server_bench.inputs import Inputs
from study.survival import folds
import numpy as np
import pandas as pd
import scipy
import torch
from threadpoolctl import threadpool_limits

from .backbones import patch_dispersion
from .checks import smoke
from .models import fit_fold
from .scores import parity, render, score

PARENT = "e51b67be7aa4c1aa322f26c7c7f1a019ac8a89b4"
HERE = Path(__file__).resolve().parent


def digest(item):
    return sha256(dump(item).encode()).hexdigest()


def source():
    files = code()
    for file in sorted(HERE.glob("*.py")):
        files[file.relative_to(ROOT).as_posix()] = sha256(file.read_bytes()).hexdigest()
    return files


def read_receipt(path, run_id, seed):
    saved = json.loads(path.read_text(encoding="utf-8"))
    result = saved["result"]
    if saved["id"] != run_id or result["seed"] != seed or saved["digest"] != digest(result):
        raise ValueError("Invalid seed receipt")
    return result


def previous(run_id):
    folder = ROOT / "runs" / "blca_round1" / run_id
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (digest(meta)[:16] != run_id or meta["revision"] != PARENT or
            meta["files"] != code() or meta["seeds"] != list(SEEDS)):
        raise ValueError("First-round run, source, or seed sequence mismatch")
    refs = {}
    for seed in SEEDS:
        old = read_receipt(folder / f"seed_{seed}.json", run_id, seed)
        refs[seed] = old["metrics"]
    return meta["inputs"], refs


def run_seed(data, dispersion, seed, ref, start):
    frame = data.c.frame
    parts, details = [], []
    for k, tr, te in split(frame, seed):
        pred, km, audit = fit_fold(data.mean, data.c.z, dispersion, frame.iloc[tr],
                                   te, seed * 100 + k)
        parts.append((te, km.transform(frame.iloc[te]), pred))
        details.append(dict(fold=k, **audit))
        print(f"seed={seed} fold={k+1}/5 elapsed={time.monotonic()-start:.1f}s", flush=True)
    obs, pred = assemble(len(frame), parts)
    summary = score(frame, obs, pred, folds(frame, 5, seed), 4000 if seed == 17 else 0)
    error = parity(summary["metrics"], ref)
    print("B4/B1/B7 parity passed", error, flush=True)
    return dict(seed=seed, parity=error, folds=details, **summary)


def benchmark(parent_id):
    import fcntl

    start = time.monotonic()
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Launch from the project root")
    if os.getenv("BLCA_R1_CLINICAL"):
        raise ValueError("This round does not use clinical covariates. Unset BLCA_R1_CLINICAL.")
    if git("status", "--porcelain", "--", "study", "blca_patch", "task5_surv",
           "task6_surv", "server_bench", "server_round2"):
        raise ValueError("Use a clean checkout of the benchmark source")
    revision = git("rev-parse", "HEAD")
    files = source()
    inputs, refs = previous(parent_id)
    print("Five prior seed receipts verified", flush=True)
    data = Inputs(inputs["uni_sha256"], inputs["rna_sha256"])
    if data.signature != inputs:
        raise ValueError("Inputs changed between rounds")
    meta = dict(revision=revision, parent_run=parent_id, files=files, inputs=inputs,
                seeds=list(SEEDS), device="cpu", python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                torch=str(torch.__version__))
    run_id = digest(meta)[:16]
    folder = ROOT / "runs" / "blca_round2" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    print("Run directory", folder, flush=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder / "manifest.json"
        if manifest.exists() and manifest.read_text(encoding="utf-8") != dump(meta):
            raise RuntimeError("Conflicting run metadata")
        write(manifest, dump(meta))
        results, dispersion = {}, None
        for seed in SEEDS:
            path = folder / f"seed_{seed}.json"
            if path.exists():
                result = read_receipt(path, run_id, seed)
                parity(result["metrics"], refs[seed])
                print("Verified existing receipt", seed, flush=True)
            else:
                if dispersion is None:
                    dispersion = patch_dispersion(data)
                    print("All patch moments verified", flush=True)
                result = run_seed(data, dispersion, seed, refs[seed], start)
                if files != source() or revision != git("rev-parse", "HEAD"):
                    raise RuntimeError("Source revision changed")
                write(path, dump(dict(id=run_id, digest=digest(result), result=result)))
            results[seed] = result
            report = render(results, len(SEEDS), revision)
            write(folder / "RETURN.md", report)
            print("Updated", folder / "RETURN.md", flush=True)
            if seed == 17 or len(results) == len(SEEDS):
                print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1", help="16-character directory name under runs/blca_round1")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if not args.smoke_only and not re.fullmatch("[0-9a-f]{16}", args.round1 or ""):
        parser.error("Supply the first-round run directory name with --round1")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(61019)
    with threadpool_limits(limits=1):
        smoke()
        print("Synthetic checks passed on server CPU", flush=True)
        if not args.smoke_only:
            benchmark(args.round1)


if __name__ == "__main__":
    main()
