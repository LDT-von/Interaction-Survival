"""BLCA server-only first round. Launch at the repository root."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("BLCA_UNI_DIR", "/data/CPathPatchFeature/blca/uni/pt_files")

import numpy as np
import pandas as pd
import scipy
import torch
from threadpoolctl import threadpool_limits

from blca_patch.run import SEEDS, signature
from study.survival import Censor, folds
from .checks import smoke
from .experiment import assemble, candidate_fold, replay, split
from .inputs import Inputs, sample_bags
from .report import render, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def dump(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def code():
    files = signature()
    for file in sorted(HERE.glob("*.py")):
        files[file.relative_to(ROOT).as_posix()] = sha256(file.read_bytes()).hexdigest()
    return files


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run_seed(data, bags, seed, reference_result, start):
    obs, pred, parity = reference_result
    frame = data.c.frame
    pieces, records = [], []
    for k, tr, te in split(frame, seed):
        p, info = candidate_fold(data, bags, tr, te, seed * 100 + k)
        # Held outcomes are needed for evaluation only after all predictions are fixed.
        held = Censor(frame.iloc[tr]).transform(frame.iloc[te])
        pieces.append((te, held, p))
        records.append(dict(fold=k, **info))
        print(f"seed={seed} fold={k + 1}/5 elapsed={time.monotonic()-start:.1f}s", flush=True)
    observed, extra = assemble(len(frame), pieces)
    for old, new in zip(obs, observed):
        np.testing.assert_array_equal(old, new)
    pred.update(extra)
    result = summarize(frame, obs, pred, folds(frame, 5, seed), 4000 if seed == 17 else 0)
    return dict(seed=seed, parity=parity, folds=records, **result)


def benchmark(args, device):
    import fcntl

    start = time.monotonic()
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Launch from the repository root")
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal", "--",
           "study", "blca_patch", "task5_surv", "task6_surv", "server_bench"):
        raise ValueError("Source tree has local changes. Use a clean server checkout.")
    files = code()
    reference = json.loads((ROOT / "study" / "native.json").read_text(encoding="utf-8"))
    data = Inputs(args.uni_sha256, args.rna_sha256)
    print("Cohort dimensions and input digests verified", flush=True)
    meta = dict(
        revision=revision, inputs=data.signature, files=files,
        python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
        scipy=scipy.__version__, pandas=pd.__version__, device=device, seeds=list(SEEDS),
        gpu=(torch.cuda.get_device_name() if device == "cuda" else None),
        cuda=torch.version.cuda,
    )
    run_id = sha256(dump(meta).encode()).hexdigest()[:16]
    output = ROOT / "runs" / "blca_round1" / run_id
    output.mkdir(parents=True, exist_ok=True)
    print("Run directory", output, flush=True)
    lock = (output / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("This run is already active") from None
    manifest = output / "manifest.json"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != dump(meta):
        raise RuntimeError("Run identity changed")
    write(manifest, dump(meta))
    results = {}
    bags = None
    for seed in SEEDS:
        path = output / f"seed_{seed}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (saved["id"] != run_id or saved["result"]["seed"] != seed
                    or saved["digest"] != sha256(dump(saved["result"]).encode()).hexdigest()):
                raise RuntimeError("Saved receipt is inconsistent")
            result = saved["result"]
            print(f"Verified receipt for seed={seed}", flush=True)
        else:
            old = replay(data, seed, reference)
            print(f"Historical parity passed for seed={seed}", old[2], flush=True)
            if bags is None:
                bags = torch.as_tensor(sample_bags(data.ids, args.uni_sha256), device=device)
            result = run_seed(data, bags, seed, old, start)
            if code() != files or git("rev-parse", "HEAD") != revision:
                raise RuntimeError("Source changed during the run")
            digest = sha256(dump(result).encode()).hexdigest()
            write(path, dump(dict(id=run_id, digest=digest, result=result)))
        results[seed] = result
        summary = render(results, len(SEEDS), device, revision)
        write(output / "RETURN.md", summary)
        print("Updated", output / "RETURN.md", flush=True)
    print(summary, flush=True)
    lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--uni-sha256", default=os.getenv("BLCA_UNI_SHA256"))
    parser.add_argument("--rna-sha256", default=os.getenv("BLCA_RNA_SHA256"))
    args = parser.parse_args()
    if not args.smoke_only and not (args.uni_sha256 and args.rna_sha256):
        parser.error("Both trusted feature SHA256 values are required for the real-data run")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(61019)
    with threadpool_limits(limits=1):
        print("Synthetic checks on server, MIL device", device, flush=True)
        smoke(device)
        print("Synthetic checks passed", flush=True)
        if not args.smoke_only:
            benchmark(args, device)


if __name__ == "__main__":
    main()
