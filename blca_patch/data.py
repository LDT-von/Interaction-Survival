"""No patient cache, no outcome outside the original training subset."""

from collections import defaultdict
import os
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from study.native import Raw, PILOT, pilot_training_ids

UNI = Path(os.environ.get("BLCA_UNI_DIR", PILOT.parent / "uni"))
CHANNELS = 16
PROJECTION_SEED = 61019


def projectors(d):
    g = torch.Generator().manual_seed(PROJECTION_SEED)
    return F.normalize(torch.randn(d, CHANNELS, generator=g), dim=0)


def statistics(bag, directions):
    """Frozen, patient-local sufficient statistics for positive patch attention."""
    if (
        bag.ndim != 2
        or bag.shape[1] != directions.shape[0]
        or not len(bag)
        or not torch.isfinite(bag).all()
        or (bag.norm(dim=1) == 0).any()
    ):
        raise ValueError("Invalid UNI bag")
    scores = F.normalize(bag, dim=1) @ directions
    scores = (scores - scores.mean(0)) / scores.std(0, unbiased=False).clamp_min(1e-6)
    phi = torch.softmax(scores, dim=1)
    count = phi.sum(0)
    token = phi.T @ bag / count[:, None]
    mass = count / len(bag)
    if not torch.allclose(mass @ token, bag.mean(0), rtol=2e-5, atol=2e-5):
        raise ArithmeticError("Inconsistent patch mass")
    return token, mass, phi


def expression(ids):
    path = json.loads(
        PILOT.with_name("fold0_cohort_metadata.json").read_text(encoding="utf-8-sig")
    )["expression"]
    allowed = set(ids)
    data = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        genes = [x.strip().upper() for x in next(reader)[1:]]
        for row in reader:
            if not row:
                continue
            key = row[0].strip().upper()
            if key in allowed:
                if key in data:
                    raise ValueError("Duplicate expression record")
                data[key] = np.asarray(row[1:], float)
    if len(genes) != len(set(genes)) or set(data) != allowed:
        raise ValueError("Ambiguous expression lookup")
    z = np.stack([data[p] for p in ids])
    if z.shape != (159, 1577) or not np.isfinite(z).all():
        raise ValueError("Unexpected expression matrix")
    return z, genes


class Cohort:
    def __init__(self, root=UNI):
        self.native = Raw()
        self.frame = self.native.frame
        with np.load(PILOT, allow_pickle=False) as a:
            ids = a["patient_id"][a["split"] == "train"].astype(str).tolist()
        if (
            set(ids) != pilot_training_ids()
            or len(ids) != 159
            or self.frame.event.sum() != 70
        ):
            raise ValueError("Unexpected training cohort")
        self.z, genes = expression(ids)
        lookup = defaultdict(list)
        for file in sorted(Path(root).glob("*.pt")):
            key = file.name[:12]
            if key in ids and file.name[13:15] == "01" and "-DX" in file.name:
                lookup[key].append(file)
        if set(lookup) != set(ids):
            raise ValueError("Incomplete primary DX coverage")
        channels = projectors(1024)
        tokens, masses, volumes = [], [], []
        digest = sha256()
        for i, key in enumerate(ids):
            matrices = [
                torch.load(f, map_location="cpu", weights_only=True).float()
                for f in lookup[key]
            ]
            bag = matrices[0] if len(matrices) == 1 else torch.cat(matrices)
            digest.update(len(bag).to_bytes(8, "little"))
            digest.update(bag.contiguous().numpy().data)
            token, mass, _ = statistics(bag, channels)
            tokens.append(token.numpy())
            masses.append(mass.numpy())
            volumes.append(len(bag))
            del bag, matrices
            if (i + 1) % 40 == 0:
                print("Loaded UNI", i + 1, flush=True)
        self.x = np.stack(tokens)
        self.mass = np.stack(masses)
        self.spec = dict(
            training=len(ids),
            events=int(self.frame.event.sum()),
            events_before_3y=int(
                ((self.frame.event == 1) & (self.frame.time < 1095)).sum()
            ),
            slides=sum(map(len, lookup.values())),
            patches=sum(volumes),
            patches_min=min(volumes),
            patches_max=max(volumes),
            dim=self.x.shape[-1],
            channels=CHANNELS,
            projection_seed=PROJECTION_SEED,
            genes=len(genes),
            uni_sha256=digest.hexdigest(),
            rna_sha256=sha256(
                ("\n".join(genes)).encode() + self.z.tobytes()
            ).hexdigest(),
            scope="Original fold-0 training only. One subject per row.",
        )
        print({k: v for k, v in self.spec.items() if "sha" not in k}, flush=True)

    def transform(self, index):
        """Fit moments from training rows only, giving each person equal mass."""
        x = self.x[index].astype(float)
        freq = self.mass[index, :, None].astype(float)
        mu = (freq * x).sum(1).mean(0)
        sd = np.sqrt((freq * (x - mu) ** 2).sum(1).mean(0))
        z = self.z[index]
        return tuple(
            torch.tensor(v, dtype=torch.float32) for v in (mu, sd, z.mean(0), z.std(0))
        )

    def tensors(self):
        return tuple(
            torch.as_tensor(t, dtype=torch.float32) for t in (self.x, self.mass, self.z)
        )
