"""Strict input checks. Nothing patient-level is saved by the runner."""

import csv
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch

from blca_patch.data import Cohort, PILOT, UNI, expression

EXPECTED = dict(
    training=159, events=70, events_before_3y=62, slides=207, patches=3334052,
    dim=1024, genes=1577, channels=16,
)
PATCH_CAP = 512


def clinical(ids):
    path = os.getenv("BLCA_R1_CLINICAL")
    if not path:
        return None
    rows = {}
    allowed = set(ids)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader) != ["patient_id", "age", "male", "stage"]:
            raise ValueError("Unexpected baseline clinical schema")
        for row in reader:
            if not row or row[0] not in allowed:
                continue
            if len(row) != 4 or row[0] in rows:
                raise ValueError("Ambiguous baseline clinical row")
            try:
                age, male, stage = map(float, row[1:])
            except ValueError:
                raise ValueError("Non-numeric clinical field") from None
            if not (0 < age <= 120 and male in (0, 1) and stage in (1, 2, 3, 4)):
                raise ValueError("Invalid age, sex or stage")
            rows[row[0]] = (age, male, stage)
    if set(rows) != allowed:
        raise ValueError("Clinical coverage must include all training patients")
    return np.array([rows[key] for key in ids], dtype=float)


def sample_bags(ids, expected_digest):
    """Second sequential read for actual per-patch MIL. Verify the exact same input."""
    paths = sorted(Path(UNI).glob("*.pt"))
    rng = np.random.default_rng(61020)
    result = np.empty((len(ids), PATCH_CAP, 1024), np.float32)
    digest = sha256()
    for i, key in enumerate(ids):
        files = [p for p in paths if p.name[:12] == key
                 and p.name[13:15] == "01" and "-DX" in p.name]
        bag = torch.cat([torch.load(p, map_location="cpu", weights_only=True).float()
                         for p in files]).contiguous().numpy()
        digest.update(len(bag).to_bytes(8, "little"))
        digest.update(bag.data)
        result[i] = bag[rng.choice(len(bag), PATCH_CAP, replace=False)]
        del bag
    if digest.hexdigest() != expected_digest:
        raise ValueError("MIL bags differ from the verified cohort")
    return result


class Inputs:
    def __init__(self, uni_digest, rna_digest):
        self.c = c = Cohort()
        checks = dict(EXPECTED, uni_sha256=uni_digest, rna_sha256=rna_digest)
        if any(c.spec[k] != v for k, v in checks.items()):
            raise ValueError("Cohort count, feature dimension or digest changed")
        with np.load(PILOT, allow_pickle=False) as npz:
            ids = npz["patient_id"][npz["split"] == "train"].astype(str).tolist()
            groups = npz["rna_gene_sets"].astype(str).tolist()
        z, genes = expression(ids)
        if (len(set(ids)) != 159 or not c.frame.index.equals(c.frame.reset_index(drop=True).index)
                or not np.array_equal(c.z, z)):
            raise ValueError("Input row order changed")
        lookup = {g: j for j, g in enumerate(genes)}
        self.mapping = np.zeros((len(genes), len(groups)))
        for j, group in enumerate(groups):
            keys = {g.strip().upper() for g in group.split(",") if g.strip()}
            if not keys or not keys.issubset(lookup):
                raise ValueError("Pathway genes are absent from the verified RNA file")
            self.mapping[[lookup[g] for g in keys], j] = 1.0 / len(keys)
        self.mean = np.einsum("nk,nkd->nd", c.mass.astype(float), c.x.astype(float))
        self.views = c.tensors()
        self.clinical = clinical(ids)
        self.ids = ids
        self.signature = dict(
            **c.spec, pathways=len(groups),
            npz_sha256=sha256(PILOT.read_bytes()).hexdigest(),
            clinical_sha256=(sha256(self.clinical.tobytes()).hexdigest()
                             if self.clinical is not None else None),
            patch_cap=PATCH_CAP,
        )
