"""Optional local BLCA diagnostic, never opens an additional outcome subset.

Rebuild the IFN pathway inside every training split. The pathology PC is
unannotated. Do not combine this cohort with the public concept analysis.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .cohorts import PILOT, pilot_training_ids
from .learn import Grid, ridge
from .survival import nll

PATHWAY = "HALLMARK_INTERFERON_GAMMA_RESPONSE"


class Raw:
    def __init__(self):
        allowed = pilot_training_ids()
        with np.load(PILOT, allow_pickle=False) as f:
            loc = f["split"] == "train"
            ids = f["patient_id"][loc].astype(str)
            if set(ids) != allowed or len(ids) != 159:
                raise ValueError("Use only original training patients")
            (i,) = np.flatnonzero(f["rna_names"] == PATHWAY)
            genes = f["rna_gene_sets"][i].split(", ")
            previous = f["x_rna"][loc, i]
            self.x = f["x_wsi"][loc].astype(float)
            self.frame = pd.DataFrame(
                dict(
                    site=[p[5:7] for p in ids],
                    time=f["time"][loc].astype(float),
                    event=f["event"][loc].astype(float),
                )
            )
        meta = json.loads(
            PILOT.with_name("fold0_cohort_metadata.json").read_text(
                encoding="utf-8-sig"
            )
        )
        values = {}
        with Path(meta["expression"]).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = [v.strip().upper() for v in next(reader)]
            if len(set(header[1:])) != len(header) - 1:
                raise ValueError("Duplicate gene columns")
            cols = [header.index(g) for g in genes]
            for row in reader:
                if not row or row[0].strip().upper() not in allowed:
                    continue
                key = row[0].strip().upper()
                if key in values:
                    raise ValueError("Duplicate patient")
                values[key] = [float(row[j]) for j in cols]
        self.z = np.array([values[k] for k in ids])
        self.previous = previous
        check = self.fit(self.frame)(self.frame)
        self.parity = float(np.max(np.abs(check.ifng.to_numpy() - previous)))
        if (
            self.parity > 1e-10
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.z).all()
        ):
            raise ValueError("Raw pathway did not reproduce legacy training statistics")

    def fit(self, training):
        rows = training.index.to_numpy()
        mx = self.x[rows].mean(0)
        centered = self.x[rows] - mx
        _, vec = np.linalg.eigh(centered @ centered.T)
        direction = vec[:, -1] @ centered
        direction /= np.linalg.norm(direction)
        direction *= np.sign(direction[abs(direction).argmax()])
        mz, sz = self.z[rows].mean(0), self.z[rows].std(0)

        def project(target):
            idx = target.index.to_numpy()
            x = (self.x[idx] - mx) @ direction
            z = np.divide(
                self.z[idx] - mz, sz, out=np.zeros_like(self.z[idx]), where=sz >= 1e-6
            )
            # Generic study code uses these two column names internally.
            return target.assign(til=x, ifng=z.mean(1))

        return project

    def kernel(self, tr, te, joint):
        def block(raw):
            x = raw[tr.index]
            sd = x.std(0)
            sd = np.where(sd >= 1e-6, sd, 1.0)
            a = (x - x.mean(0)) / sd
            b = (raw[te.index] - x.mean(0)) / sd

            def dist(v):
                return np.maximum(
                    0, (v * v).sum(1)[:, None] + (a * a).sum(1) - 2 * v @ a.T
                )

            d = dist(a)
            scale = np.median(d[np.triu_indices(len(a), 1)])
            return np.exp(-d / scale), np.exp(-dist(b) / scale)

        (ax, bx), (az, bz) = block(self.x), block(self.z)

        def combine(x, z):
            return x + z + (x * z if joint else 0)

        K = combine(ax, az)
        new = combine(bx, bz)
        eig, vec = np.linalg.eigh(K)
        keep = eig > 1.0e-9
        f = vec[:, keep] * np.sqrt(eig[keep])
        t = (new @ vec[:, keep]) / np.sqrt(eig[keep])
        return np.column_stack((np.ones(len(f)), f)), np.column_stack(
            (np.ones(len(t)), t)
        )


class NativeGrid(Grid):
    def __init__(self, frame, seed, raw):
        super().__init__(frame, seed)
        self.raw = raw
        self.prepare = raw.fit(frame)
        self.train = self.prepare(frame)
        prepared = []
        for tr, te, r, t, loc in self.parts:
            transform = raw.fit(tr)
            prepared.append((transform(tr), transform(te), r, t, loc))
        self.parts = prepared

    def child(self, k):
        return NativeGrid(self.parts[k][0], self.seed + 1009 * (k + 1), self.raw)

    def kernel_predictions(self, test, joint):
        penalties = (0.05, 0.5, 5.0)
        scores = np.zeros(3)
        for tr, te, r, t, _ in self.parts:
            f, ft = self.raw.kernel(tr, te, joint)
            for j, pen in enumerate(penalties):
                scores[j] += (nll(expit(ft @ ridge(f, r, pen).T), t.y) * t.w).sum()
        f, ft = self.raw.kernel(self.train, test, joint)
        coef = ridge(f, self.risk, penalties[int(scores.argmin())])
        return expit(ft @ coef.T)
