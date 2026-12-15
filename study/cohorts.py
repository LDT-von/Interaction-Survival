"""Audit public inputs and construct development-only pairing in memory.

No option returns reserved outcomes. IDs are used within the process only.
"""

from __future__ import annotations

import os
import csv
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "local_data" / "gdc"
PILOT = Path(os.environ.get("BLCA_DATA_DIR", HERE.parent / "local_data" / "blca")) / "fold0_cohort_mean.npz"
PRIMARY = ("BRCA", "LUAD", "UCEC")
SECONDARY = ("CESC", "COAD", "LUSC", "PRAD", "STAD")
CANCERS = PRIMARY + SECONDARY + ("BLCA",)
KEY = "IFNG_score_21050467"
CDR = {
    "age_at_initial_pathologic_diagnosis": "age",
    "gender": "gender",
    "ajcc_pathologic_tumor_stage": "path_stage",
    "clinical_stage": "clinical_stage",
    "OS.time": "time",
    "OS": "event",
    "Redaction": "redaction",
}


def verify_inputs():
    names = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    for a in names:
        path = PUBLIC / a["name"]
        if (
            path.stat().st_size != a["bytes"]
            or sha256(path.read_bytes()).hexdigest() != a["sha256"]
        ):
            raise ValueError("Unrecognized input " + a["name"])
    raw = (HERE / "PROTOCOL.md").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != (HERE / "PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("The locked protocol changed")


def _parse_til(header, row):
    if (
        len(row) != len(header) - 1
        or header[4:12] != header[-8:]
        or header[4] != "til_percentage"
    ):
        raise ValueError("The released TIL table layout has changed")
    first = [p.strip(' "') for p in row[0].split(",")]
    if len(first) != 2 or len(first[0]) != 12 or first[1][:12] != first[0]:
        raise ValueError("Inconsistent slide mapping")
    vals = first + row[1:]
    if vals[4:12] != vals[-8:] or (vals[5] != "NA" and vals[3] != vals[5]):
        raise ValueError("Inconsistent repeated TIL or cluster fields")
    value = float(vals[4]) if vals[4] != "NA" else float("nan")
    if vals[4] != "NA" and not 0 <= value <= 100:
        raise ValueError("Invalid percentage")
    return first[0], first[1], value


def slides(audit):
    with (PUBLIC / "til.tsv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [_parse_til(header, r) for r in reader]
    frame = pd.DataFrame(rows, columns=["pid", "slide", "til"])
    patterns = pd.read_csv(PUBLIC / "patterns.csv").rename(columns={"Slides": "slide"})
    patterns["slide"] = patterns.slide.str.strip()
    frame = frame.merge(
        patterns, how="left", on="slide", validate="1:1", indicator=True
    )
    primary = (frame.slide.str[13:15] == "01") & frame.slide.str.contains(
        "-DX", regex=False
    )
    ink = frame["TIL-On-Ink-Artifacts"].eq("Y")
    ok = primary & ~ink & frame.til.notna()
    audit["slides"] = dict(
        rows=len(frame),
        repeated_eight_fields_verified=len(frame),
        patients=int(frame.pid.nunique()),
        primary_dx=int(primary.sum()),
        missing_percentage=int(frame.til.isna().sum()),
        no_pattern_link=int(frame["_merge"].eq("left_only").sum()),
        ink_flag=int(ink.sum()),
        included=int(ok.sum()),
        included_people=int(frame.loc[ok, "pid"].nunique()),
    )
    frame["brisk"] = frame.PatternLabels.map(
        {
            "Brisk Diffuse": 1.0,
            "Brisk Band-like": 1.0,
            "Non-Brisk Multifocal": 0.0,
            "Non-Brisk Focal": 0.0,
        }
    )
    return (
        frame.loc[ok]
        .groupby("pid")
        .agg(til=("til", "mean"), slides=("slide", "size"), brisk=("brisk", "mean"))
    )


def signatures(audit):
    genes = pd.read_excel(PUBLIC / "definitions.xlsx", sheet_name="Genes")
    genes = genes.loc[genes.SetName == KEY, "Gene"]
    if not len(genes):
        raise ValueError("Missing signature definition")
    with gzip.open(
        PUBLIC / "signatures.tsv.gz", "rt", encoding="utf-8-sig", newline=""
    ) as f:
        r = csv.reader(f, delimiter="\t")
        names = next(r)[2:]
        scores = [row[2:] for row in r if row[:2] == ["Wolf", KEY]]
    if (
        len(scores) != 1
        or len(scores[0]) != len(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected unique samples and one matching signature")
    result = pd.DataFrame(
        {"sample": names, "ifng": pd.to_numeric(scores[0], errors="coerce")}
    )
    result = result.loc[
        result["sample"].str[13:15].eq("01") & np.isfinite(result.ifng)
    ].copy()
    result["pid"] = result["sample"].str[:12]
    result["plate"] = result["sample"].str[21:25]
    audit["signature"] = dict(
        source="Wolf",
        key=KEY,
        definition_rows=len(genes),
        distinct_gene_labels=int(genes.nunique()),
        samples=len(names),
        used=len(result),
        patients=int(result.pid.nunique()),
    )
    return result.groupby("pid").agg(
        ifng=("ifng", "mean"), rna_samples=("sample", "size"), plate=("plate", "min")
    )


def purity():
    frame = pd.read_csv(PUBLIC / "purity.txt", sep="\t")
    frame["pid"] = frame["sample"].str[:12]
    valid = (
        (frame["sample"].str[13:15] == "01")
        & frame["call status"].eq("called")
        & frame.purity.between(0, 1)
    )
    return frame.loc[valid].groupby("pid").purity.median()


def pilot_training_ids():
    if not PILOT.is_file():
        return set()
    with np.load(PILOT, allow_pickle=False) as f:
        people = f["patient_id"].astype(str)
        mask = f["split"] == "train"
    if mask.sum() != 159 or len(set(people)) != len(people):
        raise ValueError("Unexpected legacy split")
    return set(people[mask])


def holdout_sites(cancer, sites):
    sizes = sites.value_counts().to_dict()
    if len(sizes) < 6:
        raise ValueError("Too few sites for fixed splitting")
    order = sorted(sizes, key=lambda s: sha256(f"vi02|{cancer}|{s}".encode()).digest())
    totals = np.cumsum([sizes[s] for s in order[:-5]])
    k = 1 + int(np.argmin(abs(totals - 0.25 * len(sites))))
    return frozenset(order[:k])


def _stage(path_stage, clinical_stage):
    for value in (path_stage, clinical_stage):
        match = re.search(
            r"\b(?:STAGE\s*)?(IV|III|II|I|[1-4])(?:[A-C]|\b)", str(value).upper()
        )
        if match:
            value = match.group(1)
            return float({"I": "1", "II": "2", "III": "3", "IV": "4"}.get(value, value))
    return float("nan")


def _read_allowed(allowed):
    # The workbook is a single public table. Select only approved IDs
    # before extracting any OS, covariate, or redaction field.
    workbook = openpyxl.load_workbook(
        PUBLIC / "cdr.xlsx", read_only=True, data_only=True
    )
    try:
        rows = workbook["TCGA-CDR"].iter_rows(values_only=True)
        columns = {v: i for i, v in enumerate(next(rows))}
        records = []
        for row in rows:
            key = row[columns["bcr_patient_barcode"]]
            if key in allowed:
                records.append([key] + [row[columns[k]] for k in CDR])
    finally:
        workbook.close()
    return pd.DataFrame(records, columns=["pid", *CDR.values()]).set_index(
        "pid", verify_integrity=True
    )


def load():
    verify_inputs()
    audit = {}
    til = slides(audit)
    rna = signatures(audit)
    meta = pd.read_excel(
        PUBLIC / "cdr.xlsx",
        sheet_name="TCGA-CDR",
        usecols=["bcr_patient_barcode", "type"],
    ).rename(columns={"bcr_patient_barcode": "pid"})
    meta = meta.set_index("pid", verify_integrity=True)
    data = meta.join(til).join(rna).join(purity())
    data["site"] = data.index.str[5:7]
    legacy = pilot_training_ids()
    if not legacy:
        warnings.warn("Original split unavailable. BLCA excluded.", stacklevel=2)
    data = data[(data.type != "BLCA") | data.index.isin(legacy)]
    audit["legacy_allowed"] = len(legacy)
    audit["coverage"] = {}
    parts = []
    for kind in CANCERS + ("KIRC",):
        one = data.loc[data.type == kind]
        both = one.dropna(subset=["til", "ifng"])
        summary = dict(
            cdr=len(one),
            pathology=int(one.til.notna().sum()),
            rna=int(one.ifng.notna().sum()),
            paired=len(both),
            multiple_slides=int((both.slides > 1).sum()),
            multiple_rna=int((both.rna_samples > 1).sum()),
        )
        audit["coverage"][kind] = summary
        if kind == "KIRC" or not len(both):
            continue
        held = holdout_sites(kind, both.site) if kind != "BLCA" else frozenset()
        pending = both.site.isin(held)
        dev = both.loc[~pending]
        if set(dev.site) & set(held):
            raise RuntimeError("Site overlap")
        summary.update(
            reserved_sites=len(held),
            reserved_before_os_filter=int(pending.sum()),
            development_before_os_filter=len(dev),
        )
        parts.append(dev)
    dev = pd.concat(parts, verify_integrity=True).sort_index()
    if not set(dev.index[dev.type == "BLCA"]) <= legacy:
        raise RuntimeError("Legacy overlap")
    clinical = _read_allowed(set(dev.index))
    if set(clinical.index) != set(dev.index):
        raise ValueError("Unmatched CDR IDs")
    dev = dev.join(clinical)
    for col in ["age", "event", "time"]:
        dev[col] = pd.to_numeric(dev[col], errors="coerce")
    dev["stage"] = [_stage(a, b) for a, b in zip(dev.path_stage, dev.clinical_stage)]
    dev["male"] = dev.gender.str.upper().map({"MALE": 1.0, "FEMALE": 0.0})
    out = {}
    for kind, one in dev.groupby("type"):
        # Excel stores an empty string here for all non-redacted records.
        bad = one.redaction.fillna("").str.strip().ne("")
        ok = one.event.isin([0.0, 1.0]) & np.isfinite(one.time) & (one.time >= 0)
        patients = one.loc[~bad & ok].copy()
        events = patients.event == 1
        within = events & (patients.time < 1095)
        usable = bool(len(patients) >= 60 and within.sum() >= 10)
        audit["coverage"][kind].update(
            redacted=int(bad.sum()),
            invalid_os=int((~bad & ~ok).sum()),
            development=len(patients),
            sites=int(patients.site.nunique()),
            events=int(events.sum()),
            events_before_1095=int(within.sum()),
            zero_day_events=int((events & patients.time.eq(0)).sum()),
            followup_days=patients.time.quantile([0, 0.5, 1]).tolist()
            if len(patients)
            else [],
            missing={
                k: int(patients[k].isna().sum())
                for k in ("age", "male", "stage", "purity", "brisk")
            },
            eligible=usable,
        )
        if usable:
            out[kind] = patients
    return out, audit


def main():
    _, audit = load()
    (HERE / "cohorts.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(audit["slides"], audit["signature"])
    for k, s in audit["coverage"].items():
        print(
            k,
            *(
                s.get(name, "-")
                for name in (
                    "paired",
                    "reserved_before_os_filter",
                    "development",
                    "events",
                    "events_before_1095",
                    "sites",
                    "eligible",
                )
            ),
        )


if __name__ == "__main__":
    main()
