#!/usr/bin/env python3

import csv
from pathlib import Path
import re
import subprocess
import sys
import pandas as pd

ROOT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/scale_comparators"
REPO = ROOT.parents[3]
SIZES = (25000, 50000, 100000, 200000)
sys.path.insert(0, str(REPO / "scripts"))
from scale_report import gigabytes

jobs = list(csv.reader((ROOT / "jobs.tsv").open(), delimiter="\t"))
fields = [
    "JobID",
    "State",
    "ElapsedRaw",
    "MaxRSS",
    "ExitCode",
    "Start",
    "End",
    "AllocCPUS",
    "Timelimit",
    "NodeList",
    "ReqMem",
    "Partition",
    "AllocTRES",
    "TRESUsageInMax",
]
raw = subprocess.check_output(
    ["sacct", "-n", "-P", "-j", ",".join(j[2] for j in jobs), "--format=" + ",".join(fields)], text=True
)
records = {r["JobID"]: r for r in csv.DictReader(raw.splitlines(), fieldnames=fields, delimiter="|")}
resources = []
for stage, size, job in jobs:
    r = records.get(job, {})
    b = records.get(job + ".batch", {})
    peak = gigabytes(b.get("MaxRSS", ""))
    gpu = re.search(r"gres/gpumem=([0-9.]+[KMGT]?)", b.get("TRESUsageInMax", ""))
    source = "sacct" if pd.notna(peak) else "unavailable"
    resources.append(
        {
            "stage": stage,
            "cells": int(size),
            "job": job,
            "state": r.get("State", "UNKNOWN"),
            "elapsed_seconds": int(r.get("ElapsedRaw") or 0),
            "peak_memory_gib": peak,
            "sacct_peak_memory_gib": peak,
            "peak_memory_source": source,
            "peak_gpu_memory_gib": gigabytes(gpu.group(1)) if gpu else float("nan"),
            "allocated_tres": r.get("AllocTRES", ""),
            "exit_code": r.get("ExitCode", ""),
            "start": r.get("Start", ""),
            "end": r.get("End", ""),
            "cpus": r.get("AllocCPUS", ""),
            "time_limit": r.get("Timelimit", ""),
            "node": r.get("NodeList", ""),
            "requested_memory": r.get("ReqMem", ""),
            "partition": r.get("Partition", ""),
        }
    )
pd.DataFrame(resources).to_csv(ROOT / "resources.csv", index=False)
frames = []
for n in SIZES:
    path = ROOT / "evaluation" / str(n) / "results/paired_differences.csv"
    if path.exists():
        frames.append(pd.read_csv(path))
if frames:
    pd.concat(frames, ignore_index=True).to_csv(ROOT / "paired_differences.csv", index=False)
for filename in ("method_summary.csv", "masked_f1_curves.csv", "method_availability.csv"):
    paths = [ROOT / "evaluation" / str(n) / "results" / filename for n in SIZES]
    parts = [pd.read_csv(p) for p in paths if p.exists()]
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(ROOT / filename, index=False)
