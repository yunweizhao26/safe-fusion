#!/usr/bin/env python3
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import subprocess

ROOT = Path("artifacts/paper_evidence/additional_analyses/teacher_subsets")
UNITS = ["pancreas_0", "pancreas_1", "pancreas_2", "colon_0", "colon_1", "colon_2", "norman_crispra"]
RUNTIME_UNITS = ["pancreas_0", "colon_0", "norman_crispra"]
METHODS = [
    "graph_smooth",
    "svd_impute",
    "alra",
    "saver",
    "magic",
    "scvi",
    "scgpt",
    "dca",
    "scimpute",
    "screcover",
    "enimpute",
]
FIELDS = [
    "JobID",
    "JobIDRaw",
    "JobName",
    "State",
    "ElapsedRaw",
    "TotalCPU",
    "CPUTimeRAW",
    "MaxRSS",
    "AllocCPUS",
    "Partition",
    "AllocTRES",
    "TRESUsageInAve",
    "TRESUsageInMax",
    "NodeList",
    "ExitCode",
    "Start",
    "End",
]


def register(rows):
    with (ROOT / "jobs.jsonl").open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def submit(command, rows):
    result = subprocess.check_output(["sbatch", "--parsable", *command], text=True).strip()
    job = result.split(";")[0]
    for row in rows:
        row["JobIDRaw"] = job + ("_" + str(row.pop("array_index")) if "array_index" in row else "")
    register(rows)
    print(job, flush=True)
    return job


def account():
    submitted_jobs = [json.loads(line) for line in (ROOT / "jobs.jsonl").read_text().splitlines()]
    jobs = sorted(set(row["JobIDRaw"].split("_")[0] for row in submitted_jobs))
    output = subprocess.check_output(
        ["sacct", "-j", ",".join(jobs), "--parsable2", "--noheader", "--format", ",".join(FIELDS)], text=True
    )
    records = {}
    for values in csv.reader(output.splitlines(), delimiter="|"):
        row = dict(zip(FIELDS, values))
        records[row["JobID"]] = row
    result = []
    for item in submitted_jobs:
        identifier = item["JobIDRaw"]
        record = records.get(identifier)
        if record is None:
            parent = identifier.split("_")[0] + "_["
            record = next((row for key, row in records.items() if key.startswith(parent)), None)
        record = dict(record or {"JobIDRaw": identifier, "State": "UNAVAILABLE"})
        batch = records.get(identifier + ".batch", {})
        row = dict(item)
        row.update(record)
        row["job_id"] = identifier
        row["MaxRSS"] = batch.get("MaxRSS") or record.get("MaxRSS", "")
        for key in ["TRESUsageInAve", "TRESUsageInMax"]:
            row[key] = batch.get(key) or record.get(key, "")
        result.append(row)
    columns = ["kind", "unit", "subset_mask", "method", "job_id", *FIELDS]
    with (ROOT / "resources.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["outer", "inner", "runtime", "comparators", "external", "resources"])
    args = parser.parse_args()
    if args.stage == "resources":
        account()
        return
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    if args.stage in ["outer", "inner"]:
        rows = [dict(kind=args.stage, unit=UNITS[i // 31], subset_mask=i % 31 + 1, array_index=i) for i in range(217)]
        submit(
            [
                "--array=0-216%28",
                "--output=" + str(ROOT / "logs" / (args.stage + "-%A_%a.out")),
                "scripts/slurm_teacher_subsets_fit.sh",
                args.stage,
            ],
            rows,
        )
        return
    if args.stage == "external":
        chosen = json.loads((ROOT / "selection.json").read_text())["dataset"]["chosen_mask"]
        for unit in [u["key"] for u in json.loads((ROOT / "external/units_manifest.json").read_text())]:
            for mask in dict.fromkeys([31, chosen]):
                submit(
                    [
                        "--job-name=external-cost",
                        "scripts/slurm_teacher_subsets_external.sh",
                        "--unit",
                        unit,
                        "--subset-mask",
                        str(mask),
                    ],
                    [dict(kind="external_runtime", unit=unit, subset_mask=mask, method=None)],
                )
        return
    kind = "runtime_subset" if args.stage == "runtime" else "runtime_comparator"
    choices = (
        [(mask, None) for mask in range(1, 32)] if args.stage == "runtime" else [(None, method) for method in METHODS]
    )
    for unit in RUNTIME_UNITS:
        for mask, method in choices:
            label = f"{unit}-" + (f"subset-{mask:02d}" if mask else method)
            command = [
                "--job-name=teacher-runtime",
                "scripts/slurm_teacher_subsets_runtime.sh",
                "--units-manifest",
                str(ROOT / "units_manifest.json"),
                "--unit",
                unit,
                "--output",
                str(ROOT / "runtime" / label),
            ]
            command += ["--subset-mask", str(mask)] if mask else ["--method", method]
            submit(command, [dict(kind=kind, unit=unit, subset_mask=mask, method=method)])


if __name__ == "__main__":
    main()
