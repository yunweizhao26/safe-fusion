#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
OUTPUT = ROOT / "artifacts/paper_evidence/additional_analyses/teacher_subsets"
TEACHERS = ("gene_median", "svd_impute", "graph_smooth", "magic", "scvi")
COMPARATORS = (*TEACHERS, "alra", "saver", "scgpt", "dca", "scimpute", "screcover", "enimpute")


def commands(unit: dict, output: Path, method: str, mask: int | None, manifest: Path, cpus: int) -> list[list[str]]:
    result = []
    standard = ["--corrupted", unit["corrupted"], "--coordinates", unit["coordinates"], "--splits", unit["splits"]]
    transductive = [
        "--input",
        unit["corrupted"],
        "--coordinates",
        unit["coordinates"],
        "--splits",
        unit["splits"],
        "--transductive",
        "--seed",
        "1729",
    ]
    selected = [name for bit, name in enumerate(TEACHERS) if mask & (1 << bit)] if mask else [method]
    for name in selected:
        target = output / "transductive" / unit["key"] / name if mask else output / "imputation"
        if name in TEACHERS[:3]:
            result.append([PY, "scripts/fit_safe_fusion.py", "--method", name, *transductive, "--output", str(target)])
        elif name in ("magic", "scvi"):
            raw = output / "raw" / name if mask else target
            executable = str(ROOT / f".conda-{name}/bin/python")
            extras = ["--n-jobs", str(cpus)] if name == "magic" else ["--epochs", "200"]
            result.append(
                [
                    executable,
                    f"scripts/run_{name}_baseline.py",
                    *standard,
                    "--output",
                    str(raw),
                    "--seed",
                    "1729",
                    *extras,
                ]
            )
            if mask:
                result.append(
                    [
                        PY,
                        "scripts/count_scale_imputation.py",
                        "--imputation",
                        str(raw),
                        "--corrupted",
                        unit["corrupted"],
                        "--output",
                        str(target),
                    ]
                )
        elif name in ("alra", "saver"):
            extras = ["--seed", "1729"]
            if name == "saver":
                extras += ["--ncores", str(cpus)]
            script = f"scripts/run_{name}_baseline.py"
            if name == "alra":
                script = "scripts/analyses/transductive_comparators/run_alra_baseline.py"
                extras.append("--transductive")
            result.append(
                [
                    PY,
                    script,
                    "--corrupted",
                    unit["corrupted"],
                    "--splits",
                    unit["splits"],
                    "--output",
                    str(target),
                    *extras,
                ]
            )
        elif name == "scgpt":
            result.append(
                [
                    str(ROOT / ".venv-baselines/bin/python"),
                    "scripts/run_scgpt_gene_prediction.py",
                    "--corrupted",
                    unit["corrupted"],
                    "--coordinates",
                    unit["coordinates"],
                    "--output",
                    str(target),
                    "--ckpt-dir",
                    "external_data/baselines/scgpt_human",
                    "--batch-size",
                    "64",
                    "--gene-batch-size",
                    "512",
                    "--device",
                    "cuda",
                    "--seed",
                    "1729",
                ]
            )
        else:
            extra = []
            if name in ("scimpute", "screcover", "enimpute"):
                cluster = output / "kcluster.json"
                result.append(
                    [
                        str(ROOT / ".venv-scanpy/bin/python"),
                        "scripts/standard_imputers/estimate_kcluster.py",
                        "--corrupted",
                        unit["corrupted"],
                        "--output",
                        str(cluster),
                        "--seed",
                        "1729",
                    ]
                )
                extra = ["--kcluster-json", str(cluster)]
            result.append(
                [
                    PY,
                    "scripts/standard_imputers/run_published_method.py",
                    "--method",
                    name,
                    *standard,
                    "--output",
                    str(target),
                    "--ncores",
                    str(cpus),
                    "--seed",
                    "1729",
                    *extra,
                ]
            )
    if mask:
        result.append(
            [
                PY,
                "scripts/fusion_value_selectors.py",
                "--units-manifest",
                str(manifest),
                "--unit",
                unit["key"],
                "--unit-keys",
                unit["key"],
                "--transductive-root",
                str(output / "transductive"),
                "--output-root",
                str(output / "selectors"),
                "--subset-mask",
                str(mask),
                "--refit-fused-value",
                "--seed",
                "1729",
            ]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--units-manifest", type=Path)
    parser.add_argument("--unit")
    parser.add_argument("--output", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--subset-mask", type=int, choices=range(1, 32))
    choice.add_argument("--method", choices=COMPARATORS)
    args = parser.parse_args()
    if not (args.units_manifest and args.unit and args.output and (args.subset_mask or args.method)):
        parser.error("--units-manifest, --unit, --output and one of --subset-mask/--method are required")
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT):
        parser.error(f"output must be beneath {OUTPUT}")
    matches = [item for item in json.loads(args.units_manifest.read_text()) if item["key"] == args.unit]
    if len(matches) != 1:
        parser.error(f"expected exactly one manifest unit named {args.unit}")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    plan = commands(matches[0], output, args.method or "", args.subset_mask, args.units_manifest, cpus)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("fresh fitting must run inside Slurm")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    output.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for variable in ("TMPDIR", "SLURM_TMPDIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "HF_HOME"):
        directory = output / variable.lower()
        directory.mkdir()
        environment[variable] = str(directory)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[variable] = str(cpus)
    record = dict(
        unit=args.unit,
        subset_mask=args.subset_mask,
        method=args.method,
        job_id=os.environ["SLURM_JOB_ID"],
        commands=plan,
        steps=[],
    )
    started = time.monotonic()
    try:
        for index, command in enumerate(plan):
            step_start = time.monotonic()
            cwd = ROOT
            if "scripts/run_scvi_baseline.py" in command:
                command = command.copy()
                command[1] = str(ROOT / command[1])
                for flag in ("--corrupted", "--coordinates", "--splits"):
                    position = command.index(flag) + 1
                    command[position] = str((ROOT / command[position]).resolve())
                cwd = output
            with (output / f"step_{index:02d}.log").open("w") as log:
                run = subprocess.run(command, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT)
            record["steps"].append(
                dict(command=command, returncode=run.returncode, seconds=time.monotonic() - step_start)
            )
            if run.returncode:
                raise subprocess.CalledProcessError(run.returncode, command)
        record["state"] = "completed"
    except BaseException as error:
        record.update(state="failed", failure=repr(error))
        raise
    finally:
        record["driver_seconds"] = time.monotonic() - started
        (output / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
