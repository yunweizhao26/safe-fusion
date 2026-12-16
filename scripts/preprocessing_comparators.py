#!/usr/bin/env python3

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import socket
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "artifacts/paper_evidence/additional_analyses/preprocessing"
PYTHON = ROOT / ".venv/bin/python"
COUNT_METHODS = ("dca", "dca_zinb", "enimpute", "scimpute", "screcover")
CLUSTER_METHODS = ("enimpute", "scimpute", "screcover")
METHODS = (*COUNT_METHODS, "saver", "scgpt", "alra", "scvi_zinb")


def command_for(method, unit, output, ncores, kcluster=None):
    common = [
        "--corrupted",
        str(unit["corrupted"]),
        "--splits",
        str(unit["splits"]),
        "--output",
        str(output),
    ]
    coordinate = ["--coordinates", str(unit["coordinates"])]
    seed = ["--seed", "1729"]
    if method in COUNT_METHODS:
        command = [
            str(PYTHON),
            "scripts/standard_imputers/run_published_method.py",
            "--method",
            method,
            *common,
            *coordinate,
            "--ncores",
            str(ncores),
            *seed,
        ]
        if method in CLUSTER_METHODS:
            if kcluster is None:
                raise ValueError(f"{method} requires the input's kcluster file")
            command += ["--kcluster-json", str(kcluster)]
        return command
    if method == "saver":
        return [
            str(PYTHON),
            "scripts/run_saver_baseline.py",
            *common,
            "--ncores",
            str(ncores),
            *seed,
        ]
    if method == "alra":
        return [
            str(PYTHON),
            "scripts/analyses/transductive_comparators/run_alra_baseline.py",
            *common,
            "--transductive",
            "--components",
            "100",
            "--power-iterations",
            "2",
            "--quantile-prob",
            "0.001",
            *seed,
        ]
    if method == "scgpt":
        return [
            str(ROOT / ".venv-baselines/bin/python"),
            "scripts/run_scgpt_gene_prediction.py",
            "--corrupted",
            str(unit["corrupted"]),
            "--output",
            str(output),
            *coordinate,
            "--ckpt-dir",
            "external_data/baselines/scgpt_human",
            "--batch-size",
            "64",
            "--gene-batch-size",
            "512",
            "--device",
            "cuda",
            *seed,
        ]
    if method == "scvi_zinb":
        return [
            str(ROOT / ".conda-scvi/bin/python"),
            "scripts/standard_imputers/run_scvi_zinb.py",
            *common,
            *coordinate,
            "--epochs",
            "200",
            *seed,
        ]
    raise ValueError(f"unknown method {method!r}")


def run(command, log, environment):
    if not Path(command[0]).is_file() or not (ROOT / command[1]).is_file():
        raise FileNotFoundError(f"missing runtime or runner: {command[:2]}")
    with log.open("w") as handle:
        subprocess.run(
            command,
            check=True,
            cwd=ROOT,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-json", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT):
        parser.error("--output must be inside the preprocessing directory")
    if (output / "mean.npy").exists():
        raise FileExistsError(f"{output} already holds a imputation")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = {"method": args.method, "unit_json": str(args.unit_json), "commands": []}
    environment = dict(os.environ)
    if args.method == "saver":
        with socket.socket() as probe:
            probe.bind(("", 0))
            environment["R_PARALLEL_PORT"] = str(probe.getsockname()[1])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["XDG_CACHE_HOME"] = str(output / "cache")
    environment["NUMBA_CACHE_DIR"] = str(output / "cache/numba")
    environment["MPLCONFIGDIR"] = str(output / "cache/matplotlib")
    try:
        unit = json.loads(args.unit_json.read_text())
        for key in ("corrupted", "coordinates", "splits"):
            unit[key] = str((ROOT / unit[key]).resolve())
            if not Path(unit[key]).is_file():
                raise FileNotFoundError(unit[key])
        ncores = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        kcluster = None
        if args.method in CLUSTER_METHODS:
            digest = hashlib.sha256()
            with Path(unit["corrupted"]).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            cluster_root = OUTPUT_ROOT / "kcluster"
            cluster_root.mkdir(parents=True, exist_ok=True)
            kcluster = cluster_root / f"{digest.hexdigest()}.json"
            with kcluster.with_suffix(".lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not kcluster.exists():
                    command = [
                        str(ROOT / ".venv-scanpy/bin/python"),
                        "scripts/standard_imputers/estimate_kcluster.py",
                        "--corrupted",
                        unit["corrupted"],
                        "--output",
                        str(kcluster),
                        "--seed",
                        "1729",
                    ]
                    status["commands"].append(command)
                    run(command, output / "kcluster.log", environment)
                cluster = json.loads(kcluster.read_text())
                if int(cluster["kcluster"]) < 1:
                    raise ValueError("kcluster must be positive")
            status["kcluster_json"] = str(kcluster)
        command = command_for(args.method, unit, output, ncores, kcluster)
        status["commands"].append(command)
        run(command, output / "fit.log", environment)
        if not (output / "mean.npy").is_file() or not (output / "metadata.json").is_file():
            raise RuntimeError("runner exited without a complete output imputation")
        status["status"] = "completed"
    except Exception as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        (output / "refit_status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
