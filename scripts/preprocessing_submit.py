#!/usr/bin/env python3
import json
from pathlib import Path
import subprocess

OUT = Path("artifacts/paper_evidence/additional_analyses/preprocessing")


def submit(name, stage, *args, array=None, dependencies=(), gpu=False, mem="48G", hours=12):
    command = [
        "sbatch",
        "--parsable",
        "-p",
        "l40s_public" if gpu else "cs",
        "--job-name",
        "preprocessing-" + name,
        "--cpus-per-task",
        "8",
        "--mem",
        mem,
        "--time",
        f"{hours}:00:00",
        "--output",
        str(OUT / "logs" / f"{name}-%A_%a.out"),
        "--error",
        str(OUT / "logs" / f"{name}-%A_%a.err"),
    ]
    if gpu:
        command += ["--gres", "gpu:1"]
    if array:
        command += ["--array", array]
    if dependencies:
        command += ["--dependency", "afterany:" + ":".join(dependencies)]
    command += ["scripts/slurm_preprocessing.sh", stage, *args]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    job = result.stdout.strip().split(";")[0]
    assert job.isdigit(), result.stdout
    print(name, job, flush=True)
    return job


if __name__ == "__main__":
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    subprocess.run([".venv/bin/python", "scripts/preprocessing_workflow.py", "initialize"], check=True)
    subprocess.run([".venv/bin/python", "scripts/preprocessing_workflow.py", "manifests"], check=True)
    baseline = submit("reported-setting", "reported-setting", hours=4)
    prepare = submit("prepare", "prepare", array="0-12%6", mem="32G", hours=2)
    cpu = submit("cpu", "cpu", array="0-58%12", dependencies=[prepare, baseline], hours=4)
    gpu = submit("scvi", "gpu", array="0-24%6", dependencies=[prepare, baseline], gpu=True, hours=3)
    stack = submit("stack", "stack", array="0-58%12", dependencies=[cpu, gpu], hours=4)
    comps = []
    for method in ["alra", "saver", "dca", "enimpute", "scimpute", "screcover", "scgpt"]:
        comps.append(
            submit(
                method,
                "comparator",
                "--method",
                method,
                array="0-12%6",
                dependencies=[prepare, baseline],
                gpu=method == "scgpt",
                mem="64G",
                hours=12,
            )
        )
    for dataset in ["Pancreas", "Colon"]:
        submit(
            "reported-setting-downstream-" + dataset,
            "reported-setting-downstream",
            "--dataset",
            dataset,
            dependencies=[baseline],
            hours=2,
        )
    tasks = json.loads((OUT / "tasks.json").read_text())
    for setting, dataset in dict.fromkeys((t["setting"], t["unit"]["dataset"]) for t in tasks):
        submit(
            "eval-" + setting + "-" + dataset,
            "evaluate",
            "--setting",
            setting,
            "--dataset",
            dataset,
            dependencies=[stack, *comps] if setting.startswith("hvg") else [stack],
            hours=3,
        )
