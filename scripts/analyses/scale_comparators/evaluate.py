#!/usr/bin/env python3

import argparse
import csv
import subprocess
from pathlib import Path
import sys

ROOT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/scale_comparators"
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO / "scripts"))
import scale_evaluate as evaluator

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, required=True)
args = parser.parse_args()
mode = "evaluation"
view = ROOT / mode / f"cells_{args.size}"
view.mkdir(parents=True, exist_ok=True)
original_unit = REPO / "artifacts/paper_evidence/inductive_analyses/scale" / f"cells_{args.size}"
for name in ("masked", "selector"):
    target = view / name
    if not target.is_symlink():
        target.symlink_to(original_unit / name, target_is_directory=True)

work = ROOT / mode / str(args.size)
work.mkdir(parents=True, exist_ok=True)
link = work / f"cells_{args.size}"
if not link.exists():
    link.symlink_to(ROOT / mode / f"cells_{args.size}", target_is_directory=True)
evaluator.SELECTORS = {
    "Safe Fusion": "selector",
    "Selector on scVI": "selector_scvi",
    "Selector on MAGIC": "selector_magic",
}
evaluator.METHODS = {
    name: f"fits/{slug}"
    for name, slug in [
        ("DCA", "dca"),
        ("scGPT", "scgpt"),
        ("EnImpute", "enimpute"),
        ("scImpute", "scimpute"),
        ("scRecover", "screcover"),
    ]
}

latest = {
    stage: job for stage, size, job in csv.reader((ROOT / "jobs.tsv").open(), delimiter="\t") if int(size) == args.size
}
raw = subprocess.check_output(
    ["sacct", "-n", "-X", "-P", "-j", ",".join(latest.values()), "--format=JobID,State"], text=True
)
states = {parts[0]: parts[1] for line in raw.splitlines() if len(parts := line.split("|")) >= 2}
for name, relative in list(evaluator.METHODS.items()):
    if states.get(latest.get(relative.split("/")[-1], "")) != "COMPLETED":
        evaluator.METHODS[name] = "not_completed/" + relative
for name, relative in list(evaluator.SELECTORS.items()):
    if name != "Safe Fusion" and states.get(latest.get(relative, "")) != "COMPLETED":
        evaluator.SELECTORS[name] = "not_completed/" + relative
evaluator.RANKED_AS_STORED.add("scgpt_masked_value_score")
unit = ROOT / mode / f"cells_{args.size}"
for name in ("selector_scvi", "selector_magic", "fits"):
    target = unit / name
    if not target.is_symlink():
        target.symlink_to(ROOT / f"cells_{args.size}" / name, target_is_directory=True)
sys.argv = ["scale_evaluate.py", "--root", str(work), "--sizes", str(args.size), "--seed", "1729", "--draws", "2000"]
evaluator.main()
