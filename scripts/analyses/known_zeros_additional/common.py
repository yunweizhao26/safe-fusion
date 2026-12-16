import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
O = ROOT / "artifacts/paper_evidence/transductive_analyses/known_zeros_additional"
MAIN = O.parent
INDUCTIVE = MAIN.parent / "inductive_analyses/comparators"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import evaluate_knockdown_zero_analyses as kd
from masked_f1_units import COUNT_SCALE

spec = importlib.util.spec_from_file_location("label_sex", ROOT / "scripts/analyses/label_baselines/sex/evaluate.py")
sex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sex)
VIEW = MAIN / "transductive_references/knockdown/evaluation_inputs"
ARGS = argparse.Namespace(
    deploy_root=str(VIEW / "deployment"),
    analysis_root=str(VIEW / "analysis"),
    norman_root=str(VIEW / "norman"),
    norman_benchmark=str(MAIN.parent / "benchmark_builds/fold_specific/norman_crispra"),
)
SCREENS = ["adamson_crispri", "norman_crispra"]
UNITS = SCREENS + [f"{tissue}_{i}" for tissue in ["pancreas", "colon"] for i in range(3)]


def base(unit):
    return (
        kd.screen_inputs(unit, ARGS).deploy
        if unit in SCREENS
        else MAIN / "transductive_references/sex_zeros/deployment_benchmark" / unit
    )


def zero_scores(unit, method, data, rows, cols, library):
    path = O / "fits" / method.lower() / unit
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["cell_ids"] == list(data.obs_names) and metadata["gene_ids"] == list(data.var_names)
    values = np.load(path / "mean.npy", mmap_mode="r")[rows, cols].astype(np.float64)
    if method != "scGPT":
        values = np.maximum(COUNT_SCALE[metadata["scale"]](values, library[rows]), 0)
    assert np.isfinite(values).all()
    return values
