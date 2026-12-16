import json, os, sys, subprocess
from pathlib import Path

REPO = Path.cwd()
E = REPO / "artifacts/paper_evidence"
O = E / "transductive_analyses/value_tables"
T = E / "transductive_analyses/transductive_main"
D = E / "transductive_analyses/transductive_downstream"
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(REPO / "scripts/analyses/transductive_main")]
import numpy as np
import pandas as pd
import evaluate_value_accuracy as va
from common import units, fusion_root
from thinning import specs

TEACHERS = list(va.TEACHERS)


def link(src, dst):
    src, dst = Path(src), Path(dst)
    assert src.exists(), src
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        assert dst.resolve() == src.resolve()
    elif not dst.exists():
        dst.symlink_to(src.resolve())


def run(script, *args):
    cmd = [str(REPO / ".venv/bin/python"), str(REPO / script), *map(str, args)]
    with (O / "commands.jsonl").open("a") as f:
        f.write(json.dumps(cmd) + "\n")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def model_view(u):
    src = fusion_root(u) / "transductive" / u.key
    dst = O / "models/masked" / u.key
    for name in TEACHERS + ["safe_fusion"]:
        link(src / {"magic_inductive": "magic", "scvi_inductive": "scvi"}.get(name, name), dst / name)
    return dst


def fit_linear(index):
    jobs = [("masked", u, None, None) for u in units()] + [("thinning", u, key, root) for u, key, root, p in specs()]
    kind, u, key, root = jobs[index]
    if kind == "masked":
        dest = model_view(u)
        inp = u.corrupted
        coords = u.coordinates
    else:
        dest = O / "models/thinning" / key
        src = T / "thinning" / key / "mask-trained"
        for name in TEACHERS + ["safe_fusion"]:
            link(src / {"magic_inductive": "magic", "scvi_inductive": "scvi"}.get(name, name), dest / name)
        inp = root / "mask_trained" / key / "input/hybrid.h5ad"
        coords = root / "mask_trained" / key / "input/coordinates.parquet"
    args = sum((["--teacher-imputation", dest / n] for n in TEACHERS), [])
    run(
        "scripts/fit_safe_fusion.py",
        "--method",
        "safe_fusion",
        "--input",
        inp,
        "--coordinates",
        coords,
        "--splits",
        u.splits,
        "--output",
        dest / "safe_fusion_linear",
        "--value-model",
        "linear",
        "--transductive",
        "--seed",
        1729,
        *args,
    )


def masked():
    frames = []
    for u in units():
        va.UNIT_KEYS[u.key] = (
            {"Pancreas": "pancreas", "Colon": "colon", "CRISPRa": "norman_crispra"}[u.dataset],
            u.unit_column,
        )
        spec = dict(
            input=u.corrupted,
            coordinates=u.coordinates,
            splits=u.splits,
            methods_root=model_view(u),
            selector=D / "masked" / u.key / "transductive/selector",
        )

        va.FRACTIONS = (0.01, 0.05, 0.10)
        frames.append(va.table_unit(u.key, spec))
    frame = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(1729)
    tables = [[], [], []]
    for dataset, part in frame.groupby("dataset", sort=True):
        n = part.bio_unit.nunique()
        draws = rng.integers(0, n, size=(2000, n))
        for dest, rows in zip(tables, va.dataset_tables(dataset, part, draws)):
            dest.extend(rows)
    dest = O / "results/masked"
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(["log_error", "error_removed", "log_error_strata"], tables):
        pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "linear":
        fit_linear(int(os.environ["SLURM_ARRAY_TASK_ID"]))
    elif task == "masked":
        masked()
    else:
        raise ValueError(task)
