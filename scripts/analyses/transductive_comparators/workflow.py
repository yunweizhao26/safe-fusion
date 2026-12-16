from pathlib import Path
import json
import os
import subprocess
import sys

OUT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/transductive_comparators"
REPO = OUT.parents[3]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
MAIN = OUT.parent / "transductive_main"
DATASETS = ("Pancreas", "Colon", "CRISPRa")
COMPARATORS = ("SVD", "Weighted kNN", "ALRA")
UNITS = json.loads((OUT / "units_manifest.json").read_text())


def evaluate(stage, index):
    import numpy as np
    import fusion_value_bootstrap as bootstrap

    dataset = DATASETS[index]
    destination = OUT / stage / dataset
    destination.mkdir(parents=True, exist_ok=False)
    methods = {"Safe Fusion": "selector_fusion", "Safe Fusion (transductive)": "selector_transductive"}
    methods.update({name: "table_1" for name in COMPARATORS})
    methods.update({name + " (transductive)": "transductive_comparator" for name in COMPARATORS})
    bootstrap.method_families = lambda: methods
    captured = {}
    original = bootstrap.statistics_from_sums

    def capture(sums):
        result = original(sums)
        method = list(methods)[len(captured)]
        captured[method] = result
        return result

    bootstrap.statistics_from_sums = capture
    sys.argv = [
        "fusion_value_bootstrap.py",
        "--units-manifest",
        str(OUT / "units_manifest.json"),
        "--unit-keys",
        *[u["key"] for u in UNITS if u["dataset"] == dataset],
        "--selector-root",
        str(MAIN / "masked/selector_overlay"),
        "--output-dir",
        str(destination),
        "--draws",
        "2000",
        "--seed",
        "1729",
    ]
    bootstrap.main()
    np.savez(
        destination / "bootstrap_statistics.npz",
        **{f"{method}|{stat}": values for method, stats in captured.items() for stat, values in stats.items()},
    )


def fit_alra(index):
    import numpy as np
    from masked_f1_units import load_units_manifest, load_unit, imputation_metadata
    from threadpoolctl import threadpool_info

    unit = load_units_manifest(OUT / "units_manifest.json")[index]
    destination = OUT / "alra" / unit.key
    destination.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        str(OUT / "code/run_alra_baseline.py"),
        "--corrupted",
        str(unit.corrupted),
        "--splits",
        str(unit.splits),
        "--output",
        str(destination),
        "--components",
        "100",
        "--power-iterations",
        "2",
        "--quantile-prob",
        "0.001",
        "--seed",
        "1729",
        "--transductive",
    ]
    pools = threadpool_info()
    assert all(pool["num_threads"] == 8 for pool in pools if pool["user_api"] == "blas"), pools
    subprocess.run(command, check=True)
    data = load_unit(unit)
    metadata = imputation_metadata(destination, data)
    mean = np.load(destination / "mean.npy", mmap_mode="r")
    assert mean.shape == data.counts.shape and mean.dtype == np.float32
    assert np.isfinite(mean).all() and (mean >= 0).all()
    assert metadata["scale"] == "counts" and metadata["seed"] == 1729
    assert metadata["parameters"]["fit_cells"] == len(data.counts)
    assert metadata["parameters"]["test_used_for_fit"] is True


if __name__ == "__main__":
    stage = sys.argv[1]
    index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    if stage == "evaluate":
        evaluate(stage, index)
    elif stage == "alra":
        fit_alra(index)
    else:
        raise ValueError(stage)
