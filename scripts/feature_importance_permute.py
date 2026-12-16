import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import joblib
import numpy as np
import selector_attribution as attribution
import calibrated_selective_fill as selective_fill

ROOT = Path.cwd()
OUT = ROOT / "artifacts/paper_evidence/additional_analyses/feature_importance"
REF = ROOT / "artifacts/paper_evidence/transductive_analyses/transductive_references"
sys.path.insert(0, str(ROOT / "scripts/analyses/label_baselines/masked"))
import evaluate as existing

KEYS = [f"pancreas_{i}" for i in range(3)] + [f"colon_{i}" for i in range(3)] + ["norman_crispra"]


def command_for(key, labelled, output):
    cmd = json.loads((existing.OUT / "refit" / key / "command.json").read_text())
    cmd = cmd[: cmd.index("--score-gene")]
    cmd[cmd.index("--output-dir") + 1] = str(output)
    if key.startswith(("pancreas_", "colon_")):
        source = REF / "sex_zeros/masked_donor" / key
        plain = (
            ROOT
            / (
                "artifacts/paper_evidence/benchmark_builds/fusion_value/transductive"
                if key.startswith("pancreas")
                else "artifacts/paper_evidence/inductive_analyses/colon_crossfit/fusion_value/transductive"
            )
            / key
        )
        replacements = {
            str(source / "safe_fusion_donor"): str(plain / "safe_fusion"),
            str(source / "graph_smooth_donor"): str(plain / "graph_smooth"),
            str(source / "scvi_donor"): str(plain / "scvi"),
        }
    else:
        source = REF / "knockdown/masked" / key
        replacements = {
            str(source / a): str(source / b)
            for a, b in [
                ("safe_fusion_condition", "safe_fusion"),
                ("graph_smooth_condition", "graph_smooth"),
                ("scvi_inductive_condition", "scvi_inductive"),
            ]
        }
    if not labelled:
        cmd = [replacements.get(x, x) for x in cmd]
        for flag in ("--condition-column", "--condition-feature-source"):
            if flag in cmd:
                i = cmd.index(flag)
                del cmd[i : i + 2]
    return cmd


def main(index):
    key, labelled = KEYS[index // 2], bool(index % 2)
    output = OUT / "refit" / key / ("labels" if labelled else "label_free")
    output.mkdir(parents=True, exist_ok=False)
    command = command_for(key, labelled, output)
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    saved_predict = attribution.predict_scores_in_batches
    saved_fit = selective_fill.fit_scores
    capture = {}

    def predict(model, scaler, features, indices, batch_rows):
        result = saved_predict(model, scaler, features, indices, batch_rows)
        capture.update(model=model, scaler=scaler, indices=indices, batch_rows=batch_rows)
        return result

    def fit(*args, **kwargs):
        result = saved_fit(*args, **kwargs)
        test = args[3]
        assert test.features.shape[1] == (10 if labelled else 8)
        np.save(output / "test_features.npy", test.features, allow_pickle=False)
        np.save(output / "test_scores.npy", result[1], allow_pickle=False)
        np.save(output / "labels.npy", test.labels, allow_pickle=False)
        (output / "features.json").write_text(json.dumps(list(test.feature_names)) + "\n")
        joblib.dump(capture, output / "model.joblib")
        return result

    attribution.predict_scores_in_batches = predict
    selective_fill.fit_scores = fit
    selective_fill.write_imputation = lambda path, matrix, metadata: None
    sys.argv = command[1:]
    selective_fill.main()
    dataset = "Pancreas" if key.startswith("pancreas") else "Colon" if key.startswith("colon") else key
    unit = next(u for u in existing.units_for(dataset) if u.key == key)
    data = existing.load_unit(unit)
    rows, cols = np.where((data.counts == 0) & (data.split == "test")[:, None])
    assert np.array_equal(data.masked[rows, cols], np.load(output / "labels.npy"))
    np.save(output / "units.npy", data.unit_labels[rows].astype(str), allow_pickle=False)
    fusion = Path(command[command.index("--fusion-imputation") + 1])
    np.save(
        output / "nonzero_fusion.npy", np.load(fusion / "mean.npy", mmap_mode="r")[rows, cols] != 0, allow_pickle=False
    )
    print(key, output.name, "complete", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
