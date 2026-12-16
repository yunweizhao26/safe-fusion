import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from feature_importance_permute import OUT, ROOT, KEYS
from selector_attribution import predict_scores_in_batches
from masked_f1_units import UNIT_FRACTIONS

sys.path.insert(0, str(ROOT / "scripts/analyses/label_baselines/masked"))
from evaluate import compiled_ap

DATASETS = ["Pancreas", "Colon", "Norman"]


def weights_for(names):
    draws = np.random.default_rng(1729).integers(0, len(names), (2000, len(names)))
    return np.vstack(
        [
            np.ones(len(names), dtype=np.int32),
            np.array([np.bincount(row, minlength=len(names)) for row in draws], dtype=np.int32),
        ]
    )


def count_metrics(scores, labels, groups, nonzero, n_groups):
    order = np.argsort(-scores, kind="stable")
    positive = np.bincount(groups, weights=labels, minlength=n_groups)
    result = np.zeros((n_groups, 10, 3), dtype=np.float64)
    for j, fraction in enumerate(UNIT_FRACTIONS):
        selected = order[: max(1, int(round(fraction * len(scores))))]
        selected = selected[nonzero[selected]]
        result[:, j, 0] = np.bincount(groups[selected], minlength=n_groups)
        result[:, j, 1] = np.bincount(groups[selected], weights=labels[selected], minlength=n_groups)
        result[:, j, 2] = positive
    return result


def f1_boot(counts, weights):
    return np.mean(
        2 * (weights @ counts[:, :, 1]) / ((weights @ counts[:, :, 0]) + (weights @ counts[:, :, 2])), axis=1
    )


def interval(values):
    assert np.isfinite(values).all(), "Undefined bootstrap metric; stop rather than silently filter"
    return [float(values[0]), *np.quantile(values[1:], [0.025, 0.975]).tolist()]


def load_fold(key, configuration):
    path = OUT / "refit" / key / configuration
    features = np.load(path / "test_features.npy", mmap_mode="r")
    names, groups = np.unique(np.load(path / "units.npy"), return_inverse=True)
    model = joblib.load(path / "model.joblib")
    return {
        "key": key,
        "X": features,
        "names": names,
        "groups": groups,
        "weights": weights_for(names),
        "model": model,
        "scores": np.load(path / "test_scores.npy"),
        "labels": np.load(path / "labels.npy"),
        "nonzero": np.load(path / "nonzero_fusion.npy"),
        "features": json.loads((path / "features.json").read_text()),
        "rng": np.random.default_rng(1729),
    }


def run(index):
    started = time.monotonic()
    dataset = DATASETS[index // 18]
    factor = index % 18
    labelled = factor >= 8
    feature = factor - 8 if labelled else factor
    configuration = "labels" if labelled else "label_free"
    keys = KEYS[:3] if dataset == "Pancreas" else KEYS[3:6] if dataset == "Colon" else KEYS[6:]
    dest = OUT / "analysis" / dataset / configuration / f"feature_{feature}"
    dest.mkdir(parents=True, exist_ok=False)
    folds = [load_fold(key, configuration) for key in keys]
    names = np.concatenate([[f"{f['key']}:{x}" for x in f["names"]] for f in folds])
    assert names.tolist() == sorted(names.tolist())
    offsets = np.cumsum([0] + [len(f["names"]) for f in folds])
    groups = np.concatenate([f["groups"] + offsets[i] for i, f in enumerate(folds)])
    y = np.concatenate([f["labels"] for f in folds])
    pooled_weights = weights_for(names)
    np.save(dest / "bootstrap_weights.npy", pooled_weights, allow_pickle=False)
    scopes = keys + (["pooled"] if len(keys) > 1 else [])
    statistics = {s: {"ap": [], "f1": [], "counts": []} for s in scopes}
    for permutation in range(-1, 20):
        scores = []
        counts = []
        for f in folds:
            if permutation < 0:
                score = f["scores"]
            else:
                X = np.array(f["X"])
                X[:, feature] = X[f["rng"].permutation(len(X)), feature]
                m = f["model"]
                score = predict_scores_in_batches(m["model"], m["scaler"], X, m["indices"], m["batch_rows"])
                del X
            c = count_metrics(score, f["labels"], f["groups"], f["nonzero"], len(f["names"]))
            stats = statistics[f["key"]]
            stats["counts"].append(c)
            stats["f1"].append(f1_boot(c, f["weights"]))
            stats["ap"].append(compiled_ap(score, f["labels"], f["groups"], f["weights"]))
            if permutation < 0:
                assert np.isclose(
                    stats["ap"][-1][0], average_precision_score(f["labels"], score), rtol=1e-13, atol=1e-13
                )
            scores.append(score)
            counts.append(c)
        if len(folds) > 1:
            stats = statistics["pooled"]
            stats["counts"].append(np.concatenate(counts))
            stats["f1"].append(f1_boot(np.concatenate(counts), pooled_weights))
            stats["ap"].append(compiled_ap(np.concatenate(scores), y, groups, pooled_weights))
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "configuration": configuration,
                    "feature": feature,
                    "permutation": permutation,
                    "elapsed": time.monotonic() - started,
                }
            ),
            flush=True,
        )
        for scope, stats in statistics.items():
            np.savez(dest / f"{scope}_statistics.npz", **{k: np.array(v) for k, v in stats.items()})
    rows = []
    for scope, stats in statistics.items():
        for metric in ("ap", "f1"):
            values = np.array(stats[metric])
            drop = values[0] - values[1:].mean(axis=0)
            base = interval(values[0])
            perm = interval(values[1:].mean(axis=0))
            effect = interval(drop)
            rows.append(
                {
                    "dataset": dataset,
                    "scope": scope,
                    "configuration": configuration,
                    "feature_index": feature,
                    "feature": folds[0]["features"][feature],
                    "metric": "average_precision" if metric == "ap" else "mean_masked_f1",
                    "baseline": base[0],
                    "baseline_lower": base[1],
                    "baseline_upper": base[2],
                    "permuted_mean": perm[0],
                    "permuted_lower": perm[1],
                    "permuted_upper": perm[2],
                    "drop": effect[0],
                    "lower": effect[1],
                    "upper": effect[2],
                    "n_bootstrap_units": len(names)
                    if scope == "pooled"
                    else len(next(f for f in folds if f["key"] == scope)["names"]),
                    "n_permutations": 20,
                    "bootstrap_draws": 2000,
                }
            )
    pd.DataFrame(rows).to_csv(dest / "importance.csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
