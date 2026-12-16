import json

import pandas as pd

from tables import O, units


def rule_reports(key):
    return [
        json.loads((O / "results/rule" / design / key / "calibration_report.json").read_text())
        for design in ["masked", "recorded"]
    ]


def rule_values(key):
    m, r = reports[key]
    a = m["detection_rule"]
    return [
        100 * a[f]
        for f in [
            "test_fill_fraction",
            "test_masked_f1",
            "best_fill_fraction_in_hindsight",
            "best_masked_f1_in_hindsight",
        ]
    ] + [100 * r["detection_rule"]["test_fill_fraction"]]


def pooled(keys):
    ms = [reports[k][0] for k in keys]
    rs = [reports[k][1] for k in keys]
    n = sum(m["test"]["n_zeros"] for m in ms)
    positives = sum(m["test"]["n_masked_positives"] for m in ms)
    chosen = sum(m["detection_rule"]["test_n_selected"] for m in ms)
    hits = sum(m["detection_rule"]["test_masked_recall"] * m["test"]["n_masked_positives"] for m in ms)
    grid = []
    for i in range(1000):
        selected = sum(m["exact_budget_curve"][i]["n_selected"] for m in ms)
        true = sum(m["exact_budget_curve"][i]["n_true_positive"] for m in ms)
        grid.append((selected / n, 2 * true / (selected + positives)))
    best = max(grid, key=lambda x: x[1])
    rn = sum(r["test"]["n_zeros"] for r in rs)
    rc = sum(r["detection_rule"]["test_n_selected"] for r in rs)
    return [100 * chosen / n, 200 * hits / (chosen + positives), 100 * best[0], 100 * best[1], 100 * rc / rn]


reports = {u.key: rule_reports(u.key) for u in units()}
rows = []


def add(label, values):
    rows.append(dict(zip(["dataset", "chosen", "f1", "best_fraction", "best_f1", "recorded_filled"], [label, *values])))


for tissue in ["colon", "pancreas"]:
    keys = [f"{tissue}_{i}" for i in range(3)]
    add(f"{tissue.title()}, pooled", pooled(keys))
    for i, key in enumerate(keys):
        add(f"{tissue.title()}, fold {i + 1}", rule_values(key))
add("Norman CRISPRa", rule_values("norman_crispra"))
pd.DataFrame(rows).to_csv(O / "results/rule/summary.csv", index=False)
