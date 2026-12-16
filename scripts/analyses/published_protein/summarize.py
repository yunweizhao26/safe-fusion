import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "artifacts/paper_evidence/transductive_analyses/published_protein"
METHODS = ["saver", "dca", "scimpute", "screcover", "enimpute", "scgpt", "alra"]
LABELS = dict(
    safe_fusion="Safe Fusion",
    svd="SVD",
    svd_all_cells="SVD, all cells",
    weighted_knn="Weighted kNN",
    weighted_knn_all_cells="Weighted kNN, all cells",
    scvi="scVI",
    magic="MAGIC",
    p_nonzero="scVI nonzero probability",
    fused_value="Fused value",
    target_baseline="Target baseline",
    ifng_score="Interferon-gamma score",
    library_size="Library size",
    cell_zero_score="Cell zero score",
    saver="SAVER",
    dca="DCA",
    scimpute="scImpute",
    screcover="scRecover",
    enimpute="EnImpute",
    scgpt="scGPT",
    alra="ALRA",
)


def pick(frame, name, metric, paired=False):
    col = "comparator" if paired else "ranking"
    scope = "control" if metric == "control" else "all"
    resampling = "cells_within_replicate" if metric == "control" else "target_clusters"
    stat = {
        "pooled": "pooled_spearman",
        "within": "within_target_spearman",
        "control": "pooled_spearman",
        "partial": "partial_spearman",
    }[metric]
    f = frame[
        (frame[col] == name) & (frame.scope == scope) & (frame.resampling == resampling) & (frame.statistic == stat)
    ]
    if metric == "partial":
        f = f[f.covariates == "target_ifng_library"]
    assert len(f) <= 1, (name, metric, len(f))
    return f.iloc[0] if len(f) else None


def interval(row, field="estimate"):
    if row is None or pd.isna(row[field]):
        return "NA"
    return f"{row[field]:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}]"


def main():
    associations = []
    pairs = []
    estimates = []
    failures = []
    for block in ["small", "full"]:
        for method in ["existing"] + METHODS:
            dest = OUT / "evaluation" / method / block
            status = (
                json.loads((dest / "status.json").read_text())
                if (dest / "status.json").exists()
                else dict(status="missing", error="No completed evaluation receipt")
            )
            if status["status"] != "completed":
                failures.append(dict(block=block, method=method) | status)
                continue
            a = pd.read_csv(dest / "association.csv")
            p = pd.read_csv(dest / "paired_differences.csv")
            s = pd.read_csv(dest / "estimates.csv")
            if method != "existing":
                a = a[a.ranking == method]
                s = s[s.ranking == method]
            associations.append(a.assign(block=block))
            pairs.append(p.assign(block=block))
            estimates.append(s)
    association = pd.concat(associations, ignore_index=True)
    paired = pd.concat(pairs, ignore_index=True)
    se = pd.concat(estimates, ignore_index=True)

    for failure in failures:
        if failure["method"] == "existing":
            continue
        block, method = failure["block"], failure["method"]
        template = association[(association.block == block) & (association.ranking == "safe_fusion")].copy()
        template["ranking"] = method
        template[["estimate", "ci_low", "ci_high"]] = np.nan
        template["defined_draws"] = 0
        association = pd.concat([association, template], ignore_index=True)
        t = template.drop(columns=["defined_draws"]).rename(
            columns={"ranking": "comparator", "estimate": "safe_fusion_minus_comparator"}
        )
        paired = pd.concat([paired, t], ignore_index=True)
    failed_keys = {(r["block"], r["method"]) for r in failures}
    undefined = association[association.ranking.isin(METHODS) & association.estimate.isna()]
    undefined = undefined.loc[[key not in failed_keys for key in zip(undefined.block, undefined.ranking)]]
    undefined.to_csv(OUT / "undefined_associations.csv", index=False)
    association.to_csv(OUT / "association.csv", index=False)
    paired.to_csv(OUT / "paired_differences.csv", index=False)
    se.to_csv(OUT / "estimates.csv", index=False)
    pd.DataFrame(
        failures, columns=["block", "method", "status", "error", "traceback", "job_id"]
    ).to_csv(OUT / "failures.csv", index=False)
    table = []
    supplement = []
    paired_rows = []
    for block in ["small", "full"]:
        a = association[association.block == block]
        p = paired[paired.block == block]
        names = [
            "safe_fusion",
            "svd" if block == "small" else "svd_all_cells",
            "weighted_knn" if block == "small" else "weighted_knn_all_cells",
            "scvi",
            "magic",
            "p_nonzero",
            "fused_value",
            *METHODS,
            "target_baseline",
            "ifng_score",
            "library_size",
        ]
        for name in names:
            row = dict(
                block=block,
                ranking=name,
                method_label=LABELS[name],
                fit_cells=3400 if block == "small" else 20156,
                evaluated_zeros=655 if block == "small" else 4083,
            )
            for metric, stat in [("pooled", "pooled_spearman"), ("within_target", "within_target_spearman")]:
                v = se[(se.block == block) & (se.ranking == name) & (se.statistic == stat)]
                if len(v):
                    r = v.iloc[0]
                    row.update(
                        {
                            metric + "_estimate": r.estimate,
                            metric + "_se": r.se,
                            metric: f"{r.estimate:.3f} +/- {r.se:.3f}"
                            if np.isfinite([r.estimate, r.se]).all()
                            else "NA",
                        }
                    )
                else:
                    row.update({metric + "_estimate": np.nan, metric + "_se": np.nan, metric: "NA"})
            table.append(row)
            supplement.append(
                dict(
                    block=block,
                    ranking=name,
                    method_label=LABELS[name],
                    **{m: interval(pick(a, name, m)) for m in ["pooled", "within", "control", "partial"]},
                )
            )
            if name != "safe_fusion":
                paired_rows.append(
                    dict(
                        block=block,
                        comparator=name,
                        method_label=LABELS[name],
                        **{
                            m: interval(pick(p, name, m, True), "safe_fusion_minus_comparator")
                            for m in ["pooled", "within", "control", "partial"]
                        },
                    )
                )
    pd.DataFrame(table).to_csv(OUT / "protein_main_rows.csv", index=False)
    pd.DataFrame(supplement).to_csv(OUT / "protein_supplement_rows.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / "paired_rows.csv", index=False)


if __name__ == "__main__":
    main()
