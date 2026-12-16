#!/usr/bin/env python3

import argparse
import json

from preprocessing_workflow import METHODS, OUT, ROOT, cache, run, write


def source_specs(units):
    included, excluded = [], []
    for name in METHODS[1:]:
        absent = [u["key"] for u in units if not (ROOT / u["imputations"][name] / "mean.npy").exists()]
        if absent:
            excluded.append(dict(method=name, reason="missing_imputation", units=absent))
            continue
        scales = {json.loads((ROOT / u["imputations"][name] / "metadata.json").read_text())["scale"] for u in units}
        if "scgpt_masked_value_score" in scales:
            excluded.append(dict(method=name, reason="native_score_has_no_count_scale_fill"))
            continue
        if not scales <= {"counts", "normalized_expression_1e4", "log1p_cpm"}:
            raise ValueError(f"{name}: unsupported count scale {scales}")
        included.append(name)
    return included, excluded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["Pancreas", "Colon"])
    args = parser.parse_args()
    units = [u for u in json.loads((OUT / "units_manifest.json").read_text()) if u["dataset"] == args.dataset]
    expected = {f"{args.dataset.lower()}_{fold}" for fold in range(3)}
    if {u["key"] for u in units} != expected or len(units) != 3:
        raise ValueError("the downstream evaluation requires exactly three tissue folds")
    methods, excluded = source_specs(units)
    manifest = []
    for unit in units:
        fused = cache({"unit": unit}, "safe_fusion")
        fusion_root = fused.parents[1]
        score = fusion_root / "selectors" / unit["key"] / "safe_fusion_transductive" / "test_scores.npy"
        for source in [
            fused / "mean.npy",
            fused / "metadata.json",
            score,
            *[ROOT / unit[key] for key in ("truth", "corrupted", "splits")],
        ]:
            if not source.is_file():
                raise FileNotFoundError(source)
        configs = {"Safe Fusion": dict(imputation=str(fused), scores=str(score), stable_ties=True)}
        for method in methods:
            source = ROOT / unit["imputations"][method]
            metadata = json.loads((source / "metadata.json").read_text())
            if metadata["scale"] != "counts":
                converted = (
                    OUT
                    / "reported_setting_downstream"
                    / args.dataset
                    / "counts"
                    / unit["key"]
                    / method.replace(" ", "_")
                )
                run(
                    "scripts/count_scale_imputation.py",
                    "--imputation",
                    source,
                    "--corrupted",
                    unit["corrupted"],
                    "--output",
                    converted,
                )
                source = converted
            configs[method] = dict(imputation=str(source))
        manifest.append(
            dict(
                setting="reported",
                dataset=args.dataset,
                key=unit["key"],
                truth=unit["truth"],
                corrupted=unit["corrupted"],
                splits=unit["splits"],
                tie_seed=unit["tie_seed"],
                methods=configs,
            )
        )
    output = OUT / "reported_setting_downstream" / args.dataset
    write(output / "manifest.json", manifest)
    write(output / "excluded_methods.json", excluded)
    run("scripts/preprocessing_downstream.py", "--manifest", output / "manifest.json", "--output", output)


if __name__ == "__main__":
    main()
