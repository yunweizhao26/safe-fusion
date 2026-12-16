#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))
sys.path.insert(0, str(REPOSITORY / "scripts"))

from masked_f1_units import add_root_arguments
from masked_f1_units import count_scale_values
from masked_f1_units import imputation_metadata
from masked_f1_units import EVIDENCE
from masked_f1_units import load_unit
from masked_f1_units import NATIVE_SCALES
from masked_f1_units import STACKED_COMPARATORS
from masked_f1_units import UnitData
from masked_f1_units import units_from_args
from selector_attribution import Candidates
from selector_attribution import fit_scores
from selector_attribution import selector_features
from selector_attribution import teacher_feature_names
from stacked_selector_baselines import candidate_keys
from stacked_selector_baselines import exact_budget_curve
from fit_safe_fusion import fused_value
from safefusion_benchmark.imputations import order_hash
from safefusion_benchmark.imputations import write_imputation
from safefusion_benchmark.hashing import sha256_file
from training_target_inputs import inner_test_cells

FUSION_VALUE_ROOT = EVIDENCE / "benchmark_builds" / "fusion_value"
UNIT_KEYS = (
    "pancreas_0",
    "pancreas_1",
    "pancreas_2",
    "colon",
    "norman_crispra",
)
INDUCTIVE_TEACHERS = (
    "Gene median",
    "SVD",
    "Weighted kNN",
    "MAGIC (inductive)",
    "scVI (inductive)",
)
TRANSDUCTIVE_TEACHERS = (
    "gene_median",
    "svd_impute",
    "graph_smooth",
    "magic",
    "scvi",
)
DEFAULT_FAMILIES = (
    "fusion",
    "leave_one_out",
    "architecture",
    "stacked",
    "transductive",
)
FAMILIES = (
    *DEFAULT_FAMILIES,
    "transductive_leave_one_out",
    "transductive_architecture",
    "transductive_feature_group",
    "transductive_subsets",
)


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    sources: tuple[str, ...]
    architecture: str
    feature_variant: str = "full"

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "_", self.name.lower()).strip("_")


def variants(include_subsets: bool = False) -> list[Variant]:
    transductive_sources = tuple(f"transductive:{name}" for name in TRANSDUCTIVE_TEACHERS)
    result = [Variant("Safe Fusion", "fusion", INDUCTIVE_TEACHERS, "mlp")]
    result += [
        Variant(
            f"Safe Fusion without {teacher}",
            "leave_one_out",
            tuple(name for name in INDUCTIVE_TEACHERS if name != teacher),
            "mlp",
        )
        for teacher in INDUCTIVE_TEACHERS
    ]
    result += [
        Variant(
            "Safe Fusion (logistic)",
            "architecture",
            INDUCTIVE_TEACHERS,
            "logistic",
        ),
        Variant(
            "Safe Fusion (gradient boosting)",
            "architecture",
            INDUCTIVE_TEACHERS,
            "hist_gbdt",
        ),
    ]
    result += [Variant(f"{name} (stacked)", "stacked", (name,), "mlp") for name in STACKED_COMPARATORS]
    result.append(
        Variant(
            "Safe Fusion (transductive)",
            "transductive",
            transductive_sources,
            "mlp",
        )
    )
    result += [
        Variant(
            f"Safe Fusion (transductive) without {teacher}",
            "transductive_leave_one_out",
            tuple(f"transductive:{name}" for name in TRANSDUCTIVE_TEACHERS if name != teacher),
            "mlp",
        )
        for teacher in TRANSDUCTIVE_TEACHERS
    ]
    result += [
        Variant(
            "Safe Fusion (transductive, logistic)",
            "transductive_architecture",
            transductive_sources,
            "logistic",
        ),
        Variant(
            "Safe Fusion (transductive, gradient boosting)",
            "transductive_architecture",
            transductive_sources,
            "hist_gbdt",
        ),
    ]
    result += [
        Variant(
            "Safe Fusion (transductive), teacher features only",
            "transductive_feature_group",
            transductive_sources,
            "mlp",
            feature_variant="teacher_only",
        ),
        Variant(
            "Safe Fusion (transductive), context features only",
            "transductive_feature_group",
            transductive_sources,
            "mlp",
            feature_variant="context_only",
        ),
    ]
    if include_subsets:
        result += [subset_variant(mask) for mask in range(1, 32)]
    return result


def subset_variant(mask: int) -> Variant:
    if not 1 <= mask <= 31:
        raise ValueError("subset mask must be in 1..31")
    return Variant(
        f"Safe Fusion (transductive subset {mask:02d})",
        "transductive_subsets",
        tuple(f"transductive:{teacher}" for index, teacher in enumerate(TRANSDUCTIVE_TEACHERS) if mask & (1 << index)),
        "mlp",
    )


def fitting_masks(data: UnitData, unit, inner: bool, seed: int):
    value_fit = np.isin(data.split, ["development", "validation"])
    selector_fit = data.split == unit.fit_split
    evaluation = data.split == "test"
    if inner:
        rows = np.flatnonzero(value_fit)
        held = inner_test_cells(
            data.unit_labels[rows],
            data.split[rows],
            unit.dataset == "CRISPRa",
            seed,
        )
        evaluation = np.zeros(len(data.split), dtype=bool)
        evaluation[rows[held]] = True
        value_fit &= ~evaluation
        selector_fit &= ~evaluation
    if not value_fit.any() or not selector_fit.any() or not evaluation.any():
        raise ValueError("fitting and evaluation partitions must be nonempty")
    if np.any(value_fit & evaluation) or np.any(selector_fit & evaluation):
        raise ValueError("fitting and evaluation cells overlap")
    return selector_fit, value_fit, evaluation


def source_imputation(source: str, unit, transductive_root: Path) -> Path:
    if source.startswith("transductive:"):
        return transductive_root / unit.key / source.split(":", 1)[1]
    return unit.imputations[source]


def source_values(
    imputation: Path,
    data: UnitData,
    fit: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, str]:
    fit_values, scale = count_scale_values(imputation, data, *fit)
    test_values, _ = count_scale_values(imputation, data, *test)
    if scale in NATIVE_SCALES:
        offset = float(np.min(fit_values))
        fit_values, test_values = fit_values - offset, test_values - offset
    return fit_values, test_values, scale


def main() -> None:
    parser = argparse.ArgumentParser()
    add_root_arguments(parser)
    parser.add_argument(
        "--unit",
        help=("Unit to fit (with --variants), or use --array-index. One of --unit-keys."),
    )
    parser.add_argument(
        "--unit-keys",
        nargs="+",
        default=list(UNIT_KEYS),
        help=(
            "Units of the manifest that --unit and --array-index address, in"
            " array order (default: the fusion-value units)."
        ),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Variant names (default: every variant of --families).",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=FAMILIES,
        default=list(DEFAULT_FAMILIES),
    )
    parser.add_argument(
        "--array-index",
        type=int,
        default=None,
        help=("Fit one (unit, variant) pair: unit index // number of variants, variant index %% number of variants."),
    )
    parser.add_argument(
        "--list-variants",
        action="store_true",
        help="Print the variants of --families and exit.",
    )
    parser.add_argument(
        "--unit-paths",
        action="store_true",
        help=(
            "Print the masked input, coordinates, splits and standard MAGIC,"
            " scVI and SAVER imputations of --unit and exit."
        ),
    )
    parser.add_argument("--output-root", type=Path, default=FUSION_VALUE_ROOT / "selectors")
    parser.add_argument(
        "--transductive-root",
        type=Path,
        default=FUSION_VALUE_ROOT / "transductive",
    )
    parser.add_argument("--max-fit-rows", type=int, default=2_000_000)
    parser.add_argument("--score-batch-rows", type=int, default=250_000)
    parser.add_argument(
        "--subset-mask",
        type=int,
        choices=range(1, 32),
        help="Fit one transductive subset; bits follow TRANSDUCTIVE_TEACHERS.",
    )
    parser.add_argument(
        "--refit-fused-value",
        action="store_true",
        help="Refit the boosted fused value on the retained teachers.",
    )
    parser.add_argument(
        "--inner-split",
        action="store_true",
        help="Evaluate the existing 20%% inner donor/cell split, excluding it from both supervised fits.",
    )
    parser.add_argument(
        "--save-fused-imputation",
        action="store_true",
        help="Also save the full refitted count-scale matrix as a fused_value imputation.",
    )
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.save_fused_imputation and not args.refit_fused_value:
        parser.error("--save-fused-imputation requires --refit-fused-value")

    if args.unit is not None and args.unit not in args.unit_keys:
        parser.error(f"--unit must be one of {args.unit_keys}")
    selected = [variant for variant in variants(include_subsets=True) if variant.family in args.families]
    if args.variants is not None:
        by_name = {variant.name: variant for variant in variants(include_subsets=True)}
        unknown = sorted(set(args.variants) - set(by_name))
        if unknown:
            raise ValueError(f"unknown variants: {unknown}")
        selected = [by_name[name] for name in args.variants]
    if args.subset_mask is not None:
        selected = [subset_variant(args.subset_mask)]
    if args.list_variants:
        print("\n".join(f"{variant.family}\t{variant.name}" for variant in selected))
        print(
            f"array tasks for these variants: 0-{len(args.unit_keys) * len(selected) - 1}",
            file=sys.stderr,
        )
        return
    if args.unit_paths:
        unit = {unit.key: unit for unit in units_from_args(args, args.seed)}[args.unit]
        print(
            " ".join(
                str(path)
                for path in (
                    unit.corrupted,
                    unit.coordinates,
                    unit.splits,
                    unit.imputations["MAGIC"],
                    unit.imputations["scVI"],
                    unit.imputations["SAVER"],
                )
            )
        )
        return
    if args.array_index is not None:
        unit_key = args.unit_keys[args.array_index // len(selected)]
        selected = [selected[args.array_index % len(selected)]]
    elif args.unit is not None:
        unit_key = args.unit
    else:
        parser.error("give --unit or --array-index")

    unit = {unit.key: unit for unit in units_from_args(args, args.seed)}[unit_key]
    data = load_unit(unit)
    counts = data.counts
    fit_mask, value_fit_mask, test_mask = fitting_masks(data, unit, args.inner_split, args.seed)
    gene_mean = np.log1p(np.mean(counts[fit_mask], axis=0))
    gene_dropout = np.mean(counts[fit_mask] <= 0, axis=0)
    log_library = {
        "calibrated_selective_fill": np.log1p(counts.sum(axis=1)),
        "stacked_selector_baselines": np.log1p(data.library),
    }

    fit_rows, fit_cols = candidate_keys(counts, fit_mask, data.masked, args.max_fit_rows, args.seed)
    test_rows, test_cols = np.where((counts == 0) & test_mask[:, None])
    fit_labels = data.masked[fit_rows, fit_cols].astype(np.int8)
    test_labels = data.masked[test_rows, test_cols].astype(np.int8)

    for variant in selected:
        started = time.perf_counter()
        imputations = [source_imputation(source, unit, args.transductive_root) for source in variant.sources]
        fit_stack, test_stack, scales = [], [], []
        for imputation in imputations:
            fit_values, test_values, scale = source_values(
                imputation, data, (fit_rows, fit_cols), (test_rows, test_cols)
            )
            fit_stack.append(fit_values)
            test_stack.append(test_values)
            scales.append(scale)
        names = teacher_feature_names(list(variant.sources))
        convention = "stacked_selector_baselines" if variant.family == "stacked" else "calibrated_selective_fill"
        prediction = None
        value_report = None
        if args.refit_fused_value:
            teachers = {}
            for source, imputation in zip(variant.sources, imputations):
                metadata = imputation_metadata(imputation, data)
                if metadata.get("scale") != "counts" or not metadata.get("parameters", {}).get("transductive"):
                    raise ValueError(f"value refit requires a transductive count-scale teacher: {imputation}")
                teachers[source] = np.maximum(
                    np.load(imputation / "mean.npy", mmap_mode="r", allow_pickle=False),
                    0.0,
                ).astype(np.float32)
                if teachers[source].shape != counts.shape:
                    raise ValueError(f"teacher shape differs from input: {imputation}")
            prediction, value_report = fused_value(
                counts,
                value_fit_mask,
                pd.read_parquet(unit.coordinates),
                teachers,
                "boosted",
                args.seed,
            )
            del teachers

        def candidates(rows, cols, labels, stack) -> Candidates:
            placeholder = np.zeros(len(rows), dtype=np.float32)
            values = np.stack(stack)
            return Candidates(
                rows=rows,
                cols=cols,
                labels=labels,
                features=selector_features(
                    values,
                    gene_mean[cols],
                    gene_dropout[cols],
                    log_library[convention][rows],
                ),
                fused_values=(placeholder if prediction is None else prediction[rows, cols]),
                teacher_values=values,
                truth_values=placeholder,
                feature_names=names,
            )

        fit_score, test_score, model_report = fit_scores(
            variant.feature_variant,
            variant.architecture,
            candidates(fit_rows, fit_cols, fit_labels, fit_stack),
            candidates(test_rows, test_cols, test_labels, test_stack),
            args.max_fit_rows,
            args.score_batch_rows,
            args.seed,
        )
        output = args.output_root / unit.key / variant.slug
        output.mkdir(parents=True, exist_ok=True)
        if args.refit_fused_value or args.inner_split:
            for name, values in (("test_rows", test_rows), ("test_cols", test_cols)):
                np.save(output / f"{name}.npy", values, allow_pickle=False)
        if prediction is not None:
            np.save(
                output / "test_fused_values.npy",
                prediction[test_rows, test_cols],
                allow_pickle=False,
            )
            if args.save_fused_imputation:
                write_imputation(
                    output / "fused_value",
                    prediction,
                    {
                        "method": "safe_fusion",
                        "scale": "counts",
                        "method_version": metadata.get("method_version", "unavailable"),
                        "input_sha256": sha256_file(unit.corrupted),
                        "coordinates_sha256": sha256_file(unit.coordinates),
                        "cell_ids": data.cell_ids,
                        "gene_ids": data.gene_ids,
                        "cell_order_sha256": order_hash(data.cell_ids),
                        "gene_order_sha256": order_hash(data.gene_ids),
                        "training_splits": sorted(set(data.split[value_fit_mask])),
                        "training_data": {
                            "cell_ids_sha256": order_hash(np.asarray(data.cell_ids)[value_fit_mask].tolist())
                        },
                        "seed": args.seed,
                        "parameters": {**value_report, "transductive": True, "test_labels_used_for_fit": False},
                    },
                )
        np.save(
            output / "test_scores.npy",
            test_score.astype(np.float32),
            allow_pickle=False,
        )
        report = {
            "variant": variant.name,
            "family": variant.family,
            "architecture": variant.architecture,
            "sources": list(variant.sources),
            "imputations": [str(path) for path in imputations],
            "stored_scales": scales,
            "features": list(names),
            "feature_convention": convention,
            "dataset": unit.dataset,
            "unit": unit.key,
            "fit_split": unit.fit_split,
            unit.fit_split: {
                "n_zeros": len(fit_labels),
                "n_masked_positives": int(fit_labels.sum()),
                "roc_auc": float(roc_auc_score(fit_labels, fit_score)),
                "pr_auc": float(average_precision_score(fit_labels, fit_score)),
            },
            "test": {
                "n_zeros": len(test_labels),
                "n_masked_positives": int(test_labels.sum()),
                "roc_auc": float(roc_auc_score(test_labels, test_score)),
                "pr_auc": float(average_precision_score(test_labels, test_score)),
            },
            "test_candidate_order": ("row-major (cell, gene) order of the zeros of the held-out cells"),
            "test_labels_used_for_training": False,
            "seed": args.seed,
            "model": model_report,
            **({"fused_value": value_report} if value_report is not None else {}),
            **(
                {
                    "inner_split": True,
                    "evaluation_role": "inner_validation",
                    "inner_split_implementation": "training_target_inputs.inner_test_cells",
                    "value_fit_cell_ids": np.asarray(data.cell_ids)[value_fit_mask].tolist(),
                    "selector_fit_cell_ids": np.asarray(data.cell_ids)[fit_mask].tolist(),
                    "evaluation_cell_ids": np.asarray(data.cell_ids)[test_mask].tolist(),
                    "early_stopping": "unchanged internal validation split of inner-training entries only",
                    "standardization": "selector inner-training candidates only",
                }
                if args.inner_split
                else {}
            ),
            "elapsed_seconds": time.perf_counter() - started,
            "exact_budget_curve": exact_budget_curve(test_score, test_labels),
        }
        (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
        print(
            json.dumps(
                {
                    "unit": unit.key,
                    "variant": variant.name,
                    "test_pr_auc": round(report["test"]["pr_auc"], 5),
                    "elapsed_seconds": round(report["elapsed_seconds"], 1),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
