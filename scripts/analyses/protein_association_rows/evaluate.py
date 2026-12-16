import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/protein_association_rows"
RESULTS = OUT.parent
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_protein_within_state as e


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--block", choices=["small", "full"], required=True)
    parser.add_argument("--include-p-nonzero", action="store_true")
    parser.add_argument("--include-magic", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    small = args.block == "small"
    frame_path = RESULTS / (
        "protein_full/small_panel/evaluation/pdl1_cells.parquet"
        if small
        else "protein_full_evaluation/full/evaluation/pdl1_cells.parquet"
    )
    source = RESULTS / f"protein_depth/inputs/papalexi_{args.block}.parquet"
    frame = pd.read_parquet(frame_path)
    extra = pd.read_parquet(source).rename(columns={"protein": "adt_clr"})
    assert frame.cell_id.is_unique and extra.cell_id.is_unique
    assert set(frame.cell_id) == set(extra.cell_id)
    extra = extra.set_index("cell_id").loc[frame.cell_id].reset_index()

    for column in [
        "cell_index",
        "target",
        "replicate",
        "adt_clr",
        "safe_fusion",
        "library_size",
        "ifng_score",
        "cell_zero_score",
        "target_baseline_clr",
    ]:
        np.testing.assert_array_equal(frame[column], extra[column])
    assert len(frame) == (655 if small else 4083)
    assert (frame.target == e.CONTROL).sum() == (191 if small else 439)
    assert frame.target.nunique() == (25 if small else 26)
    frame["target_baseline"] = frame.target_baseline_clr
    names = list(e.RANKINGS)
    if not small:
        names += ["svd_all_cells", "weighted_knn_all_cells", "magic"]
    additions = []
    if args.include_p_nonzero:
        additions.append("p_nonzero")
    if args.include_magic and "magic" not in names:
        additions.append("magic")
    for name in additions:
        frame[name] = extra[name].to_numpy()
    names += additions
    assert np.isfinite(frame[names].to_numpy(dtype=float)).all()

    jobs = []
    for number, (scope, subset, resampling) in enumerate(
        [
            ("all", frame, "target_clusters"),
            ("all", frame, "cells_within_replicate"),
            ("control", frame.loc[frame.target == e.CONTROL], "cells_within_replicate"),
        ]
    ):
        group_names, groups = np.unique(subset.target.astype(str), return_inverse=True)
        rankings = tuple(n for n in names if not (scope == "control" and n == "target_baseline"))
        jobs.append(
            e.Job(
                protein="PDL1",
                gene="CD274",
                scale="clr",
                cells="recorded_rna_zero",
                scope=scope,
                resampling=resampling,
                rankings=rankings,
                scores=subset[list(rankings)].to_numpy(dtype=float),
                response=subset.adt_clr.to_numpy(dtype=float),
                groups=groups,
                replicate=np.unique(subset.replicate.astype(str), return_inverse=True)[1],
                covariates={n: subset[n].to_numpy(dtype=float) for n in e.CONTINUOUS_COVARIATES},
                within=resampling == "target_clusters",
                covariate_sets=e.CONTROL_COVARIATE_SETS
                if scope == "control"
                else e.COVARIATE_SETS
                if resampling == "target_clusters"
                else {},
                seed=(1729, list(e.PROTEIN_TO_GENE).index("PDL1"), 0, 0, number),
                draws=2000,
                group_names=list(group_names),
            )
        )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(e.run_job, jobs))
    association = pd.concat([r[0] for r in results], ignore_index=True)
    paired = pd.concat([r[1] for r in results], ignore_index=True)
    dest = OUT / args.block
    dest.mkdir(exist_ok=True)
    association.to_csv(dest / "association.csv", index=False)
    paired.to_csv(dest / "paired_differences.csv", index=False)
    frame.to_parquet(dest / "pdl1_cells.parquet", index=False)


if __name__ == "__main__":
    main()
