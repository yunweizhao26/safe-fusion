#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "artifacts/paper_evidence"
OUT = EVIDENCE / "additional_analyses/teacher_subsets"
PY = str(ROOT / ".venv/bin/python")
TEACHERS = ("gene_median", "svd_impute", "graph_smooth", "magic", "scvi")


def specifications() -> list[dict]:
    result = []
    for screen, dataset in (("adamson_crispri", "Adamson"), ("papalexi_eccite", "Papalexi")):
        directory = EVIDENCE / "transductive_analyses/transductive_references/knockdown/masked" / screen
        result.append(
            dict(
                key=screen,
                dataset=dataset,
                directory=directory,
                corrupted=directory / "corrupted.h5ad",
                truth=ROOT / f"external_data/prepared/{screen}.h5ad",
                teachers=directory,
                names=(*TEACHERS[:3], "magic_inductive", "scvi_inductive"),
                unit_column="target",
                protocol="masked",
            )
        )
    directory = EVIDENCE / "transductive_analyses/transductive_references/protein"
    result.append(
        dict(
            key="papalexi_protein",
            dataset="Papalexi protein",
            directory=directory,
            corrupted=directory / "corrupted.h5ad",
            truth=ROOT / "external_data/prepared/papalexi_eccite_crossmodal.h5ad",
            teachers=directory,
            names=(*TEACHERS[:3], "magic", "scvi_counts"),
            unit_column="target",
            protocol="masked_and_protein",
        )
    )
    directory = EVIDENCE / "transductive_analyses/transductive_downstream/masked/zebrafish"
    result.append(
        dict(
            key="zebrafish",
            dataset="Zebrafish",
            directory=directory,
            corrupted=directory / "hybrid.h5ad",
            truth=directory / "truth.h5ad",
            teachers=directory / "transductive",
            names=(*TEACHERS[:3], "magic_inductive", "scvi_inductive"),
            unit_column="Stage",
            protocol="masked",
        )
    )
    for size in (25000, 50000, 100000, 200000):
        directory = EVIDENCE / "inductive_analyses/scale" / f"cells_{size}"
        result.append(
            dict(
                key=f"lupus_{size}",
                dataset=f"Lupus {size}",
                directory=directory,
                corrupted=directory / "masked/corrupted.h5ad",
                truth=directory / "truth.h5ad",
                coordinates=directory / "masked/coordinates.parquet",
                teachers=directory / "transductive",
                names=TEACHERS,
                unit_column="donor",
                protocol="scale",
            )
        )
    directory = EVIDENCE / "transductive_analyses/protein_multi/blood_pairs"
    result.append(
        dict(
            key="blood_protein",
            dataset="Blood CITE-seq protein",
            directory=directory / "prepared/deploy",
            corrupted=directory / "prepared/deploy/hybrid.h5ad",
            truth=directory / "prepared/truth.h5ad",
            teachers=directory / "teachers",
            names=TEACHERS,
            unit_column="donor",
            protocol="blood_protein",
        )
    )
    result.append(
        dict(
            key="blood_masked",
            dataset="Blood CITE-seq masked",
            directory=directory / "prepared",
            corrupted=directory / "prepared/masked/corrupted.h5ad",
            truth=directory / "prepared/truth.h5ad",
            coordinates=directory / "prepared/masked/coordinates.parquet",
            teachers=OUT / "external_cost/blood_masked/mask_31/transductive/blood_masked",
            names=TEACHERS,
            unit_column="donor",
            protocol="blood_masked",
        )
    )
    return result


def unit_entry(spec: dict) -> dict:
    return dict(
        dataset=spec["dataset"],
        key=spec["key"],
        corrupted=str(spec["corrupted"]),
        coordinates=str(spec.get("coordinates", spec["directory"] / "coordinates.parquet")),
        splits=str(spec["directory"] / "splits.parquet"),
        truth=str(spec["truth"]),
        fit_split="development",
        unit_column=spec["unit_column"],
        tie_seed=1729,
        selector_dir=str(OUT / "external/selectors" / spec["key"]),
        imputations={
            name: str(spec["teachers"] / stored) for name, stored in zip(TEACHERS, spec["names"], strict=True)
        },
        fit_cells=None,
    )


def prepare() -> None:
    import h5py
    import numpy as np
    import pandas as pd

    manifest, inventory = [], []
    for spec in specifications():
        key = spec["key"]
        coordinates = spec.get("coordinates", spec["directory"] / "coordinates.parquet")
        splits = spec["directory"] / "splits.parquet"
        required = [spec["corrupted"], coordinates, splits, spec["truth"]]
        imputations = {name: spec["teachers"] / stored for name, stored in zip(TEACHERS, spec["names"], strict=True)}
        required += [path / filename for path in imputations.values() for filename in ("mean.npy", "metadata.json")]
        missing = [str(path) for path in required if not path.is_file()]
        record = dict(unit=key, protocol=spec["protocol"], ready=not missing, missing=";".join(missing))
        if missing:
            inventory.append(record)
            if all(path.is_file() for path in required[:4]):
                manifest.append(unit_entry(spec))
            continue
        with h5py.File(spec["corrupted"]) as handle:
            obs, var = handle["obs"], handle["var"]
            cells = obs[obs.attrs["_index"]].asstr()[:].tolist()
            genes = var[var.attrs["_index"]].asstr()[:].tolist()
            if spec["unit_column"] not in obs:
                raise ValueError(f"{key}: missing bootstrap unit {spec['unit_column']}")
        for name, path in imputations.items():
            metadata = json.loads((path / "metadata.json").read_text())
            if metadata["cell_ids"] != cells or metadata["gene_ids"] != genes:
                raise ValueError(f"{key}/{name}: input and teacher order differ")
            if metadata.get("scale") != "counts" or not metadata.get("parameters", {}).get("transductive"):
                raise ValueError(f"{key}/{name}: not a count-scale transductive proposal")
            if np.load(path / "mean.npy", mmap_mode="r").shape != (len(cells), len(genes)):
                raise ValueError(f"{key}/{name}: teacher shape differs")
            link = OUT / "external/transductive" / key / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(path, target_is_directory=True)
            elif link.resolve() != path.resolve():
                raise ValueError(f"refusing different existing link {link}")
        counts = pd.read_parquet(coordinates, columns=["split"]).groupby("split").size()
        record.update(cells=len(cells), genes=len(genes), test_masked_positives=int(counts.get("test", 0)))
        inventory.append(record)
        manifest.append(unit_entry(spec))
    output = OUT / "external"
    output.mkdir(parents=True, exist_ok=True)
    (output / "units_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "protocols.json").write_text(
        json.dumps({s["key"]: s["protocol"] for s in specifications()}, indent=2) + "\n"
    )
    with (output / "inventory.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(item.keys() for item in inventory))))
        writer.writeheader()
        writer.writerows(inventory)
    print(json.dumps(inventory, indent=2))


def fused_imputation(unit: dict, mask: int, output: Path) -> Path:
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from fit_safe_fusion import fused_value
    from safefusion_benchmark.imputations import order_hash, write_imputation
    from safefusion_benchmark.hashing import sha256_file

    data = ad.read_h5ad(unit["corrupted"])
    matrix = data.layers["corrupted_counts"]
    counts = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    counts = counts.astype(np.float32, copy=False)
    split = pd.read_parquet(unit["splits"]).set_index("cell_id").loc[data.obs_names, "split"].to_numpy()
    teachers = {
        name: np.load(Path(unit["imputations"][name]) / "mean.npy", mmap_mode="r")
        for bit, name in enumerate(TEACHERS)
        if mask & (1 << bit)
    }
    prediction, details = fused_value(
        counts,
        np.isin(split, ["development", "validation"]),
        pd.read_parquet(unit["coordinates"]),
        teachers,
        "boosted",
        1729,
    )
    target = output / "fused_value"
    cells, genes = data.obs_names.astype(str).tolist(), data.var_names.astype(str).tolist()
    training = np.isin(split, ["development", "validation"])
    write_imputation(
        target,
        prediction,
        dict(
            method="safe_fusion",
            scale="counts",
            seed=1729,
            cell_ids=cells,
            gene_ids=genes,
            cell_order_sha256=order_hash(cells),
            gene_order_sha256=order_hash(genes),
            training_splits=sorted(set(split[training])),
            training_data={"cell_ids_sha256": order_hash(np.asarray(cells)[training].tolist())},
            method_version=sha256_file(ROOT / "scripts/fit_safe_fusion.py"),
            input_sha256=sha256_file(unit["corrupted"]),
            coordinates_sha256=sha256_file(unit["coordinates"]),
            parameters={**details, "transductive": True, "test_labels_used_for_fit": False},
        ),
    )
    return target


def fit_models(unit: dict, mask: int, manifest: Path, base: Path, teacher_root: Path, protocol: str) -> None:
    key = unit["key"]
    from fusion_value_selectors import subset_variant

    output = base / "selectors" / key / subset_variant(mask).slug
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    if protocol not in ("scale", "blood_protein", "blood_masked"):
        subprocess.run(
            [
                PY,
                "scripts/fusion_value_selectors.py",
                "--units-manifest",
                str(manifest),
                "--unit",
                key,
                "--unit-keys",
                key,
                "--subset-mask",
                str(mask),
                "--refit-fused-value",
                "--save-fused-imputation",
                "--transductive-root",
                str(teacher_root),
                "--output-root",
                str(base / "selectors"),
                "--seed",
                "1729",
            ],
            cwd=ROOT,
            check=True,
        )
        return
    output.mkdir(parents=True, exist_ok=True)
    fused = fused_imputation(unit, mask, output)
    teacher_args = [
        part
        for bit, name in enumerate(TEACHERS)
        if mask & (1 << bit)
        for part in ("--teacher-imputation", unit["imputations"][name])
    ]
    common = [
        "--corrupted",
        unit["corrupted"],
        "--coordinates",
        unit["coordinates"],
        "--splits",
        unit["splits"],
        "--fusion-imputation",
        str(fused),
        *teacher_args,
        "--fit-split",
        "development",
        "--seed",
        "1729",
    ]
    if protocol == "scale":
        subprocess.run([PY, "scripts/scale_selector.py", *common, "--output-dir", str(output)], cwd=ROOT, check=True)
        import numpy as np

        saved = np.load(output / "test_candidates.npz")
        for source, target in (("rows", "test_rows"), ("cols", "test_cols")):
            np.save(output / f"{target}.npy", saved[source])
        for source, target in (
            ("test_score.npy", "test_scores.npy"),
            ("test_fused_value.npy", "test_fused_values.npy"),
        ):
            (output / target).symlink_to(source)
        report = json.loads((output / "selector_report.json").read_text())
        report.update(
            unit=key,
            dataset=unit["dataset"],
            sources=[name for bit, name in enumerate(TEACHERS) if mask & (1 << bit)],
            variant=subset_variant(mask).name,
        )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        import pandas as pd

        genes = (
            pd.read_csv(EVIDENCE / "transductive_analyses/protein_multi/blood_pairs/selection/selected_pairs.csv")
            .gene.unique()
            .tolist()
        )
        wrapper = ROOT / "scripts/analyses/protein_multi/selector.py"
        subprocess.run(
            [
                PY,
                str(wrapper),
                "--positive-overflow-balanced",
                *common,
                "--truth",
                unit["truth"],
                "--output-dir",
                str(output),
                "--architecture",
                "mlp",
                "--budget-mode",
                "apply_topk",
                "--budgets",
                "0.02",
                "--curve-min-budget",
                "0.001",
                "--curve-max-budget",
                "1.0",
                "--curve-points",
                "1000",
                "--save-test-vectors",
                "--score-gene",
                *genes,
            ],
            cwd=ROOT,
            check=True,
        )
        report = json.loads((output / "calibration_report.json").read_text())
        report.update(unit=key, dataset=unit["dataset"], variant=subset_variant(mask).name)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def fit(key: str, mask: int, end_to_end: bool = False) -> None:
    selection = json.loads((OUT / "selection.json").read_text())["dataset"]
    if selection["status"] != "selected" or mask not in (31, selection["chosen_mask"]):
        raise ValueError("only the chosen and full configurations are tested on external data")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("external refits require a Slurm allocation")
    spec = next(item for item in specifications() if item["key"] == key)
    unit = unit_entry(spec)
    manifest = OUT / "external/units_manifest.json"
    base = OUT / "external"
    teacher_root = base / "transductive"
    record = dict(unit=key, subset_mask=mask, end_to_end=end_to_end, job_id=os.environ["SLURM_JOB_ID"], commands=[])
    record["protocol"] = spec["protocol"]
    if end_to_end:
        base = OUT / "external_cost" / key / f"mask_{mask:02}"
        if base.exists() and any(base.iterdir()):
            raise FileExistsError(base)
        base.mkdir(parents=True, exist_ok=True)
        teacher_root = base / "transductive"
        unit["imputations"] = {name: str(teacher_root / key / name) for name in TEACHERS}
        manifest = base / "units_manifest.json"
        manifest.write_text(json.dumps([unit], indent=2) + "\n")
        for variable in ("TMPDIR", "SLURM_TMPDIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "HF_HOME"):
            directory = base / variable.lower()
            directory.mkdir()
            os.environ[variable] = str(directory)
    started = time.monotonic()
    try:
        if end_to_end:
            from teacher_subsets_runtime import commands

            plan = commands(unit, base, "", mask, manifest, int(os.environ["SLURM_CPUS_PER_TASK"]))[:-1]
            for index, command in enumerate(plan):
                cwd = ROOT
                if "scripts/run_scvi_baseline.py" in command:
                    command[1] = str(ROOT / command[1])
                    cwd = base
                with (base / f"teacher_{index:02}.log").open("w") as log:
                    status = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
                record["commands"].append(dict(command=command, returncode=status.returncode))
                status.check_returncode()
        fit_models(unit, mask, manifest, base, teacher_root, spec["protocol"])
        record["state"] = "completed"
    except BaseException as error:
        record.update(state="failed", failure=repr(error))
        raise
    finally:
        record["driver_seconds"] = time.monotonic() - started
        if end_to_end:
            (base / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--unit")
    parser.add_argument("--subset-mask", type=int, choices=range(1, 32))
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="Refit retained teachers, fused value and selector in this allocation.",
    )
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.unit and args.subset_mask:
        fit(args.unit, args.subset_mask, args.end_to_end)
    else:
        parser.error("use --prepare, or --unit KEY --subset-mask N")


if __name__ == "__main__":
    main()
