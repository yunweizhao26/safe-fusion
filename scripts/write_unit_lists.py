import json
from pathlib import Path

ROOT = Path.cwd()
EVIDENCE = Path("artifacts/paper_evidence")
TEACHERS = {"Gene median": "gene_median", "Weighted kNN": "graph_smooth", "SVD": "svd_impute"}
PUBLISHED = {"DCA": "dca", "EnImpute": "enimpute", "scImpute": "scimpute", "scRecover": "screcover"}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    alra = EVIDENCE / "transductive_analyses/transductive_comparators"
    subsets = EVIDENCE / "additional_analyses/teacher_subsets"
    units = json.loads((EVIDENCE / "benchmark_builds/fold_specific/units_manifest.json").read_text())
    units = [unit for unit in units if unit["dataset"] != "Colon"]
    units += json.loads((EVIDENCE / "inductive_analyses/colon_crossfit/units_manifest.json").read_text())
    assert len(units) == 7
    teachers = {}
    for unit in units:
        base = "inductive_analyses/colon_crossfit" if unit["dataset"] == "Colon" else "benchmark_builds"
        teachers[unit["key"]] = EVIDENCE / base / "fusion_value/transductive" / unit["key"]
    comparison = [
        {
            **unit,
            "imputations": {
                **unit["imputations"],
                "SVD (transductive)": str(teachers[unit["key"]] / "svd_impute"),
                "Weighted kNN (transductive)": str(teachers[unit["key"]] / "graph_smooth"),
                "ALRA (transductive)": str(alra / "alra" / unit["key"]),
            },
        }
        for unit in units
    ]
    write(alra / "units_manifest.json", comparison)
    ordered = sorted(units, key=lambda unit: ["Pancreas", "Colon", "CRISPRa"].index(unit["dataset"]))
    write(subsets / "units_manifest.json", ordered)
    for key, source in teachers.items():
        link = subsets / "cached_teachers" / key
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to((ROOT / source).resolve(), target_is_directory=True)
    preprocessing = []
    for unit in sorted(comparison, key=lambda unit: ["Pancreas", "Colon", "CRISPRa"].index(unit["dataset"])):
        imputations = {
            **unit["imputations"],
            **{name: str(teachers[unit["key"]] / folder) for name, folder in TEACHERS.items()},
        }
        imputations["ALRA"] = imputations["ALRA (transductive)"]
        imputations.update(
            {
                name: str(EVIDENCE / "inductive_analyses/comparators/fits" / folder / unit["key"])
                for name, folder in PUBLISHED.items()
            }
        )
        preprocessing.append({**unit, "imputations": imputations})
    write(EVIDENCE / "additional_analyses/preprocessing/units_manifest.json", preprocessing)


if __name__ == "__main__":
    main()
