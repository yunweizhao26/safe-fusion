from pathlib import Path

EVIDENCE = Path("artifacts/paper_evidence")
ANALYSES = [path.name for path in Path("scripts/analyses").iterdir() if path.is_dir()]


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink():
        target.symlink_to(source.resolve())


def main():
    for name in ANALYSES:
        for folder in ["logs", "tmp", "runtime"]:
            (EVIDENCE / "transductive_analyses" / name / folder).mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "transductive_analyses/thinning_and_scale/scale/logs").mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "figures").mkdir(parents=True, exist_ok=True)
    for genes, folder in [(2000, "inductive_analyses/scale"), (5000, "transductive_analyses/thinning_and_scale/scale")]:
        source = EVIDENCE / folder / "cells_200000"
        target = EVIDENCE / "transductive_analyses/scale_caps" / f"genes_{genes}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "source.txt").write_text(str(source.resolve()) + "\n")
        for name in ["baselines", "masked", "methods", "splits.parquet"]:
            link(source / name, target / "evaluation/cells_200000" / name)
        for variant in ["default", "large"]:
            link(target / variant / "selector", target / "evaluation/cells_200000" / f"{variant}_selector")


if __name__ == "__main__":
    main()
