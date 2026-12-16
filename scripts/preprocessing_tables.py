import pandas as pd

from preprocessing_workflow import OUT


def combine(pattern, filename, setting_from_path=True):
    frames = []
    for path in sorted(OUT.glob(pattern)):
        f = pd.read_csv(path)
        if setting_from_path:
            f["setting"] = path.relative_to(OUT).parts[0]
        f["source"] = str(path.relative_to(OUT))
        frames.append(f)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(result):
        result.to_csv(OUT / filename, index=False)
    return result


def main():
    combine("*/evaluation/*/absolute_full_precision.csv", "sensitivity_absolute.csv")
    combine("*/evaluation/*/paired_differences_full_precision.csv", "sensitivity_paired_differences.csv")
    combine("*/evaluation/*/method_order.csv", "sensitivity_method_order.csv")
    downstream = combine("*/evaluation/*/downstream/endpoint_intervals.csv", "sensitivity_downstream.csv", False)
    combine("*/evaluation/*/downstream/paired_intervals.csv", "sensitivity_downstream_paired.csv", False)
    reported = [
        pd.read_csv(path).assign(source=str(path.relative_to(OUT)))
        for path in sorted(OUT.glob("reported_setting_downstream/*/endpoint_intervals.csv"))
    ]
    pd.concat([downstream, *reported], ignore_index=True).to_csv(OUT / "all_downstream.csv", index=False)


if __name__ == "__main__":
    main()
