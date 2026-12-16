import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import selector_attribution as a
import calibrated_selective_fill as selective_fill

original = a.stratified_fit_indices
records = []


def fit_indices(labels, maximum, seed):
    if int(np.asarray(labels).sum()) <= maximum // 2:
        return original(labels, maximum, seed)
    rng = np.random.default_rng(seed)
    half = maximum // 2
    keep = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(labels == 1), size=half, replace=False),
                rng.choice(np.flatnonzero(labels == 0), size=maximum - half, replace=False),
            ]
        )
    )
    records.append(
        dict(
            available_positive=int(labels.sum()),
            available_negative=int((labels == 0).sum()),
            selected_positive=int(labels[keep].sum()),
            selected_negative=int((labels[keep] == 0).sum()),
            maximum=maximum,
            seed=seed,
        )
    )
    return keep


if __name__ == "__main__":
    if "--scale-balanced" in sys.argv:
        sys.argv.remove("--scale-balanced")
        a.stratified_fit_indices = fit_indices
    selective_fill.main()
    assert len(records) == 1 and records[0]["available_positive"] == 2059109
    assert records[0]["selected_positive"] == records[0]["selected_negative"] == 1000000
