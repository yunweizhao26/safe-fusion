import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts"))
import selector_attribution as attribution
import calibrated_selective_fill as selective_fill

original = attribution.stratified_fit_indices


def fit_indices(labels, maximum, seed):
    labels = np.asarray(labels)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if len(labels) > maximum and len(positive) >= maximum:
        half = maximum // 2
        if half < 1 or len(negative) < maximum - half:
            raise ValueError("Overflow fallback requires both classes and enough recorded zeros")
        rng = np.random.default_rng(seed)
        indices = np.sort(
            np.r_[rng.choice(positive, half, replace=False), rng.choice(negative, maximum - half, replace=False)]
        )
        return indices
    return original(labels, maximum, seed)


if __name__ == "__main__":
    if "--positive-overflow-balanced" in sys.argv:
        sys.argv.remove("--positive-overflow-balanced")
        attribution.stratified_fit_indices = fit_indices
    selective_fill.main()
