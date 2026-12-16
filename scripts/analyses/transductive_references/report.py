import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd() / "scripts"))
from evaluate_knockdown_zero_analyses import SCOPES

O = Path("artifacts/paper_evidence/transductive_analyses/transductive_references")
BENCHMARKS = Path("artifacts/paper_evidence/benchmark_builds")


def mix_intervals(root):
    targets = pd.read_csv(root / "targets.csv")
    targets = targets[targets.dataset == "papalexi_eccite"].gene.tolist()
    frame = pd.read_csv(root / "mixscape.csv")
    draws = np.random.default_rng([1729, SCOPES.index("papalexi_eccite")]).integers(
        0, len(targets), size=(2000, len(targets))
    )
    results = []
    for (method, kind), part in frame.groupby(["method", "mixscape_class"], sort=False):
        part = part.set_index("gene").reindex(targets).fillna(0)
        n = part.n_zeros.to_numpy()
        denom = n[draws].sum(axis=1)
        for pct in (1, 5, 10):
            filled = part[f"filled_{pct}pct"].to_numpy()
            boot = np.divide(filled[draws].sum(axis=1), denom, out=np.full(len(denom), np.nan), where=denom > 0)
            lo, hi = np.nanquantile(boot, [0.025, 0.975])
            results.append(
                dict(
                    method=method,
                    kind=kind,
                    pct=pct,
                    n_zeros=int(n.sum()),
                    estimate=filled.sum() / n.sum(),
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    return pd.DataFrame(results)


mi = mix_intervals(BENCHMARKS / "knockdown/evaluation")
mt = mix_intervals(O / "knockdown/evaluation_matched")
mi.to_csv(O / "knockdown/mixscape_inductive_intervals.csv", index=False)
mt.to_csv(O / "knockdown/mixscape_transductive_intervals.csv", index=False)
