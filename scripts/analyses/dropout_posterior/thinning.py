from posterior import *
import anndata as ad
import evaluate_thinning_transfer as t


def run(dataset, only=None):
    specs = [
        s
        for s in json.loads((OUT / "manifest.json").read_text())
        if s["analysis"] == "thinning" and s["dataset"] == dataset and (only is None or s["chain"] == only)
    ]
    tables = []
    for key in sorted(set(s["key"] for s in specs)):
        spec = next(s for s in specs if s["key"] == key)
        parent = Path(spec["thinning_parent"])
        counts = ad.read_h5ad(spec["input"])
        truth = ad.read_h5ad(spec["truth"])
        x = t.dense(counts.layers["corrupted_counts"]).astype(np.float32)
        y = t.dense(truth.layers["counts"]).astype(np.float32)
        assert np.array_equal(counts.obs_names, truth.obs_names) and np.array_equal(counts.var_names, truth.var_names)
        split = pd.read_parquet(spec["splits"]).set_index("cell_id").loc[counts.obs_names, "split"].to_numpy()
        r, c = np.nonzero((x == 0) & (split == "test")[:, None])
        original = y[r, c]
        positive = original > 0
        one = original == 1
        bio = truth.obs[spec["unit_column"]].astype(str).to_numpy()[r]
        unique, codes = np.unique(bio, return_inverse=True)

        def agg(a):
            return np.bincount(codes, weights=a, minlength=len(unique))

        table = dict(
            units=[key + ":" + u for u in unique],
            positives=agg(positive),
            count_one=agg(one),
            counts={},
            count_one_hits={},
            n=len(r),
            original=original[positive],
        )
        for chain in [only] if only else ["inductive", "transductive"]:
            sp = next(s for s in specs if s["key"] == key and s["chain"] == chain)
            z = np.load(OUT / sp["id"] / "scores.npz")
            assert np.array_equal(r, z["rows"]) and np.array_equal(c, z["cols"])
            for name in ["baseline", "posterior", "posterior_fitted_rate", "posterior_nb"]:
                if name not in z or (name == "posterior_nb" and chain == "inductive"):
                    continue
                score = z[name]
                order = np.argsort(-score.astype(float), kind="stable")
                rank = np.empty(len(r), int)
                rank[order] = np.arange(len(r))
                selections = {b: rank < max(1, round(b * len(r))) for b in t.FRACTIONS}
                method = chain + ":" + name
                table["counts"][method] = {b: (agg(sel), agg(sel & positive)) for b, sel in selections.items()}
                table["count_one_hits"][method] = agg(selections[0.05] & one)
        score = scvi_comparator(spec, r, c)
        if score is not None:
            from compute_matched_baseline_f1_curves import tie_broken_order

            order = tie_broken_order(score, 1729)
            rank = np.empty(len(r), int)
            rank[order] = np.arange(len(r))
            selections = {b: rank < max(1, round(b * len(r))) for b in t.FRACTIONS}
            method = "scVI P(X>0)"
            table["counts"][method] = {b: (agg(sel), agg(sel & positive)) for b, sel in selections.items()}
            table["count_one_hits"][method] = agg(selections[0.05] & one)
        tables.append(table)
    names = sorted(set.intersection(*(set(x["counts"]) for x in tables)))
    n = sum(len(x["units"]) for x in tables)
    draws = np.vstack([np.arange(n), np.random.default_rng(7).integers(0, n, size=(2000, n))])
    pos = np.concatenate([x["positives"] for x in tables])
    one = np.concatenate([x["count_one"] for x in tables])
    stats = {}
    for name in names:
        curves = []
        for b in t.FRACTIONS:
            sel = np.concatenate([x["counts"][name][b][0] for x in tables])
            hit = np.concatenate([x["counts"][name][b][1] for x in tables])
            curves.append(200 * hit[draws].sum(1) / (sel[draws].sum(1) + pos[draws].sum(1)))
        hits = np.concatenate([x["count_one_hits"][name] for x in tables])
        stats[name] = {
            "mean_f1_1_10": np.mean(curves, axis=0),
            "count_one_recall_at_5": 100 * hits[draws].sum(1) / one[draws].sum(1),
        }

    rows = []
    for name, metrics in stats.items():
        for metric, values in metrics.items():
            for chain in [only] if only else ["inductive", "transductive"]:
                diff = values - stats[chain + ":baseline"][metric]
                lo, hi = np.quantile(values[1:], [0.025, 0.975])
                dl, dh = np.quantile(diff[1:], [0.025, 0.975])
                rows.append(
                    dict(
                        dataset=dataset,
                        method=name,
                        metric=metric,
                        reference=chain + ":baseline",
                        estimate=values[0],
                        low=lo,
                        high=hi,
                        difference=diff[0],
                        difference_low=dl,
                        difference_high=dh,
                        n_units=n,
                    )
                )
    dest = OUT / ("evaluation/thinning_inductive" if only else "evaluation/thinning") / dataset.replace(" ", "_")
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "results.csv", index=False)
    np.savez(dest / "bootstrap.npz", **{name + "|" + m: a for name, d in stats.items() for m, a in d.items()})


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
