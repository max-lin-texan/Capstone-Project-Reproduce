"""Measure subsample stability of the saved Ward candidates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.metrics import adjusted_rand_score

from .clustering_repeats import patient_subsamples
from .clustering2 import OUTPUT_ROOT, RESULTS_ROOT, as_bool, load_factors, model_label, read_primary_models



def run_model(model, results_root, algorithm_root):
    ids, _, values = load_factors(results_root, model)
    name = model_label(model)
    output = algorithm_root / "hierarchical" / name / "ward"
    table = pd.read_csv(output / "cut_candidates.csv")
    selected = table.loc[as_bool(table.selected)].sort_values("candidate_rank")
    counts = selected.cluster_count.astype(int).tolist()
    if not counts:
        raise ValueError(f"{name}: no saved Ward candidates")
    reference = {}
    for k in counts:
        source = output / f"k{k}" / "cluster_labels.csv"
        saved = pd.read_csv(source).set_index("patientunitstayid", verify_integrity=True).cluster
        aligned = saved.reindex(ids)
        if len(saved) != len(ids) or aligned.isna().any() or aligned.nunique() != k:
            raise ValueError(f"{source}: expected the same patient IDs and exactly {k} groups")
        reference[k] = aligned.to_numpy()

    samples = patient_subsamples(ids)
    sample_size = len(next(iter(samples.values())))
    if sample_size < max(counts):
        raise ValueError(f"{name}: too few patients for the selected cuts")
    rows = []
    for seed, indices in samples.items():
        print(f"{name}: Ward sample seed={seed}, patients={sample_size}", flush=True)
        tree = linkage(values[indices], method="ward")
        cuts = cut_tree(tree, n_clusters=counts)
        for column, k in enumerate(counts):
            labels = cuts[:, column]
            if np.unique(labels).size != k:
                raise ValueError(f"{name}: subsample seed={seed} did not produce k={k}")
            ref = reference[k][indices]
            ref_count = np.unique(ref).size
            rows.append({
                "k": k,
                "seed": seed,
                "sample_size": sample_size,
                "reference_cluster_count": ref_count,
                "adjusted_rand_index": adjusted_rand_score(ref, labels) if ref_count >= 2 else np.nan,
            })
    stability = pd.DataFrame(rows)
    summary = (
        stability.groupby("k", sort=False)
        .agg(subsample_ari_median=("adjusted_rand_index", "median"),
             subsample_ari_min=("adjusted_rand_index", "min"),
             valid_subsamples=("adjusted_rand_index", "count"))
        .reset_index()
    )
    summary.insert(1, "candidate_rank", selected.candidate_rank.to_numpy())
    stability.to_csv(output / "subsample_stability.csv", index=False)
    summary.to_csv(output / "subsample_stability_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    args = parser.parse_args()
    models = read_primary_models(args.results_root)
    rows = models.loc[models.method.eq(args.model_method)]
    if len(rows) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    run_model(rows.iloc[0], args.results_root, args.algorithm_root)


if __name__ == "__main__":
    main()
