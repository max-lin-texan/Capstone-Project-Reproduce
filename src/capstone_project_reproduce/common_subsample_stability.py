"""Refit saved candidates on common patient subsamples to compare stability."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from .clustering_repeats import SEEDS, FRACTION, patient_subsamples
from . import bayesian_gmm_clustering, gmm_clustering, hdbscan_clustering
from . import kmedoids_clustering, mean_shift_clustering, spectral_clustering
from .clustering2 import RESULTS_ROOT, as_bool, load_factors, model_label, read_primary_models
from .clustering_comparison_latex import METHODS

FIT_SEED = 42


def refit(method, values, k, settings, jobs):
    if method == "Ward":
        return cut_tree(linkage(values, method="ward"), n_clusters=[k])[:, 0]
    if method == "K-means":
        return KMeans(n_clusters=k, n_init=20, random_state=FIT_SEED).fit_predict(values)
    if method == "K-medoids":
        return kmedoids_clustering.clara(values, k, int(settings.selected_seed))[0]
    if method == "Mean Shift":
        return mean_shift_clustering.fit(values, float(settings.bandwidth), jobs)
    if method == "Spectral":
        graph = spectral_clustering.neighbor_graph(values, int(settings.n_neighbors), jobs)
        return spectral_clustering.fit_graph(graph, k)
    if method == "HDBSCAN":
        minimum = max(2, int(np.ceil(settings.min_cluster_fraction * len(values))))
        return hdbscan_clustering.fit(values, minimum, int(settings.min_samples), jobs).labels_
    if method == "GMM":
        fitted = gmm_clustering.fit(values, k, settings.covariance_type, FIT_SEED)
    elif method == "Bayesian GMM":
        fitted = bayesian_gmm_clustering.fit(
            values, settings.covariance_type, float(settings.concentration), FIT_SEED,
        )
    else:
        raise ValueError(f"Unknown method {method}")
    return fitted.predict(values) if fitted.converged_ else None


def run(method, path, filename, key, model, results_root, jobs, *, output_root=None):
    ids, _, values = load_factors(results_root, model)
    folder = (output_root or results_root / "patient_clustering2") / path / model_label(model)
    source = folder / filename
    table = pd.read_csv(source)
    selected = table.loc[as_bool(table.selected)].sort_values("candidate_rank").head(2)
    samples = patient_subsamples(ids)
    rows = []
    for settings in selected.itertuples(index=False):
        k = int(getattr(settings, key))
        directory = source.parent / f"k{k}"
        saved = pd.read_csv(directory / "cluster_labels.csv").set_index("patientunitstayid").cluster
        if not saved.index.is_unique:
            raise ValueError(f"{directory}: duplicate patient IDs in the saved labels")
        aligned = saved.reindex(ids)
        if len(saved) != len(ids) or aligned.isna().any() or aligned[aligned != -1].nunique() != k:
            raise ValueError(f"{directory}: saved labels do not match the cohort and k")
        for seed, indices in samples.items():
            print(f"{method}: k={k}, sample seed={seed}", flush=True)
            reference = aligned.to_numpy()[indices]
            labels = refit(method, values[indices], k, settings, jobs)
            ari, coverage, count = np.nan, np.nan, np.nan
            if labels is not None:
                count = np.unique(labels[labels != -1]).size
                shared = (reference != -1) & (labels != -1)
                coverage = shared.mean()
                if np.unique(reference[shared]).size >= 2 and np.unique(labels[shared]).size >= 2:
                    ari = adjusted_rand_score(reference[shared], labels[shared])
            rows.append({
                "k": k, "candidate_rank": int(settings.candidate_rank), "sample_seed": seed,
                "sample_size": len(indices), "refit_cluster_count": count,
                "adjusted_rand_index": ari, "shared_assigned_fraction": coverage,
            })
    details = pd.DataFrame(rows, columns=[
        "k", "candidate_rank", "sample_seed", "sample_size", "refit_cluster_count",
        "adjusted_rand_index", "shared_assigned_fraction",
    ])
    summary = details.groupby(["k", "candidate_rank"], sort=False).agg(
        subsample_ari_median=("adjusted_rand_index", "median"),
        subsample_ari_min=("adjusted_rand_index", "min"),
        valid_subsamples=("adjusted_rand_index", "count"),
        shared_assigned_fraction_median=("shared_assigned_fraction", "median"),
    ).reset_index()
    details.to_csv(source.with_name("common_subsample_stability.csv"), index=False)
    summary.to_csv(source.with_name("common_subsample_stability_summary.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(2 * len(METHODS)), required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args()
    method, path, filename, key, *_ = METHODS[args.task // 2]
    model_method = ("cpd", "nncpd")[args.task % 2]
    models = read_primary_models(args.results_root)
    models = models.loc[models.method.eq(model_method)]
    if len(models) != 1:
        raise ValueError(f"Expected one overall primary {model_method} model")
    run(method, path, filename, key, models.iloc[0], args.results_root, args.jobs)


if __name__ == "__main__":
    main()
