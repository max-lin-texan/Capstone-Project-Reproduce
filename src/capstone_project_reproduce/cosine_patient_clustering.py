"""Run the four directional clustering analyses on standardized patient factors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score,
)
from sklearn.preprocessing import normalize

from . import hdbscan_clustering as hdbscan
from . import kmedoids_clustering as medoids
from . import spectral_clustering as spectral
from .clustering2 import (
    RESULTS_ROOT, as_bool, cluster_sizes, load_factors, model_label, pairwise_stability,
    mark_ranked_candidates, plot_pca, plot_profile, plot_sizes, plot_stability, plt,
    profile_rows, read_primary_models,
    write_labels,
)
from .clustering_repeats import SEEDS, patient_subsamples
from .plot_style import LINE_BLUE

METHODS = ("spherical_kmeans", "kmedoids", "spectral", "hdbscan")
COUNTS = range(2, 11)
ROOT_NAME = "patient_clustering3"


def cosine_silhouette(values, labels):
    with config_context(working_memory=128):
        return silhouette_score(values, labels, metric="cosine")


def spherical_kmeans(values, k, seed):
    unit = normalize(values)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(20):
        centers, _ = kmeans_plusplus(unit, k, random_state=int(rng.integers(2**31)))
        previous = None
        for _ in range(300):
            similarities = unit @ centers.T
            labels = similarities.argmax(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, unit)
            lengths = np.linalg.norm(sums, axis=1)
            centers = normalize(sums)
            empty = lengths <= 1e-12
            if empty.any():
                farthest = np.argsort(similarities.max(axis=1))[:empty.sum()]
                centers[empty] = unit[farthest]
        similarities = np.clip(unit @ centers.T, -1, 1)
        labels = similarities.argmax(axis=1)
        if np.unique(labels).size == k:
            distance = float(np.mean(1 - similarities.max(axis=1)))
            if best is None or distance < best[1]:
                best = labels + 1, distance
    if best is None:
        raise ValueError(f"Spherical K-means did not find {k} nonempty groups")
    return best


def run_spherical(ids, components, values, name, output):
    rows, labels_by_k, pairs_by_k = [], {}, {}
    for k in COUNTS:
        print(f"{name}: spherical k-means k={k}", flush=True)
        fits = {seed: spherical_kmeans(values, k, seed) for seed in SEEDS}
        labels, distance = fits[SEEDS[0]]
        pairs = pairwise_stability({seed: fitted[0] for seed, fitted in fits.items()})
        smallest = np.unique(labels, return_counts=True)[1].min() / len(ids)
        rows.append({
            "k": k, "selected_seed": SEEDS[0], "pairwise_ari_min": pairs.adjusted_rand_index.min(),
            "pairwise_ari_median": pairs.adjusted_rand_index.median(),
            "smallest_cluster_fraction": smallest, "small_cluster_warning": smallest < 0.01,
            "mean_cosine_distance": distance, "silhouette": cosine_silhouette(values, labels),
            "calinski_harabasz": calinski_harabasz_score(values, labels),
            "davies_bouldin": davies_bouldin_score(values, labels),
            "secondary_geometry": "euclidean standardized scores",
        })
        labels_by_k[k], pairs_by_k[k] = labels, pairs
    table = pd.DataFrame(rows)
    selected = table.sort_values(
        ["pairwise_ari_median", "smallest_cluster_fraction", "mean_cosine_distance", "silhouette",
         "calinski_harabasz", "davies_bouldin", "k"],
        ascending=[False, False, True, False, False, True, True],
    ).head(2)
    table["candidate_rank"] = pd.Series([1, 2], index=selected.index, dtype="Int64")
    table["selected"] = table.candidate_rank.notna()
    table.to_csv(output / "cut_metrics_comparison.csv", index=False)
    table.to_csv(output / "kmeans_fit.csv", index=False)
    fields = (
        ("pairwise_ari_median", "Median seed-pair ARI"),
        ("smallest_cluster_fraction", "Smallest cluster fraction"),
        ("mean_cosine_distance", "Mean cosine distance"),
        ("silhouette", "Cosine Silhouette"),
        ("calinski_harabasz", "Calinski–Harabasz (Euclidean)"),
        ("davies_bouldin", "Davies–Bouldin (Euclidean)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, (column, label) in zip(axes.flat, fields):
        axis.plot(table.k, table[column], color=LINE_BLUE, marker="o")
        mark_ranked_candidates(axis, table.k, table[column], table.candidate_rank)
        axis.set(title=label, xlabel="k", xticks=list(COUNTS))
        axis.grid(alpha=.2)
    axes.flat[0].legend(frameon=False)
    figure.suptitle(f"{name}: Spherical K-means")
    figure.savefig(output / "cut_metrics_comparison.png", dpi=180)
    plt.close(figure)
    for row in table.loc[table.selected].to_dict("records"):
        k = row["k"]
        labels, pairs = labels_by_k[k], pairs_by_k[k]
        folder = output / f"k{k}"
        folder.mkdir(exist_ok=True)
        metadata = {"method": "spherical_kmeans", "cluster_count": k, "seed": SEEDS[0]}
        title = f"{name}: Spherical K-means, k={k}"
        pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
        write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
        sizes = cluster_sizes(ids, labels, metadata)
        sizes.to_csv(folder / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(folder / "cluster_profiles.csv", index=False)
        pairs.to_csv(folder / "seed_pairwise_metrics.csv", index=False)
        plot_sizes(sizes, title, folder / "cluster_sizes.png")
        plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
        plot_pca(values, labels, title, folder / "pca_embedding.png")
        plot_stability(pairs, title, folder / "seed_stability_heatmap.png")


def run_spectral(reference_root, output, ids, components, values, name, samples, jobs):
    metrics, solutions, stability, graphs, spectra = spectral.scan_candidates(
        values, jobs, metric="cosine", samples=samples,
    )
    write_spectral(reference_root, output, ids, components, values, name,
                   metrics, solutions, stability, graphs, spectra)


def write_spectral(reference_root, output, ids, components, values, name,
                   metrics, solutions, stability, graphs, spectra):
    table = spectral.rank_candidates(metrics)
    table["secondary_geometry"] = "euclidean standardized scores"
    stability.to_csv(output / "subsample_stability.csv", index=False)
    graphs.to_csv(output / "graph_components.csv", index=False)
    pd.DataFrame([
        {"n_neighbors": n, "eigenvalue_number": i, "eigenvalue": value}
        for n, spectrum in spectra.items()
        for i, value in enumerate(spectrum, 1)
    ]).to_csv(output / "laplacian_eigenvalues.csv", index=False)
    table.to_csv(output / "candidate_metrics.csv", index=False)
    spectral.plot_comparison(table, name, output / "candidate_comparison.png")
    spectral.plot_eigengap(spectra, table, name, output / "eigengap.png")
    spectral.write_selected(table, solutions, ids, components, values, name, output)
    spectral.write_agreement(reference_root, name, ids, solutions, output)


def candidate_file(output, method):
    return output / ("cut_metrics_comparison.csv" if method == "spherical_kmeans" else "candidate_metrics.csv")


def aligned_labels(path, ids):
    labels = pd.read_csv(path).set_index("patientunitstayid").cluster
    if not labels.index.is_unique:
        raise ValueError(f"Duplicate patient IDs in {path}")
    aligned = labels.reindex(ids)
    if aligned.isna().any():
        raise ValueError(f"Missing patient labels in {path}")
    return aligned.to_numpy()


def write_common_stability(method, output, ids, values, samples):
    table = pd.read_csv(candidate_file(output, method))
    hdb = method == "hdbscan"
    if method in {"spectral", "hdbscan"}:
        scan = pd.read_csv(output / "subsample_stability.csv")
    rows = []
    for row in table.loc[as_bool(table.selected)].itertuples():
        k = int(row.cluster_count if hdb else row.k)
        if hdb:
            subset = scan.loc[scan.min_cluster_fraction.eq(row.min_cluster_fraction)
                              & scan.min_samples.eq(row.min_samples)].set_index("seed")
        elif method == "spectral":
            subset = scan.loc[scan.k.eq(k) & scan.n_neighbors.eq(row.n_neighbors)].set_index("seed")
        else:
            labels = aligned_labels(output / f"k{k}/cluster_labels.csv", ids)
        for seed, index in samples.items():
            coverage = 1.
            if hdb:
                ari = subset.at[seed, "ari_shared_assigned"]
                coverage = subset.at[seed, "shared_assigned_fraction"]
                actual = subset.at[seed, "refit_cluster_count"]
            elif method == "spectral":
                ari = subset.at[seed, "adjusted_rand_index"]
                actual = subset.at[seed, "refit_cluster_count"]
            else:
                if method == "spherical_kmeans":
                    refit, _ = spherical_kmeans(values[index], k, int(row.selected_seed))
                else:
                    refit, _, _ = medoids.clara(values[index], k, int(row.selected_seed), metric="cosine")
                actual = np.unique(refit).size
                ari = (adjusted_rand_score(labels[index], refit)
                       if np.unique(labels[index]).size >= 2 else np.nan)
            rows.append({
                "k": k, "candidate_rank": int(row.candidate_rank), "sample_seed": seed,
                "sample_size": len(index), "refit_cluster_count": actual,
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
    details.to_csv(output / "common_subsample_stability.csv", index=False)
    summary.to_csv(output / "common_subsample_stability_summary.csv", index=False)


def write_euclidean_baseline(method, root, name, output, ids, values, *, euclidean_root=None):
    baseline_method = "kmeans" if method == "spherical_kmeans" else method
    folder = (euclidean_root or root / "patient_clustering2") / "Algorithm_based" / baseline_method / name
    table = pd.read_csv(candidate_file(folder, method))
    rows = []
    for row in table.loc[as_bool(table.selected)].itertuples():
        k = int(row.cluster_count if method == "hdbscan" else row.k)
        labels = aligned_labels(folder / f"k{k}/cluster_labels.csv", ids)
        assigned = labels != -1
        score = (cosine_silhouette(values[assigned], labels[assigned])
                 if 1 < np.unique(labels[assigned]).size < assigned.sum() else np.nan)
        rows.append({"k": k, "candidate_rank": int(row.candidate_rank),
                     "cosine_silhouette": score, "assigned_fraction": assigned.mean()})
    pd.DataFrame(rows, columns=["k", "candidate_rank", "cosine_silhouette", "assigned_fraction"]).to_csv(
        output / "euclidean_candidates_cosine_silhouette.csv", index=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, required=True, choices=range(8))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args()
    method = METHODS[args.task // 2]
    decomposition = ("cpd", "nncpd")[args.task % 2]
    primary = read_primary_models(args.results_root)
    matches = primary.loc[primary.method.eq(decomposition)]
    if len(matches) != 1:
        raise ValueError(f"Expected one overall primary {decomposition} model")
    model = matches.iloc[0]
    ids, components, values = load_factors(args.results_root, model)
    norms = np.linalg.norm(values, axis=1)
    near_zero = np.isfinite(norms) & (norms <= 1e-12)
    print(f"{decomposition}: {len(ids)} patients, {near_zero.sum()} zero or near-zero vectors", flush=True)
    if not np.isfinite(norms).all() or near_zero.any():
        raise ValueError("Cosine directions require finite, nonzero patient vectors")
    samples = patient_subsamples(ids)
    name = model_label(model)
    root = args.results_root / ROOT_NAME / "Algorithm_based"
    output = root / method / name
    output.mkdir(parents=True, exist_ok=True)
    if method == "spherical_kmeans":
        run_spherical(ids, components, values, name, output)
    elif method == "kmedoids":
        medoids.run_model(model, args.results_root, root, metric="cosine")
    elif method == "spectral":
        baseline_root = args.results_root / "patient_clustering2" / "Algorithm_based"
        run_spectral(baseline_root, output, ids, components, values, name, samples, args.jobs)
    else:
        hdbscan.run_model(model, args.results_root, root, args.jobs,
                          metric="cosine", subsamples=samples)
    write_common_stability(method, output, ids, values, samples)
    write_euclidean_baseline(method, args.results_root, name, output, ids, values)


if __name__ == "__main__":
    main()
