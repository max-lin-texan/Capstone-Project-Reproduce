"""Evaluate HDBSCAN on standardized primary overall patient factors."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances

from .clustering_repeats import SEEDS
from .plot_style import LINE_BLUE
from .clustering2 import (
    OUTPUT_ROOT,
    RESULTS_ROOT,
    cluster_sizes,
    load_factors,
    mark_ranked_candidates,
    model_label,
    plot_pca,
    plot_profile,
    plot_sizes,
    plt,
    profile_rows,
    read_primary_models,
    write_labels,
)

MIN_CLUSTER_FRACTIONS = (0.001, 0.005, 0.01, 0.02)
MIN_SAMPLES = (5, 10, 20, 40)


def fit(values, min_cluster_size, min_samples, jobs, *, metric="euclidean"):
    return HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method="eom",
        metric=metric,
        n_jobs=jobs,
        copy=metric == "precomputed",
    ).fit(values)


def evaluate_stability(values, labels, fraction, min_samples, subsamples, jobs, *, distances=None):
    rows = []
    for seed, indices in subsamples.items():
        minimum = max(2, int(np.ceil(fraction * len(indices))))
        if distances is None:
            refit = fit(values[indices], minimum, min_samples, jobs).labels_
        else:
            refit = fit(distances[np.ix_(indices, indices)], minimum, min_samples, jobs, metric="precomputed").labels_
        reference = labels[indices]
        shared = (reference >= 0) & (refit >= 0)
        shared_fraction = float(shared.mean())
        shared_ari = np.nan
        if len(np.unique(reference[shared])) >= 2 and len(np.unique(refit[shared])) >= 2:
            shared_ari = adjusted_rand_score(reference[shared], refit[shared])
        rows.append({
            "min_cluster_fraction": fraction,
            "min_samples": min_samples,
            "seed": seed,
            "refit_min_cluster_size": minimum,
            "refit_cluster_count": len(np.unique(refit[refit >= 0])),
            "refit_noise_fraction": float(np.mean(refit == -1)),
            "ari_including_noise": adjusted_rand_score(reference, refit),
            "shared_assigned_fraction": shared_fraction,
            "ari_shared_assigned": shared_ari,
            "coverage_weighted_ari": shared_fraction * shared_ari,
        })
    return rows


def plot_summary(table, name, output):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fields = (
        ("cluster_count", "Cluster count"),
        ("noise_fraction", "Unassigned fraction"),
        ("weighted_ari_median", "Median coverage-weighted ARI"),
        ("silhouette_assigned", "Silhouette (assigned patients)"),
    )
    # Each column on the x-axis is one parameter pair, in sweep order.
    settings = table.sort_values(["min_cluster_fraction", "min_samples"])
    positions = np.arange(len(settings))
    tick_labels = [
        f"{row.min_cluster_fraction:g} / {row.min_samples}"
        for row in settings.itertuples()
    ]
    for axis, (column, title) in zip(axes.flat, fields):
        axis.plot(positions, settings[column], color=LINE_BLUE, marker="o")
        mark_ranked_candidates(axis, positions, settings[column], settings.candidate_rank)
        axis.set(title=title, xlabel="Minimum cluster fraction / min_samples")
        axis.set_xticks(positions, labels=tick_labels, rotation=55, ha="right")
        axis.grid(alpha=0.2)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels)
    figure.suptitle(f"{name}: HDBSCAN")
    figure.savefig(output / "candidate_comparison.png", dpi=180)
    plt.close(figure)


def write_solution(output, row, ids, components, values, labels, probabilities, name):
    k = row["cluster_count"]
    folder = output / f"k{k}"
    folder.mkdir(exist_ok=True)
    metadata = {
        "method": "hdbscan",
        "cluster_count": k,
        "min_cluster_size": row["min_cluster_size"],
        "min_samples": row["min_samples"],
    }
    pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
    write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
    pd.DataFrame({
        "patientunitstayid": ids,
        "cluster": labels,
        "membership_strength": probabilities,
    }).to_csv(folder / "membership_strengths.csv", index=False)
    sizes = cluster_sizes(ids, labels, metadata)
    sizes.to_csv(folder / "cluster_sizes.csv", index=False)
    profiles = profile_rows(values, components, labels, metadata)
    profiles.to_csv(folder / "cluster_profiles.csv", index=False)
    title = f"{name}: HDBSCAN, k={k}"
    plot_sizes(sizes, title, folder / "cluster_sizes.png")
    plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
    plot_pca(values, labels, title, folder / "pca_embedding.png")


def run_model(model, results_root, algorithm_root, jobs, *, metric="euclidean", subsamples=None):
    ids, components, values = load_factors(results_root, model)
    name = model_label(model)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite standardized patient factors")
    sample_size = int(0.8 * len(ids))
    if sample_size < max(MIN_SAMPLES):
        raise ValueError(f"{name}: too few patients for the configured min_samples grid")
    if subsamples is None:
        subsamples = {
            seed: np.sort(np.random.default_rng(seed).choice(len(ids), sample_size, replace=False))
            for seed in SEEDS
        }
    distance_matrix = cosine_distances(values) if metric == "cosine" else None

    output = algorithm_root / "hdbscan" / name
    output.mkdir(parents=True, exist_ok=True)
    metrics, stability, solutions = [], [], {}
    for fraction, min_samples in product(MIN_CLUSTER_FRACTIONS, MIN_SAMPLES):
        minimum = max(2, int(np.ceil(fraction * len(ids))))
        print(f"{name}: HDBSCAN min_cluster_size={minimum}, min_samples={min_samples}", flush=True)
        fitted = (fit(values, minimum, min_samples, jobs) if distance_matrix is None else
                  fit(distance_matrix, minimum, min_samples, jobs, metric="precomputed"))
        labels = np.where(fitted.labels_ == -1, -1, fitted.labels_ + 1)
        assigned = labels >= 0
        counts = np.unique(labels[assigned], return_counts=True)[1]
        k = len(counts)
        row = {
            "min_cluster_fraction": fraction,
            "min_cluster_size": minimum,
            "min_samples": min_samples,
            "cluster_count": k,
            "noise_count": int((~assigned).sum()),
            "noise_fraction": float((~assigned).mean()),
            "smallest_cluster_fraction": counts.min() / len(ids) if k else np.nan,
            "silhouette_assigned": np.nan,
            "ari_shared_assigned_median": np.nan,
            "weighted_ari_median": np.nan,
            "valid_subsamples": 0,
        }
        metrics.append(row)
        if k < 2:
            continue
        with config_context(working_memory=128):
            row["silhouette_assigned"] = silhouette_score(values[assigned], labels[assigned], metric=metric)
        refits = evaluate_stability(values, labels, fraction, min_samples, subsamples, jobs,
                                    distances=distance_matrix)
        stability.extend(refits)
        valid = [result for result in refits if np.isfinite(result["ari_shared_assigned"])]
        row["valid_subsamples"] = len(valid)
        if len(valid) == len(SEEDS):
            row["ari_shared_assigned_median"] = np.median([r["ari_shared_assigned"] for r in valid])
            row["weighted_ari_median"] = np.median([r["coverage_weighted_ari"] for r in valid])
            solutions[(fraction, min_samples)] = (labels, fitted.probabilities_)

    table = pd.DataFrame(metrics)
    selected = (
        table.dropna(subset=["weighted_ari_median", "silhouette_assigned"])
        .sort_values(
            ["weighted_ari_median", "silhouette_assigned", "noise_fraction",
             "min_cluster_fraction", "min_samples"],
            ascending=[False, False, True, True, True],
        )
        .drop_duplicates("cluster_count")
        .head(2)
    )
    table["candidate_rank"] = pd.Series(range(1, len(selected) + 1), index=selected.index, dtype="Int64")
    table["selected"] = table.candidate_rank.notna()
    table.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(stability, columns=[
        "min_cluster_fraction", "min_samples", "seed", "refit_min_cluster_size",
        "refit_cluster_count", "refit_noise_fraction", "ari_including_noise",
        "shared_assigned_fraction", "ari_shared_assigned", "coverage_weighted_ari",
    ]).to_csv(output / "subsample_stability.csv", index=False)
    plot_summary(table, name, output)
    for row in table.loc[selected.index].to_dict("records"):
        labels, probabilities = solutions[(row["min_cluster_fraction"], row["min_samples"])]
        write_solution(output, row, ids, components, values, labels, probabilities, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    models = read_primary_models(args.results_root)
    rows = models.loc[models.method.eq(args.model_method)]
    if len(rows) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    run_model(rows.iloc[0], args.results_root, args.algorithm_root, args.jobs)


if __name__ == "__main__":
    main()
