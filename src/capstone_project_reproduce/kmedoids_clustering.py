"""Evaluate K-medoids with CLARA on the primary overall patient factors."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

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

COUNTS = range(2, 11)
SAMPLE_SIZE = 256
SAMPLE_COUNT = 5


def pam(distances, k):
    """Build medoids greedily, then improve by exchanging one medoid at a time."""
    medoids = []
    nearest = np.full(len(distances), np.inf)
    for _ in range(k):
        cost = np.minimum(nearest[:, None], distances).sum(axis=0)
        cost[medoids] = np.inf
        medoids.append(int(cost.argmin()))
        nearest = np.minimum(nearest, distances[:, medoids[-1]])

    medoids = np.asarray(medoids)
    for _ in range(100):
        to_medoids = distances[:, medoids]
        assignment = to_medoids.argmin(axis=1)
        nearest, second = np.partition(to_medoids, 1, axis=1)[:, :2].T
        best_cost = nearest.sum()
        replacement = None
        for position in range(k):
            after_removal = np.where(assignment == position, second, nearest)
            swap_cost = np.minimum(after_removal[:, None], distances).sum(axis=0)
            swap_cost[medoids] = np.inf
            candidate = swap_cost.argmin()
            if swap_cost[candidate] < best_cost - 1e-10:
                best_cost = swap_cost[candidate]
                replacement = (position, candidate)
        if replacement is None:
            break
        position, candidate = replacement
        medoids[position] = candidate
    return medoids


def clara(values, k, seed, *, metric="euclidean"):
    """Fit on several subsamples and choose medoids by full-cohort distance."""
    distance = {"euclidean": euclidean_distances, "cosine": cosine_distances}[metric]
    rng = np.random.default_rng(seed)
    best_cost = np.inf
    best_medoids = np.array([], dtype=int)
    best_labels = np.array([], dtype=int)
    for _ in range(SAMPLE_COUNT):
        available = np.setdiff1d(np.arange(len(values)), best_medoids)
        sample = np.concatenate([
            best_medoids,
            rng.choice(
                available, size=min(SAMPLE_SIZE, len(values)) - len(best_medoids),
                replace=False,
            ),
        ])
        medoids = sample[pam(distance(values[sample]), k)]
        distances = distance(values, values[medoids])
        labels = distances.argmin(axis=1)
        if np.unique(labels).size != k:
            continue
        cost = distances[np.arange(len(values)), labels].sum()
        if cost < best_cost:
            best_cost, best_medoids, best_labels = cost, medoids, labels
    if not len(best_medoids):
        raise ValueError(f"CLARA did not find {k} nonempty groups")
    return best_labels + 1, best_medoids, float(best_cost)


def plot_comparison(table, name, output):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    metrics = (
        ("mean_distance_to_medoid", "Mean distance to medoid"),
        ("pairwise_ari_median", "Median seed ARI"),
        ("silhouette", "Silhouette"),
        ("smallest_cluster_fraction", "Smallest cluster (%)"),
    )
    for axis, (column, title) in zip(axes.flat, metrics):
        values = table[column] * (100 if column == "smallest_cluster_fraction" else 1)
        axis.plot(table.k, values, marker="o", color=LINE_BLUE)
        mark_ranked_candidates(axis, table.k, values, table.candidate_rank)
        axis.set(title=title, xlabel="k", xticks=list(COUNTS))
        axis.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-2].axis("off")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.suptitle(f"{name}: K-medoids (CLARA)")
    figure.savefig(output / "candidate_comparison.png", dpi=180)
    plt.close(figure)


def run_model(model, results_root, algorithm_root, *, metric="euclidean"):
    ids, components, values = load_factors(results_root, model)
    name = model_label(model)
    output = algorithm_root / "kmedoids" / name
    output.mkdir(parents=True, exist_ok=True)
    metrics, stability, solutions = [], [], {}
    for k in COUNTS:
        print(f"{name}: K-medoids k={k}", flush=True)
        starts = {seed: clara(values, k, seed, metric=metric) for seed in SEEDS}
        selected_seed = min(starts, key=lambda seed: starts[seed][2])
        labels, medoids, cost = starts[selected_seed]
        solutions[k] = (labels, medoids)
        aris = []
        for left, right in combinations(SEEDS, 2):
            ari = adjusted_rand_score(starts[left][0], starts[right][0])
            aris.append(ari)
            stability.append({"k": k, "seed_a": left, "seed_b": right, "adjusted_rand_index": ari})
        with config_context(working_memory=128):
            silhouette = silhouette_score(values, labels, metric=metric)
        smallest = np.unique(labels, return_counts=True)[1].min() / len(ids)
        metrics.append({
            "k": k, "selected_seed": selected_seed, "total_distance_to_medoid": cost,
            "mean_distance_to_medoid": cost / len(ids), "pairwise_ari_median": np.median(aris),
            "pairwise_ari_min": min(aris), "silhouette": silhouette,
            "smallest_cluster_fraction": smallest, "small_cluster_warning": smallest < 0.01,
        })
    table = pd.DataFrame(metrics)
    top = table.sort_values(
        ["pairwise_ari_median", "silhouette", "k"], ascending=[False, False, True],
    ).head(2)
    table["candidate_rank"] = pd.Series([1, 2], index=top.index, dtype="Int64")
    table["selected"] = table.candidate_rank.notna()
    table.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(stability).to_csv(output / "seed_pairwise_metrics.csv", index=False)
    plot_comparison(table, name, output)

    for row in table.loc[table.selected].to_dict("records"):
        k = row["k"]
        labels, medoids = solutions[k]
        folder = output / f"k{k}"
        folder.mkdir(exist_ok=True)
        metadata = {"method": "kmedoids", "cluster_count": k, "seed": row["selected_seed"]}
        pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
        write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
        pd.DataFrame({"cluster": np.arange(1, k + 1), "patientunitstayid": ids[medoids]}).to_csv(
            folder / "medoids.csv", index=False,
        )
        sizes = cluster_sizes(ids, labels, metadata)
        sizes.to_csv(folder / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(folder / "cluster_profiles.csv", index=False)
        title = f"{name}: K-medoids, k={k}"
        plot_sizes(sizes, title, folder / "cluster_sizes.png")
        plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
        plot_pca(values, labels, title, folder / "pca_embedding.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    args = parser.parse_args()
    models = read_primary_models(args.results_root)
    selected = models.loc[models.method.eq(args.model_method)]
    if len(selected) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    run_model(selected.iloc[0], args.results_root, args.algorithm_root)


if __name__ == "__main__":
    main()
