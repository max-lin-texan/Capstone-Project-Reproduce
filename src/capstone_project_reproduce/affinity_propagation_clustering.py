"""Evaluate Affinity Propagation on primary overall patient factors."""

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from .clustering_repeats import SEEDS, patient_subsamples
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

PREFERENCE_SCALES = (1, 2, 4, 8, 16, 32)


def similarity(values):
    return -euclidean_distances(values, squared=True)


def fit(matrix, preference):
    model = AffinityPropagation(
        affinity="precomputed", preference=preference, damping=0.85,
        max_iter=500, convergence_iter=30, random_state=42,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(matrix)
    centers = model.cluster_centers_indices_
    converged = len(centers) > 0 and not any(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )
    return model.labels_, centers, model.n_iter_, converged


def rank_candidates(table):
    table = table.sort_values(
        ["subsample_ari_median", "silhouette", "preference_scale"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    eligible = table.converged & table.cluster_count.between(2, 10)
    eligible &= table.converged_subsamples.eq(len(SEEDS)) & table.silhouette.notna()
    selected = table.loc[eligible].drop_duplicates("cluster_count").head(2)
    table["candidate_rank"] = pd.Series(
        range(1, len(selected) + 1), index=selected.index, dtype="Int64",
    )
    table["selected"] = table.index.isin(selected.index)
    return table


def plot_summary(table, name, output):
    ordered = table.sort_values("preference_scale")
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fields = (
        ("cluster_count", "Clusters", 1),
        ("subsample_ari_median", "Median subsample ARI", 1),
        ("silhouette", "Silhouette", 1),
        ("smallest_cluster_fraction", "Smallest cluster (%)", 100),
        ("largest_cluster_fraction", "Largest cluster (%)", 100),
    )
    for axis, (column, title, multiplier) in zip(axes.flat, fields):
        scores = ordered[column] * multiplier
        axis.plot(ordered.preference_scale, scores, color=LINE_BLUE, marker="o")
        mark_ranked_candidates(axis, ordered.preference_scale, scores, ordered.candidate_rank)
        axis.set(title=title, xlabel="Preference multiplier")
        axis.set_xscale("log", base=2)
        axis.set_xlim(min(PREFERENCE_SCALES) / 2, max(PREFERENCE_SCALES) * 2)
        axis.set_xticks(PREFERENCE_SCALES, labels=[str(scale) for scale in PREFERENCE_SCALES])
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.suptitle(f"{name}: Affinity Propagation")
    figure.savefig(output / "candidate_comparison.png", dpi=180)
    plt.close(figure)


def run_model(model, results_root, algorithm_root):
    name = model_label(model)
    ids, components, values = load_factors(results_root, model)
    output = algorithm_root / "affinity_propagation" / name
    output.mkdir(parents=True, exist_ok=True)
    sample = np.random.default_rng(42).choice(len(values), size=min(2000, len(values)), replace=False)
    sample_sim = similarity(values[sample])
    baseline = float(np.median(sample_sim[np.triu_indices(len(sample), k=1)]))
    if not np.isfinite(baseline) or baseline >= 0:
        raise ValueError("Expected a negative median pairwise similarity")

    matrix = similarity(values)
    rows, stability, solutions = [], [], {}
    for scale in PREFERENCE_SCALES:
        preference = scale * baseline
        print(f"{name}: preference_scale={scale}, preference={preference:.6g}", flush=True)
        labels, centers, iterations, converged = fit(matrix, preference)
        k = len(centers)
        counts = np.unique(labels, return_counts=True)[1] if k else np.array([])
        scores = {
            "preference_scale": scale, "preference": preference, "cluster_count": k,
            "converged": converged, "iterations": iterations,
            "smallest_cluster_fraction": counts.min() / len(ids) if k else np.nan,
            "largest_cluster_fraction": counts.max() / len(ids) if k else np.nan,
            "subsample_ari_median": np.nan, "converged_subsamples": 0, "silhouette": np.nan,
        }
        scores["small_cluster_warning"] = scores["smallest_cluster_fraction"] < 0.01
        rows.append(scores)
        if not converged or not 2 <= k <= 10:
            continue
        with config_context(working_memory=128):
            scores["silhouette"] = silhouette_score(values, labels)
        solutions[scale] = (labels + 1, centers)
    del matrix

    subsamples = patient_subsamples(ids)
    for scores in rows:
        scale = scores["preference_scale"]
        if scale not in solutions:
            continue
        labels, _ = solutions[scale]
        aris = []
        for seed, indices in subsamples.items():
            sample = StandardScaler().fit_transform(values[indices])
            refit, centers, iterations, converged = fit(similarity(sample), scores["preference"])
            ari = adjusted_rand_score(labels[indices], refit) if converged else np.nan
            if converged:
                aris.append(ari)
            stability.append({
                "preference_scale": scale, "seed": seed, "refit_cluster_count": len(centers),
                "iterations": iterations, "converged": converged, "adjusted_rand_index": ari,
            })
        scores["converged_subsamples"] = len(aris)
        if len(aris) == len(SEEDS):
            scores["subsample_ari_median"] = np.median(aris)

    table = rank_candidates(pd.DataFrame(rows))
    table.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(stability, columns=[
        "preference_scale", "seed", "refit_cluster_count", "iterations", "converged",
        "adjusted_rand_index",
    ]).to_csv(output / "subsample_stability.csv", index=False)
    plot_summary(table, name, output)
    for row in table.loc[table.selected].to_dict("records"):
        scale, k = row["preference_scale"], row["cluster_count"]
        labels, centers = solutions[scale]
        folder = output / f"k{k}"
        folder.mkdir(exist_ok=True)
        metadata = {"method": "affinity_propagation", "cluster_count": k, "preference_scale": scale}
        pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
        write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
        pd.DataFrame({"cluster": np.arange(1, k + 1), "patientunitstayid": ids[centers]}).to_csv(
            folder / "exemplars.csv", index=False,
        )
        sizes = cluster_sizes(ids, labels, metadata)
        sizes.to_csv(folder / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(folder / "cluster_profiles.csv", index=False)
        title = f"{name}: Affinity Propagation, k={k}, multiplier={scale}"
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
    rows = models.loc[models.method.eq(args.model_method)]
    if len(rows) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    run_model(rows.iloc[0], args.results_root, args.algorithm_root)


if __name__ == "__main__":
    main()
