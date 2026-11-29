"""Evaluate Mean Shift on the standardized primary overall patient factors."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from sklearn.cluster import MeanShift
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .clustering_repeats import SEEDS
from .plot_style import LINE_BLUE
from .clustering2 import (
    OUTPUT_ROOT,
    RESULTS_ROOT,
    cluster_sizes,
    load_factors,
    load_overall_scaler_and_aligned_hospital,
    model_label,
    mark_ranked_candidates,
    plot_pca,
    plot_profile,
    plot_sizes,
    plt,
    profile_rows,
    read_primary_models,
    run_hospital_comparison,
    write_labels,
)


BANDWIDTHS = {
    "cpd": (7.0, 7.5, 8.0, 8.5, 9.0, 9.5),
    "nncpd": (4.0, 4.5, 5.0, 5.5, 6.0, 6.5),
}


def fit(values, bandwidth, jobs):
    estimator = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=jobs)
    return estimator.fit_predict(values) + 1


def plot_summary(table, name, path):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    metrics = (
        ("cluster_count", "Clusters"),
        ("smallest_cluster_fraction", "Smallest cluster (%)"),
        ("largest_cluster_fraction", "Largest cluster (%)"),
        ("subsample_ari_median", "Median subsample ARI"),
        ("silhouette_sampled", "Silhouette (sampled)"),
    )
    for axis, (column, title) in zip(axes.flat, metrics):
        values = table[column]
        if column.endswith("_fraction"):
            values = 100 * values
        axis.plot(table.bandwidth, values, color=LINE_BLUE, marker="o")
        ranks = table.candidate_rank.where(table.selected)
        mark_ranked_candidates(axis, table.bandwidth, values, ranks)
        if column == "smallest_cluster_fraction":
            axis.axhline(1, color="#777777", linestyle="--", label="1% warning")
            axis.legend(frameon=False)
        axis.set(title=title, xlabel="Bandwidth", xticks=table.bandwidth)
        axis.grid(alpha=0.2)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        legend_axis.legend(handles, labels, loc="center", frameon=False)
    figure.suptitle(f"{name}: Mean Shift")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def reference_agreement(root, name, ids, labels, k):
    references = {
        "kmeans": root / "kmeans" / name / f"k{k}" / "cluster_labels.csv",
        "ward": root / "hierarchical" / name / "ward" / f"k{k}" / "cluster_labels.csv",
    }
    scores = {}
    for method, path in references.items():
        scores[f"ari_vs_{method}_same_k"] = np.nan
        if path.is_file():
            stored = pd.read_csv(path).set_index("patientunitstayid")["cluster"]
            scores[f"ari_vs_{method}_same_k"] = adjusted_rand_score(labels, stored.loc[ids])
    return scores


def subsample_stability(values, labels, bandwidth, jobs):
    rows = []
    for seed in SEEDS:
        index = np.sort(np.random.default_rng(seed).choice(
            len(values), size=int(0.8 * len(values)), replace=False,
        ))
        sample = fit(StandardScaler().fit_transform(values[index]), bandwidth, jobs)
        rows.append({
            "bandwidth": bandwidth,
            "seed": seed,
            "refit_cluster_count": np.unique(sample).size,
            "adjusted_rand_index": adjusted_rand_score(labels[index], sample),
        })
    return rows


def run_model(root, results, model, jobs):
    name = model_label(model)
    ids, components, values = load_factors(results, model)
    output = root / "mean_shift" / name
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    stability = []
    previous = None
    for bandwidth in BANDWIDTHS[model["method"]]:
        labels = fit(values, bandwidth, jobs)
        k = np.unique(labels).size
        metadata = {"method": "mean_shift", "bandwidth": bandwidth, "cluster_count": k}
        folder = output / f"bandwidth_{bandwidth:.1f}"
        folder.mkdir(exist_ok=True)
        write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
        sizes = cluster_sizes(ids, labels, metadata)
        sizes.to_csv(folder / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(folder / "cluster_profiles.csv", index=False)

        fractions = sizes.patient_fraction
        eligible = 2 <= k <= 10
        row = {
            **metadata,
            "smallest_cluster_fraction": fractions.min(),
            "small_cluster_warning": fractions.min() < 0.01,
            "largest_cluster_fraction": fractions.max(),
            "singleton_count": int(sizes.patient_count.eq(1).sum()),
            "clusters_at_least_1pct": int(fractions.ge(0.01).sum()),
            "subsample_eligible": eligible,
            "ari_vs_previous_bandwidth": (
                adjusted_rand_score(previous, labels) if previous is not None else np.nan
            ),
            **reference_agreement(root, name, ids, labels, k),
        }
        previous = labels
        print(f"{name}: bandwidth={bandwidth:.1f}, k={k}, largest={fractions.max():.1%}", flush=True)
        if 2 <= k <= 10:
            title = f"{name}: Mean Shift, bandwidth={bandwidth:.1f}, k={k}"
            plot_pca(values, labels, title, folder / "pca_embedding.png")
            plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
            row["silhouette_sampled"] = silhouette_score(
                values, labels, sample_size=min(3000, len(ids)), random_state=42
            )
        if eligible:
            stability.extend(subsample_stability(values, labels, bandwidth, jobs))
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(output / "bandwidth_summary.csv", index=False)
    pd.DataFrame(stability, columns=[
        "bandwidth", "seed", "refit_cluster_count", "adjusted_rand_index",
    ]).to_csv(output / "subsample_stability.csv", index=False)
    save_candidates(results, model, output, ids, values)


def save_candidates(results, model, output, ids, values):
    """Rank the completed bandwidth trials and write the selected k directories."""
    summary = pd.read_csv(output / "bandwidth_summary.csv").drop(
        columns=["subsample_ari_median", "subsample_ari_min", "candidate_rank", "selected"],
        errors="ignore",
    )
    stability = pd.read_csv(output / "subsample_stability.csv")
    stats = stability.groupby("bandwidth").adjusted_rand_index.agg(
        subsample_ari_median="median", subsample_ari_min="min", subsample_runs="count"
    )
    table = summary.drop(columns="subsample_runs", errors="ignore").merge(
        stats, on="bandwidth", how="left", validate="one_to_one"
    )
    if "silhouette_sampled" not in table:
        table["silhouette_sampled"] = np.nan
    complete = table.subsample_runs.eq(len(SEEDS))
    candidates = table.loc[
        table.cluster_count.between(2, 10) & complete & table.silhouette_sampled.notna()
    ].sort_values(
        ["subsample_ari_median", "silhouette_sampled", "bandwidth"],
        ascending=[False, False, True],
    ).drop_duplicates("cluster_count").head(2)
    ranks = {bandwidth: rank for rank, bandwidth in enumerate(candidates.bandwidth, 1)}
    table["candidate_rank"] = table.bandwidth.map(ranks).astype("Int64")
    table["selected"] = table.bandwidth.isin(ranks)
    table.to_csv(output / "bandwidth_summary.csv", index=False)
    plot_summary(table, model_label(model), output / "bandwidth_summary.png")
    if candidates.empty:
        return

    _, _, _, hospitals = load_overall_scaler_and_aligned_hospital(results, model)
    for candidate in table.loc[table.selected].to_dict("records"):
        k, bandwidth = candidate["cluster_count"], candidate["bandwidth"]
        source = output / f"bandwidth_{bandwidth:.1f}"
        destination = output / f"k{k}"
        destination.mkdir(exist_ok=True)
        for name in ("cluster_labels.csv", "cluster_sizes.csv", "cluster_profiles.csv",
                     "pca_embedding.png", "pca_density.png", "pca_embedding_3d.png",
                     "pca_density_3d.png", "cluster_profile_heatmap.png"):
            if name.endswith("_3d.png") and not (source / name).exists():
                continue
            copyfile(source / name, destination / name)
        pd.DataFrame([candidate]).to_csv(destination / "metrics.csv", index=False)
        labels = pd.read_csv(source / "cluster_labels.csv").set_index("patientunitstayid").cluster
        if not labels.index.is_unique or len(labels) != len(ids) or labels.nunique() != k:
            raise ValueError(f"Unexpected patient labels in {source}")
        labels = labels.loc[ids].to_numpy()
        title = f"{model_label(model)}: Mean Shift, bandwidth={bandwidth:.1f}, k={k}"
        plot_sizes(pd.read_csv(source / "cluster_sizes.csv"), title, destination / "cluster_sizes.png")
        run_hospital_comparison(model, values, labels, hospitals, destination, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--select-only", action="store_true", help="Rank saved bandwidth trials without fitting.")
    args = parser.parse_args()
    for _, model in read_primary_models(args.results_root).iterrows():
        if args.select_only:
            ids, _, values = load_factors(args.results_root, model)
            output = args.algorithm_root / "mean_shift" / model_label(model)
            save_candidates(args.results_root, model, output, ids, values)
        else:
            run_model(args.algorithm_root, args.results_root, model, args.jobs)


if __name__ == "__main__":
    main()
