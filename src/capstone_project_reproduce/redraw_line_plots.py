"""Redraw current result line plots from saved CSV tables."""

import argparse
from pathlib import Path

import pandas as pd

from . import (
    affinity_propagation_clustering,
    bayesian_gmm_clustering,
    clustering,
    clustering2,
    compare_patient_scaling,
    cpd,
    gmm_clustering,
    hdbscan_clustering,
    kmedoids_clustering,
    mean_shift_clustering,
    nncpd,
    patient_clustering,
    spectral_clustering,
)


def redraw_decompositions(root, shard, shards):
    directories = sorted({path.parent for path in root.glob("**/rank*_patient.csv")})
    for directory in directories[shard::shards]:
        print(f"Redrawing {directory}", flush=True)
        summary = directory / "fit_summary.csv"
        if summary.is_file():
            title = None
            if directory.name.startswith("nncpd"):
                title = f"Non-negative CP fit vs rank (best of {len(nncpd.SEEDS)} starts)"
            cpd.plot_fit(pd.read_csv(summary), directory, title=title)
        cpd.plot_factor_figures(directory)


def redraw_other_plots(root):
    for source in root.rglob("centroids.csv"):
        folder = source.parent
        if not (folder / "figure2.png").is_file():
            continue
        table = pd.read_csv(source)
        features = table.feature.unique().tolist()
        index = pd.MultiIndex.from_product(
            [clustering.ORGANS, features, range(clustering.N_HOURS)],
            names=["cluster", "feature", "hour"],
        )
        values = table.set_index(index.names).loc[index, "value"].to_numpy()
        centroids = values.reshape(len(clustering.ORGANS), len(features), clustering.N_HOURS)
        clustering.plot_centroids(centroids, folder / "figure2.png", features)

    for source in root.rglob("clustering_metrics.csv"):
        patient_clustering.plot_metrics(pd.read_csv(source), source.with_suffix(".png"))

    for source in root.rglob("common_space_metrics.csv"):
        folder = source.parent
        compare_patient_scaling.plot_comparison(
            folder, folder.name, pd.read_csv(folder / "same_k_agreement.csv"), pd.read_csv(source),
        )

    algorithm = root / "patient_clustering2" / "Algorithm_based"
    for source in (algorithm / "hierarchical").glob("*/ward/cut_candidates.csv"):
        folder = source.parent.parent
        clustering2.plot_hierarchical_metrics(folder, f"{folder.name}: Hierarchical cut metrics")
    for source in (algorithm / "kmeans").glob("*/cut_metrics_comparison.csv"):
        clustering2.plot_kmeans_cut_metrics(pd.read_csv(source), source.parent)
    for source in (algorithm / "mean_shift").glob("*/bandwidth_summary.csv"):
        mean_shift_clustering.plot_summary(pd.read_csv(source), source.parent.name,
                                           source.with_suffix(".png"))

    draw = {
        "affinity_propagation": affinity_propagation_clustering.plot_summary,
        "bayesian_gmm": bayesian_gmm_clustering.plot_comparison,
        "gmm": gmm_clustering.plot_comparison,
        "hdbscan": hdbscan_clustering.plot_summary,
        "kmedoids": kmedoids_clustering.plot_comparison,
    }
    for name, plot in draw.items():
        branch = "Model_based" if name in {"bayesian_gmm", "gmm"} else "Algorithm_based"
        for source in (root / "patient_clustering2" / branch / name).glob("*/candidate_metrics.csv"):
            plot(pd.read_csv(source), source.parent.name, source.parent)

    for source in (algorithm / "spectral").glob("*/candidate_metrics.csv"):
        folder = source.parent
        table = pd.read_csv(source, dtype={"candidate_rank": "Int64"})
        spectral_clustering.plot_comparison(table, folder.name, folder / "candidate_comparison.png")
        eigenvalues = pd.read_csv(folder / "laplacian_eigenvalues.csv")
        spectra = {
            neighbors: group.sort_values("eigenvalue_number").eigenvalue.to_numpy()
            for neighbors, group in eigenvalues.groupby("n_neighbors")
        }
        spectral_clustering.plot_eigengap(spectra, table, folder.name, folder / "eigengap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=clustering2.RESULTS_ROOT)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Expected 0 <= shard < shards")
    redraw_decompositions(args.results_root / "cpd&nncpd", args.shard, args.shards)
    if args.shard == 0:
        redraw_other_plots(args.results_root)


if __name__ == "__main__":
    main()
