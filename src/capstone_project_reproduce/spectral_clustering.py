"""Evaluate spectral clustering on a primary overall CPD or NNCPD model."""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh
from sklearn import config_context
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

from .clustering_repeats import SEEDS
from .plot_style import LINE_BLUE, LINE_STYLES
from .clustering2 import (
    CANDIDATE_COLORS,
    OUTPUT_ROOT,
    RESULTS_ROOT,
    cluster_sizes,
    load_factors,
    model_label,
    mark_ranked_candidates,
    plot_pca,
    plot_profile,
    plot_sizes,
    plt,
    profile_rows,
    read_primary_models,
    write_labels,
)

COUNTS = range(2, 11)
NEIGHBORS = (5, 10, 20, 40)


def neighbor_graph(values, n, jobs, *, metric="euclidean"):
    graph = kneighbors_graph(values, n, include_self=False, n_jobs=jobs, metric=metric)
    return ((graph + graph.T) * 0.5).tocsr()


def graph_eigenvalues(graph):
    """Smallest eigenvalues of the normalized Laplacian, including zeros."""
    matrix = laplacian(graph, normed=True).astype(float).tocsr()
    values = eigsh(
        matrix, k=max(COUNTS) + 1, which="SA", tol=1e-8,
        v0=np.random.default_rng(42).standard_normal(matrix.shape[0]),
        return_eigenvectors=False,
    )
    values = np.sort(values)
    values[np.abs(values) < 1e-10] = 0
    return values


def add_eigengaps(metrics, spectra):
    table = metrics.drop(columns=["lambda_k", "lambda_k_plus_1", "eigengap"], errors="ignore")
    rows = []
    for n, eigenvalues in spectra.items():
        for k in COUNTS:
            lower, upper = eigenvalues[k - 1:k + 1]
            rows.append({
                "k": k, "n_neighbors": n, "lambda_k": lower,
                "lambda_k_plus_1": upper, "eigengap": upper - lower,
            })
    return table.merge(pd.DataFrame(rows), on=["k", "n_neighbors"], validate="one_to_one")


def fit_graph(graph, k):
    model = SpectralClustering(
        n_clusters=k, affinity="precomputed", assign_labels="cluster_qr", random_state=42,
    )
    return model.fit_predict(graph) + 1


def scan_candidates(values, jobs, *, metric="euclidean", samples=None, neighbors=NEIGHBORS,
                    rescale_samples=True):
    labels_by_case = {}
    metrics = []
    stability = []
    components = []
    spectra = {}
    if samples is None:
        samples = {
            seed: np.sort(np.random.default_rng(seed).choice(
                len(values), size=int(0.8 * len(values)), replace=False,
            ))
            for seed in SEEDS
        }
    standardized_samples = {
        seed: (values[index] if metric == "cosine" or not rescale_samples else StandardScaler().fit_transform(values[index]))
        for seed, index in samples.items()
    }
    for n in neighbors:
        graph = neighbor_graph(values, n, jobs, metric=metric)
        spectra[n] = graph_eigenvalues(graph)
        component_count, membership = connected_components(graph, directed=False)
        sizes = np.bincount(membership)
        components.extend(
            {"n_neighbors": n, "graph_component": component, "patient_count": count}
            for component, count in enumerate(sizes, start=1)
        )
        sample_graphs = {}
        for seed, sample in standardized_samples.items():
            sample_graphs[seed] = neighbor_graph(sample, n, jobs, metric=metric)
        for k in COUNTS:
            print(f"Spectral Clustering: k={k}, neighbors={n}", flush=True)
            labels = fit_graph(graph, k)
            labels_by_case[k, n] = labels
            aris = []
            for seed, index in samples.items():
                refit = fit_graph(sample_graphs[seed], k)
                ari = adjusted_rand_score(labels[index], refit)
                aris.append(ari)
                stability.append({
                    "k": k, "n_neighbors": n, "seed": seed, "sample_size": len(index),
                    "refit_cluster_count": np.unique(refit).size, "adjusted_rand_index": ari,
                })
            actual_k = np.unique(labels).size
            smallest = np.unique(labels, return_counts=True)[1].min() / len(labels)
            with config_context(working_memory=128):
                silhouette = silhouette_score(values, labels, metric=metric) if 1 < actual_k < len(labels) else np.nan
            metrics.append({
                "k": k, "n_neighbors": n, "actual_cluster_count": actual_k,
                "graph_component_count": component_count,
                "largest_graph_component_fraction": sizes.max() / len(values),
                "subsample_ari_median": np.median(aris), "subsample_ari_min": min(aris),
                "silhouette": silhouette,
                "calinski_harabasz": calinski_harabasz_score(values, labels) if np.isfinite(silhouette) else np.nan,
                "davies_bouldin": davies_bouldin_score(values, labels) if np.isfinite(silhouette) else np.nan,
                "smallest_cluster_fraction": smallest, "small_cluster_warning": smallest < 0.01,
            })
    return add_eigengaps(pd.DataFrame(metrics), spectra), labels_by_case, pd.DataFrame(stability), pd.DataFrame(components), spectra


def rank_candidates(metrics):
    table = metrics.sort_values(
        ["eigengap", "subsample_ari_median", "silhouette", "k", "n_neighbors"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)
    eligible = table.k.eq(table.actual_cluster_count) & table.eigengap.notna() & table.silhouette.notna()
    best = table.loc[eligible].drop_duplicates("k")
    ranks = pd.Series(range(1, len(best) + 1), index=best.index, dtype="Int64")
    table["candidate_rank"] = ranks
    table["selected"] = table.index.isin(best.head(2).index)
    return table


def plot_comparison(table, name, path):
    fields = (
        ("eigengap", "Normalized Laplacian eigengap"),
        ("subsample_ari_median", "Median subsample ARI"),
        ("silhouette", "Silhouette"),
        ("smallest_cluster_fraction", "Smallest cluster (%)"),
        ("calinski_harabasz", "Calinski–Harabasz"),
        ("davies_bouldin", "Davies–Bouldin"),
        ("graph_component_count", "Connected components"),
    )
    figure, axes = plt.subplots(2, 4, figsize=(17, 7), layout="constrained")
    ranks = table.candidate_rank.where(table.selected)
    for axis, (column, title) in zip(axes.flat, fields):
        scale = 100 if column == "smallest_cluster_fraction" else 1
        for index, (neighbors, group) in enumerate(table.groupby("n_neighbors")):
            group = group.sort_values("k")
            axis.plot(group.k, group[column] * scale, color=LINE_BLUE, linestyle=LINE_STYLES[index % len(LINE_STYLES)], marker="o", label=f"{neighbors} neighbors")
        mark_ranked_candidates(axis, table.k, table[column] * scale, ranks)
        axis.set(title=title, xlabel="k", xticks=list(COUNTS))
        axis.grid(alpha=0.2)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center", frameon=False)
    figure.suptitle(f"{name}: Spectral Clustering")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_eigengap(spectra, table, name, path):
    """Show the Laplacian spectrum and the candidate gaps for each graph."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for axis, (neighbors, eigenvalues) in zip(axes.flat, sorted(spectra.items())):
        indices = np.arange(1, len(eigenvalues) + 1)
        axis.plot(indices, eigenvalues, marker="o", color=LINE_BLUE)
        candidates = table.loc[table.n_neighbors.eq(neighbors)]
        top_two = candidates.sort_values(
            ["eigengap", "k"], ascending=[False, True]
        ).head(2)
        styles = (
            ("Largest gap", CANDIDATE_COLORS[0], "--"),
            ("Second-largest gap", CANDIDATE_COLORS[1], "-."),
        )
        marks = {int(row.k): style for row, style in zip(top_two.itertuples(), styles)}
        selected = candidates.loc[candidates.selected].sort_values("candidate_rank")
        for row in selected.itertuples():
            k = int(row.k)
            label, color, linestyle = marks.get(k, ("", "#7646a2", ":"))
            selection = f"Selected #{row.candidate_rank}"
            marks[k] = (f"{label} · {selection}" if label else selection, color, linestyle)
        for k, (label, color, linestyle) in marks.items():
            bottom, top = eigenvalues[k - 1:k + 1]
            axis.axvspan(k, k + 1, color=color, alpha=0.09)
            axis.vlines(
                k + 0.5, bottom, top, color=color, linestyles=linestyle, linewidth=2.5,
                label=f"{label}: k={k}, gap={top - bottom:.3g}",
            )
        title = f"{neighbors} neighbors"
        if not selected.empty:
            choices = ", ".join(
                f"#{int(row.candidate_rank)} k={int(row.k)}" for row in selected.itertuples()
            )
            title += f" | SELECTED: {choices}"
            axis.set_facecolor("#f8f4fd")
            for spine in axis.spines.values():
                spine.set_color("#7646a2")
                spine.set_linewidth(2.3)
        axis.set_title(
            title, fontweight="bold" if not selected.empty else "normal",
            color="#603589" if not selected.empty else "#222222",
        )
        axis.set(
            xlabel="Eigenvalue index",
            ylabel="Normalized Laplacian eigenvalue",
            xticks=indices,
        )
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=8)
    figure.suptitle(f"{name}: Spectral eigengaps")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_agreement(root, name, patient_ids, solutions, output):
    neighbor_rows = []
    reference_rows = []
    for k in COUNTS:
        for first, second in combinations(NEIGHBORS, 2):
            neighbor_rows.append({
                "k": k, "n_neighbors_a": first, "n_neighbors_b": second,
                "adjusted_rand_index": adjusted_rand_score(solutions[k, first], solutions[k, second]),
            })
        references = {
            "kmeans": root / "kmeans" / name / f"k{k}" / "cluster_labels.csv",
            "ward": root / "hierarchical" / name / "ward" / f"k{k}" / "cluster_labels.csv",
        }
        for method, path in references.items():
            if not path.is_file():
                continue
            labels = pd.read_csv(path).set_index("patientunitstayid").cluster
            if not labels.index.is_unique or len(labels) != len(patient_ids):
                raise ValueError(f"Patient IDs do not match in {path}")
            for n in NEIGHBORS:
                reference_rows.append({
                    "k": k, "n_neighbors": n, "reference_method": method,
                    "adjusted_rand_index": adjusted_rand_score(labels.loc[patient_ids], solutions[k, n]),
                })
    pd.DataFrame(neighbor_rows).to_csv(output / "neighbor_agreement.csv", index=False)
    pd.DataFrame(reference_rows, columns=[
        "k", "n_neighbors", "reference_method", "adjusted_rand_index",
    ]).to_csv(output / "cross_method_agreement.csv", index=False)


def write_selected(table, solutions, patient_ids, components, values, name, output):
    for candidate in table.loc[table.selected].to_dict("records"):
        k, n = candidate["k"], candidate["n_neighbors"]
        labels = solutions[k, n]
        folder = output / f"k{k}"
        folder.mkdir(exist_ok=True)
        metadata = {"method": "spectral", "cluster_count": k, "n_neighbors": n}
        pd.DataFrame([candidate]).to_csv(folder / "metrics.csv", index=False)
        write_labels(patient_ids, labels, metadata, folder / "cluster_labels.csv")
        sizes = cluster_sizes(patient_ids, labels, metadata)
        sizes.to_csv(folder / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(folder / "cluster_profiles.csv", index=False)
        title = f"{name}: Spectral Clustering, k={k}, {n} neighbors"
        plot_sizes(sizes, title, folder / "cluster_sizes.png")
        plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
        plot_pca(values, labels, title, folder / "pca_embedding.png")


def archive_unselected_candidates(output, selected_counts):
    selected = {f"k{k}" for k in selected_counts}
    stale = [
        path for path in output.iterdir()
        if path.is_dir() and path.name.startswith("k")
        and path.name[1:].isdigit() and path.name not in selected
    ]
    if not stale:
        return
    archive = RESULTS_ROOT.parent / "previous_candidates" / "spectral" / output.name
    archive.mkdir(parents=True, exist_ok=True)
    backup = Path(mkdtemp(prefix="prior-", dir=archive))
    for path in stale:
        path.rename(backup / path.name)
    print(f"Archived prior candidates in {backup}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--rerank-only", action="store_true", help="Use saved stability and validity scores.")
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), default="nncpd")
    args = parser.parse_args()
    primary = read_primary_models(args.results_root)
    primary = primary.loc[primary.method.eq(args.model_method)]
    if len(primary) != 1:
        raise ValueError(f"Expected exactly one primary overall {args.model_method} model")
    model = primary.iloc[0]
    name = model_label(model)
    patient_ids, components, values = load_factors(args.results_root, model)
    output = args.algorithm_root / "spectral" / name
    output.mkdir(parents=True, exist_ok=True)
    if args.rerank_only:
        metrics = pd.read_csv(output / "candidate_metrics.csv")
        expected = {(k, n) for k in COUNTS for n in NEIGHBORS}
        if len(metrics) != len(expected) or set(zip(metrics.k, metrics.n_neighbors)) != expected:
            raise ValueError("Expected all 36 previously fitted spectral settings")
        graphs = {n: neighbor_graph(values, n, args.jobs) for n in NEIGHBORS}
        spectra = {n: graph_eigenvalues(graph) for n, graph in graphs.items()}
        table = rank_candidates(add_eigengaps(metrics, spectra))
        solutions = {
            (row.k, row.n_neighbors): fit_graph(graphs[row.n_neighbors], row.k)
            for row in table.loc[table.selected].itertuples()
        }
        for (k, _), labels in solutions.items():
            if np.unique(labels).size != k:
                raise ValueError(f"Refitted spectral candidate did not reproduce k={k}")
    else:
        metrics, solutions, stability, graph_components, spectra = scan_candidates(values, args.jobs)
        table = rank_candidates(metrics)
        stability.to_csv(output / "subsample_stability.csv", index=False)
        graph_components.to_csv(output / "graph_components.csv", index=False)
        write_agreement(args.algorithm_root, name, patient_ids, solutions, output)

    pd.DataFrame([
        {"n_neighbors": n, "eigenvalue_number": i, "eigenvalue": value}
        for n, spectrum in spectra.items()
        for i, value in enumerate(spectrum, 1)
    ]).to_csv(output / "laplacian_eigenvalues.csv", index=False)
    table.to_csv(output / "candidate_metrics.csv", index=False)
    plot_comparison(table, name, output / "candidate_comparison.png")
    plot_eigengap(spectra, table, name, output / "eigengap.png")
    write_selected(table, solutions, patient_ids, components, values, name, output)
    archive_unselected_candidates(output, table.loc[table.selected, "k"])
    print(table.loc[table.selected].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
