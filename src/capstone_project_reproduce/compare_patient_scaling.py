"""Compare z-score, model weights, and reconstruction distance for patient clustering."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from .plot_style import LINE_BLUE, LINE_STYLES
from .clustering2 import (
    OUTPUT_ROOT,
    RESULTS_ROOT,
    as_bool,
    load_factors,
    model_label,
    plt,
    read_primary_models,
    run_hierarchical,
    run_kmeans,
)


SEEDS = [42, 43, 44, 45, 46]
COUNTS = list(range(2, 7))


def load_weights(results_root, model, components):
    directory = results_root / model["result_directory"]
    prefix = f"rank{int(model['rank'])}"
    for suffix in ("patient", "variable", "time"):
        factors = pd.read_csv(directory / f"{prefix}_{suffix}.csv")
        norms = np.linalg.norm(factors[components].to_numpy(float), axis=0)
        if not np.allclose(norms, 1, atol=0.002):
            raise ValueError(f"Expected unit-norm {suffix} factors in {directory}")
    table = pd.read_csv(directory / f"{prefix}_weights.csv").set_index("component")
    if not table.index.is_unique or set(table.index) != set(components):
        raise ValueError(f"Component weights do not match scores in {directory}")
    weights = table.loc[components, "weight"].to_numpy(float)
    if not np.isfinite(weights).all() or np.any(weights == 0):
        raise ValueError(f"Expected finite, nonzero weights in {directory}")
    return weights


def reconstruction_coordinates(directory, rank, components, raw, weights, output):
    feature, time = [
        pd.read_csv(directory / f"rank{rank}_{mode}.csv")[components].to_numpy(float)
        for mode in ("variable", "time")
    ]
    gram = (feature.T @ feature) * (time.T @ time) * np.outer(weights, weights)
    eigenvalues, vectors = np.linalg.eigh(gram)
    tolerance = np.finfo(float).eps * rank * np.max(np.abs(eigenvalues)) * 10
    if eigenvalues.min() < -tolerance:
        raise ValueError("Reconstruction Gram matrix is not positive semidefinite")
    transform = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    values = (raw - raw.mean(axis=0)) @ transform

    checks = []
    for left, right in np.random.default_rng(42).choice(len(raw), size=16, replace=False).reshape(-1, 2):
        direct = np.linalg.norm(
            (feature * ((raw[left] - raw[right]) * weights)) @ time.T
        )
        embedded = np.linalg.norm(values[left] - values[right])
        np.testing.assert_allclose(embedded, direct, rtol=1e-10, atol=1e-10)
        checks.append((left, right, direct, embedded))
    pd.DataFrame(gram, index=components, columns=components).to_csv(output / "reconstruction_gram.csv")
    pd.DataFrame(
        checks, columns=["row_a", "row_b", "frobenius_distance", "coordinate_distance"]
    ).to_csv(output / "distance_validation.csv", index=False)
    return values


def read_solutions(root, name, ids):
    solutions = {}
    selections = []
    for k in COUNTS:
        path = root / "kmeans" / name / f"k{k}" / "cluster_labels.csv"
        labels = pd.read_csv(path).set_index("patientunitstayid")["cluster"]
        if not labels.index.is_unique or len(labels) != len(ids) or not labels.index.isin(ids).all():
            raise ValueError(f"Patient IDs do not match the factor table in {path}")
        solutions["kmeans", k] = labels.loc[ids].to_numpy()

    method = "ward"
    folder = root / "hierarchical" / name / method
    leaves = pd.read_csv(folder / "leaf_index.csv")
    tree = pd.read_csv(folder / "linkage.csv", float_precision="round_trip")
    if not np.array_equal(leaves["patientunitstayid"], ids):
        raise ValueError(f"Leaf order does not match the factor table in {folder}")
    matrix = tree[["left_child_id", "right_child_id", "merge_height", "patient_count"]].to_numpy(float)
    cuts = pd.read_csv(folder / "cut_candidates.csv", float_precision="round_trip")
    for cut in cuts.itertuples():
        k = cut.cluster_count
        labels = fcluster(matrix, cut.cut_height, criterion="distance")
        if np.unique(labels).size != k:
            raise ValueError(f"Cut height does not reproduce k={k} in {folder}")
        solutions[method, k] = labels
    selections.append(cuts.loc[as_bool(cuts["selected"])])
    return solutions, pd.concat(selections, ignore_index=True)


def compare_solutions(output, solutions, spaces):
    cross_tabs = output / "cross_tabs"
    cross_tabs.mkdir(exist_ok=True)
    shared = sorted(set.intersection(*(set(cases) for cases in solutions.values())))
    comparison = []
    for method, k in shared:
        for first, second in combinations(solutions, 2):
            left = solutions[first][method, k]
            right = solutions[second][method, k]
            pd.crosstab(
                pd.Series(left, name=f"{first}_cluster"),
                pd.Series(right, name=f"{second}_cluster"),
            ).to_csv(cross_tabs / f"{method}_k{k}_{first}_vs_{second}.csv")
            comparison.append({
                "method": method, "k": k,
                "scaling_a": first, "scaling_b": second,
                "adjusted_rand_index": adjusted_rand_score(left, right),
                "min_fraction_a": np.unique(left, return_counts=True)[1].min() / len(left),
                "min_fraction_b": np.unique(right, return_counts=True)[1].min() / len(right),
            })

    scores = []
    for space, values in spaces.items():
        distances = squareform(pdist(values))
        for method, k in shared:
            for scaling, labels_by_case in solutions.items():
                labels = labels_by_case[method, k]
                scores.append({
                    "method": method,
                    "k": k,
                    "scaling": scaling,
                    "evaluation_space": space,
                    "silhouette": silhouette_score(distances, labels, metric="precomputed"),
                    "calinski_harabasz": calinski_harabasz_score(values, labels),
                    "davies_bouldin": davies_bouldin_score(values, labels),
                })
        del distances
    return pd.DataFrame(comparison), pd.DataFrame(scores)


def subsample_stability(spaces, solutions, include_ward_k4):
    """Compare full-data labels with refits on the same 80% subsamples."""
    rows = []
    candidates = [("ward", 2), ("kmeans", 2)]
    if include_ward_k4:
        candidates.append(("ward", 4))
    for seed in SEEDS:
        n = len(spaces["zscore"])
        indices = np.sort(np.random.default_rng(seed).choice(n, size=int(n * 0.8), replace=False))
        for scaling, values in spaces.items():
            sample = values[indices]
            if scaling == "zscore":
                sample = StandardScaler().fit_transform(sample)
            tree = linkage(sample, method="ward")
            for method, k in candidates:
                if method == "ward":
                    labels = fcluster(tree, k, criterion="maxclust")
                else:
                    labels = KMeans(n_clusters=k, n_init=20, random_state=SEEDS[0]).fit_predict(sample)
                rows.append({
                    "method": method,
                    "k": k,
                    "scaling": scaling,
                    "subsample_seed": seed,
                    "subsample_size": len(indices),
                    "refit_cluster_count": np.unique(labels).size,
                    "adjusted_rand_index": adjusted_rand_score(
                        solutions[scaling][method, k][indices], labels
                    ),
                })
    return pd.DataFrame(rows)


def plot_comparison(output, name, comparison, scores):
    figure, axes = plt.subplots(2, 5, figsize=(20, 8), layout="constrained", sharex=True)
    figure.suptitle(f"{name}: patient factor scaling")
    for row, method in zip(axes, ("kmeans", "ward")):
        subset = scores[(scores.method == method) & (scores.evaluation_space == "reconstruction")]
        for axis, metric, title in zip(row, (
            "silhouette", "calinski_harabasz", "davies_bouldin"
        ), ("Silhouette", "Calinski–Harabasz", "Davies–Bouldin")):
            for index, (scaling, group) in enumerate(subset.groupby("scaling")):
                axis.plot(group.k, group[metric], color=LINE_BLUE, linestyle=LINE_STYLES[index % len(LINE_STYLES)], marker=".", label=scaling)
            axis.set_title(title)
        row[0].set_ylabel(method.title())
        pairs = comparison[comparison.method == method]
        row[3].set_title("ARI between variants")
        row[4].set_title("Smallest group (%)")
        for index, ((first, second), group) in enumerate(pairs.groupby(["scaling_a", "scaling_b"])):
            row[3].plot(group.k, group.adjusted_rand_index, color=LINE_BLUE, linestyle=LINE_STYLES[index % len(LINE_STYLES)], marker=".", label=f"{first} / {second}")
        for index, scaling in enumerate(scores.scaling.unique()):
            first = pairs.loc[pairs.scaling_a == scaling, ["k", "min_fraction_a"]].rename(
                columns={"min_fraction_a": "fraction"}
            )
            second = pairs.loc[pairs.scaling_b == scaling, ["k", "min_fraction_b"]].rename(
                columns={"min_fraction_b": "fraction"}
            )
            size = pd.concat([first, second]).drop_duplicates("k").sort_values("k")
            row[4].plot(size.k, 100 * size.fraction, color=LINE_BLUE, linestyle=LINE_STYLES[index % len(LINE_STYLES)], marker=".", label=scaling)
        for axis in row:
            axis.set(xticks=range(2, 11))
            axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("k")
    for index in (0, 3):
        axes[0, index].legend(fontsize=7)
    figure.supxlabel("Validity metrics evaluated in reconstruction space")
    figure.savefig(output / "scaling_comparison.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--algorithm-root", type=Path, default=OUTPUT_ROOT / "Algorithm_based")
    args = parser.parse_args()
    baseline = args.algorithm_root
    weighted = baseline / "model_weight"
    reconstructed = baseline / "reconstruction"
    summary = baseline / "reconstruction_comparison"
    for _, model in read_primary_models(args.results_root).iterrows():
        name = model_label(model)
        print(f"Comparing patient factor scaling for {name}", flush=True)
        ids, components, zscore = load_factors(args.results_root, model)
        baseline_cases, baseline_cuts = read_solutions(baseline, name, ids)
        weighted_cases, weighted_cuts = read_solutions(weighted, name, ids)

        directory = args.results_root / model["result_directory"]
        rank = int(model["rank"])
        raw = pd.read_csv(directory / f"rank{rank}_patient.csv")[components].to_numpy(float)
        weights = load_weights(args.results_root, model, components)
        weighted_values = (raw - raw.mean(axis=0)) * weights

        output = summary / name
        output.mkdir(parents=True, exist_ok=True)
        values = reconstruction_coordinates(directory, rank, components, raw, weights, output)
        kmeans = reconstructed / "kmeans" / name
        hierarchical = reconstructed / "hierarchical" / name
        run_kmeans(ids, components, values, model, kmeans, COUNTS, SEEDS, None).to_csv(
            kmeans / "fixed_k_seed_stability.csv", index=False
        )
        run_hierarchical(ids, components, values, model, hierarchical, None)
        reconstructed_cases, reconstructed_cuts = read_solutions(reconstructed, name, ids)

        cuts = pd.concat([
            baseline_cuts.assign(scaling="zscore"),
            weighted_cuts.assign(scaling="model_weight"),
            reconstructed_cuts.assign(scaling="reconstruction"),
        ], ignore_index=True)
        cuts.to_csv(output / "selected_cuts.csv", index=False)
        for method, k in reconstructed_cases:
            if method == "kmeans":
                folder = kmeans / f"k{k}"
            elif ((reconstructed_cuts.linkage == method) & (reconstructed_cuts.cluster_count == k)).any():
                folder = hierarchical / method / f"k{k}"
            else:
                continue
            scores = pd.DataFrame(raw, columns=components)
            scores.groupby(reconstructed_cases[method, k]).mean().to_csv(
                folder / "mean_original_patient_scores.csv", index_label="cluster"
            )

        solutions = {
            "zscore": baseline_cases, "model_weight": weighted_cases,
            "reconstruction": reconstructed_cases,
        }
        spaces = {
            "zscore": zscore, "model_weight": weighted_values,
            "reconstruction": values,
        }
        comparison, scores = compare_solutions(output, solutions, spaces)
        comparison.to_csv(output / "same_k_agreement.csv", index=False)
        scores.to_csv(output / "common_space_metrics.csv", index=False)
        subsample_stability(spaces, solutions, model["method"] == "nncpd").to_csv(
            output / "subsample_stability.csv", index=False
        )
        plot_comparison(output, name, comparison, scores)


if __name__ == "__main__":
    main()
