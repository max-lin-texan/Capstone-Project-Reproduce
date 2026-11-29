"""Evaluate variational Bayesian Gaussian mixtures on overall patient factors."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import BayesianGaussianMixture

from .clustering2 import (
    OUTPUT_ROOT, RESULTS_ROOT, cluster_sizes, load_factors, mark_ranked_candidates,
    model_label, plot_pca, plot_profile, plot_sizes, plt, profile_rows,
    read_primary_models, write_labels,
)
from .gmm_clustering import COVARIANCES, SEEDS
from .plot_style import LINE_BLUE, LINE_STYLES

MAX_COMPONENTS = 10
CONCENTRATIONS = (0.01, 0.1, 1.0, 10.0)


def fit(values, covariance, concentration, seed):
    return BayesianGaussianMixture(
        n_components=MAX_COMPONENTS,
        covariance_type=covariance,
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=concentration,
        reg_covar=1e-6,
        n_init=3,
        max_iter=500,
        random_state=seed,
    ).fit(values)


def evaluate_stability(values, labels, covariance, concentration, subsamples):
    rows = []
    for seed, indices in subsamples.items():
        fitted = fit(values[indices], covariance, concentration, seed)
        refit = fitted.predict(values[indices])
        count = np.unique(refit).size
        ari = np.nan
        if fitted.converged_ and count >= 2 and np.unique(labels[indices]).size >= 2:
            ari = adjusted_rand_score(labels[indices], refit)
        rows.append({
            "covariance_type": covariance, "concentration": concentration, "seed": seed,
            "converged": fitted.converged_, "refit_cluster_count": count,
            "adjusted_rand_index": ari,
        })
    return rows


def plot_comparison(table, name, output):
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fields = (
        ("cluster_count", "Observed cluster count"),
        ("subsample_ari_median", "Median subsample ARI"),
        ("silhouette", "Silhouette"),
        ("smallest_cluster_fraction", "Smallest cluster fraction"),
    )
    for axis, (column, label) in zip(axes.flat, fields):
        axis.set_xscale("log")
        axis.set_xlim(min(CONCENTRATIONS) / 2, max(CONCENTRATIONS) * 2)
        for index, covariance in enumerate(COVARIANCES):
            group = table.loc[table.covariance_type.eq(covariance)].sort_values("concentration")
            axis.plot(group.concentration, group[column], color=LINE_BLUE,
                      linestyle=LINE_STYLES[index], marker="o", label=covariance)
            mark_ranked_candidates(axis, group.concentration, group[column], group.candidate_rank)
        axis.set(xlabel="Dirichlet process concentration", ylabel=label)
        axis.set_xticks(CONCENTRATIONS, labels=[str(value) for value in CONCENTRATIONS])
        axis.grid(alpha=0.2)
    axes.flat[0].legend()
    figure.suptitle(f"{name}: Bayesian Gaussian mixture")
    figure.savefig(output / "candidate_comparison.png", dpi=180)
    plt.close(figure)


def write_solution(output, row, fitted, ids, components, values, name):
    k = int(row["cluster_count"])
    folder = output / f"k{k}"
    folder.mkdir(exist_ok=True)
    assignments = fitted.predict(values)
    active = np.unique(assignments)
    inactive = np.setdiff1d(np.arange(MAX_COMPONENTS), active)
    order = np.concatenate([active, inactive])
    labels = np.argsort(order)[assignments] + 1
    probability_columns = (
        [f"cluster_{i}" for i in range(1, k + 1)]
        + [f"unassigned_component_{i + 1}" for i in inactive]
    )
    probabilities = pd.DataFrame(fitted.predict_proba(values)[:, order], columns=probability_columns)
    probabilities.insert(0, "patientunitstayid", ids)
    probabilities.to_csv(folder / "membership_probabilities.csv", index=False)
    pd.DataFrame({
        "probability_column": probability_columns,
        "model_component": order + 1,
        "mixture_weight": fitted.weights_[order],
        "map_patient_count": np.bincount(assignments, minlength=MAX_COMPONENTS)[order],
    }).to_csv(folder / "mixture_components.csv", index=False)

    metadata = {"method": "bayesian_gmm", "cluster_count": k,
                "covariance_type": row["covariance_type"], "concentration": row["concentration"]}
    pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
    write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
    sizes = cluster_sizes(ids, labels, metadata)
    sizes["mixture_weight"] = fitted.weights_[active]
    sizes.to_csv(folder / "cluster_sizes.csv", index=False)
    profiles = profile_rows(values, components, labels, metadata)
    profiles.to_csv(folder / "cluster_profiles.csv", index=False)
    title = f"{name}: Bayesian GMM, k={k}, {row['covariance_type']}"
    plot_sizes(sizes, title, folder / "cluster_sizes.png")
    plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
    plot_pca(values, labels, title, folder / "pca_embedding.png")


def run_model(model, results_root, output_root):
    ids, components, values = load_factors(results_root, model)
    name = model_label(model)
    output = output_root / name
    output.mkdir(parents=True, exist_ok=True)
    sample_size = int(0.8 * len(ids))
    if sample_size < MAX_COMPONENTS:
        raise ValueError(f"{name}: too few patients for {MAX_COMPONENTS} mixture components")
    subsamples = {
        seed: np.sort(np.random.default_rng(seed).choice(len(ids), sample_size, replace=False))
        for seed in SEEDS
    }
    metrics, stability, solutions = [], [], {}
    for covariance, concentration in product(COVARIANCES, CONCENTRATIONS):
        print(f"{name}: Bayesian GMM covariance={covariance}, concentration={concentration}", flush=True)
        fitted = fit(values, covariance, concentration, 42)
        labels = fitted.predict(values)
        counts = np.unique(labels, return_counts=True)[1]
        k = len(counts)
        row = {
            "covariance_type": covariance, "concentration": concentration,
            "max_components": MAX_COMPONENTS, "cluster_count": k,
            "converged": fitted.converged_, "iterations": fitted.n_iter_,
            "variational_lower_bound": fitted.lower_bound_,
            "smallest_cluster_fraction": counts.min() / len(ids),
            "largest_cluster_fraction": counts.max() / len(ids),
            "small_cluster_warning": counts.min() / len(ids) < 0.01,
            "subsample_ari_median": np.nan, "valid_subsamples": 0, "silhouette": np.nan,
        }
        metrics.append(row)
        if not fitted.converged_ or k < 2:
            continue
        refits = evaluate_stability(values, labels, covariance, concentration, subsamples)
        stability.extend(refits)
        valid = [result["adjusted_rand_index"] for result in refits
                 if np.isfinite(result["adjusted_rand_index"])]
        row["valid_subsamples"] = len(valid)
        with config_context(working_memory=128):
            row["silhouette"] = silhouette_score(values, labels)
        if len(valid) == len(SEEDS):
            row["subsample_ari_median"] = np.median(valid)
            solutions[covariance, concentration] = fitted

    table = pd.DataFrame(metrics)
    selected = (
        table.dropna(subset=["subsample_ari_median", "silhouette"])
        .sort_values(["subsample_ari_median", "silhouette", "cluster_count", "covariance_type",
                      "concentration"], ascending=[False, False, True, True, True])
        .drop_duplicates("cluster_count")
        .head(2)
    )
    table["candidate_rank"] = pd.Series(range(1, len(selected) + 1),
                                        index=selected.index, dtype="Int64")
    table["selected"] = table.candidate_rank.notna()
    table.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(stability, columns=[
        "covariance_type", "concentration", "seed", "converged",
        "refit_cluster_count", "adjusted_rand_index",
    ]).to_csv(output / "subsample_stability.csv", index=False)
    plot_comparison(table, name, output)
    for row in table.loc[selected.index].to_dict("records"):
        fitted = solutions[row["covariance_type"], row["concentration"]]
        write_solution(output, row, fitted, ids, components, values, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "Model_based" / "bayesian_gmm")
    args = parser.parse_args()
    models = read_primary_models(args.results_root)
    rows = models.loc[models.method.eq(args.model_method)]
    if len(rows) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    run_model(rows.iloc[0], args.results_root, args.output_root)


if __name__ == "__main__":
    main()
