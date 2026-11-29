"""Select Gaussian mixture models for standardized overall patient factors."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .clustering_repeats import SEEDS
from .clustering2 import (
    OUTPUT_ROOT,
    RESULTS_ROOT,
    as_bool,
    cluster_color,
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
from .plot_style import LINE_BLUE, LINE_STYLES

COUNTS = range(2, 11)
COVARIANCES = ("spherical", "diag", "tied", "full")


def fit(values, k, covariance, seed):
    return GaussianMixture(
        n_components=k, covariance_type=covariance, n_init=5,
        max_iter=300, reg_covar=1e-6, random_state=seed,
    ).fit(values)


def plot_comparison(table, name, output):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, (column, title) in zip(axes, (("bic", "BIC"), ("aic", "AIC"))):
        for index, covariance in enumerate(COVARIANCES):
            group = table.loc[table.covariance_type.eq(covariance)].sort_values("k")
            scores = group[column].where(group.eligible)
            axis.plot(group.k, scores, color=LINE_BLUE, linestyle=LINE_STYLES[index],
                      marker="o", label=covariance)
            mark_ranked_candidates(axis, group.k, scores, group.candidate_rank)
        axis.set(xlabel="k", ylabel=title, xticks=list(COUNTS))
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.suptitle(f"{name}: Gaussian mixture model")
    figure.savefig(output / "candidate_comparison.png", dpi=180)
    plt.close(figure)


def plot_diagnostics(table, name, output):
    best = (table.loc[as_bool(table.eligible)].sort_values("bic")
            .drop_duplicates("k").set_index("k").reindex(COUNTS))
    ranks = best.candidate_rank
    fields = (
        ("delta_bic", "ΔBIC from best model", 1),
        ("smallest_cluster_fraction", "Smallest cluster (%)", 100),
        ("largest_cluster_fraction", "Largest cluster (%)", 100),
        ("subsample_ari_median", "Median subsample ARI (selected k)", 1),
        ("silhouette", "Silhouette (selected k)", 1),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, (column, title, scale) in zip(axes.flat, fields):
        values = best[column] * scale
        axis.plot(best.index, values, color=LINE_BLUE, marker="o",
                  linestyle="none" if column in {"subsample_ari_median", "silhouette"} else "-")
        mark_ranked_candidates(axis, best.index, values, ranks)
        axis.set(title=title, xlabel="k", xticks=list(COUNTS))
        axis.grid(alpha=0.2)
    for axis in axes.flat[3:5]:
        axis.set_ylim(-1.05, 1.05)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.suptitle(f"{name}: GMM diagnostics for the lowest-BIC model at each k")
    figure.savefig(output / "diagnostic_comparison.png", dpi=180)
    plt.close(figure)


def plot_solution_diagnostics(probabilities, stability, title, folder):
    posterior = probabilities.drop(columns="patientunitstayid").to_numpy()
    assignments = np.argmax(posterior, axis=1)
    confidence = np.max(posterior, axis=1)
    groups = np.unique(assignments)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    boxes = left.boxplot([confidence[assignments == group] for group in groups],
                         showfliers=False, patch_artist=True)
    for box, group in zip(boxes["boxes"], groups):
        box.set_facecolor(cluster_color(int(group) + 1))
        box.set_alpha(0.55)
    left.set_xticks(range(1, len(groups) + 1), labels=groups + 1)
    left.set(xlabel="Assigned cluster", ylabel="Maximum posterior probability", ylim=(0, 1.04),
             title="Assignment confidence by cluster")
    ari = stability.adjusted_rand_index
    right.scatter(stability.seed, ari, color=LINE_BLUE, label="Valid refit")
    if ari.notna().any():
        right.axhline(ari.median(), color="#606060", linestyle="--", label="Median ARI")
        right.legend()
    for seed in stability.loc[ari.isna(), "seed"]:
        right.text(seed, -0.95, "N/A", ha="center", fontsize=8)
    right.set(xlabel="Subsample seed", ylabel="ARI", xticks=stability.seed,
              ylim=(-1.05, 1.05), title=f"Subsample stability ({ari.count()}/{len(ari)} valid)")
    for axis in (left, right):
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle(title)
    figure.savefig(folder / "membership_and_stability.png", dpi=180)
    plt.close(figure)


def redraw_diagnostics(output, name):
    table = pd.read_csv(output / "candidate_metrics.csv")
    plot_diagnostics(table, name, output)
    for row in table.loc[as_bool(table.selected)].itertuples():
        folder = output / f"k{row.k}"
        plot_solution_diagnostics(
            pd.read_csv(folder / "membership_probabilities.csv"),
            pd.read_csv(folder / "subsample_stability.csv"),
            f"{name}: GMM, k={row.k}, {row.covariance_type}", folder,
        )


def evaluate_stability(values, labels, k, covariance):
    rows = []
    for seed in SEEDS:
        indices = np.sort(np.random.default_rng(seed).choice(
            len(values), size=int(0.8 * len(values)), replace=False,
        ))
        refit = fit(values[indices], k, covariance, seed)
        refit_labels = refit.predict(values[indices])
        count = np.unique(refit_labels).size
        ari = np.nan
        if refit.converged_ and count == k:
            ari = adjusted_rand_score(labels[indices], refit_labels)
        rows.append({"seed": seed, "converged": refit.converged_,
                     "refit_cluster_count": count, "adjusted_rand_index": ari})
    return pd.DataFrame(rows)


def write_solution(folder, row, fitted, ids, components, values, name):
    folder.mkdir(exist_ok=True)
    k, covariance = int(row.k), row.covariance_type
    labels = fitted.predict(values) + 1
    metadata = {"method": "gmm", "cluster_count": k, "covariance_type": covariance}
    stability = evaluate_stability(values, labels, k, covariance)
    stability.to_csv(folder / "subsample_stability.csv", index=False)
    with config_context(working_memory=128):
        silhouette = silhouette_score(values, labels)
    row["subsample_ari_median"] = stability.adjusted_rand_index.median()
    row["valid_subsamples"] = int(stability.adjusted_rand_index.notna().sum())
    row["silhouette"] = silhouette
    pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
    write_labels(ids, labels, metadata, folder / "cluster_labels.csv")
    probabilities = pd.DataFrame(fitted.predict_proba(values),
                                 columns=[f"cluster_{i}" for i in range(1, k + 1)])
    probabilities.insert(0, "patientunitstayid", ids)
    probabilities.to_csv(folder / "membership_probabilities.csv", index=False)
    sizes = cluster_sizes(ids, labels, metadata)
    sizes["mixture_weight"] = fitted.weights_[sizes.cluster.to_numpy() - 1]
    sizes.to_csv(folder / "cluster_sizes.csv", index=False)
    profiles = profile_rows(values, components, labels, metadata)
    profiles.to_csv(folder / "cluster_profiles.csv", index=False)
    title = f"{name}: GMM, k={k}, {covariance}"
    plot_sizes(sizes, title, folder / "cluster_sizes.png")
    plot_profile(profiles, title, folder / "cluster_profile_heatmap.png")
    plot_pca(values, labels, title, folder / "pca_embedding.png")
    plot_solution_diagnostics(probabilities, stability, title, folder)
    return row


def run_model(model, results_root, output_root):
    ids, components, values = load_factors(results_root, model)
    name = model_label(model)
    output = output_root / name
    output.mkdir(parents=True, exist_ok=True)
    rows, fits = [], {}
    for k, covariance in product(COUNTS, COVARIANCES):
        print(f"{name}: GMM k={k}, covariance={covariance}", flush=True)
        fitted = fit(values, k, covariance, 42)
        counts = np.bincount(fitted.predict(values), minlength=k)
        observed = np.count_nonzero(counts)
        rows.append({
            "k": k, "covariance_type": covariance, "converged": fitted.converged_,
            "iterations": fitted.n_iter_, "observed_cluster_count": observed,
            "eligible": fitted.converged_ and observed == k,
            "bic": fitted.bic(values), "aic": fitted.aic(values),
            "smallest_cluster_fraction": counts.min() / len(ids),
            "largest_cluster_fraction": counts.max() / len(ids),
        })
        fits[k, covariance] = fitted
    table = pd.DataFrame(rows)
    eligible = table.loc[table.eligible].sort_values(["bic", "k", "covariance_type"])
    selected = eligible.drop_duplicates("k").head(2)
    table["delta_bic"] = (table.bic - eligible.bic.min()).where(table.eligible)
    table["candidate_rank"] = pd.Series(range(1, len(selected) + 1),
                                        index=selected.index, dtype="Int64")
    table["selected"] = table.candidate_rank.notna()
    table["subsample_ari_median"] = np.nan
    table["valid_subsamples"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    table["silhouette"] = np.nan
    for index in selected.index:
        row = table.loc[index].copy()
        assessed = write_solution(output / f"k{row.k}", row, fits[row.k, row.covariance_type],
                                  ids, components, values, name)
        for column in ("subsample_ari_median", "valid_subsamples", "silhouette"):
            table.at[index, column] = assessed[column]
    table.to_csv(output / "candidate_metrics.csv", index=False)
    plot_comparison(table, name, output)
    plot_diagnostics(table, name, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-method", choices=("cpd", "nncpd"), required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT / "Model_based" / "gmm")
    parser.add_argument("--plots-only", action="store_true", help="Draw diagnostics from existing CSVs.")
    args = parser.parse_args()
    models = read_primary_models(args.results_root)
    rows = models.loc[models.method.eq(args.model_method)]
    if len(rows) != 1:
        raise ValueError(f"Expected one overall primary {args.model_method} model")
    model = rows.iloc[0]
    if args.plots_only:
        name = model_label(model)
        redraw_diagnostics(args.output_root / name, name)
    else:
        run_model(model, args.results_root, args.output_root)


if __name__ == "__main__":
    main()
