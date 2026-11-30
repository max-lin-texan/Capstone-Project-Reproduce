"""Summarize trajectories and patient components for the four retained solutions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .clinical_validation import finalist_paths, read_stays
from .clustering2 import RESULTS_ROOT, cluster_color, load_factors, plt, read_primary_models
from .cpd import arrange_tensor
from .data_preprocessing import DATA_DIR, N_HOURS, NEW_FEATURES
from .heatmap_colors import SIGNED_HEATMAP

RETAINED = {
    ("cpd", "cosine", "spectral", 6),
    ("nncpd", "euclidean", "kmeans", 2),
    ("nncpd", "cosine", "spherical_kmeans", 3),
    ("nncpd", "cosine", "spectral", 6),
}
METHOD_NAMES = {
    "kmeans": "K-means", "spherical_kmeans": "Spherical K-means", "spectral": "Spectral",
}
FEATURE_NAMES = {
    "arterial_bp_systolic": "Arterial systolic blood pressure (mmHg)",
    "heart_rate": "Heart rate (beats/min)",
    "respiratory_rate": "Respiratory rate (breaths/min)",
    "base_excess": "Base excess (mEq/L)",
    "creatinine": "Creatinine (mg/dL)",
    "pt_inr": "PT/INR",
    "lactate": "Lactate (mmol/L)",
    "wbc": "White blood cell count",
    "platelets": "Platelet count",
    "oxygen_saturation": "Oxygen saturation (%)",
    "urine_output": "Hourly urine output (mL)",
}
STAY = "patientunitstayid"


def observed_cells(path: Path, ids: pd.Index, features: list[str]) -> np.ndarray:
    """Mark each stay, feature, and hour with at least one original measurement."""
    observed = np.zeros((len(ids), N_HOURS, len(features)), dtype=bool)
    columns = [STAY, "offset", *features]
    for chunk in pd.read_csv(path, usecols=columns, chunksize=200_000):
        locations = ids.get_indexer(chunk[STAY])
        valid = (locations >= 0) & chunk.offset.between(0, N_HOURS * 60).to_numpy()
        hours = (chunk.loc[valid, "offset"] // 60).clip(upper=N_HOURS - 1).to_numpy(int)
        readings = chunk.loc[valid, features].notna().to_numpy()
        # Repeated rows, including repeats split across chunks, count once per stay-hour.
        np.logical_or.at(observed, (locations[valid], hours), readings)
    return observed.transpose(0, 2, 1)


def summarize_trajectories(values, observed, labels, features) -> pd.DataFrame:
    rows = []
    for cluster in np.unique(labels):
        mask = labels == cluster
        q1, median, q3 = np.percentile(values[mask], [25, 50, 75], axis=0)
        counts = observed[mask].sum(axis=0)
        for index, feature in enumerate(features):
            rows.append(pd.DataFrame({
                "cluster": cluster, "feature": feature, "hour": np.arange(values.shape[-1]),
                "cluster_stays": mask.sum(), "observed_stays": counts[index],
                "observed_fraction": counts[index] / mask.sum(),
                "median": median[index], "q1": q1[index], "q3": q3[index],
            }))
    return pd.concat(rows, ignore_index=True)


def summarize_components(values, labels, components) -> pd.DataFrame:
    rows = []
    for cluster in np.unique(labels):
        group = values[labels == cluster]
        q1, median, q3 = np.percentile(group, [25, 50, 75], axis=0)
        rows.append(pd.DataFrame({
            "cluster": cluster, "component": components, "cluster_stays": len(group),
            "mean_z": group.mean(axis=0), "median_z": median, "q1_z": q1, "q3_z": q3,
        }))
    return pd.concat(rows, ignore_index=True)


def plot_trajectory(table, feature, title, limits, coverage_max, path: Path) -> None:
    figure, (curve, coverage) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, height_ratios=(3, 1), layout="constrained",
    )
    for cluster, group in table.groupby("cluster", sort=True):
        color = cluster_color(int(cluster))
        curve.plot(group.hour, group["median"], color=color,
                   label=f"Cluster {cluster} (n={int(group.cluster_stays.iloc[0]):,})")
        curve.fill_between(group.hour, group.q1, group.q3, color=color, alpha=.16, linewidth=0)
        coverage.plot(group.hour, group.observed_stays, color=color, linewidth=1.3)
    figure.suptitle(title)
    curve.set(title="Hourly cohort median and interquartile range · imputed data",
              ylabel=FEATURE_NAMES[feature], ylim=limits,
              xlim=(0, N_HOURS - 1))
    curve.legend(ncols=2, fontsize=8, frameon=False)
    coverage.set(title="Stays with an original measurement", ylabel="ICU stays",
                 xlabel="Hours since ICU admission", ylim=(0, coverage_max))
    for axis in (curve, coverage):
        axis.grid(alpha=.2)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_component_profile(table, components, title, limit, path: Path) -> None:
    matrix = table.pivot(index="cluster", columns="component", values="mean_z").reindex(columns=components)
    figure, axis = plt.subplots(figsize=(11, max(3, .6 * len(matrix) + 2)), layout="constrained")
    image = axis.imshow(matrix, cmap=SIGNED_HEATMAP, vmin=-limit, vmax=limit, aspect="auto")
    axis.set(
        title=f"{title}\nMean standardized patient factor score by cluster",
        xlabel="CPD / NNCPD component", xticks=range(len(components)), xticklabels=components,
        yticks=range(len(matrix)), yticklabels=[f"Cluster {cluster}" for cluster in matrix.index],
    )
    axis.tick_params(axis="x", labelrotation=45)
    figure.colorbar(image, ax=axis, label="Mean standardized score")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_DIR)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    output_root = args.output_root or args.results_root / "interpretations"

    models = {model.method: model for _, model in read_primary_models(args.results_root).iterrows()}
    solutions = [
        item for item in finalist_paths(args.results_root)
        if (item[2], item[3], item[4], item[6]) in RETAINED
    ]
    if len(solutions) != len(RETAINED):
        raise ValueError("Expected the four retained clustering solutions")

    names = {method: f"{method}_{model.aggregation}_rank{int(model['rank'])}" for method, model in models.items()}
    if names != {"cpd": "cpd_median_rank15", "nncpd": "nncpd_median_rank13"}:
        raise ValueError("Primary factors changed; verify that they still match the retained cluster labels")

    hourly_path = args.data_root / "sepsis_measurement_imputed_new_median.csv"
    hourly = pd.read_csv(hourly_path, usecols=[STAY, "hour", *NEW_FEATURES])
    stay_ids, values = arrange_tensor(hourly, NEW_FEATURES)
    del hourly
    ids = pd.Index(stay_ids, name=STAY)
    observed = observed_cells(args.data_root / "sepsis_measurement_new.csv", ids, NEW_FEATURES)
    if not observed.any():
        raise ValueError("No original measurements joined to the trajectory cohort")

    factors = {}
    for method, model in models.items():
        factor_ids, components, standardized = load_factors(args.results_root, model)
        table = pd.DataFrame(standardized, index=factor_ids, columns=components)
        if len(table) != len(ids) or not ids.isin(table.index).all():
            raise ValueError(f"{method}: patient factors do not match the trajectory cohort")
        factors[method] = (components, table.loc[ids].to_numpy())

    summaries = []
    for path, _, model, distance, method, _, k in solutions:
        stored = read_stays(path, ["cluster"]).cluster
        if len(stored) != len(ids) or not ids.isin(stored.index).all():
            raise ValueError(f"ICU stay cohort differs in {path}")
        labels = stored.loc[ids]
        if labels.isna().any() or labels.nunique() != k or (labels < 1).any():
            raise ValueError(f"Expected {k} populated clusters in {path}")
        group_labels = labels.to_numpy(int)
        components, standardized = factors[model]
        trajectories = summarize_trajectories(values, observed, group_labels, NEW_FEATURES)
        profile = summarize_components(standardized, group_labels, components)
        folder = output_root / f"{names[model]}_{distance}_{method}_k{k}"
        title = f"{model.upper()} {models[model].aggregation} rank {int(models[model]['rank'])} · {distance.title()} {METHOD_NAMES[method]} · k={k}"
        summaries.append((folder, title, trajectories, profile, components))

    all_trajectories = pd.concat([item[2] for item in summaries], ignore_index=True)
    limits = all_trajectories.groupby("feature").agg(low=("q1", "min"), high=("q3", "max"),
                                                      coverage=("observed_stays", "max"))
    component_limit = max(1.0, max(item[3].mean_z.abs().max() for item in summaries))
    for folder, title, trajectories, profile, components in summaries:
        plots = folder / "feature_trajectories"
        plots.mkdir(parents=True, exist_ok=True)
        trajectories.to_csv(folder / "feature_trajectory_summary.csv", index=False)
        profile.to_csv(folder / "patient_component_profile.csv", index=False)
        for feature, table in trajectories.groupby("feature", sort=False):
            low, high, coverage = limits.loc[feature]
            padding = .05 * max(high - low, 1)
            plot_trajectory(
                table, feature, title, (low - padding, high + padding), max(1, coverage * 1.05),
                plots / f"{feature}.png",
            )
        plot_component_profile(profile, components, title, component_limit,
                               folder / "patient_component_profile.png")
        print(f"Wrote {folder}", flush=True)


if __name__ == "__main__":
    main()
