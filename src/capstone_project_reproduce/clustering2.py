"""Run K-means and hierarchical patient-factor clustering for the primary overall models."""

import argparse
from itertools import combinations
from pathlib import Path
from shutil import rmtree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import linear_sum_assignment
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


from .clustering_repeats import SEEDS
from .pca_3d import (
    DENSITY_GRID_SIZE, DENSITY_PAD, DENSITY_SIGMA, DENSITY_TRUNCATE,
    SCATTER_ALPHA, SCATTER_SIZE, plot_pca_3d_panels,
)
from .plot_style import LINE_BLUE
from .hospitals import patient_hospital_names

from .heatmap_colors import NONNEGATIVE_HEATMAP, SIGNED_HEATMAP, profile_heatmap

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_DIR / "results"
OUTPUT_ROOT = RESULTS_ROOT / "patient_clustering2"
COLORS = [
    "#08519C",
    "#CB181D",
    "#32CD32",
    "#D94801",
    "#54278F",
    "#8C6D31",
    "#007A78",
    "#A62072",
    "#586900",
    "#505050",
]

def cluster_color(cluster: int) -> str:
    if cluster == -1:
        return "#808080"
    return COLORS[(cluster - 1) % len(COLORS)]


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    return series.astype(str).str.strip().str.lower().eq("true")


def read_primary_models(results_root: Path) -> pd.DataFrame:
    summary_path = results_root / "model_selection" / "model_selection_summary.csv"
    summary = pd.read_csv(summary_path)
    required = {
        "second_level_selected",
        "feature_set",
        "cohort",
        "method",
        "aggregation",
        "rank",
        "result_directory",
    }
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"Missing columns in {summary_path}: {sorted(missing)}")

    primary = summary[
        as_bool(summary["second_level_selected"])
        & summary["cohort"].eq("overall")
    ].copy()
    if primary.empty:
        raise FileNotFoundError("No primary overall model found")
    return primary.sort_values(["method", "aggregation", "rank"])


def load_factors(results_root: Path, model: pd.Series):
    result_directory = results_root / str(model["result_directory"])
    factor_path = result_directory / f"rank{int(model['rank'])}_patient.csv"
    frame = pd.read_csv(factor_path)
    components = [column for column in frame.columns if column.startswith("comp")]
    if not components:
        raise ValueError(f"No component columns found in {factor_path}")
    if frame.iloc[:, 0].duplicated().any():
        raise ValueError(f"Duplicate patient IDs in {factor_path}")
    if frame[components].isna().any().any():
        raise ValueError(f"Missing patient factors in {factor_path}")

    patient_ids = frame.iloc[:, 0].to_numpy()
    values = StandardScaler().fit_transform(frame[components].to_numpy(float))
    return patient_ids, components, values


def load_overall_scaler_and_aligned_hospital(
    results_root: Path,
    model: pd.Series,
) -> tuple[np.ndarray, StandardScaler, list[str], dict[str, np.ndarray]]:
    overall_ids, overall_components, overall_values = load_factors(results_root, model)
    overall_directory = results_root / str(model["result_directory"])
    overall_patient_path = overall_directory / f"rank{int(model['rank'])}_patient.csv"
    overall_patient = pd.read_csv(overall_patient_path)
    raw_overall = overall_patient[overall_components].to_numpy(float)
    scaler = StandardScaler().fit(raw_overall)

    selection_path = results_root / "model_selection" / "model_selection.csv"
    selection = pd.read_csv(selection_path)
    selection = selection[
        as_bool(selection["selected"])
        & selection["feature_set"].eq(str(model["feature_set"]))
        & selection["method"].eq(str(model["method"]))
        & selection["aggregation"].eq(str(model["aggregation"]))
    ].copy()

    overall_variable = pd.read_csv(
        overall_directory / f"rank{int(model['rank'])}_variable.csv",
        index_col=0,
    )
    overall_time = pd.read_csv(
        overall_directory / f"rank{int(model['rank'])}_time.csv",
        index_col=0,
    )
    overall_feature = np.vstack([
        overall_variable[column].to_numpy(float) for column in overall_components
    ])
    overall_temporal = np.vstack([
        overall_time[column].to_numpy(float) for column in overall_components
    ])

    aligned_hospitals: dict[str, np.ndarray] = {}
    for cohort in patient_hospital_names(results_root):
        rows = selection[selection["cohort"].eq(cohort)]
        if len(rows) != 1:
            raise ValueError(
                f"Expected one selected model for {cohort}, "
                f"{model['method']}/{model['aggregation']}/{model['feature_set']}; "
                f"found {len(rows)}"
            )
        hospital_row = rows.iloc[0]
        hospital_directory = results_root / str(hospital_row["result_directory"])
        rank = int(hospital_row["rank"])
        hospital_patient = pd.read_csv(hospital_directory / f"rank{rank}_patient.csv")
        hospital_components = [
            column for column in hospital_patient.columns if column.startswith("comp")
        ]
        hospital_variable = pd.read_csv(
            hospital_directory / f"rank{rank}_variable.csv",
            index_col=0,
        )
        hospital_time = pd.read_csv(
            hospital_directory / f"rank{rank}_time.csv",
            index_col=0,
        )
        hospital_feature = np.vstack([
            hospital_variable[column].to_numpy(float) for column in hospital_components
        ])
        hospital_temporal = np.vstack([
            hospital_time[column].to_numpy(float) for column in hospital_components
        ])

        feature_similarity = np.abs(hospital_feature @ overall_feature.T)
        for candidate in range(feature_similarity.shape[0]):
            feature_similarity[candidate] /= (
                np.linalg.norm(hospital_feature[candidate]) *
                np.linalg.norm(overall_feature, axis=1)
            )
        temporal_similarity = np.abs(hospital_temporal @ overall_temporal.T)
        for candidate in range(temporal_similarity.shape[0]):
            temporal_similarity[candidate] /= (
                np.linalg.norm(hospital_temporal[candidate]) *
                np.linalg.norm(overall_temporal, axis=1)
            )
        candidate_indices, reference_indices = linear_sum_assignment(
            -(feature_similarity * temporal_similarity)
        )

        aligned = np.full(
            (len(hospital_patient), len(overall_components)),
            np.nan,
            dtype=float,
        )
        raw_hospital = hospital_patient[hospital_components].to_numpy(float)
        for candidate_component, reference_component in zip(
            candidate_indices, reference_indices
        ):
            feature_cosine = float(
                hospital_feature[candidate_component] @
                overall_feature[reference_component] /
                (
                    np.linalg.norm(hospital_feature[candidate_component]) *
                    np.linalg.norm(overall_feature[reference_component])
                )
            )
            temporal_cosine = float(
                hospital_temporal[candidate_component] @
                overall_temporal[reference_component] /
                (
                    np.linalg.norm(hospital_temporal[candidate_component]) *
                    np.linalg.norm(overall_temporal[reference_component])
                )
            )
            sign = 1.0 if (feature_cosine * temporal_cosine) >= 0 else -1.0
            aligned[:, reference_component] = (
                sign * raw_hospital[:, candidate_component] - scaler.mean_[reference_component]
            ) / scaler.scale_[reference_component]
        if not len(reference_indices) or not np.isfinite(aligned[:, reference_indices]).all():
            raise ValueError(f"Could not align components for {cohort}")
        aligned_hospitals[cohort] = aligned

    return overall_ids, scaler, overall_components, aligned_hospitals


def cluster_sizes(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    metadata: dict[str, object],
) -> pd.DataFrame:
    counts = pd.Series(labels).value_counts().sort_index()
    total = len(labels)
    return pd.DataFrame(
        [
            {
                **metadata,
                "cluster": int(cluster),
                "patient_count": int(count),
                "patient_fraction": float(count / total),
            }
            for cluster, count in counts.items()
            if cluster != -1
        ]
        + [
            {
                **metadata,
                "cluster": -1,
                "patient_count": int(np.sum(labels == -1)),
                "patient_fraction": float(np.mean(labels == -1)),
            }
        ]
        if np.any(labels == -1)
        else [
            {
                **metadata,
                "cluster": int(cluster),
                "patient_count": int(count),
                "patient_fraction": float(count / total),
            }
            for cluster, count in counts.items()
        ]
    )


def profile_rows(
    values: np.ndarray,
    components: list[str],
    labels: np.ndarray,
    metadata: dict[str, object],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cluster in sorted(set(labels.tolist())):
        if cluster == -1:
            continue
        mean = values[labels == cluster].mean(axis=0)
        for component, score in zip(components, mean):
            rows.append(
                {
                    **metadata,
                    "cluster": int(cluster),
                    "component": component,
                    "mean_standardized_score": float(score),
                }
            )
    return pd.DataFrame(rows)


def write_labels(
    patient_ids: np.ndarray,
    labels: np.ndarray,
    metadata: dict[str, object],
    path: Path,
) -> None:
    frame = pd.DataFrame(
        [
            {
                "patientunitstayid": patient_id,
                "cluster": int(cluster),
                **metadata,
            }
            for patient_id, cluster in zip(patient_ids, labels)
        ]
    )
    frame.to_csv(path, index=False)


def plot_pca(
    values: np.ndarray,
    labels: np.ndarray,
    title: str,
    path: Path,
) -> None:
    pca = PCA(n_components=2, random_state=42)
    projection = pca.fit_transform(values)
    explained = pca.explained_variance_ratio_
    total_explained = explained.sum()

    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    unique = sorted(set(labels.tolist()))
    for cluster in unique:
        mask = labels == cluster
        label = "Noise" if cluster == -1 else f"Cluster {cluster}"
        color = cluster_color(cluster)
        axis.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=SCATTER_SIZE,
            alpha=SCATTER_ALPHA,
            label=label,
            color=color,
        )
    axis.set(
        xlabel=f"PCA 1 ({explained[0]:.1%})",
        ylabel=f"PCA 2 ({explained[1]:.1%})",
        title=f"{title}\n(First 2 PCs explain {total_explained:.1%} of variance)",
    )
    axis.grid(alpha=0.2)
    axis.legend(markerscale=2, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    plot_pca_density(
        projection,
        labels,
        explained,
        title,
        path.with_name("pca_density.png"),
    )

    if min(values.shape) >= 3:
        plot_pca_3d_panels(
            [("", values, labels)], cluster_color, title,
            path.with_name("pca_embedding_3d.png"), path.with_name("pca_density_3d.png"),
        )


def clip_density_triangle(
    polygon: list[tuple[float, float, float]],
    level: float,
    *,
    above: bool,
) -> list[tuple[float, float, float]]:
    clipped = []
    for start, end in zip(polygon, polygon[1:] + polygon[:1]):
        start_inside = start[2] >= level if above else start[2] <= level
        end_inside = end[2] >= level if above else end[2] <= level
        if start_inside:
            clipped.append(start)
        if start_inside != end_inside:
            fraction = (level - start[2]) / (end[2] - start[2])
            clipped.append((
                start[0] + fraction * (end[0] - start[0]),
                start[1] + fraction * (end[1] - start[1]),
                level,
            ))
    return clipped


def plot_pca_density(
    projection: np.ndarray,
    labels: np.ndarray,
    explained: np.ndarray,
    title: str,
    path: Path,
    *,
    sigma: float = DENSITY_SIGMA,
) -> None:
    clusters = np.unique(labels)
    grid_size = DENSITY_GRID_SIZE
    truncate = DENSITY_TRUNCATE
    n_levels = 24
    inner_log_scale = 3.506
    outer_log_scale = 9.107
    gamma = 1.2
    max_alpha = 0.95

    lower = projection.min(axis=0)
    upper = projection.max(axis=0)
    span = np.maximum(upper - lower, 1e-6)
    xlim = (lower[0] - DENSITY_PAD * span[0], upper[0] + DENSITY_PAD * span[0])
    ylim = (lower[1] - DENSITY_PAD * span[1], upper[1] + DENSITY_PAD * span[1])
    x_edges = np.linspace(*xlim, grid_size + 1)
    y_edges = np.linspace(*ylim, grid_size + 1)

    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2

    densities = []
    for cluster in clusters:
        points = projection[labels == cluster]
        counts, _, _ = np.histogram2d(
            points[:, 0], points[:, 1], bins=(x_edges, y_edges),
        )
        densities.append(
            gaussian_filter(counts, sigma=sigma, truncate=truncate, mode="reflect")
        )

    cluster_densities = np.stack(densities, axis=0)
    total_density = cluster_densities.sum(axis=0)
    assert np.isclose(total_density.sum(), len(projection))

    strength = np.log1p(outer_log_scale * np.log1p(inner_log_scale * total_density))
    alpha = np.zeros_like(strength)
    if strength.max() > 0:
        alpha = max_alpha * (strength / strength.max()) ** gamma

    levels = np.linspace(0, max_alpha, n_levels + 1)
    palette = [to_rgb(cluster_color(cluster)) for cluster in clusters]
    polygons = []
    facecolors = []
    # Split each cell along the same diagonal used by the HTML renderer.
    for dx, dy in (((0, 1, 1), (0, 0, 1)), ((0, 1, 0), (0, 1, 1))):
        corner_alpha = np.stack([
            alpha[x:x + grid_size - 1, y:y + grid_size - 1]
            for x, y in zip(dx, dy)
        ])
        corner_density = sum(
            cluster_densities[:, x:x + grid_size - 1, y:y + grid_size - 1]
            for x, y in zip(dx, dy)
        )
        dominant = corner_density.argmax(axis=0)
        for i, j in np.argwhere(corner_alpha.max(axis=0) > 0):
            values = corner_alpha[:, i, j]
            first = np.searchsorted(levels, values.min(), side="right") - 1
            last = min(n_levels - 1, np.searchsorted(levels, values.max(), side="right") - 1)
            triangle = [
                (x_centers[i + x], y_centers[j + y], value)
                for x, y, value in zip(dx, dy, values)
            ]
            color = palette[dominant[i, j]]
            for band in range(first, last + 1):
                low, high = levels[band:band + 2]
                polygon = clip_density_triangle(triangle, low, above=True)
                polygon = clip_density_triangle(polygon, high, above=False)
                if len(polygon) >= 3:
                    polygons.append([(x, y) for x, y, _ in polygon])
                    facecolors.append((*color, (low + high) / 2))

    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    axis.add_collection(PolyCollection(
        polygons,
        facecolors=facecolors,
        edgecolors="none",
        antialiaseds=False,
        zorder=2,
    ))

    handles = [
        Patch(
            facecolor=cluster_color(cluster),
            edgecolor="none",
            label="Noise" if cluster == -1 else f"Cluster {cluster}",
        )
        for cluster in clusters
    ]
    axis.set(
        xlabel=f"PCA 1 ({explained[0]:.1%})",
        ylabel=f"PCA 2 ({explained[1]:.1%})",
        xlim=xlim,
        ylim=ylim,
        title=f"{title}\n(First 2 PCs explain {explained.sum():.1%} of variance)",
    )
    axis.legend(handles=handles, loc="upper right", fontsize=8)
    axis.set_axisbelow(True)
    axis.grid(alpha=0.15)
    figure.savefig(path, dpi=300, facecolor="white")
    plt.close(figure)


def plot_sizes(sizes: pd.DataFrame, title: str, path: Path) -> None:
    plot = sizes[sizes["cluster"] != -1].copy()
    plot = plot.sort_values("cluster")
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.bar(
        [str(cluster) for cluster in plot["cluster"]],
        plot["patient_fraction"] * 100,
        color=[cluster_color(int(cluster)) for cluster in plot["cluster"]],
    )
    axis.set(ylabel="Patients (%)", xlabel="Cluster", title=title)
    axis.set_ylim(0, max(100, plot["patient_fraction"].max() * 115))
    axis.grid(axis="y", alpha=0.2)
    for index, row in enumerate(plot.itertuples()):
        axis.text(
            index,
            row.patient_fraction * 100,
            f'{row.patient_count:,}\n({row.patient_fraction:.1%})',
            ha="center",
            va="bottom",
            fontsize=8,
        )
    if (sizes["cluster"] == -1).any():
        noise_fraction = float(sizes.loc[sizes["cluster"].eq(-1), "patient_fraction"].iloc[0])
        axis.text(
            0.99,
            0.98,
            f"Noise: {noise_fraction:.1%}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.8},
        )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_profile(profiles: pd.DataFrame, title: str, path: Path) -> None:
    pivot = profiles.pivot(
        index="cluster",
        columns="component",
        values="mean_standardized_score",
    )
    components = list(pivot.columns)
    figure, axis = plt.subplots(
        figsize=(max(8, len(components) * 0.45), max(4, len(pivot) * 0.65)),
        constrained_layout=True,
    )
    image = axis.imshow(
        pivot.to_numpy(float),
        aspect="auto",
        cmap=profile_heatmap(2),
        vmin=-2,
        vmax=2,
    )
    axis.set_xticks(range(len(components)))
    axis.set_xticklabels(components, rotation=90)
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels([f"Cluster {cluster}" for cluster in pivot.index])
    axis.set(title=title)
    figure.colorbar(image, ax=axis, label="Mean standardized factor score")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def pairwise_stability(solutions: dict[int, np.ndarray]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for left_seed, right_seed in combinations(sorted(solutions), 2):
        left = solutions[left_seed]
        right = solutions[right_seed]
        rows.append(
            {
                "seed_a": left_seed,
                "seed_b": right_seed,
                "adjusted_rand_index": float(adjusted_rand_score(left, right)),
                "adjusted_mutual_info": float(adjusted_mutual_info_score(left, right)),
            }
        )
    return pd.DataFrame(rows)


def plot_stability(pairwise: pd.DataFrame, title: str, path: Path) -> None:
    if pairwise.empty:
        return
    seeds = sorted(set(pairwise["seed_a"]) | set(pairwise["seed_b"]))
    ari = pd.DataFrame(np.eye(len(seeds)), index=seeds, columns=seeds)
    ami = pd.DataFrame(np.eye(len(seeds)), index=seeds, columns=seeds)
    for _, row in pairwise.iterrows():
        ari.loc[row["seed_a"], row["seed_b"]] = ari.loc[row["seed_b"], row["seed_a"]] = row["adjusted_rand_index"]
        ami.loc[row["seed_a"], row["seed_b"]] = ami.loc[row["seed_b"], row["seed_a"]] = row["adjusted_mutual_info"]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, matrix, metric in ((axes[0], ari, "ARI"), (axes[1], ami, "AMI")):
        image = axis.imshow(matrix.to_numpy(float), vmin=-1, vmax=1, cmap=SIGNED_HEATMAP)
        axis.set_xticks(range(len(seeds)))
        axis.set_yticks(range(len(seeds)))
        axis.set_xticklabels(seeds)
        axis.set_yticklabels(seeds)
        axis.set_xlabel("Seed")
        axis.set_ylabel("Seed")
        axis.set_title(f"{metric}; min={matrix.values[np.triu_indices(len(seeds), 1)].min():.3f}")
        figure.colorbar(image, ax=axis)
    figure.suptitle(title)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def nearest_centroid_labels(
    values: np.ndarray,
    centroids: np.ndarray,
    cluster_ids: list[int],
) -> np.ndarray:
    if len(centroids) == 0:
        return np.full(len(values), -1, dtype=int)
    # Hospitals with a lower selected rank can be compared on matched components.
    matched = np.isfinite(values).all(axis=0)
    if not matched.any():
        raise ValueError("No matched components for nearest-centroid assignment")
    distances = ((values[:, None, matched] - centroids[None, :, matched]) ** 2).sum(axis=2)
    return np.asarray(cluster_ids, dtype=int)[distances.argmin(axis=1)]


def plot_hospital_cluster_proportion(
    proportion_table: pd.DataFrame,
    title: str,
    path: Path,
) -> None:
    cohorts = proportion_table["cohort"].drop_duplicates().tolist()
    pivot = (
        proportion_table.pivot(
            index="cohort",
            columns="cluster",
            values="patient_fraction",
        )
        .fillna(0.0)
        .reindex(cohorts)
    )
    clusters = sorted(int(cluster) for cluster in pivot.columns)
    pivot = pivot.reindex(columns=clusters)
    figure, axis = plt.subplots(figsize=(max(12, 0.45 * len(cohorts)), 6), constrained_layout=True)
    bottom = np.zeros(len(pivot))
    for cluster in clusters:
        values = pivot[cluster].to_numpy(float)
        axis.bar(
            range(len(pivot)),
            values,
            bottom=bottom,
            color=cluster_color(cluster),
        )
        bottom += values
    axis.set_xticks(range(len(pivot)))
    axis.set_xticklabels(
        [cohort.replace("_", " ").title() for cohort in cohorts],
        rotation=45,
        ha="right",
    )
    axis.set_ylabel("Patient fraction")
    axis.set_ylim(0, 1)
    axis.set_title(title, fontsize=19, fontweight="semibold", pad=12)
    handles = [
        Patch(
            facecolor=cluster_color(cluster),
            label="Noise" if cluster == -1 else f"Cluster {cluster}",
        )
        for cluster in clusters
    ]
    ncols = max(1, min(3, len(handles)))
    nrows = (len(handles) + ncols - 1) // ncols
    legend_handles = [
        handles[row * ncols + column]
        for column in range(ncols)
        for row in range(nrows)
        if row * ncols + column < len(handles)
    ]
    axis.legend(handles=legend_handles, title="Cluster", ncol=ncols)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_hospital_cosine_heatmap(
    proportion_table: pd.DataFrame,
    title: str,
    path: Path,
) -> None:
    cohorts = proportion_table.loc[proportion_table["cohort"] != "overall", "cohort"].drop_duplicates().tolist()
    clusters = sorted(proportion_table["cluster"].unique())
    matrix = np.vstack([
        [
            float(
                proportion_table[
                    (proportion_table["cohort"] == cohort)
                    & (proportion_table["cluster"] == cluster)
                ]["patient_fraction"].iloc[0]
            )
            if not proportion_table[
                (proportion_table["cohort"] == cohort)
                & (proportion_table["cluster"] == cluster)
            ].empty
            else 0.0
            for cluster in clusters
        ]
        for cohort in cohorts
    ])
    denominator = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(denominator, 1e-12)
    similarity = normalized @ normalized.T
    figure, axis = plt.subplots(figsize=(max(9, len(cohorts) * 0.37), max(8, len(cohorts) * 0.31)), constrained_layout=True)
    image = axis.imshow(similarity, vmin=0, vmax=1, cmap=NONNEGATIVE_HEATMAP)
    labels = [cohort.replace("_", " ").title() for cohort in cohorts]
    axis.set_xticks(range(len(cohorts)))
    axis.set_yticks(range(len(cohorts)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Cosine similarity")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def model_label(model: pd.Series) -> str:
    return (
        f"{str(model['method']).lower()}_{str(model['aggregation']).lower()}_"
        f"rank{int(model['rank'])}"
    )


def run_hospital_comparison(
    model: pd.Series,
    overall_values: np.ndarray,
    overall_labels: np.ndarray,
    aligned_hospitals: dict[str, np.ndarray],
    output: Path,
    title: str,
) -> pd.DataFrame:
    clusters = sorted(set(overall_labels.tolist()) - {-1})
    centroids = (
        np.vstack([
            overall_values[overall_labels == cluster].mean(axis=0)
            for cluster in clusters
        ])
        if clusters
        else np.empty((0, overall_values.shape[1]))
    )
    rows: list[dict[str, object]] = []

    cohort_labels: dict[str, np.ndarray] = {"overall": overall_labels}
    cohort_labels.update({
        cohort: nearest_centroid_labels(values, centroids, clusters)
        for cohort, values in aligned_hospitals.items()
    })

    for cohort, labels in cohort_labels.items():
        counts = pd.Series(labels).value_counts()
        for cluster, count in counts.items():
            if int(cluster) == -1:
                continue
            rows.append(
                {
                    "cohort": cohort,
                    "cluster": int(cluster),
                    "patient_count": int(count),
                    "patient_fraction": float(count / len(labels)),
                }
            )
        if np.any(labels == -1):
            rows.append(
                {
                    "cohort": cohort,
                    "cluster": -1,
                    "patient_count": int(np.sum(labels == -1)),
                    "patient_fraction": float(np.mean(labels == -1)),
                }
            )

    proportion_table = pd.DataFrame(rows)
    proportion_table.to_csv(output / "hospital_cluster_proportions.csv", index=False)
    plot_hospital_cluster_proportion(
        proportion_table,
        f"{title}: overall and hospital cluster proportions",
        output / "hospital_cluster_proportion.png",
    )
    plot_hospital_cosine_heatmap(
        proportion_table,
        f"{title}: hospital cluster-profile cosine similarity",
        output / "hospital_cosine_similarity_heatmap.png",
    )
    return proportion_table


def plot_hierarchical_cut(
    tree: np.ndarray,
    labels: np.ndarray,
    height: float,
    title: str,
    path: Path,
) -> None:
    palette = ("#1f77b4", "#ff7f0e", "#32CD32", "#d62728", "#9467bd", "#bc9b00")
    left_to_right = dict.fromkeys(labels[leaves_list(tree)])
    colors = {
        cluster: palette[index % len(palette)]
        for index, cluster in enumerate(left_to_right)
    }
    node_clusters = labels.tolist()
    for left, right in tree[:, :2].astype(int):
        left_cluster, right_cluster = node_clusters[left], node_clusters[right]
        node_clusters.append(left_cluster if left_cluster == right_cluster else 0)

    fig, ax = plt.subplots(figsize=(13, 6))
    dendrogram(
        tree,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        link_color_func=lambda node: (
            colors.get(node_clusters[node], "#222222")
        ),
        ax=ax,
    )
    ax.axhline(height, color="#cb181d", linestyle="--", label=f"Cut height = {height:.4g}")
    ax.set(
        title=title,
        xlabel="Leaf ID or number of ICU stays in a collapsed branch",
        ylabel="Linkage distance",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


CANDIDATE_COLORS = ("#d7191c", "#14785d")


def mark_ranked_candidates(axis, counts, scores, ranks):
    handles = []
    for rank, (color, label) in enumerate(zip(CANDIDATE_COLORS, ("First candidate", "Second candidate")), 1):
        chosen = ranks.eq(rank).fillna(False)
        if chosen.any():
            x, y = counts[chosen], scores[chosen]
            axis.scatter(
                x, y, marker="*", s=285, facecolors="white",
                edgecolors="white", linewidths=2, zorder=3,
            )
            handles.append(axis.scatter(
                x, y, marker="*", s=240, color=color,
                edgecolors="#202020", linewidths=0.9, zorder=4,
                label=label,
            ))
    return handles


def rank_ward_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Keep the two largest Ward merge gaps, breaking ties with smaller k."""
    ranked = candidates.sort_values(
        ["merge_height_gap", "cluster_count"], ascending=[False, True]
    ).reset_index(drop=True)
    ranked["small_cluster_warning"] = ranked["smallest_cluster_fraction"] < 0.01
    ranked["candidate_rank"] = ranked.index + 1
    ranked["selected"] = ranked["candidate_rank"] <= 2
    return ranked


def plot_hierarchical_metrics(root: Path, title: str) -> None:
    metrics = (
        ("silhouette", "Silhouette ↑"),
        ("calinski_harabasz", "Calinski–Harabasz ↑"),
        ("davies_bouldin", "Davies–Bouldin ↓"),
        ("smallest_cluster_fraction", "Smallest cluster (%)"),
        ("merge_height_gap", "Merge-height gap"),
    )
    candidates = pd.read_csv(root / "ward" / "cut_candidates.csv").set_index("cluster_count")
    ranks = candidates["candidate_rank"].where(as_bool(candidates["selected"]))
    counts = range(2, 11)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    figure.suptitle(title)
    for axis, (column, label) in zip(axes.flat, metrics):
        scores = candidates[column].reindex(counts)
        if column == "smallest_cluster_fraction":
            scores *= 100
            axis.axhline(1, color="#777777", linestyle="--", label="1% warning")
            axis.legend(frameon=False)
        axis.plot(counts, scores, marker="o", color=LINE_BLUE)
        mark_ranked_candidates(axis, candidates.index, scores.reindex(candidates.index), ranks)
        axis.set(title=label, xlabel="k", xticks=list(counts), xlim=(1.75, 10.25))
        axis.grid(alpha=0.2)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center", title="Ward candidates", frameon=False)
    figure.savefig(root / "cut_metrics_comparison.png", dpi=180)
    plt.close(figure)


def run_hierarchical(
    patient_ids: np.ndarray,
    components: list[str],
    values: np.ndarray,
    model: pd.Series,
    root: Path,
    aligned_hospitals: dict[str, np.ndarray] | None,
) -> None:
    condensed_distances = pdist(values, metric="euclidean")
    method = "ward"
    tree = linkage(condensed_distances, method=method)
    distances = squareform(condensed_distances)
    del condensed_distances
    solutions = []

    output = root / method
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "node_id": np.arange(len(values), 2 * len(values) - 1),
        "left_child_id": tree[:, 0].astype(int),
        "right_child_id": tree[:, 1].astype(int),
        "merge_height": tree[:, 2],
        "patient_count": tree[:, 3].astype(int),
    }).to_csv(output / "linkage.csv", index=False)
    pd.DataFrame({
        "leaf_id": np.arange(len(values)),
        "patientunitstayid": patient_ids,
    }).to_csv(output / "leaf_index.csv", index=False)

    candidates = []
    labels_by_k = {}
    heights = np.unique(tree[-10:, 2])
    for lower, upper in zip(heights[:-1], heights[1:]):
        height = lower + (upper - lower) / 2
        if height >= upper:
            height = lower
        labels = fcluster(tree, t=height, criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        k = len(counts)
        if not 2 <= k <= 10:
            continue

        min_fraction = counts.min() / len(values)
        labels_by_k[k] = labels
        candidates.append({
            "linkage": method,
            "cluster_count": k,
            "cut_height": height,
            "lower_merge_height": lower,
            "upper_merge_height": upper,
            "merge_height_gap": upper - lower,
            "silhouette": silhouette_score(distances, labels, metric="precomputed"),
            "calinski_harabasz": calinski_harabasz_score(values, labels),
            "davies_bouldin": davies_bouldin_score(values, labels),
            "smallest_cluster_fraction": min_fraction,
            "meets_minimum_size": min_fraction >= 0.01,
        })

    if len(candidates) < 2:
        raise ValueError(f"{model_label(model)} {method}: fewer than two distinct cuts yield 2–10 clusters")

    ranked = rank_ward_candidates(pd.DataFrame(candidates))
    ranked.to_csv(output / "cut_candidates.csv", index=False)

    for candidate in ranked.loc[ranked["selected"]].to_dict("records"):
        k = candidate["cluster_count"]
        height = candidate["cut_height"]
        labels = labels_by_k[k]
        solutions.append((candidate, labels))
        destination = output / f"k{k}"
        destination.mkdir(exist_ok=True)
        metadata = {
            "method": "hierarchical",
            "linkage": method,
            "model": str(model["method"]),
            "aggregation": str(model["aggregation"]),
            "rank": int(model["rank"]),
            "cluster_count": k,
            "cut_height": height,
        }

        title = f"{model_label(model)}: {method}, k={k}"
        plot_hierarchical_cut(
            tree, labels, height, f"{title} (candidate {candidate['candidate_rank']})",
            destination / "dendrogram.png",
        )
        pd.DataFrame([{**metadata, **candidate}]).to_csv(destination / "metrics.csv", index=False)
        write_labels(patient_ids, labels, metadata, destination / "cluster_labels.csv")
        sizes = cluster_sizes(patient_ids, labels, metadata)
        sizes.to_csv(destination / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(destination / "cluster_profiles.csv", index=False)
        plot_sizes(sizes, title, destination / "cluster_sizes.png")
        plot_profile(profiles, title, destination / "cluster_profile_heatmap.png")
        plot_pca(values, labels, title, destination / "pca_embedding.png")
        if aligned_hospitals is not None:
            run_hospital_comparison(model, values, labels, aligned_hospitals, destination, title)

    agreement = []
    for (left, left_labels), (right, right_labels) in combinations(solutions, 2):
        agreement.append({
            **{f"{key}_a": left[key] for key in ("linkage", "cluster_count", "cut_height")},
            **{f"{key}_b": right[key] for key in ("linkage", "cluster_count", "cut_height")},
            "adjusted_rand_index": adjusted_rand_score(left_labels, right_labels),
        })
    pd.DataFrame(agreement).to_csv(root / "solution_agreement.csv", index=False)
    plot_hierarchical_metrics(root, f"{model_label(model)}: hierarchical cut metrics")


def save_kmeans_candidates(scores: pd.DataFrame, output: Path) -> list[int]:
    """Rank eligible K-means solutions lexicographically and retain up to two."""
    candidates = scores.loc[scores.k.between(2, 10)].sort_values(
        [
            "pairwise_ari_median", "smallest_cluster_fraction", "explained_variance_pct",
            "silhouette", "calinski_harabasz", "davies_bouldin", "k",
        ],
        ascending=[False, False, False, False, False, True, True],
    ).head(2)
    ranks = {k: rank for rank, k in enumerate(candidates.k, start=1)}
    scores = scores.assign(
        small_cluster_warning=scores.smallest_cluster_fraction.lt(0.01),
        candidate_rank=scores.k.map(ranks).astype("Int64"),
        selected=scores.k.isin(ranks),
    )
    scores.to_csv(output / "cut_metrics_comparison.csv", index=False)
    plot_kmeans_cut_metrics(scores, output)
    return list(ranks)


def prune_kmeans_outputs(output: Path, selected: list[int]) -> None:
    for folder in output.glob("k*"):
        if folder.is_dir() and folder.name[1:].isdigit() and int(folder.name[1:]) not in selected:
            rmtree(folder)


def plot_kmeans_cut_metrics(scores: pd.DataFrame, output: Path) -> None:
    metrics = (
        ("pairwise_ari_median", "Median seed-pair ARI ↑"),
        ("smallest_cluster_fraction", "Smallest cluster (%) ↑"),
        ("explained_variance_pct", "Variance explained (%) ↑"),
        ("silhouette", "Silhouette ↑"),
        ("calinski_harabasz", "Calinski–Harabasz ↑"),
        ("davies_bouldin", "Davies–Bouldin ↓"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    figure.suptitle(f"{output.name}: K-means cut metrics")
    ranks = scores["candidate_rank"].where(as_bool(scores["selected"]))
    for axis, (column, label) in zip(axes.flat, metrics):
        values = scores[column]
        if column == "smallest_cluster_fraction":
            values = 100 * values
            axis.axhline(1, color="#777777", linestyle="--", label="1% warning")
            axis.legend(frameon=False)
        axis.plot(scores.k, values, marker="o", color=LINE_BLUE)
        mark_ranked_candidates(axis, scores.k, values, ranks)
        axis.set(title=label, xlabel="k", xticks=scores.k.tolist())
        axis.grid(alpha=0.2)
    axes.flat[0].legend(frameon=False)
    figure.savefig(output / "cut_metrics_comparison.png", dpi=180)
    plt.close(figure)


def save_kmeans_comparison(
    values: np.ndarray,
    model_output: Path,
    labels_by_k: dict[int, np.ndarray],
    median_ari_by_k: dict[int, float],
) -> list[int]:
    total_sum_of_squares = float(np.square(values - values.mean(axis=0)).sum())
    if total_sum_of_squares == 0:
        raise ValueError("Cannot compute K-means explained variance for constant factors")
    rows = []
    cut_rows = []
    for k, labels in sorted(labels_by_k.items()):
        inertia = 0.0
        for cluster in np.unique(labels):
            members = values[labels == cluster]
            inertia += float(np.square(members - members.mean(axis=0)).sum())
        rows.append({
            "k": k,
            "inertia": inertia,
            "explained_variance_pct": 100 * (1 - inertia / total_sum_of_squares),
        })

        # Compute the exact silhouette in chunks to bound distance-matrix memory.
        with config_context(working_memory=128):
            silhouette = silhouette_score(values, labels)
        smallest_fraction = np.unique(labels, return_counts=True)[1].min() / len(labels)
        cut_rows.append({
            "k": k,
            "pairwise_ari_median": median_ari_by_k[k],
            "silhouette": silhouette,
            "calinski_harabasz": calinski_harabasz_score(values, labels),
            "davies_bouldin": davies_bouldin_score(values, labels),
            "smallest_cluster_fraction": smallest_fraction,
            "meets_minimum_size": smallest_fraction >= 0.01,
            "explained_variance_pct": rows[-1]["explained_variance_pct"],
        })

    selected = save_kmeans_candidates(pd.DataFrame(cut_rows), model_output)

    scores = pd.DataFrame(rows)
    scores.to_csv(model_output / "kmeans_fit.csv", index=False)
    (model_output / "fit_vs_k.png").unlink(missing_ok=True)
    return selected


def run_kmeans(
    patient_ids: np.ndarray,
    components: list[str],
    values: np.ndarray,
    model: pd.Series,
    model_output: Path,
    cluster_counts: list[int],
    seeds: list[int],
    aligned_hospitals: dict[str, np.ndarray] | None,
) -> pd.DataFrame:
    metrics_rows: list[dict[str, object]] = []

    model_output.mkdir(parents=True, exist_ok=True)
    shared_metadata = {
        "method": "kmeans",
        "aggregation": str(model["aggregation"]),
        "model": str(model["method"]),
        "rank": int(model["rank"]),
    }
    labels_by_k = {}
    pairwise_by_k = {}
    for cluster_count in sorted(set(cluster_counts)):
        seed_solutions = {
            seed: KMeans(n_clusters=cluster_count, n_init=20, random_state=seed)
            .fit_predict(values) + 1
            for seed in seeds
        }
        labels_by_k[cluster_count] = seed_solutions[seeds[0]]

        pairwise = pairwise_stability(seed_solutions)
        pairwise_by_k[cluster_count] = pairwise
        metrics_rows.append(
            {
                **shared_metadata,
                "cluster_count": cluster_count,
                "seed_count": len(seed_solutions),
                "pairwise_ari_min": (
                    float(pairwise["adjusted_rand_index"].min())
                    if not pairwise.empty
                    else np.nan
                ),
                "pairwise_ari_median": (
                    float(pairwise["adjusted_rand_index"].median())
                    if not pairwise.empty
                    else np.nan
                ),
                "pairwise_ami_min": (
                    float(pairwise["adjusted_mutual_info"].min())
                    if not pairwise.empty
                    else np.nan
                ),
                "pairwise_ami_median": (
                    float(pairwise["adjusted_mutual_info"].median())
                    if not pairwise.empty
                    else np.nan
                ),
            }
        )

    median_ari_by_k = {row["cluster_count"]: row["pairwise_ari_median"] for row in metrics_rows}
    selected = save_kmeans_comparison(values, model_output, labels_by_k, median_ari_by_k)
    for cluster_count in selected:
        output = model_output / f"k{cluster_count}"
        output.mkdir(exist_ok=True)
        labels = labels_by_k[cluster_count]
        metadata = {**shared_metadata, "cluster_count": cluster_count}
        write_labels(
            patient_ids,
            labels,
            metadata,
            output / "cluster_labels.csv",
        )

        sizes = cluster_sizes(patient_ids, labels, metadata)
        sizes.to_csv(output / "cluster_sizes.csv", index=False)
        profiles = profile_rows(values, components, labels, metadata)
        profiles.to_csv(output / "cluster_profiles.csv", index=False)

        title = (
            f"{model_label(model)}: kmeans, k={cluster_count}"
        )
        plot_pca(values, labels, title, output / "pca_embedding.png")
        plot_sizes(sizes, title, output / "cluster_sizes.png")
        plot_profile(profiles, title, output / "cluster_profile_heatmap.png")
        if aligned_hospitals is not None:
            run_hospital_comparison(
                model,
                values,
                labels,
                aligned_hospitals,
                output,
                title,
            )

        pairwise = pairwise_by_k[cluster_count]
        pairwise.to_csv(output / "seed_pairwise_metrics.csv", index=False)
        plot_stability(
            pairwise,
            f"{title}: seed stability",
            output / "seed_stability_heatmap.png",
        )
    prune_kmeans_outputs(model_output, selected)
    return pd.DataFrame(metrics_rows)


def plot_cross_method_agreement(
    scores: pd.DataFrame, model_name: str, path: Path,
) -> None:
    figure, axes = plt.subplots(ncols=2, figsize=(11, 3.8), layout="constrained")
    # A shared scale keeps both metrics and the two models comparable.
    for axis, (column, title) in zip(axes, (
        ("adjusted_rand_index", "Adjusted Rand index (ARI)"),
        ("adjusted_mutual_info", "Adjusted mutual information (AMI)"),
    )):
        matrix = scores.pivot(index="ward_k", columns="kmeans_k", values=column)
        image = axis.imshow(matrix, cmap=SIGNED_HEATMAP, vmin=-1, vmax=1, aspect="auto")
        axis.set(
            title=title,
            xlabel="K-means k",
            ylabel="Ward k",
            xticks=range(len(matrix.columns)),
            xticklabels=matrix.columns,
            yticks=range(len(matrix.index)),
            yticklabels=matrix.index,
        )
        for (row, col), value in np.ndenumerate(matrix.to_numpy()):
            axis.text(col, row, f"{value:.2f}", ha="center", va="center",
                      fontsize=8, color="white" if abs(value) >= 0.65 else "#202020")
    figure.suptitle(f"{model_name}: K-means vs. selected Ward cuts")
    figure.colorbar(image, ax=axes, shrink=0.85)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def compare_selected_methods(
    algorithm_root: Path, model_name: str, cluster_counts: list[int] | None = None,
) -> list[dict[str, object]]:
    folder = algorithm_root / "hierarchical" / model_name / "ward"
    kmeans = algorithm_root / "kmeans" / model_name
    candidates = pd.read_csv(folder / "cut_candidates.csv")
    ward_counts = candidates.loc[as_bool(candidates["selected"]), "cluster_count"]
    if cluster_counts is None:
        cluster_counts = [
            int(path.parent.name[1:])
            for path in kmeans.glob("k*/cluster_labels.csv")
            if path.parent.name[1:].isdigit()
        ]

    rows = []
    same_k = []
    for kmeans_k in sorted(set(cluster_counts)):
        reference = kmeans / f"k{kmeans_k}" / "cluster_labels.csv"
        left = pd.read_csv(reference).set_index("patientunitstayid")["cluster"]
        for ward_k in ward_counts:
            right = pd.read_csv(
                folder / f"k{ward_k}" / "cluster_labels.csv"
            ).set_index("patientunitstayid")["cluster"]
            if not left.index.is_unique or not right.index.is_unique or (
                len(left) != len(right) or not left.index.isin(right.index).all()
            ):
                raise ValueError(
                    f"Mismatched ICU stays for {model_name}, K-means k={kmeans_k}, Ward k={ward_k}"
                )
            right = right.reindex(left.index)
            metrics = {
                "adjusted_rand_index": adjusted_rand_score(left, right),
                "adjusted_mutual_info": adjusted_mutual_info_score(left, right),
            }
            rows.append({"kmeans_k": kmeans_k, "ward_k": ward_k, **metrics})
            if kmeans_k == ward_k:
                same_k.append({
                    "model": model_name,
                    "cluster_count": ward_k,
                    "method_a": "kmeans",
                    "method_b": "hierarchical",
                    "linkage": "ward",
                    **metrics,
                })

    if rows:
        scores = pd.DataFrame(rows)
        scores.to_csv(kmeans / "cross_method_agreement.csv", index=False, float_format="%.6f")
        plot_cross_method_agreement(scores, model_name, kmeans / "cross_method_agreement.png")
    candidate_order = {k: index for index, k in enumerate(ward_counts)}
    return sorted(same_k, key=lambda row: candidate_order[row["cluster_count"]])


def parse_int_list(text: str) -> list[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--cluster-counts", default="2,3,4,5,6,7,8,9,10")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument(
        "--only-hierarchical", action="store_true",
        help="Run only Ward hierarchical clustering.",
    )
    args = parser.parse_args()

    primary = read_primary_models(args.results_root)
    cluster_counts = parse_int_list(args.cluster_counts)
    seeds = parse_int_list(args.seeds)
    algorithms = args.output_root / "Algorithm_based"
    for category in ("Model_based", "Algorithm_based", "Functional"):
        (args.output_root / category).mkdir(parents=True, exist_ok=True)

    all_metrics = []
    for _, model in primary.iterrows():
        name = model_label(model)
        patient_ids, components, values = load_factors(args.results_root, model)
        _, _, _, aligned_hospitals = load_overall_scaler_and_aligned_hospital(
            args.results_root, model,
        )
        run_hierarchical(
            patient_ids, components, values, model,
            algorithms / "hierarchical" / name, aligned_hospitals,
        )
        if not args.only_hierarchical:
            all_metrics.append(run_kmeans(
                patient_ids, components, values, model,
                algorithms / "kmeans" / name, cluster_counts, seeds, aligned_hospitals,
            ))

    if all_metrics:
        pd.concat(all_metrics, ignore_index=True).to_csv(
            algorithms / "kmeans" / "fixed_k_seed_stability.csv",
            index=False, float_format="%.6f",
        )


if __name__ == "__main__":
    main()
