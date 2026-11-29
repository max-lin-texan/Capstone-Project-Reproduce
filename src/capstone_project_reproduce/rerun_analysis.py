"""Rebuild the archived analysis families after all decomposition tasks finish."""

import argparse
from itertools import product
from pathlib import Path
import subprocess
import sys

import pandas as pd

from . import cpd, nncpd
from .clustering2 import model_label, read_primary_models
from .hospitals import patient_hospital_names
from .patient_clustering import load_patient_factors, plot_cluster_sizes
from .pca_3d import plot_pca_3d_panels

from sklearn.preprocessing import StandardScaler


RESULTS = cpd.RESULTS_ROOT


def run(module, *args):
    print(f"Running {module}", flush=True)
    subprocess.run(
        [sys.executable, "-m", f"capstone_project_reproduce.{module}", *map(str, args)],
        check=True,
    )


def verify_sweeps() -> None:
    hospitals = patient_hospital_names(RESULTS)
    if len(hospitals) != 34 or len(set(hospitals)) != 34:
        raise ValueError("Expected the approved 34 hospitals")
    for new, how in product((False, True), ("mean", "median", "last")):
        source = cpd.prepare_imputed(how, new=new)
        for module, directory in ((cpd, cpd.cpd_results_dir), (nncpd, nncpd.nncpd_results_dir)):
            for hospital in (None, *hospitals):
                path = directory(how, new, hospital)
                provenance = cpd.decomposition_provenance(source, hospital, Path(module.__file__))
                if not cpd.decomposition_complete(path, provenance):
                    raise ValueError(f"Missing or stale rank sweep: {path}")


def plot_legacy_geometry(output, primary):
    geometry = output / "geometry"
    geometry.mkdir(exist_ok=True)
    panels = {}
    for model in primary.itertuples(index=False):
        name = f"{model.method}_{model.aggregation}_rank{model.rank}"
        frame, components = load_patient_factors(RESULTS, pd.Series(model._asdict()))
        values = StandardScaler().fit_transform(frame[components])
        table = pd.read_csv(output / name / "cluster_labels.csv")
        for k in ((3,) if model.method == "cpd" else (2, 4)):
            labels = table.loc[
                table.clustering_method.eq("kmeans") & table.cluster_count.eq(k)
            ].set_index("patientunitstayid").loc[frame.patientunitstayid, "cluster_label"].to_numpy()
            panels[f"{name} k={k}"] = (values, k, labels)

    # Each model has its own factor dimensions and therefore its own PCA coordinates.
    from matplotlib import pyplot as plt
    from sklearn.decomposition import PCA

    plot_cluster_sizes(
        {name: (k, labels) for name, (_, k, labels) in panels.items()},
        geometry / "combined_cluster_sizes_kmeans.png",
        title="K-means cluster sizes across three solutions",
    )
    figure, axes = plt.subplots(1, len(panels), figsize=(15, 5), squeeze=False)
    for axis, (name, (values, _, labels)) in zip(axes.flat, panels.items()):
        projection = PCA(n_components=2, random_state=42).fit_transform(values)
        axis.scatter(*projection.T, c=labels, cmap="tab10", vmin=0, vmax=9, s=7)
        axis.set(title=name, xlabel="PCA 1", ylabel="PCA 2")
    figure.tight_layout()
    figure.savefig(geometry / "combined_pca_kmeans_three_solutions.png", dpi=150)
    plt.close(figure)
    plot_pca_3d_panels(
        [(name, values, labels + 1) for name, (values, _, labels) in panels.items()],
        lambda cluster: plt.get_cmap("tab10")(cluster - 1), "K-means cluster geometry",
        geometry / "combined_pca_kmeans_three_solutions_3d.png",
        geometry / "combined_pca_kmeans_three_solutions_density_3d.png",
        scatter_size=7, scatter_alpha=1.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    verify_sweeps()
    run("model_selection")
    run("cosine_similarity")
    run("selected_model_visualization")

    old_layout = RESULTS / "patient_clustering1"
    clustering = old_layout / "patient_clustering"
    run("patient_clustering", "--output-root", clustering)
    run("cluster_stability", "--output-root", old_layout / "patient_clustering_stability")
    primary = read_primary_models(RESULTS)
    models = primary.loc[primary.method.eq("nncpd")]
    if len(models) != 1:
        raise ValueError("Expected one primary overall NNCPD model for the legacy comparisons")
    nn_model = models.iloc[0]
    run(
        "compare_hospital_clusters",
        "--method", nn_model.method,
        "--aggregation", nn_model.aggregation,
        "--feature-set", nn_model.feature_set,
        "--output-root", clustering / "hospital_comparison",
    )
    run("compare_cluster_solutions", "--output-root", clustering, "--model-name", model_label(nn_model))
    plot_legacy_geometry(clustering, primary)
    run("clustering2")
    run("mean_shift_clustering", "--jobs", args.jobs)


if __name__ == "__main__":
    main()
