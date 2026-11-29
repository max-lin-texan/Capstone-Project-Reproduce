"""Backfill 3D PCA plots from saved patient factors and assignments."""


from matplotlib import colormaps
import pandas as pd

from .clustering2 import RESULTS_ROOT, cluster_color, load_factors, model_label, read_primary_models
from .patient_clustering import CLUSTER_COLORS
from .pca_3d import plot_pca_3d_panels


def labels_for(table, ids, column):
    saved = table.set_index("patientunitstayid")[column]
    if not saved.index.is_unique or set(saved.index) != set(ids):
        raise ValueError("Saved assignments do not match the PCA patient cohort")
    return saved.loc[ids].to_numpy()


def main():
    root = RESULTS_ROOT
    models = {model_label(row): load_factors(root, row)
              for _, row in read_primary_models(root).iterrows()}
    for path in sorted(root.rglob("pca_embedding.png")):
        model = next(name for name in path.parts if name in models)
        ids, _, values = models[model]
        folder = path.parent
        labels = labels_for(pd.read_csv(folder / "cluster_labels.csv"), ids, "cluster")
        method = folder.parent.parent.name.replace("_", " ")
        plot_pca_3d_panels(
            [("", values, labels)], cluster_color, f"{model}: {method}, {folder.name}",
            folder / "pca_embedding_3d.png", folder / "pca_density_3d.png",
        )
        print(f"Added 3D PCA plots to {folder.relative_to(root)}", flush=True)

    legacy = root / "patient_clustering1" / "patient_clustering"
    geometry = []
    for name, (ids, _, values) in models.items():
        folder = legacy / name
        table = pd.read_csv(folder / "cluster_labels.csv")
        metrics = pd.read_csv(folder / "clustering_metrics.csv")
        recommendations = metrics.groupby("clustering_method").recommended_k.first()
        for image in [folder / "pca_clusters.png", *folder.glob("*/candidate_pca_clusters.png")]:
            if image.parent == folder:
                source = table
                pairs = recommendations.items()
            else:
                source = pd.read_csv(image.parent / "candidate_cluster_labels.csv")
                pairs = source.groupby("clustering_method").cluster_count.first().items()
            panels = [
                (f"{method}, k={k}", values, labels_for(source.loc[
                    source.clustering_method.eq(method) & source.cluster_count.eq(k)
                ], ids, "cluster_label") + 1)
                for method, k in pairs
            ]
            plot_pca_3d_panels(
                panels, lambda cluster: CLUSTER_COLORS[cluster - 1], name,
                image.with_stem(image.stem + "_3d"), image.with_stem(image.stem + "_density_3d"),
                scatter_size=8, scatter_alpha=.9,
            )
        for k in ((3,) if name.startswith("cpd_") else (2, 4)):
            labels = labels_for(table.loc[
                table.clustering_method.eq("kmeans") & table.cluster_count.eq(k)
            ], ids, "cluster_label")
            geometry.append((f"{name} k={k}", values, labels + 1))

    folder = legacy / "geometry"
    plot_pca_3d_panels(
        geometry, lambda cluster: colormaps["tab10"](cluster - 1), "K-means cluster geometry",
        folder / "combined_pca_kmeans_three_solutions_3d.png",
        folder / "combined_pca_kmeans_three_solutions_density_3d.png",
        scatter_size=7, scatter_alpha=1.0,
    )


if __name__ == "__main__":
    main()
