"""Summarize existing overall cosine clustering labels by hospital."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .clustering2 import (
    RESULTS_ROOT,
    plot_hospital_cluster_proportion,
    plot_hospital_cosine_heatmap,
)
from .hospitals import PATIENT_PATH

METHOD_NAMES = {
    "spherical_kmeans": "Spherical K-means",
    "kmedoids": "K-medoids",
    "spectral": "Spectral",
    "hdbscan": "HDBSCAN",
}


def hospital_proportions(
    labels_path: Path, hospital_by_stay: pd.Series, hospital_names: pd.Series,
) -> pd.DataFrame:
    labels = pd.read_csv(labels_path, usecols=["patientunitstayid", "cluster"])
    if labels.empty or not labels.patientunitstayid.is_unique or labels.cluster.isna().any():
        raise ValueError(f"Expected one cluster label per ICU stay in {labels_path}")
    hospitals = labels.patientunitstayid.map(hospital_by_stay)
    if hospitals.isna().any():
        raise ValueError(f"Hospital ID missing for {hospitals.isna().sum()} stays in {labels_path}")

    counts = pd.crosstab(hospitals.map(hospital_names), labels.cluster)
    overall_counts = labels.cluster.value_counts().sort_index()
    counts = counts.reindex(index=hospital_names.tolist(), columns=overall_counts.index, fill_value=0)
    counts.loc["overall"] = overall_counts
    counts = counts.reindex(["overall", *hospital_names]).astype(int)
    sizes = counts.sum(axis=1)
    if sizes.le(0).any() or sizes.loc["overall"] != len(labels):
        raise ValueError(f"Unexpected cohort counts in {labels_path}")

    table = counts.rename_axis(index="cohort", columns="cluster").stack()
    table = table.rename("patient_count").reset_index()
    table["patient_fraction"] = table.patient_count / table.cohort.map(sizes)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--patient-file", type=Path, default=PATIENT_PATH)
    args = parser.parse_args()

    hospital_names = pd.read_csv(args.results_root / "patient_hospital_map.csv").set_index(
        "hospitalid",
    )["name"]
    if not hospital_names.index.is_unique or not hospital_names.is_unique or hospital_names.isna().any():
        raise ValueError("Hospital IDs and cohort names must be unique and nonempty")
    hospital_by_stay = pd.read_csv(
        args.patient_file, usecols=["patientunitstayid", "hospitalid"],
    ).set_index("patientunitstayid")["hospitalid"]
    if not hospital_by_stay.index.is_unique:
        raise ValueError("Expected unique ICU stay IDs in the patient table")

    root = args.results_root / "patient_clustering3" / "Algorithm_based"
    paths = sorted(root.glob("*/*/k*/cluster_labels.csv"))
    if not paths:
        raise FileNotFoundError(f"No cosine clustering labels under {root}")
    for path in paths:
        table = hospital_proportions(path, hospital_by_stay, hospital_names)
        proportions = table.pivot(index="cohort", columns="cluster", values="patient_fraction")
        if not np.allclose(proportions.sum(axis=1), 1):
            raise ValueError(f"Cluster proportions do not sum to one in {path}")
        output = path.parent
        method, model, k, _ = path.relative_to(root).parts
        title = f"{model}: {METHOD_NAMES.get(method, method)} (cosine), k={k[1:]}"
        table.to_csv(output / "hospital_cluster_proportions.csv", index=False)
        plot_hospital_cluster_proportion(
            table, f"{title}: overall and hospital cluster proportions",
            output / "hospital_cluster_proportion.png",
        )
        plot_hospital_cosine_heatmap(
            table, f"{title}: hospital cluster-proportion cosine similarity",
            output / "hospital_cosine_similarity_heatmap.png",
        )
        print(f"{method}/{model}/{k}: {len(hospital_names)} hospitals + overall")


if __name__ == "__main__":
    main()
