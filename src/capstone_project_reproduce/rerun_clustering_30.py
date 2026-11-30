"""Run CPU array shards for the two patient clustering analyses."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import affinity_propagation_clustering as affinity
from . import bayesian_gmm_clustering as bayes
from . import common_subsample_stability as common
from . import cosine_patient_clustering as cosine
from . import gmm_clustering as gmm
from . import hdbscan_clustering as hdbscan
from . import kmedoids_clustering as medoids
from . import mean_shift_clustering as mean_shift
from . import spectral_clustering as spectral
from .clustering2 import (
    RESULTS_ROOT, load_factors, load_overall_scaler_and_aligned_hospital, model_label,
    read_primary_models, run_hierarchical, run_kmeans, compare_selected_methods,
)
from .clustering_comparison_latex import METHODS
from .clustering_repeats import SEEDS, patient_subsamples

MODELS = ("cpd", "nncpd")
DISTANCES = ("euclidean", "cosine")
EUCLIDEAN_BASE = ("Ward", "K-means", "K-medoids", "HDBSCAN", "GMM", "Bayesian GMM")
COSINE_BASE = ("spherical_kmeans", "kmedoids", "hdbscan")
BASE = [(distance, method, model)
        for distance, methods in zip(DISTANCES, (EUCLIDEAN_BASE, COSINE_BASE))
        for method in methods for model in MODELS]
SPECTRAL = [(distance, model, neighbors) for distance in DISTANCES
            for model in MODELS for neighbors in spectral.NEIGHBORS]
TASK_COUNT = len(BASE) + len(SPECTRAL)
AFFINITY_TASKS = range(TASK_COUNT, TASK_COUNT + len(MODELS))
FINAL = [(distance, model) for distance in DISTANCES for model in MODELS]
SOURCES = {name: (path, filename, key) for name, path, filename, key, *_ in METHODS}


def tree(stage, distance):
    return stage / ("patient_clustering2" if distance == "euclidean" else "patient_clustering3")


def primary(results, method):
    table = read_primary_models(results)
    selected = table.loc[table.method.eq(method)]
    if len(selected) != 1:
        raise ValueError(f"Expected one primary model for {method}")
    return selected.iloc[0]


def check_cosine(values):
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("Cosine distances require finite, nonzero patient factors")


def common_euclidean(method, model, results, output, jobs):
    common.run(method, *SOURCES[method], model, results, jobs, output_root=output)


def run_base(stage, results, distance, method, decomposition, jobs):
    model = primary(results, decomposition)
    name = model_label(model)
    root = tree(stage, distance)
    algorithm = root / "Algorithm_based"
    ids, components, values = load_factors(results, model)
    samples = patient_subsamples(ids)
    print(f"{distance} {method} {name}", flush=True)
    if distance == "cosine":
        check_cosine(values)
        output = algorithm / method / name
        output.mkdir(parents=True, exist_ok=True)
        if method == "spherical_kmeans":
            cosine.run_spherical(ids, components, values, name, output)
        elif method == "kmedoids":
            medoids.run_model(model, results, algorithm, metric="cosine")
        else:
            hdbscan.run_model(model, results, algorithm, jobs, metric="cosine", subsamples=samples)
        cosine.write_common_stability(method, output, ids, values, samples)
        return

    if method in {"Ward", "K-means"}:
        _, _, _, hospitals = load_overall_scaler_and_aligned_hospital(results, model)
        if method == "Ward":
            run_hierarchical(ids, components, values, model, algorithm / "hierarchical" / name, hospitals)
        else:
            metrics = run_kmeans(ids, components, values, model, algorithm / "kmeans" / name,
                                 list(range(2, 11)), list(SEEDS), hospitals)
            metrics.to_csv(algorithm / "kmeans" / name / "fixed_k_seed_stability.csv", index=False)
    elif method == "K-medoids":
        medoids.run_model(model, results, algorithm)
    elif method == "HDBSCAN":
        hdbscan.run_model(model, results, algorithm, jobs, subsamples=samples)
        cosine.write_common_stability("hdbscan", algorithm / "hdbscan" / name, ids, values, samples)
        return
    elif method == "GMM":
        gmm.run_model(model, results, root / "Model_based" / "gmm")
    elif method == "Bayesian GMM":
        bayes.run_model(model, results, root / "Model_based" / "bayesian_gmm")
    else:
        raise ValueError(method)
    common_euclidean(method, model, results, root, jobs)


def spectral_shard(stage, results, distance, decomposition, neighbors, jobs):
    model = primary(results, decomposition)
    ids, _, values = load_factors(results, model)
    if distance == "cosine":
        check_cosine(values)
    work = stage / "spectral_shards"
    work.mkdir(parents=True, exist_ok=True)
    result = spectral.scan_candidates(values, jobs, metric=distance,
                                      samples=patient_subsamples(ids), neighbors=(neighbors,))
    with (work / f"{distance}-{decomposition}-{neighbors}.pkl").open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)


def finish(stage, results, distance, decomposition, jobs, *, compare_methods=True):
    model = primary(results, decomposition)
    name = model_label(model)
    ids, components, values = load_factors(results, model)
    root = tree(stage, distance)
    algorithm = root / "Algorithm_based"
    output = algorithm / "spectral" / name
    output.mkdir(parents=True, exist_ok=True)
    metrics, labels, stability, graphs, spectra = [], {}, [], [], {}
    for neighbors in spectral.NEIGHBORS:
        with (stage / "spectral_shards" / f"{distance}-{decomposition}-{neighbors}.pkl").open("rb") as handle:
            table, solutions, repeats, components_table, eigenvalues = pickle.load(handle)
        metrics.append(table)
        labels.update(solutions)
        stability.append(repeats)
        graphs.append(components_table)
        spectra.update(eigenvalues)
    euclidean = tree(stage, "euclidean")
    cosine.write_spectral(euclidean / "Algorithm_based", output, ids, components, values, name,
                          pd.concat(metrics, ignore_index=True), labels,
                          pd.concat(stability, ignore_index=True), pd.concat(graphs, ignore_index=True), spectra)
    if distance == "euclidean":
        common_euclidean("Spectral", model, results, root, jobs)
        mean_shift.run_model(algorithm, results, model, jobs)
        common_euclidean("Mean Shift", model, results, root, jobs)
        if compare_methods:
            compare_selected_methods(algorithm, name)
    else:
        cosine.write_common_stability("spectral", output, ids, values, patient_subsamples(ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("scan", "finish"))
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    args = parser.parse_args()
    if args.phase == "finish":
        finish(args.stage, args.results_root, *FINAL[args.task], args.jobs)
    elif args.task in AFFINITY_TASKS:
        model = primary(args.results_root, MODELS[args.task - TASK_COUNT])
        affinity.run_model(model, args.results_root, tree(args.stage, "euclidean") / "Algorithm_based")
    elif args.task < len(BASE):
        run_base(args.stage, args.results_root, *BASE[args.task], args.jobs)
    else:
        spectral_shard(args.stage, args.results_root, *SPECTRAL[args.task - len(BASE)], args.jobs)


if __name__ == "__main__":
    main()
