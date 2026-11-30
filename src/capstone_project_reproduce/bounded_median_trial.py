"""Run the isolated median trial with bounds from accepted hourly observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from . import cpd, nncpd, spectral_clustering as spectral
from .clustering2 import RESULTS_ROOT, cluster_color, plt
from .cosine_patient_clustering import spherical_kmeans
from .data_preprocessing import (
    DATA_DIR, MEASUREMENT_PATH_NEW, NEW_FEATURES, aggregate_hourly, fill_hourly_table,
    hourly_to_tensor, impute_missing, save_imputed_measurements, screened_stay_ids,
)
from .hospitals import PATIENT_PATH

FEATURES = NEW_FEATURES
STAY = "patientunitstayid"
TRIAL_INPUT = DATA_DIR / "sepsis_measurement_imputed_new_median_bounded_trial.csv"
OLD_INPUT = DATA_DIR / "sepsis_measurement_imputed_new_median.csv"
SETTINGS = (
    ("cpd", 15, "cosine", "spectral", 6),
    ("nncpd", 13, "euclidean", "kmeans", 2),
    ("nncpd", 13, "cosine", "spherical_kmeans", 3),
    ("nncpd", 13, "cosine", "spectral", 6),
)


def bounded_hourly(raw):
    bad_low = {
        "arterial_bp_systolic": raw.arterial_bp_systolic.lt(0),
        "urine_output": raw.urine_output.lt(0),
    }
    bad_high = {"urine_output": raw.urine_output.eq(31550)}
    clean = raw.copy()
    for feature in bad_low.keys() | bad_high.keys():
        mask = bad_low.get(feature, False) | bad_high.get(feature, False)
        clean.loc[mask, feature] = np.nan
    accepted = aggregate_hourly(clean, how="median", features=FEATURES)
    lower, upper = accepted[FEATURES].min(), accepted[FEATURES].max()
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("At least one feature has no usable hourly observations")

    # Replace the flagged source observations, then aggregate on the original ICU clock.
    for masks, bound in ((bad_low, lower), (bad_high, upper)):
        for feature, mask in masks.items():
            clean.loc[mask, feature] = bound[feature]
    hourly = aggregate_hourly(clean, how="median", features=FEATURES)
    # The hourly urine sum can exceed the accepted range after replacing a source row.
    hourly[FEATURES] = hourly[FEATURES].clip(lower=lower, upper=upper, axis=1)
    stats = accepted[FEATURES].agg(["mean", "std"])
    flagged_3sd = (
        accepted[FEATURES].lt(stats.loc["mean"] - 3 * stats.loc["std"]) |
        accepted[FEATURES].gt(stats.loc["mean"] + 3 * stats.loc["std"])
    ).sum()
    source_counts = {
        (feature, bound): int(mask.sum())
        for masks, bound in ((bad_low, "low"), (bad_high, "high"))
        for feature, mask in masks.items()
    }
    return hourly, lower, upper, flagged_3sd, source_counts


def prepare(output):
    raw = pd.read_csv(MEASUREMENT_PATH_NEW, usecols=[STAY, "offset", *FEATURES])
    raw = raw.loc[raw[STAY].isin(screened_stay_ids(new=True)) & raw.offset.between(0, 7200)]
    hourly, lower, upper, flagged, counts = bounded_hourly(raw)
    del raw
    ids, values = hourly_to_tensor(hourly, FEATURES)
    del hourly
    imputed, shifts, _, _ = impute_missing(values, shift_method="zero")
    filled = fill_hourly_table(ids, values, imputed, shifts, FEATURES, enforce_bounds=False)
    patient = pd.read_csv(PATIENT_PATH, usecols=[
        STAY, "unitdischargeoffset", "unitdischargestatus", "hospitaldischargeoffset",
        "hospitaldischargestatus",
    ]).set_index(STAY).loc[ids]
    minute = np.arange(values.shape[2])[None, :] * 60
    after_exit = minute >= patient.unitdischargeoffset.to_numpy()[:, None]
    after_icu_death = after_exit & patient.unitdischargestatus.eq("Expired").to_numpy()[:, None]
    after_hospital_death = (
        (minute >= patient.hospitaldischargeoffset.to_numpy()[:, None])
        & patient.hospitaldischargestatus.eq("Expired").to_numpy()[:, None]
    )
    rows = []
    for j, feature in enumerate(FEATURES):
        missing = ~np.isfinite(values[:, j, :])
        flat = missing.ravel()
        unbounded = filled.loc[flat, feature].to_numpy()
        capped = np.clip(unbounded, lower[feature], upper[feature])
        if not np.isfinite(capped).all():
            raise ValueError(f"{feature}: invalid imputed values")
        filled.loc[flat, feature] = capped
        rows.append({
            "feature": feature, "accepted_observed_min": lower[feature],
            "accepted_observed_max": upper[feature], "accepted_3sd_flags": int(flagged[feature]),
            "source_capped_low": counts.get((feature, "low"), 0),
            "source_capped_high": counts.get((feature, "high"), 0),
            "hourly_observed_after_correction": int((~missing).sum()),
            "hourly_observed_zero_after_correction": int((values[:, j, :] == 0).sum()),
            "imputed_cells": int(missing.sum()), "imputed_zero": int((capped == 0).sum()),
            "imputed_capped_low": int((unbounded < lower[feature]).sum()),
            "imputed_capped_high": int((unbounded > upper[feature]).sum()),
            "imputed_at_lower": int((capped == lower[feature]).sum()),
            "imputed_at_upper": int((capped == upper[feature]).sum()),
            "imputed_min": capped.min(), "imputed_max": capped.max(),
            "imputed_after_icu_exit": int((missing & after_exit).sum()),
            "imputed_after_icu_death": int((missing & after_icu_death).sum()),
            "imputed_after_hospital_death": int((missing & after_hospital_death).sum()),
            "imputed_out_of_range": int(((capped < lower[feature]) | (capped > upper[feature])).sum()),
        })
    audit = pd.DataFrame(rows)
    assert not audit.imputed_out_of_range.any()
    save_imputed_measurements(filled, TRIAL_INPUT, FEATURES)
    saved = pd.read_csv(TRIAL_INPUT, usecols=[STAY, "hour", *FEATURES])
    assert len(saved) == len(filled) and not saved.duplicated([STAY, "hour"]).any()
    for j, feature in enumerate(FEATURES):
        actual = saved.loc[~np.isfinite(values[:, j, :]).ravel(), feature]
        assert actual.between(round(lower[feature], 5), round(upper[feature], 5)).all(), feature
    audit.to_csv(output / "preprocessing_audit.csv", index=False)
    print(f"Audit passed: {len(ids)} stays, {len(saved)} rows, {TRIAL_INPUT}", flush=True)
    return saved


def fit_factors(hourly, method, rank, output):
    module = cpd if method == "cpd" else nncpd
    ids, values = module.build_tensor(hourly, FEATURES)
    path = output / f"{method}_median_rank{rank}_factors"
    path.mkdir()
    print(f"Starting {method} rank {rank} with {len(module.SEEDS)} starts", flush=True)
    fit = cpd.fit_cp if method == "cpd" else nncpd.fit_nncp
    (model, score, seed), fits = fit(module.ttb.tensor(values), rank)
    cpd.save_factors(model, rank, ids, path, FEATURES)
    pd.DataFrame({"seed": list(module.SEEDS), "fit": fits}).to_csv(path / "random_starts.csv", index=False)
    print(f"Finished {method} rank {rank}: fit={score:.5f}, seed={seed}", flush=True)
    # Use the saved precision and preprocessing used by the original clustering.
    rounded = pd.read_csv(path / f"rank{rank}_patient.csv").set_index(STAY).loc[ids]
    return ids, StandardScaler().fit_transform(rounded)


def trial_labels(values, method, k, original, jobs):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(values) + 1
    settings = pd.read_csv(original / "metrics.csv").iloc[0]
    if method == "spherical_kmeans":
        return spherical_kmeans(values, k, int(settings.selected_seed))[0]
    graph = spectral.neighbor_graph(values, int(settings.n_neighbors), jobs, metric="cosine")
    return spectral.fit_graph(graph, k)


def compare(output, old, new, death, patients, previous, current):
    cross = pd.crosstab(pd.Series(previous, name="old_cluster"), pd.Series(current, name="new_cluster"))
    old_pos, new_pos = linear_sum_assignment(cross.to_numpy(), maximize=True)
    mapping = dict(zip(cross.columns[new_pos], cross.index[old_pos]))
    aligned = pd.Series(current).map(mapping).to_numpy()
    moved = aligned != previous
    cross.to_csv(output / "cluster_overlap.csv")
    label_table = pd.DataFrame({
        STAY: patients, "old_cluster": previous, "cluster": current, "matched_cluster": aligned,
        "changed_cluster": moved,
    })
    label_table.to_csv(output / "cluster_labels.csv", index=False)
    outcomes, curves = [], []
    figure, axes = plt.subplots(3, 4, figsize=(17, 10), layout="constrained")
    for version, labels, tensor, linestyle in (
        ("old", previous, old, "--"), ("bounded_trial", aligned, new, "-"),
    ):
        for cluster in np.unique(labels):
            members = labels == cluster
            observed = death.loc[patients[members]].dropna()
            outcomes.append({
                "version": version, "matched_cluster": cluster, "stays": int(members.sum()),
                "mortality_n": len(observed), "deaths": int(observed.sum()),
                "hospital_mortality": observed.mean(),
            })
            median = np.median(tensor[members], axis=0)
            for f, feature in enumerate(FEATURES):
                curves.append(pd.DataFrame({
                    "version": version, "matched_cluster": cluster, "feature": feature,
                    "hour": np.arange(median.shape[1]), "median": median[f],
                }))
                axis = axes.flat[f]
                axis.plot(median[f], color=cluster_color(int(cluster)), linestyle=linestyle,
                          linewidth=1.2, label=f"C{cluster} {version}")
                axis.set_title(feature.replace("_", " "))
                axis.set_xlabel("ICU hour")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False, ncols=2, fontsize=8)
    figure.suptitle(f"{output.name}\nOld vs. bounded-trial medians")
    figure.savefig(output / "trajectory_comparison.png", dpi=160)
    plt.close(figure)
    pd.DataFrame(outcomes).to_csv(output / "cluster_mortality.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(output / "trajectory_comparison.csv", index=False)
    return {"solution": output.name, "pairwise_ari": adjusted_rand_score(previous, current),
            "stays": len(patients), "changed_stays_after_matching": int(moved.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_ROOT / "bounded_median_trial")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    hourly = prepare(args.output)
    patient_ids, current_tensor = cpd.arrange_tensor(hourly, FEATURES)
    old_frame = pd.read_csv(OLD_INPUT, usecols=[STAY, "hour", *FEATURES])
    old_ids, old_tensor = cpd.arrange_tensor(old_frame, FEATURES)
    if not np.array_equal(patient_ids, old_ids):
        raise ValueError("Trial and previous stay cohorts differ")
    del old_frame
    death = pd.read_csv(PATIENT_PATH, usecols=[STAY, "hospitaldischargestatus"]).set_index(STAY)
    death = death.hospitaldischargestatus.map({"Alive": 0, "Expired": 1})
    summaries = []
    for model, rank in (("cpd", 15), ("nncpd", 13)):
        ids, factors = fit_factors(hourly, model, rank, args.output)
        assert np.array_equal(ids, patient_ids)
        for _, _, distance, method, k in (row for row in SETTINGS if row[:2] == (model, rank)):
            root = "patient_clustering2" if distance == "euclidean" else "patient_clustering3"
            previous = RESULTS_ROOT / root / "Algorithm_based" / method / f"{model}_median_rank{rank}" / f"k{k}"
            labels = pd.read_csv(previous / "cluster_labels.csv", usecols=[STAY, "cluster"]).set_index(STAY)
            assert labels.index.is_unique and len(labels) == len(ids) and pd.Index(ids).isin(labels.index).all()
            label = trial_labels(factors, method, k, previous, args.jobs)
            if np.unique(label).size != k:
                raise ValueError(f"{method} returned fewer than {k} groups")
            folder = args.output / f"{model}_median_rank{rank}_{distance}_{method}_k{k}"
            folder.mkdir()
            summaries.append(compare(folder, old_tensor, current_tensor, death, ids,
                                     labels.loc[ids, "cluster"].to_numpy(), label))
            pd.DataFrame(summaries).to_csv(args.output / "comparison_summary.csv", index=False)
            print(f"Finished {folder.name}: {summaries[-1]}", flush=True)


if __name__ == "__main__":
    main()
