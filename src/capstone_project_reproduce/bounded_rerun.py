"""Slurm phases for the bounded-input production rerun."""

import argparse
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from . import cpd, nncpd, model_selection, rerun_clustering_30 as clustering
from . import selected_model_visualization as visualization
from .data_preprocessing import (
    DATA_DIR, FEATURES, NEW_FEATURES, MEASUREMENT_PATH, MEASUREMENT_PATH_NEW,
    aggregate_hourly, fill_hourly_table, hourly_to_tensor, impute_missing,
    screened_stay_ids, save_imputed_measurements, ensure_icd_lookup, N_HOURS,
)

AGGREGATIONS = ("mean", "median", "last")
INPUTS = list(product((7, 11), AGGREGATIONS))
PROJECT = DATA_DIR.parent
LIVE = PROJECT / "results"


def input_path(stage, panel, how):
    run_id = stage.parent.name.removeprefix('.bounded-rerun-')
    return DATA_DIR / f"sepsis_measurement_imputed_feature_{panel}_{how}_bounded_{run_id}.csv"


def bounded_hourly(raw, features, how):
    low_masks = {"arterial_bp_systolic": raw.arterial_bp_systolic.lt(0)}
    high_masks = {}
    if "urine_output" in features:
        low_masks["urine_output"] = raw.urine_output.lt(0)
        high_masks["urine_output"] = raw.urine_output.eq(31550)
    for feature in low_masks.keys() | high_masks.keys():
        raw.loc[low_masks.get(feature, False) | high_masks.get(feature, False), feature] = np.nan
    clean = aggregate_hourly(raw, how=how, features=features)
    low, high = clean[features].min(), clean[features].max()
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("At least one feature lacks accepted observations")
    mean, sd = clean[features].mean(), clean[features].std(ddof=0)
    flags = (clean[features].lt(mean-3*sd) | clean[features].gt(mean+3*sd)).sum()
    for masks, limits in ((low_masks, low), (high_masks, high)):
        for feature, mask in masks.items():
            raw.loc[mask, feature] = limits[feature]
    hourly = aggregate_hourly(raw, how=how, features=features)
    hourly[features] = hourly[features].clip(lower=low, upper=high, axis=1)
    return hourly, low, high, flags, low_masks, high_masks


def preprocess(stage, task):
    panel, how = INPUTS[task]
    marker = stage / f"preprocess-{task}.ok"
    path = input_path(stage, panel, how)
    if marker.is_file() and path.is_file():
        print(f"Reusing audited {path}", flush=True)
        return
    new = panel == 11
    features = NEW_FEATURES if new else FEATURES
    ids = screened_stay_ids(new)
    raw = pd.read_csv(MEASUREMENT_PATH_NEW if new else MEASUREMENT_PATH,
                      usecols=["patientunitstayid", "offset", *features])
    raw = raw.loc[raw.patientunitstayid.isin(ids) & raw.offset.between(0, 7200)].copy()
    hourly, lo, hi, flags, low_masks, high_masks = bounded_hourly(raw, features, how)
    del raw
    stays, tensor = hourly_to_tensor(hourly, features)
    del hourly
    if set(stays) != ids:
        raise ValueError("A screened ICU stay is missing from the bounded hourly data")
    fitted, shifts, _, _ = impute_missing(tensor, shift_method="zero")
    filled = fill_hourly_table(stays, tensor, fitted, shifts, features, enforce_bounds=False)
    for column, feature in enumerate(features):
        missing = ~np.isfinite(tensor[:, column, :]).ravel()
        values = filled.loc[missing, feature].to_numpy()
        adjusted = np.clip(values, lo[feature], hi[feature])
        filled.loc[missing, feature] = adjusted
        low_count = int(low_masks[feature].sum()) if feature in low_masks else 0
        high_count = int(high_masks[feature].sum()) if feature in high_masks else 0
        print(f"{feature}: bounds=[{lo[feature]}, {hi[feature]}] 3SD flags={flags[feature]}; "
              f"source corrections={low_count}/{high_count}; imputed clips="
              f"{int((values < lo[feature]).sum())}/{int((values > hi[feature]).sum())}; "
              f"observed/imputed zeros={int((filled.loc[~missing, feature] == 0).sum())}/"
              f"{int((adjusted == 0).sum())}", flush=True)
    if not new:
        filled = filled.merge(ensure_icd_lookup(), on="patientunitstayid", how="left", validate="many_to_one")
        filled["icd_code"] = filled.icd_code.fillna("")
        filled = filled[["patientunitstayid", "icd_code", "hour", *features]]
    save_imputed_measurements(filled, path, features)
    saved = pd.read_csv(path, usecols=["patientunitstayid", "hour", *features])
    if (len(saved) != len(stays) * N_HOURS or saved.duplicated(["patientunitstayid", "hour"]).any()
            or not np.isfinite(saved[features]).all().all()
            or not (saved[features].ge(lo.round(5)) & saved[features].le(hi.round(5))).all().all()):
        raise ValueError(f"Failed bounds or cohort audit: {path}")
    marker.touch()
    print(f"Verified {len(saved)} hourly rows at {path}; no out-of-range cells.", flush=True)


def decompose(stage, task):
    plan = pd.read_csv(stage / "decomposition_plan.csv", keep_default_na=False)
    row = plan.iloc[task]
    if not (stage / f"preprocess-{INPUTS.index((row.panel, row.aggregation))}.ok").is_file():
        raise ValueError("The preprocessing audit marker is missing")
    fit = cpd.run_cpd if row.method == "cpd" else nncpd.run_nncpd
    fit(how=row.aggregation, path=input_path(stage, row.panel, row.aggregation),
        results_dir=stage / row.relative_path, new=row.panel == 11,
        hospital=None if row.cohort == "overall" else row.cohort)


def select(stage):
    original = sys.argv
    try:
        for module in (model_selection, visualization):
            sys.argv = [module.__name__, "--results-root", str(stage)]
            module.main()
    finally:
        sys.argv = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "preprocess", "decompose", "select", "scan", "finish"))
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if args.phase == "prepare":
        stage.mkdir(parents=True, exist_ok=True)
        plans = []
        for path in model_selection.result_directories(LIVE):
            meta = model_selection.metadata_for(path, LIVE)
            plans.append({**meta, "relative_path": str(path.relative_to(LIVE)),
                          "panel": int(meta["feature_set"].split("_")[1])})
        if len(plans) != 420:
            raise ValueError(f"Expected 420 original decomposition settings, got {len(plans)}")
        # Large, slow runs are scheduled first.
        plan = pd.DataFrame(plans).assign(overall=lambda d: d.cohort.eq("overall"))
        plan.sort_values(["overall", "method", "panel"], ascending=False).drop(
            columns="overall",
        ).to_csv(stage / "decomposition_plan.csv", index=False)
        for name in ("hospital_map.csv", "patient_hospital_map.csv"):
            shutil.copy2(LIVE / name, stage / name)
        # Materialize the screening caches before array tasks read them.
        for new in (False, True):
            screened_stay_ids(new)
        ensure_icd_lookup()
    elif args.phase == "preprocess":
        preprocess(stage, args.task)
    elif args.phase == "decompose":
        decompose(stage, args.task)
    elif args.phase == "select":
        if len(model_selection.result_directories(stage)) != 420:
            raise ValueError("Incomplete decomposition sweep")
        select(stage)
    elif args.phase == "scan":
        if args.task < len(clustering.BASE):
            clustering.run_base(stage, stage, *clustering.BASE[args.task], args.jobs)
        else:
            clustering.spectral_shard(stage, stage, *clustering.SPECTRAL[args.task-len(clustering.BASE)], args.jobs)
    else:
        clustering.finish(stage, stage, *clustering.FINAL[args.task], args.jobs, compare_methods=False)


if __name__ == "__main__":
    main()
