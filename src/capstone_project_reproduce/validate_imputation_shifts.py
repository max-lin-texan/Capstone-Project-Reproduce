"""Compare imputation shifts on held-out eICU observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
from pathlib import Path
import shutil
from stat import S_IMODE
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from . import data_preprocessing as prep


METHODS = ("legacy", "zero", "shared")
AGGREGATIONS = ("mean", "median", "last")


def held_out_cells(tensor, pattern):
    rng = np.random.default_rng(42)
    observed = np.isfinite(tensor)
    if pattern == "random":
        mask = observed & (rng.random(tensor.shape) < 0.1)
    else:
        starts = rng.integers(0, tensor.shape[2] - 11, size=len(tensor))
        hours = np.arange(tensor.shape[2])
        block = (hours >= starts[:, None]) & (hours < starts[:, None] + 12)
        mask = observed & block[:, None, :]
    mask[~(observed & ~mask).any(axis=(1, 2))] = False
    return mask


def predict(tensor, method):
    imputed, shifts, _, stds = prep.impute_missing(tensor, shift_method=method)
    restored = prep.to_original_clock(imputed, shifts)
    predictions = prep.fill_outside_window(np.where(np.isfinite(tensor), tensor, restored))
    return predictions, shifts, stds


def get_hourly(raw, how, features):
    return prep.hourly_to_tensor(prep.aggregate_hourly(raw, how, features), features)


def read_raw(new):
    raw = prep.load_measurements(prep.MEASUREMENT_PATH_NEW if new else prep.MEASUREMENT_PATH)
    screened = pd.read_csv(prep.DATA_DIR / ("screened_stays_new.csv" if new else "screened_stays.csv"))
    return raw.loc[
        raw.patientunitstayid.isin(screened.patientunitstayid) & raw.offset.between(0, 7200)
    ]


def validate(new, how, output):
    features = prep.NEW_FEATURES if new else prep.FEATURES
    report = []
    with (output / f"validation_{len(features)}_{how}.log").open("w", buffering=1) as log, redirect_stdout(log):
        validate_case(read_raw(new), how, features, report)
    return report


def validate_case(raw, how, features, report):
    _, tensor = get_hourly(raw, how, features)
    for pattern in ("random", "block"):
        hidden = held_out_cells(tensor, pattern)
        train = np.where(hidden, np.nan, tensor)
        for method in METHODS:
            print(f"features={len(features)}, {how}, {pattern}, {method}", flush=True)
            prediction, shifts, stds = predict(train, method)
            retained = np.isfinite(prep.shift_tensor(train, shifts))
            hours = np.arange(tensor.shape[2]) + shifts[:, None]
            outside = (hours < 0) | (hours >= tensor.shape[2])
            for i, feature in enumerate(features):
                mask = hidden[:, i, :]
                error = prediction[:, i, :][mask] - tensor[:, i, :][mask]
                filled = prediction[:, i, :][~np.isfinite(train[:, i, :])]
                invalid = filled < 0 if feature != "base_excess" else np.zeros(filled.size, bool)
                if feature == "oxygen_saturation":
                    invalid |= filled > 100
                report.append({
                    "feature_count": len(features), "aggregation": how, "mask": pattern,
                    "method": method, "feature": feature, "held_out_count": len(error),
                    "mae": np.mean(np.abs(error)),
                    "standardized_mae": np.mean(np.abs(error)) / stds[i],
                    "rmse": np.sqrt(np.mean(error**2)),
                    "invalid_fill_fraction": invalid.mean(),
                    "moved_patient_fraction": np.mean(shifts != 0),
                    "mean_absolute_shift_hours": np.abs(shifts).mean(),
                    "edge_fill_count": int((outside & ~np.isfinite(train[:, i, :])).sum()),
                    "cropped_observation_fraction": 1 - retained[:, i, :].sum() / np.isfinite(train[:, i, :]).sum(),
                })


def select_method(report):
    cases = report.groupby(["feature_count", "aggregation", "mask", "method"]).standardized_mae.mean()
    scores = cases.groupby("method").mean()
    winner = scores.idxmin()
    paired = cases.unstack("method")
    relative_gain = 1 - scores[winner] / scores["legacy"]
    wins = int((paired[winner] < paired["legacy"]).sum())
    both_masks = paired.groupby("mask").mean()
    supported = (
        relative_gain >= 0.01 and wins >= 8
        and (both_masks[winner] < both_masks["legacy"]).all()
    )
    return winner if supported else "legacy", scores.to_dict(), wins


def regenerate(new, how, staging):
    features = prep.NEW_FEATURES if new else prep.FEATURES
    return regenerate_case(new, how, staging, features)


def regenerate_case(new, how, staging, features):
    selected = (staging / "method.txt").read_text().strip()
    raw = read_raw(new)
    target = prep.imputed_table_path(how, new=new)
    print(f"Regenerating {target.name} with {selected}", flush=True)
    ids, tensor = get_hourly(raw, how, features)
    imputed, shifts, _, _ = prep.impute_missing(tensor, shift_method=selected)
    filled = prep.fill_hourly_table(ids, tensor, imputed, shifts, features)
    if not new:
        icd = pd.read_csv(prep.ICD_PATH, dtype={"icd_code": str}).drop_duplicates("patientunitstayid")
        filled = filled.merge(icd, on="patientunitstayid", how="left")
        filled["icd_code"] = filled.icd_code.fillna("")
        filled = filled[["patientunitstayid", "icd_code", "hour", *features]]
    staged = staging / target.name
    prep.save_imputed_measurements(filled, staged, features)
    saved = pd.read_csv(staged)
    np.testing.assert_array_equal(saved.patientunitstayid, np.repeat(ids, prep.N_HOURS))
    np.testing.assert_array_equal(saved.hour, np.tile(np.arange(prep.N_HOURS), len(ids)))
    values = saved[features].to_numpy().reshape(len(ids), prep.N_HOURS, len(features)).transpose(0, 2, 1)
    observed = np.isfinite(tensor)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite output in {target.name}")
    np.testing.assert_allclose(values[observed], tensor[observed], atol=5.001e-6, rtol=0)
    return staged, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replace and (args.output / "previous_imputed").exists():
        raise FileExistsError("Choose a new output directory for the backup")
    cases = [(new, how) for new in (False, True) for how in AGGREGATIONS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(validate, new, how, args.output) for new, how in cases]
        for (new, how), job in zip(cases, jobs):
            rows.extend(job.result())
            pd.DataFrame(rows).to_csv(args.output / "heldout_metrics.csv", index=False)
            print(f"Finished validation for feature_{11 if new else 7}, {how}", flush=True)
    report = pd.DataFrame(rows)
    if not np.isfinite(report.standardized_mae).all():
        raise ValueError("Missing validation metric")
    selected, scores, wins = select_method(report)
    decision = {"selected": selected, "mean_standardized_mae": scores, "best_method_case_wins_vs_legacy": wins}
    (args.output / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(decision, flush=True)
    if args.replace:
        staging = Path(mkdtemp(prefix=".shift-validation-", dir=prep.DATA_DIR))
        (staging / "method.txt").write_text(selected)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(regenerate, new, how, staging) for new, how in cases]
            files = [job.result() for job in jobs]
        (staging / "method.txt").unlink()
        backup = args.output / "previous_imputed"
        backup.mkdir(mode=0o700, exist_ok=False)
        for staged, target in files:
            shutil.copy2(target, backup / target.name)
            staged.chmod(S_IMODE(target.stat().st_mode))
        replaced = []
        try:
            for staged, target in files:
                staged.replace(target)
                replaced.append(target)
        except OSError:
            for target in reversed(replaced):
                rollback = staging / target.name
                shutil.copy2(backup / target.name, rollback)
                rollback.replace(target)
            raise
        staging.rmdir()
        print(f"Replaced and verified {len(files)} imputed files.", flush=True)


if __name__ == "__main__":
    main()
