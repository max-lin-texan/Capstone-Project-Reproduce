"""Evaluate physical bounds on zero-shift imputation without changing data files."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_preprocessing as prep
from .validate_imputation_shifts import AGGREGATIONS, get_hourly, held_out_cells, predict, read_raw


def validate_case(new, how, output):
    features = prep.NEW_FEATURES if new else prep.FEATURES
    _, tensor = get_hourly(read_raw(new), how, features)
    rows = []
    with (output / f"validation_{len(features)}_{how}.log").open("w", buffering=1) as log, redirect_stdout(log):
        for pattern in ("random", "block"):
            print(pattern, flush=True)
            hidden = held_out_cells(tensor, pattern)
            train = np.where(hidden, np.nan, tensor)
            predictions, _, stds = predict(train, "zero")
            for index, feature in enumerate(features):
                lower = -np.inf if feature == "base_excess" else 0
                upper = 100 if feature == "oxygen_saturation" else np.inf
                masked = hidden[:, index, :]
                truth = tensor[:, index, :][masked]
                estimate = predictions[:, index, :][masked]
                clipped = np.clip(estimate, lower, upper)
                filled = predictions[:, index, :][~np.isfinite(train[:, index, :])]
                bounded = np.clip(filled, lower, upper)
                valid = (truth >= lower) & (truth <= upper)
                row = {
                    "feature_count": len(features), "aggregation": how, "mask": pattern,
                    "feature": feature, "held_out_count": len(truth),
                    "out_of_bounds_truth": int((~valid).sum()),
                    "fill_count": len(filled),
                    "clipped_low": int((filled < lower).sum()),
                    "clipped_high": int((filled > upper).sum()),
                    "at_lower_before": int((filled == lower).sum()),
                    "at_lower_after": int((bounded == lower).sum()),
                    "at_upper_before": int((filled == upper).sum()),
                    "at_upper_after": int((bounded == upper).sum()),
                }
                for label, pred in (("original", estimate), ("bounded", clipped)):
                    error = pred - truth
                    row[f"mae_{label}"] = np.abs(error).mean()
                    row[f"standardized_mae_{label}"] = row[f"mae_{label}"] / stds[index]
                    row[f"rmse_{label}"] = np.sqrt(np.mean(error**2))
                    row[f"valid_truth_mae_{label}"] = np.abs(error[valid]).mean()
                rows.append(row)
    return rows


def audit_full_data(new, how):
    features = prep.NEW_FEATURES if new else prep.FEATURES
    ids, tensor = get_hourly(read_raw(new), how, features)
    frame = pd.read_csv(prep.imputed_table_path(how, new))
    np.testing.assert_array_equal(frame.patientunitstayid, np.repeat(ids, prep.N_HOURS))
    np.testing.assert_array_equal(frame.hour, np.tile(np.arange(prep.N_HOURS), len(ids)))
    values = frame[features].to_numpy().reshape(len(ids), prep.N_HOURS, len(features)).transpose(0, 2, 1)
    rows = []
    for i, feature in enumerate(features):
        lower = -np.inf if feature == "base_excess" else 0
        upper = 100 if feature == "oxygen_saturation" else np.inf
        observed = np.isfinite(tensor[:, i, :])
        fills = values[:, i, :][~observed]
        measured = values[:, i, :][observed]
        rows.append({
            "feature_count": len(features), "aggregation": how, "feature": feature,
            "fill_count": len(fills), "would_clip_low": int((fills < lower).sum()),
            "would_clip_high": int((fills > upper).sum()),
            "measured_out_of_bounds": int(((measured < lower) | (measured > upper)).sum()),
            "at_lower_before": int((fills == lower).sum()),
            "at_lower_after": int((fills <= lower).sum()),
            "at_upper_before": int((fills == upper).sum()),
            "at_upper_after": int((fills >= upper).sum()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [(new, how) for new in (False, True) for how in AGGREGATIONS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = [pool.submit(validate_case, new, how, args.output) for new, how in cases]
        audit = [pool.submit(audit_full_data, new, how) for new, how in cases]
        for filename, jobs in (("heldout_metrics.csv", checks), ("full_data_boundary_audit.csv", audit)):
            pd.DataFrame([row for job in jobs for row in job.result()]).to_csv(
                args.output / filename, index=False
            )


if __name__ == "__main__":
    main()
