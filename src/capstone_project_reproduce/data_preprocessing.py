"""Hourly grid and low-rank imputation for the sepsis features.

The measurement table is minute-level and irregular. Imputation follows the
alternating scheme in the paper: bin to hours, then alternate low-rank matrix
completion with a per-patient integer time shift. A positive shift writes hour
t into hour t + shift. The saved table has one row per patient and admission
hour, with every feature cell filled.

The default seven features read and write the original tables. ``--new`` adds
white cells, platelets, oxygen saturation, and urine output, and uses the
``_new`` tables.

A patient enters the seven-feature table only when heart rate, respiratory
rate, creatinine, and lactate were each recorded at least once. The
eleven-feature table also requires white cells, platelets, and oxygen
saturation. The other columns stay in the model and are imputed when missing.
"""

import argparse
import json
from stat import S_IMODE
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MEASUREMENT_PATH = DATA_DIR / "sepsis_measurement.csv"
MEASUREMENT_PATH_NEW = DATA_DIR / "sepsis_measurement_new.csv"
IMPUTED_PATH = DATA_DIR / "sepsis_measurement_imputed.csv"
IMPUTED_PATH_NEW = DATA_DIR / "sepsis_measurement_imputed_new.csv"
N_HOURS = 120
FEATURES = [
    "arterial_bp_systolic",
    "heart_rate",
    "respiratory_rate",
    "base_excess",
    "creatinine",
    "pt_inr",
    "lactate",
]
NEW_FEATURES = [
    *FEATURES,
    "wbc",
    "platelets",
    "oxygen_saturation",
    "urine_output",
]
# Urine is a volume. An hour's value is the sum of its readings, not a mean.
VOLUME_FEATURES = frozenset({"urine_output"})
# Required observations. These columns are not the full model.
REQUIRED_FEATURES = [
    "heart_rate",
    "respiratory_rate",
    "creatinine",
    "lactate",
]
NEW_REQUIRED_FEATURES = [
    *REQUIRED_FEATURES,
    "wbc",
    "platelets",
    "oxygen_saturation",
]
ICD_PATH = DATA_DIR / "icd_by_stay.csv"
COLUMNS = ["patientunitstayid", "hour", *FEATURES]
DECIMAL_PLACES = 5
DEFAULT_SHIFT_METHOD = "zero"


def _features(features: list[str] | None) -> list[str]:
    return list(FEATURES if features is None else features)


def required_features(new: bool = False) -> list[str]:
    """Features a patient must have recorded at least once."""
    return list(NEW_REQUIRED_FEATURES if new else REQUIRED_FEATURES)


def screened_stay_ids(new: bool = False) -> set[int]:
    """Stays in which every required feature was recorded at least once."""
    cache = DATA_DIR / ("screened_stays_new.csv" if new else "screened_stays.csv")
    source = MEASUREMENT_PATH_NEW if new else MEASUREMENT_PATH
    if cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        cached = pd.read_csv(cache, usecols=["patientunitstayid"])
        return set(cached["patientunitstayid"].astype("int64"))
    required = required_features(new)
    found = {feature: set() for feature in required}
    for chunk in pd.read_csv(source, usecols=["patientunitstayid", *required], chunksize=500_000):
        stays = chunk["patientunitstayid"]
        for feature in required:
            present = stays.loc[chunk[feature].notna()]
            if not present.empty:
                found[feature].update(present.astype("int64").tolist())
    chosen = set.intersection(*(found[feature] for feature in required)) if required else set()
    pd.DataFrame({"patientunitstayid": sorted(chosen)}).to_csv(cache, index=False)
    return chosen


def ensure_icd_lookup(path: Path = ICD_PATH) -> pd.DataFrame:
    """One ICD string per stay, saved before the old imputed table is replaced."""
    if path.exists():
        lookup = pd.read_csv(path, dtype={"icd_code": str})
        lookup["patientunitstayid"] = lookup["patientunitstayid"].astype("int64")
        return lookup.drop_duplicates("patientunitstayid")
    if not IMPUTED_PATH.exists():
        raise FileNotFoundError(f"Cannot build {path.name} without {IMPUTED_PATH.name}")
    header = IMPUTED_PATH.open().readline()
    if "icd_code" not in header.split(","):
        raise FileNotFoundError(f"{IMPUTED_PATH.name} has no icd_code column")
    parts = []
    for chunk in pd.read_csv(
        IMPUTED_PATH,
        usecols=["patientunitstayid", "icd_code"],
        dtype={"icd_code": str},
        chunksize=500_000,
    ):
        parts.append(chunk.drop_duplicates("patientunitstayid"))
    lookup = pd.concat(parts, ignore_index=True).drop_duplicates("patientunitstayid")
    lookup["patientunitstayid"] = lookup["patientunitstayid"].astype("int64")
    lookup["icd_code"] = lookup["icd_code"].fillna("")
    path.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_csv(path, index=False)
    print(f"saved {len(lookup):,} ICD rows to {path}")
    return lookup


def file_revision(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def imputed_provenance(path: Path, new: bool) -> dict:
    source = MEASUREMENT_PATH_NEW if new else MEASUREMENT_PATH
    dependencies = [source, Path(__file__)]
    if not new:
        dependencies.append(ICD_PATH)
    return {"files": {str(item): file_revision(item) for item in dependencies},
            "output": file_revision(path), "shift_method": DEFAULT_SHIFT_METHOD,
            "bounds": "nonnegative except base_excess; oxygen_saturation <= 100"}


def imputed_is_current(path: Path, new: bool = False, *, require_provenance: bool = False) -> bool:
    """True when this file is the screened cohort with a complete hourly grid."""
    if not path.exists():
        return False
    if require_provenance:
        manifest = path.with_suffix(".provenance.json")
        if not manifest.exists() or json.loads(manifest.read_text()) != imputed_provenance(path, new):
            return False
    header = path.open().readline().strip().split(",")
    features = list(NEW_FEATURES if new else FEATURES)
    if any(feature not in header for feature in features):
        return False
    if not new and "icd_code" not in header:
        return False
    stays = pd.read_csv(path, usecols=["patientunitstayid"])["patientunitstayid"].astype("int64")
    if stays.nunique() * N_HOURS != len(stays):
        return False
    return set(stays.unique()) == screened_stay_ids(new)


def imputed_table_path(how: str, new: bool = False) -> Path:
    """Path of the completed hourly table for this aggregation."""
    base = IMPUTED_PATH_NEW if new else IMPUTED_PATH
    if how == "mean":
        return base
    if how not in {"median", "last"}:
        raise ValueError("how must be 'mean', 'median', or 'last'")
    return base.with_name(f"{base.stem}_{how}.csv")


def load_measurements(path: Path = MEASUREMENT_PATH) -> pd.DataFrame:
    """Read the long measurement table written by file_read.py."""
    return pd.read_csv(path)


def aggregate_last(frame: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """One row per patient and hour, using the latest reading of each feature.

    Latest means the largest ``offset`` among non-missing values of that
    feature. Features recorded at different minutes stay in the same hour.
    """
    features = _features(features)
    keys = ["patientunitstayid", "hour"]
    hourly = None
    for feature in features:
        observed = frame.loc[frame[feature].notna(), [*keys, "offset", feature]]
        if observed.empty:
            continue
        observed = observed.sort_values([*keys, "offset"], kind="mergesort")
        latest = observed.groupby(keys, sort=False, as_index=False).tail(1)
        latest = latest[keys + [feature]]
        hourly = latest if hourly is None else hourly.merge(latest, on=keys, how="outer")
    if hourly is None:
        return pd.DataFrame(columns=[*keys, *features])
    for feature in features:
        if feature not in hourly.columns:
            hourly[feature] = pd.NA
    return hourly


def _sum_volume(frame: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Total volume in each patient-hour. Hours with no reading stay absent."""
    keys = ["patientunitstayid", "hour"]
    observed = frame.loc[frame[feature].notna(), [*keys, feature]]
    if observed.empty:
        return pd.DataFrame(columns=[*keys, feature])
    return observed.groupby(keys, sort=False, as_index=False)[feature].sum()


def aggregate_hourly(
    measurements: pd.DataFrame,
    how: str = "mean",
    features: list[str] | None = None,
) -> pd.DataFrame:
    """One row per patient and hour.

    Multiple readings of the same patient, feature, and hour are combined with
    ``how``: ``"mean"``, ``"median"``, or ``"last"``. Urine output is the sum
    of volumes in that hour for every choice of ``how``. Hours are numbered 0
    through 119. A reading at exactly 120 hours is placed in hour 119.
    """
    features = _features(features)
    if how not in {"mean", "median", "last"}:
        raise ValueError("how must be 'mean', 'median', or 'last'")
    levels = [feature for feature in features if feature not in VOLUME_FEATURES]
    volumes = [feature for feature in features if feature in VOLUME_FEATURES]
    frame = measurements.loc[:, ["patientunitstayid", "offset", *features]].copy()
    hour = (frame["offset"] // 60).astype("int64")
    keep = frame["offset"].between(0, N_HOURS * 60)
    frame = frame.loc[keep].copy()
    frame["hour"] = hour.loc[keep].clip(upper=N_HOURS - 1).to_numpy()
    keys = ["patientunitstayid", "hour"]
    if not levels:
        hourly = pd.DataFrame(columns=keys)
    elif how == "last":
        hourly = aggregate_last(frame, levels)
    else:
        grouped = frame.drop(columns=["offset"]).groupby(keys, sort=False, as_index=False)
        hourly = getattr(grouped[levels], how)()
    for feature in volumes:
        total = _sum_volume(frame, feature)
        hourly = total if hourly.empty else hourly.merge(total, on=keys, how="outer")
    for feature in features:
        if feature not in hourly.columns:
            hourly[feature] = pd.NA
    hourly = hourly[keys + features]
    return hourly.sort_values(keys, kind="mergesort").reset_index(drop=True)


def hourly_to_tensor(
    hourly: pd.DataFrame,
    features: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack the hourly table into a tensor of shape (patients, features, hours).

    Missing patient-hours stay NaN. Axis 0 follows ``patientunitstayid`` in
    ascending order, and axis 1 follows ``features``.
    """
    features = _features(features)
    stays = hourly["patientunitstayid"].drop_duplicates().sort_values().to_numpy()
    index = pd.Index(stays)
    tensor = np.full((len(stays), len(features), N_HOURS), np.nan, dtype=np.float64)
    rows = index.get_indexer(hourly["patientunitstayid"])
    hours = hourly["hour"].to_numpy()
    for feature_index, feature in enumerate(features):
        values = pd.to_numeric(hourly[feature], errors="coerce").to_numpy(dtype=np.float64)
        observed = np.isfinite(values)
        tensor[rows[observed], feature_index, hours[observed]] = values[observed]
    return stays, tensor


def standardize_features(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score each feature using its own observed values.

    Squared error would otherwise be dominated by blood pressure and heart rate.
    The returned mean and standard deviation put imputed values back into the
    original units.
    """
    with np.errstate(all="ignore"):
        means = np.nanmean(tensor, axis=(0, 2))
        stds = np.nanstd(tensor, axis=(0, 2))
    stds = np.where(np.isfinite(stds) & (stds > 0), stds, 1.0)
    means = np.where(np.isfinite(means), means, 0.0)
    standardized = (tensor - means[None, :, None]) / stds[None, :, None]
    return standardized, means, stds


def invert_standardize(tensor: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Map standardized feature values back to the original units."""
    return tensor * stds[None, :, None] + means[None, :, None]


def tensor_to_matrix(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reshape (patients, features, hours) to (patients, features * hours).

    Column ``feature * N_HOURS + hour`` is that feature at that hour. The mask
    is True where the matrix is observed.
    """
    n_patients, n_features, n_hours = tensor.shape
    matrix = tensor.reshape(n_patients, n_features * n_hours)
    return matrix, np.isfinite(matrix)


def matrix_to_tensor(matrix: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Inverse of ``tensor_to_matrix``."""
    return matrix.reshape(shape)


def shift_tensor(tensor: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Shift each patient by an integer number of hours.

    A positive shift writes the value at hour t into hour t + shift. Entries
    that leave the recorded window become missing, as do the hours that open
    up at the other end.
    """
    n_patients, n_features, n_hours = tensor.shape
    shifted = np.full((n_patients, n_features, n_hours), np.nan, dtype=np.float64)
    shifts = np.asarray(shifts)
    for shift in np.unique(shifts):
        rows = np.flatnonzero(shifts == shift)
        step = int(shift)
        if step >= n_hours or step <= -n_hours:
            continue
        if step >= 0:
            shifted[rows, :, step:] = tensor[rows, :, : n_hours - step]
        else:
            shifted[rows, :, : n_hours + step] = tensor[rows, :, -step:]
    return shifted


def initialize_factors(
    matrix: np.ndarray,
    mask: np.ndarray,
    rank: int,
    seed: int,
    n_power: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Starting U and V from a few subspace iterations on zero-filled data."""
    filled = np.where(mask, matrix, 0.0)
    n_patients, width = filled.shape
    rank = min(rank, n_patients, width)
    generator = np.random.default_rng(seed)
    feature_factors = generator.standard_normal((width, rank))
    patient_factors = np.zeros((n_patients, rank))
    for _ in range(n_power):
        patient_factors, _ = np.linalg.qr(filled @ feature_factors)
        feature_factors, _ = np.linalg.qr(filled.T @ patient_factors)
    small = patient_factors.T @ filled @ feature_factors
    left, singular, right = np.linalg.svd(small, full_matrices=False)
    patient_factors = patient_factors @ left * singular
    feature_factors = feature_factors @ right.T
    return patient_factors, feature_factors


def update_patient_factors(
    matrix: np.ndarray,
    mask: np.ndarray,
    feature_factors: np.ndarray,
    ridge: float,
    batch_size: int = 512,
) -> np.ndarray:
    """Least squares for U with V held fixed. Missing entries are ignored."""
    return _solve_masked_rows(matrix, mask, feature_factors, ridge, batch_size)


def update_feature_factors(
    matrix: np.ndarray,
    mask: np.ndarray,
    patient_factors: np.ndarray,
    ridge: float,
    batch_size: int = 64,
) -> np.ndarray:
    """Least squares for V with U held fixed. Missing entries are ignored."""
    return _solve_masked_rows(matrix.T, mask.T, patient_factors, ridge, batch_size)


def _solve_masked_rows(matrix, mask, factors, ridge, batch_size):
    """Build the symmetric ridge normal equations with matrix multiplication."""
    rank = factors.shape[1]
    left, right = np.triu_indices(rank)
    products = factors[:, left] * factors[:, right]
    diagonal = np.arange(rank)
    result = np.empty((len(matrix), rank))
    for start in range(0, len(matrix), batch_size):
        stop = start + batch_size
        observed = mask[start:stop]
        upper = observed.astype(float) @ products
        gram = np.empty((len(observed), rank, rank))
        gram[:, left, right] = upper
        gram[:, right, left] = upper
        gram[:, diagonal, diagonal] += ridge
        rhs = np.where(observed, matrix[start:stop], 0.0) @ factors
        result[start:stop] = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return result


def fit_low_rank(
    matrix: np.ndarray,
    mask: np.ndarray,
    rank: int,
    ridge: float,
    n_sweeps: int,
    patient_factors: np.ndarray | None = None,
    feature_factors: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate updates of U and V. Missing entries do not enter the loss."""
    if patient_factors is None or feature_factors is None:
        patient_factors, feature_factors = initialize_factors(matrix, mask, rank, seed)
    for _ in range(n_sweeps):
        patient_factors = update_patient_factors(matrix, mask, feature_factors, ridge)
        feature_factors = update_feature_factors(matrix, mask, patient_factors, ridge)
    return patient_factors, feature_factors


def reconstruction_tensor(
    patient_factors: np.ndarray,
    feature_factors: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    """UV^T reshaped to (patients, features, hours)."""
    return matrix_to_tensor(patient_factors @ feature_factors.T, shape)


def observed_loss(tensor: np.ndarray, reconstruction: np.ndarray) -> float:
    """Squared error on observed entries only."""
    mask = np.isfinite(tensor)
    residual = tensor[mask] - reconstruction[mask]
    return float(np.dot(residual, residual))


def _sse_by_patient(tensor: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    """Per-patient squared error. Patients with no observed entries get +inf."""
    mask = np.isfinite(tensor)
    residual = np.where(mask, tensor - reconstruction, 0.0)
    sse = np.sum(residual * residual, axis=(1, 2))
    return np.where(mask.any(axis=(1, 2)), sse, np.inf)


def search_shifts(
    tensor: np.ndarray,
    reconstruction: np.ndarray,
    max_shift: int,
) -> np.ndarray:
    """Integer shift per patient that best matches the current reconstruction.

    The search covers ``-max_shift`` through ``max_shift``. A shift that moves
    all of a patient's observations out of the window is rejected. Ties stay at
    the current best, which starts at 0.
    """
    if max_shift < 0:
        raise ValueError("max_shift must be non-negative")
    n_patients = tensor.shape[0]
    best = np.zeros(n_patients, dtype=np.int64)
    best_sse = _sse_by_patient(tensor, reconstruction)
    for step in range(-max_shift, max_shift + 1):
        if step == 0:
            continue
        if abs(step) >= tensor.shape[2]:
            continue
        if step > 0:
            sse = _sse_by_patient(tensor[:, :, :-step], reconstruction[:, :, step:])
        else:
            sse = _sse_by_patient(tensor[:, :, -step:], reconstruction[:, :, :step])
        better = sse < best_sse
        best[better] = step
        best_sse[better] = sse[better]
    return best


def search_shifts_shared(
    tensor: np.ndarray,
    reconstruction: np.ndarray,
    max_shift: int,
) -> np.ndarray:
    """Score candidate shifts on the same original observed cells."""
    best = np.zeros(tensor.shape[0], dtype=np.int64)
    stop = tensor.shape[2] - max_shift
    if max_shift == 0 or stop <= max_shift:
        return best
    interior = tensor[:, :, max_shift:stop]
    eligible = np.isfinite(interior).sum(axis=(1, 2)) >= 2
    best_sse = _sse_by_patient(interior, reconstruction[:, :, max_shift:stop])
    for step in range(-max_shift, max_shift + 1):
        if step == 0:
            continue
        sse = _sse_by_patient(interior, reconstruction[:, :, max_shift + step:stop + step])
        better = eligible & (sse < best_sse)
        best[better] = step
        best_sse[better] = sse[better]
    return best


def impute_missing(
    tensor: np.ndarray,
    rank: int = 10,
    max_shift: int = 12,
    ridge: float = 1e-3,
    max_outer: int = 20,
    n_sweeps: int = 5,
    tol: float = 1e-4,
    seed: int = 0,
    shift_method: str = DEFAULT_SHIFT_METHOD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alternate low-rank completion and per-patient time shifts until convergence.

    Returns the imputed tensor in the original units on the aligned clock, the
    shift of each patient, and the feature means and standard deviations.
    """
    searches = {"legacy": search_shifts, "shared": search_shifts_shared}
    if shift_method == "zero":
        max_shift = 0
    elif shift_method not in searches:
        raise ValueError(f"Unknown shift method: {shift_method}")
    search = searches.get(shift_method, search_shifts)
    if rank < 1:
        raise ValueError("rank must be at least 1")
    if max_outer < 1:
        raise ValueError("max_outer must be at least 1")
    standardized, means, stds = standardize_features(tensor)
    shape = standardized.shape
    shifts = np.zeros(shape[0], dtype=np.int64)
    patient_factors = None
    feature_factors = None
    previous_loss = None
    reconstruction = None
    used = shifts
    for outer in range(1, max_outer + 1):
        used = shifts.copy()
        shifted = shift_tensor(standardized, used)
        matrix, mask = tensor_to_matrix(shifted)
        patient_factors, feature_factors = fit_low_rank(
            matrix,
            mask,
            rank,
            ridge,
            n_sweeps,
            patient_factors,
            feature_factors,
            seed,
        )
        reconstruction = reconstruction_tensor(patient_factors, feature_factors, shape)
        loss = observed_loss(shifted, reconstruction)
        proposed = search(standardized, reconstruction, max_shift)
        if previous_loss is None:
            relative = np.inf
        else:
            relative = abs(previous_loss - loss) / max(previous_loss, 1e-12)
        print(
            f"outer {outer}: loss={loss:.6e} relative_change={relative:.3e} "
            f"patients_with_shift={int(np.count_nonzero(proposed))}"
        )
        unchanged = np.array_equal(proposed, used)
        previous_loss = loss
        if unchanged and relative < tol:
            shifts = used
            break
        shifts = proposed
    else:
        if not np.array_equal(shifts, used):
            shifted = shift_tensor(standardized, shifts)
            matrix, mask = tensor_to_matrix(shifted)
            patient_factors, feature_factors = fit_low_rank(
                matrix,
                mask,
                rank,
                ridge,
                n_sweeps,
                patient_factors,
                feature_factors,
                seed,
            )
            reconstruction = reconstruction_tensor(patient_factors, feature_factors, shape)
            loss = observed_loss(shifted, reconstruction)
            print(f"final fit: loss={loss:.6e}")
    imputed = invert_standardize(reconstruction, means, stds)
    if not np.isfinite(imputed).all():
        raise ValueError("Imputation left non-finite values on the aligned clock")
    return imputed, shifts, means, stds


def to_original_clock(imputed: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Map the aligned imputation back onto each patient's admission hour.

    Imputation is fit after a positive shift has moved hour t to hour t + shift.
    This reverses that move. Hours shifted outside the recorded window are left
    empty here and filled by ``fill_outside_window``.
    """
    _, _, n_hours = imputed.shape
    original = np.full_like(imputed, np.nan)
    for shift in np.unique(shifts):
        rows = np.flatnonzero(shifts == shift)
        step = int(shift)
        if step >= n_hours or step <= -n_hours:
            continue
        if step >= 0:
            original[rows, :, : n_hours - step] = imputed[rows, :, step:]
        else:
            original[rows, :, -step:] = imputed[rows, :, : n_hours + step]
    return original


def fill_outside_window(array: np.ndarray) -> np.ndarray:
    """Fill hours that the time shift moved outside the recorded window.

    An empty cell copies the nearest filled hour of the same patient and
    feature. The low-rank model has no value there, because that hour was
    shifted off the 0–119 grid.
    """
    filled = array.copy()
    for hour in range(1, filled.shape[2]):
        gap = ~np.isfinite(filled[:, :, hour])
        filled[:, :, hour] = np.where(gap, filled[:, :, hour - 1], filled[:, :, hour])
    for hour in range(filled.shape[2] - 2, -1, -1):
        gap = ~np.isfinite(filled[:, :, hour])
        filled[:, :, hour] = np.where(gap, filled[:, :, hour + 1], filled[:, :, hour])
    if not np.isfinite(filled).all():
        raise ValueError("Some patient-feature series could not be filled")
    return filled


def fill_hourly_table(
    stays: np.ndarray,
    hourly: np.ndarray,
    imputed: np.ndarray,
    shifts: np.ndarray,
    features: list[str] | None = None,
    *, enforce_bounds: bool = False,
) -> pd.DataFrame:
    """One row per patient and hour, with every feature cell filled.

    A cell that already has an hourly aggregate is kept. An empty cell takes the
    imputed value on the admission clock. Hours shifted off that clock copy the
    nearest filled hour. Every patient has hours 0 through 119.
    """
    on_original = to_original_clock(imputed, shifts)
    filled = hourly.copy()
    missing = ~np.isfinite(hourly)
    filled[missing] = on_original[missing]
    filled = fill_outside_window(filled)
    n_patients, _, n_hours = filled.shape
    frame = pd.DataFrame(
        {
            "patientunitstayid": np.repeat(stays, n_hours),
            "hour": np.tile(np.arange(n_hours), n_patients),
        }
    )
    features = _features(features)
    for feature_index, feature in enumerate(features):
        if enforce_bounds and feature != "base_excess":
            mask = missing[:, feature_index, :]
            upper = 100 if feature == "oxygen_saturation" else np.inf
            column = filled[:, feature_index, :]
            column[mask] = np.clip(column[mask], 0, upper)
        frame[feature] = filled[:, feature_index, :].reshape(-1)
    return frame[["patientunitstayid", "hour", *features]]


def round_features(
    filled: pd.DataFrame,
    places: int = DECIMAL_PLACES,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Round the feature columns. Identifiers and hour stay integers."""
    features = _features(features)
    rounded = filled.copy()
    rounded[features] = rounded[features].round(places)
    return rounded


def save_imputed_measurements(
    filled: pd.DataFrame,
    path: Path = IMPUTED_PATH,
    features: list[str] | None = None,
) -> Path:
    """Write the filled measurement table with five digits after the decimal point."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".imputed-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        round_features(filled, features=features).to_csv(
            staged, index=False, float_format=f"%.{DECIMAL_PLACES}f"
        )
        if path.is_file():
            staged.chmod(S_IMODE(path.stat().st_mode))
        staged.replace(path)
    return path


def preprocess(
    measurement_path: Path = MEASUREMENT_PATH,
    output_path: Path = IMPUTED_PATH,
    how: str = "mean",
    rank: int = 10,
    max_shift: int = 12,
    ridge: float = 1e-3,
    max_outer: int = 20,
    n_sweeps: int = 5,
    tol: float = 1e-4,
    seed: int = 0,
    new: bool = False,
    shift_method: str = DEFAULT_SHIFT_METHOD,
) -> pd.DataFrame:
    """Aggregate to hours, impute, and save one row per patient-hour."""
    features = list(NEW_FEATURES if new else FEATURES)
    chosen = screened_stay_ids(new)
    measurements = load_measurements(measurement_path)
    measurements = measurements.loc[measurements["patientunitstayid"].isin(chosen)].copy()
    print(f"screened patients: {measurements['patientunitstayid'].nunique():,}")
    hourly_table = aggregate_hourly(measurements, how=how, features=features)
    stays, hourly = hourly_to_tensor(hourly_table, features)
    observed = np.isfinite(hourly).mean()
    print(
        f"hourly tensor: {hourly.shape[0]:,} patients, {hourly.shape[1]} features, "
        f"{hourly.shape[2]} hours, observed {observed:.1%}, aggregate={how}"
    )
    imputed, shifts, _, _ = impute_missing(
        hourly,
        rank=rank,
        max_shift=max_shift,
        ridge=ridge,
        max_outer=max_outer,
        n_sweeps=n_sweeps,
        tol=tol,
        seed=seed,
        shift_method=shift_method,
    )
    filled = fill_hourly_table(stays, hourly, imputed, shifts, features, enforce_bounds=True)
    if not new:
        diagnoses = ensure_icd_lookup()
        filled = filled.merge(diagnoses, on="patientunitstayid", how="left")
        filled["icd_code"] = filled["icd_code"].fillna("")
        filled = filled[["patientunitstayid", "icd_code", "hour", *features]]
    save_imputed_measurements(filled, output_path, features)
    print(f"saved {len(filled):,} rows to {output_path}")
    return filled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--how", choices=["mean", "median", "last"], default="mean")
    parser.add_argument("--new", action="store_true")
    args = parser.parse_args()
    ensure_icd_lookup()
    path = imputed_table_path(args.how, new=args.new)
    if imputed_is_current(path, new=args.new, require_provenance=True):
        print(f"reusing {path}")
        return
    measurement_path = MEASUREMENT_PATH_NEW if args.new else MEASUREMENT_PATH
    preprocess(measurement_path=measurement_path, output_path=path, how=args.how, new=args.new)
    path.with_suffix(".provenance.json").write_text(
        json.dumps(imputed_provenance(path, args.new), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
