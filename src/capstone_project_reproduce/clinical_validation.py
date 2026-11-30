"""Profile the nine report finalists using four external clinical measures."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score
from statsmodels.stats.proportion import proportion_confint

from .clustering import ORGANS, organ_labels
from .clustering2 import RESULTS_ROOT, cluster_color, plt
from .hospitals import PATIENT_PATH


# Final Selected Clustering Solutions in docs/clustering_comparison.tex.
FINALISTS = (
    ("cpd", "euclidean", "kmeans", 1, 2),
    ("cpd", "euclidean", "kmeans", 2, 3),
    ("cpd", "cosine", "spherical_kmeans", 1, 5),
    ("cpd", "cosine", "spectral", 1, 6),
    ("nncpd", "euclidean", "ward", 1, 2),
    ("nncpd", "euclidean", "kmeans", 1, 2),
    ("nncpd", "euclidean", "spectral", 2, 2),
    ("nncpd", "cosine", "spherical_kmeans", 2, 3),
    ("nncpd", "cosine", "spectral", 1, 6),
)
MODEL_NAMES = {"cpd": "cpd_median_rank15", "nncpd": "nncpd_median_rank13"}
STAY = "patientunitstayid"
PALETTE = {
    "Respiratory": "#2166ac", "Renal / urinary": "#007a78", "GI": "#e85b16",
    "Hepatobiliary": "#7b5db3", "Cardiovascular": "#aa263c",
    "Neurologic": "#536177", "Skin / soft tissue": "#ce8c31",
    "Sepsis, unknown source": "#888888", "Sepsis, other source": "#a17088",
    "Other": "#b9b9b9",
}
DIAGNOSIS_RULES = {
    "Respiratory": r"pulmonary|pneumoni|respiratory|asthma|bronchitis|emphysema|pleural|\bards\b",
    "Renal / urinary": r"renal|kidney|nephro|urinary|bladder|genitourinary|\buti\b",
    "GI": r"gastrointestinal|\bgi\b|bowel|colon|gastric|append|pancrea|esophag",
    "Hepatobiliary": r"hepatic|liver|cholang|cholecyst|biliar|portal hypertension|varices",
    "Cardiovascular": r"cardiac|cardiovascular|myocard|heart failure|\bchf\b|aortic|rhythm|cardiogenic",
    "Neurologic": r"stroke|\bcva\b|seizure|meningitis|neurologic|intracranial",
    "Skin / soft tissue": r"cutaneous|soft tissue|cellulitis",
}


# Explicit admission reasons take precedence over generic organ keywords.
ADMISSION_REASON_RULES = (
    ("Respiratory", r"^ards\b|^atelectasis|^pneumothorax|^obstruction-airway|^restrictive lung|^tracheostomy|^weaning from mechanical ventilation|^hemothorax"),
    ("Trauma", r"^(?!.*non-traumatic).*\btrauma\b|^burn\b|^near drowning"),
    ("Hepatobiliary", r"^bleeding, gi from esophageal varices"),
    ("Neurologic", r"^coma/change|^encephalit|^encephalopathies|^guillain|^myasthenia|^burr hole|^hematoma.? subdural|^subarachnoid|^ventriculostomy|^spinal cord"),
    ("Cardiovascular", r"^angina|^cabg|^cardiomyopathy|^endocarditis|^hypertension|^mi admitted|^mitral valve|^pericardi|^tamponade, pericardial|^complications of prev.*(?:open.heart|peripheral vasc)|^vascular |^thrombus, arterial|^thrombosis, vascular|^aneurysm|^graft,.*bypass"),
    ("Renal / urinary", r"^cystectomy|^obstruction/other.*ileal conduit|^prostatectomy"),
    ("GI", r"^diverticular|^peritonitis|^peritoneal lavage|^ulcer disease|^cancer[-, ].*(?:intestinal|stomach)"),
    ("Metabolic / endocrine", r"^acid-base|^diabetic|^hypoglycemia|^hypothyroid|^metabolic/endocrine"),
    ("Toxicologic / withdrawal", r"^overdose|^poisoning|^(alcohol|drug) withdrawal"),
    ("Hematologic", r"^anemia|^blood transfusion|^coagulopathy|^hematologic|^leukemia|^lymphoma|^neutropenia|^pancytopenia|^thrombocytopenia"),
    ("Obstetric / gynecologic", r"^cesarean|^ectopic|^hemorrhage, postpartum|^hysterectomy|^oophorectomy|^exenteration, pelvic"),
)


def finalist_paths(results_root: Path):
    for model, distance, method, rank, k in FINALISTS:
        tree = "patient_clustering2" if distance == "euclidean" else "patient_clustering3"
        method_path = ("hierarchical", MODEL_NAMES[model], "ward") if method == "ward" else (
            method, MODEL_NAMES[model],
        )
        base = results_root / tree / "Algorithm_based"
        labels = base.joinpath(*method_path, f"k{k}", "cluster_labels.csv")
        relative = Path(model, distance, method, f"candidate_{rank}_k{k}")
        yield labels, relative, model, distance, method, rank, k


def read_stays(path: Path, columns: list[str]) -> pd.DataFrame:
    table = pd.read_csv(path, usecols=[STAY, *columns])
    if table[STAY].isna().any() or table[STAY].duplicated().any():
        raise ValueError(f"Expected unique, nonmissing ICU stay IDs in {path}")
    return table.set_index(STAY)


def suggested_category(diagnosis: str) -> tuple[str, str]:
    text = diagnosis.casefold()
    if text.startswith("sepsis,"):
        source = text.partition(",")[2]
        if "unknown" in source:
            return "Sepsis, unknown source", "Explicit source label"
        if "other" in source or "gynecologic" in source:
            return "Sepsis, other source", "Explicit source label"
    for group, rule in ADMISSION_REASON_RULES:
        if re.search(rule, text):
            return group, "Explicit admission reason"
    # Descriptions often cite other systems in parenthetical cross-references.
    text = re.split(r"[;(]", text, maxsplit=1)[0]
    matches = [group for group, rule in DIAGNOSIS_RULES.items() if re.search(rule, text)]
    if len(matches) == 1:
        return matches[0], "Single keyword match"
    if matches:
        return "Other", "Ambiguous organ grouping: " + ", ".join(matches)
    return "Other", "No specific mapping rule"


def prepare_mapping(diagnoses: pd.Series, output: Path) -> None:
    rows = []
    for diagnosis, count in diagnoses.value_counts().sort_index().items():
        category, note = suggested_category(diagnosis)
        rows.append({
            "raw_diagnosis": diagnosis, "cohort_count": count,
            "category": category, "review_note": note,
        })
    # Keep a reviewed mapping intact if the draft command is run again.
    with output.open("x", encoding="utf-8", newline="") as handle:
        pd.DataFrame(rows).to_csv(handle, index=False)


def complete_mapping(path: Path) -> int:
    """Fill blank draft rows without overwriting an existing category."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    blank = table.category.str.strip().eq("")
    for index, diagnosis in table.loc[blank, "raw_diagnosis"].items():
        table.loc[index, ["category", "review_note"]] = suggested_category(diagnosis)
    table.to_csv(path, index=False)
    return int(blank.sum())


def load_mapping(path: Path, diagnoses: pd.Series) -> dict[str, str]:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table["category"] = table.category.str.strip()
    recorded = set(diagnoses.dropna())
    if table.raw_diagnosis.duplicated().any():
        raise ValueError(f"Duplicate raw diagnoses in {path}")
    categories = table.set_index("raw_diagnosis").category.to_dict()
    missing = recorded - categories.keys()
    unresolved = [diagnosis for diagnosis in recorded if not categories.get(diagnosis)]
    if missing or unresolved:
        raise ValueError(
            f"Review {path} before running: {len(unresolved)} observed diagnoses have no category. "
            f"Examples: {', '.join(sorted(unresolved)[:5])}"
        )
    return categories


def clinical_measures(
    patient: pd.DataFrame, apache_path: Path, icd_path: Path, mapping: dict[str, str],
) -> pd.DataFrame:
    apache = pd.read_csv(apache_path, usecols=[STAY, "apacheversion", "apachescore"])
    apache = apache.loc[apache.apacheversion.eq("IVa") & apache[STAY].isin(patient.index)]
    if apache[STAY].duplicated().any():
        raise ValueError("Duplicate APACHE IVa rows for a cohort ICU stay")
    apache = apache.set_index(STAY).apachescore
    icd = read_stays(icd_path, ["icd_code"]).reindex(patient.index).icd_code
    observed_icd = icd.notna() & icd.fillna("").str.strip().ne("")
    organs = pd.DataFrame(
        organ_labels(icd.fillna("").to_numpy()), index=icd.index, columns=list(ORGANS),
        dtype="boolean",
    ).where(observed_icd, axis=0)
    return pd.DataFrame({
        "mortality": patient.hospitaldischargestatus.map({"Alive": 0, "Expired": 1}),
        "admission_diagnosis": patient.apacheadmissiondx.map(mapping),
        "apache_iva_score": apache.where(apache.ge(0)).reindex(patient.index),
    }, index=patient.index).join(organs)


def proportion(count: int, denominator: int) -> tuple[float, float, float]:
    if denominator == 0:
        return np.nan, np.nan, np.nan
    low, high = proportion_confint(count, denominator, alpha=.05, method="wilson")
    return count / denominator, low, high


def summarize(frame: pd.DataFrame, diagnosis_categories: list[str]):
    summary, diagnoses, organs = [], [], []
    groups = [("overall", frame), *((str(k), group) for k, group in frame.groupby("cluster"))]
    for cluster, group in groups:
        n = len(group)
        mortality = group.mortality.dropna()
        deaths = int(mortality.sum())
        rate, low, high = proportion(deaths, len(mortality))
        scores = group.apache_iva_score.dropna()
        q1, median, q3 = scores.quantile([.25, .50, .75])
        diagnosis = group.admission_diagnosis.dropna()
        valid_organs = group[list(ORGANS)].dropna()
        hits = valid_organs.sum(axis=1)
        summary.append({
            "cluster": cluster, "stays": n,
            "deaths": deaths, "mortality_n": len(mortality), "mortality_missing": n-len(mortality),
            "mortality": rate, "mortality_ci_low": low, "mortality_ci_high": high,
            "admission_diagnosis_n": len(diagnosis), "admission_diagnosis_missing": n-len(diagnosis),
            "apache_iva_n": len(scores), "apache_iva_missing": n-len(scores),
            "apache_iva_q1": q1, "apache_iva_median": median, "apache_iva_q3": q3,
            "icd_n": len(valid_organs), "icd_missing": n-len(valid_organs),
            "icd_no_organ_match": int(hits.eq(0).sum()), "icd_multiple_organ_matches": int(hits.ge(2).sum()),
        })
        for category in diagnosis_categories:
            count = int(diagnosis.eq(category).sum())
            diagnoses.append({
                "cluster": cluster, "category": category, "count": count,
                "denominator": len(diagnosis), "missing": n-len(diagnosis),
                "fraction": count / len(diagnosis) if len(diagnosis) else np.nan,
            })
        for organ in ORGANS:
            count = int(valid_organs[organ].sum())
            rate, low, high = proportion(count, len(valid_organs))
            organs.append({
                "cluster": cluster, "organ": organ, "count": count,
                "denominator": len(valid_organs), "missing": n-len(valid_organs),
                "fraction": rate, "ci_low": low, "ci_high": high,
            })
    return tuple(pd.DataFrame(rows) for rows in (summary, diagnoses, organs))


def draw_intervals(axis, row, x, measure, low, high, color):
    if pd.notna(row[measure]):
        value = row[measure]
        axis.errorbar(
            x, 100 * value, yerr=[[100 * max(0, value-row[low])], [100 * max(0, row[high]-value)]],
            fmt="o", color=color, capsize=3,
        )


def plot_profile(
    frame, summary, diagnosis, organs, categories, score_limits, title, output,
) -> None:
    figure, ((mortality, mix), (apache, icd)) = plt.subplots(
        2, 2, figsize=(14, 10), constrained_layout=True,
    )
    figure.suptitle(title)
    clusters = summary.cluster.tolist()
    names = ["Overall", *(f"Cluster {cluster}" for cluster in clusters[1:])]
    colors = ["#555555", *(cluster_color(int(cluster)) for cluster in clusters[1:])]
    positions = np.arange(len(clusters))

    baseline = summary.iloc[0].mortality
    if pd.notna(baseline):
        mortality.axhline(100 * baseline, color="#777777", linestyle="--", label="Overall")
    for pos, (_, row), color in zip(positions, summary.iterrows(), colors):
        draw_intervals(mortality, row, pos, "mortality", "mortality_ci_low", "mortality_ci_high", color)
    mortality.set(
        title="A. Hospital mortality", ylabel="Deaths (%)", ylim=(0, 100),
        xticks=positions, xticklabels=[
            f"{name}\n{d}/{n}" for name, d, n in zip(names, summary.deaths, summary.mortality_n)
        ],
    )

    fractions = diagnosis.pivot(index="cluster", columns="category", values="fraction")
    fractions = fractions.reindex(index=clusters, columns=categories).fillna(0)
    bottom = np.zeros(len(clusters))
    palette = plt.get_cmap("tab20")
    for i, category in enumerate(categories):
        values = 100 * fractions[category].to_numpy()
        mix.bar(positions, values, bottom=bottom, color=PALETTE.get(category, palette(i % 20)), label=category)
        bottom += values
    mix.set(
        title="B. ICU admission diagnosis", ylabel="Among documented diagnoses (%)",
        ylim=(0, 100), xticks=positions, xticklabels=[
            f"{name}\nn={n}" for name, n in zip(names, summary.admission_diagnosis_n)
        ],
    )
    mix.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=3, fontsize=8, frameon=False)

    samples = [frame.apache_iva_score.dropna()]
    samples.extend(frame.loc[frame.cluster.eq(int(cluster)), "apache_iva_score"].dropna() for cluster in clusters[1:])
    boxes = apache.boxplot(samples, positions=positions, patch_artist=True, showfliers=False)
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(.35)
    apache.set(
        title="C. APACHE IVa severity", ylabel="APACHE IVa score", ylim=score_limits,
        xticks=positions, xticklabels=[f"{name}\nn={n}" for name, n in zip(names, summary.apache_iva_n)],
    )

    for offset, organ, color in zip((-.22, 0, .22), ORGANS, ("#d7191c", "#aa7300", "#008455")):
        icd.plot([], [], marker="o", linestyle="none", color=color, label=organ.title())
        rows = organs.loc[organs.organ.eq(organ)].set_index("cluster").reindex(clusters)
        for pos, (_, row) in zip(positions, rows.iterrows()):
            draw_intervals(icd, row, pos+offset, "fraction", "ci_low", "ci_high", color)
    icd.set(
        title="D. ICD organ diagnoses", ylabel="Stays with matching ICD codes (%)",
        ylim=(0, 100), xticks=positions, xticklabels=[
            f"{name}\nn={n}" for name, n in zip(names, summary.icd_n)
        ],
    )
    icd.legend(frameon=False, ncols=3)
    for axis in (mortality, mix, apache, icd):
        axis.axvspan(-.5, .5, color="#ffdfb7", alpha=.45, zorder=0)
        for position in positions[2::2]:
            axis.axvspan(position - .5, position + .5, color="#dceaf7", alpha=.45, zorder=0)
        axis.set_xlim(-.5, len(positions) - .5)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelsize=8)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_overview(profiles, output: Path) -> None:
    figure, (mortality, apache) = plt.subplots(1, 2, figsize=(13, 6), sharey=True, layout="constrained")
    for position, (title, summary) in enumerate(profiles):
        overall = summary.iloc[0]
        groups = summary.iloc[1:]
        offsets = np.linspace(-.23, .23, len(groups))
        for offset, row in zip(offsets, groups.itertuples()):
            color = cluster_color(int(row.cluster))
            mortality.scatter(100 * row.mortality, position+offset, color=color)
            apache.scatter(row.apache_iva_median, position+offset, color=color)
    mortality.axvline(100 * overall.mortality, color="#777777", linestyle="--", label="Overall")
    apache.axvline(overall.apache_iva_median, color="#777777", linestyle="--", label="Overall")
    mortality.set(xlabel="Hospital mortality (%)", xlim=(0, 100))
    apache.set(xlabel="Median APACHE IVa score")
    mortality.set_yticks(range(len(profiles)), [name for name, _ in profiles])
    mortality.invert_yaxis()
    for axis in (mortality, apache):
        axis.grid(axis="x", alpha=.2)
        axis.legend(frameon=False)
    figure.suptitle("Clinical profiles of the nine finalists")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--eicu-root", type=Path, default=PATIENT_PATH.parent)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--mapping", type=Path, help="Admission diagnosis CSV to review or use")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-mapping", action="store_true", help="Write a mapping draft and stop")
    modes.add_argument("--complete-mapping", action="store_true", help="Fill blank draft categories and stop")
    args = parser.parse_args()
    output = args.output_root or args.results_root / "clinical_validation"
    mapping_path = args.mapping or output / "admission_diagnosis_mapping.csv"

    solutions = list(finalist_paths(args.results_root))
    labels = [read_stays(source, ["cluster"]).cluster for source, *_ in solutions]
    cohort = labels[0].index
    for label, (source, *_, k) in zip(labels, solutions):
        if len(label) != len(cohort) or not cohort.isin(label.index).all():
            raise ValueError(f"ICU stay cohort differs in {source}")
        if label.isna().any() or label.nunique() != k:
            raise ValueError(f"Expected {k} nonmissing clusters in {source}")

    patient = read_stays(args.eicu_root / "patient.csv", [
        "hospitaldischargestatus", "apacheadmissiondx",
    ])
    if not cohort.isin(patient.index).all():
        raise ValueError("Some cohort ICU stays are absent from patient.csv")
    patient = patient.loc[cohort]
    patient["apacheadmissiondx"] = patient.apacheadmissiondx.str.strip().replace("", np.nan)

    if args.prepare_mapping:
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_mapping(patient.apacheadmissiondx, mapping_path)
        print(f"Review diagnosis categories in {mapping_path}")
        return

    if args.complete_mapping:
        count = complete_mapping(mapping_path)
        load_mapping(mapping_path, patient.apacheadmissiondx)
        print(f"Filled {count} blank categories in {mapping_path}")
        return

    mapping = load_mapping(mapping_path, patient.apacheadmissiondx)
    clinical = clinical_measures(
        patient, args.eicu_root / "apachePatientResult.csv", args.results_root.parent / "data/icd_by_stay.csv",
        mapping,
    )
    categories = clinical.admission_diagnosis.value_counts().index.tolist()
    scores = clinical.apache_iva_score.dropna()
    score_limits = (scores.min() - 2, scores.max() + 2)
    output.mkdir(parents=True, exist_ok=True)
    manifest, profiles = [], []
    for (source, relative, model, distance, method, rank, k), label in zip(solutions, labels):
        destination = output / relative
        destination.mkdir(parents=True, exist_ok=True)
        frame = clinical.assign(cluster=label)
        summary, diagnosis, organs = summarize(frame, categories)
        observed = frame.dropna(subset=["admission_diagnosis"])
        ami = adjusted_mutual_info_score(observed.cluster, observed.admission_diagnosis) if len(observed) else np.nan
        title = f"{model.upper()} · {distance.title()} · {method.replace('_', ' ').title()} · k={k}"
        plot_profile(frame, summary, diagnosis, organs, categories, score_limits, title, destination / "clinical_profile.png")
        summary.to_csv(destination / "cluster_summary.csv", index=False)
        diagnosis.to_csv(destination / "admission_diagnosis.csv", index=False)
        organs.to_csv(destination / "icd_organ_diagnosis.csv", index=False)
        profiles.append((title, summary))
        manifest.append({
            "model": model, "distance": distance, "method": method, "candidate_rank": rank,
            "k": k, "labels_path": str(source.resolve()), "output_path": str(relative),
            "stays": len(frame), "admission_diagnosis_n": len(observed), "admission_diagnosis_ami": ami,
            "admission_diagnosis_mapping": str(mapping_path.resolve()),
        })
    pd.DataFrame(manifest).to_csv(output / "solution_manifest.csv", index=False)
    plot_overview(profiles, output / "clinical_validation_overview.png")


if __name__ == "__main__":
    main()
