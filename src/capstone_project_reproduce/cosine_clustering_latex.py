"""Update the Cosine section of the formatted LaTeX clustering report."""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .clustering2 import RESULTS_ROOT, as_bool, model_label, read_primary_models
from .clustering_comparison_latex import ARI, MIN_GROUP, SILHOUETTE, cells, grade, latex
from .cosine_patient_clustering import ROOT_NAME, candidate_file

MARKER = "% Cosine distance based"
END = r"\end{document}"
METHODS = {
    "spherical_kmeans": "Spherical K-means",
    "kmedoids": "K-medoids",
    "spectral": "Spectral",
    "hdbscan": "HDBSCAN",
}


def load_rows(folder, method):
    table = pd.read_csv(candidate_file(folder, method))
    selected = table.loc[as_bool(table.selected)].sort_values("candidate_rank").copy()
    selected["k"] = selected["cluster_count" if method == "hdbscan" else "k"].astype(int)
    selected["candidate_rank"] = selected.candidate_rank.astype(int)
    stability = pd.read_csv(folder / "common_subsample_stability_summary.csv").rename(
        columns={"subsample_ari_median": "common_ari_median"},
    ).astype({"k": int, "candidate_rank": int})
    selected = selected.merge(stability, on=["k", "candidate_rank"], validate="one_to_one",
                              how="left", indicator=True, suffixes=("", "_common"))
    if not selected["_merge"].eq("both").all():
        raise ValueError(f"Missing common-subsample results in {folder}")
    baseline = pd.read_csv(folder / "euclidean_candidates_cosine_silhouette.csv")
    return selected.to_dict("records"), baseline.to_dict("records")


def number(value, digits=3):
    return f"{value:.{digits}f}" if math.isfinite(value) else "N/A"


PRIMARY = r"\cellcolor{cand1bg}"
GRADES = {"good", "normal", "bad"}


def raw_cells(values):
    return " & ".join(values) + r" \\"


def tabular(caption, headers, alignment, rows, spacing="5.5pt"):
    return [
        r"\begin{table}[H]", r"\centering", r"\small",
        rf"\setlength{{\tabcolsep}}{{{spacing}}}",
        rf"\caption{{{caption}}}", rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}",
        r"\toprule", *headers, r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]


def quality_thresholds():
    bounds = [
        tuple(f"{value:.2f}" for value in ARI),
        tuple(f"{value:.2f}" for value in SILHOUETTE),
        tuple(latex(f"{value:.0%}") for value in MIN_GROUP),
    ]
    rules = {
        "good": lambda low, high: rf"$\geq {high}$",
        "normal": lambda low, high: rf"$[{low}, {high})$",
        "bad": lambda low, high: rf"$<{low}$",
    }
    lines = tabular(
        "Cosine quality thresholds.",
        [raw_cells(["Grade", "Stability ARI", "Cosine Silhouette", r"Min.\ group share"])],
        "lccc",
        [raw_cells([rf"\grade{{{tier}}}", *(rule(*pair) for pair in bounds)])
         for tier, rule in rules.items()],
    )
    # Keep the cross-metric comparison numbered Table 8.
    return [line.replace(r"\caption{", r"\caption*{") for line in lines]


SELECTION_NOTE = (
    r"\par\smallskip\noindent\textbf{Selection statistics.} "
    r"Seed-pair ARI, eigengap, and coverage-weighted ARI are compared within each "
    r"method and model. These selection statistics have no fixed grading cutoffs. "
    r"Coverage is reported alongside HDBSCAN results."
)


def detail_rows(label, candidates):
    if not candidates:
        return [raw_cells([label, r"\multicolumn{7}{c}{\emph{No eligible candidate}}"])]
    lines = [rf"\multirow{{2}}{{*}}{{{label}}}"]
    for rank, k, quality, values, precision in candidates:
        background = PRIMARY if rank == 1 else ""
        quality_cell = rf"\grade{{{quality}}}" if quality in GRADES else latex(quality)
        metrics = []
        for column, (value, digits) in enumerate(zip(values, precision)):
            shown = number(value, digits)
            if len(candidates) == 2 and math.isfinite(value):
                other = candidates[1 if rank == 1 else 0][3][column]
                if math.isfinite(other) and value > other:
                    shown = rf"\textbf{{{shown}}}"
            metrics.append(background + shown)
        lines.append(raw_cells(["", f"{background}{rank}", f"{background}{k}", quality_cell, *metrics]))
    if len(candidates) == 1:
        lines.append(raw_cells(["", r"\multicolumn{7}{c}{\emph{No second candidate}}"]))
    return lines


def render(results):
    data = {}
    models = read_primary_models(results)
    for model in ("cpd", "nncpd"):
        primary = models.loc[models.method.eq(model)]
        if len(primary) != 1:
            raise ValueError(f"Expected one overall primary {model} model")
        name = model_label(primary.iloc[0])
        root = results / ROOT_NAME / "Algorithm_based"
        data[model] = {method: load_rows(root / method / name, method) for method in METHODS}

    overview, details, baselines, coverage = [], {"cpd": [], "nncpd": []}, [], []
    for method, label in METHODS.items():
        overview_row = [latex(label)]
        for model, by_method in data.items():
            rows, baseline = by_method[method]
            candidates, grades = [], []
            for row in rows:
                k = str(row["k"])
                silhouette = "silhouette_assigned" if method == "hdbscan" else "silhouette"
                quality = grade(row, silhouette)
                grades.append(rf"\kcell{{{k}}}{{{quality}}}" if quality in GRADES
                              else latex(f"{k} ({quality})"))
                field = {
                    "spherical_kmeans": "pairwise_ari_median", "kmedoids": "pairwise_ari_median",
                    "spectral": "eigengap", "hdbscan": "weighted_ari_median",
                }[method]
                candidates.append((
                    row["candidate_rank"], k, quality,
                    [row[field], row["common_ari_median"], row[silhouette],
                     100 * row["smallest_cluster_fraction"]],
                    [4 if method == "spectral" else 3, 3, 3, 2],
                ))
                if method == "hdbscan":
                    coverage.append(f"{model.upper()} k={k}: {row['noise_fraction']:.1%} "
                                    f"unassigned, {row['shared_assigned_fraction_median']:.1%} shared")
            if details[model]:
                details[model].append(r"\addlinespace")
            details[model].extend(detail_rows(latex(label), candidates))
            if grades:
                overview_row.extend((grades + ["--"])[:2])
            else:
                overview_row.append(r"\multicolumn{2}{c}{\emph{No eligible candidate}}")
            for row in baseline:
                baseline_label = "K-means" if method == "spherical_kmeans" else label
                baselines.append([baseline_label, model.upper(), str(row["k"]),
                                  number(row["cosine_silhouette"]), f"{row['assigned_fraction']:.1%}"])
        overview.append(raw_cells(overview_row))

    lines = [MARKER, r"\clearpage", r"\section*{Cosine distance based clustering}"]
    lines.extend(tabular(
        "Selected Cosine candidates.",
        [r" & \multicolumn{2}{c}{CPD} & \multicolumn{2}{c}{NNCPD} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Method & \cellcolor{cand1bg}Cand.\ 1 & Cand.\ 2 & \cellcolor{cand1bg}Cand.\ 1 & Cand.\ 2 \\"],
        "lcccc", overview, "6.5pt",
    ))
    for model, rows in details.items():
        lines.extend(tabular(
            f"Cosine candidate metrics for {model.upper()}. "
            r"Blue cells mark Cand.\ 1. \textbf{Bold} marks the higher metric within each method.",
            [r"Method & Cand. & $k$ & Grade & Sel.\ stat. & ARI & Silhouette & Min.\ group (\%) \\"],
            "lcccrccc", rows,
        ))
    lines.extend(quality_thresholds())
    lines.extend([
        r"\noindent\textbf{Selection statistic.} Spherical K-means reports median seed-pair ARI,",
        r"K-medoids reports median seed-pair ARI, Spectral reports eigengap, and HDBSCAN reports",
        r"median coverage-weighted ARI. Candidate ranking follows each method's original priorities.",
        r"\par\smallskip\noindent\textbf{Evaluation.} Silhouette uses Cosine distance.",
        r"The 0.25 and 0.50 cutoffs are provisional project conventions for this section.",
        r"Grades use the same formula as the Euclidean section. Stability ARI is the median",
        r"over 30 common 80\% subsamples. HDBSCAN Silhouette uses assigned patients;",
        r"its stability ARI uses patients assigned in both runs.",
    ])
    if coverage:
        lines.append(r"\par\smallskip\noindent\textbf{HDBSCAN coverage.} "
                     + "; ".join(coverage).replace("%", r"\%") + ".")
    lines.append(SELECTION_NOTE)
    if baselines:
        lines.extend(tabular(
            "Cosine Silhouette of existing Euclidean candidates.",
            [cells(["Method", "Model", "k", "Cosine Silhouette", "Assigned"])],
            "lccrr", [cells(row) for row in baselines],
        ))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--report", type=Path, default=Path("docs/clustering_comparison.tex"))
    args = parser.parse_args()
    document = args.report.read_text()
    before_end, separator, tail = document.partition(END)
    if not separator or document.count(END) != 1:
        raise ValueError("Expected exactly one end-of-document command")
    prefix, _, _ = before_end.partition(MARKER)
    content = prefix + render(args.results_root) + END + tail
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.report.parent, delete=False) as handle:
        handle.write(content)
    temporary = Path(handle.name)
    temporary.chmod(args.report.stat().st_mode & 0o777)
    temporary.replace(args.report)
    print(f"Updated {args.report}")


if __name__ == "__main__":
    main()
