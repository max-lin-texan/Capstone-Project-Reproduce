"""Build the LaTeX comparison tables from the saved clustering results."""

import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .clustering2 import RESULTS_ROOT, as_bool, model_label, read_primary_models

ARI = (0.65, 0.80)
SILHOUETTE = (0.25, 0.50)
MIN_GROUP = (0.01, 0.05)
COVERAGE = (0.50, 0.80)

# Display metrics follow the method-specific ranking and diagnostics.
METHODS = (
    ("Ward", "Algorithm_based/hierarchical", "ward/cut_candidates.csv", "cluster_count",
     ("Merge gap", "merge_height_gap"), ("Silhouette", "silhouette"), ("Min. group", "smallest_cluster_fraction"),
     "subsample_ari_median", "silhouette"),
    ("K-means", "Algorithm_based/kmeans", "cut_metrics_comparison.csv", "k",
     ("Median subsample ARI", "common_ari_median"), ("Silhouette", "silhouette"), ("Min. group", "smallest_cluster_fraction"),
     "pairwise_ari_median", "silhouette"),
    ("Mean Shift", "Algorithm_based/mean_shift", "bandwidth_summary.csv", "cluster_count",
     ("Median subsample ARI", "common_ari_median"), ("Sampled Silhouette", "silhouette_sampled"),
     ("Min. group", "smallest_cluster_fraction"), "subsample_ari_median", "silhouette_sampled"),
    ("Spectral", "Algorithm_based/spectral", "candidate_metrics.csv", "k",
     ("Eigengap", "eigengap"), ("Median subsample ARI", "common_ari_median"), ("Silhouette", "silhouette"),
     "subsample_ari_median", "silhouette"),
    ("K-medoids", "Algorithm_based/kmedoids", "candidate_metrics.csv", "k",
     ("Median subsample ARI", "common_ari_median"), ("Silhouette", "silhouette"),
     ("Min. group", "smallest_cluster_fraction"), "pairwise_ari_median", "silhouette"),
    ("HDBSCAN", "Algorithm_based/hdbscan", "candidate_metrics.csv", "cluster_count",
     ("Median shared-assignment ARI", "common_ari_median"), ("Assigned Silhouette", "silhouette_assigned"),
     ("Min. group", "smallest_cluster_fraction"), "ari_shared_assigned_median", "silhouette_assigned"),
    ("GMM", "Model_based/gmm", "candidate_metrics.csv", "k",
     ("BIC (Delta BIC)", "delta_bic"), ("Median subsample ARI", "common_ari_median"), ("Silhouette", "silhouette"),
     "subsample_ari_median", "silhouette"),
    ("Bayesian GMM", "Model_based/bayesian_gmm", "candidate_metrics.csv", "cluster_count",
     ("Median subsample ARI", "common_ari_median"), ("Silhouette", "silhouette"),
     ("Min. group", "smallest_cluster_fraction"), "subsample_ari_median", "silhouette"),
)


def tier(value, bounds):
    low, high = bounds
    return 3 if value >= high else 2 if value >= low else 1


def grade(row, silhouette_key):
    values = [row.get(key, math.nan) for key in ("common_ari_median", silhouette_key, "smallest_cluster_fraction")]
    if not all(math.isfinite(value) for value in values):
        return "not assessed"
    ari, silhouette, size = values
    points = 2 * tier(ari, ARI) + tier(silhouette, SILHOUETTE) + tier(size, MIN_GROUP)
    return "good" if points >= 10 else "normal" if points >= 6 else "bad"


def load_candidates(source, key, method):
    if not source.is_file():
        return [], "Result missing"
    table = pd.read_csv(source)
    selected = table.loc[as_bool(table.selected)].sort_values("candidate_rank").head(2).copy()
    selected["_k"] = selected[key].astype(int)
    selected["candidate_rank"] = selected.candidate_rank.astype(int)
    summary = source.with_name("common_subsample_stability_summary.csv")
    if summary.is_file():
        common = pd.read_csv(summary)[[
            "k", "candidate_rank", "subsample_ari_median", "shared_assigned_fraction_median",
        ]].rename(columns={"k": "_k", "subsample_ari_median": "common_ari_median"})
        common = common.astype({"_k": int, "candidate_rank": int})
        selected = selected.merge(common, on=["_k", "candidate_rank"], how="left",
                                  validate="one_to_one")
    else:
        selected["common_ari_median"] = math.nan
    return selected.to_dict("records"), "No eligible candidate"


def format_metric(row, key):
    if row is None:
        return "N/A"
    value = row.get(key, math.nan)
    if not math.isfinite(value):
        return "N/A"
    if key == "delta_bic":
        bic = row.get("bic", math.nan)
        return f"{bic:.2f} ({value:.2f})" if math.isfinite(bic) else "N/A"
    if key == "smallest_cluster_fraction":
        return f"{value:.2%}"
    digits = 4 if key == "eigengap" else 2 if key == "merge_height_gap" else 3
    return f"{value:.{digits}f}"


def latex(text):
    escapes = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}
    return "".join(escapes.get(character, character) for character in text)


def cells(values):
    return " & ".join(latex(value) for value in values) + r" \\"


def render(results_root):
    primary = read_primary_models(results_root)
    labels = {}
    for method in ("cpd", "nncpd"):
        models = primary.loc[primary.method.eq(method)]
        if len(models) != 1:
            raise ValueError(f"Expected one overall primary {method} model")
        labels[method] = model_label(models.iloc[0])

    lines = [
        r"% Generated from saved clustering results.",
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Selected cluster counts and quality grades.}",
        r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}p{.13\linewidth}*{4}{p{.087\linewidth}}*{3}{p{.139\linewidth}}@{}}",
        r"\hline", cells(["Method", "CPD1", "CPD2", "NNCPD1", "NNCPD2",
                           "Metric 1", "Metric 2", "Metric 3"]), r"\hline",
    ]
    notes = []
    root = results_root / "patient_clustering2"
    for name, path, filename, key, first, second, third, ari_key, silhouette_key in METHODS:
        choices, slots = [], []
        for model, label in labels.items():
            rows, reason = load_candidates(root / path / label / filename, key, name)
            slots.extend((rows + [None, None])[:2])
            choices.extend([f"{row['_k']} ({grade(row, silhouette_key)})" for row in rows])
            choices.extend([reason if not rows else "No second candidate"] * (2 - len(rows)))
            for row in rows:
                details = []
                size = row.get("smallest_cluster_fraction", math.nan)
                if name in {"Spectral", "GMM"} and math.isfinite(size):
                    details.append(f"minimum group {size:.2%}")
                if size < MIN_GROUP[0]:
                    details.append("group below 1%")
                if name == "Ward":
                    details.append(f"subsample ARI {format_metric(row, 'common_ari_median')}")
                if name == "HDBSCAN":
                    coverage = row.get("shared_assigned_fraction_median", math.nan)
                    details.append(f"median shared coverage {coverage:.1%}")
                    if coverage < COVERAGE[1]:
                        details.append("coverage below 80%")
                    details.append(f"shared-assignment ARI {format_metric(row, 'common_ari_median')}")
                if details:
                    notes.append(f"{name} {model.upper()} k={row['_k']}: " + ", ".join(details) + ".")
        metrics = []
        for title, field in (first, second, third):
            values = [format_metric(row, field) for row in slots]
            metrics.append(f"{title}: {values[0]} / {values[1]}; {values[2]} / {values[3]}")
        lines.append(cells([name, *choices, *metrics]))

    lines.extend([
        r"\hline", r"\end{tabular}", r"\end{table}",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Quality thresholds for the comparison.}",
        r"\begin{tabular}{llll}", r"\hline",
        cells(["Grade", "Stability ARI", "Silhouette", "Minimum group share"]), r"\hline",
        r"good & $\geq 0.80$ & $\geq 0.50$ & $\geq 5\%$ \\",
        r"normal & $[0.65,0.80)$ & $[0.25,0.50)$ & $[1\%,5\%)$ \\",
        r"bad & $<0.65$ & $<0.25$ & $<1\%$ \\",
        r"\hline", r"\end{tabular}", r"\end{table}",
        r"\noindent\textbf{Reading the tables.} Metric values follow CPD1 / CPD2; NNCPD1 / NNCPD2.",
        r"Each quality tier is scored 3, 2, or 1. The overall score is $(2\times\mathrm{ARI\ tier}+",
        r"\mathrm{Silhouette\ tier}+\mathrm{minimum\ group\ tier})/4$.",
        r"Scores below 1.5 are bad, scores from 1.5 to below 2.5 are normal, and scores of at least 2.5 are good.",
        r"Minimum group shares use all patients as the denominator.",
        r"Missing quality measures yield \emph{not assessed}. Rankings follow each method's selection rule.",
        r"Stability is median ARI from 30 common 80\% patient subsamples (seeds 42--71), compared with the saved full-cohort labels on matching patients.",
        r"HDBSCAN uses unweighted ARI among patients assigned in both runs, with coverage reported separately.",
        r"Merge gap and eigengap are compared within a model's candidate sweep. Delta BIC uses the lowest BIC as zero.",
        r"ARI and Silhouette thresholds adapt the heuristics of Steinley (2004) and Kaufman and Rousseeuw (1990).",
        r"The minimum group thresholds and coverage warning are project conventions.",
        r"\par\medskip\noindent\textbf{Candidate notes.}",
        *(latex(note) + r"\par" for note in notes),
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=Path("docs/clustering_comparison.tex"))
    args = parser.parse_args()
    content = render(args.results_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
        handle.write(content)
    Path(handle.name).replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
