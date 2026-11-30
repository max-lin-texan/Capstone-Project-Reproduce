"""Screen new candidates and update the numeric rows of the latest LaTeX report."""

import argparse
from dataclasses import dataclass
from itertools import groupby
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd

from .clustering2 import RESULTS_ROOT, as_bool, load_factors, model_label
from .clustering_comparison_latex import ARI, MIN_GROUP, SILHOUETTE, latex, tier
from .clustering_repeats import SEEDS
from .cosine_patient_clustering import write_euclidean_baseline
from .rerun_clustering_30 import DISTANCES, MODELS, SOURCES, primary, tree

METHODS = {
    "euclidean": ("Ward", "K-means", "Mean Shift", "Spectral", "K-medoids",
                  "HDBSCAN", "GMM", "Bayesian GMM"),
    "cosine": ("Spherical K-means", "K-medoids", "Spectral", "HDBSCAN"),
}
COSINE_DIR = {
    "Spherical K-means": "spherical_kmeans", "K-medoids": "kmedoids",
    "Spectral": "spectral", "HDBSCAN": "hdbscan",
}
BLUE = r"\cellcolor{cand1bg}"
END = r"\end{document}"


@dataclass(frozen=True)
class Candidate:
    model: str
    distance: str
    method: str
    rank: int
    k: int
    selection: str
    ari: float
    silhouette: float
    minimum: float
    coverage: float
    shared: float
    valid: int

    @property
    def score(self):
        if not all(math.isfinite(x) for x in self.vector):
            return math.nan
        return (2 * tier(self.ari, ARI) + tier(self.silhouette, SILHOUETTE)
                + tier(self.minimum, MIN_GROUP)) / 4

    @property
    def grade(self):
        return "not assessed" if math.isnan(self.score) else (
            "good" if self.score >= 2.5 else "normal" if self.score >= 1.5 else "bad"
        )

    @property
    def vector(self):
        return self.ari, self.silhouette, self.minimum

    @property
    def failed(self):
        return [name for name, value, low in zip(
            ("ARI", "Sil.", "Min.", "Cov."), (*self.vector, self.coverage), (.65, .25, .01, .90),
        ) if not math.isfinite(value) or value < low]

    @property
    def group(self):
        return self.model, self.distance, self.method

    @property
    def name(self):
        return "Ward (Hierarchical)" if self.method == "Ward" else self.method


def rounded(value, places, scale=1):
    return float(f"{value * scale:.{places}f}") / scale


def collect(stage, models):
    candidates = []
    for distance in DISTANCES:
        for decomposition, model in models.items():
            name = model_label(model)
            for method in METHODS[distance]:
                path, filename, key = (SOURCES[method] if distance == "euclidean" else
                    (f"Algorithm_based/{COSINE_DIR[method]}",
                     "cut_metrics_comparison.csv" if method == "Spherical K-means" else "candidate_metrics.csv",
                     "cluster_count" if method == "HDBSCAN" else "k"))
                source = tree(stage, distance) / path / name / filename
                raw = pd.read_csv(source)
                chosen = raw.loc[as_bool(raw.selected)].sort_values("candidate_rank")
                common = pd.read_csv(source.with_name("common_subsample_stability_summary.csv"))
                repeats = pd.read_csv(source.with_name("common_subsample_stability.csv"))
                if len(common) != len(chosen) or len(repeats) != len(SEEDS) * len(chosen):
                    raise ValueError(f"Incomplete repeat artifacts in {source.parent}")
                common = common.set_index(["k", "candidate_rank"], verify_integrity=True)
                for row in chosen.to_dict("records"):
                    k, rank = int(row[key]), int(row["candidate_rank"])
                    history = repeats.loc[repeats.k.eq(k) & repeats.candidate_rank.eq(rank)]
                    if sorted(history.sample_seed) != list(SEEDS):
                        raise ValueError(f"Incorrect seeds for {source}, k={k}")
                    status = common.loc[k, rank]
                    valid = int(status.valid_subsamples)
                    if valid != history.adjusted_rand_index.count():
                        raise ValueError(f"Inconsistent valid ARI count for {source}, k={k}")
                    if valid == 0:
                        ari = math.nan
                    else:
                        ari = rounded(status.subsample_ari_median, 3)
                    selection = "--"
                    if method == "Ward":
                        selection = f"{row['merge_height_gap']:.2f}"
                    elif method == "Spectral":
                        selection = f"{row['eigengap']:.4f}"
                    elif method == "GMM":
                        selection = f"{row['bic']:.2f} ({row['delta_bic']:.2f})"
                    elif distance == "cosine":
                        field = "weighted_ari_median" if method == "HDBSCAN" else "pairwise_ari_median"
                        selection = f"{row[field]:.3f}"
                    silhouette_key = {"Mean Shift": "silhouette_sampled",
                                      "HDBSCAN": "silhouette_assigned"}.get(method, "silhouette")
                    candidates.append(Candidate(
                        decomposition, distance, method, rank, k, selection, ari,
                        rounded(row[silhouette_key], 3),
                        rounded(row["smallest_cluster_fraction"], 2, 100),
                        rounded(1 - row.get("noise_fraction", 0), 1, 100),
                        status.shared_assigned_fraction_median, valid,
                    ))
    return candidates


@dataclass
class Screening:
    eligible: list
    quality: list
    pareto: list
    finalists: list
    dominated: dict
    messages: list


def screen(candidates):
    eligible = [c for c in candidates if not c.failed]
    quality = [c for c in eligible if c.grade == "good"]
    dominated = {}
    for candidate in quality:
        peers = [other.k for other in quality if other.group == candidate.group
                 and all(x >= y for x, y in zip(other.vector[:2], candidate.vector[:2]))
                 and any(x > y for x, y in zip(other.vector[:2], candidate.vector[:2]))]
        if peers:
            dominated[candidate] = sorted(peers)
    pareto = [c for c in quality if c not in dominated]
    finalists, messages = list(pareto), []
    for model in MODELS:
        included = [c for c in finalists if c.model == model]
        if len(included) >= 2:
            messages.append(f"{model.upper()}: {len(included)}; no restoration needed.")
            continue
        removed = sorted((c for c in dominated if c.model == model),
                         key=lambda c: (-c.score, -c.ari, c.method, c.k))
        restored = []
        for _, tied in groupby(removed, key=lambda c: (c.score, c.ari)):
            group = list(tied)
            finalists.extend(group)
            restored.extend(group)
            if len(included) + len(restored) >= 2:
                break
        available = len(included) + len(restored)
        if restored:
            names = ", ".join(f"{c.name} ({c.distance.title()}, k={c.k})" for c in restored)
            messages.append(f"{model.upper()}: restored {names}.")
        if available < 2:
            messages.append(f"{model.upper()}: only {available} passed quality screening; revisit configurations.")
    return Screening(eligible, quality, pareto, finalists, dominated, messages)


def raw(values):
    return " & ".join(values) + r" \\"


def value(x, places=3, scale=1):
    return f"{x * scale:.{places}f}" if math.isfinite(x) else "--"


def metric_cells(candidate, peers):
    blue = BLUE if candidate.rank == 1 else ""
    quality = (rf"\grade{{{candidate.grade}}}" if candidate.grade != "not assessed"
               else r"\emph{not assessed}")
    values = [value(candidate.ari), value(candidate.silhouette), value(candidate.minimum, 2, 100)]
    for i, metric in enumerate(candidate.vector):
        if any(math.isfinite(other.vector[i]) and metric > other.vector[i]
               for other in peers if other != candidate):
            values[i] = rf"\textbf{{{values[i]}}}"
    return [blue + str(candidate.rank), blue + str(candidate.k), quality,
            blue + candidate.selection, *(blue + v for v in values),
            value(candidate.coverage, 1, 100), value(candidate.score, 2),
            r"\failflag" if candidate.failed else r"\passflag"]


def summary_cells(rows):
    if not rows:
        return [r"\multicolumn{2}{c}{\emph{no candidate}}"]
    result = []
    for candidate in rows:
        k = str(candidate.k) + (r"\textsuperscript{*}" if candidate.failed else "")
        result.append(rf"\kcell{{{k}}}{{{candidate.grade}}}" if candidate.grade != "not assessed"
                      else k + r" (\emph{not assessed})")
    return (result + ["--"])[:2]


def replace_rows(document, anchor, rows):
    # Preserve every preamble, caption, label, column definition, and rule in the live template.
    position = document.index(anchor)
    start = document.index(r"\midrule", position) + len(r"\midrule")
    end = document.index(r"\bottomrule", start)
    return document[:start] + "\n" + "\n".join(rows) + "\n" + document[end:]


def render(document, candidates):
    screened = screen(candidates)
    for distance, short in (("euclidean", "euc"), ("cosine", "cos")):
        summary = []
        details = {model: [] for model in MODELS}
        for method in METHODS[distance]:
            display = latex("Ward (Hierarchical)" if method == "Ward" else method)
            overview = [display]
            for model in MODELS:
                rows = sorted((c for c in candidates if c.group == (model, distance, method)),
                              key=lambda c: c.rank)
                overview.extend(summary_cells(rows))
                body = details[model]
                if body:
                    body.append(r"\addlinespace")
                if rows:
                    body.append(rf"\multirow{{2}}{{*}}{{{display}}}")
                    body.extend(raw(["", *metric_cells(candidate, rows)]) for candidate in rows)
                    if len(rows) == 1:
                        body.append(raw(["", r"\multicolumn{10}{c}{\emph{No second candidate}}"]))
                else:
                    body.append(raw([display, r"\multicolumn{10}{c}{\emph{No candidate from internal selection}}"]))
            summary.append(raw(overview))
        document = replace_rows(document, rf"\label{{tab:{short}_summary}}", summary)
        for model, rows in details.items():
            document = replace_rows(document, rf"\label{{tab:{short}_{model}}}", rows)

    def stage_rows(items):
        rows = [raw([c.model.upper(), c.distance.title(), latex(c.name), str(c.k), reason])
                for c, reason in items]
        return rows or [raw([r"\multicolumn{5}{c}{\emph{None}}"])]

    document = replace_rows(document, r"\subsection*{Step 1. Eligibility Screening}",
                            stage_rows((c, ", ".join(c.failed)) for c in candidates if c.failed))
    document = replace_rows(document, r"\subsection*{Step 2. Quality Screening}",
                            stage_rows((c, value(c.score, 2)) for c in screened.eligible if c not in screened.quality))
    document = replace_rows(document, r"\subsection*{Step 3. Within-method Pareto Screening}",
                            stage_rows((c, r"Dominated by $k=" + ",".join(map(str, ks)) + "$")
                                       for c, ks in screened.dominated.items()))
    remaining = iter((f"{len(screened.eligible)} of {len(candidates)}",
                      str(len(screened.quality)), str(len(screened.pareto))))
    document, replacements = re.subn(r"(\\noindent Remaining: \\textbf\{)[^}]+(\})",
                                    lambda m: m[1] + next(remaining) + m[2], document)
    if replacements != 3:
        raise ValueError("Expected three screening count statements")
    document, matches = re.subn(r"\\noindent CPD: [^\n]*(?=\n\\begin\{table\})",
                                lambda _: r"\noindent " + latex(" ".join(screened.messages)), document)
    if matches != 1:
        raise ValueError("Expected the minimum count statement")
    summary = [
        raw([name, *(str(sum(c.model == model for c in rows)) for model in MODELS), str(len(rows))])
        for name, rows in zip(("Original", "Eligibility", "Quality", "Pareto", "Minimum count"),
                              (candidates, screened.eligible, screened.quality, screened.pareto, screened.finalists))
    ]
    document = replace_rows(document, r"\caption{Candidate counts after each screening stage.}", summary)
    final = []
    for model in MODELS:
        current = [c for c in screened.finalists if c.model == model]
        if final:
            final.append(r"\midrule")
        if not current:
            final.append(raw([model.upper(), r"\multicolumn{12}{c}{\emph{No candidate passed}}"]))
        for i, c in enumerate(current):
            peers = [other for other in candidates if other.group == c.group]
            group_label = rf"\multirow{{{len(current)}}}{{*}}{{{model.upper()}}}" if i == 0 else ""
            final.append(raw([group_label, latex(c.name), c.distance.title(), *metric_cells(c, peers)]))
    document = replace_rows(document, r"\label{tab:selected_solutions}", final)
    document = document.replace("five common", f"{len(SEEDS)} common").replace("42--46", "42--71")
    document = document.replace("Minimum seed-pair ARI", "Median seed-pair ARI")
    return update_coverage(document, candidates)


def update_coverage(document, candidates):
    for distance in DISTANCES:
        for model in MODELS:
            coverage = [c for c in candidates if c.group == (model, distance, "HDBSCAN")]
            items = [
                f"k={c.k}: {1-c.coverage:.1%} unassigned, "
                + (f"{c.shared:.1%} shared" if math.isfinite(c.shared) else "shared coverage unavailable")
                for c in coverage
            ]
            if not items:
                items = ["no candidate"]
            if distance == "cosine":
                pattern = rf"(?m)^(  \\item \\textbf\{{{model.upper()}:\}}).*$"
                document, count = re.subn(pattern, lambda m: m[1] + " " + latex("; ".join(items)) + ".",
                                          document)
                if count != 1:
                    raise ValueError(f"Expected one Cosine HDBSCAN coverage note for {model}")
        if distance == "euclidean":
            all_coverage = [
                f"{c.model.upper()} k={c.k}: {1-c.coverage:.1%} unassigned, {c.shared:.1%} shared"
                for c in candidates if c.distance == distance and c.method == "HDBSCAN"
            ]
            pattern = r"(?m)^(\\textbf\{\\textsuperscript\{\\dag\} Special Note on HDBSCAN \(Euclidean\):\}).*$"
            document, count = re.subn(pattern, lambda m: m[1] + " Shared coverage uses patients "
                                      "assigned in both runs. " + latex("; ".join(all_coverage)
                                      or "No eligible HDBSCAN candidate") + ".", document)
            if count != 1:
                raise ValueError("Expected one Euclidean HDBSCAN coverage note")
    return document


def prepare_baselines(stage, results, models):
    for model in models.values():
        name = model_label(model)
        ids, _, values = load_factors(results, model)
        for directory in COSINE_DIR.values():
            output = tree(stage, "cosine") / "Algorithm_based" / directory / name
            write_euclidean_baseline(directory, results, name, output, ids, values,
                                     euclidean_root=tree(stage, "euclidean"))
    kmeans = tree(stage, "euclidean") / "Algorithm_based" / "kmeans"
    pd.concat([pd.read_csv(kmeans / model_label(model) / "fixed_k_seed_stability.csv")
               for model in models.values()], ignore_index=True).to_csv(
        kmeans / "fixed_k_seed_stability.csv", index=False,
    )


def publish(stage, results, report, original, updated):
    backup = stage / "previous_results"
    swapped = []
    with NamedTemporaryFile(mode="w", dir=report.parent, encoding="utf-8", delete=False) as handle:
        handle.write(updated)
    temporary = Path(handle.name)
    try:
        temporary.chmod(report.stat().st_mode & 0o777)
        for distance in DISTANCES:
            staged = tree(stage, distance)
            for new in sorted(staged.glob("*/*")):
                relative = new.relative_to(stage)
                current = results / relative
                previous = backup / relative
                current.parent.mkdir(parents=True, exist_ok=True)
                if current.exists():
                    previous.parent.mkdir(parents=True, exist_ok=True)
                    current.rename(previous)
                swapped.append((new, current, previous))
                new.rename(current)
        if report.read_text() != original:
            raise RuntimeError("The LaTeX report changed during publication; rerun with the latest file")
        temporary.replace(report)
    except BaseException:
        for new, current, previous in reversed(swapped):
            if current.exists():
                current.rename(new)
            if previous.exists():
                previous.rename(current)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--report", type=Path, default=Path("docs/clustering_comparison.tex"))
    args = parser.parse_args()
    models = {decomposition: primary(args.results_root, decomposition) for decomposition in MODELS}
    original = args.report.read_text()
    candidates = collect(args.stage, models)
    if original.count(END) != 1:
        raise ValueError("Expected the standalone clustering report")
    updated = render(original, candidates)
    prepare_baselines(args.stage, args.results_root, models)
    finalists = screen(candidates).finalists
    pd.DataFrame([{
        "model": c.model, "distance": c.distance, "method": c.method, "candidate_rank": c.rank,
        "k": c.k, "ari": c.ari, "silhouette": c.silhouette, "minimum_group_fraction": c.minimum,
        "coverage": c.coverage, "score": c.score,
    } for c in finalists], columns=[
        "model", "distance", "method", "candidate_rank", "k", "ari", "silhouette",
        "minimum_group_fraction", "coverage", "score",
    ]).to_csv(args.stage / "selected_clustering_solutions.csv", index=False)
    publish(args.stage, args.results_root, args.report, original, updated)
    for c in finalists:
        print(f"{c.model.upper()} {c.distance} {c.method} k={c.k}, score={c.score:.2f}")
    print(f"Updated {args.report}; previous results in {args.stage / 'previous_results'}")


if __name__ == "__main__":
    main()
