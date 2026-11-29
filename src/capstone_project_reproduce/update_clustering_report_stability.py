"""Update the existing formatted clustering report with common-subsample ARI."""

import argparse
import math
from pathlib import Path
import re

from .clustering2 import RESULTS_ROOT, model_label, read_primary_models
from .clustering_comparison_latex import METHODS, grade, load_candidates

STABILITY_NOTE = (
    r"  \item \textbf{Stability ARI.} Each candidate was refitted on five common "
    r"80\% patient subsamples (seeds 42--46). ARI compares the refit with the "
    r"saved full-cohort labels on the same sampled patients. The table reports "
    r"the median of the valid ARIs."
)
HDBSCAN_NOTE = (
    r"\textbf{\textsuperscript{\dag} HDBSCAN.} ARI uses patients assigned in both "
    r"runs. Median shared-assignment coverage is"
)


def update(source, results):
    document = source.read_text()
    lines = document.splitlines(keepends=True)
    models = read_primary_models(results)
    labels = {m: model_label(models.loc[models.method.eq(m)].iloc[0]) for m in ("cpd", "nncpd")}
    hdbscan_notes = []
    for name, directory, filename, key, _, _, _, _, silhouette in METHODS:
        display = "Ward (Hierarchical)" if name == "Ward" else name
        candidates = []
        for model, label in labels.items():
            path = results / "patient_clustering2" / directory / label / filename
            summary = path.with_name("common_subsample_stability_summary.csv")
            if not summary.is_file():
                raise FileNotFoundError(summary)
            rows, _ = load_candidates(path, key, name)
            candidates.append(rows)
            if name == "HDBSCAN":
                for row in rows:
                    fraction = row["shared_assigned_fraction_median"]
                    coverage = f"{fraction:.1%}".replace("%", r"\%") if math.isfinite(fraction) else "N/A"
                    hdbscan_notes.append(f"{model.upper()} Cand. {row['candidate_rank']} {coverage}")

        overview = next(i for i, line in enumerate(lines) if line.split("&")[0].strip() == display)
        slots = [(row["_k"], grade(row, silhouette)) for rows in candidates for row in rows]
        pattern = re.compile(r"\\kcell\{(\d+)\}\{[^}]+\}")
        matches = list(pattern.finditer(lines[overview]))
        if [int(match[1]) for match in matches] != [k for k, _ in slots]:
            raise ValueError(f"{name}: saved candidates do not match the overview")
        for match, (k, quality) in reversed(list(zip(matches, slots))):
            line = lines[overview]
            lines[overview] = line[:match.start()] + rf"\kcell{{{k}}}{{{quality}}}" + line[match.end():]

        headers = [
            i for i, line in enumerate(lines)
            if line.strip().startswith(r"\multirow{2}{*}{" + display)
        ]
        populated = [rows for rows in candidates if rows]
        if len(headers) != len(populated):
            raise ValueError(f"{name}: expected one detail block per model with candidates")
        for i, rows in zip(headers, populated):
            aris = [row["common_ari_median"] for row in rows]
            for offset, (row, ari) in enumerate(zip(rows, aris), start=1):
                parts = lines[i + offset].split("&")
                found = re.fullmatch(r"(?:\\cellcolor\{cand1bg\})?(\d+)", parts[2].strip())
                if not found or int(found[1]) != row["_k"]:
                    raise ValueError(f"{name}: saved candidate does not match the detail row")
                parts[3] = rf" \grade{{{grade(row, silhouette)}}} "
                shown = f"{ari:.3f}" if math.isfinite(ari) else "--"
                if len(aris) == 2 and all(math.isfinite(other) for other in aris) and ari > aris[1 if offset == 1 else 0]:
                    shown = r"\textbf{" + shown + "}"
                background = r"\cellcolor{cand1bg}" if offset == 1 else ""
                parts[5] = f" {background}{shown} "
                lines[i + offset] = "&".join(parts)

    for i, line in enumerate(lines):
        if "ARI Basis" in line:
            for j in range(i + 2, i + 2 + len(METHODS)):
                parts = lines[j].split("&")
                parts[2] = (r" Median over common subsamples\textsuperscript{\dag} "
                            if "HDBSCAN" in parts[0] else " Median over common subsamples ")
                lines[j] = "&".join(parts)
        if "Special Note on HDBSCAN" in line or line.startswith(HDBSCAN_NOTE):
            lines[i] = HDBSCAN_NOTE + " " + ", ".join(hdbscan_notes) + ".\n"
        if "Denominator" in line and "Thresholds" in line and STABILITY_NOTE not in document:
            lines[i] = STABILITY_NOTE + "\n" + lines[i]
    source.write_text("".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--report", type=Path, default=Path("docs/clustering_comparison.tex"))
    args = parser.parse_args()
    update(args.report, args.results_root)


if __name__ == "__main__":
    main()
