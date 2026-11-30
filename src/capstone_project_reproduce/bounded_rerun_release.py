"""Generate and install a validated bounded rerun release."""

import argparse
from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score

from . import clinical_validation as clinical, cosine_hospital_comparison
from . import publish_clustering_30 as report
from .bounded_rerun import DATA_DIR, LIVE, PROJECT
from .clustering2 import cluster_color, load_factors, model_label
from .pca_3d import plot_pca_3d_panels
from .rerun_clustering_30 import DISTANCES, MODELS, SOURCES, primary, tree

REPORT = PROJECT / "docs/clustering_comparison.tex"
HTML = PROJECT / "temp_show/clustering_review.html"
ENCRYPTED = PROJECT / "encrypted/clustering_review.html"
ARCHIVE = PROJECT / "results_old2"
NAMES = {distance: f"patient_clustering_{distance}" for distance in DISTANCES}
MEASURES = ("admission_diagnosis", "liver", "kidney", "lung", "mortality")
SHORTLIST_METRICS = ("mortality", "liver", "kidney", "lung")


def label_path(stage, model, candidate):
    base = SOURCES[candidate.method][0] if candidate.distance == "euclidean" else (
        f"Algorithm_based/{report.COSINE_DIR[candidate.method]}"
    )
    folder = tree(stage, candidate.distance) / base / model_label(model)
    if candidate.method == "Ward":
        folder /= "ward"
    return folder / f"k{candidate.k}" / "cluster_labels.csv"


def decorate(stage, task):
    distance, method = [(d, m) for d in DISTANCES for m in MODELS][task]
    model = primary(stage, method)
    name = model_label(model)
    ids, _, values = load_factors(stage, model)
    for image in sorted(tree(stage, distance).rglob("pca_embedding.png")):
        if name not in image.parts:
            continue
        folder = image.parent
        labels = clinical.read_stays(folder / "cluster_labels.csv", ["cluster"]).cluster
        if len(labels) != len(ids) or not pd.Index(ids).isin(labels.index).all():
            raise ValueError(f"Unmatched 3D input: {folder}")
        plot_pca_3d_panels(
            [("", values, labels.loc[ids].to_numpy())], cluster_color,
            f"{name}: {folder.parent.name}, {folder.name}",
            folder / "pca_embedding_3d.png", folder / "pca_density_3d.png",
        )
        print(f"3D plots: {folder}", flush=True)


def association(frame, column):
    observed = frame.dropna(subset=[column])
    counts = pd.crosstab(observed.cluster, observed[column])
    if min(counts.shape) < 2:
        return np.nan, np.nan
    chi2 = chi2_contingency(counts, correction=False).statistic
    v = np.sqrt(chi2 / (len(observed) * (min(counts.shape) - 1)))
    return adjusted_mutual_info_score(observed.cluster, observed[column]), v


def shortlist(items):
    """Keep the strongest representative for each outcome/organ, deduplicated."""
    chosen = {}
    for key in SHORTLIST_METRICS:
        comparable = [item for item in items if np.isfinite(item["associations"][key]).all()]
        if not comparable:
            continue
        best = min(comparable, key=lambda item: (
            -item["associations"][key][1], -item["associations"][key][0],
            -item["candidate"].ari, item["id"],
        ))
        chosen.setdefault(best["id"], []).append(key)
    return chosen


def clinical_profiles(stage, candidates, models):
    output = stage / "clinical_validation"
    output.mkdir(exist_ok=True)
    mapping_file = output / "admission_diagnosis_mapping.csv"
    if not mapping_file.is_file():
        shutil.copy2(LIVE / "clinical_validation" / mapping_file.name, mapping_file)
    if not candidates:
        return []
    paths = [label_path(stage, models[c.model], c) for c in candidates]
    cohort = clinical.read_stays(paths[0], ["cluster"]).index
    patient = clinical.read_stays(clinical.PATIENT_PATH, ["hospitaldischargestatus", "apacheadmissiondx"]).loc[cohort]
    patient["apacheadmissiondx"] = patient.apacheadmissiondx.str.strip().replace("", np.nan)
    mapping = clinical.load_mapping(mapping_file, patient.apacheadmissiondx)
    frame = clinical.clinical_measures(
        patient, clinical.PATIENT_PATH.with_name("apachePatientResult.csv"), DATA_DIR/"icd_by_stay.csv", mapping,
    )
    categories = frame.admission_diagnosis.value_counts().index.tolist()
    scores = frame.apache_iva_score.dropna()
    limits = (scores.min()-2, scores.max()+2)
    items = []
    for index, (candidate, source) in enumerate(zip(candidates, paths), 1):
        labels = clinical.read_stays(source, ["cluster"]).cluster
        if len(labels) != len(cohort) or not cohort.isin(labels.index).all() or labels.isna().any():
            raise ValueError(f"Clinical cohort mismatch in {source}")
        merged = frame.assign(cluster=labels)
        summary, diagnoses, organs = clinical.summarize(merged, categories)
        name = candidate.method.lower().replace("-", "").replace(" ", "_")
        relative = Path(candidate.model, candidate.distance, name, f"candidate_{candidate.rank}_k{candidate.k}")
        destination = output / relative
        destination.mkdir(parents=True, exist_ok=True)
        title = f"M{index} · {candidate.model.upper()} · {candidate.distance.title()} {candidate.name} · k={candidate.k}"
        clinical.plot_profile(merged, summary, diagnoses, organs, categories, limits, title,
                              destination/"clinical_profile.png")
        for table, file in ((summary, "cluster_summary"), (diagnoses, "admission_diagnosis"), (organs, "icd_organ_diagnosis")):
            table.to_csv(destination/f"{file}.csv", index=False)
        items.append(dict(id=index, candidate=candidate, title=title, source=source, relative=relative,
                          summary=summary, associations={key: association(merged, key) for key in MEASURES}))
    clinical.plot_overview([(item["title"], item["summary"]) for item in items],
                           output/"clinical_validation_overview.png")
    manifest = []
    for item in items:
        c = item["candidate"]
        relative_source = item["source"].relative_to(stage)
        row = {"id": f"M{item['id']}", "model": c.model, "distance": c.distance, "method": c.method,
               "candidate_rank": c.rank, "k": c.k, "stays": int(item["summary"].iloc[0].stays),
               "output_path": str(item["relative"]),
               "labels_path": str(LIVE / NAMES[c.distance] / Path(*relative_source.parts[1:])),
               "admission_diagnosis_mapping": str(LIVE / "clinical_validation" / mapping_file.name),
               "admission_diagnosis_n": int(item["summary"].iloc[0].admission_diagnosis_n)}
        for key, (ami, v) in item["associations"].items():
            row[f"{key}_ami"], row[f"{key}_cramers_v"] = ami, v
        manifest.append(row)
    return items, manifest


def replace_segment(text, prefix, suffix, replacement):
    start = text.index(prefix)
    end = text.index(suffix, start)
    return text[:start] + replacement + text[end:]


def render_clinical(document, items, selected):
    detail, decisions, rationale = [], [], []
    finite = {key: [[round(item["associations"][key][n], 4) for item in items
                     if np.isfinite(item["associations"][key][n])] for n in (0, 1)] for key in MEASURES}
    for item in items:
        i, c, summary = item["id"], item["candidate"], item["summary"].iloc[1:]
        identity = [f"M{i}", c.model.upper(), report.latex(c.name)]
        cells = []
        for key in MEASURES:
            parts = []
            for number, values in zip(item["associations"][key], finite[key]):
                value = round(number, 4)
                color = ("red" if values and value == max(values) else "blue"
                         if values and value == min(values) else "")
                formatted = f"{value:.4f}" if np.isfinite(value) else "--"
                parts.append(rf"\textcolor{{{color}!80!black}}{{\textbf{{{formatted}}}}}" if color else formatted)
            cells.append(r"\shortstack{" + r"\\".join(parts) + "}")
        death = summary.mortality * 100
        apache = summary.apache_iva_median
        detail.append(report.raw([*identity, "Euc." if c.distance == "euclidean" else "Cos.", str(c.k),
                        *cells, f"{death.min():.1f}--{death.max():.1f}",
                        f"{apache.min():g}--{apache.max():g}", f"{100*c.minimum:.2f}"]))
        decisions.append(report.raw([f"M{i}", c.model.upper(), c.distance.title(), report.latex(c.name), str(c.k),
                                     r"\cellcolor{goodbg}Retain" if i in selected else "Deprioritize"]))
        reason = ("Highest Cramer's V for " + ", ".join(selected[i]) + " (AMI and subsample ARI break ties)."
                  if i in selected else "Other candidates ranked higher on the four clinical selection measures.")
        rationale.append(report.raw([f"M{i}", report.latex(reason)]))
    document = report.replace_rows(document, r"\label{tab:clinical_combined}", detail or [
        report.raw([r"\multicolumn{13}{c}{\emph{No candidate passed}}"])])
    document = report.replace_rows(document, r"\caption{Clinical review", decisions or [
        report.raw([r"\multicolumn{6}{c}{\emph{No candidate passed}}"])])
    document = report.replace_rows(document, r"\caption{Rationale for preliminary", rationale or [
        report.raw([r"\multicolumn{2}{c}{\emph{No candidate passed}}"])])
    if items:
        overall = items[0]["summary"].iloc[0]
        cohort_note = (
            rf"\item All {len(items)} solutions contain {int(overall.stays):,} ICU stays. "
            f"Admission diagnosis: {int(overall.admission_diagnosis_n):,} documented; "
            f"APACHE IVa: {int(overall.apache_iva_n):,} valid; "
            f"hospital mortality: {int(overall.mortality_n):,} valid; "
            f"ICD: {int(overall.icd_n):,} documented."
        )
    else:
        cohort_note = r"\item All solutions use the shared ICU cohort. No candidate passed statistical screening."
    document, count = re.subn(r"(?m)^\\item All (?:nine|[0-9]+)? ?solutions .*?$",
                              lambda _: cohort_note, document)
    if count != 1:
        raise ValueError("Expected one clinical cohort note")
    intro = r"\noindent The following prioritization"
    if intro not in document:
        intro = r"\noindent Clinical prioritization retained"
    document = replace_segment(document, intro, "\n" + r"\begin{table}",
                               rf"\noindent Clinical prioritization retained {len(selected)} solutions. "
                               r"Each outcome contributes at most one representative.")
    ids = ", ".join(f"M{i}" for i in sorted(selected))
    note = r"\small Euclidean solutions tend"
    if note not in document:
        note = r"\small Clinical outcomes describe"
    document = replace_segment(document, note, r"\end{tcolorbox}",
                               r"\small Clinical outcomes describe association with the recorded groups." "\n"
                               r"\medskip" "\n" rf"\textbf{{Next:}} {ids or 'No retained candidate'}. "
                               "Detailed clinical trajectory interpretation is pending.\n")
    count_label = str(len(items))
    document = re.sub(r"all (?:nine|[0-9]+) selected solutions", f"all {count_label} selected solutions", document)
    document = re.sub(r"all (?:nine|[0-9]+) solutions", f"all {count_label} solutions", document)
    document = re.sub(r"the (?:nine|[0-9]+) statistically selected solutions",
                      f"the {count_label} statistically selected solutions", document)
    return document


def image(path, caption):
    blob = path.read_bytes()
    with Image.open(BytesIO(blob)) as png:
        png.verify()
    content = b64encode(blob).decode("ascii")
    title = escape(caption)
    return f'<figure><img src="data:image/png;base64,{content}" alt="{title}"><figcaption>{title}</figcaption></figure>'


def clinical_association_plot(items):
    """Compare all statistical finalists on the same clinical association scales."""
    from matplotlib import pyplot as plt

    measures = ("Admission", "Liver", "Kidney", "Lung", "Mortality")
    labels = [f"M{item['id']}  {item['candidate'].name}, k={item['candidate'].k}"
              for item in items]
    matrices = [np.array([[item["associations"][key][index] for key in MEASURES]
                          for item in items]) for index in (0, 1)]
    figure, axes = plt.subplots(1, 2, figsize=(13, max(4, .34 * len(items) + 1.8)),
                               layout="constrained", sharey=True)
    for axis, matrix, title in zip(axes, matrices, ("Adjusted mutual information", "Cramér’s V")):
        finite = matrix[np.isfinite(matrix)]
        low = min(0., finite.min()) if finite.size else 0.
        high = max(.001, finite.max()) if finite.size else .001
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#eeeeee")
        colors = axis.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, vmin=low, vmax=high)
        axis.set(xticks=range(len(measures)), xticklabels=measures, title=title)
        axis.tick_params(axis="x", length=0)
        axis.set_yticks(range(len(labels)), labels=labels)
        for (row, column), value in np.ndenumerate(matrix):
            shown = f"{value:.4f}" if np.isfinite(value) else "N/A"
            axis.text(column, row, shown, ha="center", va="center", fontsize=8,
                      color="white" if np.isfinite(value) and colors.norm(value) > .63 else "#172638")
        figure.colorbar(colors, ax=axis, shrink=.72, pad=.02)
    try:
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png", dpi=155)
            return b64encode(buffer.getvalue()).decode("ascii")
    finally:
        plt.close(figure)


def render_html(stage, items, selected, models):
    previous = HTML.read_text()
    style = re.search(r"<style>(.*?)</style>", previous, re.S)[1]
    interaction = re.search(r"<script>(.*?)</script></body>", previous, re.S)[1]
    clinical_images = [
        f'<article><h3>{escape(item["title"])}</h3>' +
        image(stage/"clinical_validation"/item["relative"]/"clinical_profile.png", "Clinical profile") +
        "</article>" for item in items if item["id"] in selected
    ]
    galleries, projections = [], {}
    for item in items:
        if item["id"] not in selected:
            continue
        c = item["candidate"]
        if c.model not in projections:
            ids, _, values = load_factors(stage, models[c.model])
            pca = PCA(n_components=3, random_state=42)
            points = np.round(pca.fit_transform(values), 4)
            projections[c.model] = ids, points, pca.explained_variance_ratio_
        ids, points, explained = projections[c.model]
        labels = clinical.read_stays(item["source"], ["cluster"]).cluster.loc[ids].to_numpy()
        groups = [{"name": "Noise" if k == -1 else f"Cluster {k}", "color": cluster_color(int(k)),
                   "positions": points[labels == k].ravel().tolist()} for k in np.unique(labels)]
        payload = json.dumps({"groups": groups, "explained": explained.tolist()}, separators=(",", ":"))
        gallery = "".join(image(p, p.stem.replace("_", " ")) for p in sorted(item["source"].parent.glob("*.png"))
                          if not ("density" in p.stem and "pca" in p.stem) and "seed_stability" not in p.stem)
        galleries.append(f'''<article><h3>{escape(item["title"])}</h3>
<div class="interactive" data-viewer><h4>Interactive 3D PCA</h4><div class="controls">
<button data-rotate="-1" type="button" aria-label="Rotate left">↶</button>
<button data-rotate="1" type="button" aria-label="Rotate right">↷</button>
<label>Zoom <input type="range" min=".6" max="6" step=".05" value="1"></label>
<button data-reset type="button">Reset view</button></div><canvas class="plot" role="img" aria-label="3D PCA embedding"></canvas>
<div class="legend"></div><script type="application/json">{payload}</script></div>
<div class="grid">{gallery}</div></article>''')
    association = (
        '<figure><img src="data:image/png;base64,' + clinical_association_plot(items)
        + '" alt="Heatmaps of AMI and Cramér’s V for statistical finalists">'
          '<figcaption>Darker cells indicate higher association within each panel. '
          'The two panels have independent scales.</figcaption></figure>'
        if items else "<p>No candidate passed statistical screening.</p>"
    )
    fit = image(stage/"model_selection/model_selection_summary.png", "Model selection summary")
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clustering review</title><style>{style}</style></head><body><main><h1>Clustering review</h1>
<section><h2>1. Model selection fit</h2>{fit}</section>
<section><h2>2. Clinical Association Analysis</h2>{association}</section>
<section><h2>3. Clinical Validation</h2>{"".join(clinical_images) or "<p>No candidate passed.</p>"}</section>
<section><h2>4. Retained solutions</h2>{"".join(galleries) or "<p>No candidate retained.</p>"}</section>
</main><script>{interaction}</script></body></html>'''


def assemble(stage, release):
    models = {method: primary(stage, method) for method in MODELS}
    candidates = report.collect(stage, models)
    finalists = report.screen(candidates).finalists
    report.prepare_baselines(stage, stage, models)
    argv = sys.argv
    try:
        sys.argv = [cosine_hospital_comparison.__name__, "--results-root", str(stage)]
        cosine_hospital_comparison.main()
    finally:
        sys.argv = argv
    items, manifest = clinical_profiles(stage, finalists, models) if finalists else ([], [])
    selected = shortlist(items)
    if items:
        for item, row in zip(items, manifest):
            row["retained"] = item["id"] in selected
            row["retained_for"] = ", ".join(selected.get(item["id"], []))
        pd.DataFrame(manifest).to_csv(stage/"clinical_validation/solution_manifest.csv", index=False)
    template = REPORT.read_bytes()
    document = render_clinical(report.render(template.decode(), candidates), items, selected)
    (release/"report-source.sha256").write_text(sha256(template).hexdigest())
    (release/"clustering_comparison.tex").write_text(document)
    (release/"clustering_review.html").write_text(render_html(stage, items, selected, models))
    print(f"{len(finalists)} statistical finalists. Retained: {selected}", flush=True)


def install(stage, release):
    if ARCHIVE.exists():
        raise FileExistsError(f"Refusing to replace {ARCHIVE}")
    if sha256(REPORT.read_bytes()).hexdigest() != (release/"report-source.sha256").read_text():
        raise RuntimeError("LaTeX changed after assembly; assemble again before installing")
    encrypted = release / "encrypted/clustering_review.html"
    content = encrypted.read_text()
    if "staticrypt" not in content.lower() or "<h1>Clustering review</h1>" in content:
        raise ValueError("The release HTML did not pass the encryption check")
    backups, renamed = [], []
    promoted = False
    LIVE.rename(ARCHIVE)
    try:
        for distance in DISTANCES:
            source, target = tree(stage, distance), stage / NAMES[distance]
            source.rename(target)
            renamed.append((source, target))
        stage.rename(LIVE)
        promoted = True
        for source, target in [
            (release/"clustering_comparison.tex", REPORT),
            (release/"clustering_review.html", HTML),
            (encrypted, ENCRYPTED),
        ]:
            backup = release / f"previous-{target.parent.name}-{target.name}"
            if target.exists():
                target.rename(backup)
            backups.append((target, backup))
            source.replace(target)
    except BaseException:
        for target, backup in reversed(backups):
            target.unlink(missing_ok=True)
            if backup.exists():
                backup.rename(target)
        if promoted:
            LIVE.rename(stage)
        for source, target in reversed(renamed):
            target.rename(source)
        ARCHIVE.rename(LIVE)
        raise
    for control in [*LIVE.glob("*.ok"), LIVE/"decomposition_plan.csv"]:
        control.unlink(missing_ok=True)
    shutil.rmtree(LIVE/"spectral_shards", ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("decorate", "assemble", "install"))
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--task", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "decorate":
        decorate(args.stage, args.task)
    elif args.phase == "assemble":
        assemble(args.stage, args.release)
    else:
        install(args.stage, args.release)


if __name__ == "__main__":
    main()
