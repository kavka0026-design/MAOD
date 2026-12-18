#!/usr/bin/env python3
"""Combine the eight MAOD runs and plot their within-organ LightGBM ranks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


RUN_DATES = {
    "liver": "20260906",
    "adipose": "20260910",
    "pancreas": "20260912",
    "kidney": "20260913",
    "intestine": "20260914",
    "muscle": "20260914",
    "artery": "20260915",
    "immune": "20260915",
}
FOOD = "food_group_variable"
RANK = "rank_by_lightgbm_gain"
SCORE = "lightgbm_rank_score_0_1"
SELECTED = "selected_for_organ_signature"
CORE = "fdr_robust_signature_core"


def checked_legacy_input(path, summary_path, organ, staging, candidate_source=None):
    columns = pd.read_csv(path, nrows=0).columns
    if {"organ", "outcome"}.issubset(columns) or organ != "liver":
        return path
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tags = {"organ": organ, "outcome": f"{organ}_z_age_gap"}
    summary_tags = {"organ": ("organ",), "outcome": ("outcome", "score_col", "score_column")}
    missing = []
    for key, fields in summary_tags.items():
        recorded = {field: summary[field] for field in fields if summary.get(field) is not None}
        if not recorded:
            missing.append(key)
        elif any(value != tags[key] for value in recorded.values()):
            raise ValueError(f"Conflicting Liver {key} in {summary_path}: {recorded}")
    if missing:
        candidate_ref = summary.get("candidate_csv")
        if not (
            candidate_source is not None
            and candidate_ref
            and Path(candidate_ref).resolve() == candidate_source.resolve()
        ):
            raise ValueError(
                f"Cannot verify Liver {', '.join(missing)} in {summary_path}. "
                f"Recorded candidate_csv: {candidate_ref!r}. "
                f"Expected candidate_csv: {candidate_source!s}"
            )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for key, value in tags.items():
        if key not in frame:
            frame.insert(0, key, value)
        elif not frame[key].eq(value).all():
            raise ValueError(f"Conflicting {key} in {path}")
    repaired = staging / path.name
    frame.to_csv(repaired, index=False)
    return repaired


def integrate(organ, run, exporter, stage):
    step03 = run / "03_food_wide_association_mi_scheme_c_v2"
    step04 = run / "04_spearman_hierarchical_scheme_c"
    step05 = run / "05_residualize_lightgbm_rank_mi"
    step07_name = "07_shap_three_tree_models_mi"
    if organ == "liver":
        step07_name += "_metadata_v2"
    step07 = run / step07_name
    stage.mkdir()
    vote_path = step07 / "shap_three_model_vote.csv"
    vote = pd.read_csv(vote_path)
    ranks = vote[["rank_LightGBM", "rank_XGBoost", "rank_RandomForest"]]
    if not ranks.apply(lambda col: sorted(col) == list(range(1, len(vote) + 1))).all():
        raise ValueError(f"{organ}: incomplete SHAP ranks")
    if not vote["top_k_votes"].eq(ranks.le(10).sum(axis=1)).all():
        raise ValueError(f"{organ}: SHAP votes do not match top-10 rankings")
    candidate_source = step03 / "food_wide_model2_candidates.csv"
    candidate = checked_legacy_input(
        candidate_source,
        step03 / "step03_food_wide_association_mi_summary.json", organ, stage,
    )
    clusters = checked_legacy_input(
        step04 / "spearman_candidate_clusters.csv",
        step04 / "step04_spearman_hierarchical_summary.json", organ, stage,
        candidate_source=candidate_source,
    )
    ranking_path = step05 / "lightgbm_feature_importance_mi_averaged.csv"
    gain = pd.read_csv(ranking_path, usecols=[RANK])
    if sorted(gain[RANK]) != list(range(1, len(gain) + 1)):
        raise ValueError(f"{organ}: incomplete LightGBM gain ranks")

    command = [
        sys.executable, str(exporter), "--organ", organ,
        "--score-col", f"{organ}_z_age_gap", "--output-dir", str(stage),
        "--candidate-csv", str(candidate), "--clusters-csv", str(clusters),
        "--lightgbm-ranking-csv", str(ranking_path), "--shap-vote-csv", str(vote_path),
        "--paper-ensemble-csv", str(step07 / "lightgbm_paper_style_gain_split_shap_ensemble.csv"),
        "--lightgbm-top-k", "10", "--minimum-shap-votes", "2",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Step 08 integration failed for {organ}\n{result.stderr}")
    summary_path = stage / f"{organ}_integrated_summary.json"
    return (
        pd.read_csv(stage / f"{organ}_food_group_integrated_evidence.csv"),
        json.loads(summary_path.read_text(encoding="utf-8")),
    )


def make_heatmap(evidence, output):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    organs = list(RUN_DATES)
    foods = evidence[[FOOD, "food_group"]].drop_duplicates().sort_values("food_group")
    index = foods[FOOD].tolist()

    def matrix(column):
        return evidence.pivot(index=FOOD, columns="organ", values=column).loc[index, organs]

    score = matrix(SCORE)
    fig, ax = plt.subplots(figsize=(183 / 25.4, 8.4))
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.17, top=0.895)
    cmap = mpl.colormaps["Blues"].copy()
    cmap.set_bad("#d9d9d9")
    image = ax.imshow(np.ma.masked_invalid(score.to_numpy()), cmap=cmap,
                      vmin=0, vmax=1, interpolation="none", aspect="auto")
    ax.set_xticks(range(len(organs)), [name.capitalize() for name in organs])
    ax.set_yticks(range(len(index)), foods["food_group"].tolist())
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", which="both", length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for flag, marker, color in [(SELECTED, "o", "white"), (CORE, "D", "#e9a634")]:
        marked = matrix(flag)
        if flag == SELECTED:
            marked = marked & ~matrix(CORE)
        y, x = np.nonzero(marked.to_numpy())
        ax.scatter(x, y, marker=marker, s=18, facecolors=color,
                   edgecolors="#182632", linewidths=0.55)

    fig.text(0.30, 0.965, "Food-group importance across eight organs",
             fontsize=12, fontweight="bold", va="center")
    cax = fig.add_axes([0.30, 0.109, 0.37, 0.013])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    bar.set_label("Within-organ LightGBM rank score (1 = highest)", loc="left")
    bar.ax.tick_params(length=2, labelsize=8, pad=2)
    bar.outline.set_visible(False)
    items = [
        Patch(facecolor="#d9d9d9", label="Not ranked"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
               markeredgecolor="#182632", label="Signature selected"),
        Line2D([], [], marker="D", linestyle="none", markerfacecolor="#e9a634",
               markeredgecolor="#182632", label="Selected with FDR support"),
    ]
    fig.legend(handles=items, loc="lower left", bbox_to_anchor=(0.30, 0.015),
               ncol=3, frameon=False, borderaxespad=0)
    fig.savefig(output / "food_rank_heatmap.pdf")
    fig.savefig(output / "food_rank_heatmap.svg")
    fig.savefig(output / "food_rank_heatmap.png", dpi=300)
    plt.close(fig)
    score.to_csv(output / "food_rank_heatmap_scores.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--integrator", type=Path, default=Path(__file__).with_name("08_export_organ_integrated_results.py"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    if not args.integrator.is_file():
        raise FileNotFoundError(args.integrator)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".maod_summary_", dir=output.parent) as temporary:
        root = Path(temporary)
        tables, summaries = [], []
        for organ, date in RUN_DATES.items():
            run = args.outputs_root.resolve() / f"{organ}_paper_v2_{date}"
            table, summary = integrate(organ, run, args.integrator.resolve(), root / organ)
            if len(table) != 34 or table[FOOD].nunique() != 34:
                raise ValueError(f"{organ}: expected 34 unique food groups")
            tables.append(table)
            summaries.append({key: value for key, value in summary.items() if key.startswith("n_") or key == "organ"})
            print(f"{organ}: {summary['n_selected_for_organ_signature']} selected, "
                  f"{summary['n_fdr_robust_signature_core']} with FDR support", flush=True)
        evidence = pd.concat(tables, ignore_index=True)
        if len(evidence[[FOOD, "food_group"]].drop_duplicates()) != 34:
            raise ValueError("Food identifiers or labels disagree across organ runs")
        final = root / "results"
        final.mkdir()
        evidence.to_csv(final / "multi_organ_food_evidence.csv", index=False)
        evidence.loc[evidence[SELECTED]].to_csv(final / "multi_organ_signature_foods.csv", index=False)
        pd.DataFrame(summaries).to_csv(final / "multi_organ_counts.csv", index=False)
        make_heatmap(evidence, final)
        final.rename(output)
    print(f"Eight-organ summary completed: {output}")


if __name__ == "__main__":
    main()
