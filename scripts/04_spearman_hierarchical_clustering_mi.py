#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--organ", required=True)
    p.add_argument("--score-col", required=True)
    p.add_argument("--input-csv", type=Path, required=True)
    p.add_argument("--candidate-csv", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--rho-threshold", type=float, default=0.50)
    return p.parse_args()


def label_food(col):
    return col.removeprefix("fg_").removesuffix("_servings_day").replace("_", " ")


def finite_min(*values):
    good = [float(x) for x in values if pd.notna(x) and np.isfinite(float(x))]
    return min(good) if good else np.nan


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not 0 < args.rho_threshold < 1:
        raise ValueError("--rho-threshold must be between 0 and 1")

    candidate_all = pd.read_csv(args.candidate_csv)
    required_candidate = [
        "food_group_variable", "food_group", "model2_min_pairwise_p",
        "model2_rcs_nonlinear_p", "scheme_c_candidate", "robust_fdr_lt_0_05",
        "model2_any_discrete_pairwise_p_lt_0_05",
        "model2_rcs_nonlinearity_p_lt_0_05",
    ]
    missing = [c for c in required_candidate if c not in candidate_all]
    if missing:
        raise ValueError(f"candidate table missing columns: {missing}")
    if "organ" not in candidate_all or "outcome" not in candidate_all:
        raise ValueError("candidate table must contain organ and outcome columns")
    if set(candidate_all["organ"].dropna().astype(str)) != {args.organ}:
        raise ValueError("candidate table organ does not match --organ")
    if set(candidate_all["outcome"].dropna().astype(str)) != {args.score_col}:
        raise ValueError("candidate table outcome does not match --score-col")
    candidate = candidate_all[candidate_all["scheme_c_candidate"] == True].copy()  # noqa: E712
    candidate = candidate.drop_duplicates("food_group_variable")
    foods = candidate["food_group_variable"].tolist()
    if len(foods) < 2:
        raise ValueError("fewer than two scheme-C candidates")

    data = pd.read_csv(args.input_csv, usecols=["eid"] + foods, low_memory=False)
    if data.eid.isna().any() or data.eid.duplicated().any():
        raise ValueError("input eid must be complete and unique")
    x = data[foods].apply(pd.to_numeric, errors="coerce")
    corr = x.corr(method="spearman", min_periods=100)
    if corr.isna().any().any():
        bad = corr.columns[corr.isna().any()].tolist()
        raise ValueError(f"undefined candidate correlations: {bad}")

    pair_rows = []
    for i, first in enumerate(foods):
        for second in foods[i + 1:]:
            complete = x[[first, second]].dropna()
            rho = float(corr.loc[first, second])
            pair_rows.append(dict(
                food_group_1_variable=first,
                food_group_1=label_food(first),
                food_group_2_variable=second,
                food_group_2=label_food(second),
                n_pairwise_complete=int(len(complete)),
                spearman_r=rho,
                abs_r=abs(rho),
                above_threshold=bool(abs(rho) >= args.rho_threshold),
            ))
    pairs = pd.DataFrame(pair_rows).sort_values("abs_r", ascending=False)

    distance = 1.0 - corr.abs().to_numpy(float)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=True)
    linkage_matrix = linkage(condensed, method="complete")
    raw_cluster = fcluster(
        linkage_matrix,
        t=1.0 - args.rho_threshold,
        criterion="distance",
    )

    cluster_members = {}
    for food, cluster in zip(foods, raw_cluster):
        cluster_members.setdefault(int(cluster), []).append(food)
    ordered_clusters = sorted(cluster_members.values(), key=lambda z: sorted(z)[0])
    cluster_map = {
        food: cluster_id
        for cluster_id, members in enumerate(ordered_clusters, 1)
        for food in members
    }

    candidate["scheme_c_evidence_p"] = candidate.apply(
        lambda row: finite_min(
            row["model2_min_pairwise_p"], row["model2_rcs_nonlinear_p"]
        ), axis=1,
    )

    representatives = {}
    cluster_rows = []
    selected_rows = []
    for cluster_id, members in enumerate(ordered_clusters, 1):
        evidence = candidate[candidate.food_group_variable.isin(members)].copy()
        evidence = evidence.sort_values(
            ["scheme_c_evidence_p", "robust_fdr_lt_0_05", "food_group_variable"],
            ascending=[True, False, True],
            na_position="last",
        )
        representative = str(evidence.iloc[0].food_group_variable)
        representatives[cluster_id] = representative
        for food in sorted(members):
            row = evidence[evidence.food_group_variable == food].iloc[0]
            selected = food == representative
            record = dict(
                cluster_id=cluster_id,
                food_group_variable=food,
                food_group=label_food(food),
                cluster_size=len(members),
                selected_for_modeling=selected,
                representative_variable=representative,
                representative_food_group=label_food(representative),
                representative_rule=(
                    "lowest Model-2 scheme-C evidence P within cluster; "
                    "then FDR robustness; then alphabetical"
                ),
                model2_min_pairwise_p=row.model2_min_pairwise_p,
                model2_rcs_nonlinear_p=row.model2_rcs_nonlinear_p,
                scheme_c_evidence_p=row.scheme_c_evidence_p,
                discrete_signal=bool(row.model2_any_discrete_pairwise_p_lt_0_05),
                rcs_nonlinearity_signal=bool(row.model2_rcs_nonlinearity_p_lt_0_05),
                robust_fdr_lt_0_05=bool(row.robust_fdr_lt_0_05),
            )
            cluster_rows.append(record)
            if selected:
                selected_rows.append(record)

    cluster_df = pd.DataFrame(cluster_rows).sort_values(
        ["cluster_id", "food_group_variable"]
    )
    selected_df = pd.DataFrame(selected_rows).sort_values("cluster_id")

    linkage_df = pd.DataFrame(
        linkage_matrix,
        columns=["left_node", "right_node", "distance", "merged_leaf_count"],
    )
    linkage_df.insert(0, "merge_step", np.arange(1, len(linkage_df) + 1))

    for frame in [pairs, linkage_df, cluster_df, selected_df]:
        frame.insert(0, "outcome", args.score_col)
        frame.insert(0, "organ", args.organ)

    outputs = {
        "correlation": args.output_dir / "spearman_candidate_correlation.csv",
        "pairwise": args.output_dir / "spearman_candidate_pairwise.csv",
        "linkage": args.output_dir / "spearman_complete_linkage.csv",
        "clusters": args.output_dir / "spearman_candidate_clusters.csv",
        "selected": args.output_dir / "modeling_spearman_selected_food_groups.csv",
    }
    corr.to_csv(outputs["correlation"])
    pairs.to_csv(outputs["pairwise"], index=False)
    linkage_df.to_csv(outputs["linkage"], index=False)
    cluster_df.to_csv(outputs["clusters"], index=False)
    selected_df.to_csv(outputs["selected"], index=False)

    summary = {
        "organ": args.organ,
        "outcome": args.score_col,
        "input_csv": str(args.input_csv),
        "candidate_csv": str(args.candidate_csv),
        "candidate_rule": "user-prespecified scheme C from Step 03",
        "n_candidate_food_groups": len(foods),
        "spearman_missing_rule": "pairwise complete observations; no food imputation",
        "distance": "1 - absolute Spearman rho",
        "linkage": "complete",
        "rho_threshold": args.rho_threshold,
        "distance_cut_height": 1.0 - args.rho_threshold,
        "threshold_source_status": (
            "pragmatic reconstruction; exact clustering cut was not disclosed "
            "in the article or public code"
        ),
        "representative_rule": (
            "lowest Model-2 scheme-C evidence P within cluster; "
            "then FDR robustness; then alphabetical"
        ),
        "representative_rule_source_status": (
            "pragmatic reconstruction; exact within-cluster rule was not disclosed"
        ),
        "n_clusters": len(ordered_clusters),
        "n_selected_food_groups": len(selected_df),
        "selected_food_groups": selected_df.food_group_variable.tolist(),
        "n_pairs_at_or_above_threshold": int(pairs.above_threshold.sum()),
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    summary_path = args.output_dir / "step04_spearman_hierarchical_summary.json"
    summary["outputs"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2), flush=True)
    print("\nNon-singleton clusters:", flush=True)
    print(cluster_df[cluster_df.cluster_size > 1].to_string(index=False), flush=True)
    print("\nStep 04 completed successfully.", flush=True)


if __name__ == "__main__":
    main()
