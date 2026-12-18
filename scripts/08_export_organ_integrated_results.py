#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export one organ's integrated MAOD evidence table")
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--clusters-csv", type=Path, required=True)
    parser.add_argument("--lightgbm-ranking-csv", type=Path, required=True)
    parser.add_argument("--shap-vote-csv", type=Path, required=True)
    parser.add_argument("--paper-ensemble-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--lightgbm-top-k", type=int, default=10)
    parser.add_argument("--minimum-shap-votes", type=int, default=2)
    return parser.parse_args()


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def check_metadata(frame: pd.DataFrame, name: str, organ: str, score_col: str) -> None:
    if "organ" not in frame or "outcome" not in frame:
        raise ValueError(f"{name} lacks organ/outcome metadata")
    if set(frame["organ"].dropna().astype(str)) != {organ}:
        raise ValueError(f"{name} organ does not match --organ")
    if set(frame["outcome"].dropna().astype(str)) != {score_col}:
        raise ValueError(f"{name} outcome does not match --score-col")


def main() -> None:
    args = parse_args()
    if args.lightgbm_top_k < 1 or args.minimum_shap_votes not in {1, 2, 3}:
        raise ValueError("Invalid top-k or SHAP vote threshold")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidate = pd.read_csv(args.candidate_csv)
    clusters = pd.read_csv(args.clusters_csv)
    lightgbm = pd.read_csv(args.lightgbm_ranking_csv)
    vote = pd.read_csv(args.shap_vote_csv)
    ensemble = pd.read_csv(args.paper_ensemble_csv)
    for name, frame in [
        ("candidate table", candidate),
        ("cluster table", clusters),
        ("SHAP vote table", vote),
        ("paper-style ensemble", ensemble),
    ]:
        check_metadata(frame, name, args.organ, args.score_col)

    for name, frame in [
        ("candidate table", candidate),
        ("cluster table", clusters),
        ("LightGBM ranking", lightgbm),
        ("SHAP vote table", vote),
        ("paper-style ensemble", ensemble),
    ]:
        if frame["food_group_variable"].duplicated().any():
            raise ValueError(f"{name} has duplicate food groups")

    candidate_foods = set(candidate.loc[bool_series(candidate["scheme_c_candidate"]), "food_group_variable"])
    cluster_foods = set(clusters["food_group_variable"])
    selected_foods = set(clusters.loc[bool_series(clusters["selected_for_modeling"]), "food_group_variable"])
    lightgbm_foods = set(lightgbm["food_group_variable"])
    vote_foods = set(vote["food_group_variable"])
    ensemble_foods = set(ensemble["food_group_variable"])
    if cluster_foods != candidate_foods:
        raise ValueError("Step 04 cluster foods differ from Step 03 scheme-C candidates")
    if not (selected_foods == lightgbm_foods == vote_foods == ensemble_foods):
        raise ValueError("Step 04 selected foods and Step 05/07 ranked foods differ")

    base_columns = [
        "organ", "outcome", "food_group_variable", "food_group",
        "model2_min_pairwise_p", "model2_min_pairwise_fdr",
        "model2_rcs_nonlinear_p", "model2_rcs_nonlinear_fdr",
        "model2_any_discrete_pairwise_p_lt_0_05",
        "model2_rcs_nonlinearity_p_lt_0_05",
        "scheme_c_candidate", "robust_fdr_lt_0_05",
    ]
    output = candidate[base_columns].copy()
    output["scheme_c_candidate"] = bool_series(output["scheme_c_candidate"])
    output["robust_fdr_lt_0_05"] = bool_series(output["robust_fdr_lt_0_05"])

    cluster_keep = clusters[[
        "food_group_variable", "cluster_id", "cluster_size",
        "selected_for_modeling", "representative_variable",
        "scheme_c_evidence_p",
    ]].copy()
    cluster_keep["selected_for_modeling"] = bool_series(cluster_keep["selected_for_modeling"])
    output = output.merge(cluster_keep, on="food_group_variable", how="left", validate="one_to_one")

    lightgbm_keep = lightgbm[[
        "food_group_variable", "rank_by_lightgbm_gain",
        "gain_normalized_mean_50_models", "split_normalized_mean_50_models",
        "rank_across_imputations_mean", "rank_across_imputations_sd",
        "rank_across_imputations_min", "rank_across_imputations_max",
    ]]
    output = output.merge(lightgbm_keep, on="food_group_variable", how="left", validate="one_to_one")

    vote_keep = vote[[
        "food_group_variable", "consensus_rank", "rank_LightGBM",
        "rank_XGBoost", "rank_RandomForest", "top_k_votes",
        "mean_rank_three_models", "max_rank_three_models",
        "selected_by_vote_at_least_2",
    ]].copy()
    vote_keep["selected_by_vote_at_least_2"] = bool_series(vote_keep["selected_by_vote_at_least_2"])
    output = output.merge(vote_keep, on="food_group_variable", how="left", validate="one_to_one")

    ensemble_keep = ensemble[[
        "food_group_variable", "rank_by_lightgbm_paper_style_ensemble",
        "mean_abs_shap_normalized_50_fits",
        "lightgbm_gain_split_shap_ensemble",
    ]]
    output = output.merge(ensemble_keep, on="food_group_variable", how="left", validate="one_to_one")

    output["spearman_selected"] = output["selected_for_modeling"].fillna(False).astype(bool)
    output["lightgbm_top_k"] = pd.to_numeric(output["rank_by_lightgbm_gain"], errors="coerce").le(args.lightgbm_top_k)
    output["shap_vote_selected"] = pd.to_numeric(output["top_k_votes"], errors="coerce").ge(args.minimum_shap_votes)
    output["selected_for_organ_signature"] = (
        output["scheme_c_candidate"]
        & output["spearman_selected"]
        & output["lightgbm_top_k"]
        & output["shap_vote_selected"]
    )
    output["fdr_robust_signature_core"] = output["selected_for_organ_signature"] & output["robust_fdr_lt_0_05"]

    n_ranked = len(lightgbm)
    rank_numeric = pd.to_numeric(output["rank_by_lightgbm_gain"], errors="coerce")
    if n_ranked > 1:
        output["lightgbm_rank_score_0_1"] = (n_ranked - rank_numeric) / (n_ranked - 1)
    else:
        output["lightgbm_rank_score_0_1"] = np.where(rank_numeric.notna(), 1.0, np.nan)

    output["evidence_tier"] = np.select(
        [
            output["fdr_robust_signature_core"],
            output["selected_for_organ_signature"],
            output["scheme_c_candidate"] & output["spearman_selected"],
            output["scheme_c_candidate"],
        ],
        [
            "fdr_robust_ml_consensus",
            "nominal_ml_consensus",
            "candidate_ranked_not_integrated",
            "candidate_removed_by_spearman",
        ],
        default="not_scheme_c_candidate",
    )
    output = output.sort_values(
        ["selected_for_organ_signature", "rank_by_lightgbm_gain", "model2_min_pairwise_p", "food_group"],
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    integrated_path = args.output_dir / f"{args.organ}_food_group_integrated_evidence.csv"
    signature_path = args.output_dir / f"{args.organ}_signature_selected_foods.csv"
    output.to_csv(integrated_path, index=False)
    signature = output.loc[output["selected_for_organ_signature"]].copy()
    signature.to_csv(signature_path, index=False)

    summary = {
        "organ": args.organ,
        "outcome": args.score_col,
        "n_all_food_groups": int(len(output)),
        "n_scheme_c_candidates": int(output["scheme_c_candidate"].sum()),
        "n_spearman_selected": int(output["spearman_selected"].sum()),
        "lightgbm_top_k": args.lightgbm_top_k,
        "minimum_shap_votes": args.minimum_shap_votes,
        "n_selected_for_organ_signature": int(output["selected_for_organ_signature"].sum()),
        "n_fdr_robust_signature_core": int(output["fdr_robust_signature_core"].sum()),
        "selection_rule": (
            "Step-03 scheme-C candidate AND Step-04 Spearman representative "
            f"AND LightGBM gain top {args.lightgbm_top_k} AND at least "
            f"{args.minimum_shap_votes} of 3 model-family SHAP top-{args.lightgbm_top_k} votes"
        ),
        "selection_rule_source_status": (
            "user-prespecified multi-organ integration; not an explicitly reported "
            "Boolean rule in the original article"
        ),
        "fdr_role": "robustness tier within the integrated signature, not an additional gate",
        "direction_status": (
            "not assigned here; protective/harmful direction and discrete scoring must "
            "be derived from Step-03 Model-2 discrete association estimates"
        ),
        "heatmap_rank_score": (
            "1 for the highest LightGBM rank and 0 for the lowest among Step-04 foods; "
            "missing for foods not ranked in that organ"
        ),
        "selected_food_groups": signature["food_group_variable"].tolist(),
        "fdr_robust_core_food_groups": signature.loc[
            signature["fdr_robust_signature_core"], "food_group_variable"
        ].tolist(),
        "inputs": {
            "candidate_csv": str(args.candidate_csv),
            "clusters_csv": str(args.clusters_csv),
            "lightgbm_ranking_csv": str(args.lightgbm_ranking_csv),
            "shap_vote_csv": str(args.shap_vote_csv),
            "paper_ensemble_csv": str(args.paper_ensemble_csv),
        },
        "outputs": {
            "integrated_evidence": str(integrated_path),
            "signature_selected_foods": str(signature_path),
        },
    }
    summary_path = args.output_dir / f"{args.organ}_integrated_summary.json"
    summary["outputs"]["summary"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("===== INTEGRATED ORGAN SIGNATURE =====")
    print(signature[[
        "food_group", "rank_by_lightgbm_gain", "consensus_rank", "top_k_votes",
        "robust_fdr_lt_0_05", "evidence_tier", "lightgbm_rank_score_0_1",
    ]].to_string(index=False))
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nStep 08 completed successfully.")


if __name__ == "__main__":
    main()
