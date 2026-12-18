#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ["LightGBM", "XGBoost", "RandomForest"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate multi-organ MAOD Step 07")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step05-output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--expected-participants", type=int, required=True)
    parser.add_argument("--expected-foods", type=int, required=True)
    parser.add_argument("--n-imputations", type=int, default=5)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-shap-samples-per-fold", type=int, default=1000)
    parser.add_argument("--log", type=Path)
    return parser.parse_args()


def check(condition: bool, message: str, failures: list[str]) -> None:
    state = "PASS" if condition else "FAIL"
    print(f"[{state}] {message}")
    if not condition:
        failures.append(message)


def finite(frame: pd.DataFrame, columns: list[str]) -> bool:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return bool(np.isfinite(values).all())


def validate_metadata(
    frame: pd.DataFrame,
    name: str,
    organ: str,
    score_col: str,
    failures: list[str],
) -> None:
    check("organ" in frame and "outcome" in frame, f"{name} has organ and outcome columns", failures)
    if "organ" in frame:
        check(set(frame["organ"].dropna().astype(str)) == {organ}, f"{name} organ is correct", failures)
    if "outcome" in frame:
        check(set(frame["outcome"].dropna().astype(str)) == {score_col}, f"{name} outcome is correct", failures)


def main() -> None:
    args = parse_args()
    out = args.output_dir
    failures: list[str] = []
    n_fits = len(MODELS) * args.n_imputations * args.n_splits
    paths = {
        "per_fit": out / "shap_importance_per_imputation_fold.csv.gz",
        "per_imputation": out / "shap_importance_per_imputation.csv",
        "family_ranking": out / "shap_ranking_by_tree_model.csv",
        "top_k": out / f"shap_top{args.top_k}_by_tree_model.csv",
        "vote": out / "shap_three_model_vote.csv",
        "ensemble": out / "lightgbm_paper_style_gain_split_shap_ensemble.csv",
        "metrics": out / "shap_tree_models_cv_metrics.csv",
        "oof": out / "shap_tree_models_oof_predictions.csv.gz",
        "summary": out / "step07_shap_three_tree_models_mi_summary.json",
    }
    for name, path in paths.items():
        check(path.exists(), f"{name} output exists", failures)
    step05_oof_path = args.step05_output_dir / "lightgbm_oof_predictions_mi.csv.gz"
    check(step05_oof_path.exists(), "frozen Step 05 OOF output exists", failures)
    if failures:
        raise SystemExit("Required Step 07 validation inputs are missing")

    if args.log is not None:
        check(args.log.exists(), "log exists", failures)
        if args.log.exists():
            check("Step 07 completed successfully." in args.log.read_text(), "log has successful completion marker", failures)

    per_fit = pd.read_csv(paths["per_fit"])
    per_imp = pd.read_csv(paths["per_imputation"])
    family = pd.read_csv(paths["family_ranking"])
    top_k = pd.read_csv(paths["top_k"])
    vote = pd.read_csv(paths["vote"])
    ensemble = pd.read_csv(paths["ensemble"])
    metrics = pd.read_csv(paths["metrics"])
    oof = pd.read_csv(paths["oof"])
    step05_oof = pd.read_csv(step05_oof_path)
    summary = json.loads(paths["summary"].read_text())

    for name, frame in [
        ("per-fit SHAP table", per_fit),
        ("per-imputation SHAP table", per_imp),
        ("family ranking", family),
        ("top-k table", top_k),
        ("vote table", vote),
        ("paper-style ensemble", ensemble),
        ("metrics table", metrics),
        ("OOF table", oof),
    ]:
        validate_metadata(frame, name, args.organ, args.score_col, failures)

    expected_per_fit_rows = n_fits * args.expected_foods
    check(len(per_fit) == expected_per_fit_rows, f"per-fit SHAP table has {expected_per_fit_rows} rows", failures)
    check(set(per_fit["model"]) == set(MODELS), "per-fit SHAP table has all three model families", failures)
    fit_sizes = per_fit.groupby(["model", "imputation", "fold"]).size()
    check(len(fit_sizes) == n_fits, f"per-fit SHAP table contains {n_fits} fitted models", failures)
    check(bool((fit_sizes == args.expected_foods).all()), "every fitted model has every selected food", failures)
    check(finite(per_fit, ["mean_abs_shap_raw", "sd_abs_shap_across_participants", "mean_signed_shap_raw", "mean_abs_shap_normalized_within_fit"]), "all per-fit SHAP values are finite", failures)
    shap_sums = per_fit.groupby(["model", "imputation", "fold"])["mean_abs_shap_normalized_within_fit"].sum()
    check(np.allclose(shap_sums, 1.0, atol=1e-10), "normalized absolute SHAP sums to one within every fit", failures)
    check((pd.to_numeric(per_fit["n_shap"]) > 0).all(), "every fit has positive SHAP sample size", failures)
    check((pd.to_numeric(per_fit["n_shap"]) <= args.max_shap_samples_per_fold).all(), "every fit respects the SHAP sample cap", failures)
    n_shap_per_fit = per_fit.groupby(["model", "imputation", "fold"])["n_shap"].nunique()
    check(bool((n_shap_per_fit == 1).all()), "SHAP sample count is consistent across foods within each fit", failures)

    expected_per_imp_rows = len(MODELS) * args.n_imputations * args.expected_foods
    check(len(per_imp) == expected_per_imp_rows, f"per-imputation SHAP table has {expected_per_imp_rows} rows", failures)
    expected_ranks = set(range(1, args.expected_foods + 1))
    per_imp_ranks = all(set(group["rank_within_model_imputation"].astype(int)) == expected_ranks for _, group in per_imp.groupby(["model", "imputation"]))
    check(per_imp_ranks, "each model-imputation combination has a complete SHAP ranking", failures)
    per_imp_sums = per_imp.groupby(["model", "imputation"])["mean_abs_shap_normalized"].sum()
    check(np.allclose(per_imp_sums, 1.0, atol=1e-10), "per-imputation normalized SHAP sums to one", failures)

    expected_family_rows = len(MODELS) * args.expected_foods
    check(len(family) == expected_family_rows, f"family ranking has {expected_family_rows} rows", failures)
    check(family["food_group_variable"].nunique() == args.expected_foods, "family ranking contains expected unique foods", failures)
    family_ranks = all(set(group["rank_within_model"].astype(int)) == expected_ranks for _, group in family.groupby("model"))
    check(family_ranks, "each model family has a complete final ranking", failures)
    family_sums = family.groupby("model")["mean_abs_shap_normalized_50_fits"].sum()
    check(np.allclose(family_sums, 1.0, atol=1e-10), "family-level normalized SHAP sums to one", failures)
    check(len(top_k) == len(MODELS) * args.top_k, f"top-k table has {len(MODELS) * args.top_k} rows", failures)
    check(bool((top_k.groupby("model").size() == args.top_k).all()), "each model contributes exactly top-k foods", failures)
    check((pd.to_numeric(top_k["rank_within_model"]) <= args.top_k).all(), "top-k table contains only eligible ranks", failures)

    check(len(vote) == args.expected_foods, f"vote table has {args.expected_foods} foods", failures)
    check(vote["food_group_variable"].nunique() == args.expected_foods, "vote-table foods are unique", failures)
    rank_columns = [f"rank_{model}" for model in MODELS]
    check(finite(vote, rank_columns + ["top_k_votes", "mean_rank_three_models", "max_rank_three_models"]), "vote-table ranks and summaries are finite", failures)
    recomputed_votes = sum((pd.to_numeric(vote[column]) <= args.top_k).astype(int) for column in rank_columns)
    check(np.array_equal(recomputed_votes, vote["top_k_votes"].astype(int)), "top-k votes are correctly recomputed from three ranks", failures)
    saved_selected = vote["selected_by_vote_at_least_2"].astype(str).str.lower().eq("true")
    check(np.array_equal(saved_selected, recomputed_votes >= 2), "two-of-three selection flag follows the frozen vote rule", failures)
    check(set(vote["consensus_rank"].astype(int)) == expected_ranks, "consensus ranks cover one through all foods", failures)
    expected_order = vote.sort_values(["top_k_votes", "mean_rank_three_models", "max_rank_three_models", "food_group"], ascending=[False, True, True, True])["food_group_variable"].tolist()
    check(vote["food_group_variable"].tolist() == expected_order, "vote table follows the frozen consensus ordering", failures)

    check(len(ensemble) == args.expected_foods, f"paper-style ensemble has {args.expected_foods} foods", failures)
    ensemble_components = ["gain_normalized_mean_50_models", "split_normalized_mean_50_models", "mean_abs_shap_normalized_50_fits"]
    check(finite(ensemble, ensemble_components + ["lightgbm_gain_split_shap_ensemble"]), "paper-style ensemble values are finite", failures)
    recomputed_ensemble = ensemble[ensemble_components].mean(axis=1)
    check(np.allclose(recomputed_ensemble, ensemble["lightgbm_gain_split_shap_ensemble"], atol=1e-12), "paper-style ensemble is the equal-weight component mean", failures)
    check(all(np.isclose(pd.to_numeric(ensemble[column]).sum(), 1.0, atol=1e-10) for column in ensemble_components), "each paper-style component sums to one", failures)
    check(np.isclose(pd.to_numeric(ensemble["lightgbm_gain_split_shap_ensemble"]).sum(), 1.0, atol=1e-10), "paper-style ensemble scores sum to one", failures)
    check(pd.to_numeric(ensemble["lightgbm_gain_split_shap_ensemble"]).is_monotonic_decreasing, "paper-style ensemble is sorted decreasing", failures)

    fold_metrics = metrics[metrics["fold"].astype(str).str.fullmatch(r"\d+")].copy()
    overall_metrics = metrics[metrics["fold"].astype(str) == "overall_oof"].copy()
    pooled_metrics = metrics[metrics["fold"].astype(str) == "pooled_oof"].copy()
    check(len(fold_metrics) == n_fits, f"metrics table has {n_fits} fold rows", failures)
    check(len(overall_metrics) == len(MODELS) * args.n_imputations, "metrics table has 15 per-imputation OOF rows", failures)
    check(len(pooled_metrics) == len(MODELS), "metrics table has three pooled OOF rows", failures)
    check(finite(metrics, ["rmse", "mae", "r2"]), "all three-model CV metrics are finite", failures)
    validation_totals = fold_metrics.groupby(["model", "imputation"])["n_valid"].sum()
    check(bool((validation_totals == args.expected_participants).all()), "folds cover every participant once for each model-imputation", failures)

    check(len(oof) == args.expected_participants, "three-model OOF table has expected participants", failures)
    check(oof["eid"].nunique() == args.expected_participants, "three-model OOF eids are unique", failures)
    prediction_columns = [f"oof_{model}_imputation_{i:02d}" for model in MODELS for i in range(1, args.n_imputations + 1)]
    mean_columns = [f"oof_{model}_mean_5_imputations" for model in MODELS]
    check(finite(oof, [args.score_col] + prediction_columns + mean_columns), "all three-model OOF predictions are finite", failures)
    for model in MODELS:
        columns = [f"oof_{model}_imputation_{i:02d}" for i in range(1, args.n_imputations + 1)]
        recomputed = oof[columns].mean(axis=1)
        check(np.allclose(recomputed, oof[f"oof_{model}_mean_5_imputations"], atol=1e-12), f"{model} pooled OOF prediction equals the five-imputation mean", failures)

    check(oof["eid"].astype(str).equals(step05_oof["eid"].astype(str)), "Step 07 and Step 05 OOF eid order agrees", failures)
    for imputation in range(1, args.n_imputations + 1):
        step07_column = f"oof_LightGBM_imputation_{imputation:02d}"
        step05_column = f"oof_prediction_imputation_{imputation:02d}"
        check(np.allclose(oof[step07_column], step05_oof[step05_column], atol=1e-12), f"LightGBM imputation {imputation:02d} OOF predictions exactly reproduce Step 05", failures)

    check(summary.get("organ") == args.organ, "summary organ is correct", failures)
    check(summary.get("outcome") == args.score_col, "summary outcome is correct", failures)
    check(summary.get("n_participants") == args.expected_participants, "summary participant count is correct", failures)
    check(summary.get("n_selected_food_groups") == args.expected_foods, "summary food count is correct", failures)
    check(summary.get("n_fitted_models") == n_fits, "summary fitted-model count is correct", failures)
    check(summary.get("models") == MODELS, "summary model families are correct", failures)
    check(summary.get("top_k_for_voting") == args.top_k, "summary top-k is correct", failures)
    check(summary.get("max_shap_samples_per_validation_fold") == args.max_shap_samples_per_fold, "summary SHAP sample cap is correct", failures)

    print("\n===== THREE-MODEL SHAP VOTE =====")
    print(vote[["consensus_rank", "food_group", *rank_columns, "top_k_votes", "mean_rank_three_models", "selected_by_vote_at_least_2"]].to_string(index=False))
    print("\n===== POOLED OOF PERFORMANCE =====")
    print(pooled_metrics[["model", "n_valid", "rmse", "mae", "r2"]].to_string(index=False))
    print("\n===== PAPER-STYLE LIGHTGBM ENSEMBLE =====")
    print(ensemble[["rank_by_lightgbm_paper_style_ensemble", "food_group", "lightgbm_gain_split_shap_ensemble"]].to_string(index=False))

    if failures:
        print(f"\nStep 07 validation FAILED with {len(failures)} issue(s).")
        raise SystemExit(1)
    print("\nStep 07 validation PASSED.")


if __name__ == "__main__":
    main()
