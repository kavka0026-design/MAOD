#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate multi-organ MAOD Step 05")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--expected-participants", type=int, required=True)
    parser.add_argument("--expected-excluded", type=int, required=True)
    parser.add_argument("--expected-foods", type=int, required=True)
    parser.add_argument("--n-imputations", type=int, default=5)
    parser.add_argument("--n-splits", type=int, default=10)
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


def main() -> None:
    args = parse_args()
    out = args.output_dir
    failures: list[str] = []
    n_models = args.n_imputations * args.n_splits
    paths = {
        "importance": out / "lightgbm_importance_per_imputation_fold.csv.gz",
        "importance_per_imputation": out / "lightgbm_importance_per_imputation.csv",
        "ranking": out / "lightgbm_feature_importance_mi_averaged.csv",
        "metrics": out / "lightgbm_cv_metrics_per_imputation.csv",
        "pooled_metrics": out / "lightgbm_cv_metrics_pooled_prediction.csv",
        "oof": out / "lightgbm_oof_predictions_mi.csv.gz",
        "fold_assignment": out / "lightgbm_cv_fold_assignment.csv.gz",
        "fold_residualization": out / "ml_fold_residualization_diagnostics.csv.gz",
        "full_residualization": out / "ml_full_data_residualization_diagnostics.csv",
        "excluded": out / "step05_excluded_incomplete_selected_food_eids.csv",
        "summary": out / "step05_residualize_lightgbm_mi_summary.json",
    }
    for name, path in paths.items():
        check(path.exists(), f"{name} output exists", failures)
    residual_paths = [
        out / f"ml_full_data_residualized_food_groups_imputed_{i:02d}.csv.gz"
        for i in range(1, args.n_imputations + 1)
    ]
    for i, path in enumerate(residual_paths, 1):
        check(path.exists(), f"full residualized dataset {i:02d} exists", failures)
    if failures:
        raise SystemExit("Required Step 05 outputs are missing")

    if args.log is not None:
        check(args.log.exists(), "log exists", failures)
        if args.log.exists():
            check(
                "Step 05 completed successfully." in args.log.read_text(),
                "log has successful completion marker",
                failures,
            )

    importance = pd.read_csv(paths["importance"])
    per_imp = pd.read_csv(paths["importance_per_imputation"])
    ranking = pd.read_csv(paths["ranking"])
    metrics = pd.read_csv(paths["metrics"])
    pooled = pd.read_csv(paths["pooled_metrics"])
    oof = pd.read_csv(paths["oof"])
    folds = pd.read_csv(paths["fold_assignment"])
    fold_diag = pd.read_csv(paths["fold_residualization"])
    full_diag = pd.read_csv(paths["full_residualization"])
    excluded = pd.read_csv(paths["excluded"])
    summary = json.loads(paths["summary"].read_text())

    expected_importance_rows = n_models * args.expected_foods
    check(len(importance) == expected_importance_rows, f"importance table has {expected_importance_rows} rows", failures)
    check(importance["imputation"].nunique() == args.n_imputations, "importance table contains five imputations", failures)
    check(importance["fold"].nunique() == args.n_splits, "importance table contains ten folds", failures)
    model_sizes = importance.groupby(["imputation", "fold"]).size()
    check(len(model_sizes) == n_models, f"importance table contains {n_models} models", failures)
    check(bool((model_sizes == args.expected_foods).all()), "every model has every selected food", failures)
    check(importance["food_group_variable"].nunique() == args.expected_foods, "importance foods are unique at feature level", failures)
    check(finite(importance, ["gain_raw", "split_raw", "gain_normalized_within_model", "split_normalized_within_model"]), "all importance values are finite", failures)
    gain_sums = importance.groupby(["imputation", "fold"])["gain_normalized_within_model"].sum()
    split_sums = importance.groupby(["imputation", "fold"])["split_normalized_within_model"].sum()
    check(np.allclose(gain_sums, 1.0, atol=1e-10), "gain importance sums to one within every model", failures)
    check(np.allclose(split_sums, 1.0, atol=1e-10), "split importance sums to one within every model", failures)

    check(len(per_imp) == args.n_imputations * args.expected_foods, "per-imputation importance has expected rows", failures)
    per_imp_sizes = per_imp.groupby("imputation").size()
    check(bool((per_imp_sizes == args.expected_foods).all()), "every imputation has every food in its ranking", failures)
    expected_ranks = set(range(1, args.expected_foods + 1))
    ranks_complete = all(set(group["rank_by_gain_within_imputation"].astype(int)) == expected_ranks for _, group in per_imp.groupby("imputation"))
    check(ranks_complete, "each imputation has one complete gain ranking", failures)

    check(len(ranking) == args.expected_foods, f"final ranking has {args.expected_foods} foods", failures)
    check(ranking["food_group_variable"].nunique() == args.expected_foods, "final ranking foods are unique", failures)
    check(set(ranking["rank_by_lightgbm_gain"].astype(int)) == expected_ranks, "final ranking contains ranks one through all foods", failures)
    gain = pd.to_numeric(ranking["gain_normalized_mean_50_models"], errors="coerce")
    check(np.isfinite(gain).all(), "final mean gain values are finite", failures)
    check(gain.is_monotonic_decreasing, "final ranking is sorted by decreasing mean gain", failures)
    check(np.isclose(gain.sum(), 1.0, atol=1e-10), "final mean gain sums to one", failures)
    check(np.isclose(pd.to_numeric(ranking["split_normalized_mean_50_models"]).sum(), 1.0, atol=1e-10), "final mean split importance sums to one", failures)
    check(pd.to_numeric(ranking["rank_across_imputations_min"]).ge(1).all(), "rank-stability minima are valid", failures)
    check(pd.to_numeric(ranking["rank_across_imputations_max"]).le(args.expected_foods).all(), "rank-stability maxima are valid", failures)

    fold_metrics = metrics[metrics["fold"].astype(str) != "overall_oof"].copy()
    overall_metrics = metrics[metrics["fold"].astype(str) == "overall_oof"].copy()
    check(len(fold_metrics) == n_models, f"metrics table contains {n_models} fold rows", failures)
    check(len(overall_metrics) == args.n_imputations, "metrics table contains five overall OOF rows", failures)
    check(finite(metrics, ["rmse", "mae", "r2"]), "all CV metrics are finite", failures)
    check((pd.to_numeric(metrics["rmse"]) > 0).all(), "all RMSE values are positive", failures)
    check((pd.to_numeric(metrics["mae"]) > 0).all(), "all MAE values are positive", failures)
    validation_totals = fold_metrics.groupby("imputation")["n_valid"].sum()
    check(bool((validation_totals == args.expected_participants).all()), "validation folds cover every participant once per imputation", failures)
    check(len(pooled) == 1, "pooled performance table has one row", failures)
    check(int(pooled.iloc[0]["n"]) == args.expected_participants, "pooled performance participant count is correct", failures)
    check(finite(pooled, ["rmse", "mae", "r2"]), "pooled performance metrics are finite", failures)

    prediction_columns = [f"oof_prediction_imputation_{i:02d}" for i in range(1, args.n_imputations + 1)]
    check(len(oof) == args.expected_participants, "OOF table has expected participants", failures)
    check(oof["eid"].nunique() == args.expected_participants, "OOF eids are unique", failures)
    check(finite(oof, [args.score_col] + prediction_columns + ["oof_prediction_mean_5_imputations"]), "outcome and all OOF predictions are finite", failures)
    recomputed_mean = oof[prediction_columns].mean(axis=1)
    check(np.allclose(recomputed_mean, oof["oof_prediction_mean_5_imputations"], atol=1e-12), "saved pooled OOF prediction equals five-prediction mean", failures)

    check(len(folds) == args.expected_participants, "fold-assignment table has expected participants", failures)
    check(folds["eid"].nunique() == args.expected_participants, "fold-assignment eids are unique", failures)
    check(set(folds["cv_fold"].astype(int)) == set(range(1, args.n_splits + 1)), "fold assignments contain folds one through ten", failures)
    check(oof[["eid", "cv_fold"]].equals(folds[["eid", "cv_fold"]]), "OOF and fold-assignment tables agree exactly", failures)
    check(len(excluded) == args.expected_excluded, f"excluded-eid table has {args.expected_excluded} rows", failures)
    check(excluded["eid"].nunique() == args.expected_excluded, "excluded eids are unique", failures)

    check(len(fold_diag) == expected_importance_rows, "fold residualization diagnostics have expected rows", failures)
    check(finite(fold_diag, ["training_residual_mean", "training_residual_sd", "training_ols_r_squared"]), "fold residualization diagnostics are finite", failures)
    check(np.abs(pd.to_numeric(fold_diag["training_residual_mean"])).max() < 1e-8, "training residual means are approximately zero", failures)
    check((pd.to_numeric(fold_diag["training_residual_sd"]) > 0).all(), "training residual SDs are positive", failures)
    check(len(full_diag) == args.n_imputations * args.expected_foods, "full-data residualization diagnostics have expected rows", failures)
    check(finite(full_diag, ["residual_mean_before_scaling", "residual_sd_before_scaling", "ols_r_squared"]), "full-data residualization diagnostics are finite", failures)
    check(np.abs(pd.to_numeric(full_diag["residual_mean_before_scaling"])).max() < 1e-8, "full-data residual means are approximately zero", failures)

    reference_eids = oof["eid"].reset_index(drop=True)
    residual_features = set("resid_" + food for food in ranking["food_group_variable"])
    for imputation, path in enumerate(residual_paths, 1):
        frame = pd.read_csv(path)
        check(len(frame) == args.expected_participants, f"residual dataset {imputation:02d} has expected participants", failures)
        check(frame["eid"].reset_index(drop=True).equals(reference_eids), f"residual dataset {imputation:02d} eid order agrees with OOF table", failures)
        check(residual_features.issubset(frame.columns), f"residual dataset {imputation:02d} has every residual feature", failures)
        residual_columns = sorted(residual_features)
        if residual_features.issubset(frame.columns):
            check(finite(frame, [args.score_col] + residual_columns), f"residual dataset {imputation:02d} analysis values are finite", failures)
            means = frame[residual_columns].mean().abs().max()
            sds = frame[residual_columns].std(ddof=0)
            check(means < 1e-8, f"residual dataset {imputation:02d} feature means are approximately zero", failures)
            check(np.allclose(sds, 1.0, atol=1e-8), f"residual dataset {imputation:02d} feature SDs equal one", failures)

    check(summary.get("organ") == args.organ, "summary organ is correct", failures)
    check(summary.get("outcome") == args.score_col, "summary outcome is correct", failures)
    check(summary.get("n_imputations") == args.n_imputations, "summary imputation count is correct", failures)
    check(summary.get("n_splits") == args.n_splits, "summary fold count is correct", failures)
    check(summary.get("n_lightgbm_models") == n_models, "summary model count is correct", failures)
    check(summary.get("n_selected_food_groups") == args.expected_foods, "summary food count is correct", failures)
    check(summary.get("n_after_selected_food_complete_cases") == args.expected_participants, "summary analysis cohort is correct", failures)
    check(summary.get("n_excluded_for_selected_food_or_outcome_missing") == args.expected_excluded, "summary exclusion count is correct", failures)
    check(summary.get("paper_alignment", {}).get("forward_stopping", "").startswith("not performed"), "summary records no forward stopping", failures)

    print("\n===== LIGHTGBM RANKING =====")
    print(ranking[["rank_by_lightgbm_gain", "food_group", "gain_normalized_mean_50_models", "rank_across_imputations_mean", "rank_across_imputations_sd", "rank_across_imputations_min", "rank_across_imputations_max"]].to_string(index=False))
    print("\n===== POOLED OOF PERFORMANCE =====")
    print(pooled.to_string(index=False))

    if failures:
        print(f"\nStep 05 validation FAILED with {len(failures)} issue(s).")
        raise SystemExit(1)
    print("\nStep 05 validation PASSED.")


if __name__ == "__main__":
    main()
