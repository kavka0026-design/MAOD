#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COVARIATES = [
    "total_energy_kcal_day",
    "age_at_recruitment",
    "sex",
    "ethnicity_broad",
    "townsend_deprivation_index",
    "education_years",
    "smoking_status",
    "physical_activity_met_min_week",
    "bmi",
    "hypertension_history",
    "diabetes_history",
    "cerebrovascular_disease_history",
    "other_cardiovascular_disease_history",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit multi-organ Step 05 inputs")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--selected-foods-csv", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--n-imputations", type=int, default=5)
    parser.add_argument("--expected-foods", type=int, required=True)
    return parser.parse_args()


def check(condition: bool, message: str, failures: list[str]) -> None:
    state = "PASS" if condition else "FAIL"
    print(f"[{state}] {message}")
    if not condition:
        failures.append(message)


def main() -> None:
    args = parse_args()
    failures: list[str] = []
    selected = pd.read_csv(args.selected_foods_csv)
    foods = selected["food_group_variable"].astype(str).tolist()

    print("===== STEP 05 SELECTED-FOOD AUDIT =====")
    check(len(foods) == args.expected_foods, f"selected table has {args.expected_foods} foods", failures)
    check(len(set(foods)) == len(foods), "selected foods are unique", failures)
    check("organ" in selected and "outcome" in selected, "selected table has organ and outcome", failures)
    if "organ" in selected:
        check(set(selected["organ"].dropna().astype(str)) == {args.organ}, "selected table organ is correct", failures)
    if "outcome" in selected:
        check(set(selected["outcome"].dropna().astype(str)) == {args.score_col}, "selected table outcome is correct", failures)

    required = ["eid", args.score_col] + foods + COVARIATES
    reference: pd.DataFrame | None = None
    common_complete_mask: pd.Series | None = None

    print("\n===== FIVE IMPUTATION TABLES =====")
    for imputation in range(1, args.n_imputations + 1):
        path = args.input_dir / f"{args.organ}_modeling_table_imputed_{imputation:02d}.csv.gz"
        check(path.exists(), f"imputation {imputation:02d} file exists", failures)
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        missing_columns = [column for column in required if column not in frame]
        check(not missing_columns, f"imputation {imputation:02d} has every required column", failures)
        if missing_columns:
            continue
        frame = frame[required].sort_values("eid").reset_index(drop=True)
        check(frame["eid"].notna().all(), f"imputation {imputation:02d} eid is complete", failures)
        check(not frame["eid"].duplicated().any(), f"imputation {imputation:02d} eid is unique", failures)
        check(frame[COVARIATES].isna().sum().sum() == 0, f"imputation {imputation:02d} covariates have no missing values", failures)

        outcome_numeric = pd.to_numeric(frame[args.score_col], errors="coerce")
        check(outcome_numeric.notna().all(), f"imputation {imputation:02d} outcome is complete", failures)
        check(np.isfinite(outcome_numeric).all(), f"imputation {imputation:02d} outcome is finite", failures)
        complete_mask = frame[[args.score_col] + foods].notna().all(axis=1)
        print(
            f"imputation {imputation:02d}: rows={len(frame)}, "
            f"complete_for_ml={int(complete_mask.sum())}, "
            f"excluded={int((~complete_mask).sum())}"
        )

        if reference is None:
            reference = frame
            common_complete_mask = complete_mask
        else:
            check(frame["eid"].equals(reference["eid"]), f"imputation {imputation:02d} eid order matches imputation 01", failures)
            check(complete_mask.equals(common_complete_mask), f"imputation {imputation:02d} complete-case mask matches imputation 01", failures)
            for column in [args.score_col] + foods:
                first = pd.to_numeric(reference[column], errors="coerce").to_numpy(float)
                current = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
                check(
                    np.allclose(first, current, equal_nan=True),
                    f"imputation {imputation:02d} non-imputed column matches: {column}",
                    failures,
                )

    print("\n===== SELECTED FOODS =====")
    for index, food in enumerate(foods, 1):
        print(index, food)

    if reference is not None and common_complete_mask is not None:
        print("\n===== EXPECTED ML COHORT =====")
        print("before_complete_case_restriction:", len(reference))
        print("after_complete_case_restriction:", int(common_complete_mask.sum()))
        print("excluded:", int((~common_complete_mask).sum()))

    if failures:
        print(f"\nStep 05 input audit FAILED with {len(failures)} issue(s).")
        raise SystemExit(1)
    print("\nStep 05 input audit PASSED.")


if __name__ == "__main__":
    main()
