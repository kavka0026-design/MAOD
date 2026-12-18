#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only audit of adipose age-gap sources and cohort overlap."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--food", type=Path, required=True)
    parser.add_argument("--raw-covariates", type=Path, required=True)
    parser.add_argument("--mice", type=Path, required=True)
    parser.add_argument("--old-table", type=Path)
    return parser.parse_args()


def describe_eids(name: str, frame: pd.DataFrame) -> None:
    print(
        name,
        "rows:", len(frame),
        "unique_eids:", frame["eid"].nunique(),
        "duplicate_eids:", int(frame["eid"].duplicated().sum()),
        "missing_eids:", int(frame["eid"].isna().sum()),
    )


def require_unique_eids(name: str, frame: pd.DataFrame) -> None:
    if frame["eid"].isna().any():
        raise ValueError(f"{name} contains missing eid values")
    if frame["eid"].duplicated().any():
        raise ValueError(f"{name} contains duplicate eid values")


def main() -> None:
    args = parse_args()

    score_header = pd.read_csv(args.score, nrows=0).columns.tolist()
    organ_columns = [col for col in score_header if col.endswith("_z_age_gap")]

    print("===== AVAILABLE ORGAN OUTCOMES =====")
    for number, column in enumerate(organ_columns, start=1):
        print(number, column)

    required_score_columns = {"eid", "adipose_z_age_gap"}
    missing_score_columns = required_score_columns - set(score_header)
    if missing_score_columns:
        raise ValueError(
            f"Score file lacks required columns: {sorted(missing_score_columns)}"
        )

    score = pd.read_csv(args.score, usecols=["eid", "adipose_z_age_gap"])
    score["adipose_z_age_gap"] = pd.to_numeric(
        score["adipose_z_age_gap"], errors="coerce"
    )

    food_header = pd.read_csv(args.food, nrows=0).columns.tolist()
    food_columns = [
        col
        for col in food_header
        if col.startswith("fg_") and col.endswith("_servings_day")
    ]
    if len(food_columns) != 34:
        raise ValueError(f"Expected 34 food groups, found {len(food_columns)}")
    food = pd.read_csv(args.food, usecols=["eid"] + food_columns)
    raw_covariates = pd.read_csv(args.raw_covariates)
    mice = pd.read_csv(args.mice)

    print()
    print("===== SOURCE STRUCTURE =====")
    describe_eids("score", score)
    describe_eids("food_34", food)
    describe_eids("raw_common_covariates", raw_covariates)
    describe_eids("mice_imputation_01", mice)

    for name, frame in [
        ("score", score),
        ("food_34", food),
        ("raw_common_covariates", raw_covariates),
        ("mice_imputation_01", mice),
    ]:
        require_unique_eids(name, frame)

    raw_ids = set(raw_covariates["eid"])
    mice_ids = set(mice["eid"])
    food_ids = set(food["eid"])
    adipose = score.loc[
        score["adipose_z_age_gap"].notna(),
        ["eid", "adipose_z_age_gap"],
    ].copy()
    adipose_ids = set(adipose["eid"])
    final_ids = adipose_ids & raw_ids & mice_ids & food_ids

    print()
    print("===== COMMON COHORT CONSISTENCY =====")
    print("raw_common_covariate_eids:", len(raw_ids))
    print("mice_imputation_01_eids:", len(mice_ids))
    print("raw_and_mice_eids_identical:", raw_ids == mice_ids)
    print("raw_common_eids_all_have_food_data:", raw_ids.issubset(food_ids))
    print("raw_common_eids_missing_food_record:", len(raw_ids - food_ids))

    print()
    print("===== ADIPOSE COHORT INTERSECTION =====")
    print("nonmissing_adipose_outcome_eids:", len(adipose_ids))
    print("adipose_eids_in_raw_common_cohort:", len(adipose_ids & raw_ids))
    print("adipose_eids_with_food_record:", len(adipose_ids & food_ids))
    print("final_four_way_intersection_eids:", len(final_ids))
    print("adipose_eids_excluded_from_final_intersection:", len(adipose_ids - final_ids))

    final_score = adipose.loc[
        adipose["eid"].isin(final_ids), "adipose_z_age_gap"
    ]
    print()
    print("===== FINAL ADIPOSE OUTCOME DISTRIBUTION =====")
    print("n:", len(final_score))
    print("mean:", float(final_score.mean()))
    print("sd:", float(final_score.std()))
    print("minimum:", float(final_score.min()))
    print("p01:", float(final_score.quantile(0.01)))
    print("median:", float(final_score.median()))
    print("p99:", float(final_score.quantile(0.99)))
    print("maximum:", float(final_score.max()))
    print("all_values_finite:", bool(np.isfinite(final_score).all()))

    food_final = food.loc[
        food["eid"].isin(final_ids), ["eid"] + food_columns
    ].copy()
    missing_by_food = (
        food_final[food_columns].isna().sum().sort_values(ascending=False)
    )
    print()
    print("===== FOOD MISSINGNESS IN FINAL INTERSECTION =====")
    print("food_group_count:", len(food_columns))
    print(
        "participants_missing_at_least_one_food:",
        int(food_final[food_columns].isna().any(axis=1).sum()),
    )
    print(
        "total_missing_food_cells:",
        int(food_final[food_columns].isna().sum().sum()),
    )
    print("food_groups_with_missing_values:")
    positive_missing = missing_by_food[missing_by_food > 0]
    print(positive_missing.to_string() if len(positive_missing) else "none")

    print()
    print("===== COMPARISON WITH DEPRECATED ADIPOSE COHORT =====")
    if args.old_table is not None and args.old_table.exists():
        old = pd.read_csv(args.old_table, usecols=["eid"])
        require_unique_eids("deprecated_adipose_table", old)
        old_ids = set(old["eid"])
        print("deprecated_cohort_eids:", len(old_ids))
        print("new_cohort_eids:", len(final_ids))
        print("intersection_eids:", len(old_ids & final_ids))
        print("deprecated_only_eids:", len(old_ids - final_ids))
        print("new_only_eids:", len(final_ids - old_ids))
        print("cohort_eids_identical:", old_ids == final_ids)
    else:
        print("deprecated table not supplied or not found")

    print()
    print("Adipose source audit completed successfully.")


if __name__ == "__main__":
    main()
