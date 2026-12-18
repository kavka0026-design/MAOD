#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate multi-organ Step 03 food-wide association outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--expected-participants", type=int, required=True)
    parser.add_argument("--expected-candidates", type=int)
    parser.add_argument("--expected-fdr-robust", type=int)
    parser.add_argument("--log", type=Path)
    return parser.parse_args()


def check(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        print(f"[PASS] {message}")
    else:
        print(f"[FAIL] {message}")
        failures.append(message)


def p_values_valid(series: pd.Series) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    observed = numeric.dropna()
    return bool(((observed >= 0) & (observed <= 1)).all())


def validate_organ_columns(
    frame: pd.DataFrame,
    name: str,
    organ: str,
    score_col: str,
    failures: list[str],
) -> None:
    if frame.empty:
        return
    check("organ" in frame.columns, f"{name} has organ column", failures)
    check("outcome" in frame.columns, f"{name} has outcome column", failures)
    if "organ" in frame.columns:
        check(
            set(frame["organ"].dropna().astype(str)) == {organ},
            f"{name} organ values are {organ}",
            failures,
        )
    if "outcome" in frame.columns:
        check(
            set(frame["outcome"].dropna().astype(str)) == {score_col},
            f"{name} outcome values are {score_col}",
            failures,
        )


def main() -> None:
    args = parse_args()
    out = args.output_dir
    failures: list[str] = []

    paths = {
        "levels": out / "food_group_level_definitions.csv",
        "pair_imp": out / "food_wide_pairwise_per_imputation.csv.gz",
        "pairs": out / "food_wide_pairwise_rubin_pooled.csv",
        "rcs_imp": out / "food_wide_rcs_per_imputation.csv.gz",
        "rcs": out / "food_wide_rcs_rubin_pooled.csv",
        "candidates": out / "food_wide_model2_candidates.csv",
        "skipped": out / "food_wide_skipped_tests.csv",
        "summary": out / "step03_food_wide_association_mi_summary.json",
    }
    for name, path in paths.items():
        check(path.exists(), f"{name} output exists", failures)
    if failures:
        raise SystemExit("Missing required Step 03 outputs")

    levels = pd.read_csv(paths["levels"])
    pair_imp = pd.read_csv(paths["pair_imp"])
    pairs = pd.read_csv(paths["pairs"])
    rcs_imp = pd.read_csv(paths["rcs_imp"])
    rcs = pd.read_csv(paths["rcs"])
    candidates = pd.read_csv(paths["candidates"])
    try:
        skipped = pd.read_csv(paths["skipped"])
    except pd.errors.EmptyDataError:
        skipped = pd.DataFrame()
    summary = json.loads(paths["summary"].read_text())

    if args.log is not None:
        check(args.log.exists(), "log exists", failures)
        if args.log.exists():
            check(
                "Step 03 completed successfully." in args.log.read_text(),
                "log has successful completion marker",
                failures,
            )

    for name, frame in [
        ("level definitions", levels),
        ("pairwise per-imputation", pair_imp),
        ("pairwise pooled", pairs),
        ("RCS per-imputation", rcs_imp),
        ("RCS pooled", rcs),
        ("candidate table", candidates),
    ]:
        validate_organ_columns(
            frame, name, args.organ, args.score_col, failures
        )

    food_counts = levels.groupby("food_group_variable")["grade"].nunique()
    grade_distribution = food_counts.value_counts().sort_index()
    expected_distribution = {2: 5, 3: 6, 4: 12, 5: 11}
    check(len(food_counts) == 34, "level table contains 34 foods", failures)
    check(
        food_counts.between(2, 5).all(),
        "every food has between 2 and 5 discrete grades",
        failures,
    )
    check(
        grade_distribution.to_dict() == expected_distribution,
        "grade-count distribution matches the frozen common food data",
        failures,
    )
    consecutive = True
    for _, group in levels.groupby("food_group_variable"):
        observed = sorted(group["grade"].astype(int).unique().tolist())
        consecutive &= observed == list(range(1, len(observed) + 1))
    check(consecutive, "grades are consecutive and start at one", failures)

    pair_keys = [
        "model",
        "food_group_variable",
        "reference_grade",
        "comparison_grade",
    ]
    pair_m = pair_imp.groupby(pair_keys)["imputation"].nunique()
    check(
        bool((pair_m == 5).all()),
        "every discrete comparison has five imputation-specific fits",
        failures,
    )
    check(
        bool((pairs["m"] == 5).all()),
        "every pooled discrete comparison uses five imputations",
        failures,
    )
    check(
        bool((pairs["comparison_grade"] > pairs["reference_grade"]).all()),
        "all discrete contrasts use higher comparison grade than reference grade",
        failures,
    )

    if not rcs_imp.empty:
        rcs_keys = ["model", "food_group_variable", "term"]
        rcs_m = rcs_imp.groupby(rcs_keys)["imputation"].nunique()
        check(
            bool((rcs_m == 5).all()),
            "every fitted RCS term has five imputation-specific fits",
            failures,
        )
    check(
        bool((rcs["m"] == 5).all()),
        "every pooled RCS term uses five imputations",
        failures,
    )

    for name, frame, columns in [
        (
            "pairwise pooled",
            pairs,
            ["p_value", "fdr_bh_within_model_all_pairwise_tests"],
        ),
        (
            "RCS pooled",
            rcs,
            ["p_value", "fdr_bh_within_model_and_term"],
        ),
        (
            "candidate table",
            candidates,
            [
                "model2_min_pairwise_p",
                "model2_min_pairwise_fdr",
                "model2_rcs_nonlinear_p",
                "model2_rcs_nonlinear_fdr",
            ],
        ),
    ]:
        for column in columns:
            check(
                p_values_valid(frame[column]),
                f"{name} {column} values are within zero and one",
                failures,
            )

    check(len(candidates) == 34, "candidate table has 34 foods", failures)
    check(
        candidates["food_group_variable"].nunique() == 34,
        "candidate foods are unique",
        failures,
    )

    discrete_expected = (
        pd.to_numeric(candidates["model2_min_pairwise_p"], errors="coerce") < 0.05
    )
    nonlinear_expected = (
        pd.to_numeric(candidates["model2_rcs_nonlinear_p"], errors="coerce") < 0.05
    )
    candidate_expected = discrete_expected | nonlinear_expected
    robust_expected = (
        pd.to_numeric(candidates["model2_min_pairwise_fdr"], errors="coerce") < 0.05
    ) | (
        pd.to_numeric(candidates["model2_rcs_nonlinear_fdr"], errors="coerce") < 0.05
    )
    check(
        bool(
            (
                candidates["model2_any_discrete_pairwise_p_lt_0_05"].astype(bool)
                == discrete_expected
            ).all()
        ),
        "discrete-signal flag follows pooled Model-2 pairwise P below 0.05",
        failures,
    )
    check(
        bool(
            (
                candidates["model2_rcs_nonlinearity_p_lt_0_05"].astype(bool)
                == nonlinear_expected
            ).all()
        ),
        "RCS-signal flag follows pooled Model-2 nonlinear P below 0.05",
        failures,
    )
    check(
        bool(
            (candidates["scheme_c_candidate"].astype(bool) == candidate_expected).all()
        ),
        "Scheme-C flag is discrete OR nonlinear signal",
        failures,
    )
    check(
        bool(
            (candidates["robust_fdr_lt_0_05"].astype(bool) == robust_expected).all()
        ),
        "FDR-robust flag follows discrete OR nonlinear FDR below 0.05",
        failures,
    )

    candidate_count = int(candidate_expected.sum())
    robust_count = int(robust_expected.sum())
    if args.expected_candidates is not None:
        check(
            candidate_count == args.expected_candidates,
            f"candidate count equals {args.expected_candidates}",
            failures,
        )
    if args.expected_fdr_robust is not None:
        check(
            robust_count == args.expected_fdr_robust,
            f"FDR-robust count equals {args.expected_fdr_robust}",
            failures,
        )

    check(summary["organ"] == args.organ, "summary organ is correct", failures)
    check(
        summary["outcome"] == args.score_col,
        "summary outcome is correct",
        failures,
    )
    check(summary["n_imputations"] == 5, "summary records five imputations", failures)
    check(summary["n_food_groups"] == 34, "summary records 34 foods", failures)
    check(
        summary["n_participants"] == args.expected_participants,
        "summary participant count is correct",
        failures,
    )
    check(
        summary["n_model2_scheme_c_candidates"] == candidate_count,
        "summary candidate count agrees with candidate table",
        failures,
    )
    check(
        summary["n_model2_fdr_robust"] == robust_count,
        "summary FDR count agrees with candidate table",
        failures,
    )

    print()
    print("===== GRADE COUNT DISTRIBUTION =====")
    print(grade_distribution.to_string())
    print()
    print("===== CANDIDATE COUNTS =====")
    print("scheme_c_candidates:", candidate_count)
    print("fdr_robust:", robust_count)
    print("skipped_rows:", len(skipped))
    print()
    print(f"===== {args.organ.upper()} SCHEME-C CANDIDATES =====")
    display = candidates.loc[
        candidates["scheme_c_candidate"].astype(bool),
        [
            "food_group",
            "model2_min_pairwise_p",
            "model2_rcs_nonlinear_p",
            "model2_any_discrete_pairwise_p_lt_0_05",
            "model2_rcs_nonlinearity_p_lt_0_05",
            "robust_fdr_lt_0_05",
        ],
    ].sort_values(
        ["robust_fdr_lt_0_05", "model2_min_pairwise_p"],
        ascending=[False, True],
    )
    print(display.to_string(index=False))

    if failures:
        print()
        print(f"Step 03 validation FAILED with {len(failures)} issue(s).")
        raise SystemExit(1)
    print()
    print("Step 03 validation PASSED.")


if __name__ == "__main__":
    main()
