#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate multi-organ MAOD Step 04")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--organ", required=True)
    parser.add_argument("--score-col", required=True)
    parser.add_argument("--expected-candidates", type=int, required=True)
    parser.add_argument("--expected-clusters", type=int, required=True)
    parser.add_argument("--expected-selected", type=int, required=True)
    parser.add_argument("--expected-pairs-above", type=int, required=True)
    parser.add_argument("--rho-threshold", type=float, default=0.50)
    parser.add_argument("--log", type=Path)
    return parser.parse_args()


def check(condition: bool, message: str, failures: list[str]) -> None:
    state = "PASS" if condition else "FAIL"
    print(f"[{state}] {message}")
    if not condition:
        failures.append(message)


def main() -> None:
    args = parse_args()
    out = args.output_dir
    failures: list[str] = []
    paths = {
        "correlation": out / "spearman_candidate_correlation.csv",
        "pairwise": out / "spearman_candidate_pairwise.csv",
        "linkage": out / "spearman_complete_linkage.csv",
        "clusters": out / "spearman_candidate_clusters.csv",
        "selected": out / "modeling_spearman_selected_food_groups.csv",
        "summary": out / "step04_spearman_hierarchical_summary.json",
    }
    for name, path in paths.items():
        check(path.exists(), f"{name} output exists", failures)
    if failures:
        raise SystemExit("Required Step 04 outputs are missing")

    corr = pd.read_csv(paths["correlation"], index_col=0)
    pairs = pd.read_csv(paths["pairwise"])
    linkage = pd.read_csv(paths["linkage"])
    clusters = pd.read_csv(paths["clusters"])
    selected = pd.read_csv(paths["selected"])
    summary = json.loads(paths["summary"].read_text())

    if args.log is not None:
        check(args.log.exists(), "log exists", failures)
        if args.log.exists():
            check(
                "Step 04 completed successfully." in args.log.read_text(),
                "log has successful completion marker",
                failures,
            )

    for name, frame in [
        ("pairwise table", pairs),
        ("linkage table", linkage),
        ("cluster table", clusters),
        ("selected-food table", selected),
    ]:
        check("organ" in frame, f"{name} has organ column", failures)
        check("outcome" in frame, f"{name} has outcome column", failures)
        if "organ" in frame:
            check(
                set(frame["organ"].dropna().astype(str)) == {args.organ},
                f"{name} organ values are correct",
                failures,
            )
        if "outcome" in frame:
            check(
                set(frame["outcome"].dropna().astype(str)) == {args.score_col},
                f"{name} outcome values are correct",
                failures,
            )

    n = args.expected_candidates
    expected_pair_count = n * (n - 1) // 2
    selected_mask = clusters["selected_for_modeling"].astype(str).str.lower().eq("true")
    above_recomputed = pd.to_numeric(pairs["abs_r"], errors="coerce").ge(args.rho_threshold)
    above_saved = pairs["above_threshold"].astype(str).str.lower().eq("true")

    check(len(clusters) == n, f"cluster table has {n} candidate rows", failures)
    check(
        clusters["food_group_variable"].nunique() == n,
        "candidate foods are unique in cluster table",
        failures,
    )
    check(
        clusters["cluster_id"].nunique() == args.expected_clusters,
        f"complete linkage produced {args.expected_clusters} clusters",
        failures,
    )
    check(
        len(selected) == args.expected_selected,
        f"selected-food table has {args.expected_selected} rows",
        failures,
    )
    check(
        selected["food_group_variable"].nunique() == len(selected),
        "selected foods are unique",
        failures,
    )
    check(
        len(pairs) == expected_pair_count,
        f"pairwise table has all {expected_pair_count} unique pairs",
        failures,
    )
    unordered_pairs = pairs.apply(
        lambda row: tuple(sorted((row["food_group_1_variable"], row["food_group_2_variable"]))),
        axis=1,
    )
    check(unordered_pairs.nunique() == len(pairs), "food pairs are unique", failures)
    check(
        np.isfinite(pd.to_numeric(pairs["spearman_r"], errors="coerce")).all(),
        "all Spearman correlations are finite",
        failures,
    )
    check(
        pd.to_numeric(pairs["abs_r"], errors="coerce").between(0, 1).all(),
        "all absolute correlations are between zero and one",
        failures,
    )
    check(
        np.allclose(
            pd.to_numeric(pairs["abs_r"]),
            np.abs(pd.to_numeric(pairs["spearman_r"])),
            atol=1e-12,
        ),
        "absolute correlations agree with signed correlations",
        failures,
    )
    check(
        bool((above_saved == above_recomputed).all()),
        "saved threshold flags agree with recomputed flags",
        failures,
    )
    check(
        int(above_saved.sum()) == args.expected_pairs_above,
        f"exactly {args.expected_pairs_above} pairs reach the threshold",
        failures,
    )

    foods = clusters["food_group_variable"].tolist()
    check(corr.shape == (n, n), f"correlation matrix is {n} by {n}", failures)
    check(set(corr.index) == set(foods), "correlation rows match candidates", failures)
    check(set(corr.columns) == set(foods), "correlation columns match candidates", failures)
    corr_ordered = corr.loc[foods, foods].to_numpy(float)
    check(np.isfinite(corr_ordered).all(), "correlation matrix is finite", failures)
    check(
        np.allclose(corr_ordered, corr_ordered.T, atol=1e-12),
        "correlation matrix is symmetric",
        failures,
    )
    check(
        np.allclose(np.diag(corr_ordered), 1.0, atol=1e-12),
        "correlation diagonal equals one",
        failures,
    )
    check(len(linkage) == n - 1, "linkage table contains n minus one merges", failures)

    representatives_per_cluster = clusters.groupby("cluster_id")[
        "selected_for_modeling"
    ].apply(lambda x: x.astype(str).str.lower().eq("true").sum())
    check(
        bool((representatives_per_cluster == 1).all()),
        "every cluster has exactly one representative",
        failures,
    )
    actual_sizes = clusters.groupby("cluster_id").size()
    saved_sizes = clusters.groupby("cluster_id")["cluster_size"].first()
    check(
        bool((actual_sizes == saved_sizes).all()),
        "saved cluster sizes are correct",
        failures,
    )
    check(
        set(selected["food_group_variable"])
        == set(clusters.loc[selected_mask, "food_group_variable"]),
        "selected table agrees with cluster representatives",
        failures,
    )

    for cluster_id, group in clusters.groupby("cluster_id"):
        expected = group.sort_values(
            ["scheme_c_evidence_p", "robust_fdr_lt_0_05", "food_group_variable"],
            ascending=[True, False, True],
            na_position="last",
        ).iloc[0]["food_group_variable"]
        observed = group.loc[
            group["selected_for_modeling"].astype(str).str.lower().eq("true"),
            "food_group_variable",
        ].iloc[0]
        check(
            observed == expected,
            f"cluster {cluster_id} representative follows frozen rule",
            failures,
        )

    check(summary.get("organ") == args.organ, "summary organ is correct", failures)
    check(summary.get("outcome") == args.score_col, "summary outcome is correct", failures)
    check(summary.get("n_candidate_food_groups") == n, "summary candidate count is correct", failures)
    check(
        summary.get("n_clusters") == args.expected_clusters,
        "summary cluster count is correct",
        failures,
    )
    check(
        summary.get("n_selected_food_groups") == args.expected_selected,
        "summary selected count is correct",
        failures,
    )
    check(
        summary.get("n_pairs_at_or_above_threshold") == args.expected_pairs_above,
        "summary threshold-pair count is correct",
        failures,
    )
    check(summary.get("linkage") == "complete", "summary records complete linkage", failures)
    check(
        summary.get("distance") == "1 - absolute Spearman rho",
        "summary records distance 1 minus absolute rho",
        failures,
    )
    check(
        np.isclose(summary.get("rho_threshold", np.nan), args.rho_threshold),
        "summary rho threshold is correct",
        failures,
    )

    print("\n===== HIGHEST ABSOLUTE CORRELATIONS =====")
    print(
        pairs.sort_values("abs_r", ascending=False)[
            ["food_group_1", "food_group_2", "n_pairwise_complete", "spearman_r", "abs_r"]
        ].head(20).to_string(index=False)
    )
    print("\n===== SELECTED FOODS =====")
    print(
        selected[
            ["cluster_id", "food_group_variable", "scheme_c_evidence_p", "robust_fdr_lt_0_05"]
        ].to_string(index=False)
    )

    if failures:
        print(f"\nStep 04 validation FAILED with {len(failures)} issue(s).")
        raise SystemExit(1)
    print("\nStep 04 validation PASSED.")


if __name__ == "__main__":
    main()
