#!/usr/bin/env python3
"""Add the last valid Oxford WebQ completion date; do not use dementia records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qc-dir", required=True, type=Path)
    args = parser.parse_args()

    qc_file = args.qc_dir / "webq_qc_participants.csv"
    instance_file = args.qc_dir / "webq_instance_qc.csv"
    qc = pd.read_csv(qc_file)
    instances = pd.read_csv(instance_file)

    instances["completion_date"] = pd.to_datetime(
        instances["completion_date"], errors="coerce"
    )
    valid = instances.loc[
        instances["valid_for_diet_average"].eq(1)
        & instances["completion_date"].dt.year.between(1930, 2100),
        ["eid", "completion_date"],
    ]
    anchor = valid.groupby("eid", as_index=False)["completion_date"].max()
    anchor = anchor.rename(columns={"completion_date": "last_valid_webq_completion_date"})

    qc = qc.drop(columns=[
        c for c in [
            "last_valid_webq_completion_date",
            "qc_remove_missing_last_valid_webq_date",
            "dementia_first_recorded_date",
            "qc_remove_prevalent_dementia_at_anchor",
        ] if c in qc.columns
    ])
    qc = qc.merge(anchor, on="eid", how="left")

    qc["qc_remove_missing_last_valid_webq_date"] = (
        qc["has_any_webq"].eq(1)
        & qc["last_valid_webq_completion_date"].isna()
    ).astype(int)

    flags = [
        "qc_remove_not_completed_any_webq",
        "qc_remove_all_webq_below_duration_p5",
        "qc_remove_diet_varies_weekly",
        "qc_remove_missing_sex",
        "qc_remove_implausible_total_energy",
        "qc_remove_missing_last_valid_webq_date",
    ]
    qc["qc_remove_any"] = qc[flags].fillna(0).astype(int).any(axis=1).astype(int)
    qc["qc_keep"] = qc["qc_remove_any"].eq(0).astype(int)
    qc["last_valid_webq_completion_date"] = pd.to_datetime(
        qc["last_valid_webq_completion_date"], errors="coerce"
    ).dt.date

    qc.to_csv(qc_file, index=False)
    qc.loc[qc["qc_keep"].eq(1), ["eid"]].to_csv(
        args.qc_dir / "webq_qc_keep_eids.csv", index=False
    )

    report = {
        "anchor_definition": "last completion date among Step-00 valid-for-diet-average instances",
        "use_of_dementia_records": "none; MAOD metabolic-age analysis does not exclude dementia",
        "n_with_anchor": int(qc["last_valid_webq_completion_date"].notna().sum()),
        "n_removed_missing_anchor": int(qc["qc_remove_missing_last_valid_webq_date"].sum()),
        "n_keep_after_anchor_qc": int(qc["qc_keep"].sum()),
    }
    (args.qc_dir / "00b_webq_anchor_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
