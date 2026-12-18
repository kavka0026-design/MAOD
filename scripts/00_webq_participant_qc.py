#!/usr/bin/env python3
"""Oxford WebQ QC using participant-by-questionnaire-instance alignment.

The raw UKB exports are horizontal feature files. Duration, completion date and
energy may live in different CSVs, so all instance-level QC is performed only
after those fields are aligned by eid and WebQ instance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd



def split_csv(x: str) -> list[str]:
    return [v.strip() for v in x.split(",") if v.strip()]


def field_columns(header: list[str], field_id: str) -> list[str]:
    return [c for c in header if c.startswith(f"{field_id}-")]


def instance_columns(header: list[str], field_id: str, instance: int) -> list[str]:
    return [c for c in header if c.startswith(f"{field_id}-{instance}.")]


def first_nonmissing(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(np.nan, index=frame.index)
    return frame.bfill(axis=1).iloc[:, 0]


def sex_labels(x: pd.Series) -> pd.Series:
    number = pd.to_numeric(x, errors="coerce")
    text = x.astype(str).str.strip().str.lower()
    out = pd.Series("", index=x.index, dtype=object)
    out[number.eq(0) | text.isin(["female", "f", "woman"])] = "female"
    out[number.eq(1) | text.isin(["male", "m", "man"])] = "male"
    out[number.eq(2)] = "female"
    return out


def weekly_diet_variation(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index)
    result = pd.Series(False, index=frame.index)
    for col in frame.columns:
        numeric = pd.to_numeric(frame[col], errors="coerce")
        result |= numeric.eq(3) | frame[col].astype(str).str.strip().eq("3")
    return result


def reduce_source(path: Path, chunksize: int) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    sex_cols = field_columns(header, "31")
    diet_cols = field_columns(header, "1548")
    selected = ["eid"] + sex_cols + diet_cols
    for i in range(5):
        selected += instance_columns(header, "20082", i)
        selected += instance_columns(header, "105010", i)
        selected += instance_columns(header, "26002", i)
    selected = list(dict.fromkeys(selected))

    pieces = []
    for n, chunk in enumerate(
        pd.read_csv(path, usecols=selected, chunksize=chunksize, low_memory=False), start=1
    ):
        print(f"{path.name}: reducing chunk {n}", flush=True)
        out = pd.DataFrame({"eid": chunk["eid"]})
        if sex_cols:
            out["sex_raw"] = first_nonmissing(chunk[sex_cols])
        if diet_cols:
            out["qc_remove_diet_varies_weekly"] = weekly_diet_variation(chunk[diet_cols]).astype(int)

        for i in range(5):
            duration = instance_columns(header, "20082", i)
            completed = instance_columns(header, "105010", i)
            energy = instance_columns(header, "26002", i)
            if duration:
                out[f"duration_minutes_{i}"] = pd.to_numeric(
                    first_nonmissing(chunk[duration]), errors="coerce"
                )
            if completed:
                out[f"completion_date_{i}"] = first_nonmissing(chunk[completed])
            if energy:
                out[f"energy_kj_day_{i}"] = pd.to_numeric(
                    first_nonmissing(chunk[energy]), errors="coerce"
                )
        pieces.append(out)

    return pd.concat(pieces, ignore_index=True)


def combine_sources(parts: list[pd.DataFrame]) -> pd.DataFrame:
    out = parts[0].set_index("eid")
    for part in parts[1:]:
        out = out.combine_first(part.set_index("eid"))
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ukb-files", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--chunksize", default=5000, type=int)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = [Path(x) for x in split_csv(args.ukb_files)]
    wide = combine_sources([reduce_source(x, args.chunksize) for x in files])

    duration_cols = [f"duration_minutes_{i}" for i in range(5) if f"duration_minutes_{i}" in wide]
    if not duration_cols:
        raise ValueError("No Oxford WebQ duration columns found.")
    duration_values = wide[duration_cols].to_numpy(dtype=float).ravel()
    duration_values = duration_values[np.isfinite(duration_values)]
    duration_p5 = float(np.quantile(duration_values, 0.05))

    duration_frame = pd.DataFrame(index=wide.index)
    energy_frame = pd.DataFrame(index=wide.index)
    instance_rows = []
    for i in range(5):
        duration = pd.to_numeric(wide.get(f"duration_minutes_{i}"), errors="coerce")
        energy_kj = pd.to_numeric(wide.get(f"energy_kj_day_{i}"), errors="coerce")
        completed = duration.notna()
        passes = completed & duration.ge(duration_p5)
        duration_frame[str(i)] = duration
        energy_frame[str(i)] = (energy_kj / 4.184).where(passes)

        keep = completed
        if keep.any():
            instance_rows.append(pd.DataFrame({
                "eid": wide.loc[keep, "eid"],
                "webq_instance": i,
                "duration_minutes": duration.loc[keep],
                "completion_date": wide.loc[keep, f"completion_date_{i}"]
                    if f"completion_date_{i}" in wide else pd.NaT,
                "energy_kcal_day": (energy_kj / 4.184).loc[keep],
                "passes_duration_p5": passes.loc[keep].astype(int),
                "valid_for_diet_average": passes.loc[keep].astype(int),
            }))

    qc = pd.DataFrame({"eid": wide["eid"]})
    qc["sex_raw"] = wide.get("sex_raw", np.nan)
    qc["sex_label"] = sex_labels(qc["sex_raw"])
    qc["qc_remove_diet_varies_weekly"] = pd.to_numeric(
        wide.get("qc_remove_diet_varies_weekly", 0), errors="coerce"
    ).fillna(0).astype(int)
    qc["n_webq_instances_observed"] = duration_frame.notna().sum(axis=1)
    qc["n_webq_instances_below_duration_p5"] = (
        duration_frame.lt(duration_p5).sum(axis=1)
    )
    qc["n_webq_instances_after_duration_qc"] = duration_frame.ge(duration_p5).sum(axis=1)
    qc["has_any_webq"] = qc["n_webq_instances_observed"].gt(0).astype(int)
    qc["has_remaining_webq_after_duration_qc"] = (
        qc["n_webq_instances_after_duration_qc"].gt(0).astype(int)
    )
    qc["qc_remove_not_completed_any_webq"] = qc["has_any_webq"].eq(0).astype(int)
    qc["qc_remove_all_webq_below_duration_p5"] = (
        qc["has_any_webq"].eq(1) & qc["has_remaining_webq_after_duration_qc"].eq(0)
    ).astype(int)
    qc["total_energy_kcal_day_after_duration_qc"] = energy_frame.mean(axis=1, skipna=True)
    qc["n_energy_instances_after_duration_qc"] = energy_frame.notna().sum(axis=1)

    energy = qc["total_energy_kcal_day_after_duration_qc"]
    qc["qc_remove_missing_sex"] = qc["sex_label"].eq("").astype(int)
    qc["qc_remove_implausible_total_energy"] = (
        ((qc["sex_label"] == "female") & ((energy <= 500) | (energy >= 3500)))
        | ((qc["sex_label"] == "male") & ((energy < 800) | (energy >= 4200)))
    ).astype(int)

    flags = [
        "qc_remove_not_completed_any_webq",
        "qc_remove_all_webq_below_duration_p5",
        "qc_remove_diet_varies_weekly",
        "qc_remove_missing_sex",
        "qc_remove_implausible_total_energy",
    ]
    qc["qc_remove_any"] = qc[flags].any(axis=1).astype(int)
    qc["qc_keep"] = qc["qc_remove_any"].eq(0).astype(int)
    qc = qc.sort_values("eid")

    instances = pd.concat(instance_rows, ignore_index=True).sort_values(["eid", "webq_instance"])
    qc.to_csv(args.out_dir / "webq_qc_participants.csv", index=False)
    qc.loc[qc["qc_keep"].eq(1), ["eid"]].to_csv(
        args.out_dir / "webq_qc_keep_eids.csv", index=False
    )
    instances.to_csv(args.out_dir / "webq_instance_qc.csv", index=False)

    completed = qc[qc["has_any_webq"].eq(1)]
    summary = {
        "analysis_unit_before_aggregation": "participant x Oxford WebQ instance",
        "cross_file_alignment": "all relevant fields aligned by eid and WebQ instance before QC",
        "n_rows_total_eids_seen": int(len(qc)),
        "n_participants_completed_at_least_one_webq": int(len(completed)),
        "n_keep_after_qc": int(qc["qc_keep"].sum()),
        "duration_p5_minutes": duration_p5,
        "n_duration_values_for_p5": int(len(duration_values)),
        "exclusions_among_webq_participants": {f: int(completed[f].sum()) for f in flags},
        "missing_sex_rule": "excluded",
        "missing_energy_rule": "retained for covariate-only MICE",
        "energy_rule": "female <=500 or >=3500; male <800 or >=4200 kcal/day",
        "outputs": {
            "participant_qc": "webq_qc_participants.csv",
            "keep_eids": "webq_qc_keep_eids.csv",
            "instance_qc": "webq_instance_qc.csv",
        },
    }
    (args.out_dir / "webq_qc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
