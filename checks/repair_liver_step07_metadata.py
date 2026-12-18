#!/usr/bin/env python3
"""Produce a tagged copy of the legacy Liver Step 07 outputs."""

import csv
import gzip
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def open_csv(path, mode):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode, encoding="utf-8", newline="")


def main(run):
    source = run / "07_shap_three_tree_models_mi"
    target = run / "07_shap_three_tree_models_mi_metadata_v2"
    summary_name = "step07_shap_three_tree_models_mi_summary.json"
    summary = json.loads((source / summary_name).read_text(encoding="utf-8"))
    tags = {"organ": "liver", "outcome": "liver_z_age_gap"}
    for key, expected in tags.items():
        if summary.get(key) != expected:
            raise ValueError(f"Unexpected {key} in source summary")
    if target.exists():
        raise FileExistsError(target)

    outputs = summary["outputs"]
    if len(outputs) != 9 or outputs.get("summary", "").rsplit("/", 1)[-1] != summary_name:
        raise ValueError("Expected eight CSV outputs and the Step 07 summary")
    names = {key: Path(value).name for key, value in outputs.items()}
    if len(set(names.values())) != 9:
        raise ValueError("Duplicate output filenames in source summary")

    counts = {}
    with TemporaryDirectory(prefix=".step07_metadata_", dir=run) as staging:
        stage = Path(staging)
        for key, name in names.items():
            if key == "summary":
                continue
            with open_csv(source / name, "rt") as src, open_csv(stage / name, "wt") as dst:
                reader = csv.reader(src)
                writer = csv.writer(dst)
                header = next(reader)
                if len(header) != len(set(header)):
                    raise ValueError(f"Duplicate columns in {name}")
                existing = {tag: header.index(tag) for tag in tags if tag in header}
                missing = [tag for tag in tags if tag not in existing]
                writer.writerow(missing + header)
                n_rows = 0
                for row in reader:
                    if len(row) != len(header):
                        raise ValueError(f"Invalid CSV row width in {name} at line {reader.line_num}")
                    for tag, index in existing.items():
                        if row[index] != tags[tag]:
                            raise ValueError(f"Conflicting {tag} in {name} at line {reader.line_num}")
                    writer.writerow([tags[tag] for tag in missing] + row)
                    n_rows += 1
                if n_rows == 0:
                    raise ValueError(f"Empty output table: {name}")
                counts[name] = n_rows

        summary["outputs"] = {key: str(target / name) for key, name in names.items()}
        summary["metadata_backfill"] = {"source_dir": str(source), "table_rows": counts}
        (stage / summary_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(target)

    for name, n_rows in counts.items():
        print(f"{name}: {n_rows} rows")
    print(f"Output: {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
