#!/usr/bin/env python3
"""MAOD V10a. Reconstruct Model 2 evidence from frozen aggregate files only.
No model fitting, food classification, threshold optimization or scoring.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

VERSION = "v2.0-candidate"
PINS_SHA = "3b19aac2e04217c55ecec02a8c7c8556d84d20f6d61c0f622b62b7a0bc7a668b"
BOOT = "4a4855edfb3f39df8e7cd3d2b05f384b3a57895ddfb1a62b0d4d317a57993e67"
# foods, observed levels, unique contrasts, alcohol, Step 09 FDR-supported
EXPECT = dict(
    liver=(10, 41, 66, 1, 5),
    adipose=(9, 38, 63, 1, 5),
    pancreas=(10, 40, 63, 1, 8),
    kidney=(9, 37, 59, 1, 4),
    intestine=(9, 38, 65, 1, 4),
    muscle=(8, 33, 53, 2, 3),
    artery=(8, 29, 41, 2, 7),
    immune=(9, 35, 52, 2, 1),
)
KEY = "food_group_variable"
QP = "fdr_bh_within_model_all_pairwise_tests"
QR = "fdr_bh_within_model_and_term"
QUINT = ["quintile_" + str(i) for i in range(0, 101, 20)]
KNOT = ["knot_10", "knot_50", "knot_90"]
FIELDS = [
    "model2_min_pairwise_p",
    "model2_min_pairwise_fdr",
    "model2_rcs_nonlinear_p",
    "model2_rcs_nonlinear_fdr",
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    check(
        reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
        "CSV header",
    )
    rows = list(reader)
    check(all(None not in r and None not in r.values() for r in rows), "Ragged CSV")
    return rows


def encode(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def boolean(v):
    s = str(v).strip().lower()
    check(s in ("true", "false", "1", "0"), "Invalid boolean " + s)
    return s in ("1", "true")


def close(a, b, label):
    check(
        math.isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-8),
        f"{label}: {a} != {b}",
    )


def load(root, prior):
    check(
        prior.parent == root / "audit/maod_v2_candidate/myth"
        and prior.name.startswith("V00_"),
        "V00 directory",
    )
    path = prior / "audit.json"
    check(path.resolve() == path, "V00 path")
    data = path.read_bytes()
    a = json.loads(data)
    check(
        [a[k] for k in ("status", "version", "checked", "mismatches", "script")]
        == ["PASSED", VERSION, 78, [], BOOT],
        "V00 status/version/script",
    )
    manifest = Path(__file__).with_name("inputs.json").read_bytes()
    check(
        a["branch"] == "dev/v2.0-candidate-myth"
        and a["manifest"] == digest(manifest) == PINS_SHA,
        "MYTH manifest",
    )
    pins = json.loads(manifest)
    check(len(pins) == 78, "Input count")
    files = {}
    for name, h in pins.items():
        p = root / name
        check(p.resolve() == p and p.is_file(), name)
        blob = p.read_bytes()
        check(digest(blob) == h, "Changed since V00: " + name)
        if name.startswith("outputs/"):
            files[name] = blob
    check(len(files) == 65, "Input count")
    return files, digest(data)


def verified(row, fits, n, qkey):
    """Independent scalar Rubin replay, using Step 03 degrees of freedom."""
    check(
        int(row["m"]) == 5
        and sorted(int(f["imputation"]) for f in fits) == [1, 2, 3, 4, 5],
        "Expected five distinct imputations",
    )
    check(all(int(f["n"]) == n for f in fits + [row]), "Model n")
    x = np.array([float(f["beta"]) for f in fits])
    u = np.array([float(f["variance"]) for f in fits])
    check(
        np.isfinite(x).all() and np.isfinite(u).all() and min(u) >= 0,
        "Invalid MI inputs",
    )
    b, w, extra = float(x.mean()), float(u.mean()), 1.2 * float(x.var(ddof=1))
    se = math.sqrt(w + extra)
    check(se > 0, "Zero SE")
    law = stats.t(4 * (1 + w / extra) ** 2) if w > 0 and extra > 0 else stats.norm
    half = law.ppf(0.975) * se
    for key, val in dict(
        beta=b,
        se=se,
        ci_low=b - half,
        ci_high=b + half,
        p_value=2 * law.sf(abs(b / se)),
    ).items():
        close(row[key], val, "Rubin " + key)
    d = {k: float(row[k]) for k in ("beta", "se", "ci_low", "ci_high", "p_value")}
    d["q"] = float(row[qkey])
    p, q = d["p_value"], d["q"]
    check(
        0 <= p <= 1
        and 0 <= q <= 1
        and p <= q + 1e-10
        and d["ci_low"] <= d["beta"] <= d["ci_high"],
        "P/q/CI",
    )
    check(
        abs(p - 0.05) < 1e-10 or (p < 0.05) == (d["ci_low"] > 0 or d["ci_high"] < 0),
        "P vs CI",
    )
    return d


def series(rows, fits, keys, n, qkey):
    def key(r):
        return tuple(int(r[k]) if k != "term" else r[k] for k in keys)

    by = defaultdict(list)
    for f in fits:
        by[key(f)].append(f)
    check(
        len(by) == len(rows) and set(by) == {key(r) for r in rows},
        "MI/pooled key mismatch",
    )
    return {key(r): verified(r, by[key(r)], n, qkey) for r in rows}


def food(s, db, t):
    o, k, name = s["organ"], s[KEY], s["food_group"]
    check(k == "fg_" + name.replace(" ", "_") + "_servings_day", "Variable label")
    alcohol = name in {"beer", "wine", "liquor"}
    base = dict(
        organ=o,
        outcome=o + "_z_age_gap",
        model="model2",
        food_group_variable=k,
        food_group=name,
        alcohol=alcohol,
        review_non_alcohol=not alcohol,
    )
    check(
        s["outcome"] == base["outcome"] and boolean(s["selected_for_organ_signature"]),
        "Signature",
    )
    check(
        all(r["food_group"] == name for rows in db.values() for r in rows),
        "Label mismatch",
    )
    levels = sorted(db["levels"], key=lambda r: int(r["grade"]))
    g = list(range(1, len(levels) + 1))
    check(2 <= len(g) <= 5 and [int(r["grade"]) for r in levels] == g, "Grade sequence")
    n = sum(int(r["n"]) for r in levels)
    qu = [float(levels[0][a]) for a in QUINT]
    check(qu == sorted(qu) and 0 <= qu[0] < qu[-1] < math.inf, "Quintiles")
    last = -math.inf
    for r in levels:
        lo, mid, hi = [float(r[a + "_intake"]) for a in ("lower", "median", "upper")]
        check(
            last < lo <= mid <= hi
            and int(r["n"]) > 0
            and 18448 - n == int(r["n_missing"]) >= 0,
            "Intake range or counts",
        )
        check(
            [float(r[a]) for a in QUINT] == qu
            and r["level_rule"] == levels[0]["level_rule"]
            and boolean(r["zero_only"]) == (hi == lo == 0),
            "Level metadata",
        )
        last = hi
    close(qu[0], levels[0]["lower_intake"], "Minimum")
    close(qu[-1], last, "Maximum")
    pairs = series(
        db["pairs"], db["pi"], ["reference_grade", "comparison_grade"], n, QP
    )
    check(set(pairs) == set(combinations(g, 2)), "Missing or reversed pair")
    rc = series(db["rcs"], db["ri"], ["term"], n, QR)
    rs = dict(base, n=n, available=bool(rc), skip_reason="")
    if rc:
        check(set(rc) == {("linear",), ("nonlinear",)} and not db["skip"], "RCS terms")
        knots = [float(db["rcs"][0][a]) for a in KNOT]
        check(qu[0] <= knots[0] < knots[1] < knots[2] <= qu[-1], "RCS knots")
        for r in db["rcs"] + db["ri"]:
            for a, v in zip(KNOT, knots):
                close(r[a], v, a)
    else:
        check(
            len(db["skip"]) == 1 and "RCS" in db["skip"][0]["reason"],
            "Missing RCS reason",
        )
        rs["skip_reason"] = db["skip"][0]["reason"]
        knots = [""] * 3
    rs.update(zip(KNOT, knots))
    for term in ("linear", "nonlinear"):
        for a in ("beta", "se", "ci_low", "ci_high", "p_value", "q"):
            rs[term + "_" + a] = rc.get((term,), {}).get(a, "")
    t["rcs"].append(rs)
    (c,) = db["candidate"]
    vals = [min(d[a] for d in pairs.values()) for a in ("p_value", "q")]
    vals += [rs["nonlinear_p_value"], rs["nonlinear_q"]]
    for a, v in zip(FIELDS, vals):
        for source in (c, s):
            if v == "":
                check(source[a].lower() in ("", "nan"), "Unexpected " + a)
            else:
                close(source[a], v, a)
    robust = vals[1] < 0.05 or (rc != {} and vals[3] < 0.05)
    check(
        robust
        == boolean(c["robust_fdr_lt_0_05"])
        == boolean(s["fdr_robust_signature_core"]),
        "FDR flag",
    )
    beta = {1: 0.0, **{j: pairs[1, j]["beta"] for j in g[1:]}}
    extremes = [
        [i for i in g if abs(beta[i] - fn(beta.values())) <= 1e-12] for fn in (min, max)
    ]
    t["foods"].append(
        dict(
            base,
            n=n,
            n_missing=18448 - n,
            grades=len(g),
            pairs=len(pairs),
            min_beta_grades="|".join(map(str, extremes[0])),
            max_beta_grades="|".join(map(str, extremes[1])),
            fdr_supported=robust,
            rcs_available=bool(rc),
            **dict(zip(FIELDS, vals)),
        )
    )
    for (i, j), d in sorted(pairs.items()):
        close(beta[j] - beta[i], d["beta"], "G1 contrast identity")
        t["pairs"].append(
            dict(base, n=n, m=5, reference_grade=i, comparison_grade=j, **d)
        )
    for i, r in zip(g, levels):
        fields = [
            "level_rule",
            *QUINT,
            "grade",
            "n",
            "n_missing",
            "median_intake",
            "lower_intake",
            "upper_intake",
            "zero_only",
        ]
        a = dict(base, **{x: r[x] for x in fields}, beta_vs_G1=beta[i])
        for x in ("se", "ci_low", "ci_high", "p_value", "q"):
            a[x + "_vs_G1"] = pairs[1, i][x] if i != 1 else ""
        lower, higher = [], []
        for j in g:
            if i == j:
                continue
            d = pairs[min(i, j), max(i, j)].copy()
            if i < j:
                d.update(beta=-d["beta"], ci_low=-d["ci_high"], ci_high=-d["ci_low"])
            close(d["beta"], beta[i] - beta[j], "Directed contrast")
            if d["ci_high"] < 0:
                lower.append(str(j))
            elif d["ci_low"] > 0:
                higher.append(str(j))
            t["directed"].append(
                dict(base, n=n, m=5, current_grade=i, other_grade=j, **d)
            )
        a.update(lower_gap_than="|".join(lower), higher_gap_than="|".join(higher))
        t["grades"].append(a)


def build(files):
    (sig,) = [
        read_csv(v)
        for k, v in files.items()
        if Path(k).name == "multi_organ_signature_foods.csv"
    ]
    check(len(sig) == len({(s["organ"], s[KEY]) for s in sig}) == 72, "Step 09 keys")
    t = defaultdict(list)
    sources = dict(
        levels="food_group_level_definitions.csv",
        candidate="food_wide_model2_candidates.csv",
        pairs="food_wide_pairwise_rubin_pooled.csv",
        pi="food_wide_pairwise_per_imputation.csv.gz",
        rcs="food_wide_rcs_rubin_pooled.csv",
        ri="food_wide_rcs_per_imputation.csv.gz",
        skip="food_wide_skipped_tests.csv",
    )
    for o, expected in EXPECT.items():
        blobs = {
            Path(k).name: v
            for k, v in files.items()
            if k.startswith("outputs/" + o + "_paper_v2_")
        }
        meta = json.loads(blobs["step03_food_wide_association_mi_summary.json"])
        y = o + "_z_age_gap"
        check(
            [
                meta[k]
                for k in (
                    "organ",
                    "outcome",
                    "n_imputations",
                    "n_participants",
                    "n_food_groups",
                )
            ]
            == [o, y, 5, 18448, 34],
            o + " summary",
        )
        data = defaultdict(lambda: defaultdict(list))
        for a, f in sources.items():
            rows = read_csv(
                gzip.decompress(blobs[f]) if f.endswith(".gz") else blobs[f]
            )
            for r in rows:
                if o != "liver" or "organ" in r or "outcome" in r:
                    check(r["organ"] == o and r["outcome"] == y, o + " " + f)
                if a in ("levels", "candidate") or r["model"] == "model2":
                    data[r[KEY]][a].append(r)
        selected = [s for s in sig if s["organ"] == o]
        for s in selected:
            try:
                food(s, data[s[KEY]], t)
            except Exception as exc:
                raise ValueError(o + " " + s[KEY] + ": " + str(exc)) from exc
        ff = [r for r in t["foods"] if r["organ"] == o]

        def total(a):
            return sum(r[a] for r in ff)

        actual = (
            len(ff),
            total("grades"),
            total("pairs"),
            total("alcohol"),
            total("fdr_supported"),
        )
        check(actual == expected, f"{o}: {actual} expected {expected}")
        names = {r["food_group"] for r in ff}
        check(
            "wine" in names and ("beer" in names) == (expected[3] == 2), o + " alcohol"
        )
        counts = dict(
            zip(("foods", "grades", "pairs", "alcohol", "fdr_supported"), actual)
        )
        t["organ_counts"].append(
            dict(
                organ=o,
                water="water" in names,
                **counts,
                review_non_alcohol=len(ff) - total("alcohol"),
                rcs_available=total("rcs_available"),
            )
        )
        print(o, counts, "water", "water" in names)
    t["review_61"] = [r for r in t["foods"] if r["review_non_alcohol"]]
    check(
        {k: len(v) for k, v in t.items()}
        == dict(
            foods=72,
            grades=291,
            pairs=462,
            directed=924,
            rcs=72,
            organ_counts=8,
            review_61=61,
        ),
        "Output counts",
    )
    return t


def annotate(t):
    """Report observed ranges and the original finite Step 03 bin separately."""
    index = {(r["organ"], r[KEY]): r for r in t["foods"]}
    selected = []
    for r in t["grades"]:
        item = index[r["organ"], r[KEY]]
        breaks = sorted({float(r[q]) for q in QUINT})
        bounds = breaks if len(breaks) == 6 else [breaks[0]] + breaks
        grade = int(r["grade"])
        check(len(bounds) == item["grades"] + 1, "Unexpected empty or missing bin")
        low, high = bounds[grade - 1 : grade + 1]
        left = float(r["lower_intake"])
        right = float(r["upper_intake"])
        check(
            (left >= low if grade == 1 else left > low) and right <= high,
            "Grade boundary",
        )
        is_min = str(grade) in item["min_beta_grades"].split("|")
        r.update(
            step03_lower=low,
            step03_upper=high,
            lower_inclusive=grade == 1,
            upper_inclusive=True,
            minimum_beta=is_min,
            unit="servings/day",
        )
        if is_min:
            selected.append(
                dict(
                    r,
                    all_minima=item["min_beta_grades"],
                    rcs_available=item["rcs_available"],
                    fdr_supported=item["fdr_supported"],
                )
            )
    check(
        {(x["organ"], x[KEY]) for x in selected} == set(index), "Minimum grade coverage"
    )
    t["minimum_grades"] = selected
    t["review_61"] = [
        dict(
            x,
            step03_minimum_bins=" | ".join(
                ("[" if m["lower_inclusive"] else "(")
                + str(m["step03_lower"])
                + ", "
                + str(m["step03_upper"])
                + "]"
                for m in selected
                if (m["organ"], m[KEY]) == (x["organ"], x[KEY])
            ),
        )
        for x in t["foods"]
        if x["review_non_alcohol"]
    ]
    check(len(t["review_61"]) == 61, "Nonalcohol coverage")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "MAOD")
    ap.add_argument("--prior", type=Path, required=True, help="Passed V00 directory")
    ap.add_argument(
        "--verify",
        type=Path,
        help="Reconstruct in memory and compare an existing result",
    )
    args = ap.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    parent = root / "outputs/maod_v2_candidate/myth"
    check(parent.resolve() == parent and parent.is_dir(), "Unsafe or missing outputs")
    out = (
        args.verify.absolute()
        if args.verify
        else Path(tempfile.mkdtemp(prefix="V10a_", dir=parent))
    )
    check(
        out.parent == parent and out.name.startswith("V10a_") and out.resolve() == out,
        "Output path",
    )
    print("Output", out, flush=True)
    report = dict(
        status="FAILED",
        version=VERSION,
        step="V10a",
        branch="dev/v2.0-candidate-myth",
        script_sha256=digest(Path(__file__).read_bytes()),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        manifest_sha256=PINS_SHA,
        prior=args.prior.name,
    )
    try:
        files, prior_hash = load(root, args.prior.absolute())
        tables = build(files)
        annotate(tables)
        hashes = {}
        for k, rows in tables.items():
            path = out / (k + ".csv")
            blob = encode(rows)
            if not args.verify:
                with path.open("xb") as f:
                    f.write(blob)
            check(
                not path.is_symlink() and path.read_bytes() == blob,
                "Output mismatch " + path.name,
            )
            hashes[path.name] = digest(blob)
        report.update(
            prior_sha256=prior_hash,
            verified=78,
            rows={k: len(v) for k, v in tables.items()},
            hashes=hashes,
            method="Model 2. Pairs comparison-reference, directed current-other. "
            "Nominal CI. Original BH q. Extrema ties within 1e-12. No scoring.",
            status="PASSED",
        )
        if args.verify:
            check(
                not (out / "audit.json").is_symlink()
                and json.loads((out / "audit.json").read_bytes()) == report,
                "Audit mismatch",
            )
    except Exception as exc:
        report.update(status="FAILED", error=str(exc))
        raise
    finally:
        if not args.verify:
            with (out / "audit.json").open("x") as f:
                json.dump(report, f, indent=2)
    print(report["rows"])
    print("V10a verification PASSED" if args.verify else "V10a PASSED")


if __name__ == "__main__":
    main()
