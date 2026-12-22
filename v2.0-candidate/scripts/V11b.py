#!/usr/bin/env python3
"""MAOD V11b. Apply frozen rules once, replay development results in place.
--verify checks the completed archive without reading intakes or rescoring.
"""
import argparse, csv, hashlib, json, os, sys, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

VERSION = "v2.0-candidate"
A = "V11a_153zzkln"
F = "V10f_08dtmtdk"
FOOD = "outputs/liver_paper_v2_20260906/01_food_206_34_decoded/food_groups_34_after_webq_qc.csv"
MEM = "outputs/phase2/11d4_pmkvb16z/cohort_membership.csv.gz"
FOOD_HASH = "03c5271b1b545a50bfd56763231dec4ce25c7a7c07a34ac2f1688a3e4f15be61"
MEM_HASH = "32cad3fd0503cb8d48ece702958ca10ff6439d853104d7d0e089b64a96b8a92b"
PINS = {
    "boundaries.csv": "5277d07e9ee9e7092f741169b6f9d5bade8a5dae47d81e28ee7986bba94a3469",
    "component_rules.csv": "d034b85a94691fe78741f1a8cabf6fed029c10b62e0fac67be076ae55186ad1c",
    "organ_summary.csv": "b159c2b4888fe8e74d8482eb7fe2b9b1113c8aa56824caf8d71e085d21126c8a",
    "score_intervals.csv": "da3c8af26d060a09d73cb27d4b253dc1388108c4d3c5d4062deaae9924d02ca3",
    "source_hashes.csv": "7d27f46ed9da26d2ab8ba2c3bb59170591391d1f64965c66e8f91e9edc336e8e",
}
SIZE = dict(
    liver=8, adipose=6, pancreas=9, kidney=7, intestine=6, muscle=3, artery=5, immune=5
)
PLAN = dict(
    all=(185026, 183534),
    development=(18448, 18302),
    outside_development=(166578, 165232),
)
GRAIN = "fg_whole_grains_servings_day"
OUTPUTS = {
    "component_points.csv.gz",
    "eight_organ_scores.csv.gz",
    "development_checks.csv",
    "interval_counts.csv",
    "grade_counts.csv",
    "cohort_flow.csv",
    "score_summary_by_cohort.csv",
    "score_distribution_by_cohort.csv",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(p, n, cols=None):
    d = pd.read_csv(p, dtype={"eid": str}, usecols=cols, low_memory=False)
    check(
        len(d) == n
        and d.eid.is_unique
        and d.eid.str.fullmatch("[0-9]+", na=False).all(),
        "keys " + p.name,
    )
    return d.set_index("eid")


def align(d, idx):
    check(len(d) == len(idx) and idx.isin(d.index).all(), "participant set")
    return d.loc[idx]


def verified_inputs(root):
    a = root / VERSION / "audit" / A
    f = root / VERSION / "outputs" / F
    pins = {}

    def validate(p, pin=None):
        check(p.resolve() == p and p.is_file(), "path " + p.name)
        h = digest(p)
        check(pin is None or h == pin, "hash " + p.name)
        pins[str(p.relative_to(root))] = h

    validate(a / "audit.json")
    info = json.loads((a / "audit.json").read_bytes())
    check(
        info["step"] == "V11a"
        and info["version"] == VERSION
        and info["status"] == "PASSED"
        and info["hashes"] == PINS
        and info["script"]
        == "ec47f102559d797b53ae56041313b0f5c6ca2b2116ce1f79f9ddf7d12cdd384c",
        "V11a",
    )
    for k, h in PINS.items():
        validate(a / k, h)
    src = {r["path"]: r["sha256"] for r in rows(a / "source_hashes.csv")}
    validate(f / "audit.json", src[str((f / "audit.json").relative_to(root))])
    meta = json.loads((f / "audit.json").read_bytes())
    check(
        meta["version"] == VERSION
        and meta["step"] == "V10f"
        and meta["status"] == "PASSED"
        and meta["scored"] is True,
        "V10f",
    )
    for name in ["components.csv.gz", "scores.csv.gz"]:
        validate(f / name, meta["hashes"][name])
    validate(root / FOOD, FOOD_HASH)
    validate(root / MEM, MEM_HASH)
    return a, f, pins


def compare(d, ref, dev, kind):
    ref = align(ref, dev)
    check(set(ref) == set(d), kind + " columns")
    result = []
    for k in d:
        x = d[k].loc[dev].to_numpy(dtype=float)
        y = ref[k].to_numpy(dtype=float)
        miss = np.isnan(x) ^ np.isnan(y)
        bad = (x != y) & ~(np.isnan(x) | np.isnan(y))
        result.append(
            dict(
                kind=kind,
                variable=k,
                n=len(x),
                n_missing=int(np.isnan(x).sum()),
                missing_diff=int(miss.sum()),
                value_diff=int(bad.sum()),
            )
        )
    return result


def apply(food, rules, intervals, isdev, grain):
    cache = {}
    cols = {}
    freq = []
    grades = []
    for r in rules:
        o = r["organ"]
        col = r["column"]
        name = o + "__" + col
        cuts = json.loads(r["cuts"])
        bounds = json.loads(r["bounds"])
        pts = json.loads(r["points"])
        key = (col, tuple(bounds))
        if key not in cache:
            x = food[col].to_numpy(float)
            missing = np.isnan(x)
            check(
                np.array_equal(
                    missing, grain if col == GRAIN else np.zeros(len(x), bool)
                )
                and np.all(np.isfinite(x[~missing]) & (x[~missing] >= 0)),
                "intake " + col,
            )
            # Missing is a separate sentinel; finite values equal to a cut stay in the lower bin.
            labels = np.searchsorted(bounds, x, side="left").astype(np.int8)
            labels[missing] = -1
            cache[key] = labels
        labels = cache[key]
        v = np.array(pts + [np.nan], dtype=float)[labels]
        check(
            name not in cols and set(pts) == {0, 1} and len(pts) == len(bounds) + 1,
            name,
        )
        cols[name] = v
        tab = [t for t in intervals if t["component"] == name]
        check(len(tab) == len(pts), name + " intervals")
        mask = labels >= 0
        n = np.bincount(labels[mask], minlength=len(pts))
        nd = np.bincount(labels[mask & isdev], minlength=len(pts))
        for j, t in enumerate(tab):
            check(int(t["point"]) == pts[j], name + " point")
            freq.append(
                dict(
                    component=name,
                    grade=int(t["grade"]),
                    interval=t["interval"],
                    point=pts[j],
                    all=int(n[j]),
                    development=int(nd[j]),
                    outside_development=int(n[j] - nd[j]),
                    expected=int(t["n"]),
                    diff=int(nd[j]) - int(t["n"]),
                )
            )
        for j in range(1, len(cuts) + 2):
            items = [x for x in freq[-len(tab) :] if x["grade"] == j]
            check(items, name + " grade")
            grades.append(
                dict(
                    component=name,
                    grade=j,
                    **{
                        h: sum(t[h] for t in items)
                        for h in (
                            "all",
                            "development",
                            "outside_development",
                            "expected",
                            "diff",
                        )
                    }
                )
            )
    check(
        len(cols) == 49 and len(freq) == 200 and len(grades) == 198,
        "component coverage",
    )
    comp = pd.DataFrame(cols, index=food.index)
    total = pd.DataFrame(index=food.index)
    for o, size in SIZE.items():
        z = comp.filter(regex="^" + o + "__")
        check(z.shape[1] == size, o)
        y = z.sum(axis=1, min_count=size)
        check(
            y.dropna().between(0, size).all()
            and np.array_equal(
                y.isna(),
                grain if o in ("adipose", "intestine") else np.zeros(len(y), bool),
            ),
            o + " total",
        )
        total["MAOD_v2_" + o] = y
    return comp, total, freq, grades, len(cache)


def summaries(total, member):
    flow = []
    stats = []
    dist = []
    for g, (n, complete) in PLAN.items():
        sub = total if g == "all" else total.loc[member.cohort == g]
        check(
            len(sub) == n and sub.notna().all(axis=1).sum() == complete, "cohort " + g
        )
        flow.append(
            dict(
                cohort=g,
                n=n,
                n_complete_all_eight=complete,
                n_incomplete=n - complete,
                percent_complete=100 * complete / n,
            )
        )
        for o, k in SIZE.items():
            col = "MAOD_v2_" + o
            x = sub[col].dropna().astype(int)
            check(
                len(x) == (complete if o in ("adipose", "intestine") else n),
                g + " " + o,
            )
            stats.append(
                dict(
                    cohort=g,
                    organ=o,
                    score=col,
                    outcome_role="primary" if o == "liver" else "secondary",
                    max_possible=k,
                    n=n,
                    n_complete=len(x),
                    n_missing=n - len(x),
                    mean=x.mean(),
                    sd=x.std(ddof=1),
                    minimum=x.min(),
                    q1=x.quantile(0.25),
                    median=x.median(),
                    q3=x.quantile(0.75),
                    maximum=x.max(),
                )
            )
            for i, num in enumerate(np.bincount(x, minlength=k + 1)):
                dist.append(
                    dict(
                        cohort=g,
                        organ=o,
                        score=col,
                        value=i,
                        n=int(num),
                        percent_complete=100 * num / len(x),
                    )
                )
    check(len(dist) == 171 and len(stats) == 24, "summary sizes")
    for j in range(57):
        check(dist[j]["n"] == dist[j + 57]["n"] + dist[j + 114]["n"], "partition")
    return flow, stats, dist


def run(root, out):
    a, f, pins = verified_inputs(root)
    rules = rows(a / "component_rules.csv")
    cols = sorted({r["column"] for r in rules})
    check(len(cols) == 23 and Counter(r["organ"] for r in rules) == SIZE, "rule count")
    member = read(root / MEM, 185026)
    food = align(read(root / FOOD, 185026, ["eid"] + cols), member.index)
    devmask = member.cohort.eq("development").to_numpy()
    dev = member.index[devmask]
    grain = food[GRAIN].isna().to_numpy()
    check(
        len(dev) == 18448
        and member.cohort.isin(list(PLAN)[1:]).all()
        and np.array_equal(grain, member.whole_grains_missing.to_numpy())
        and np.array_equal(~grain, member.complete_all_eight.to_numpy()),
        "membership",
    )
    print(
        "Verified inputs", len(pins), "participants", len(food), "development", len(dev)
    )
    comp, total, freq, grades, num = apply(
        food, rules, rows(a / "score_intervals.csv"), devmask, grain
    )
    comparisons = compare(
        comp, read(f / "components.csv.gz", 18448), dev, "component"
    ) + compare(total, read(f / "scores.csv.gz", 18448), dev, "score")
    tables = dict(
        interval_counts=freq, grade_counts=grades, development_checks=comparisons
    )
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)
    checks = {
        t + "_n": sum(x["n"] for x in comparisons if x["kind"] == t)
        for t in ["component", "score"]
    }
    checks.update(
        {t: sum(x[t] for x in comparisons) for t in ["value_diff", "missing_diff"]}
    )
    checks.update(
        interval_abs_diff=sum(abs(x["diff"]) for x in freq),
        grade_abs_diff=sum(abs(x["diff"]) for x in grades),
    )
    print("Replay", checks)
    check(
        checks
        == dict(
            component_n=903952,
            score_n=147584,
            value_diff=0,
            missing_diff=0,
            interval_abs_diff=0,
            grade_abs_diff=0,
        ),
        "development replay",
    )
    flow, stats, dist = summaries(total, member)
    for name, data in zip(
        ["cohort_flow", "score_summary_by_cohort", "score_distribution_by_cohort"],
        [flow, stats, dist],
    ):
        tables[name] = data
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)
    print(pd.DataFrame(flow).to_string(index=False))
    for name, d in [("component_points", comp), ("eight_organ_scores", total)]:
        p = out / (name + ".csv.gz")
        d.to_csv(
            p,
            compression={"method": "gzip", "compresslevel": 3},
            float_format="%.0f",
            na_rep="",
        )
        z = read(p, len(d))
        check(
            z.index.equals(d.index)
            and z.columns.equals(d.columns)
            and np.array_equal(z.to_numpy(float), d.to_numpy(float), equal_nan=True),
            "readback " + name,
        )
    meta = dict(
        step="V11b",
        version=VERSION,
        status="PASSED",
        script=digest(Path(__file__)),
        pandas=pd.__version__,
        numpy=np.__version__,
        inputs=pins,
        binning_sets=num,
        development_checks=checks,
        cohorts=flow,
        rows={
            **{k: len(v) for k, v in tables.items()},
            "component_points": len(comp),
            "eight_organ_scores": len(total),
        },
        hashes={name: digest(out / name) for name in sorted(OUTPUTS)},
    )
    with (out / "audit.json").open("x") as h:
        json.dump(meta, h, indent=2)
    print("V11b PASSED")


def verify(out):
    info = json.loads((out / "audit.json").read_bytes())
    check(
        info["status"] == "PASSED"
        and info["step"] == "V11b"
        and info["version"] == VERSION
        and info["script"] == digest(Path(__file__))
        and set(info["hashes"]) == OUTPUTS,
        "manifest",
    )
    for k, h in info["hashes"].items():
        p = out / k
        check(p.resolve() == p and digest(p) == h, k)
    check(
        {
            r["cohort"]: (int(r["n"]), int(r["n_complete_all_eight"]))
            for r in rows(out / "cohort_flow.csv")
        }
        == PLAN,
        "flow",
    )
    for name, n in [
        ("grade_counts", 198),
        ("interval_counts", 200),
        ("development_checks", 57),
        ("score_distribution_by_cohort", 171),
        ("score_summary_by_cohort", 24),
    ]:
        table = rows(out / (name + ".csv"))
        check(
            len(table) == n
            and all(int(r[k]) == 0 for r in table for k in r if k.endswith("diff")),
            name,
        )
    print("V11b verification PASSED", out)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--verify", type=Path)
    args = ap.parse_args()
    root = args.root.resolve(strict=True)
    base = root / VERSION / "outputs"
    check(base.is_dir() and base.resolve() == base, "outputs path")
    if args.verify:
        out = args.verify.resolve(strict=True)
        check(out.parent == base and out.name.startswith("V11b_"), "verify path")
        return verify(out)
    out = Path(tempfile.mkdtemp(prefix="V11b_", dir=base))
    print("Output", out, flush=True)
    try:
        run(root, out)
    except Exception as exc:
        with (out / "review.json").open("x") as h:
            json.dump(dict(status="REVIEW", error=type(exc).__name__), h)
        raise


if __name__ == "__main__":
    main()
