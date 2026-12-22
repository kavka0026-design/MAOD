"""MAOD v2.0-candidate. Rules first, optional server-only development scoring."""

import argparse, csv, hashlib, io, json, os, tempfile
from pathlib import Path
from collections import Counter
from bisect import bisect_left
from math import nextafter, inf

PIN = "dfda598e36d23690c3c7bd42456630da0e70ae9d14b8851e0b12a7a72c775442"
LIVER = "liver_paper_v2_20260906/"
FOOD = LIVER + "01_food_206_34_decoded/food_groups_34_after_webq_qc.csv"
IDS = LIVER + "10f_liver_primary_score/liver_primary_scores.csv.gz"
PINS = {
    FOOD: "03c5271b1b545a50bfd56763231dec4ce25c7a7c07a34ac2f1688a3e4f15be61",
    IDS: "dfdf1bba37bb55031a5d5e5216c90c43b264977dea7941fe5aa7ea57e8f39b60",
}
ORG = "liver adipose pancreas kidney intestine muscle artery immune".split()
N = dict(zip(ORG, [8, 6, 9, 7, 6, 3, 5, 5]))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def table(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def key(r):
    return r["organ"], r["food_group"]


def span(a, b):
    return ("[0" if a is None else "(" + str(a)) + (
        ", +∞)" if b is None else ", " + str(b) + "]"
    )


def build(src):
    audit = src / "audit.json"
    check(sha(audit) == PIN, "Unexpected V10b-3c-1 audit")
    for name, h in json.loads(audit.read_bytes())["hashes"].items():
        check(sha(src / name) == h, name)

    def read(name):
        with (src / (name + ".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    master = read("master_72")
    grades = read("grades")
    pairs = {
        (key(r), int(r["current_grade"]), int(r["other_grade"])): r
        for r in read("directed")
    }
    decisions = []
    rules = []
    parts = []
    spec = []
    for r in master:
        k = key(r)
        o, f = k
        c = r["proposal"]
        why = {"Alcohol": "酒类按方案排除", "Review": "按本轮决定排除待判组合"}.get(
            c, ""
        )
        decisions.append(
            dict(
                organ=o,
                food_group=f,
                organ_cn=r["organ_cn"],
                food_cn=r["food_cn"],
                category=c,
                source_status=r["status"],
                include=int(not why),
                exclusion=why,
                evidence=r["note"],
                v1_kept=r["v1_kept"],
            )
        )
        if why:
            continue
        g = sorted([x for x in grades if key(x) == k], key=lambda x: int(x["grade"]))
        m = len(g)
        low = int(r["min_beta_grades"])
        high = int(r["max_beta_grades"])
        q = sorted(set(float(g[0]["quintile_" + str(i)]) for i in range(0, 101, 20)))
        cuts = q[1:-1] if len(q) == 6 else q[:-1]
        check(len(cuts) == m - 1 and low != high, k)
        pts = {}
        notes = {}
        dual = {}
        for j, x in enumerate(g, 1):
            check(
                all(
                    bisect_left(cuts, float(x[t])) == j - 1
                    for t in ["lower_intake", "upper_intake", "median_intake"]
                ),
                str(k) + " bounds " + str(j),
            )
            a, b = [pairs.get((k, j, anchor), {}) for anchor in [low, high]]
            dual[j] = {
                t + "_" + s: p.get(s, "")
                for t, p in [("vs_min", a), ("vs_max", b)]
                for s in ["beta", "ci_low", "ci_high", "p_value", "q"]
            }
            if c in ["Adequacy", "Restriction"]:
                pts[j] = int(j != high)
                notes[j] = "最高β" if j == high else "非最高β"
            else:
                check(c == "Moderation" and 1 < low < m, k)
                if j == low:
                    pts[j] = 1
                    notes[j] = "最低β"
                elif j in (1, m, high):
                    pts[j] = 0
                    notes[j] = "最高β或两端"
                else:
                    above = float(a["ci_low"]) > 0
                    below = float(b["ci_high"]) < 0
                    if above != below:
                        pts[j] = int(below)
                        notes[j] = "仅低于最高β参照" if below else "仅高于最低β参照"
                    else:
                        notes[j] = "双显著分割" if above else "双不显著分割"
        steps = []
        segments = []
        split = {}
        code = []
        for j, x in enumerate(g, 1):
            left = cuts[j - 2] if j > 1 else None
            right = cuts[j - 1] if j < m else None
            if j in pts:
                intervals = [(left, right, pts[j])]
                code.append(str(pts[j]))
            else:
                med = float(x["median_intake"])
                check(
                    j - 1 in pts
                    and j + 1 in pts
                    and float(x["lower_intake"]) <= med < float(x["upper_intake"]),
                    k,
                )
                split[j] = med
                intervals = [(left, med, pts[j - 1]), (med, right, pts[j + 1])]
                code.append(f"({pts[j-1]}|{pts[j+1]})")
            for l, u, v in intervals:
                steps.append((l, u, v))
                if v:
                    segments.append(span(l, u))
                parts.append(
                    dict(
                        organ=o,
                        food_group=f,
                        grade=j,
                        category=c,
                        interval=span(l, u),
                        point=v,
                        reason=notes[j],
                        grade_n=x["n"],
                        grade_median=x["median_intake"],
                        beta=x["beta_vs_G1"],
                        ci_low=x["ci_low_vs_G1"],
                        ci_high=x["ci_high_vs_G1"],
                        **dual[j],
                    )
                )
        bounds = [s[1] for s in steps[:-1]]
        points = [s[2] for s in steps]
        check(sorted(set(bounds)) == bounds and set(points) == {0, 1}, k)
        for h, t in enumerate(bounds):
            check(
                bisect_left(bounds, t) == h
                and bisect_left(bounds, nextafter(t, inf)) == h + 1,
                k,
            )
        flag = c != "Moderation" and high != (1 if c == "Adequacy" else m)
        rules.append(
            dict(
                organ=o,
                food_group=f,
                organ_cn=r["organ_cn"],
                food_cn=r["food_cn"],
                category=c,
                G1_onward="G: " + "".join(code),
                one_point_servings_day=" ∪ ".join(segments),
                min_grade=low,
                max_grade=high,
                atypical_zero=int(flag),
                source_status=r["status"],
                food_group_variable=r["food_group_variable"],
            )
        )
        spec.append(
            dict(
                organ=o,
                food=f,
                column=r["food_group_variable"],
                cuts=cuts,
                bounds=bounds,
                points=points,
                n=[int(x["n"]) for x in g],
                split=split,
            )
        )
    check(
        Counter(x["organ"] for x in rules) == N
        and len(decisions) == 72
        and len(parts) == 200,
        "Totals",
    )
    check(
        Counter(x["category"] for x in rules)
        == dict(Adequacy=23, Moderation=9, Restriction=17),
        "Types",
    )
    check(
        [(s["organ"], s["food"], list(s["split"])) for s in spec if s["split"]]
        == [(o, "processed meats", [3]) for o in ("pancreas", "muscle")],
        "Splits",
    )
    counts = [
        dict(
            organ=o,
            max_score=N[o],
            **{
                c: sum(x["organ"] == o and x["category"] == c for x in decisions)
                for c in ["Adequacy", "Moderation", "Restriction", "Review", "Alcohol"]
            },
        )
        for o in ORG
    ]
    return {
        "decisions_72.csv": table(decisions),
        "rules_49.csv": table(rules),
        "intervals.csv": table(parts),
        "organ_counts.csv": table(counts),
        "rules.json": json.dumps(spec, indent=2).encode(),
    }, spec


def score(root, spec, out, verify):
    import pandas as pd
    import numpy as np

    for p, h in PINS.items():
        check(sha(root / p) == h, p)

    def read(p, cols, n):
        d = pd.read_csv(root / p, usecols=cols, dtype={"eid": str}, low_memory=False)
        check(
            d.eid.str.fullmatch("[0-9]+", na=False).all()
            and len(d) == d.eid.nunique() == n,
            p,
        )
        return d.set_index("eid")

    idx = read(IDS, ["eid"], 18448).index
    base = read(FOOD, ["eid"] + sorted({s["column"] for s in spec}), 185026).loc[idx]
    comp = pd.DataFrame(index=idx)
    tot = pd.DataFrame(index=idx)
    checks = []
    summary = []
    for s in spec:
        name = s["organ"] + "__" + s["column"]
        x = base[s["column"]].dropna()
        v = x.to_numpy(float)
        check((v >= 0).all() and np.isfinite(v).all(), name)
        g = np.searchsorted(s["cuts"], v, side="left")
        check(
            np.bincount(g, minlength=len(s["n"])).tolist() == s["n"],
            name + " grade counts",
        )
        y = np.array(s["points"])[np.searchsorted(s["bounds"], v, side="left")]
        ref = sum((v > t).astype(int) for t in s["bounds"])
        check(np.array_equal(y, np.take(s["points"], ref)) and set(y) == {0, 1}, name)
        comp[name] = pd.Series(y, index=x.index).reindex(idx).astype("Int64")
        left = right = ""
        for j, t in s["split"].items():
            z = v[g == j - 1]
            left = int((z <= t).sum())
            right = len(z) - left
            check(
                left * right > 0 and abs(float(np.median(z)) - t) < 1e-12,
                name + " split",
            )
        checks.append(
            dict(
                component=name,
                ones=int(y.sum()),
                zeros=len(y) - int(y.sum()),
                missing=len(idx) - len(y),
                split_le=left,
                split_gt=right,
            )
        )
    for o, n in N.items():
        d = comp.filter(regex="^" + o + "__")
        y = d.astype(float).sum(axis=1, min_count=n).astype("Int64")
        check(
            d.shape[1] == n
            and y.isna().equals(d.isna().any(axis=1))
            and y.dropna().between(0, n).all(),
            o,
        )
        check(
            y.isna().sum() == (146 if o in ("adipose", "intestine") else 0),
            o + " missing",
        )
        tot["MAOD_v2_" + o] = y
        summary.append(
            dict(
                organ=o,
                n=int(y.count()),
                missing=int(y.isna().sum()),
                mean=y.mean(),
                sd=y.std(),
                min=y.min(),
                max=y.max(),
            )
        )
    for name, df in [("components", comp), ("scores", tot)]:
        path = out / (name + ".csv.gz")
        if not verify:
            df.to_csv(path, compression="gzip")
        check(df.astype(float).equals(read_absolute(pd, path).astype(float)), name)
    return {"component_checks.csv": table(checks), "summary.csv": table(summary)}, dict(
        pandas=pd.__version__, numpy=np.__version__, sources=PINS
    )


def read_absolute(pd, path):
    return pd.read_csv(path, dtype={"eid": str}).set_index("eid")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for k in ("input", "dest", "verify", "server_outputs", "rules"):
        ap.add_argument(
            "--" + k.replace("_", "-"), type=Path, required=k in ["input", "dest"]
        )
    a = ap.parse_args()
    check(
        bool(a.rules) == bool(a.server_outputs),
        "Supply both --rules and --server-outputs for scoring",
    )
    blobs, spec = build(a.input)
    stage = "V10f" if a.rules else "V10c"
    dest = a.dest.resolve(strict=True)
    if a.rules:
        check(
            dest == (a.server_outputs.resolve().parent / "v2.0-candidate/outputs"),
            "Server output path",
        )
        for k, b in blobs.items():
            check((a.rules / k).read_bytes() == b, k)
        prior = json.loads((a.rules / "audit.json").read_bytes())
        check(
            prior["status"] == "PASSED"
            and prior["step"] == "V10c"
            and prior["script"] == sha(Path(__file__))
            and prior["prior"] == PIN,
            "Rules",
        )
    out = (
        a.verify.resolve(strict=True)
        if a.verify
        else Path(tempfile.mkdtemp(prefix=stage + "_", dir=dest))
    )
    check(out.parent == dest and out.name.startswith(stage + "_"), "destination")
    print("Output", out)
    meta = {}
    if a.rules:
        blobs, meta = score(a.server_outputs, spec, out, bool(a.verify))
        meta["rules"] = sha(a.rules / "rules.json")
    for name, data in blobs.items():
        if not a.verify:
            (out / name).write_bytes(data)
        check((out / name).read_bytes() == data, name)
    files = list(blobs) + (["components.csv.gz", "scores.csv.gz"] if a.rules else [])
    info = dict(
        status="PASSED",
        step=stage,
        version="v2.0-candidate",
        prior=PIN,
        script=sha(Path(__file__)),
        components=49,
        grades=198,
        intervals=200,
        scored=bool(a.rules),
        hashes={k: sha(out / k) for k in files},
        **meta,
    )
    audit = out / "audit.json"
    if not a.verify:
        audit.write_text(json.dumps(info, indent=2))
    check(json.loads(audit.read_bytes()) == info, "Audit")
    print(stage, "verification PASSED" if a.verify else "PASSED")


if __name__ == "__main__":
    main()
