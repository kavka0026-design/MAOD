#!/usr/bin/env python3
"""MAOD V11a: metadata-only audit. No participant files, scoring or model fitting."""
import argparse, csv, hashlib, io, json, math, os, tempfile
from pathlib import Path
from collections import Counter
from bisect import bisect_left

VER = "v2.0-candidate"
N = dict(
    liver=8, adipose=6, pancreas=9, kidney=7, intestine=6, muscle=3, artery=5, immune=5
)
FP = "4976489500a29588c62b2a9e2dae24a430535151b7e5e535d18528edf66089ba"
OLD = "821b1bf274026d321159450abd37da9ff399acef625123c3ae330b200d04e1b1"
C_SHA = "31e5e6f50b36ae2c39ef112f51cf553f0e794c384125455efe568ac2f23c6e78"
KEY = "food_group_variable"


def check(cond, msg):
    if not cond:
        raise ValueError(str(msg))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def csvbytes(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def index(rows, fields):
    d = {tuple(r[k] for k in fields): r for r in rows}
    check(len(d) == len(rows), "duplicate " + str(fields))
    return d


def span(l, u):
    return ("[0" if l is None else "(" + str(l)) + (
        ", +∞)" if u is None else ", " + str(u) + "]"
    )


def audit(root):
    hashes = {}

    def read(folder, name, pin=None):
        p = folder / name
        check(p.resolve() == p and p.is_relative_to(root), p)
        b = p.read_bytes()
        h = sha(b)
        check(not pin or h == pin, "hash " + str(p))
        hashes[str(p.relative_to(root))] = h
        if name.endswith(".json"):
            return json.loads(b)
        return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))

    old = root / "inventory/phase2/11d1_tvmd_lfe"
    a = read(old, "audit.json", OLD)
    check(a["status"] == "PASSED" and a["fingerprint"] == FP, "Step 11d1")
    pins = {r["path"]: r["sha256"] for r in read(old, "source_hashes.csv")}
    check(
        len(pins) == 48
        and sha("".join(f"{k}\t{pins[k]}\n" for k in sorted(pins)).encode()) == FP,
        "legacy manifest",
    )
    legacy = {}
    for o in N:
        path = (
            "liver_paper_v2_20260906/10e_liver_primary_rules/liver_primary_rules.json"
            if o == "liver"
            else f"multi_organ_10e_rules_v1/{o}/rules.json"
        )
        spec = read(root / "outputs", path, pins[path])
        check(spec["organ"] == o and spec["unit"] == "servings/day", o)
        for c in spec["components"]:
            k = (o, c[KEY])
            check(k not in legacy, k)
            legacy[k] = c
    check(len(legacy) == 42 and len({k[1] for k in legacy}) == 23, "legacy components")
    base = root / VER / "outputs"
    b = base / "V10b3c1_uckiertq"
    c = base / "V10c_l8eoztib"
    f = base / "V10f_08dtmtdk"
    ac = read(c, "audit.json", C_SHA)
    ab = read(b, "audit.json", ac["prior"])
    af = read(f, "audit.json")
    check(
        af["step"] == "V10f"
        and af["scored"] is True
        and af["rules"] == ac["hashes"]["rules.json"]
        and all(
            af[k] == ac[k]
            for k in [
                "status",
                "script",
                "prior",
                "version",
                "components",
                "grades",
                "intervals",
            ]
        )
        and ac["status"] == "PASSED",
        "V10f provenance",
    )
    check(
        set(af["hashes"])
        == {
            "summary.csv",
            "component_checks.csv",
            "components.csv.gz",
            "scores.csv.gz",
        },
        "V10f manifest",
    )

    def get(folder, meta, name):
        return read(folder, name, meta["hashes"][name])

    grades = get(b, ab, "grades.csv")
    master = index(get(b, ab, "master_72.csv"), ["organ", "food_group"])
    direct = index(
        get(b, ab, "directed.csv"),
        ["organ", "food_group", "current_grade", "other_grade"],
    )
    dec = index(get(c, ac, "decisions_72.csv"), ["organ", "food_group"])
    rules = index(get(c, ac, "rules_49.csv"), ["organ", "food_group"])
    parts = get(c, ac, "intervals.csv")
    spec = index(get(c, ac, "rules.json"), ["organ", "food"])
    counts = index(get(c, ac, "organ_counts.csv"), ["organ"])
    checks = index(get(f, af, "component_checks.csv"), ["component"])
    summary = index(get(f, af, "summary.csv"), ["organ"])
    check(
        len(grades) == 291
        and len(direct) == 924
        and len(master) == 72
        and set(master) == set(dec),
        "evidence",
    )
    check(
        len(parts) == 200
        and len(rules) == 49
        and set(rules)
        == set(spec)
        == {k for k, r in dec.items() if r["include"] == "1"}
        and len(checks) == 49
        and len(counts) == len(summary) == 8,
        "coverage",
    )
    check(
        Counter(r["category"] for r in dec.values())
        == dict(Adequacy=23, Moderation=9, Restriction=17, Alcohol=11, Review=12),
        "classes",
    )
    for k, r in dec.items():
        check(
            r["category"] == master[k]["proposal"]
            and (k in rules) == (r["category"] not in ("Alcohol", "Review")),
            k,
        )
    check(
        {
            (o, r[KEY])
            for (o, food), r in rules.items()
            if dec[o, food]["v1_kept"] == "1"
        }
        == set(legacy),
        "v1 overlap",
    )
    comps = []
    intervals = []
    edges = []
    organs = []
    shared = {}
    splits = []
    seen = set()
    for k, r in rules.items():
        o, food = k
        col = r[KEY]
        s = spec[k]
        cat = r["category"]
        name = o + "__" + col
        check(
            col == s["column"] == master[k][KEY]
            and cat == dec[k]["category"]
            and name not in seen
            and food not in {"wine", "beer", "liquor"},
            k,
        )
        seen.add(name)
        g = sorted(
            [t for t in grades if (t["organ"], t["food_group"]) == k],
            key=lambda t: int(t["grade"]),
        )
        m = len(g)
        ns = [int(t["n"]) for t in g]
        check(
            2 <= m <= 5
            and min(ns) > 0
            and ns == s["n"]
            and [int(t["grade"]) for t in g] == list(range(1, m + 1)),
            k,
        )
        q = [float(g[0]["quintile_" + str(i)]) for i in range(0, 101, 20)]
        check(q == sorted(q) and all(math.isfinite(x) and x >= 0 for x in q), k)
        u = sorted(set(q))
        cuts = u[1:-1] if len(u) == 6 else u[:-1]
        check(
            len(cuts) == m - 1 and cuts == s["cuts"] == shared.setdefault(col, cuts), k
        )
        oldrule = legacy.get((o, col))
        if oldrule:
            check(cuts == oldrule["cuts"], "v1 cuts " + name)
        beta = [float(t["beta_vs_G1"]) for t in g]
        low = int(r["min_grade"])
        high = int(r["max_grade"])
        check(
            low != high
            and 1 <= low <= m
            and 1 <= high <= m
            and beta[low - 1] == min(beta)
            and beta[high - 1] == max(beta),
            k,
        )
        fixed = {}
        split = {}
        for j, t in enumerate(g, 1):
            obs = [
                float(t[h]) for h in ("lower_intake", "median_intake", "upper_intake")
            ]
            check(
                t[KEY] == col
                and t["model"] == "model2"
                and t["proposal"] == cat
                and obs == sorted(obs)
                and all(
                    math.isfinite(x) and x >= 0 and bisect_left(cuts, x) == j - 1
                    for x in obs
                )
                and sum(ns) + int(t["n_missing"]) == 18448,
                k,
            )
            if cat != "Moderation":
                fixed[j] = int(j != high)
            elif j == low:
                check(1 < j < m, k)
                fixed[j] = 1
            elif j in (1, m, high):
                fixed[j] = 0
            else:
                above = float(direct[o, food, str(j), str(low)]["ci_low"]) > 0
                below = float(direct[o, food, str(j), str(high)]["ci_high"]) < 0
                if above != below:
                    fixed[j] = int(below)
                else:
                    split[str(j)] = obs[1]
        check(split == s["split"], k)
        bounds = sorted(cuts + list(split.values()))
        check(bounds == s["bounds"] and bounds == sorted(set(bounds)), k)
        vals = []
        code = []
        expected_ones = 0
        windows = []
        h = checks[name,]
        for j, t in enumerate(g, 1):
            if j in fixed:
                v = [fixed[j]]
                freq = [ns[j - 1]]
                code.append(str(v[0]))
            else:
                v = [fixed[j - 1], fixed[j + 1]]
                freq = [int(h["split_le"]), int(h["split_gt"])]
                check(
                    min(freq) > 0
                    and sum(freq) == ns[j - 1]
                    and cuts[j - 2] < split[str(j)] < cuts[j - 1],
                    k,
                )
                splits.append((o, food, j))
                code.append(f"({v[0]}|{v[1]})")
            ps = [
                x
                for x in parts
                if (x["organ"], x["food_group"], int(x["grade"])) == (o, food, j)
            ]
            check(len(ps) == len(v), k)
            for x, pt, num in zip(ps, v, freq):
                i = len(vals)
                l = bounds[i - 1] if i else None
                u = bounds[i] if i < len(bounds) else None
                check(
                    x["interval"] == span(l, u)
                    and int(x["point"]) == pt
                    and int(x["grade_n"]) == ns[j - 1]
                    and x["category"] == cat
                    and float(x["beta"]) == beta[j - 1],
                    k,
                )
                if pt:
                    windows.append(x["interval"])
                expected_ones += pt * num
                vals.append(pt)
                intervals.append(
                    dict(
                        component=name,
                        grade=j,
                        lower_exclusive=l,
                        upper_inclusive=u,
                        interval=x["interval"],
                        point=pt,
                        n=num,
                        reason=x["reason"],
                    )
                )
        check(
            vals == s["points"]
            and set(vals) == {0, 1}
            and "G: " + "".join(code) == r["G1_onward"]
            and " ∪ ".join(windows) == r["one_point_servings_day"],
            k,
        )
        check(
            [int(h[a]) for a in ("ones", "zeros", "missing")]
            == [expected_ones, sum(ns) - expected_ones, 18448 - sum(ns)],
            "counts " + name,
        )
        for i, t in enumerate(bounds):
            for x in (math.nextafter(t, -math.inf), t, math.nextafter(t, math.inf)):
                if x >= 0:
                    check(
                        bisect_left(bounds, x)
                        == sum(x > b for b in bounds)
                        == i + int(x > t),
                        name,
                    )
            edges.append(
                dict(
                    component=name,
                    boundary=t,
                    kind="grade" if t in cuts else "within_grade_median",
                    at=vals[i],
                    above=vals[i + 1],
                )
            )
        prev = "".join(map(str, oldrule["grade_points"])) if oldrule else ""
        if oldrule:
            check(prev == master[k]["v1_code"], "legacy code " + name)
        comps.append(
            dict(
                organ=o,
                food=food,
                column=col,
                category=cat,
                v1_class=oldrule["category"] if oldrule else "",
                v1_code=prev,
                v2_code="".join(code),
                transition=(
                    "added"
                    if not prev
                    else (
                        "same"
                        if prev == "".join(code) and oldrule["category"] == cat
                        else "changed"
                    )
                ),
                cuts=json.dumps(cuts),
                split=json.dumps(split),
                bounds=json.dumps(bounds),
                points=json.dumps(vals),
                ones=expected_ones,
                missing=18448 - sum(ns),
            )
        )
    check(
        sorted(splits)
        == [("muscle", "processed meats", 3), ("pancreas", "processed meats", 3)]
        and sum(x["kind"] == "grade" for x in edges) == 149
        and len(edges) == 151
        and len(intervals) == 200
        and len(shared) == 23,
        "boundary totals",
    )
    for o, k in N.items():
        rows = [x for x in comps if x["organ"] == o]
        z = summary[o,]
        nm = 146 if o in ("adipose", "intestine") else 0
        check(
            len(rows) == int(counts[o,]["max_score"]) == k
            and [int(z[a]) for a in ("n", "missing", "min", "max")]
            == [18448 - nm, nm, 0, k]
            and sum(x["missing"] for x in rows) == nm,
            o,
        )
        nc = sum(len(json.loads(x["cuts"])) for x in rows)
        nb = sum(len(json.loads(x["bounds"])) for x in rows)
        organs.append(
            dict(
                organ=o,
                components=k,
                grades=nc + k,
                cuts=nc,
                splits=nb - nc,
                intervals=nb + k,
                added=sum(x["transition"] == "added" for x in rows),
                missing=nm,
            )
        )
    return dict(
        organ_summary=organs,
        component_rules=comps,
        score_intervals=intervals,
        boundaries=edges,
        source_hashes=[dict(path=p, sha256=h) for p, h in sorted(hashes.items())],
    )


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--verify", type=Path)
    args = ap.parse_args()
    root = args.root.resolve(strict=True)
    base = root / VER / "audit"
    check(base.is_dir() and base.resolve() == base, "audit directory")
    out = (
        args.verify.resolve(strict=True)
        if args.verify
        else Path(tempfile.mkdtemp(prefix="V11a_", dir=base))
    )
    check(out.parent == base and out.name.startswith("V11a_"), "audit path")
    print("Audit", out)
    try:
        tables = audit(root)
        blobs = {k + ".csv": csvbytes(rows) for k, rows in tables.items()}
        meta = dict(
            step="V11a",
            version=VER,
            status="PASSED",
            script=sha(Path(__file__).read_bytes()),
            v1_fingerprint=FP,
            components=49,
            unique_foods=23,
            grades=198,
            grade_cuts=149,
            within_grade_splits=2,
            scoring_boundaries=151,
            intervals=200,
            transition=Counter(x["transition"] for x in tables["component_rules"]),
            unit="servings/day",
            boundary="finite nonnegative; equality goes to lower interval; missing remains missing",
            individual_replay=False,
            rows={k: len(v) for k, v in tables.items()},
            hashes={k: sha(b) for k, b in blobs.items()},
        )
        blobs["audit.json"] = json.dumps(meta, indent=2, sort_keys=True).encode()
        for name, data in blobs.items():
            if not args.verify:
                with (out / name).open("xb") as file:
                    file.write(data)
            check((out / name).read_bytes() == data, "output mismatch " + name)
        print(blobs["organ_summary.csv"].decode("utf-8-sig"))
        print("Transitions", meta["transition"])
        for row in tables["component_rules"]:
            if row["transition"] != "same":
                print(
                    row["organ"],
                    row["food"],
                    row["transition"],
                    row["v1_code"] or "-",
                    "->",
                    row["v2_code"],
                )
        print("V11a verification PASSED" if args.verify else "V11a PASSED")
    except Exception as exc:
        if not args.verify:
            with (out / "review.json").open("x") as file:
                json.dump(dict(status="REVIEW", issue=str(exc)), file)
        raise


if __name__ == "__main__":
    main()
