"""Audit V12a aggregate tables, or validate the six printed result sections. Standard library only."""

import argparse, csv, hashlib, io, json, math, os, re, tempfile, zipfile
from pathlib import Path
from itertools import combinations
from statistics import mean

O = "liver adipose pancreas kidney intestine muscle artery immune".split()
T = "MAOD DASH aMED hPDI17".split()
M = dict(
    A=[0],
    B=[1],
    C=[2],
    D=[0, 1],
    E=[0, 2],
    F=[0, 1, 2],
    G=[3],
    H=[0, 3],
    I=[0, 1, 2, 3],
)
P = "paired_single"
PIN = "08ceb843706414a26576eb2cce1020d16ce047a3ec5aacf500b0af421084a587"


def ck(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def idx(rows, keys):
    d = {tuple(r[k] for k in keys.split()): r for r in rows}
    ck(len(rows) == len(d), "duplicate " + keys)
    return d


def logged(p):
    sections = {}
    n = 0
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"^([1-6])\. ", line.strip())
        if m:
            n = int(m[1])
            sections[n] = []
        t = line.split()
        if t and t[0] == "organ":
            head = t
        if t and t[0] in O:
            ck(len(head) == len(t), line)
            sections[n].append(dict(zip(head, t)))
    ck(list(map(len, sections.values())) == [32, 32, 24, 48, 32, 8], "six sections")
    return (
        sections[1] + sections[2] + sections[3],
        sections[4],
        sections[5],
        sections[6],
        dict(log_sha256=sha(p.read_bytes())),
    )


def full(path):
    a = json.loads((path / "audit.json").read_bytes())
    ck(
        (
            a["status"],
            a["step"],
            a["version"],
            a["script"],
            a["n"],
            a["common"],
            a["models"],
            a["labels"],
        )
        == ("PASSED", "V12a", "v2.0-candidate", PIN, 18302, 183534, M, T),
        "V12a provenance",
    )
    hashes = {}

    def read(name):
        k = name + ".csv"
        b = (path / k).read_bytes()
        hashes[k] = sha(b)
        ck(hashes[k] == a["hashes"][k], k)
        rows = list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
        ck(not any("eid" in h.lower() for h in rows[0]), k)
        return rows

    pool = read("pooled")
    corr = read("correlations")
    per = read("per_imputation")
    vs = read("vif_I")
    for name, sub in [
        ("individual_models", [x for x in pool if x["model"] in ("A", "B", "C", "G")]),
        ("liver", [x for x in pool if x["organ"] == "liver"]),
        ("paired_contrasts", [x for x in pool if x["model"] == P]),
    ]:
        ck(read(name) == sub, name)
    ck(
        len(read("summary")) == 9 and len(read("thresholds")) == 17,
        "benchmark coverage",
    )
    ck(len(per) == 800 and len(vs) == 160 and len(pool) == 160, "rows")
    for data, keys in [
        (per, "organ model term imputation"),
        (vs, "organ term imputation"),
    ]:
        idx(data, keys)
        ck(
            all(r["n"] == "18302" and 1 <= int(r["imputation"]) <= 5 for r in data),
            "imputations",
        )
    d = idx(per, "organ model term imputation")
    for r in pool:
        k = (r["organ"], r["model"], r["term"])
        s = [d[k + (str(i),)] for i in range(1, 6)]
        ck(
            int(r["m"]) == 5
            and all(
                math.isfinite(float(x["variance"])) and float(x["variance"]) > 0
                for x in s
            ),
            "MI variance",
        )
        ck(abs(mean(float(x["beta"]) for x in s) - float(r["beta"])) < 1e-11, k)
        if k[1] == P:
            j = T.index(k[2].split("_minus_")[1])
            for x in s:
                i = x["imputation"]
                ck(
                    abs(
                        float(d[k[0], "A", "MAOD", i]["beta"])
                        - float(d[k[0], "ABCG"[j], T[j], i]["beta"])
                        - float(x["beta"])
                    )
                    < 1e-11,
                    "paired fit",
                )
    v = []
    for o in O:
        for t in T:
            z = [float(x["vif"]) for x in vs if x["term"] == t and x["organ"] == o]
            ck(
                len(z) == 5 and all(math.isfinite(x) and x >= 1 - 1e-10 for x in z),
                "VIF",
            )
            v.append(dict(organ=o, term=t, mean=mean(z), max=max(z)))
    return (
        pool,
        corr,
        v,
        None,
        dict(audit=sha((path / "audit.json").read_bytes()), hashes=hashes),
    )


def build(pool, corr, v, att, source):
    log = att is not None
    d = idx(pool, "organ model term")
    c = idx(corr, "organ score1 score2")
    u = idx(v, "organ term")
    keys = {
        (o, m, T[i])
        for o in O
        for m, ids in M.items()
        for i in ids
        if not log or m in ("A", "B", "C", "G", "I")
    }
    keys.update((o, P, "MAOD_minus_" + t) for o in O for t in T[1:])
    ck(set(d) == keys and len(c) == 48 and len(u) == 32, "coverage")
    families = {}
    sp = []
    joint = []
    pair = []
    adj = []
    diag = []
    if log:
        at = idx(att, "organ")
    for (o, m, t), r in d.items():
        b, l, h, p = [float(r[k]) for k in ("beta", "ci_low", "ci_high", "p_value")]
        ck(
            int(r["n"]) == 18302 and -math.inf < l < b < h < math.inf and 0 <= p <= 1,
            (o, m, t),
        )
        family = (
            ("Holm3" if o == "liver" else "BH21")
            if m == P
            else ("nominal" if o == "liver" else "BH7")
        )
        ck(r.get("adjustment", family) == family, "correction")
        if family == "nominal":
            ck(r["adjusted_p"] in ("", "NaN", "nan"), "nominal p")
        else:
            families.setdefault((family, m, t if m != P else ""), []).append(
                (p, float(r["adjusted_p"]))
            )
        r["adjustment"] = family
        r["pass_005"] = int(
            (p if family == "nominal" else float(r["adjusted_p"])) < 0.05
        )
    for (fam, _, _), data in families.items():
        z = sorted(data)
        n = len(z)
        ck(n == int(re.search(r"\d+", fam)[0]), fam)
        for i, (_, actual) in enumerate(z):
            value = (
                max((n - j) * z[j][0] for j in range(i + 1))
                if fam == "Holm3"
                else min(n * z[j][0] / (j + 1) for j in range(i, n))
            )
            ck(
                0 <= actual <= 1
                and math.isclose(
                    actual, min(1, value), rel_tol=2e-5 if log else 1e-9, abs_tol=1e-30
                ),
                fam,
            )

    def take(r):
        return {
            k: r[k]
            for k in "organ model term n beta ci_low ci_high p_value adjusted_p adjustment pass_005".split()
        }

    for o in O:
        for t, m in zip(T, "ABCG"):
            sp.append(take(d[o, m, t]))
            joint.append(take(d[o, "I", t]))
            r = u[o, t]
            ck(1 <= float(r["mean"]) <= float(r["max"]) < math.inf, "VIF range")
            diag.append(
                dict(
                    organ=o,
                    metric="VIF",
                    score1=t,
                    score2="",
                    value=r["max"],
                    mean=r["mean"],
                )
            )
            if t != "MAOD":
                x = take(d[o, P, "MAOD_minus_" + t])
                a = float(d[o, "A", "MAOD"]["beta"])
                b = float(d[o, m, t]["beta"])
                ck(
                    abs(a - b - float(x["beta"])) < (2e-7 if log else 1e-11),
                    "paired beta",
                )
                pair.append(
                    dict(
                        **x,
                        benchmark=t,
                        maod_beta=a,
                        benchmark_beta=b,
                        opposite_sign=int(a * b < 0)
                    )
                )
        for t, w in combinations(T, 2):
            r = c[o, t, w]
            ck(abs(float(r["rho"])) <= 1 and int(r["n"]) == 18302, "rho")
            if t != "MAOD":
                ck(r["rho"] == c["liver", t, w]["rho"], "benchmark rho")
            diag.append(
                dict(
                    organ=o,
                    metric="Spearman",
                    score1=t,
                    score2=w,
                    value=r["rho"],
                    mean="",
                )
            )
        vals = {
            m: float(at[o,][m] if log else d[o, m, "MAOD"]["beta"]) for m in "ADEFHI"
        }
        a = vals["A"]
        b = vals["I"]
        ck(all(math.isfinite(x) for x in vals.values()) and a != 0, "slopes")
        pct = 100 * (1 - abs(b / a))
        if log:
            ck(
                a == float(d[o, "A", "MAOD"]["beta"])
                and b == float(d[o, "I", "MAOD"]["beta"])
                and abs(pct - float(at[o,]["attenuation_I_percent"])) < 0.001,
                "attenuation",
            )
            pct = float(at[o,]["attenuation_I_percent"])
        adj.append(
            dict(
                organ=o,
                **vals,
                attenuation_I_percent=pct,
                **{
                    m + "_" + key: d[o, m, "MAOD"][key]
                    for m in "AI"
                    for key in ["ci_low", "ci_high", "p_value", "adjusted_p"]
                }
            )
        )
    tables = dict(
        single=sp, joint_I=joint, contrasts=pair, adjustment=adj, diagnostics=diag
    )
    if not log:
        tables["all_estimates"] = [take(r) for r in pool]
    files = {k + ".csv": encode(z) for k, z in tables.items()}
    info = dict(
        step="V12b",
        status="LOG_CHECKED" if log else "PASSED",
        version="v2.0-candidate",
        script=sha(Path(__file__).read_bytes()),
        source=source,
        rows={k: len(z) for k, z in tables.items()},
        paired_pass=sum(r["pass_005"] for r in pair),
        hashes={k: sha(b) for k, b in files.items()},
    )
    files["audit.json"] = json.dumps(info, indent=2).encode()
    return files, info


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    if a.log:
        base = a.dest.resolve()
        data = logged(a.log)
    else:
        base = a.root.resolve() / "v2.0-candidate/outputs"
        data = full(base / "V12a_c920nqid")
    files, info = build(*data)
    out = (
        a.verify.resolve()
        if a.verify
        else Path(tempfile.mkdtemp(prefix="V12b_", dir=base))
    )
    ck(out.parent == base and out.name.startswith("V12b_"), "path")
    if not a.verify:
        for k, b in files.items():
            (out / k).write_bytes(b)
        with zipfile.ZipFile(out / "aggregate.zip", "x", zipfile.ZIP_DEFLATED) as z:
            for k, b in files.items():
                z.writestr(k, b)
    with zipfile.ZipFile(out / "aggregate.zip") as z:
        ck(
            len(z.namelist()) == len(files)
            and all(z.read(k) == b == (out / k).read_bytes() for k, b in files.items()),
            "readback",
        )
    print("Output", out)
    print(
        "V12b",
        "verification" if a.verify else "summary",
        info["status"],
        info["rows"],
        info["paired_pass"],
    )


if __name__ == "__main__":
    main()
