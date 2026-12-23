"""MYTH candidate V10b-2. Relative RCS point estimates from audited aggregates only."""

import argparse, hashlib, json, os, tempfile, platform
from pathlib import Path
import numpy as np
import pandas as pd


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    check(p.is_file() and p.resolve() == p, "Unsafe input " + p.name)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(folder, step, script):
    audit = json.loads((folder / "audit.json").read_bytes())
    check(
        audit["step"] == step
        and audit["version"] == "v2.0-candidate"
        and audit["status"] == "PASSED"
        and audit["script_sha256"] == script,
        step,
    )
    for name, digest in audit["hashes"].items():
        check(Path(name).name == name and sha(folder / name) == digest, name)
    return audit


def evaluate(x, ref, t):
    a, b, c = t.q10, t.q50, t.q90

    def f(v):
        def pc(k):
            return np.maximum(v - k, 0.0) ** 3

        return (pc(a) - pc(c)) / (c - a) - (pc(b) - pc(c)) / (c - b)

    def eta(v):
        return t.linear_beta * (
            (v - t.linear_mean) / t.linear_sd
        ) + t.nonlinear_beta * ((f(v) - t.nonlinear_mean) / t.nonlinear_sd)

    delta = eta(x) - eta(ref)
    # Cross-check via expanded truncated-power weights and direct contrasts.
    alt = t.linear_beta * (x - ref) / t.linear_sd
    for knot, w in [
        (a, 1 / (c - a)),
        (b, -1 / (c - b)),
        (c, 1 / (c - b) - 1 / (c - a)),
    ]:
        alt += (
            t.nonlinear_beta
            / t.nonlinear_sd
            * w
            * (np.maximum(x - knot, 0.0) ** 3 - max(ref - knot, 0.0) ** 3)
        )
    check(
        np.isfinite(delta).all() and np.allclose(delta, alt, rtol=1e-8, atol=1e-8),
        "Basis contrast",
    )
    return delta


def build(root, prior, report):
    src = prior.parent / "V10a_nihrhzzx"
    check(src.resolve() == src and prior.resolve() == prior, "Directory")
    b = load(
        prior,
        "V10b-1",
        "3f9f085207ec5efe4aca2b38d349f089afcb8eaba37762e8bc96bd289dbe5175",
    )
    a = load(
        src, "V10a", "7eb878e942ded7f43186457a57ab892b1ec9b5c813b9707e37663dbacd4e1e08"
    )
    check(
        b["prior_sha256"] == sha(src / "audit.json")
        and b["prior"] == src.name
        and b["extra_files"] == 0
        and b["ci_from_standard_tables"] is False,
        "Input chain",
    )

    def read(folder, audit, file):
        check(file in audit["hashes"], file)
        return pd.read_csv(folder / file, float_precision="round_trip")

    r = read(prior, b, "rcs_audit_72.csv")
    g = read(src, a, "grades.csv")
    keys = ["organ", "food_group_variable"]
    check(
        len(r) == 72
        and not r.duplicated(keys).any()
        and len(g) == 291
        and not g.duplicated(keys + ["grade"]).any(),
        "Coverage",
    )
    check(
        r.route.value_counts().to_dict()
        == dict(relative_curve=29, grade_review=32, alcohol_policy=11),
        "Routes",
    )
    curves = []
    medians = []
    counts = []
    index = []
    for organ, sub in r.groupby("organ", sort=False):
        counts.append(
            dict(
                organ=organ,
                rcs=int(sum(sub.route == "relative_curve")),
                grade_only=int(sum(sub.route == "grade_review")),
                alcohol=int(sub.alcohol.sum()),
            )
        )
        for t in sub.itertuples(index=False):
            h = g[
                (g.organ == organ) & (g.food_group_variable == t.food_group_variable)
            ].sort_values("grade")
            check(
                h.grade.tolist() == list(range(1, len(h) + 1))
                and len(h) >= 2
                and h.n.sum() == t.n
                and h.model.eq("model2").all(),
                "Grades",
            )
            base = dict(
                organ=organ,
                food_group_variable=t.food_group_variable,
                food_group=t.food_group,
            )
            item = dict(**base, route=t.route, reason=t.reason, n=t.n, grid_n=0)
            index.append(item)
            if t.route != "relative_curve":
                continue
            check(
                t.point_recoverable
                and not t.alcohol
                and min(t.linear_sd, t.nonlinear_sd) > 0,
                "Eligibility",
            )
            m = h.median_intake.to_numpy(float)
            ref = m[0]
            lo, hi = h.lower_intake.min(), h.upper_intake.max()
            check(
                0 <= lo <= ref <= hi
                and lo <= t.q10 < t.q50 < t.q90 <= hi
                and np.all((m >= lo) & (m <= hi)),
                "Support",
            )
            x = np.unique(
                np.r_[
                    np.linspace(lo, hi, 301),
                    np.linspace(t.q10, t.q90, 201),
                    m,
                    t.q10,
                    t.q50,
                    t.q90,
                ]
            )
            y = evaluate(x, ref, t)
            check(abs(y[np.searchsorted(x, ref)]) < 1e-12, "Reference")
            item.update(
                grid_n=len(x),
                reference=ref,
                minimum=lo,
                maximum=hi,
                q10=t.q10,
                q50=t.q50,
                q90=t.q90,
            )
            curves.append(
                pd.DataFrame(
                    dict(
                        **base,
                        reference=ref,
                        intake=x,
                        delta_gap=y,
                        outside_q10_q90=(x < t.q10) | (x > t.q90)
                    )
                )
            )
            for row in h.itertuples(index=False):
                medians.append(
                    dict(
                        **base,
                        grade=row.grade,
                        n=row.n,
                        median_intake=row.median_intake,
                        reference=ref,
                        rcs_delta_at_median=y[np.searchsorted(x, row.median_intake)],
                        discrete_beta_vs_G1=row.beta_vs_G1,
                        discrete_ci_low=row.ci_low_vs_G1,
                        discrete_ci_high=row.ci_high_vs_G1
                    )
                )
    check(
        len(curves) == 29 and [c["rcs"] for c in counts] == [4, 6, 3, 5, 4, 3, 2, 2],
        "Organ coverage",
    )
    tables = dict(
        curves=pd.concat(curves, ignore_index=True),
        grade_comparison=pd.DataFrame(medians),
        coverage_72=pd.DataFrame(index),
        organ_counts=pd.DataFrame(counts),
    )
    report.update(
        prior_sha256=sha(prior / "audit.json"),
        source_sha256=b["prior_sha256"],
        rows={k: len(v) for k, v in tables.items()},
        non_alcohol_point=29,
        grade_review=32,
        alcohol=11,
        ci_from_standard_tables=False,
        reference="G1 observed median in servings/day",
        grid="Observed min to max plus central grid, knots and grade medians. Flag tails beyond P10-P90.",
        refitted=False,
        classified=False,
        thresholds=False,
    )
    return tables


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for key in ("root", "prior", "verify"):
        parser.add_argument("--" + key, type=Path, required=key != "verify")
    args = parser.parse_args()
    root = args.root.resolve()
    parent = root / "outputs/maod_v2_candidate/myth"
    check(
        parent.resolve() == parent
        and args.prior.absolute() == parent / "V10b1_n75j2c2f",
        "Prior path",
    )
    out = (
        args.verify.absolute()
        if args.verify
        else Path(tempfile.mkdtemp(prefix="V10b2_", dir=parent))
    )
    check(
        out.parent == parent and out.resolve() == out and out.name.startswith("V10b2_"),
        "Output path",
    )
    print("Output", out)
    report = dict(
        step="V10b-2",
        version="v2.0-candidate",
        status="FAILED",
        prior=args.prior.name,
        script_sha256=sha(Path(__file__).resolve()),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        hashes={},
    )
    try:
        for name, df in build(root, args.prior.absolute(), report).items():
            p = out / (name + ".csv")
            data = df.to_csv(index=False, float_format="%.17g").encode()
            if not args.verify:
                with p.open("xb") as f:
                    f.write(data)
            report["hashes"][p.name] = sha(p)
            check(p.read_bytes() == data, "Output mismatch " + name)
        report["status"] = "PASSED"
        if args.verify:
            check(
                not (out / "audit.json").is_symlink()
                and json.loads((out / "audit.json").read_bytes()) == report,
                "Audit mismatch",
            )
    except Exception as exc:
        report.update(status="FAILED", error=type(exc).__name__)
        raise
    finally:
        if not args.verify:
            with (out / "audit.json").open("x") as f:
                json.dump(report, f, indent=2)
    print(
        {
            k: report[k]
            for k in [
                "non_alcohol_point",
                "grade_review",
                "alcohol",
                "ci_from_standard_tables",
            ]
        }
    )
    print("V10b-2 verification PASSED" if args.verify else "V10b-2 PASSED")


if __name__ == "__main__":
    main()
