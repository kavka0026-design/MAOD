"""MYTH V10b-1. Read-only spline feasibility checks. No outcome fitting."""

import argparse, hashlib, json, os, tempfile, platform
from pathlib import Path
import numpy as np
import pandas as pd

BASE = {
    "liver": [
        "outputs/liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5/liver_modeling_table_imputed_01.csv.gz",
        "9233311217791aacb4c8e71164bd0d63296349d8ca1954a8d2932f921c1dd8f4",
    ],
    "adipose": [
        "outputs/adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5/adipose_modeling_table_imputed_01.csv.gz",
        "aa91af41b34b8c60cdcfafc0fe442cdb5bacc76778ad79dc47172a6b9877cdb1",
    ],
    "pancreas": [
        "outputs/pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5/pancreas_modeling_table_imputed_01.csv.gz",
        "bf658c94659a5634cfa139a4c7fe770c802bc4b64b4f8c8aac8aec1f89d4cf53",
    ],
    "kidney": [
        "outputs/kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5/kidney_modeling_table_imputed_01.csv.gz",
        "1c6f75e3c6a4f65d36d6f2e53bf664bae971079d998c04df587d2a311e9a8fe0",
    ],
    "intestine": [
        "outputs/intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5/intestine_modeling_table_imputed_01.csv.gz",
        "3ad369397c1cda4d066b4a96191d5cdb059a529b32278c6a5b95495ec8af8560",
    ],
    "muscle": [
        "outputs/muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5/muscle_modeling_table_imputed_01.csv.gz",
        "ab3f67456f3b7397d608f788d27cd7db6d813355e0c1fe3ea5b7904d21e7d958",
    ],
    "artery": [
        "outputs/artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5/artery_modeling_table_imputed_01.csv.gz",
        "f47fb0652f8eba83f5657b704b532ce40b3de6229cd51e64b2635ecbd8719746",
    ],
    "immune": [
        "outputs/immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5/immune_modeling_table_imputed_01.csv.gz",
        "e5555407bc109196a67dd2a17da4f81ed965a29062ef6a80564d4e29c3b2d473",
    ],
}
N = dict(
    rcs=72,
    foods=72,
    pairs=462,
    directed=924,
    grades=291,
    organ_counts=8,
    review_61=61,
    minimum_grades=72,
)
MAN = "3b19aac2e04217c55ecec02a8c7c8556d84d20f6d61c0f622b62b7a0bc7a668b"
PRE = "7eb878e942ded7f43186457a57ab892b1ec9b5c813b9707e37663dbacd4e1e08"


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


def scales(x, k):
    a, b, c = k

    def pc(t):
        return np.maximum(x - t, 0.0) ** 3

    z = np.column_stack((x, (pc(a) - pc(c)) / (c - a) - (pc(b) - pc(c)) / (c - b)))
    m = z.mean(axis=0)
    s = np.array([v.std(ddof=0) for v in z.T])
    check(
        np.isfinite(z).all() and np.all(s > 0) and np.isfinite(s).all(),
        "Degenerate basis",
    )
    return dict(
        linear_mean=m[0], linear_sd=s[0], nonlinear_mean=m[1], nonlinear_sd=s[1]
    )


def build(root, prior, report):
    pin = Path(__file__).resolve().with_name("inputs.json")
    check(sha(pin) == MAN, "Manifest")
    pins = json.loads(pin.read_bytes())
    ap = prior / "audit.json"
    report["prior_sha256"] = sha(ap)
    a = json.loads(ap.read_bytes())
    for key, val in dict(
        status="PASSED",
        step="V10a",
        version="v2.0-candidate",
        branch="dev/v2.0-candidate-myth",
        script_sha256=PRE,
        manifest_sha256=MAN,
        verified=78,
        rows=N,
    ).items():
        check(a[key] == val, "V10a " + key)
    frames = {}
    for key, n in N.items():
        p = prior / (key + ".csv")
        check(sha(p) == a["hashes"][p.name], p.name)
        frames[key] = pd.read_csv(p, low_memory=False, float_precision="round_trip")
        check(len(frames[key]) == n, key)
    r = frames["rcs"]
    var = "food_group_variable"

    def keys(df):
        return set(zip(df.organ, df[var]))

    check(
        len(keys(r)) == 72
        and keys(r) == keys(frames["foods"]) == keys(frames["minimum_grades"])
        and set(r.organ) == set(BASE),
        "Keys",
    )
    check(
        r.alcohol.dtype == bool
        and r.available.dtype == bool
        and r.alcohol.sum() == 11
        and keys(r[~r.alcohol]) == keys(frames["review_61"]),
        "Alcohol",
    )
    check(
        r.model.eq("model2").all() and (r.outcome == r.organ + "_z_age_gap").all(),
        "Model",
    )
    rows = []
    counts = []
    inventory = []
    for o, expected, avail in zip(
        BASE, [10, 9, 10, 9, 9, 8, 8, 9], [4, 6, 3, 5, 4, 3, 2, 2]
    ):
        sub = r[r.organ == o]
        check(len(sub) == expected and sub.available.sum() == avail, o)
        paths = [
            root / name
            for name in pins
            if name.startswith("outputs/" + o + "_paper_v2_")
            and Path(name).name.startswith("food_wide_rcs_")
        ]
        check(len(paths) == 2, o + " RCS files")
        for p in paths:
            check(sha(p) == pins[str(p.relative_to(root))], o + " " + p.name)
            cols = list(pd.read_csv(p, nrows=0))
            check(
                not any("cov" in c.lower() or "cross" in c.lower() for c in cols),
                "Review covariance columns",
            )
            inventory.append(
                dict(organ=o, file=p.name, kind="verified", fields="|".join(cols))
            )
        for f in sorted(paths[0].parent.iterdir()):
            if (
                f.is_file()
                and f not in paths
                and any(s in f.name.lower() for s in ["cov", "rcs", "spline", "cross"])
            ):
                inventory.append(
                    dict(organ=o, file=f.name, kind="inspect_separately", fields="")
                )
        path, signature = BASE[o]
        check(sha(root / path) == signature, o + " Step02c")
        df = pd.read_csv(root / path, usecols=list(sub[var]), low_memory=False)
        check(len(df) == 18448, o + " base")
        for t in sub.itertuples(index=False):
            x = df[t.food_group_variable].dropna().to_numpy(float)
            check(
                len(x) == t.n and np.isfinite(x).all() and x.min() >= 0,
                o + " " + t.food_group,
            )
            k = np.quantile(x, [0.1, 0.5, 0.9])
            check((len(np.unique(k)) == 3) == t.available, o + " knots " + t.food_group)
            d = dict(
                organ=o,
                food_group_variable=t.food_group_variable,
                food_group=t.food_group,
                alcohol=t.alcohol,
                n=len(x),
                q10=k[0],
                q50=k[1],
                q90=k[2],
                point_recoverable=t.available,
                ci_from_standard_tables=False,
                reason=t.skip_reason,
                route=(
                    "alcohol_policy"
                    if t.alcohol
                    else ("relative_curve" if t.available else "grade_review")
                ),
            )
            if t.available:
                check(
                    np.allclose(
                        k, [t.knot_10, t.knot_50, t.knot_90], atol=1e-12, rtol=1e-12
                    ),
                    "Knot mismatch",
                )
                check(
                    np.isfinite(
                        [t.linear_beta, t.nonlinear_beta, t.linear_se, t.nonlinear_se]
                    ).all(),
                    "Terms",
                )
                d.update(
                    scales(x, k),
                    linear_beta=t.linear_beta,
                    nonlinear_beta=t.nonlinear_beta,
                    reason="within_imputation_cross_covariance_not_in_standard_tables",
                )
            else:
                check(pd.notna(t.skip_reason), "Missing reason")
            rows.append(d)
        counts.append(
            dict(
                organ=o,
                all_combinations=len(sub),
                alcohol=int(sub.alcohol.sum()),
                nonalcohol=int((~sub.alcohol).sum()),
                rcs_all=int(sub.available.sum()),
                rcs_nonalcohol=int((sub.available & ~sub.alcohol).sum()),
                grade_review=int((~sub.available & ~sub.alcohol).sum()),
            )
        )
    table = pd.DataFrame(rows)
    eligible = table[~table.alcohol]
    check(len(eligible) == 61 and table.point_recoverable.sum() == 29, "Counts")
    report.update(
        non_alcohol_point=int(eligible.point_recoverable.sum()),
        grade_review=int((~eligible.point_recoverable).sum()),
        extra_files=len(inventory) - 16,
        ci_from_standard_tables=False,
        refitted=False,
        classified=False,
        unit="servings/day",
        basis="Step03 observed food only, population SD, 3 knots",
        scale_files={o: v[1] for o, v in BASE.items()},
    )
    return dict(
        rcs_audit_72=table,
        review_61=eligible,
        organ_counts=pd.DataFrame(counts),
        inventory=pd.DataFrame(inventory),
    )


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
        and args.prior.absolute() == parent / "V10a_nihrhzzx",
        "Prior path",
    )
    out = (
        args.verify.absolute()
        if args.verify
        else Path(tempfile.mkdtemp(prefix="V10b1_", dir=parent))
    )
    check(
        out.parent == parent and out.resolve() == out and out.name.startswith("V10b1_"),
        "Output path",
    )
    print("Output", out)
    report = dict(
        step="V10b-1",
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
                "extra_files",
                "ci_from_standard_tables",
            ]
        }
    )
    print("V10b-1 verification PASSED" if args.verify else "V10b-1 PASSED")


if __name__ == "__main__":
    main()
