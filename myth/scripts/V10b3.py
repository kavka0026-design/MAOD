"""MYTH V10b-3 | Export aggregate evidence and render organ-specific review plates."""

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


import sys, zipfile, io, subprocess

ORG = dict(
    liver=9, adipose=8, pancreas=9, kidney=8, intestine=8, muscle=6, artery=6, immune=7
)
KEY = ["organ", "food_group_variable"]


def export(root):
    parent = root / "outputs/maod_v2_candidate/myth"
    a, b, c = [
        parent / i for i in ("V10a_nihrhzzx", "V10b1_n75j2c2f", "V10b2_198ghrwu")
    ]
    A = load(
        a, "V10a", "7eb878e942ded7f43186457a57ab892b1ec9b5c813b9707e37663dbacd4e1e08"
    )
    B = load(
        b, "V10b-1", "3f9f085207ec5efe4aca2b38d349f089afcb8eaba37762e8bc96bd289dbe5175"
    )
    C = load(
        c, "V10b-2", "6dfd52f8a425b1acf26b747de6e2f7ca393b6c89f84a042be7eacc748a1af2a3"
    )
    check(
        C["source_sha256"] == B["prior_sha256"] == sha(a / "audit.json")
        and C["prior_sha256"] == sha(b / "audit.json"),
        "audit chain",
    )

    def read(f, m, name, fields):
        check(name in m["hashes"], name)
        return pd.read_csv(
            f / name, usecols=KEY + fields.split(), float_precision="round_trip"
        )

    g = read(
        a,
        A,
        "grades.csv",
        "food_group alcohol model grade n median_intake lower_intake upper_intake minimum_beta beta_vs_G1 ci_low_vs_G1 ci_high_vs_G1",
    )
    r = read(a, A, "rcs.csv", "alcohol available nonlinear_p_value")
    x = read(c, C, "curves.csv", "reference intake delta_gap outside_q10_q90")
    check(
        len(g) == 291
        and len(r) == 72
        and r.alcohol.sum() == 11
        and g.model.eq("model2").all(),
        "input",
    )
    g = g[~g.alcohol].merge(
        r[~r.alcohol].drop(columns="alcohol"),
        on=KEY,
        validate="many_to_one",
        how="left",
    )
    validate(g, x)
    out = Path(tempfile.mkdtemp(prefix="V10b3_", dir=parent))
    files = {
        k: v.to_csv(index=False, float_format="%.17g").encode()
        for k, v in [("grades.csv", g), ("curves.csv", x)]
    }
    meta = dict(
        step="V10b-3",
        status="PASSED",
        script=sha(Path(__file__).resolve()),
        inputs={i.name: sha(i / "audit.json") for i in [a, b, c]},
        hashes={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    files["audit.json"] = json.dumps(meta, indent=2).encode()
    with zipfile.ZipFile(out / "summary.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            (out / k).write_bytes(v)
            z.writestr(k, v)
    print(out)


def validate(g, x):
    check(
        g.available.dtype == bool
        and not g.alcohol.any()
        and not g.duplicated(KEY + ["grade"]).any(),
        "grade keys",
    )
    ix = g.drop_duplicates(KEY)
    check(
        ix.organ.value_counts().to_dict() == ORG and ix.available.sum() == 29, "61/29"
    )
    check(
        set(x.groupby(KEY).groups) == set(ix[ix.available].groupby(KEY).groups),
        "curve keys",
    )
    check(np.isfinite(x[["reference", "intake", "delta_gap"]]).all().all(), "finite")
    for key, t in g.groupby(KEY):
        check(
            t.grade.tolist() == list(range(1, len(t) + 1))
            and t.n.sum() in (18302, 18448),
            str(key),
        )
        check(
            t.beta_vs_G1.iloc[0] == 0
            and np.array_equal(
                t.minimum_beta,
                np.isclose(t.beta_vs_G1, t.beta_vs_G1.min(), rtol=0, atol=1e-12),
            ),
            "minimum",
        )
        u = t.iloc[1:]
        check(
            ((u.ci_low_vs_G1 <= u.beta_vs_G1) & (u.ci_high_vs_G1 >= u.beta_vs_G1)).all()
            and np.isfinite(u[["ci_low_vs_G1", "ci_high_vs_G1"]]).all().all(),
            "CI",
        )
        if t.available.iloc[0]:
            q = x.groupby(KEY).get_group(key)
            ref = t.median_intake.iloc[0]
            check(
                np.all(np.diff(q.intake) > 0)
                and np.isclose(q.reference, ref).all()
                and abs(q.delta_gap.iloc[np.argmin(abs(q.intake.to_numpy() - ref))])
                < 1e-10
                and np.allclose(
                    [q.intake.min(), q.intake.max()],
                    [t.lower_intake.min(), t.upper_intake.max()],
                ),
                "curve",
            )
            check(0 <= t.nonlinear_p_value.iloc[0] <= 1, "P")


def render(folder):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    skill = Path.home() / ".agents/skills/nature-figure/scripts"
    sys.path.insert(0, str(skill))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        }
    )
    with zipfile.ZipFile(folder / "summary.zip") as z:
        meta = json.loads(z.read("audit.json"))
        check(
            meta["status"] == "PASSED"
            and meta["script"] == sha(Path(__file__).resolve()),
            "script",
        )
        for k in ("grades.csv", "curves.csv"):
            v = z.read(k)
            check(hashlib.sha256(v).hexdigest() == meta["hashes"][k], k)
            with (folder / k).open("xb") as f:
                f.write(v)
    g, x = [
        pd.read_csv(folder / k, float_precision="round_trip")
        for k in ("grades.csv", "curves.csv")
    ]
    validate(g, x)
    ink = "#17334C"
    teal = "#007A79"
    orange = "#B84B0C"

    def qa(name, cmd):
        p = subprocess.run(
            [sys.executable, str(skill / cmd[0])] + list(map(str, cmd[1:])),
            capture_output=True,
            text=True,
        )
        (folder / (name + ".txt")).write_text(p.stdout + p.stderr)
        if p.returncode:
            print("QA review", name, p.returncode)
        return p.returncode

    status = {"source": qa("source", ["validate_figure.py", Path(__file__).resolve()])}

    def txt(v):
        return f"{v:.3g}"

    for number, o in enumerate(ORG, 1):
        name = f"{number:02d}_{o}"
        out = folder / name
        d = g[g.organ == o]
        fig = plt.figure(figsize=(183 / 25.4, 235 / 25.4))
        grid = fig.add_gridspec(
            3,
            3,
            left=0.071,
            right=0.978,
            top=0.872,
            bottom=0.189,
            wspace=0.355,
            hspace=1.27,
        )
        fig.text(
            0.026,
            0.973,
            o.capitalize() + "   /   Intake and organ age gap",
            fontsize=12,
            weight="bold",
            color=ink,
        )
        fig.text(
            0.026,
            0.948,
            "Model 2    •    UK Biobank development cohort    •    Five imputations    •    "
            + str(ORG[o])
            + " food groups",
            color=ink,
        )
        fig.text(
            0.026,
            0.923,
            "Points and bars   Grade β and 95% CI vs G1       Orange diamond   Lowest β       Teal line   RCS point estimate",
            fontsize=6.6,
            color=ink,
        )
        for j, (food, h) in enumerate(d.groupby("food_group_variable", sort=False)):
            ax = fig.add_subplot(grid[j // 3, j % 3])
            t = h.iloc[0]
            q = x[(x.organ == o) & (x.food_group_variable == food)]
            ax.set_title(
                chr(97 + j) + "   " + t.food_group.capitalize(),
                loc="left",
                fontsize=7.2,
                weight="bold",
                pad=16,
                color=ink,
            )
            desc = "Grades only"
            ax.axhline(0, color="#A6B3BF", lw=0.6, ls="--")
            if t.available:
                p = t.nonlinear_p_value
                desc = "RCS   P(nonlin) " + ("<0.001" if p < 0.001 else f"{p:.3f}")
                ax.plot(q.intake, q.delta_gap, lw=0.85, color=teal, ls=":")
                core = q[~q.outside_q10_q90]
                ax.plot(core.intake, core.delta_gap, lw=1.15, color=teal)
            ax.text(
                0,
                1.045,
                desc + "    n=" + str(int(h.n.sum())),
                transform=ax.transAxes,
                fontsize=6,
                color=teal if t.available else ink,
            )
            for row in h.itertuples():
                c = orange if row.minimum_beta else ink
                ax.plot(
                    row.median_intake,
                    row.beta_vs_G1,
                    marker="D" if row.minimum_beta else "o",
                    ms=3.4,
                    color=c,
                    ls="none",
                    zorder=4,
                )
                if row.grade > 1:
                    ax.vlines(
                        row.median_intake,
                        row.ci_low_vs_G1,
                        row.ci_high_vs_G1,
                        lw=0.85,
                        color=c,
                        zorder=3,
                    )
            ax.margins(x=0.065, y=0.15)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(pad=2)
            ax.set_xlabel("Intake (servings/day)", fontsize=6.1, labelpad=1)
            if j % 3 == 0:
                ax.set_ylabel("Age gap (z units)", fontsize=6.4, labelpad=2)
            for k, row in enumerate(h.itertuples()):
                y = -0.39 - 0.098 * k
                for pos, s in [
                    (0, "G" + str(row.grade)),
                    (0.15, txt(row.lower_intake) + "–" + txt(row.upper_intake)),
                    (0.64, "ref" if k == 0 else f"{row.beta_vs_G1:+.3f}"),
                    (0.96, str(int(row.n))),
                ]:
                    ax.text(
                        pos,
                        y,
                        s,
                        transform=ax.transAxes,
                        ha="right" if pos > 0.6 else "left",
                        fontsize=5.9,
                        color=orange if row.minimum_beta else ink,
                    )
        fig.text(
            0.026,
            0.057,
            "Rows show grade, observed range (servings/day), β vs G1 and n. Points lie at grade medians. G1 is the reference.",
            fontsize=6.3,
            color=ink,
        )
        fig.text(
            0.026,
            0.039,
            "RCS is centred at the G1 median. Dotted tails extend beyond P10–P90. No curve CI is available. Axes vary by food.",
            fontsize=6.3,
            color=ink,
        )
        fig.text(
            0.026,
            0.021,
            "MAOD v2.0-candidate    /    MYTH    •    Exploratory post-selection estimates    •    Nominal intervals and nonlinear P values",
            fontsize=6.2,
            color=ink,
        )
        require_matplotlib_panel_alignment(
            fig, json_out=str(out) + ".alignment.json", strict=True
        )
        fig.savefig(str(out) + ".pdf", dpi=600)
        fig.savefig(str(out) + ".svg", dpi=600)
        fig.savefig(str(out) + ".png", dpi=600)
        plt.close(fig)
        status[name] = [
            qa(
                name + "_text",
                ["audit_pdf_text.py", str(out) + ".pdf", "--min-pt", "5"],
            ),
            qa(
                name + "_collision",
                [
                    "audit_figure_collisions.py",
                    str(out) + ".pdf",
                    "--json-out",
                    str(out) + ".collision.json",
                ],
            ),
        ]
        print(name, status[name])
    ok = status["source"] == 0 and all(
        v == [0, 0] for k, v in status.items() if k != "source"
    )
    meta.update(
        qa=status,
        status="AUTOMATED_CHECKS_PASSED" if ok else "REVIEW",
        figures=len(ORG),
        panels=61,
        rcs=29,
        grades_only=32,
        visual_review="pending",
        files={
            p.name: sha(p)
            for p in folder.iterdir()
            if p.suffix in (".pdf", ".png", ".svg")
        },
    )
    (folder / "audit.json").write_text(json.dumps(meta, indent=2))
    print("V10b-3", meta["status"], folder)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export", "render"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (export if args.mode == "export" else render)(args.directory.resolve())
