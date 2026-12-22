"""V10h | aggregate-only export on server; Python/nature-figure rendering on Mac."""

import argparse, csv, io, hashlib, json, math, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
from collections import Counter

N = dict(
    liver=8, adipose=6, pancreas=9, kidney=7, intestine=6, muscle=3, artery=5, immune=5
)
CN = dict(zip(N, "肝脏 脂肪组织 胰腺 肾脏 肠道 肌肉 动脉 免疫系统".split()))
SIZES = {o: 18302 if o in ("adipose", "intestine") else 18448 for o in N}
A = "V10g1_hostisdd"
B = "V10g2m_toufgwi7"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def encode(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode("utf-8-sig")


def export(base):
    data = {}
    sources = {}
    for folder, step, pin in [
        (
            A,
            "V10g-1",
            "17b74ca9cadca01d8e16e6555d18b2816c298f0938fcc1d28bcc48f493dc349a",
        ),
        (
            B,
            "V10g-2 MODERN",
            "4d2496604bc2610f7010cd810adfbd06251c76f198db729a182ce8e559b84847",
        ),
    ]:
        p = base / folder
        raw = (p / "audit.json").read_bytes()
        a = json.loads(raw)
        sources[folder] = sha(raw)
        check(
            (a["status"], a["version"], a["step"], a["script"])
            == ("PASSED", "v2.0-candidate", step, pin),
            step,
        )
        if folder == A:
            prior = a["inputs"]
        else:
            check(
                a["inputs"] == dict(prior, **{A + "/audit.json": sources[A]}),
                "different inputs",
            )
        for name in (["pooled.csv"] if folder == A else ["pooled.csv", "groups.csv"]):
            blob = (p / name).read_bytes()
            check(sha(blob) == a["hashes"][name], name)
            rows = decode(blob)
            check(
                len(rows)
                == (147 if folder == A else 56 if name == "pooled.csv" else 28),
                "rows",
            )
            check(not any("eid" in k.lower() for k in rows[0]), "unexpected identifier")
            if name == "groups.csv":
                cols = "organ group method minimum maximum n percent q25 q50 q75"
                fn = name
            else:
                check(all(int(x["m"]) == 5 for x in rows), "MI")
                if folder == A:
                    cols = "organ food_group model n n_zero n_one beta ci_low ci_high p_value q_bh_49"
                    fn = "components.csv"
                    rows = [x for x in rows if x["model"] in ["model2", "model3"]]
                else:
                    cols = "organ model n step_points term contrast beta ci_low ci_high p_value q_secondary"
                    fn = "scores.csv"
                    rows = [x for x in rows if x["model"] == "model2"]
            data[fn] = encode([{k: r[k] for k in cols.split()} for r in rows])
    info = dict(sources=sources, hashes={k: sha(v) for k, v in data.items()})
    with zipfile.ZipFile(sys.stdout.buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in data.items():
            z.writestr(k, v)
        z.writestr("manifest.json", json.dumps(info))


def load(src, rules, preview):
    global D, T, G, R, manifest
    filenames = ["components.csv", "scores.csv", "groups.csv"]
    if preview:
        blobs = {k: (src / k).read_bytes() for k in filenames}
        manifest = dict(
            source="rounded console logs", hashes={k: sha(v) for k, v in blobs.items()}
        )
    else:
        with zipfile.ZipFile(src) as z:
            manifest = json.loads(z.read("manifest.json"))
            blobs = {k: z.read(k) for k in filenames}
        check(
            set(manifest["sources"]) == {A, B}
            and {k: sha(v) for k, v in blobs.items()} == manifest["hashes"],
            "archive",
        )
    check(
        sha(rules.read_bytes())
        == "1a073b679890b495c4729c984973b03a833b8ca482f0bcc5153c52efc9dcd8e5",
        "rules",
    )
    R = decode(rules.read_bytes())
    c, t, g = [decode(blobs[k]) for k in filenames]
    D = {(r["organ"], r["food_group"], r["model"]): r for r in c}
    T = {(r["organ"], r["term"]): r for r in t}
    G = {
        o: sorted([r for r in g if r["organ"] == o], key=lambda r: int(r["group"]))
        for o in N
    }
    expected = {
        (r["organ"], r["food_group"], m)
        for r in R
        for m in ["model2", "model3"]
        if not preview or m == "model2" or r["organ"] == "liver"
    }
    check(
        len(c) == len(D) and set(D) == expected and len(T) == len(t) == len(g) == 28,
        "coverage",
    )
    for r in c + t:
        lo, b, hi, p = [float(r[k]) for k in ["ci_low", "beta", "ci_high", "p_value"]]
        check(
            -math.inf < lo <= b <= hi < math.inf
            and 0 <= p <= 1
            and int(r["n"]) == SIZES[r["organ"]],
            "estimates",
        )
    for r in c:
        check(
            int(r["n_zero"]) + int(r["n_one"]) == int(r["n"])
            and 0 <= float(r["q_bh_49"]) <= 1,
            "component",
        )
    for o, gs in G.items():
        check(
            [int(r["group"]) for r in gs] == list(range(1, len(gs) + 1))
            and len(gs) in (3, 4)
            and sum(int(r["n"]) for r in gs) == SIZES[o],
            "group n",
        )
        check(
            int(gs[0]["minimum"]) == 0
            and int(gs[-1]["maximum"]) == N[o]
            and all(int(a["maximum"]) < int(b["minimum"]) for a, b in zip(gs, gs[1:])),
            o,
        )
        for j, r in enumerate(gs):
            v = T[o, f"G{j+1}_vs_G1" if j else "per_20pct"]
            check(
                v["model"] == "model2" and float(v["step_points"]) == N[o] / 5, "unit"
            )
            if j:
                check(v["contrast"] == label(r) + " vs " + label(gs[0]), "labels")
            elif o != "liver":
                check(0 <= float(v["q_secondary"]) <= 1, "q")


def label(g):
    return (
        g["minimum"]
        if g["minimum"] == g["maximum"]
        else g["minimum"] + "-" + g["maximum"]
    )


def coords(r):
    return [float(r[k]) for k in ("beta", "ci_low", "ci_high")]


def val(r):
    if not r:
        return "—"
    b, l, h = coords(r)
    return f"{b:.3f}  [{l:.3f}, {h:.3f}]".replace("-", "−")


def nfmt(n):
    return format(int(n), ",")


def pval(v):
    return "<0.001" if float(v) < 0.001 else f"{float(v):.3f}"


ink = "#17374C"
muted = "#506575"
green = "#006B62"
blue = "#5268A0"
soft = "#F0F5F7"
accent = "#934618"
W = 518


def txt(x, y, s, size=7, col=ink, bold=False, ha="left"):
    fig.text(
        x / W,
        1 - y / H,
        str(s),
        ha=ha,
        va="center",
        color=col,
        fontsize=size,
        fontproperties=fonts[int(bold)],
    )


def box(x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x / W, 1 - (y + h) / H),
            w / W,
            h / H,
            transform=fig.transFigure,
            color=color,
            lw=0,
            zorder=-2,
        )
    )


def start(num, height, title, sub):
    global fig, H
    H = height
    fig = plt.figure(figsize=(W / 72, H / 72))
    txt(
        12,
        13,
        "MAOD   /   v2.0-candidate     UK Biobank     •     开发队列",
        7,
        green,
        True,
    )
    txt(
        W - 12,
        13,
        ("日志预览    " if preview else "") + f"图 {num}",
        7,
        muted,
        False,
        "right",
    )
    txt(12, 33, title, 12.3, ink, True)
    txt(12, 51, sub, 7.15, muted)


def axis(x, y, w, h, lims, ticks):
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_facecolor("none")
    ax.set_xlim(*lims)
    ax.set_ylim(h, 0)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.tick_params(length=0, pad=3, colors=muted, labelsize=6.4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(0, ls=(0, (3, 2)), color="#8498A4", lw=0.75)
    return ax


def dot(ax, y, r, c, model3=False):
    b, l, h = coords(r)
    check(ax.get_xlim()[0] < l <= b <= h < ax.get_xlim()[1], "clipping")
    ax.errorbar(
        b,
        y,
        xerr=[[b - l], [h - b]],
        fmt="s" if model3 else "o",
        ms=3 if model3 else 3.5,
        color=c,
        mfc="white" if model3 else c,
        mew=0.8,
        capsize=1.65,
        lw=0.9,
    )


def save(num, data):
    name = "Fig" + str(num)
    (out / (name + ".csv")).write_bytes(encode(data))
    qa.require_matplotlib_panel_alignment(
        fig,
        **(
            dict(
                row_groups=[list(s) for s in ("ab", "cd", "ef", "gh")],
                column_groups=[list("aceg"), list("bdfh")],
            )
            if num == 3
            else {}
        ),
        json_out=out / (name + ".alignment.json"),
        strict=True,
    )
    path = out / (name + ".pdf")
    fig.savefig(path)
    plt.close(fig)
    with pymupdf.open(path) as doc:
        for dpi, suffix in [(600, ""), (110, "_preview")]:
            doc[0].get_pixmap(dpi=dpi).save(out / (name + suffix + ".png"))
    pages.append(path)


def components():
    start(
        1,
        792,
        "49 项饮食组分与对应器官年龄差的关联",
        "每项比较 1 分组与 0 分组。实心圆为 Model 2，空心方块为进一步调整同器官其他组分的 Model 3。",
    )
    box(12, 63, 494, 18, ink)
    for x, s in [
        (16, "器官"),
        (62, "食物组"),
        (159, "β 及 95% CI"),
        (284, "Model 2    β [95% CI]"),
        (400, "Model 3    β [95% CI]"),
    ]:
        txt(x, 72, s, 7, "white", True)
    width = 13.35
    left = min(-0.22, min(float(r["ci_low"]) for r in D.values()) - 0.012)
    right = max(0.055, max(float(r["ci_high"]) for r in D.values()) + 0.012)
    ax = axis(128, 82, 140, width * 49, (left, right), [-0.2, -0.1, 0])
    data = []
    i = 0
    for a, o in enumerate(N):
        if a % 2 == 0:
            box(12, 82 + i * width, 494, width * N[o], soft)
        txt(16, 82 + (i + 0.5) * width, CN[o], 7.2, green, True)
        for r in [r for r in R if r["organ"] == o]:
            y = (i + 0.5) * width
            txt(62, 82 + y, r["food_cn"], 7)
            for j, m in enumerate(["model2", "model3"]):
                v = D.get((o, r["food_group"], m))
                color = blue if j else green
                if v:
                    data.append(dict(**v, food_cn=r["food_cn"], category=r["category"]))
                    dot(ax, y + (2.6 if j else -2.6), v, color, j)
                txt(284 + 116 * j, 82 + y, val(v), 6.8, color)
            i += 1
    txt(
        12,
        762,
        "Model 2 调整 13 项协变量。横线为名义 95% CI，虚线为零。负值表示得 1 分者的年龄差较低。",
        7,
        muted,
    )
    txt(
        12,
        778,
        (
            "预览中横杠表示日志未列出该模型结果。其余七个器官的 Model 3 需从服务器汇总表读取。"
            if preview
            else "脂肪组织和肠道各 18,302 人，其他器官各 18,448 人。结果来自开发队列，未校正组分筛选过程。"
        ),
        7,
        accent if preview else muted,
    )
    save(1, data)


def forest(high):
    num = 4 if high else 2
    start(
        num,
        347,
        (
            "最高评分组与最低评分组的器官年龄差"
            if high
            else "评分每增加理论满分的 20%，对应器官年龄差的变化"
        ),
        (
            "各器官按实际得分范围比较。人数按最高组、最低组的顺序列出。"
            if high
            else "各器官的分值增量按理论满分计算。例如肝脏满分 8 分，20% 对应 1.6 分。"
        ),
    )
    box(12, 64, 494, 19, ink)
    for x, s in [
        (16, "器官"),
        (68, "高分 vs 低分" if high else "人数"),
        (131 if high else 110, "人数" if high else "增量"),
        (219 if high else 203, "Model 2"),
        (327, "β [95% CI]"),
        (472, "P 值" if high else "q 值"),
    ]:
        txt(x, 73, s, 7, "white", True)
    ax = axis(
        190 if high else 151,
        84,
        125 if high else 164,
        192,
        (-0.26, 0.018) if high else (-0.101, 0.006),
        [-0.2, -0.1, 0] if high else [-0.1, -0.075, -0.05, -0.025, 0],
    )
    data = []
    for j, o in enumerate(N):
        g = G[o]
        r = T[o, "G%d_vs_G1" % len(g) if high else "per_20pct"]
        y = 12 + 24 * j
        c = green if j == 0 else ink
        if j % 2 == 0:
            box(12, 84 + y - 12, 494, 24, "#DAEFEB" if not j else soft)
        txt(16, 84 + y, CN[o], 7.7, c, True)
        txt(68, 84 + y, r["contrast"].replace("-", "–") if high else nfmt(r["n"]), 7, c)
        txt(
            131 if high else 110,
            84 + y,
            (
                nfmt(g[-1]["n"]) + " / " + nfmt(g[0]["n"])
                if high
                else r["step_points"] + " 分"
            ),
            6.5 if high else 7,
            c,
        )
        dot(ax, y, r, c)
        txt(327, 84 + y, val(r), 7.4, c, not j)
        txt(
            472,
            84 + y,
            pval(r["p_value"]) if high else ("—" if not j else pval(r["q_secondary"])),
            7,
            c,
        )
        data.append(dict(**r, high_n=g[-1]["n"], low_n=g[0]["n"]) if high else r)
    txt(
        12,
        306,
        (
            "横线为名义 95% CI。β 为最高组减最低组的标准化年龄差，P 值未作多重比较校正。"
            if high
            else "横线为名义 95% CI。肝脏为主要结局（P < 0.001），其余七个连续关联检验采用 BH 校正。"
        ),
        7.1,
        muted,
    )
    txt(
        12,
        326,
        (
            "各器官分组范围和人数不同，不能据此判定器官间关联强度有显著差异。"
            if high
            else "负值表示较高评分与较低的标准化器官年龄差相关。Model 2 调整 13 项协变量。"
        ),
        7.1,
        muted,
    )
    save(num, data)


def grouped():
    start(
        3,
        612,
        "各评分组相对最低分组的器官年龄差",
        "按实际分值标注各组。空心圆表示参照组，实心圆和竖线表示 Model 2 的 β 及名义 95% CI。",
    )
    data = []
    for i, o in enumerate(N):
        x = 40 + 251 * (i % 2)
        y = 90 + 124 * (i // 2)
        c = green if not i else ink
        txt(x, y - 16, chr(97 + i) + "    " + CN[o], 8.5, c, True)
        txt(x + 205, y - 16, "n = " + nfmt(SIZES[o]), 7, muted, False, "right")
        ax = fig.add_axes([x / W, 1 - (y + 76) / H, 205 / W, 76 / H])
        ax.set_ylim(-0.265, 0.035)
        ax.set_yticks([-0.2, -0.1, 0])
        ax.tick_params(length=0, pad=3, labelsize=6.8, colors=muted)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, ls=(0, (3, 2)), lw=0.7, color="#829BA9")
        gs = G[o]
        ax.set_xlim(-0.46, len(gs) - 0.54)
        ax.set_xticks(
            range(len(gs)),
            [label(g).replace("-", "–") + "\n" + nfmt(g["n"]) for g in gs],
        )
        for j, g in enumerate(gs):
            r = (
                T[o, f"G{j+1}_vs_G1"]
                if j
                else dict(
                    model="model2",
                    term="reference",
                    contrast="reference",
                    beta=0,
                    ci_low="",
                    ci_high="",
                    p_value="",
                )
            )
            data.append(
                dict(
                    **g,
                    **{
                        k: r[k]
                        for k in [
                            "model",
                            "term",
                            "contrast",
                            "beta",
                            "ci_low",
                            "ci_high",
                            "p_value",
                        ]
                    },
                )
            )
            if not j:
                ax.plot(j, 0, "o", ms=4, mfc="white", mec=c)
                continue
            b, l, h = coords(r)
            check(-0.26 < l < h < 0.03, "panel limits")
            ax.errorbar(
                j, b, yerr=[[b - l], [h - b]], fmt="o", ms=4, color=c, capsize=2, lw=1
            )
    txt(
        12,
        580,
        "横轴第一行为得分，第二行为人数。纵轴为标准化器官年龄差相对参照组的调整后差值。",
        7.2,
        muted,
    )
    txt(
        12,
        597,
        "同分者不拆分，重复切点形成的空组已合并。肌肉按 0、1、2、3 分分组。参照组固定为 0，无自身区间。",
        7.2,
        muted,
    )
    save(3, data)


def run():
    global out, preview, plt, fonts, Rectangle, pymupdf, qa, pages
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--rules", type=Path)
    ap.add_argument("--dest", type=Path)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    os.umask(0o077)
    if a.export:
        return export(a.export)
    preview = a.preview
    load(a.input, a.rules, preview)
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.font_manager import FontProperties
    import pymupdf, audit_panel_alignment as qa

    mpl.rcParams.update(
        {"pdf.fonttype": 42, "font.size": 7, "axes.unicode_minus": True}
    )
    fonts = [
        FontProperties(fname="/System/Library/Fonts/STHeiti " + w + ".ttc")
        for w in ["Light", "Medium"]
    ]
    out = Path(
        tempfile.mkdtemp(
            prefix="preview_" if preview else "V10h_", dir=a.dest.resolve()
        )
    )
    pages = []
    print("Output", out, flush=True)
    components()
    forest(False)
    grouped()
    forest(True)
    combined = out / "MAOD_V10h.pdf"
    with pymupdf.open() as doc:
        for p in pages:
            with pymupdf.open(p) as part:
                doc.insert_pdf(part)
        doc.save(combined)
    for script, args in [
        ("audit_pdf_text.py", ["--min-pt", "5"]),
        (
            "audit_figure_collisions.py",
            [
                "--json-out",
                str(out / "collisions.json"),
                "--overlay-pdf",
                str(out / "overlay.pdf"),
            ],
        ),
    ]:
        res = subprocess.run(
            [sys.executable, str(Path(qa.__file__).parent / script), str(combined)]
            + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (out / (script + ".txt")).write_bytes(res.stdout)
        check(res.returncode == 0 and b"verdict: PASS" in res.stdout, res.stdout[-600:])
    report = dict(
        step="V10h",
        status="PREVIEW" if preview else "PASSED",
        script=sha(Path(__file__).read_bytes()),
        source=manifest,
        rows=[len(decode(p.with_suffix(".csv").read_bytes())) for p in pages],
        hashes={p.name: sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},
    )
    check(report["rows"] == [57 if preview else 98, 8, 28, 8], "figure counts")
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    with zipfile.ZipFile(out / "V10h.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for k in [*report["hashes"], "audit.json"]:
            z.write(out / k, k)
    print("V10h", report["status"], report["rows"])


if __name__ == "__main__":
    run()
