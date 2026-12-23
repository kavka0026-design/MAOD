"""V12c. Four descriptive development-cohort figures, from the V12b aggregate archive only."""

import argparse, csv, io, hashlib, json, math, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
from collections import Counter

N = dict(
    liver=8, adipose=6, pancreas=9, kidney=7, intestine=6, muscle=3, artery=5, immune=5
)
CN = dict(zip(N, "肝脏 脂肪组织 胰腺 肾脏 肠道 肌肉 动脉 免疫系统".split()))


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


def coords(r):
    return [float(r[k]) for k in ("beta", "ci_low", "ci_high")]


def val(r):
    if not r:
        return "—"
    b, l, h = coords(r)
    return f"{b:.4f}  [{l:.4f}, {h:.4f}]".replace("-", "−")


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
        ("日志精度    " if preview else "") + f"图 {num}",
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


def save(num, data):
    name = "Fig" + str(num)
    (out / (name + ".csv")).write_bytes(encode(data))
    qa.require_matplotlib_panel_alignment(
        fig,
        **(dict(row_groups=[["a", "b"]]) if num == 4 else {}),
        json_out=out / (name + ".alignment.json"),
        strict=True,
    )
    path = out / (name + ".pdf")
    fig.savefig(path, dpi=600)
    fig.savefig(out / (name + ".svg"), dpi=600)
    plt.close(fig)
    with pymupdf.open(path) as doc:
        for dpi, suffix in [(600, ""), (110, "_preview")]:
            doc[0].get_pixmap(dpi=dpi).save(out / (name + suffix + ".png"))
    pages.append(path)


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


terms = ["MAOD", "DASH", "aMED", "hPDI17"]


def forest(num, rows):
    paired = num == 2
    step = 17 if paired else 14
    h = len(rows) * step
    start(
        num,
        h + 140,
        (
            "MAOD 与传统评分的配对系数差"
            if paired
            else "四种饮食评分与对应器官年龄差的关联"
        ),
        (
            "Δβ = β（MAOD）− β（传统评分）。负值表示 MAOD 的回归系数更低。"
            if paired
            else "各评分分别进入模型。β 表示评分每升高 1 SD 对应的标准化器官年龄差变化。"
        ),
    )
    for x, label in [
        (12, "器官"),
        (60, "对照评分" if paired else "评分"),
        (142, "配对系数差" if paired else "标准化系数"),
        (307, ("Δβ" if paired else "β") + "  [95% CI]"),
        (451, "校正 P" if paired else "P 或 q"),
    ]:
        txt(x, 70, label, 7, ink, True)
    ax = axis(
        115,
        80,
        176,
        h,
        (-0.103, 0.016) if paired else (-0.086, 0.055),
        [-0.10, -0.075, -0.05, -0.025, 0] if paired else [-0.08, -0.04, 0, 0.04],
    )
    k = 3 if paired else 4
    for i, r in enumerate(rows):
        y = step * (i + 0.5)
        o = r["organ"]
        if i % k == 0:
            if i // k % 2 == 0:
                box(8, 80 + i * step, W - 16, k * step, "#E4F2EF" if not i else soft)
            txt(12, 80 + y, CN[o], 7, green if not i else ink, True)
        t = r["benchmark"] if paired else r["term"]
        c = green if paired or t == "MAOD" else blue
        txt(60, 80 + y, t, 7, c)
        dot(ax, y, r, c, r["pass_005"] == "0")
        txt(307, 80 + y, val(r), 7)
        txt(
            451,
            80 + y,
            pval(r["p_value" if r["adjustment"] == "nominal" else "adjusted_p"]),
            7,
        )
    txt(
        12,
        h + 105,
        (
            "肝脏采用 Holm 校正（3 项），其余器官采用 BH 校正（21 项）。"
            if paired
            else "肝脏报告名义 P 值，其余器官按评分分别对 7 个结局进行 BH 校正。"
        ),
        7,
        muted,
    )
    txt(
        12,
        h + 118,
        "实心圆表示相应检验值 < 0.05，空心方块表示其余结果。横线为名义 95% CI。",
        7,
        muted,
    )
    txt(
        12,
        h + 131,
        "共同样本 18,302 人，调整 13 项协变量，合并 5 次插补结果。hPDI17 为 WebQ 适配版。",
        7,
        muted,
    )
    save(num, rows)


def changes(rows):
    start(
        3,
        377,
        "同时调整三种传统评分后，八项 MAOD 系数仍为负",
        "模型 A 仅纳入 MAOD，模型 I 同时纳入 MAOD、DASH、aMED 和 hPDI17。两模型均调整 13 项协变量。",
    )
    for x, s in [
        (12, "器官"),
        (79, "模型 A  □"),
        (154, "模型 I  ●"),
        (278, "β（A）"),
        (349, "β（I）"),
        (421, "衰减率"),
    ]:
        txt(x, 70, s, 7, blue if x == 79 else green if x == 154 else ink, True)
    ax = axis(64, 80, 194, 240, (-0.087, 0.006), [-0.08, -0.06, -0.04, -0.02, 0])
    for i, r in enumerate(rows):
        y = 30 * i + 15
        if i % 2 == 0:
            box(8, 80 + 30 * i, W - 16, 30, soft if i else "#E4F2EF")
        txt(12, y + 80, CN[r["organ"]], 7, ink, True)
        for m, j, x, c in [("A", -4, 278, blue), ("I", 4, 349, green)]:
            dot(
                ax,
                y + j,
                dict(beta=r[m], ci_low=r[m + "_ci_low"], ci_high=r[m + "_ci_high"]),
                c,
                m == "A",
            )
            txt(x, y + 80, f"{float(r[m]):.4f}".replace("-", "−"), 7, c)
        txt(
            421,
            y + 80,
            f"{float(r['attenuation_I_percent']):.2f}%".replace("-", "−"),
            7,
        )
    txt(
        12,
        346,
        "衰减率 = (1 − |β I| / |β A|) × 100%。负值表示调整后系数绝对值增大。",
        7,
        muted,
    )
    txt(
        12,
        361,
        "共同样本 18,302 人。点和横线表示每 1 SD 的回归系数及名义 95% CI。",
        7,
        muted,
    )
    save(3, rows)


def heat(rows):
    start(
        4,
        336,
        "饮食评分之间的相关性与联合模型共线性",
        "左图显示各器官 MAOD 与传统评分的 Spearman 相关系数，右图显示模型 I 中各评分在 5 次插补中的最大 VIF。",
    )
    d = {(r["organ"], r["score1"], r["score2"]): float(r["value"]) for r in rows}
    for i, o in enumerate(N):
        txt(12, 104.5 + 23 * i, CN[o], 7, ink, True)
    for x, tags, lo, hi, cmap, title in [
        (61, terms[1:], -0.5, 0.5, "coolwarm", "a    Spearman ρ"),
        (285, terms, 1, 2.5, "Blues", "b    最大 VIF"),
    ]:
        txt(x, 69, title, 8, ink, True)
        a = fig.add_axes([x / W, 1 - 277 / H, 207 / W, 184 / H])
        z = [[d[o, "MAOD", t] if x == 61 else d[o, t, ""] for t in tags] for o in N]
        im = a.imshow(z, vmin=lo, vmax=hi, aspect="auto", cmap=cmap)
        a.set_axis_off()
        for j, t in enumerate(tags):
            txt(x + 207 * (j + 0.5) / len(tags), 85, t, 7, ink, False, "center")
            for i, row in enumerate(z):
                v = row[j]
                check(lo <= v <= hi, "color range")
                rgb = im.cmap(im.norm(v))
                a.text(
                    j,
                    i,
                    f"{v:.3f}".replace("-", "−"),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if sum(rgb[:3]) < 1.55 else "#102531",
                )
    txt(61, 289, "蓝色为负，红色为正，范围 −0.50 至 0.50。", 6.8, muted)
    txt(285, 289, "颜色越深，VIF 越大，范围 1.00 至 2.50。", 6.8, muted)
    txt(
        12,
        307,
        "传统评分之间的 ρ     "
        + "       ".join(
            f'{s} 与 {t}   {d["liver",s,t]:.3f}'
            for s, t in [("DASH", "aMED"), ("DASH", "hPDI17"), ("aMED", "hPDI17")]
        ),
        7,
        ink,
    )
    txt(
        12,
        322,
        "共同样本 18,302 人。VIF 为方差膨胀因子。hPDI17 为 WebQ 适配版。",
        7,
        muted,
    )
    save(4, rows)


def run():
    global out, preview, plt, fonts, Rectangle, pymupdf, qa, pages
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    os.umask(0o077)
    with zipfile.ZipFile(a.input) as z:
        manifest = json.loads(z.read("audit.json"))
        preview = manifest["status"] == "LOG_CHECKED"
        check(
            manifest["step"] == "V12b" and (preview or manifest["status"] == "PASSED"),
            "status",
        )
        check(
            manifest["script"] == sha(Path(__file__).with_name("V12b.py").read_bytes()),
            "V12b version",
        )
        sizes = dict(single=32, joint_I=32, contrasts=24, adjustment=8, diagnostics=80)
        if not preview:
            sizes["all_estimates"] = 160
        check(manifest["rows"] == sizes, "summary sizes")
        data = {}
        for k, n in sizes.items():
            f = k + ".csv"
            b = z.read(f)
            data[k] = decode(b)
            check(sha(b) == manifest["hashes"][f] and len(data[k]) == n, f)
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.font_manager import FontProperties
    import pymupdf, audit_panel_alignment as qa

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.unicode_minus": True,
        }
    )
    fonts = [
        FontProperties(fname="/System/Library/Fonts/STHeiti " + w + ".ttc")
        for w in ["Light", "Medium"]
    ]
    out = Path(
        tempfile.mkdtemp(
            prefix="preview_" if preview else "V12c_", dir=a.dest.resolve()
        )
    )
    pages = []
    print("Output", out, flush=True)
    for k in sizes:
        (out / (k + ".csv")).write_bytes(encode(data[k]))
    forest(1, data["single"])
    forest(2, data["contrasts"])
    changes(data["adjustment"])
    heat(data["diagnostics"])
    combined = out / "MAOD_V12c.pdf"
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
        step="V12c",
        status="PREVIEW" if preview else "PASSED",
        script=sha(Path(__file__).read_bytes()),
        source=manifest,
        rows=[len(decode(p.with_suffix(".csv").read_bytes())) for p in pages],
        hashes={p.name: sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},
    )
    check(report["rows"] == [32, 24, 8, 80], "figure counts")
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    with zipfile.ZipFile(out / "V12c.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for k in [*report["hashes"], "audit.json"]:
            z.write(out / k, k)
    print("V12c", report["status"], report["rows"])


if __name__ == "__main__":
    run()
