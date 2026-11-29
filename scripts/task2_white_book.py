# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Task 2 White Book: main figure and one-page A4 PDF (text from docs/WHITE_BOOK.md).

    python scripts/task2_white_book.py
Every number is read from reports/task2/results_*.json or phase4_robustness.json.
"""
from __future__ import annotations

import json
import re

import numpy as np

from hparis import config
from hparis.task2 import viz

OUT = config.ROOT / "reports" / "task2"
SOURCES = ["uk_commons", "us_congress", "assemblee", "senat"]
INSTR = ["final", "m1_affect", "rank_xview", "textlex", "hmvat_T4"]


def main_figure(plt, path, small=False):
    res = {n: json.loads((OUT / f"results_{n}.json").read_text()) for n in INSTR}
    ss = {n: {r["source"]: r for r in res[n]["arousal"]["shift_share"] if r["window"] == "full"}
          for n in INSTR}
    fig, ax = plt.subplots(figsize=(4.6, 2.9) if small else (6.4, 3.6))
    y = np.arange(len(SOURCES))[::-1]
    f = ss["final"]
    for j, (key, col, lab) in enumerate((("composition", viz.SERIES[1], "agenda change"),
                                         ("within", viz.SERIES[0], "same topics, more intense"))):
        vals = np.array([f[s][key] for s in SOURCES])
        ax.barh(y + (0.5 - j) * 0.34, vals, height=0.32, color=col, label=lab)
        if key == "within":
            others = np.array([[ss[n][s]["within"] for n in INSTR] for s in SOURCES])
            ax.hlines(y + (0.5 - j) * 0.34, others.min(1), others.max(1), color=viz.INK,
                      lw=1.2, label="range over 5 emotion models")
            ax.plot(others.min(1), y + (0.5 - j) * 0.34, "|", color=viz.INK, ms=6)
            ax.plot(others.max(1), y + (0.5 - j) * 0.34, "|", color=viz.INK, ms=6)
    tot = np.array([f[s]["total"] for s in SOURCES])
    ax.plot(tot, y, "D", color=viz.INK2, ms=5, mec="white", mew=1, label="total change", zorder=5)
    ax.axvline(0, color=viz.INK2, lw=0.8)
    lab = {s: f"{viz.SRC_LABEL[s].replace('UK House of ', '')}\n{f[s]['p0']} → {f[s]['p1']}"
           for s in SOURCES}
    ax.set_yticks(y, [lab[s] for s in SOURCES], fontsize=7 if small else 8)
    ax.set_xlabel("change in mean arousal (SD of each parliament)", fontsize=7 if small else 8)
    ax.tick_params(axis="x", labelsize=7 if small else 8)
    ax.legend(fontsize=6 if small else 7, loc="upper center", bbox_to_anchor=(0.42, -0.2),
              ncol=2, handlelength=1.2)
    ax.set_title("Arousal: agenda change vs same topics, more intense",
                 fontsize=8 if small else 10)
    fig.savefig(path)
    plt.close(fig)


def md_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs from the White Book markdown (## headings)."""
    parts = re.split(r"^## ", text, flags=re.MULTILINE)
    out = [("", parts[0])]
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        out.append((head.strip(), body.strip()))
    return out


def plain(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    s = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", s)
    return s.replace("`", "")


def wrap_pt(text: str, width_pt: float, fs: float, weight: str = "normal",
            indent: str = "") -> list[str]:
    """Greedy word wrap measured with the real font metrics (points)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    prop = FontProperties(size=fs, weight=weight)
    t2p = TextToPath()

    def width(x):
        return t2p.get_text_width_height_descent(x, prop, ismath=False)[0]
    lines, cur = [], ""
    lead = text[: len(text) - len(text.lstrip())]
    for w in text.split():
        cand = f"{cur} {w}" if cur else (indent if lines else lead) + w
        if cur and width(cand) > width_pt:
            lines.append(cur)
            cur = indent + w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def render_pdf(plt, md_path, fig_path, pdf_path, fs=9.0):
    secs = md_sections(md_path.read_text())
    title = secs[0][1].strip().splitlines()
    head = plain(title[0].lstrip("# ").strip())
    sub = plain(" ".join(t for t in title[1:] if t.strip() and not t.startswith("<!--")))
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.05, 0.975, head, fontsize=14, fontweight="bold", va="top", color=viz.INK)
    ys = 0.951
    for line in wrap_pt(sub, 0.90 * 8.27 * 72, 7.4):
        fig.text(0.05, ys, line, fontsize=7.4, va="top", color=viz.INK2)
        ys -= 7.4 * 1.3 / 11.69 / 72
    top = ys - 0.012
    names = [h for h, _ in secs[1:]]

    def block(x, ytop, width_frac, heading, text, fs=fs, lead=1.28):
        fig.text(x, ytop, heading, fontsize=9.2, fontweight="bold", va="top", color=viz.SERIES[0])
        yy = ytop - 0.018
        step = fs * lead / 11.69 / 72
        for para in text.split("\n"):
            para = para.strip()
            if not para:
                continue
            bullet = para.startswith("- ")
            para = para[2:] if bullet else para
            m = re.match(r"\*\*(.+?)\*\*\s*(.*)", para)
            lead_txt, rest = (m.group(1), m.group(2)) if m else ("", para)
            first = True
            for txt, weight in ((lead_txt, "bold"), (plain(rest), "normal")):
                if not txt:
                    continue
                pre = "• " if bullet and first else ("   " if bullet else "")
                for line in wrap_pt(pre + txt, width_frac * 8.27 * 72, fs, weight,
                                    indent="   " if bullet else ""):
                    fig.text(x, yy, line, fontsize=fs, va="top", color=viz.INK,
                             fontweight=weight)
                    yy -= step
                first = False
            yy -= 0.004
        return yy

    body = {h: b for h, b in secs[1:]}
    yl = block(0.05, top, 0.435, names[0], body[names[0]])
    yl = block(0.05, yl - 0.006, 0.435, names[1], body[names[1]])
    img = plt.imread(fig_path)
    h = 0.45 * img.shape[0] / img.shape[1] * 8.27 / 11.69
    axf = fig.add_axes([0.515, top + 0.005 - h, 0.45, h])
    axf.imshow(img)
    axf.axis("off")
    yr = block(0.52, top - h - 0.008, 0.43, names[2], body[names[2]])
    yr = block(0.52, yr - 0.006, 0.43, names[3], body[names[3]])
    yb = min(yl, yr) - 0.008
    fig.add_artist(plt.Line2D([0.05, 0.95], [yb + 0.004, yb + 0.004], color=viz.GRID, lw=1))
    yend = block(0.05, yb, 0.90, names[4], body[names[4]])
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(pdf_path)
        fig.savefig(pdf_path.with_suffix(".png"), dpi=110)
    plt.close(fig)
    return yl, yr, yend


def main():
    plt = viz.setup()
    main_figure(plt, OUT / "fig" / "wb_main.png")
    main_figure(plt, OUT / "fig" / "wb_main_small.png", small=True)
    yl, yr, yend = render_pdf(plt, config.ROOT / "docs" / "WHITE_BOOK.md",
                              OUT / "fig" / "wb_main_small.png", OUT / "white_book.pdf")
    print(f"columns end at {yl:.3f} / {yr:.3f}; page text ends at {yend:.3f} (keep > 0.03)")


if __name__ == "__main__":
    main()
