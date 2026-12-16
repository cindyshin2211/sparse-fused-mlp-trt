#!/usr/bin/env python3
# make_figures.py — draw the README figures and fill the README per-GPU result tables from results/. Output: docs/*.png, README.md
import json, math, os, statistics as st
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200})
GPUS = [("5090", "RTX 5090"), ("Ada", "RTX 2000 Ada"), ("A6000", "RTX A6000"), ("Orin", "Jetson Orin")]
MODELS = [("deitS", "DeiT-S"), ("deit3S", "DeiT3-S"), ("caitS24", "CaiT-S24"), ("deitB", "DeiT-B"), ("deit3B", "DeiT3-B"),
          ("beitB", "BEiT-B"), ("vitB384", "ViT-B@384"), ("mixerB", "Mixer-B"), ("vitL", "ViT-L"), ("deit3L", "DeiT3-L"),
          ("mixerL", "Mixer-L"), ("vitL384", "ViT-L@384"), ("vitH", "ViT-H")]

def grid():
    d = json.load(open(f"{R}/results/grid_4gpu.json"))
    cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", BLUE, "#9dc8f7", "#efefef", "#f9b48f", ORANGE])
    norm = TwoSlopeNorm(vmin=-27, vcenter=0, vmax=6)
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [8, 8, 8, 4]}, sharey=True)
    for ax, (g, name) in zip(axs, GPUS):
        M = np.array([d[g][m] for m, _ in MODELS]); nb = M.shape[1]
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(nb):
                v = M[i, j]; ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.6, color="white" if v < -12 else INK)
        ax.set_xticks(range(nb)); ax.set_xticklabels([2 ** j for j in range(nb)]); ax.set_xlabel("batch size")
        ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([n for _, n in MODELS])
        ax.set_xticks(np.arange(-.5, nb), minor=True); ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{name}   median {st.median(M.ravel()):+.1f}%", loc="left", fontsize=9.5, fontweight="bold")
    cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.035); cb.outline.set_visible(False)
    cb.set_label("latency change vs TensorRT 2:4 (%), negative = faster", labelpad=8)
    fig.canvas.draw(); p = axs[0].get_position()   # title starts at the left edge of the first panel
    fig.text(p.x0, p.y1 + 0.075, "End-to-end latency of the fused sparse kernel against the faster TensorRT 2:4 engine", ha="left", va="bottom", fontsize=11)
    fig.savefig(f"{R}/docs/grid_heatmap.png", bbox_inches="tight", pad_inches=0.08); plt.close(fig)

def pipeline():   # the three FC1/FC2 execution paths compared in the paper
    from matplotlib.patches import FancyBboxPatch
    SP, DN, EX = ("#eaf1fe", "#3b6fd9", "#234a9c"), ("#fdf0e7", "#dd8452", "#a8501f"), ("#f2f3f5", "#a3aab4", "#5b6570")   # fill, edge, text
    fig, ax = plt.subplots(figsize=(9.6, 3.3)); ax.set_xlim(0, 9.6); ax.set_ylim(0.1, 3.4); ax.axis("off")
    rows = [("TensorRT 2:4", "default", [("FC1 + GELU", "dense", DN, 2.5), ("FC2", "sparse", SP, 1.3)], "FC1 loses sparsity"),
            ("TensorRT 2:4", "GELU split out", [("FC1", "sparse", SP, 1.3), ("GELU", "extra kernel", EX, 1.0), ("FC2", "sparse", SP, 1.3)],
             "extra pass over the FC1 output"),
            ("This repository", "fused sparse kernel", [("FC1 + GELU", "sparse", SP, 2.5), ("FC2", "sparse", SP, 1.3)], "sparse FC1, no extra pass")]
    for i, (a, b, boxes, note) in enumerate(rows):
        y = 2.85 - i * 1.05; last = i == 2
        if last: ax.add_patch(FancyBboxPatch((0.02, y - 0.47), 9.56, 0.94, boxstyle="round,pad=0,rounding_size=0.1", fc="#f5f8ff", ec="#d5e1fb", lw=1))
        ax.text(0.2, y + 0.13, a, fontsize=10.5, fontweight="bold", va="center", color="#1f2733")
        ax.text(0.2, y - 0.15, b, fontsize=9, color="#6b7480", va="center"); x = 2.4
        for j, (t, sub, (fc, ec, tc), w) in enumerate(boxes):
            if j: ax.annotate("", (x, y), (x - 0.3, y), arrowprops=dict(arrowstyle="-|>", color="#9aa3ad", lw=1.1, shrinkA=2, shrinkB=2))
            solid = last and j == 0   # the fused sparse FC1 is the one filled box
            ax.add_patch(FancyBboxPatch((x, y - 0.29), w, 0.58, boxstyle="round,pad=0,rounding_size=0.09", fc=ec if solid else fc, ec=ec, lw=1.3))
            ax.text(x + w / 2, y + 0.09, t, color="white" if solid else tc, fontsize=10, fontweight="bold", ha="center", va="center")
            ax.text(x + w / 2, y - 0.13, sub, color="white" if solid else tc, fontsize=8.5, ha="center", va="center"); x += w + 0.3
        ax.text(6.95, y, note, fontsize=9.5, va="center", color="#234a9c" if last else "#4a5360", fontweight="bold" if last else "normal")
    fig.savefig(f"{R}/docs/pipeline.png", bbox_inches="tight", pad_inches=0.06); plt.close(fig)

def readme():   # per-GPU collapsible tables, written between the grid-tables markers of README.md
    d = json.load(open(f"{R}/results/grid_4gpu.json")); out = []
    neg = lambda v: math.copysign(1, v) < 0   # -0.0 is a negative value rounded to one decimal
    mark = lambda v: ("\U0001F7E6" if v <= -10 else "\U0001F539" if neg(v) else "\U0001F538") + f" {v:+.1f}"
    for g, name in GPUS:
        M = [d[g][m] for m, _ in MODELS]; flat = [v for r in M for v in r]; nb = len(M[0])
        out += ["<details>", f"<summary><b>{name}</b>: median {st.median(flat):+.1f}%, best {min(flat):+.1f}%, "
                f"faster in {sum(neg(v) for v in flat)} of {len(flat)} cells</summary>", "", '<div align="center">', "",
                "| Model | " + " | ".join(f"b{2 ** j}" for j in range(nb)) + " |", "|---|" + "---:|" * nb]
        out += [f"| {n} | " + " | ".join(mark(v) for v in r) + " |" for (_, n), r in zip(MODELS, M)] + ["", "</div>", "", "</details>", ""]
    a, b = "<!-- grid-tables:begin -->\n", "<!-- grid-tables:end -->"
    s = open(f"{R}/README.md").read(); i, j = s.index(a) + len(a), s.index(b)
    open(f"{R}/README.md", "w").write(s[:i] + "\n".join(out) + s[j:])

if __name__ == "__main__":
    os.makedirs(f"{R}/docs", exist_ok=True); grid(); pipeline(); readme(); print("wrote docs/*.png, README.md result tables")
