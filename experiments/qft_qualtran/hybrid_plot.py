"""Plot hybrid cost estimates and the grid savings needed for break-even."""
import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, StrMethodFormatter

from .plot import DATA, INK, MUTED, OUR, RRZ

PURPLE, BLUE, GREY = "#714899", "#3468BB", "#647686"
FAINT = "#E0E7ED"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=FAINT, lw=.8)
    ax.tick_params(length=0, colors=MUTED, pad=6, labelsize=10)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


def costs(source):
    rows = read(source/"comparison.csv")
    data = {(r["family"], int(r["n"])): r for r in rows if int(r["n"]) < 10_000}
    ns = sorted({n for _, n in data})
    ref = [int(data["base", n]["rrz_class"]) for n in ns]
    fig = Figure(figsize=(10.35, 7.7), facecolor="white")
    top, zoom = fig.subplots(2, 1, height_ratios=(1.25, 1))
    fig.subplots_adjust(left=.103, right=.951, top=.813, bottom=.135, hspace=.48)
    fig.text(.102, .94, "How close is the recursive QFT to RRZ?", fontsize=19,
             color=INK, weight="bold")
    fig.text(.102, .899, r"Estimated Toffoli-class gates at a $10^{-3}$ operator-norm target"
             f"    ·    {len(ns)} sizes below 10,000", fontsize=11.6, color=MUTED)
    top.set(xscale="log", yscale="log", xlim=(93, 10900), ylim=(4e7, 4.1e14))
    zoom.set(xlim=(4850, 10600), ylim=(0, 11))
    for ax in (top, zoom):
        style(ax)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    top.set_xticks([100, 200, 500, 1000, 2000, 5000, 9999])
    top.set_yticks([10.**e for e in (8, 10, 12, 14)])
    top.set_ylabel("Class gates", color=INK, labelpad=10)
    zoom.set_xticks([5000, 6000, 7000, 8000, 9000, 9999])
    zoom.set_yticks([1, 3, 5, 7, 9], ["1×", "3×", "5×", "7×", "9×"])
    zoom.set_ylabel("Cost / RRZ", color=INK, labelpad=11)
    zoom.set_xlabel(r"Number of boxes $n$", labelpad=7, color=INK)
    zoom.set_title("Cost relative to RRZ from 5,000 to 9,999 boxes", loc="left",
                   pad=10, weight="bold", color=INK, fontsize=12)
    zoom.axhspan(0, 1, color="#E9F3EE", zorder=-1)
    for key, name, color, line in (
            ("full", "Nested grids + ribbons", PURPLE, "-"),
            ("expanded", "Nested + adjacent", BLUE, "--"),
            ("one_tight", "One grid", OUR, "-"),
            ("rrz", "RRZ", RRZ, "-"),
            ("base", "Induction only", GREY, ":")):
        y = ref if key == "rrz" else [int(data[key, n]["total_class"]) for n in ns]
        top.plot(ns, y, color=color, lw=2, ls=line, marker="o", ms=3.4, label=name)
        pairs = [(n, cost/r) for n, cost, r in zip(ns, y, ref, strict=True) if n >= 5000]
        zoom.plot(*zip(*pairs), color=color, lw=2, ls=line, marker="o" if key != "rrz" else "",
                  ms=3.6)
        n, ratio = pairs[-1]
        label = "1×" if key == "rrz" else f"{ratio:.2f}×"
        zoom.annotate(label, (n, ratio), xytext=(9, -2 if key == "base" else 0),
                      textcoords="offset points", va="center", color=color, fontsize=10,
                      weight="bold")
    top.legend(loc="lower left", bbox_to_anchor=(-.012, 1.015, 1.025, .12), mode="expand",
               fontsize=10.4, ncol=5, frameon=False, handlelength=1.8, handletextpad=.45,
               labelcolor=INK)
    fig.text(.104, .021, "Each curve uses the cheapest tested split in its family. "
             "One grid and nested adjacent merges use tighter Fourier ranks.",
             color=MUTED, fontsize=9.3)
    return fig


def target(source):
    rows = read(source/"targets.csv")
    n, rrz = int(rows[0]["n"]), int(rows[0]["rrz_class"])
    fig = Figure(figsize=(10.2, 5.2), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=.099, right=.958, top=.764, bottom=.218)
    fig.text(.098, .9, f"What would it take to beat RRZ at {n:,} boxes?", fontsize=18,
             color=INK, weight="bold")
    fig.text(.098, .831, "Hypothetical savings on the outer grid with induction and actions held fixed",
             fontsize=11.4, color=MUTED)
    style(ax)
    speed = np.linspace(1, 4, 301)
    curves = np.array([(int(r["non_grid"])+int(r["outer"])/speed)/rrz for r in rows])
    threshold = min(float(r["grid_speedup"]) for r in rows if r["grid_speedup"])
    ax.set(xlim=(.95, 4.05), ylim=(.61, 2.29))
    ax.set_xlabel("Assumed reduction factor for the grid cost", color=INK, labelpad=7)
    ax.set_ylabel("Total cost / RRZ", color=INK, labelpad=7)
    ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4], ["1×", "1.5×", "2×", "2.5×", "3×", "3.5×", "4×"])
    ax.set_yticks([.75, 1, 1.25, 1.5, 1.75, 2, 2.25], [f"{x:g}×" for x in
                  (.75, 1, 1.25, 1.5, 1.75, 2, 2.25)])
    ax.axhspan(.61, 1, color="#E9F3EE", zorder=-1)
    ax.axhline(1, color=RRZ, ls="--", lw=1.5)
    ax.text(3.98, 1.04, "RRZ", color=RRZ, ha="right", weight="bold", fontsize=10)
    ax.plot(speed, curves.min(axis=0), color=OUR, lw=2.9)
    for x, dx, dy in ((1, 11, 0), (2, 0, 22), (3, 25, 33)):
        i = (x-1)*100
        y = curves[:, i].min()
        m = rows[curves[:, i].argmin()]["m"]
        ax.scatter([x], [y], color=OUR, edgecolor="white", s=62, zorder=4)
        ax.annotate(f"{y:.2f}× RRZ\n{m} chunks", (x, y), xytext=(dx, dy),
                    ha="left" if dx else "center", va="center", textcoords="offset points",
                    color=OUR, weight="bold", fontsize=10)
    ax.scatter([threshold], [1], color=RRZ, edgecolor="white", s=70, zorder=4)
    ax.annotate(f"Break-even at {threshold:.2f}×", (threshold, 1), xytext=(-18, -30),
                textcoords="offset points", ha="right", weight="bold", color=RRZ,
                arrowprops=dict(arrowstyle="-", color=RRZ))
    fig.text(.099, .045, "At each point the model picks the cheapest of 18 splits. "
             "A factor of 3× means the grid uses one third of its current gates.",
             color=MUTED, fontsize=9.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA/"qft_hybrid")
    parser.add_argument("--output-dir", type=Path, default=DATA/"plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, fn in (("vs-rrz", costs), ("target", target)):
        fig = fn(args.source)
        for ext in ("png", "pdf"):
            path = args.output_dir/f"qft-hybrid-{suffix}.{ext}"
            fig.savefig(path, dpi=170)
            print(path)


if __name__ == "__main__":
    main()
