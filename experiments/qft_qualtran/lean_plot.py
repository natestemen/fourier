"""Plot the finite grid comparison without invoking Qualtran."""
import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

DATA = Path(__file__).resolve().parents[2]/"data"
INK, MUTED, TEAL, BLUE = "#142941", "#4B6276", "#00755F", "#465CB5"


def plot(source):
    with (source/"layouts.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if 6000 <= int(r["n"]) < 10000]
    sizes = sorted({int(r["n"]) for r in rows})
    fig = Figure(figsize=(10.5, 5.5), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=.088, bottom=.198, right=.955, top=.79)
    fig.text(.085, .91, "Full transform cost relative to RRZ", color=INK,
             weight="bold", size=20)
    fig.text(.086, .85, r"Estimated Toffoli-class gates   •   $10^{-3}$ operator-norm target"
             "   •   Best tested split per schedule", color=MUTED, size=11.5)
    ax.set(xlim=(5950, 11150), ylim=(.75, 1.425),
           xticks=range(6000, 10001, 500), yticks=[.8, .9, 1., 1.1, 1.2, 1.3, 1.4])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    ax.axhspan(.75, 1, color="#EDF8F5", zorder=-2)
    for y in ax.get_yticks():
        ax.axhline(y, color="#DBE5E9", lw=.8, zorder=-1)
    ax.plot([5950, 9999], [1, 1], color=INK, ls=(0, (5, 3)), lw=1.6)
    ax.text(10100, 1., "RRZ  1.000×", color=INK, fontsize=11, va="center", weight="bold")
    for key, label, color in (("fixed", "Fixed bands", BLUE), ("balanced", "Balanced", TEAL)):
        ratios = [min(float(r["ratio"]) for r in rows if int(r["n"]) == n and r["schedule"] == key)
                  for n in sizes]
        ax.plot(sizes, ratios, color=color, lw=2.3, marker="o", mec="white", mew=.7, ms=5.5)
        ax.text(10100, ratios[-1], f"{label}  {ratios[-1]:.3f}×",
                color=color, weight="bold", size=10.5, va="center")
        if key == "balanced":
            first = next(i for i, x in enumerate(ratios) if x < 1)
            n, ratio = sizes[first], ratios[first]
            ax.scatter(n, ratio, s=68, facecolors="white", edgecolors=color, lw=2.2, zorder=5)
            ax.annotate(f"First sampled win at {n:,}"+chr(10)+f"{ratio:.3f}× RRZ",
                        xy=(n, ratio-.011), xytext=(6370, .842), color=color, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=1.15), fontsize=10.8)
    ax.set_xlabel("Number of boxes  n", labelpad=8, color=INK, fontsize=11)
    fig.text(.086, .034,
             "Lower is cheaper. Lines connect samples. Estimates include all child calls and assume ample workspace.",
             color=MUTED, size=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA/"qft_lean")
    parser.add_argument("--output", type=Path, default=DATA/"plots"/"lean_grid.png")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    plot(args.source).savefig(args.output, dpi=165)
