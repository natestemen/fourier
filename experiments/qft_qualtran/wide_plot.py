"""Side-by-side log plots. Only Matplotlib and the saved table are needed."""
import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

DATA = Path(__file__).resolve().parents[2]/"data"
GRID, RRZ, INK, MUTED = "#007A74", "#C25224", "#142A3E", "#4D6174"


def figure(source):
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    x = [int(r["n"]) for r in rows]
    if x[0] != 100 or x[-1] != 1_000_000:
        raise ValueError("use the full comparison table")
    fig = Figure(figsize=(12.6, 6.5), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.072, right=.977, bottom=.25, top=.744, wspace=.19)
    fig.text(.036, .91, "Symmetric-group QFT resources", fontsize=21, color=INK, weight="bold")
    fig.text(.037, .854, rf"$10^{{-3}}$ operator-norm target    ·    {len(rows)} sizes"
             "    ·    Logarithmic scales", fontsize=11.6, color=MUTED)
    handles = [Line2D([], [], label=label, color=color, lw=2.6, marker=marker, ms=5)
               for label, color, marker in (("Our grid QFT", GRID, "o"), ("RRZ", RRZ, "s"))]
    fig.legend(handles=handles, ncol=2, loc="upper right", bbox_to_anchor=(.976, .965),
               frameon=False, labelcolor=INK, fontsize=12, handlelength=2.1, columnspacing=1.6)
    for i, (title, field, powers, limits) in enumerate((
        ("Toffoli-class gates", "toffoli_class", range(8, 20, 2), (4e7, 2.5e19)),
        ("Peak logical qubits", "qubits", range(4, 18, 2), (6e3, 1.5e16)),
    )):
        ax = axes[i]
        ax.set_title(title, loc="left", fontsize=14.5, color=INK, weight="bold", pad=12)
        ax.set(xscale="log", yscale="log", xlim=(86, 1.17e6), ylim=limits)
        ax.set_xticks([100, 1000, 10000, 100000, 1000000],
                      labels=["100", "1k", "10k", "100k", "1M"])
        ax.set_yticks([10**p for p in powers], labels=[rf"$10^{{{p}}}$" for p in powers])
        ax.set_xlabel("Number of boxes  n", color=INK, labelpad=7, fontsize=11)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.grid(color="#DAE3E9", lw=.8)
        for series, color, marker in (("rrz", RRZ, "s"), ("our", GRID, "o")):
            y = [int(r[f"{series}_{field}"]) for r in rows]
            ax.plot(x, y, color=color, marker=marker, ms=3.1, mew=0, lw=2.1)
        if not i:
            first = next(r for r in rows if float(r["gate_ratio"]) < 1)
            a, b = int(first["n"]), int(first["our_toffoli_class"])
            ax.scatter(a, b, s=48, edgecolor=GRID, facecolor="white", lw=1.8, zorder=6)
            ax.annotate(f"First sampled win"+chr(10)+f"at n = {a:,}", xy=(a, b),
                        xytext=(244, 1.1e15), va="center", color=INK, fontsize=10.5,
                        arrowprops=dict(arrowstyle="-", shrinkB=6, color=MUTED))
    last = rows[-1]
    gate = 1/float(last["gate_ratio"])
    space = float(last["qubit_ratio"])/1e6
    fig.text(.072, .102, f"At 1M, our gate count is {100/gate:.1f}% of RRZ’s.",
             color=GRID, fontsize=12, weight="bold")
    fig.text(.564, .102, f"At 1M, our estimate is {space:.1f} million times RRZ’s.",
             color=GRID, fontsize=12, weight="bold")
    fig.text(.072, .039, "Each size uses the same circuit layout in both panels. Our peak estimate"
             " assumes intermediate results stay in memory until cleanup.",
             fontsize=10.3, color=MUTED)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA/"qft_wide"/"comparison.csv")
    parser.add_argument("--output", type=Path, default=DATA/"plots"/"qft-wide")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig = figure(args.source)
    for ext in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(ext), dpi=170)
