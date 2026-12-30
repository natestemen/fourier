"""Display theorem growth separately from the modeled paper base."""
import csv
from math import ceil, log10

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from .paper_range import DATA, OUTPUT, factors

OUR, REF, INK, MUTED = "#066F72", "#B8481D", "#14283F", "#455B72"


def axes_style(ax, lo, hi, step, relative):
    ax.set(xscale="log", yscale="log", xlim=(80, 1.22e6), ylim=(10.**lo, 10.**hi))
    ax.set_xticks([100, 1000, 10000, 100000, 1000000], ["100", "1k", "10k", "100k", "1M"])
    powers = range(ceil(lo/step)*step, ceil(hi), step)
    labels = ["1" if i == 0 else rf"$10^{{{i}}}$" for i in powers]
    if relative:
        labels = [s+"×" for s in labels]
    ax.set_yticks([10.**i for i in powers], labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=MUTED)
    ax.grid(color="#DCE4EB", lw=.8)


def plot(rows):
    x = [int(r["n"]) for r in rows]
    fig = Figure(figsize=(12, 9.1), facecolor="white")
    fig.text(.047, .945, r"Symmetric-group QFT   /   $D^5$ paper vs. RRZ",
             weight="bold", size=19, color=INK)
    fig.text(.048, .908, r"$100\leq n\leq10^6$ boxes     •     $\epsilon=10^{-3}$"
             "     •     Diamond norm for our paper, operator norm for RRZ", color=MUTED, size=11)
    handles = [Line2D([], [], color=color, label=name, lw=2.8)
               for color, name in [(OUR, r"Our $D^5$ paper"), (REF, "RRZ v1.0.0")]]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .987),
               frameon=False, ncol=2, labelcolor=INK, handlelength=1.8,
               columnspacing=1.5, fontsize=11.5)
    # Two clearly separated scales. The paper's big-O factors have no
    # numerical prefactor. Do not use them to manufacture absolute counts.
    fig.text(.048, .847, "Growth relative to n = 100", weight="bold", color=INK, size=15)
    fig.text(.048, .814, "Each curve starts at 1×. We compare the paper’s bound factors with growth in RRZ’s estimates.",
             size=10.7, color=MUTED)
    fig.text(.048, .449, "Estimated counts for one choice of base case", color=INK, weight="bold", size=15)
    fig.text(.048, .416, r"All sizes are below the paper’s cutoff $M=2^{70}$. We use its one-column construction throughout.",
             size=10.7, color=MUTED)
    panels = [[fig.add_axes([left, y, .388, .211]) for left in (.093, .578)]
              for y in (.536, .14)]
    # Include both sides of every integer precision step in D.
    dense = sorted({*x, *(2**p-j for p in range(7, 20) for j in (0, 1))})
    for i, (field, title) in enumerate((("gate", r"Gate growth   •   $n^{3/2}D^5$"),
                                         ("qubit", r"Qubit growth   •   $nD^5$"))):
        ax = panels[0][i]
        axes_style(ax, -.38 if not i else -.24, 11.38 if not i else 5.6, 3 if not i else 1, True)
        ax.set_title(title, loc="left", color=INK, weight="bold", size=12, pad=9)
        ax.plot(x, [float(r[f"rrz_{field}_growth"]) for r in rows], color=REF, lw=2.25)
        ax.plot(dense, [factors(n)[i]/factors(100)[i] for n in dense], color=OUR, lw=2.25)
    for i, (a, b, label) in enumerate((("base_toffoli", "rrz_toffoli", "Toffoli-class gates"),
                                        ("qubits", "rrz_qubits", "Peak logical qubits"))):
        ax = panels[1][i]
        ys = [int(r[a]) for r in rows]
        axes_style(ax, 7.25 if not i else 3.9,
                   29.45 if not i else log10(max(ys))+.55, 5 if not i else 2, False)
        ax.set_title(label, loc="left", color=INK, weight="bold", size=12, pad=9)
        ax.plot(x, ys, color=OUR, lw=2.25, marker="o", ms=2.5, mew=0)
        ax.plot(x, [int(r[b]) for r in rows], color=REF, lw=2.25, marker="s", ms=2.5, mew=0)
        ax.set_xlabel("Number of boxes  n", color=INK, fontsize=10.5, labelpad=6)
    fig.text(.048, .034, "Our theorem bounds Clifford + T gates. The absolute estimates depend on the choice of base,"
             " arithmetic and workspace.", color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    with OUTPUT.open(newline="") as f:
        figure = plot(list(csv.DictReader(f)))
    for ext in ("png", "pdf"):
        path = DATA/"plots"/f"qft-paper-range.{ext}"
        path.parent.mkdir(exist_ok=True, parents=True)
        figure.savefig(path, dpi=155)
