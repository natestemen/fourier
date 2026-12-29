"""Plot checked-in integer gate counts. Requires Matplotlib, no Qualtran."""
import argparse
import csv
from math import log2
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from .paper_plan import PROOF_M
from .plot import DATA, INK, MUTED, OUR, RRZ

TRIAL = "#754A95"
GRID = "#DDE6EB"


def rows(source, name):
    with (source / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def panels(title, subtitle):
    fig = Figure(figsize=(10.1, 7.05), facecolor="white")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1.5, 1))
    fig.subplots_adjust(left=.105, right=.96, top=.835, bottom=.167, hspace=.14)
    fig.text(.105, .931, title, color=INK, weight="bold", fontsize=18)
    fig.text(.105, .877, subtitle, color=MUTED, fontsize=11.5)
    for ax in (top, bottom):
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=.8)
        ax.tick_params(length=0, colors=MUTED, pad=6, labelsize=10)
        ax.spines[:].set_visible(False)
    return fig, top, bottom


def comparison(source):
    data = [r for r in rows(source, "comparison") if r["allocation"] == "operator"]
    proof = [r for r in data if int(r["m"]) == PROOF_M]
    trial = [r for r in data if int(r["m"]) == 256]
    ns = [int(r["n"]) for r in proof]
    assert ns == [int(r["n"]) for r in trial]
    fig, top, bottom = panels(
        "Symmetric-group QFT costs through one trillion boxes",
        r"Qualtran resource estimates at a common $10^{-3}$ operator-norm target")
    for ax in (top, bottom):
        ax.set(xscale="log", yscale="log", xlim=(6e1, 1.67e12))
        ax.set_xticks([10**e for e in range(2, 13, 2)])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    top.set_ylim(1e7, 1e46)
    top.set_yticks([10.**p for p in (8, 16, 24, 32, 40)])
    top.set_ylabel("Toffoli-class gates", color=INK, labelpad=9)
    top.plot(ns, [int(r["rrz_class"]) for r in proof], color=RRZ, marker="s",
             lw=2, ms=3.8, label="RRZ v1.0.0")
    for series, color, marker, label in (
            (proof, OUR, "o", r"$M=2^{70}$   Direct base throughout"),
            (trial, TRIAL, "^", r"$M=256$   Experimental recursion")):
        top.plot(ns, [int(r["total_class"]) for r in series], color=color, marker=marker,
                 lw=1.8, ms=4.4, label=label)
        ratios = [float(r["over_rrz"]) for r in series]
        bottom.plot(ns, ratios, color=color, lw=1.9, marker=marker, ms=4.7)
        label = (f"{ratios[-1]/1e9:.2f} billion ×" if series is proof else f"{ratios[-1]:,.0f}×")
        bottom.annotate(label, (ns[-1], ratios[-1]), xytext=(-2, 10 if series is proof else 19),
                        textcoords="offset points", color=color, weight="bold", ha="right")
    top.legend(loc="upper left", framealpha=1, edgecolor="none", labelcolor=INK, fontsize=10.5)
    bottom.set_ylim(1.2e5, 4.8e11)
    bottom.set_yticks([10.**p for p in (6, 8, 10)], [r"$10^6$×", r"$10^8$×", r"$10^{10}$×"])
    bottom.set_ylabel("Our cost / RRZ", color=INK, labelpad=9)
    bottom.set_xlabel(r"Number of boxes $n$", color=INK, labelpad=7)
    fig.text(.105, .029, "Both models use padded one-column bases and estimated arithmetic costs. "
             "The first experimental split is at 256.", color=MUTED, fontsize=9.4)
    return fig


def scaling(source):
    samples = {int(r["n"]): r for r in rows(source, "scaling") if int(r["n"]) >= PROOF_M}
    ns = sorted(samples)
    x = [log2(n) for n in ns]
    costs = {n: log2(int(r["total_class"])) for n, r in samples.items()}
    fig, top, bottom = panels(
        "How fast does the recursive schedule grow?",
        r"Paper parameters, $M=2^{70}$ and $10^{-3}$ diamond-norm target. "
        "All sizes exceed RRZ’s supported range.")
    for ax in (top, bottom):
        ax.set_xlim(68.5, x[-1]+1.5)
        ax.set_xticks(range(70, int(x[-1])+1, 10))
        ax.axvline(140, color=MUTED, lw=1, ls=(0, (4, 3)))
    top.set_ylabel(r"$\log_2$ Toffoli-class gates", color=INK, labelpad=10)
    top.plot(x, [costs[n] for n in ns], color=OUR, marker="o", ms=4.6, lw=2.3,
             label="Full resource estimate")
    top.plot(x, [costs[PROOF_M]+1.5*(e-70) for e in x], color=TRIAL, ls="--", lw=1.9,
             label=r"$n^{3/2}$ growth anchored at $2^{70}$")
    top.legend(loc="upper left", framealpha=1, edgecolor="none", labelcolor=INK, fontsize=10.5)
    top.text(138, 248, "Two Fourier levels", ha="right", color=MUTED, fontsize=10)
    top.text(142, 248, "Three levels", color=MUTED, fontsize=10)
    # Use equal log intervals. The data also include near-boundary pairs,
    # where the exponent denominator would round to zero as a float.
    exponents = list(range(70, int(x[-1])+1, 10))
    slopes = [(costs[1 << (e+10)]-costs[1 << e])/10 for e in exponents[:-1]]
    bottom.bar([e+5 for e in exponents[:-1]], [v-1.5 for v in slopes], bottom=1.5,
               width=8.5, color=OUR)
    bottom.axhline(1.5, color=TRIAL, lw=1.7, ls="--")
    for e, alpha in zip(exponents, slopes):
        bottom.text(e+5, alpha+.025, f"{alpha:.2f}", ha="center", fontsize=9.5, color=INK)
    bottom.set_ylim(1.45, max(slopes)+.12)
    bottom.set_yticks([1.5, 1.7, 1.9, 2.1])
    bottom.set_ylabel("Effective exponent", color=INK, labelpad=10)
    bottom.set_xlabel(r"$\log_2 n$    (70 means $2^{70}$ boxes)", labelpad=7, color=INK)
    fig.text(.105, .029, r"Each bar measures growth over a $2^{10}$-fold increase in $n$. "
             r"The theorem allows a $D^5$ factor. Stable exchanges drive the peak.",
             color=MUTED, fontsize=9.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA/"qft_paper")
    parser.add_argument("--output-dir", type=Path, default=DATA/"plots")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, plot in (("vs-rrz", comparison), ("scaling", scaling)):
        fig = plot(args.source)
        for ext in ("png", "pdf"):
            path = args.output_dir / f"qft-paper-{name}.{ext}"
            fig.savefig(path, dpi=170)
            print(path)


if __name__ == "__main__":
    main()
