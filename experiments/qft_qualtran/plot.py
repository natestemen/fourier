"""Plot the archived Qualtran comparison using Matplotlib alone."""
import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

DATA = Path(__file__).resolve().parents[2] / "data"
OUR, RRZ, INK, MUTED = "#006C83", "#BB4C1B", "#152A3B", "#486071"
DECADES = (100, 1_000, 10_000, 100_000, 1_000_000)


def read_costs(outer):
    name = "outer.csv" if outer else "recursive.csv"
    with (DATA / "qft_qualtran" / name).open(newline="") as f:
        rows = sorted((int(r["n"]), int(r["total_class"]), int(r["rrz_class"]))
                      for r in csv.DictReader(f) if outer or r["family"] == "full_ladder")
    sizes = [n for n, _, _ in rows]
    if len(set(sizes)) != len(rows) or not set(DECADES).issubset(sizes):
        raise ValueError(f"Missing or duplicated benchmark sizes in {name}")
    return rows


def series(ax, ns, values, color, marker, label=None):
    # Large follow-ups use fixed policies, with no samples between decades.
    split = ns.index(10_000)
    ax.plot(ns[:split+1], values[:split+1], color=color, lw=2.2)
    ax.plot(ns[split:], values[split:], color=color, lw=1.8, ls=(0, (2, 2)))
    ax.plot(ns, values, color=color, marker=marker, ls="none", ms=6.2,
            markeredgecolor="white", markeredgewidth=.9, label=label)


def comparison(outer=False):
    ns, ours, rrz = zip(*read_costs(outer))
    ratios = [cost/ref for cost, ref in zip(ours, rrz, strict=True)]
    fig = Figure(figsize=(10, 7.25), facecolor="white")
    top, lower = fig.subplots(2, 1, sharex=True, height_ratios=(1.65, 1))
    fig.subplots_adjust(left=.115, right=.95, top=.845, bottom=.155, hspace=.16)
    title = "Outer grid vs. the full RRZ transform" if outer else "Symmetric-group QFT gate costs"
    label = "Our outer grid only" if outer else "Our full recursion"
    fig.text(.115, .934, title, color=INK, weight="bold", fontsize=19)
    fig.text(.115, .882, r"Estimated Toffoli-class gates at $10^{-3}$ operator-norm error",
             color=MUTED, fontsize=12)

    for ax in (top, lower):
        ax.set(xscale="log", yscale="log", xlim=(78, 1_280_000))
        ax.set_xticks(DECADES, [f"{n:,}" for n in DECADES])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(color="#E1E8ED", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
    top.set_ylim(5e7, 3e19)
    top.set_yticks([10**p for p in range(8, 20, 2)])
    top.set_ylabel("Toffoli-class gates", color=INK, fontsize=11, labelpad=10)
    series(top, ns, ours, OUR, "o", label)
    series(top, ns, rrz, RRZ, "s", "RRZ v1.0.0")
    top.legend(loc="upper left", edgecolor="none", framealpha=1, labelcolor=INK, fontsize=11,
               handlelength=1, handletextpad=.5, markerscale=1.4)

    lower.set_ylim(.14 if outer else .2, 200 if outer else 440)
    ticks = [.2, 1, 5, 20, 100] if outer else [.5, 1, 5, 20, 100]
    lower.set_yticks(ticks, [f"{v:g}×" for v in ticks])
    lower.set_ylabel("Our cost / RRZ", color=INK, fontsize=11, labelpad=10)
    lower.set_xlabel(r"Number of boxes $n$", color=INK, fontsize=11.5, labelpad=8)
    lower.axhline(1, color=MUTED, ls=(0, (5, 3)), lw=1.2)
    lower.annotate("Equal cost", (100, 1), xytext=(0, 5), textcoords="offset points",
                   fontsize=10, color=MUTED)
    series(lower, ns, ratios, OUR, "o")
    for n in DECADES:
        y = ratios[ns.index(n)]
        below = .4 < y < 1
        offset = (7, 5) if n == 100 else (0, -7 if below else 9)
        lower.annotate(f"{y:.3g}×", (n, y), xytext=offset, va="top" if below else "baseline",
                       textcoords="offset points", color=OUR, weight="bold", fontsize=10.5,
                       ha="left" if n == 100 else "center")
    fig.text(.115, .027, "Both axes use log scales. Dashed lines connect the sparse benchmarks "
             "above 10,000 boxes.", color=MUTED, fontsize=9.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA / "plots")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for outer, name in [(False, "qft-recursive-vs-rrz"), (True, "qft-outer-vs-rrz")]:
        fig = comparison(outer)
        fig.savefig(out / f"{name}.png", dpi=180)
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
