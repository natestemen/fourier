"""Plot the archived Qualtran comparison using Matplotlib alone."""
import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

DATA = Path(__file__).resolve().parents[2] / "data"
OUR, RRZ, INK, MUTED = "#006C83", "#BB4C1B", "#152A3B", "#486071"
DECADES = tuple(10**i for i in range(2, 9))


def size_label(n):
    return f"{n//1_000_000}M" if n >= 1_000_000 else f"{n:,}"


def read_costs(outer):
    name = "outer.csv" if outer else "recursive.csv"
    with (DATA / "qft_qualtran" / name).open(newline="") as f:
        rows = [(int(r["n"]), int(r["total_class"]), int(r["rrz_class"]))
                for r in csv.DictReader(f) if outer or r["family"] == "full_ladder"]
    with (DATA / "qft_qualtran" / "extended.csv").open(newline="") as f:
        key = "root" if outer else "total_class"
        rows.extend((int(r["n"]), int(r[key]), int(r["rrz_class"])) for r in csv.DictReader(f))
    rows.sort()
    sizes = [n for n, _, _ in rows]
    if len(set(sizes)) != len(rows) or not set(DECADES).issubset(sizes):
        raise ValueError(f"Missing or duplicated benchmark sizes in {name}")
    return rows


def series(ax, ns, values, color, marker, label=None):
    # The archived layout search ended at 10,000.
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
        ax.set(xscale="log", yscale="log", xlim=(70, 145_000_000))
        ax.set_xticks(DECADES, [size_label(n) for n in DECADES])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(color="#E1E8ED", lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
    top.set_ylim(4e7, 8e24)
    top.set_yticks([10.0**p for p in range(8, 25, 4)])
    top.set_ylabel("Toffoli-class gates", color=INK, fontsize=11, labelpad=10)
    series(top, ns, ours, OUR, "o", label)
    series(top, ns, rrz, RRZ, "s", "RRZ v1.0.0")
    top.legend(loc="upper left", edgecolor="none", framealpha=1, labelcolor=INK, fontsize=11,
               handlelength=1, handletextpad=.5, markerscale=1.4)

    lower.set_ylim(.014 if outer else .16, 240 if outer else 440)
    ticks = [.03, .2, 1, 10, 100] if outer else [.5, 1, 5, 20, 100]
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
    fig.text(.115, .027, "Dashed lines connect fixed-layout trials. Above 100,000 boxes, "
             "the outer grid uses 10 chunks.", color=MUTED, fontsize=9.5)
    return fig


def split_comparison():
    """Enlarge the region where the end-to-end lines are nearly coincident."""
    fig = Figure(figsize=(10, 5), facecolor="white")
    ax = fig.subplots()
    fig.subplots_adjust(left=.105, right=.89, top=.795, bottom=.2)
    fig.text(.105, .9, "Full recursion relative to RRZ", color=INK, weight="bold", fontsize=19)
    fig.text(.105, .834, "Estimated Toffoli-class gate ratio by outer grid split", color=MUTED,
             fontsize=12)
    ax.set(xscale="log", xlim=(900_000, 110_000_000), ylim=(0, 1.45))
    ticks = [1_000_000, 2_000_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000, 100_000_000]
    ax.set_xticks(ticks, [size_label(n) for n in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([.25*i for i in range(6)], [f"{.25*i:g}×" for i in range(6)])
    ax.set_xlabel(r"Number of boxes $n$", color=INK, fontsize=11.5, labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(color="#E1E8ED", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10.5)
    ax.axhline(1, color=RRZ, ls=(0, (5, 3)), lw=1.4)
    ax.annotate("RRZ", (100_000_000, 1), xytext=(12, 0), textcoords="offset points",
                color=RRZ, fontsize=11, va="center", weight="bold")
    ten = [(n, ours/ref) for n, ours, ref in read_costs(False) if n >= 1_000_000]
    with (DATA / "qft_qualtran" / "sensitivity.csv").open(newline="") as f:
        twenty = [(int(r["n"]), int(r["total_class"])/int(r["rrz_class"]))
                  for r in csv.DictReader(f)]
    for points, chunks, color, marker in [(ten, 10, OUR, "o"), (twenty, 20, "#7743A2", "D")]:
        x, y = zip(*points)
        ax.plot(x, y, color=color, marker=marker, ms=6.5, markeredgecolor="white",
                markeredgewidth=.8, lw=2.2)
        ax.annotate(f"{chunks} chunks\n{y[-1]:.3g}×", (x[-1], y[-1]), xytext=(12, 0),
                    textcoords="offset points", color=color, fontsize=11, weight="bold",
                    va="center")
    fig.text(.105, .025, r"Below 1×, our estimate uses fewer gates. Both splits use the same "
             r"$10^{-3}$ operator-norm error target.", color=MUTED, fontsize=9.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA / "plots")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for fig, name in [(comparison(), "qft-recursive-vs-rrz"),
                      (comparison(True), "qft-outer-vs-rrz"),
                      (split_comparison(), "qft-large-splits")]:
        fig.savefig(out / f"{name}.png", dpi=180)
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
