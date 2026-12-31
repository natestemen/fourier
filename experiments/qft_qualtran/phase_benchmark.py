"""Like-for-like substitution in the archived induction and one-grid counts.

Use the pinned RRZ environment documented in data/qft_optimized/induction.md.
Public choices are made once per address range, never on a quantum branch.
"""
import argparse
import csv
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from snqft.grow import GrowWidths, oracles
from snqft.reversible import compile_program

from .. import gap_logs, qft_base, qft_corner_shift, qft_grid, qft_interface
from ..qft_phase_lookup import price
from . import hybrid, hybrid_induction, lean_star, wide_star
from .benchmark import DATA, save
from .paper_plan import PROOF_M
from .wide_benchmark import unpack
from .wide_reference import read


@lru_cache(maxsize=512)
def growth(n, g):
    """Class savings and additional live tape bound at the largest level.

    The complete direct and child schedules share the same Grow widths
    given n and g. Validity masks, slot rotations and copies are unchanged.
    Reserve all nodes even when the Boolean compiler reuses an XOR wire.
    """
    widths = GrowWidths.of(n, g, (2*n).bit_length())
    steps = sums = angles = 0
    for a, b, s, _ in qft_grid.level_blocks(n):
        steps += (b-a+1)*s*(s-1)
        sums += (b-a+1)*(s-2)
        angles += (b-a+1)*s
    peak = s*(s-1), s-2, s
    savings = scratch = 0
    for gate, calls, factor, copies in zip(oracles(widths), (steps, sums, angles),
                                          (3, 3, 1), peak, strict=True):
        p = compile_program(gate.kind, gate.w, gate.b, keep=False)
        savings += factor*calls*p.counts["and"]
        scratch += copies*(p.next-p.nin+len(p.output))
    return savings, scratch


@lru_cache(maxsize=65536)
def read_price(bound, b):
    """Include both the existing monomial method and the new phase method."""
    prior = lean_star.split(bound, b)[0]
    new = price(bound, b, True)
    return min(prior, new.toffoli) if new else prior


def groups(lo, hi):
    """Round a public gap cap upward to one of <=32 bins per binary width."""
    while lo <= hi:
        step = 1 << max(0, lo.bit_length()-6)
        end = min(hi, lo | (step-1))
        yield lo, end
        lo = end+1


def direct(row, ladders):
    n, b, g = (int(row[k]) for k in ("n", "b", "grow_bits"))
    steps = {int(z["gap_bits"]): z for z in ladders if int(z["n"]) == n}
    assert sum(int(z["step_class"])*int(z["calls"]) for z in steps.values()) == int(row["young_class"])
    # One sigma_i occurs in every attempt at levels >=i+1. Count its calls
    # by descending bins with separate thresholds for amplification changes.
    k = 1
    while qft_base._boundary(k) < n:
        k += 1
    later = old_check = delta = 0
    for lo, hi in reversed(tuple(groups(2, n-1))):
        count = 0
        end = hi
        while end >= lo:
            while end+1 <= qft_base._boundary(k-1):
                k -= 1
            waves = 2*k+1
            start = max(lo, qft_base._boundary(k-1))
            length = end-start+1
            count += length*later+waves*length*(length+1)//2
            later += waves*length
            end = start-1
        z = steps[max(4, hi.bit_length())]
        old = int(z["angle_class"])
        low = int(z["table_bits"])
        # Keep the old series as a fallback. Its small-r lookup and
        # inverse have exactly the price of the standalone low-bit read.
        full = steps[low]
        assert int(full["table_bits"]) == low
        new_table = min(int(full["angle_class"]), read_price((1 << low)-1, b))
        mixed = old-int(full["angle_class"])+new_table
        delta += count*(old-min(mixed, read_price(hi, b)))
        old_check += count*old
    assert old_check == sum(int(z["angle_class"])*int(z["calls"]) for z in steps.values())
    grow_delta, work = growth(n, g)
    shape_delta = qft_interface.costs(n)[0]-qft_corner_shift.cost(n)
    native = int(row["toffoli_class"])
    old = int(row["with_one_line"])+sum(qft_interface.costs(n))
    assert 0 <= delta <= old_check and 0 <= grow_delta <= int(row["growth_class"])
    return dict(n=n, prior_native=native, native=native-delta-grow_delta,
                prior_rows=old, read_saved=delta, corners_saved=shape_delta,
                retained_saved=grow_delta, growth_tape=work,
                rows=old-delta-shape_delta-grow_delta)


@lru_cache(maxsize=1024)
def child_savings(n, bits):
    if n < 2:
        return 0, 0
    part = hybrid_induction.induction_parts(n, bits)
    delta = 0
    later = 0
    for lo, hi, _, waves in reversed(qft_grid.level_blocks(n)):
        bound = min(n-1, (1 << (hi-1).bit_length())-1)
        old = hybrid.split(bound, part.bits)[0]
        for start, end in reversed(tuple(groups(lo-1, hi-1))):
            length = end-start+1
            count = length*later+waves*length*(length+1)//2
            delta += count*max(0, old-read_price(end, part.bits))
            later += length*waves
    saved = growth(n, part.grow_bits)[0]
    shapes = max(0, qft_interface.costs(n)[0]-qft_corner_shift.cost(n))
    assert 0 <= delta <= part.young and saved <= part.growth and shapes <= part.control
    return delta+saved+shapes, saved


def descendants(layout):
    root = hybrid.build(layout)
    prior = delta = retained = 0
    for node, copies, _ in hybrid.tree(layout)[:-1]:
        call = hybrid.HybridCall(layout, node.call, root.unit)
        assert node.terminal
        for _, gate, reps in call.local():
            count = copies*reps
            old = hybrid.fast(gate)
            prior += count*old
            if isinstance(gate, hybrid.Induction):
                saved, tape = child_savings(gate.b, gate.bits)
                delta += count*saved
                retained += count*tape
            elif isinstance(gate, hybrid.AxialRead):
                delta += count*max(0, old-read_price(gate.bound, gate.bits))
    return prior, delta, retained


def star_savings(n, k, d, b):
    """Preserve the signed log precision, shifts, and all arithmetic."""
    layout, frac = gap_logs._layout(n, k, d, b)
    w = frac+layout.e
    keys, counts = wide_star.histogram(n, k)
    delta = 0
    for key, count in zip(keys, counts, strict=True):
        bound = int(key)
        old = lean_star.choice(bound, w, layout.e)[0]
        direct = price(bound, w)
        odd = price((bound-1)//2, w)
        a = bound.bit_length()
        new = min(old, direct.toffoli, odd.toffoli+a*(1+a.bit_length())+layout.e if odd else old)
        delta += int(count)*(old-new)
    return delta


def grid(row):
    n, old = int(row["n"]), int(row["total"])
    outer = unpack(row)
    _, c = outer.old.layout
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    prior, rest_delta, retained = descendants(hybrid.Layout(n, outer.m, tight=True))
    assert prior == int(row["non_grid"])
    ticks = sum(x.ticks for x in outer.sweeps)
    assert ticks*wide_star.star_cost(outer.n, k, d, b) == int(row["star"])
    star_delta = ticks*star_savings(outer.n, k, d, b)
    return dict(n=n, m=outer.m, prior_grid=old, star_saved=star_delta,
                descendants_saved=rest_delta, grid_retained_saved=retained,
                grid=old-star_delta-rest_delta)


def run(output):
    if version("snqft-resources") != "1.0.0" or version("qualtran") != "0.7.0":
        raise RuntimeError("use the locked RRZ environment")
    base = read(qft_base.DATA/"base.csv")
    rows = read(qft_base.DATA/"interface.csv")
    with (qft_base.DATA/"verified_ladders.csv").open() as handle:
        ladders = list(csv.DictReader(handle))
    grids = read(DATA/"qft_wide"/"gates.csv")
    with (DATA/"qft_hybrid"/"comparison.csv").open() as handle:
        known_caps = {int(z["n"]): int(z["total_class"]) for z in csv.DictReader(handle)
                      if z["family"] == "base"}
    out = []
    for n in qft_base.SIZES:
        item = direct(base[n], ladders)
        assert item["prior_rows"] == int(rows[n]["total_class"])
        # Compare to the separate induction schedule used inside the grid,
        # as a stand-alone transform with the one-line adapter included.
        layout = hybrid.Layout(n, PROOF_M, repeat=True)
        cap = hybrid.price(layout)["total_class"]
        assert cap == known_caps.get(n, cap)
        leaf, = [g for _, g, _ in hybrid.build(layout).local() if isinstance(g, hybrid.Induction)]
        saved, retained = child_savings(n, leaf.bits)
        item.update(prior_cap=cap, cap=cap-saved, cap_retained_saved=retained)
        item.update(grid(grids[n]))
        best = min(item["prior_rows"], item["prior_cap"], item["prior_grid"])
        new = min(item["rows"], item["cap"], item["grid"])
        compact = min(item["rows"]+item["retained_saved"], item["cap"]+retained,
                      item["grid"]+item["grid_retained_saved"])
        item.update(prior_best=best, without_retention=compact, best=new, reduction=1-new/best)
        out.append(item)
        print(n, best, new, item["reduction"], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save(output/"comparison.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA/"qft_phase")
    run(parser.parse_args().output)
