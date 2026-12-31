"""Direct finite Young QFT with shorter Grow tapes. Run in the RRZ environment.

Each growth step uses unchanged RRZ Boolean programs. On a private tape,
undo the affine gates after copying each result, skipping the ANDs. Keep
these AND target wires. Later restore the affine gates, skipping the ANDs,
then undo everything in reverse order. A single pool of affine wires
suffices, even when keeping all the ANDs. With separate wires for Boolean
nodes the two affine passes invert exactly for any given AND values.
Alternatively compute each AND's two affine control forms on two scratch
wires and clear those by CNOTs. That alternative can be Clifford-heavy.

For the checkpointed version divide each weight chain of S-1 steps into
q-step blocks. In each block run the programs once, copy the last result
and clear the private block tape by measurement. Keep all block-end words,
using the last to write the validity-masked weight. Reverse after all uses
replaying each block with its starting checkpoint. That charges two step
computations per link, where the original schedule paid four. Keep sums
and angle oracles on their original schedule. A block's private work is
reusable across the S chains and the forward and reverse directions.

Counts below include all the baseline controls and interfaces. Wires refer
only to the additional growth workspace. In both options allow the peak
affine pool for one program and a word per program result. Keep the old
workspace for all other operations. No new full-transform peak is claimed.
"""
import argparse
from importlib.metadata import version
from pathlib import Path

from snqft.grow import GrowWidths, grow_slots, oracles
from snqft.reversible import compile_program

from .. import qft_base, qft_base_qualtran, qft_grid
from .benchmark import DATA, save
from .phase_benchmark import direct
from .wide_reference import read


def tapes(n, g):
    widths = GrowWidths.of(n, g, (2*n).bit_length())
    s = grow_slots(n)
    copies = (s*(s-1), s-2, s)
    programs = [compile_program(p.kind, p.w, p.b, keep=False) for p in oracles(widths)]
    affine = [p.next-p.nin-p.counts["and"] for p in programs]
    kept = [p.counts["and"]+len(p.output) for p in programs]
    compressed = max(affine)+sum(k*m for k, m in zip(kept, copies, strict=True))

    def block(q):
        checkpoints = s*((s-2)//q+1)
        return checkpoints*widths.word+q*kept[0]+affine[0]

    q = min(range(1, s), key=block)
    steps = sum((b-a+1)*k*(k-1) for a, b, k, _ in qft_grid.level_blocks(n))
    saved = 2*steps*programs[0].counts["and"]
    return q, block(q), saved, compressed


def estimate(n):
    base, ladders = qft_base_qualtran.estimate(n, qft_base.EPSILON, check=n <= 50)
    costs = direct(base, ladders)
    q, wires, saved, compressed = tapes(n, base["grow_bits"])
    old_work = costs["rows"]+costs["retained_saved"]
    result = dict(n=n, rrz_native=base["rrz_class"], prior_rows=costs["prior_rows"],
                  original_grow=old_work, blocked=old_work-saved, retained=costs["rows"],
                  block_size=q, block_wires=wires, compressed_wires=compressed,
                  full_wires=costs["growth_tape"])
    assert 0 < result["retained"] < result["blocked"] < old_work < result["prior_rows"]
    assert 0 < wires < compressed <= costs["growth_tape"]
    return result


def run(output):
    if version("snqft-resources") != "1.0.0" or version("qualtran") != "0.7.0":
        raise RuntimeError("use the locked RRZ environment")
    archive = read(DATA/"qft_phase"/"comparison.csv")
    rows = []
    for n in (10, 20, 50, 100, 1000, 10_000, 100_000):
        row = estimate(n)
        if n in archive:
            assert row["prior_rows"] == int(archive[n]["prior_rows"])
            assert row["retained"] == int(archive[n]["rows"])
        print(row, flush=True)
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    save(output/"small.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA/"qft_phase")
    run(parser.parse_args().output)
