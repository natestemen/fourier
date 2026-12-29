"""Screen and reprice finite Fourier recursion with direct Young actions.

The objective is the five-term partial CCX metric in compare_qft. See
docs/qft/compiler/recursion-screen.md for scope, error allocation and
the separate Clifford+T construction budget.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from types import SimpleNamespace

from . import compare_qft as benchmark, gap_logs, seed_walk_cost as sw
from .direct_clifford_cost import kickback_counts
from .packed_children import _prices

EPSILON = benchmark.EPSILONS["published"]
MOVES = 16


def allowance(v):
    """Parent column-error units reserved for one Fourier call."""
    return v * (4 * (isqrt(v - 1) + 1) + 1)


def child_epsilon(epsilon, v, child_steps):
    """Allow 7/16 of this value as clean error in a replacement grid."""
    return Fraction(epsilon) * 2 * allowance(v) / (7 * child_steps)


@dataclass(frozen=True)
class Screen:
    n: int
    chunks: int
    block: int
    ticks: int
    star: int
    signed: int
    walks: int

    @property
    def ccx(self):
        return self.star + self.signed + self.walks


@lru_cache(maxsize=2048)
def _schedule(n, m, epsilon):
    # Cells and therefore all precision choices are independent of q and B.
    k = 1 + (isqrt(1 + 8*n) - 1) // 2
    cells = sum(sw.limits(n, m, k, MOVES, side).cells for side in (False, True))
    grid = replace(sw.compare(n, m), cells=cells)
    return grid, sw.precision(grid, epsilon)


@lru_cache(maxsize=2048)
def screen(n, m, epsilon=EPSILON):
    """Minimum star + signed + walk subtotal at this split, ignoring children."""
    grid, c = _schedule(n, m, epsilon)
    k, d, b = c.mode_cap, c.bits, c.angle_bits
    star = gap_logs.plan(n, k, d, b).gates.ccx
    signed, _ = benchmark.signed_tables(grid, c)

    def candidate(q):
        ticks = sum(sw.limits(n, m, q, MOVES, side).pulses for side in (False, True))
        walk = SimpleNamespace(block=q, ticks=1, walk="uniform",
                               particles=sw.uniform_particle.cost(k, d, q, b).total)
        return (star + benchmark.particle_walks(walk, c)) * ticks, q, ticks

    cost, q, ticks = min(candidate(q) for q in range(1, k + 1))
    return Screen(n, m, q, ticks, star * ticks, signed, cost - star * ticks)


def optimistic_screen(n, epsilon=EPSILON):
    """Search *all* splits, granting free actions and all Fourier children."""
    best = screen(n, 2, epsilon)
    _, c = _schedule(n, 2, epsilon)
    # Every retained pair uses two log-word additions and their inverses,
    # at least 16 CCXs per addition. The histogram depends only on n.
    histogram = gap_logs._histogram(n, 2*c.mode_cap - 1)
    minimum = 64 * sum(count for bound, count in histogram.items() if bound >= 2)
    for m in range(3, n + 1):
        # Band r=1 of region two guarantees at least n*m padded cells.
        if minimum * n * m >= best.ccx:
            break
        grid, cfg = _schedule(n, m, epsilon)
        if minimum * grid.cells >= best.ccx:
            continue
        star = gap_logs.plan(n, cfg.mode_cap, cfg.bits, cfg.angle_bits).gates.ccx
        if star * grid.cells < best.ccx:
            best = min(best, screen(n, m, epsilon), key=lambda x: x.ccx)
    return best


@lru_cache(maxsize=8192)
def axial(v, bits):
    """Always select public constants. Only the CNOT count is padded."""
    if v == 1:
        return 0, 0
    tape = gap_logs.lookup(v - 1, bits + 1).gates
    kick, _, ccx = kickback_counts(bits)
    return 2 * tape.ccx + ccx, 2 * tape.total + kick.total


@dataclass(frozen=True)
class Cost:
    ccx: int
    gates: int
    rotation_gates: int


def _direct(v, c, s, kind):
    # Freeze the unrestricted/projected choice of the original CORDIC
    # compiler. Replace its generator rotations, leaving controls intact.
    prices = _prices(v, s, c.child_bits, c.weight_bits, c.child_mass_bits,
                     False, kind == "bands", False)
    original, calls, old_rotations = prices[kind != "ordinary"]
    ccx, gates = axial(v, c.child_bits)
    return Cost(calls * ccx, original - old_rotations + calls * gates, calls * gates)


@dataclass(frozen=True)
class Plan:
    local: Screen
    epsilon: Fraction
    actions: Cost
    leaves: Cost
    nested: Plan | None
    recursive_calls: int

    @property
    def ccx(self):
        children = self.recursive_calls * self.nested.ccx if self.nested else 0
        return self.local.ccx + self.actions.ccx + self.leaves.ccx + children

    @property
    def layout(self):
        here = f"{self.local.chunks}x{self.local.block}"
        return here if not self.nested else f"{here}/{self.nested.layout}"


def _splits(n):
    candidates = (2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 16, 20, 25, 32)
    # Keep the projected calendar search finite even at the largest widths.
    return tuple(m for m in candidates if m <= n and (m >= 8 or n <= 200_000))


def _trial(local, epsilon, nested):
    n, m = local.n, local.chunks
    grid, c = _schedule(n, m, epsilon)
    w, s = grid.width, n.bit_length() + 2
    if nested and (n % m or nested.local.n != w
                   or nested.epsilon > child_epsilon(epsilon, w, c.child_steps)):
        raise ValueError("a nested grid must fit the fixed chunk and clean-error budget")
    action_ccx, action_gates = axial(n, c.angle_bits)
    rotations = action_gates * c.generators
    actions = Cost(c.generators * action_ccx, rotations + c.generators * 5000 * s,
                   rotations)
    # Only equal-width *whole* chunks can recurse. Rank sizes at the
    # staircase cut can depend on coherent shapes and remain direct.
    direct = [(4*m, _direct(v, c, s, "row")) for v in grid.band_caps]
    calls = 0
    for count, kind in ((4*m, "ordinary"), (2*m, "row"), (2*m, "bands")):
        price = _direct(w, c, s, kind)
        if nested and nested.ccx < price.ccx:
            calls += count
        else:
            direct.append((count, price))
    leaves = Cost(*(sum(count * getattr(item, key) for count, item in direct)
                    for key in ("ccx", "gates", "rotation_gates")))
    return Plan(local, epsilon, actions, leaves, nested if calls else None, calls)


@lru_cache(maxsize=1024)
def optimize(n, depth=2, cutoff=20_000, epsilon=EPSILON):
    """Minimize the partial CCX count over a finite family of hybrid trees."""
    if n < 2 or depth < 1 or cutoff < 2:
        raise ValueError("need n and cutoff >= 2, depth >= 1")
    best = None
    for m in _splits(n):
        local = screen(n, m, epsilon)
        if best and local.ccx >= best.ccx:
            continue
        nested = None
        w, tail = divmod(n, m)
        if depth > 1 and w >= cutoff and not tail:
            _, c = _schedule(n, m, epsilon)
            eps = child_epsilon(epsilon, w, c.child_steps)
            nested = optimize(w, depth - 1, cutoff, eps)
        trial = _trial(local, epsilon, nested)
        if best is None or trial.ccx < best.ccx:
            best = trial
    return best


@dataclass(frozen=True)
class Budget:
    clifford_t: int
    selected_gates: int
    table_qubits: int
    unclassified: int


@lru_cache(maxsize=128)
def budget(plan):
    """Reprice the selected tree, including routing, controls and gradients."""
    here = plan.local
    n, m = here.n, here.chunks
    g = sw.estimate(n, m, here.block, MOVES, plan.epsilon, walk="uniform", tables=False)
    assert g.ticks == here.ticks
    total = g.total - g.ordinary - g.known - g.actions + plan.actions.gates + plan.leaves.gates
    selected = (g.tables + g.signed_tables + g.particles + plan.actions.rotation_gates
                + plan.leaves.rotation_gates)
    # The two table circuits and generator rotations have explicit CCX
    # coefficients. In the walk even some fixed-price allowances are
    # unclassified, so reserve its entire residual cost after known CCXs.
    unknown = total - selected + g.particles - 15 * here.walks
    peak = g.mass_bits
    if plan.nested:
        child = budget(plan.nested)
        # The parent's extraction supplies rank digits. Decode them for a
        # one-line child, or encode on the adjoint path.
        v = plan.nested.local.n
        conversion = 500 * (n.bit_length() + 2) * (v * (v - 1) // 2)
        total += plan.recursive_calls * (child.clifford_t + conversion)
        selected += plan.recursive_calls * child.selected_gates
        unknown += plan.recursive_calls * (child.unclassified + conversion)
        peak = max(peak, child.table_qubits)
    assert 15 * plan.ccx <= selected <= total
    assert total - selected <= unknown <= total - 15 * plan.ccx
    return Budget(total, selected, peak, unknown)


def row(n, depth=2, cutoff=20_000):
    optimistic = optimistic_screen(n)
    flat = optimize(n, 1, cutoff)
    plan = optimize(n, depth, cutoff)
    cost = budget(plan)
    rrz = int(benchmark.RRZ[n][0])
    # Separate worst cases on the standard 15-gate, 7T, 6CX CCX convention.
    ccx_ceiling = plan.ccx + cost.unclassified // 15
    return dict(n=n, rrz=rrz, free_children_and_actions_ccx=optimistic.ccx,
                free_over_rrz=optimistic.ccx / rrz,
                flat_layout=flat.layout, flat_ccx=flat.ccx,
                layout=plan.layout, recursive_calls=plan.recursive_calls,
                partial_ccx=plan.ccx, partial_over_rrz=plan.ccx / rrz,
                ccx_budget=ccx_ceiling, ccx_budget_over_rrz=ccx_ceiling / rrz,
                t_budget=7 * plan.ccx + cost.unclassified,
                cx_budget=cost.clifford_t - 9 * plan.ccx,
                clifford_t_budget=cost.clifford_t,
                selected_clifford_t=cost.selected_gates,
                table_qubits_only=cost.table_qubits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", nargs="*", type=int, choices=tuple(benchmark.RRZ))
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--cutoff", type=int, default=20_000)
    args = parser.parse_args()
    writer = None
    for n in args.n or benchmark.RRZ:
        record = row(n, args.depth, args.cutoff)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(record), lineterminator="\n")
            writer.writeheader()
        writer.writerow(record)
        sys.stdout.flush()
