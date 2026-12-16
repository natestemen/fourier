"""Independent exact-law checks for the dyadic signed skew proposals."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import prod, sqrt

import numpy as np
import pytest


def _weight(u, q):
    """First weight with a possible zero predecessor factor omitted."""
    return prod((F(abs(hi+1-q), max(1, abs(lo-q))) for lo, hi in u.values()), start=F(1))


def _remaining(d, prefix):
    result = dict(d)
    for x in prefix:
        key, = [key for key, (lo, hi) in result.items() if lo == x]
        lo, hi = result[key]
        if lo == hi:
            del result[key]
        else:
            result[key] = lo+1, hi
    return result


def _residue(p, z):
    return prod((F(p-v+1, p-v) for v in z if v != p), start=F(1))


@dataclass
class Snapshot:
    start: int
    size: int
    threshold: F
    kept: set
    baseline: dict
    recent: dict


class Calendar:
    def __init__(self, chains, capacity):
        self.data = dict(enumerate(chains))
        self.k = sum(r-l+1 for l, r in chains)
        self.T = 1 << ((capacity.bit_length()-1)//2)
        self.t = min(self.T, max(1, self.k//2))
        self.L = max(1, (chains[-1][1]-chains[0][0]).bit_length())
        self.depth = self.T.bit_length()
        self.capacity = capacity
        assert len(chains) <= capacity and self.T**2 <= capacity < 4*self.T**2

    def ancestors(self, prefix):
        """Use each ancestor's own opening prefix, including for its classification."""
        j = len(prefix)
        inherited = set(self.data)
        for level in range(self.depth):
            s = self.T >> level
            a = j//s*s
            cutoff = F(self.k, 64*self.L*self.depth*self.T*s) if s > 1 else F(0)
            snapshot = _remaining(self.data, prefix[:a])
            assert len(inherited) <= min(self.capacity, 1024*self.L*self.depth*self.T*s)
            kept, passed, baseline = set(), set(), {}
            for i in inherited.intersection(snapshot):
                q = snapshot[i][0]
                # Calendar update from original chain data and all previous draws.
                refreshed = _weight(self.data, q)*prod(
                    F(p-q, p-q+1) for p in prefix[:a] if p != q-1)
                assert refreshed == _weight(snapshot, q)
                if s > 1 and 4*refreshed >= cutoff:
                    passed.add(i)
                else:
                    kept.add(i)
                    baseline[q] = refreshed
            recent = {p: _residue(p, prefix[a:]) for p in prefix[a:]}
            assert sum(recent.values()) == j-a
            yield Snapshot(a, s, cutoff, kept, baseline, recent)
            inherited = passed

    def distribution(self, prefix):
        d = _remaining(self.data, prefix)
        slots = list(self.ancestors(prefix))
        j = len(prefix)
        owner = {i: sum(i in h.kept for h in slots) for i in d}
        assert set(owner.values()) == {1}
        w = sum(sum(h.baseline.values())+2*h.threshold*(j-h.start)*self.L for h in slots)
        assert 0 <= w-(self.k-j) <= F(self.k, 16*self.T)
        result = {}
        for i, (q, _) in d.items():
            actual = _weight(d, q)
            sources = []
            for h in slots:
                offsets = [2*h.threshold*b/(1 << ((q-p).bit_length()-1))
                           if 0 < q-p < 1 << self.L else F(0)
                           for p, b in h.recent.items()]
                block = [h.baseline.get(q, F(0)), *offsets]
                assert sum(block) >= (actual if i in h.kept else 0)
                sources.extend(block)
            result[q] = actual/(self.k-j), sum(sources)/w, sources
        assert sum(p for p, _, _ in result.values()) == 1
        assert sum(q for _, q, _ in result.values()) <= 1
        return result


def _clear_tags(sources):
    """Invert the normalized conditional source vector including repeated parents."""
    a = np.sqrt([float(s/sum(sources)) for s in sources])
    target = np.zeros_like(a)
    target[0] = 1
    delta = target-a
    if np.linalg.norm(delta) > 1e-12:
        u = delta/np.linalg.norm(delta)
        a -= 2*np.dot(u, a)*u
    np.testing.assert_allclose(a, target, rtol=0, atol=1e-12)
    return a[0]


def test_full_calendar_success_over_every_legal_word():
    # With this public cap all three levels have nonempty baselines.
    c = Calendar([(0, 1023), (1025, 1025), (1030, 1031), (1042, 1043)], 16)
    root, left, leaf = list(c.ancestors(()))
    assert c.t == 4 and root.kept == {1} and left.kept == {2} and leaf.kept == {0, 3}
    reached = []

    def visit(prefix, p, proposal, erased):
        if len(prefix) == c.t:
            # e^(1/8) < 8/7. The good amplitude uses no renormalization.
            assert p <= F(8, 7)*proposal
            good = erased*sqrt(float(proposal))*sqrt(float(p/(4*proposal)))
            reached.append((p, proposal, good))
            return
        for q, (x, y, sources) in c.distribution(prefix).items():
            visit(prefix+(q,), p*x, proposal*y, erased*_clear_tags(sources))

    visit((), F(1), F(1), 1.)
    assert sum(p for p, _, _ in reached) == 1
    assert sum(q for _, q, _ in reached) < 1  # Includes an illegal-proposal sector.
    good = np.array([z for _, _, z in reached])
    assert np.dot(good, good) == pytest.approx(.25, abs=1e-13)
    launch = np.append(good, sqrt(1-np.dot(good, good)))
    reflected = launch.copy()
    reflected[:-1] *= -1
    result = 2*np.dot(reflected, launch)*launch-reflected
    target = np.append([sqrt(float(p)) for p, _, _ in reached], 0.)
    np.testing.assert_allclose(result, target, rtol=0, atol=2e-13)


def test_sibling_refresh_and_no_stale_ancestor_overwrite():
    c = Calendar([(0, 1023), (1025, 1025), (1030, 1031), (1042, 1043)], 16)
    prefix = (1030, 0)
    first = list(c.ancestors(()))
    root, right, _ = list(c.ancestors(prefix))
    assert root.baseline == first[0].baseline
    assert 1030 in first[1].baseline and 1030 not in right.baseline
    assert right.baseline[1031] == _weight(_remaining(c.data, prefix), 1031)
    assert right.baseline[1031] != _weight(c.data, 1031)
    c.distribution(prefix)
    # This time the stale label is in the root, with no legal occurrence.
    prefix = (1025, 0)
    assert 1025 in next(c.ancestors(prefix)).baseline
    assert 1025 not in c.distribution(prefix)


def test_same_parent_at_multiple_levels_and_all_four_scales_live():
    c = Calendar([(0, 2047), (2049, 2049), (2055, 2055), (2060, 2061), (2084, 2084)], 64)
    assert [h.kept for h in c.ancestors(())] == [{1}, {2}, {3}, {0, 4}]
    prefix = (0,)
    first = c.distribution(prefix)
    assert sum(z > 0 for z in first[2049][2]) == 4  # Baseline plus three copies of parent 0.
    # The last occupied pole in a string owns the residue, earlier ones cancel.
    assert list(next(c.ancestors((0, 1, 2))).recent.values()) == [0, 0, 3]
    for j in range(c.t):
        c.distribution(tuple(range(j)))


@pytest.mark.parametrize("k", range(1, 18))
def test_truncated_calendar_and_bypass_slots(k):
    c = Calendar([(i*2, i*2) for i in range(k)], 64)
    assert c.t == min(8, max(1, k//2))
    for j in range(c.t):
        prefix = tuple(2*i for i in range(j))
        assert all(h.start <= j < h.start+h.size and h.start < c.t for h in c.ancestors(prefix))
        c.distribution(prefix)
