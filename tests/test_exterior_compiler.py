"""Integration tests for finite exterior gates, failed outputs included."""

from collections import Counter
from fractions import Fraction
from math import pi, sin
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exterior_compiler import compile_exterior, compile_for_error, _scale  # noqa: E402
from exterior_execution import audit, input_index, literal, _tables  # noqa: E402
from exterior_trace import simulate  # noqa: E402
from reversible_gate_ir import basis_index  # noqa: E402


def test_finite_gate_stream_and_adjoint_tallies():
    p = compile_exterior(1, 1, bits=1, mass_bits=2)
    f = p.lower()
    with pytest.raises(ValueError, match="mass bits"):
        f.error_budget()
    assert f.gate_counts.keys() <= {"x", "h", "z", "s", "sdg", "cx", "t", "tdg"}
    assert Counter(g.op for g in f.iter_gates()) == f.gate_counts
    assert sum(f.report()["by_block"].values()) == f.gate_counts.total()
    assert sum(1 for _ in f.iter_gates(adjoint=True)) == f.gate_counts.total()
    assert f.ir_count == sum(len(p.blocks[n.lstrip("-")]) for n in p.schedule)


def test_whole_walk_on_active_count_and_degree_superposition():
    p = compile_exterior(2, 2, star=True, bits=4)
    f = p.lower()
    cases = [((0, 3), (1,), 0), ((2,), (), 3)]
    # Include the vacuous branch with an empty active count.
    inputs, expected = [0], [0]
    for x, y, pad in cases:
        inputs.extend(input_index(p, x, y, lab, pad=pad) for lab in [()]+[(i,) for i in y+(4,)])
        expected.extend(input_index(p, x, y, lab, pad=pad) for lab in [()]+[(i,) for i in x])
    columns = literal(f, inputs)
    assert columns[0] == {0: 1} and columns[1] == {inputs[1]: 1}
    # This projection reads only terms with every other physical bit
    # restored. Compare to the separate invariant-span contraction.
    clean = np.array([[col.get(j, 0) for col in columns] for j in expected])
    want = np.eye(len(columns), dtype=complex)
    for start, (x, y, pad) in zip((2, 5), cases):
        _, result = audit(f, x, y, pad=pad)
        want[start:start+len(x), start:start+len(x)] = result[1]
    np.testing.assert_allclose(clean, want, rtol=0, atol=5e-11)
    coef = np.array([1, 1j, 2-1j, -.5, -.3j, .7])
    coef /= np.linalg.norm(coef)
    joint = Counter()
    for z, col in zip(coef, columns):
        for label, amp in col.items():
            joint[label] += z*amp
    assert sum(abs(a)**2 for a in joint.values()) == pytest.approx(1, abs=1e-10)
    assert np.linalg.norm(clean @ coef) < .9999  # Postselection would hide this.
    np.testing.assert_allclose([joint[j] for j in expected], want @ coef, atol=5e-11)


def test_physical_adjoint_includes_the_right_relative_sign():
    p = compile_exterior(1, 1, bits=6)
    f = p.lower()
    x, y = (1,), (0,)
    source = input_index(p, x, y, y)
    dest = input_index(p, x, y, x)
    a, = literal(f, [source])
    b, = literal(f, [dest], adjoint=True)
    assert a[dest].real > .99
    assert abs(a[dest]-b[source].conjugate()) < 1e-10
    stats, _ = audit(f, x, y)
    assert sum(abs(z)**2 for i, z in a.items() if i != dest) == pytest.approx(
        stats["degrees"][1]["leakage"]**2, abs=1e-10)


def test_sector_product_and_two_independent_reflections_with_batched_lookups():
    p = compile_exterior(2, 2, star=True, bits=6, lookup="network", mass_method="multipole")
    f = p.lower()
    r = p.regs
    data = _tables(p, (0, 3), (1,), 0)
    first, second = r.slots
    for left in (False, True):
        name = "left" if left else "right"
        a, b = (first.x, second.x) if left else (first.y, second.y)
        labels = [0, 3] if left else [1, 4]
        base = data | basis_index([(r.degree, 2)])
        ik = base | basis_index([(a, labels[0]), (b, labels[1])])
        full, = simulate(p.ir(name), p.core_width, [ik], f.rotation_matrices)
        one = data | basis_index([(r.degree, 1)])
        singles = simulate(p.ir(name), p.core_width, [one | basis_index([(a, j)]) for j in labels],
                           f.rotation_matrices)
        # Physical particle blocks are contiguous and have the same layout.
        shift = second.x[0].index-first.x[0].index
        product = {base | (i ^ one) | ((j ^ one) << shift): u*v
                   for i, u in singles[0].items() for j, v in singles[1].items()}
        assert product.keys() == full.keys()
        assert max(abs(v-product[i]) for i, v in full.items()) < 1e-12
        # The phase for two failures is the product of two local phases.
        choices = [ik | (s << first.reject.index) | (t << second.reject.index)
                   for s in (0, 1) for t in (0, 1)]
        signs = simulate(p.ir("reflect_"+name[0]), p.core_width, choices)
        assert [col[j] for col, j in zip(signs, choices)] == [1, -1, -1, 1]
    stats, clean = audit(f, (0, 3), (1,))
    assert stats["invalid_coupling"] < 1e-12
    assert abs(clean[2][0, 0]+1) < .02
    assert f.report()["by_block"]["mass"] > 10**8


@pytest.mark.parametrize("star", [False, True])
def test_degree_three_rounding_and_cleanup_improve_with_precision(star):
    x, y = (1, 4, 7), ((2, 5) if star else (0, 3, 6))
    errors = []
    for b in (6, 12):
        p = compile_exterior(3, 3, star=star, bits=b)
        f = p.lower()
        stats, clean = audit(f, x, y)
        assert p.wedge.rounded_rotations > 0
        assert stats["invalid_coupling"] < 1e-12
        assert set(clean) == {0, 1, 2, 3}
        assert stats["degrees"][0]["error"] < 1e-7
        errors.append(max(u["error"] for u in stats["degrees"].values()))
        budget = f.error_budget()
        assert budget["synthesis"] < 1e-4
        assert errors[-1] <= budget["total"]
    assert errors[1] < .01 and errors[1] < errors[0]/10


def test_requested_precision_and_backend_restrictions():
    f = compile_for_error(1, 1, Fraction(1, 1000))
    assert f.error_budget()["total"] <= Fraction(1, 1000)
    stats, _ = audit(f, (1,), (0,))
    assert stats["degrees"][1]["error"] < 1e-3
    for opts in (dict(lookup="scan"), dict(mass_method="direct")):
        with pytest.raises(ValueError, match="quadratic"):
            compile_exterior(5, 4, **opts)
    with pytest.raises(ValueError, match="48-bit"):
        compile_for_error(2, 2, 1e-30)
    for j in (2, 4, 8, 16, 64, 128):
        for bits in (1, 5, 12, 23, 36):
            scale = _scale(j, 4*j, bits+6)/(1 << (bits+6))
            assert abs(scale-(j*sin(pi/(16*j+2)))**2) < 2**(-bits-6)


def test_replay_checks_the_stored_gate_dictionary_and_budget():
    import json
    from exterior_execution import replay
    source = Path(__file__).resolve().parents[1] / "data" / "exterior_compile_audit.json"
    run = json.loads(source.read_text())["runs"][0]
    f = replay(run)
    assert f.report()["elementary"] == run["resources"]["elementary"]
    assert f.error_budget()["synthesis"] <= run["uniform_upper"]["synthesis"]
    run["positive_half_words"].popitem()
    with pytest.raises(ValueError, match="dictionary"):
        replay(run)


def test_incorrect_backend_angle_or_inverse_rejected():
    from finite_gate_lowering import GridSynthesizer
    from dataclasses import replace

    p = compile_exterior(1, 1, bits=3)
    backend = GridSynthesizer()
    backend.records[pi/2] = backend.synthesize(0.)
    with pytest.raises(ValueError, match="wrong target"):
        p.lower(synthesizer=backend)
    backend = GridSynthesizer()
    a = backend.synthesize(pi/2)
    backend.records[-pi/2] = replace(a, angle=-pi/2)
    with pytest.raises(ValueError, match="adjoint"):
        p.lower(synthesizer=backend)


@pytest.mark.parametrize("d", range(1, 7))
def test_descriptor_coverage_sign_and_keys_from_the_boolean_circuit(d):
    from exterior_compiler import Particle, _context, _descriptors
    from reversible_gate_ir import BooleanBuilder, Circuit

    desc = _descriptors(d, True)
    size = 1 << d
    term_bits = (len(desc)-1).bit_length()

    def pairs(left):
        c = Circuit()
        p = Particle(c.allocate(d+1), c.allocate(d+1), c.allocate(term_bits), *c.allocate(3))
        src = p.x if left else p.y
        b = BooleanBuilder(c)
        u = _context(b, p, desc, left, 1)
        result = {}
        cases = [(q, tag) for tag in range(1 << term_bits) for q in range(2*size)]
        # Evaluate all columns in packed bits, without expanding the Boolean tape
        # to one sparse integer per temporary trajectory.
        packed = [0]*c.qubit_count
        for i, (q, tag) in enumerate(cases):
            for wires, value in ((src, q), (p.term, tag)):
                for j, w in enumerate(wires):
                    packed[w.index] |= ((value >> j) & 1) << i
        for g in c.gates:
            mask = (1 << len(cases))-1
            for control in g.wires[:-1]:
                mask &= packed[control]
            packed[g.wires[-1]] ^= mask
        for i, (q, tag) in enumerate(cases):
            def value(word):
                return sum((v if isinstance(v, int) else (packed[v.index] >> i) & 1) << j
                           for j, v in enumerate(word))
            if not value([u.valid]):
                continue
            assert tag < len(desc)
            lower, free = value(u.prefix), value(u.free)
            assert free & (free+1) == 0 and lower & free == 0
            src_key, partner_key = value(u.source_key), value(u.partner_key)
            for target in range(lower, lower+free+1):
                x, y = (q, target) if left else (target, q)
                assert (x, y) not in result
                assert value([u.negative]) == int(y != size and x < y)
                keys = (src_key, partner_key) if left else (partner_key, src_key)
                result[x, y] = tag, keys
        return result

    seen = pairs(True)
    assert seen == pairs(False)
    assert set(seen) == {(x, y) for x in range(size) for y in range(size+1) if x != y}
