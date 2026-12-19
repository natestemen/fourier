"""Check the finite one-grid wiring ceilings and actual rank-action controls."""

from itertools import permutations, product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from extraction_cost import action_cost, extraction_cost, supported_action  # noqa: E402
from finite_gate_lowering import lower_circuit  # noqa: E402
from reversible_gate_ir import Circuit, basis_index  # noqa: E402
from slab_crossover import ranked_caps  # noqa: E402


def _planes(indices, width):
    data = [0] * width
    for j, index in enumerate(indices):
        while index:
            bit = (index & -index).bit_length()-1
            data[bit] |= 1 << j
            index ^= 1 << bit
    return data


def _check(circuit, inputs, outputs):
    """Execute the entire X, CX, CCX tape on all test cases by bit planes."""
    data = _planes(inputs, circuit.qubit_count)
    for gate in circuit.gates:
        assert gate.op in ("x", "cx", "ccx")
        on = (1 << len(inputs))-1
        for control in gate.wires[:-1]:
            on &= data[control]
        data[gate.wires[-1]] ^= on
    assert data == _planes(outputs, circuit.qubit_count)


@pytest.mark.parametrize("capacity", range(1, 6))
def test_rank_action_wiring_exhaustive_over_subsets_permutations_and_sizes(capacity):
    c = Circuit()
    s = capacity.bit_length()+2

    def words(width):
        return tuple(c.allocate(width) for _ in range(capacity))

    size, permutation, partners = c.allocate(s), words(s), words(s)
    boxes = words(2*s)
    witness, packed = words(s), words(2*s)

    def record_controls(circuit, perm, coords):
        # Record only in this test. Leave the packed boxes unchanged to
        # isolate the physical scatter from the subsequent Young action.
        for src, dst in zip(perm + coords, witness + packed, strict=True):
            for x, y in zip(src, dst, strict=True):
                circuit.cx(x, y)

    supported_action(c, size, permutation, partners, boxes, record_controls)
    assert lower_circuit(c).elementary_gate_count < 3000*s*capacity**2
    inputs, outputs = [], []
    for a in range(capacity+1):
        for image in permutations(range(a)):
            g = image + tuple(range(a, capacity))
            for mask in product((False, True), repeat=a):
                old = [i for i, active in enumerate(mask) if active]
                new = sorted(g[i] for i in old)
                ranks = [new.index(g[i])+1 for i in old]
                ranks.extend(range(len(old)+1, capacity+1))
                old_partner, new_partner = [0]*capacity, [0]*capacity
                old_boxes, new_boxes = [0]*capacity, [0]*capacity
                for i in range(a):
                    if mask[i]:
                        old_boxes[i] = ((i+1) << s) + i+1
                    else:
                        old_partner[i] = new_partner[g[i]] = i+1
                for i, j in zip(old, new, strict=True):
                    new_boxes[j] = old_boxes[i]
                gathered = [old_boxes[i] for i in old] + [0]*(capacity-len(old))
                common = basis_index([(size, a)] + list(zip(permutation, [i+1 for i in g])))
                inputs.append(common | basis_index(zip(partners + boxes, old_partner + old_boxes)))
                outputs.append(common | basis_index(zip(partners + boxes + witness + packed,
                                                       new_partner + new_boxes + ranks + gathered)))
    _check(c, inputs, outputs)
    _check(c.inverse(), outputs, inputs)


def test_factorial_digits_do_not_act_on_fixed_tail_or_blank_box_padding():
    for v in range(1, 8):
        for a in range(v+1):
            for prefix in permutations(range(1, a+1)):
                g = prefix + tuple(range(a+1, v+1))
                current = list(range(1, v+1))
                for i, image in enumerate(g, 1):
                    digit = 1 + sum(y < image for y in g[:i-1])
                    for j in range(i-1, digit-1, -1):
                        assert j < a
                        current = [j+1 if x == j else j if x == j+1 else x for x in current]
                assert tuple(current) == g


@pytest.mark.parametrize("n,m", [(2, 2), (13, 7), (1000, 11), (1000000, 25)])
def test_extraction_multiplicities_cover_both_axes_and_public_empty_calls(n, m):
    w = (n+m-1)//m
    result = extraction_cost(n, m)
    assert result.unsorts == 2*action_cost(n, n)
    assert result.chunk == 8*m*action_cost(n, w)
    assert result.band == 4*m*sum(action_cost(n, v) for v in ranked_caps(w))
    assert result.grouping > 2*action_cost(n, n)
    assert result.total == sum(vars(result).values())
    assert extraction_cost(n, m, s=n.bit_length()+3).total > result.total


def test_invalid_capacities_are_rejected():
    with pytest.raises(ValueError):
        extraction_cost(1, 1)
    with pytest.raises(ValueError):
        extraction_cost(100, 2, s=8)
    with pytest.raises(ValueError):
        action_cost(3, 4)
