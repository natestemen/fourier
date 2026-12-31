"""Linear coherent edits of sorted corner banks in finite induction.

Uses the same two-bank interface as qft_interface.update. XY are sorted
valid prefixes. Each invalid record consists entirely of zeros.
"""
from math import isqrt

from .reversible_gate_ir import BooleanBuilder


def _edit(b, bank, z, enable, insert):
    # First record at or beyond z takes the new value on insert. All
    # subsequent records shift one place. Deletion assumes z is present.
    zero = (0,)*(len(z)+1)
    records = [(live, *word) for live, word in bank]
    records.append(zero)
    shifted = []
    previous = 0
    for i, (live, word) in enumerate(bank):
        before = b.band(live, b.ult(word, z))
        move = b.band(enable, b.bnot(before))
        candidate = b.mux(previous, records[i-1], (1, *z)) if insert else records[i+1]
        value = b.mux(move, candidate, records[i])
        shifted.append((value[0], value[1:]))
        previous = move
    return shifted


def _write(circuit, x, y, box, enable, new_x, new_y):
    b = BooleanBuilder(circuit)
    one = b.const(1, len(box))
    x = _edit(b, x, box, enable, False)
    for z in (b.sub(box, one), b.add(box, one)):
        found = b.any_bits(b.band(live, b.eq(word, z)) for live, word in y)
        y = _edit(b, y, z, b.band(enable, found), False)
        x = _edit(b, x, z, b.band(enable, b.bnot(found)), True)
    y = _edit(b, y, box, enable, True)
    for (flag, word), (out, value) in zip(x+y, list(new_x)+list(new_y), strict=True):
        circuit.xor_into(flag, out)
        for bit, target in zip(word, value, strict=True):
            circuit.xor_into(bit, target)
    b.uncompute()


def update(circuit, x, y, box, enable, new_x, new_y):
    """Add a box into empty banks, then clear the source by duality."""
    _write(circuit, x, y, box, enable, new_x, new_y)
    _write(circuit, new_y, new_x, box, enable, y, x)


def cost(n):
    """Class allowance for n steps and their reversal, using exact CCXs."""
    w, k = (2*n).bit_length(), (isqrt(8*n+1)+1)//2
    # Six edits (comparison, two tests, <=2 muxes), two membership
    # scans, both neighbors and the four enables. Charge physical undo.
    return 8*n*(6*k*(5*w+4)+2*k*(w+1)+6*w+4)
