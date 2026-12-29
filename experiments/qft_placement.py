"""Signed placement to insertion digits, including fixed-point padding."""
from .reversible_gate_ir import BooleanBuilder


def _less(circuit, left, right, flag):
    b = BooleanBuilder(circuit)
    borrow = 0
    for x, y in zip(left, right, strict=True):
        # Majority of ~x, y, borrow, from least to most significant.
        a = b.bxor(b.bnot(x), borrow)
        d = b.bxor(y, borrow)
        borrow = b.bxor(borrow, b.band(a, d))
    b.copy_then_uncompute((borrow,), (flag,))


def _decrement(circuit, x, flag):
    carries = (flag,) + circuit.allocate(len(x)-1)
    for i, bit in enumerate(x[:-1]):
        circuit.x(bit)
        circuit.ccx(carries[i], bit, carries[i+1])
        circuit.x(bit)
    for i in reversed(range(len(x))):
        circuit.cx(carries[i], x[i])
        if i:
            # On borrow, the next lower bit has not changed yet.
            circuit.x(x[i-1])
            circuit.ccx(carries[i-1], x[i-1], carries[i])
            circuit.x(x[i-1])
    circuit.release(carries[1:])


def _tail(circuit, words, size):
    for i, word in enumerate(words, 1):
        b = BooleanBuilder(circuit)
        fixed = b.ult(size, b.const(i, len(size)))
        for j, target in enumerate(word):
            if (i >> j) & 1:
                circuit.xor_into(fixed, target)
        b.uncompute()


def emit(circuit, words, size, negative):
    """In-place, one-based compact positions and blank tail. Sign is public."""
    s = len(size)
    if len(words) >= 1 << s or any(len(x) != s for x in words):
        raise ValueError("incompatible capacity or register width")
    _tail(circuit, words, size)
    flag, = circuit.allocate(1)
    for j in reversed(range(1, len(words))):
        for x in words[:j]:
            y = words[j]
            _less(circuit, y, x, flag)
            if negative:
                circuit.z(flag)
            _decrement(circuit, x, flag)
            circuit.x(flag)
            _less(circuit, x, y, flag)
    circuit.release((flag,))
    _tail(circuit, words, size)


def budget(s, squares):
    """Eight calls per run cover both boundaries and compute/copy/reverse."""
    # Two comparisons at <=2s CCXs each and 2(s-1) for a decrement
    # per pair. Two padded tails at <=6s per word each.
    return 8*(3+12)*s*squares
