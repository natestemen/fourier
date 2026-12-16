"""Bit-sliced sparse simulation of gate-IR isometries, including all scratch.

One Python integer per physical wire, one bit per live basis trajectory.
All X/CX/CCX gates execute on every column simultaneously. Rotations pair
basis trajectories only when they agree on the input-column label and
*all* physical wires except the target. No amplitude cutoff is used.

Pass matrices=plan.rotation_matrices to apply the 2x2 matrices multiplied
from the actual synthesized finite words in finite_gate_lowering. The
compiler's exact 7-T Toffoli decomposition is simulated by its Boolean
action. This module only accelerates simulation, with no effect on gate
counts or the emitted circuit.
"""

from cmath import exp
from math import cos, pi, sin, sqrt
from operator import index


_PHASE = {"z": -1, "t": exp(1j*pi/4), "tdg": exp(-1j*pi/4), "s": 1j, "sdg": -1j}
_H = (sqrt(.5), sqrt(.5), sqrt(.5), -sqrt(.5))


def _ones(value):
    while value:
        bit = value & -value
        yield bit.bit_length()-1
        value -= bit


def _pair_union(words, target, sources, amps):
    """Repack every live basis trajectory as a pair with its target flip.

    Repeated boolean wire values distinguish the same classes. Refine
    only by distinct packed masks to avoid using huge physical integers
    as hash keys for every active branch at every rotation.
    """
    target_bits = words[target]
    words[target] = 0
    live = [i for i, z in enumerate(amps) if z != 0]
    if not target_bits:
        # Fresh targets are common in a probability/preparation tree.
        groups = [1 << i for i in live]
    else:
        refs = {}
        for i in live:
            refs[sources[i]] = refs.get(sources[i], 0) | (1 << i)
        groups = list(refs.values())
        # A nonempty cell in the final partition contains one or two
        # trajectories. The two members differ only in this target.
        for mask in set(words):
            if mask == 0 or len(groups) == len(live):
                continue
            new = []
            for group in groups:
                on = mask & group
                off = group ^ on
                if on:
                    new.append(on)
                if off:
                    new.append(off)
            groups = new
    width = len(groups)
    reps = []
    low, high = [0j]*width, [0j]*width
    for j, group in enumerate(groups):
        off, on = group & ~target_bits, group & target_bits
        if off:
            low[j] = amps[off.bit_length()-1]
        if on:
            high[j] = amps[on.bit_length()-1]
        reps.append(group.bit_length()-1)
    kinds = {0: 0}
    keep_order = width == len(amps) and all(i == k for i, k in enumerate(reps))
    for mask in set(words):
        if mask:
            v = mask if keep_order else sum(((mask >> old) & 1) << j for j, old in enumerate(reps))
            kinds[mask] = v | (v << width)
    words[:] = [kinds[m] for m in words]
    words[target] = ((1 << width)-1) << width
    return [sources[i] for i in reps]*2, low+high


def simulate(gates, qubits, inputs, matrices=None):
    """Return sparse columns as list[dict[physical_basis_index, complex]].

    Inputs can repeat. Each column begins with unit amplitude, retaining
    its identity through interference. 'gates' may be a one-shot iterator
    of valid Gate objects. If supplied, matrices must cover all rotations.
    """
    qubits = index(qubits)
    inputs = tuple(index(v) for v in inputs)
    if qubits < 0 or any(v < 0 or v.bit_length() > qubits for v in inputs):
        raise ValueError("basis index outside the physical register")
    if not inputs:
        return []
    words = [0]*qubits
    for i, basis in enumerate(inputs):
        for q in _ones(basis):
            words[q] |= 1 << i
    sources = list(range(len(inputs)))
    amplitudes = [1+0j]*len(inputs)
    mask = (1 << len(inputs))-1
    paired = None
    cache = {}
    for gate in gates:
        op, args = gate.op, gate.wires
        if op == "x":
            words[args[0]] ^= mask
        elif op == "cx":
            words[args[1]] ^= words[args[0]]
        elif op == "ccx":
            words[args[2]] ^= words[args[0]] & words[args[1]]
        elif op in _PHASE:
            phase = _PHASE[op]
            for lane in _ones(words[args[0]]):
                amplitudes[lane] *= phase
            continue
        elif op == "phase":
            phase = exp(1j*gate.angle)
            amplitudes = [z*phase for z in amplitudes]
            continue
        elif op in ("h", "ry", "cry"):
            target = args[-1]
            if op == "cry" and not words[args[0]]:
                continue
            if target != paired:
                sources, amplitudes = _pair_union(words, target, sources, amplitudes)
                mask = (1 << len(amplitudes))-1
                paired = target
            width = len(amplitudes)//2
            if op == "h":
                a, b, c, d = _H
            else:
                angle = gate.angle
                if angle not in cache:
                    if matrices is None:
                        x, y = cos(angle/2), sin(angle/2)
                        cache[angle] = x, -y, y, x
                    else:
                        m = matrices[angle]
                        cache[angle] = tuple(complex(m[i][j]) for i in range(2) for j in range(2))
                a, b, c, d = cache[angle]
            enabled = (_ones(words[args[0]] & ((1 << width)-1))
                       if op == "cry" else range(width))
            for i in enabled:
                j = i+width
                x, y = amplitudes[i], amplitudes[j]
                amplitudes[i] = a*x+b*y
                amplitudes[j] = c*x+d*y
            continue
        else:
            raise ValueError(f"unknown gate opcode {op!r}")
        # A Boolean permutation disjoint from the target maps paired
        # trajectories to paired trajectories, even on dirty scratch.
        if paired is not None and paired in args:
            paired = None

    bases = [0]*len(amplitudes)
    for q, column in enumerate(words):
        if column:
            value = 1 << q
            for i in _ones(column):
                bases[i] |= value
    result = [{} for _ in inputs]
    for src, basis, amp in zip(sources, bases, amplitudes):
        if amp != 0:
            result[src][basis] = amp
    return result
