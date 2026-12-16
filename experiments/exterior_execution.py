"""Numerical audits for the coherent exterior circuit.

literal() streams the entire gate schedule. audit() instead contracts the
invariant span of the two actual preparations. It retains invalid raw
coordinates, all failure labels and the full Gram matrix of garbage. Neither
calculation postselects or renormalizes. See docs/qft/compiler/exterior-compiler.md.
"""

from __future__ import annotations

from itertools import chain, combinations
from math import prod, pi, sin, sqrt

import numpy as np

if __package__:
    from .audit_exterior import _weights, _minor_map
    from .exterior_compiler import compile_exterior
    from .exterior_trace import simulate
    from .reversible_gate_ir import basis_index, word_value
else:
    from audit_exterior import _weights, _minor_map
    from exterior_compiler import compile_exterior
    from exterior_trace import simulate
    from reversible_gate_ir import basis_index, word_value


def _node_input(program, x, y, pad):
    r = program.regs
    if len(x) > len(r.x) or len(x)-len(y) != len(r.x)-len(r.y):
        raise ValueError("node list lengths do not fit the compiled geometry")
    _weights(x, y)  # Check strict interlacing in the diagnostic harness.
    xx = tuple(x)+(pad,)*(len(r.x)-len(x))
    yy = tuple(y)+(pad,)*(len(r.y)-len(y))
    base = basis_index([(r.active, len(x)), *zip(r.x, xx), *zip(r.y, yy)])
    return base, xx, yy


def _subset(r, labels):
    return basis_index([(r.degree, len(labels)), *zip((p.y for p in r.slots), labels)])


def input_index(program, x, y, labels, *, pad=0):
    """Raw basis input. 'labels' are physical coordinate codes, star last."""
    return _node_input(program, x, y, pad)[0] | _subset(program.regs, labels)


def literal(finite, inputs, *, adjoint=False):
    """Execute all IR instructions, accelerating only finite rotation/CCX words."""
    p = finite.program
    if p.multipole:
        raise ValueError("use audit() for the compressed mass program")
    names = p.schedule
    if adjoint:
        names = [n[1:] if n.startswith("-") else "-"+n for n in reversed(names)]
    gates = chain.from_iterable(p.ir(n) for n in names)
    return simulate(gates, p.core_width, inputs, finite.rotation_matrices)


def _tables(p, x, y, pad):
    r = p.regs
    base, xx, yy = _node_input(p, x, y, pad)
    if p.multipole:
        # Execute the fixed-width program, including the same truncations
        # as the bit-expanded XOR templates, once per invariant geometry.
        result = p.multipole.evaluate(xx, yy, len(x))
        mask = basis_index(zip(r.alpha+r.beta, result))
        def mass(state, inverse=False):
            return state ^ mask
    else:
        def mass(state, inverse=False):
            return _classical(p, "-mass" if inverse else "mass", state)
    data = _classical(p, "prefix", mass(base))
    if mass(_classical(p, "-prefix", data), inverse=True) != base:
        raise AssertionError("mass/prefix garbage or source corruption")
    return data


def _classical(p, name, state):
    column, = simulate(p.ir(name), p.core_width, [state])
    if len(column) != 1 or next(iter(column.values())) != 1:
        raise AssertionError("a data-only circuit introduced a phase or superposition")
    return next(iter(column))


def _overlap(p, data, matrices):
    """All raw launch labels, including missing and malformed labels."""
    r = p.regs
    slot = r.slots[0]
    base = data | basis_index([(r.degree, 1)])
    size = 1 << len(slot.x)
    signal = slot.x+slot.clean(True)
    mask = basis_index([(signal, (1 << len(signal))-1)])
    columns = []
    for name, word in (("left", slot.x), ("right", slot.y)):
        inputs = [base | basis_index([(word, v)]) for v in range(size)]
        block = simulate(p.ir(name), p.core_width, inputs, matrices)
        for col in block:
            if any(label & ~mask != base for label in col):
                raise AssertionError("preparation dirtied table, inactive slot or work")
        columns.extend(block)
    support = {label for col in columns for label in col}
    row = dict(zip(support, range(len(support))))
    mat = np.zeros((len(row), 2*size), dtype=complex)
    for j, col in enumerate(columns):
        for label, amp in col.items():
            mat[row[label], j] = amp
    left, right = mat[:, :size], mat[:, size:]
    for block in (left, right):
        if np.linalg.norm(block.conj().T @ block-np.eye(size), 2) > 1e-8:
            raise AssertionError("launch columns are not isometric")
    return left.conj().T @ right


def _amplify(b, rounds):
    # Write state = L l + R r. Apply (2 RR† - I)(I - 2 LL†).
    # The bases need not be mutually orthogonal.
    r = np.eye(b.shape[1], dtype=complex)
    l = np.zeros_like(b)
    for _ in range(rounds):
        l += 2*(b @ r)
        r -= 2*(b.conj().T @ l)
    return l+b @ r


def _wedge(p, data, labels, v, matrices):
    r = p.regs
    subsets = list(combinations(labels, v))
    inputs = [data | _subset(r, subset) for subset in subsets]
    launch = simulate(p.ir("wedge"), p.core_width, inputs, matrices)
    result = []
    for subset, col in zip(subsets, launch):
        amplitudes = {}
        for label, amp in col.items():
            values = tuple(word_value(label, s.y) for s in r.slots[:v])
            if tuple(sorted(values)) != subset or label != data | _subset(r, values):
                raise AssertionError("wedge changed support or retained a rank")
            amplitudes[values] = amp
        result.append(amplitudes)
    return result


def _contract(clean, out, src):
    # Contract the emitted wedge states, retaining any nonuniform amplitudes.
    return np.array([[sum(a.conjugate()*b*prod(clean[i, j] for i, j in zip(q, u))
                          for q, a in row.items() for u, b in col.items())
                      for col in src] for row in out], dtype=complex)


def _norm_from_gram(gram):
    return sqrt(max(0., float(np.linalg.eigvalsh(gram)[-1])))


def _errors(clean, target):
    # U is the entire compiled isometry and E embeds the clean output.
    # E†U = clean, E†E = U†U = I. Include all residual output garbage.
    ident = np.eye(len(clean))
    cross = target.conj().T @ clean
    return dict(error=_norm_from_gram(2*ident-cross-cross.conj().T),
                leakage=_norm_from_gram(ident-clean.conj().T @ clean),
                clean_error=float(np.linalg.norm(clean-target, 2)))


def audit(finite, x, y, *, pad=0, synthesize=True, degrees=None):
    """Contract the compiled walk for a small instance. Return diagnostics, clean blocks."""
    p = finite.program
    x, y = tuple(x), tuple(y)
    matrices = finite.rotation_matrices if synthesize else None
    data = _tables(p, x, y, pad)
    block = _overlap(p, data, matrices)
    amplified = _amplify(block, p.rounds)
    alpha, beta = _weights(x, y)
    cols = y+((1 << p.regs.d,) if len(x) > len(y) else ())
    target = np.array([[a*b/(i-j) if j in y else a
                        for b, j in zip(beta, cols)] for a, i in zip(alpha, x)])
    nu = 1/sin(pi/(4*p.rounds+2))
    missing_x = sorted(set(range(len(block)))-set(x))
    missing_y = sorted(set(range(len(block)))-set(cols))
    mix = max(np.linalg.norm(block[np.ix_(missing_x, cols)], 2),
              np.linalg.norm(block[np.ix_(x, missing_y)], 2))
    stats = dict(scaled_error=float(np.linalg.norm(nu*block[np.ix_(x, cols)]-target, 2)),
                 invalid_coupling=float(mix), degrees={})
    clean = {}
    for v in range(len(x)+1) if degrees is None else degrees:
        src = _wedge(p, data, cols, v, matrices)
        out = _wedge(p, data, x, v, matrices)
        clean[v] = _contract(amplified, out, src)
        stats["degrees"][v] = _errors(clean[v], _minor_map(target, v))
    return stats, clean


_CODES = {"h": "H", "x": "X", "z": "Z", "s": "S", "sdg": "s", "t": "T", "tdg": "t"}


def replay(run):
    """Restore a saved circuit using just its public parameters and gate words."""
    if __package__:
        from .finite_gate_lowering import RotationSynthesizer, _record, Gate
    else:
        from finite_gate_lowering import RotationSynthesizer, _record, Gate
    ops = {code: name for name, code in _CODES.items()}
    synth = RotationSynthesizer(run["tolerance"])
    for key, word in run["positive_half_words"].items():
        angle = float.fromhex(key)
        synth.records[angle] = _record(angle, [Gate(ops[z], (0,)) for z in word],
                                       synth.tolerance, 0, 0)
    p = compile_exterior(run["capacity"], run["d"], star=run["star"], bits=run["bits"],
                         mass_bits=run["mass_bits"], lookup=run["lookup"], mass_method=run["mass"])
    expected = {abs(phi) for group in p.histograms.values()
                for op, phi in group if op in {"ry", "cry"}}
    if expected != synth.records.keys():
        raise ValueError("saved word dictionary does not match the compiled angles")
    f = p.lower(synthesizer=synth)
    saved, actual = run["resources"], f.report()
    if any(saved[k] != v for k, v in actual.items() if k != "synthesis_bound"):
        raise ValueError("saved gate counts do not match the replay")
    if any(v > run["uniform_upper"][k] for k, v in f.error_budget().items()):
        raise ValueError("saved error bound does not cover the replay")
    return f


def _benchmark(k, d, x, y, *, bits=None, goal=None, network=False):
    """Give counts for a particular word dictionary, plus reproducible inputs."""
    from math import nextafter, inf
    if __package__:
        from .exterior_compiler import compile_for_error
    else:
        from exterior_compiler import compile_for_error
    star = len(x) != len(y)
    if goal is None:
        p = compile_exterior(k, d, star=star, bits=bits,
                             lookup="network" if network else "auto",
                             mass_method="multipole" if network else "auto")
        f = p.lower()
    else:
        f = compile_for_error(k, d, goal, star=star)
        p = f.program
    budget = f.error_budget()
    rec = dict(capacity=k, d=d, star=star, bits=p.bits, mass_bits=p.frac,
               lookup="network" if p.network else "scan",
               mass="multipole" if p.multipole else "direct",
               tolerance=f.synthesizer.tolerance, requested_error=goal,
               uniform_upper={key: nextafter(float(val), inf) for key, val in budget.items()},
               resources=f.report())
    # Save the actual words. A fresh grid-synthesis search may choose
    # another decomposition. Negative words are the physical adjoints.
    rec["positive_half_words"] = {a.hex(): "".join(_CODES[g.op] for g in w.half_word)
                                  for a, w in f.records.items() if a >= 0}
    if goal is None:
        rec["x"], rec["y"] = x, y
        rec["diagnostic"], clean = audit(f, x, y)
        arithmetic, before = audit(f, x, y, synthesize=False)
        rec["unsynthesized_max_error"] = max(v["error"] for v in arithmetic["degrees"].values())
        rec["max_clean_change_from_synthesis"] = max(
            float(np.linalg.norm(a-before[v], 2)) for v, a in clean.items())
    return rec


def benchmarks():
    """Small diagnostics and worst-case budgets. Runs sequentially to bound RAM."""
    import qiskit
    results = []
    for bits in (5, 8, 12, 16):
        results.append(_benchmark(2, 2, (0, 3), (1,), bits=bits))
    results.append(_benchmark(2, 2, (0, 3), (1,), bits=8, network=True))
    for bits in (8, 12, 16):
        results.append(_benchmark(5, 4, (1, 4, 7, 10, 14), (0, 3, 5, 9, 13), bits=bits))
    for k, d, x, y in [(2, 2, (0, 3), (1,)), (5, 4, (1, 4, 7, 10, 14), (0, 3, 5, 9, 13))]:
        results.append(_benchmark(k, d, x, y, goal=1e-3))
    return {"qiskit": qiskit.__version__, "runs": results}


if __name__ == "__main__":
    import json
    print(json.dumps(benchmarks(), indent=2))
