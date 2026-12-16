"""Clean interlacing mass XOR for the exterior transform.

The small fixed-size path multiplies exact integer gaps. The scalable path
builds a public straight-line program of reversible Boolean gate templates.
No logarithm, exponential, sorting, table access, or division oracle occurs
in that program. See docs/qft/compiler/exterior-mass-compiler.md for the rounding budget.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

if __package__:
    from .reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire
else:
    from reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire


@dataclass(frozen=True)
class MassReport:
    method: str
    gate_start: int
    gate_stop: int
    bits: int
    width: int

    @property
    def gate_count(self):
        return self.gate_stop - self.gate_start


def _direct(circuit, x, y, alpha, beta, bits, active):
    """Exact gap ratios. Factor t-s signs follow the interlacing order."""
    b = BooleanBuilder(circuit)
    d = len(x[0])
    star = len(x) != len(y)
    k = len(x)
    nodes = x + y
    if active is None:
        enabled = (1,)*len(nodes)
    else:
        enabled = tuple(b.ult(b.const(i, len(active)+1), active)
                        for i in (*range(k), *range(int(star), k)))
    # Ascending lists. In the square case the first node is y[0].
    ranks = [2*i+int(not star) for i in range(k)] + [2*i+int(star) for i in range(len(y))]
    gaps = {}
    for i in range(len(nodes)):
        for j in range(i):
            hi, lo = (i, j) if ranks[i] > ranks[j] else (j, i)
            gaps[i, j] = b.sub(nodes[hi], nodes[lo], d)

    values, targets = [], []
    one = b.const(1, d)
    for i, target in enumerate(alpha+beta):
        num = den = (1,)
        for j in range(len(nodes)):
            if i == j:
                continue
            gap = b.mux(enabled[j], gaps[max(i, j), min(i, j)], one)
            if (i < k) != (j < k):
                num = gap if num == (1,) else b.mul(num, gap)
            else:
                den = gap if den == (1,) else b.mul(den, gap)
        shifted = (0,)*bits + num
        if den == (1,):
            answer = shifted
        else:
            answer, _ = b.divmod(shifted, den)
        values.extend(b.band(enabled[i], bit) for bit in b._word(answer, len(target)))
        targets.extend(target)
    b.copy_then_uncompute(values, targets)


def masses(circuit, x, y, alpha, beta, *, bits=12, active=None, method="auto"):
    """XOR rounded alpha² and beta² into disjoint output words, little-endian.

    x and y are ascending strictly interlacing unsigned coordinates with
    |x|=K and |y|=K or K-1. If supplied, active is the binary number of live
    x nodes; use max(0,active-1) live y nodes for the star case. Inactive
    input coordinates are ignored. K is the public capacity. The method
    'direct' is a diagnostic, never selected above the fixed auto cutoff.
    """
    x, y, alpha, beta = (tuple(map(tuple, words)) for words in (x, y, alpha, beta))
    active = None if active is None else tuple(active)
    k = len(x)
    if k == 0 or len(y) not in (k, k-1) or len(alpha) != k or len(beta) != len(y):
        raise ValueError("incompatible mode counts")
    d = len(x[0])
    if d < 1 or any(len(u) != d for u in x+y):
        raise ValueError("coordinate widths must agree")
    if bits < 0 or any(len(u) < bits+2*d+1 for u in alpha+beta):
        raise ValueError("need at least bits+2*d+1 mass wires per output")
    if active is not None and len(active) < k.bit_length():
        raise ValueError("active count does not fit")
    targets = [w for row in alpha+beta for w in row]
    controls = [w for row in x+y for w in row]+list(active or ())
    if (not all(isinstance(w, Wire) for w in targets)
            or len(set(targets)) != len(targets) or set(controls).intersection(targets)):
        raise ValueError("mass outputs must be independent wires")
    if method == "auto":
        method = "direct" if k <= 4 else "multipole"
    start = len(circuit.gates)
    if method == "direct":
        _direct(circuit, x, y, alpha, beta, bits, active)
    elif method == "multipole":
        plan = mass_plan(k, d, star=len(y) != k, bits=bits, padded=active is not None)
        plan.append_to(circuit, x, y, alpha, beta, active)
    else:
        raise ValueError("unknown mass method")
    return MassReport(method, start, len(circuit.gates), bits, d)


# The scalable circuit is an acyclic word-level trace. Every instruction has
# an explicit reversible gate template. The word evaluator and gate counter
# consume the *same* fixed schedule, including all unmatched/padded slots.
_ARITY = {"add": 2, "sub": 2, "mul": 2, "eq": 2, "lt": 2, "mux": 3}


@lru_cache(maxsize=6)
def _template(op, width, frac):
    """Local wires [operands, answer, work]. No dirty or shared operands."""
    c = Circuit()
    args = [c.allocate(width) for _ in range(_ARITY[op])]
    dest = c.allocate(width)
    # Copy each operand to private wires. This also permits T(x,x), and
    # operand aliasing never changes the certified physical gate count.
    copies = [c.allocate(width) for _ in args]
    for src, dst in zip(args, copies):
        for a, b in zip(src, dst):
            c.cx(a, b)
    b = BooleanBuilder(c)
    if op == "mul":
        a, v = copies
        # A full signed product modulo 2^(width+frac) suffices for the low
        # width bits of arithmetic right shift by frac, including negatives.
        product = b.mul(a + (a[-1],)*frac, v + (v[-1],)*frac, width+frac)
        value = product[frac:]
    elif op == "mux":
        flag, a, v = copies
        value = b.mux(flag[0], a, v)
    elif op in ("eq", "lt"):
        value = ((b.eq if op == "eq" else b.ult)(*copies),)+(0,)*(width-1)
    else:
        value = (b.add if op == "add" else b.sub)(*copies, width)
    b.copy_then_uncompute(value, dest)
    for src, dst in zip(args, copies):
        for a, v in zip(src, dst):
            c.cx(a, v)
    return c.qubit_count-(len(args)+1)*width, tuple(c.gates)


@lru_cache(maxsize=256)
def _template_stats(op, width, frac):
    scratch, body = _template(op, width, frac)
    return scratch, Counter(g.op for g in body)


def _signed(value, width):
    return value - ((value >> (width-1)) << width)


def _step(op, args, values, width, frac):
    """Bit-exact simulator for a lowered primitive, including word wrap."""
    mask = (1 << width)-1
    if op == "const":
        return args[0] & mask
    a = values[args[0]]
    if op == "shr":
        return a >> args[1]
    if op == "shl":
        return (a << args[1]) & mask
    if op == "mask":
        return a & args[1]
    b = values[args[1]]
    if op == "mux":
        return b if a & 1 else values[args[2]]
    if op == "eq":
        return int(a == b)
    if op == "lt":
        return int(a < b)
    if op == "add":
        return (a+b) & mask
    if op == "sub":
        return (a-b) & mask
    if op == "mul":
        return ((_signed(a, width)*_signed(b, width)) >> frac) & mask
    raise ValueError(op)


@lru_cache(maxsize=128)
def _log_constant(j, frac):
    """ln(2) or ln(3), with public rational truncation and one floor."""
    z = Fraction(j-1, j+1)
    series = 2*sum(z**(2*i+1)/(2*i+1) for i in range(frac+1))
    return int(series*(1 << frac))


class _Trace:
    def __init__(self, plan, *, inputs=None, keep=False):
        self.plan = plan
        self.tail = plan.n + int(plan.padded)
        self.values = list(inputs) if inputs is not None else None
        self.counts = Counter()
        self.program = [] if keep else None
        self.constants = {}
        self.center = plan.frac
        self.width = plan.width
        self.scale = 1 << plan.frac
        self.zero = self.c(0)

    def op(self, name, *args):
        dest = self.tail
        self.tail += 1
        if self.program is not None:
            self.program.append((name, args))
        if self.values is not None:
            self.values.append(_step(name, args, self.values, self.width, self.center))
        if name == "const":
            self.counts["x"] += (args[0] % (1 << self.width)).bit_count()
        elif name in ("shl", "shr"):
            self.counts["cx"] += self.width-args[1]
        elif name == "mask":
            self.counts["cx"] += args[1].bit_count()
        else:
            self.counts[name] += 1
        return dest

    def c(self, value):
        if value not in self.constants:
            self.constants[value] = self.op("const", value)
        return self.constants[value]

    def exchange(self, flag, left, right):
        op = self.op
        return (tuple(op("mux", flag, b, a) for a, b in zip(left, right)),
                tuple(op("mux", flag, a, b) for a, b in zip(left, right)))

    def join(self, keys, moments, offset):
        """Join sorted source groups with shifted requests, then undo order.

        For each signed offset, the source and request runs are monotonic.
        Reverse the second run, merge the bitonic list, sum equal-key
        payloads in place in logical order, and undo switches on the sums.
        """
        op, c = self.op, self.c
        n = len(keys)
        size = 1 << (n-1).bit_length()
        empty = (self.zero,)*len(moments[0])
        dummy = (c(1 << (self.plan.d+5)),) + empty
        def key(k, shift):
            return op("add", op("shl", k, 1), c(shift))
        # Offsets in {-3,-2,2,3}. Low tag 0 for sources, 1 for requests.
        records = [(key(k, 6),)+m for k, m in zip(keys, moments)]
        targets = [(key(k, 7-2*offset),)+empty for k in keys]
        records += [dummy]*(2*(size-n)) + targets[::-1]
        tape = []
        gap = size
        while gap:
            for i in range(2*size):
                if i & gap:
                    continue
                j = i+gap
                flag = op("lt", records[j][0], records[i][0])
                tape.append((i, j, flag))
                records[i], records[j] = self.exchange(flag, records[i], records[j])
            gap //= 2
        sums = []
        last = None
        for k, *payload in records:
            block = op("shr", k, 1)
            if last is not None:
                same = op("eq", block, last)
                payload = [op("add", t, op("mux", same, prev, self.zero))
                           for t, prev in zip(payload, sums[-1])]
            last = block
            sums.append(tuple(payload))
        for i, j, flag in reversed(tape):
            sums[i], sums[j] = self.exchange(flag, sums[i], sums[j])
        return sums[::-1][:n]

    def potential(self, u, width_log, offset, moments):
        """Evaluate log |w*(j+(u-v)/2)| in separated form."""
        op, c, scale, zero = self.op, self.c, self.scale, self.zero
        degree = self.plan.order
        const = width_log*_log_constant(2, self.center)+_log_constant(abs(offset), self.center)
        if width_log == 0:
            return op("mul", moments[0], c(const))
        # q=u/(2j), |q|<=1/4.  Compute log(1+q) and z=1/(2j+u).
        inv = c(scale//(2*offset))
        q = op("mul", u, inv)
        log, geo = zero, zero
        for degree_i in reversed(range(1, degree+1)):
            coeff = scale if degree_i % 2 else -scale
            log = op("mul", q, op("add", c(coeff//degree_i), log))
            geo = op("sub", c(scale), op("mul", q, geo))
        z = op("mul", geo, inv)
        tail = zero
        for t in reversed(range(1, degree+1)):
            ratio = op("mul", moments[t], c(scale//t))
            tail = op("mul", z, op("add", tail, ratio))
        return op("sub", op("mul", moments[0], op("add", c(const), log)), tail)

    def exponential(self, log):
        op, c = self.op, self.c
        squarings = (4*self.plan.d+4).bit_length()
        reduced = op("mul", log, c(self.scale >> squarings))
        coeff = [self.scale]
        for t in range(1, self.plan.order+1):
            coeff.append(coeff[-1]//t)
        value = self.zero
        for a in reversed(coeff):
            value = op("add", c(a), op("mul", value, reduced))
        for _ in range(squarings):
            value = op("mul", value, value)
        return value

    def build(self):
        p = self.plan
        op, c, zero = self.op, self.c, self.zero
        # Inputs x[0:k], y[0:k-star], then optional active count.
        order = [i for j in range(p.k) for i in
                 ((j, p.k+j) if p.star else (p.k+j, j)) if i < p.n]
        live, nodes, charge = [], [], []
        for i in order:
            index = i if i < p.k else i-p.k+int(p.star)
            flag = op("lt", c(index), p.n) if p.padded else c(1)
            live.append(flag)
            # Padding is sorted last and has zero charge, regardless of the
            # untrusted inactive coordinates on the physical input wires.
            nodes.append(op("mux", flag, i, c((1 << p.d)-1)))
            charge.append(op("mux", flag, c(-self.scale if i < p.k else self.scale), zero))

        logs = [zero]*p.n
        for level in range(p.d):
            keys = [op("shr", x, level) for x in nodes]
            us = [op("sub", op("shl", op("mask", x, (1 << level)-1), self.center+1-level),
                     c(((1 << level)-1) << (self.center-level))) for x in nodes]
            moments = []
            for u, weight in zip(us, charge):
                seq = [weight]
                for _ in range(p.order if level else 0):
                    seq.append(op("mul", seq[-1], u))
                moments.append(tuple(seq))
            for offset in (-3, -2, 2, 3):
                if abs(offset) >= (1 << (p.d-level)):
                    continue
                groups = self.join(keys, moments, offset)
                for i, (u, moment) in enumerate(zip(us, groups)):
                    value = self.potential(u, level, offset, moment)
                    if abs(offset) == 3:
                        # A distance-three pair has neighboring parents
                        # exactly when the higher box has odd index.
                        parity = op("mask", keys[i], 1)
                        accepted = op("eq", parity, c(int(offset > 0)))
                        value = op("mux", accepted, value, zero)
                    logs[i] = op("add", logs[i], value)

        results = [None]*p.n
        for i, raw, valid in zip(order, logs, live):
            log = raw if i < p.k else op("sub", zero, raw)
            # Inactive sites can sit on a true coordinate. Ignore their
            # potential before evaluating an exponential, not just after.
            val = self.exponential(op("mux", valid, log, zero))
            half = c(1 << (self.center-p.bits-1))
            rounded = op("shr", op("add", val, half), self.center-p.bits)
            results[i] = op("mux", valid, rounded, zero)
        return tuple(results)


@dataclass(frozen=True)
class MassPlan:
    """Executable compressed program. Public wire order is x,y,active,alpha,beta.

    The optional active register has k.bit_length() bits. Every output word
    has output_width bits. Scratch starts immediately after the output.
    Gate counts and peak qubits are exact for this particular expansion.
    """
    k: int
    d: int
    star: bool
    bits: int
    padded: bool
    order: int
    frac: int
    width: int

    @property
    def n(self):
        return 2*self.k-int(self.star)

    @property
    def output_width(self):
        return self.bits+2*self.d+1

    @property
    def input_width(self):
        return self.n*self.d + (self.k.bit_length() if self.padded else 0)

    @property
    def data_width(self):
        return self.input_width+self.n*self.output_width

    @lru_cache(maxsize=6)
    def _stats(self):
        trace = _Trace(self)
        trace.build()
        counts, scratch = Counter(), 0
        for name, mult in trace.counts.items():
            if name in ("x", "cx"):
                counts[name] += 2*mult
            else:
                extra, gates = _template_stats(name, self.width, self.frac)
                scratch = max(scratch, extra)
                counts.update({key: 2*mult*number for key, number in gates.items()})
        counts["cx"] += 2*self.input_width + self.n*self.output_width
        return dict(counts), self.data_width+trace.tail*self.width+scratch

    def gate_counts(self):
        return self._stats()[0].copy()

    @property
    def qubit_count(self):
        return self._stats()[1]

    def evaluate(self, x, y, active=None):
        """Execute the individual fixed-width instructions without allocating gates."""
        if len(x) != self.k or len(y) != self.n-self.k or (active is not None) != self.padded:
            raise ValueError("input shape mismatch")
        if self.padded and not 0 <= active <= self.k:
            raise ValueError("invalid active count")
        data = list(x)+list(y)
        if any(i < 0 or i >= 1 << self.d for i in data):
            raise ValueError("coordinate outside cap")
        trace = _Trace(self, inputs=data+([active] if self.padded else []))
        outputs = trace.build()
        return tuple(trace.values[i] & ((1 << self.output_width)-1) for i in outputs)

    def iter_gates(self):
        """Expand the fixed trace lazily to X, CX, CCX, including the full inverse.

        The operator templates are scratch-clean XORs even for dirty answers.
        Each template is an involution, so reversing the instruction order
        suffices to erase the trace. No arithmetic primitive is left opaque.
        """
        trace = _Trace(self, keep=True)
        outputs = trace.build()
        width = self.width
        def base(i):
            return self.data_width+i*width
        extra_base = base(trace.tail)

        def compute(dest, name, args):
            dst = base(dest)
            if name == "const":
                for j in range(width):
                    if args[0] >> j & 1:
                        yield Gate("x", (dst+j,))
                return
            if name in ("shl", "shr", "mask"):
                src, amount = base(args[0]), args[1]
                if name == "mask":
                    for j in range(width):
                        if amount >> j & 1:
                            yield Gate("cx", (src+j, dst+j))
                else:
                    delta = amount if name == "shl" else -amount
                    for j in range(max(0, -delta), min(width, width-delta)):
                        yield Gate("cx", (src+j, dst+j+delta))
                return
            _, body = _template(name, width, self.frac)
            slots = tuple(map(base, args))+(dst,)
            cutoff = width*len(slots)
            def remap(q):
                if q >= cutoff:
                    return extra_base+q-cutoff
                i, j = divmod(q, width)
                return slots[i]+j
            for g in body:
                yield Gate(g.op, tuple(map(remap, g.wires)))

        def copy_inputs():
            for i in range(self.input_width):
                word, bit = divmod(i, self.d) if i < self.n*self.d else (self.n, i-self.n*self.d)
                yield Gate("cx", (i, base(word)+bit))
        yield from copy_inputs()
        start = self.n+int(self.padded)
        for i, (name, args) in enumerate(trace.program, start):
            yield from compute(i, name, args)
        for j, source in enumerate(outputs):
            for bit in range(self.output_width):
                yield Gate("cx", (base(source)+bit, self.input_width+j*self.output_width+bit))
        for i in reversed(range(len(trace.program))):
            name, args = trace.program[i]
            yield from compute(start+i, name, args)
        yield from copy_inputs()

    def append_to(self, circuit, x, y, alpha, beta, active=None):
        """Materialize into a Circuit. Prefer iter_gates() for large programs."""
        inputs = [bit for row in x+y for bit in row]
        if self.padded:
            inputs.extend(active[:self.k.bit_length()])
        outputs = [bit for row in alpha+beta for bit in row[:self.output_width]]
        if any(not isinstance(bit, Wire) for bit in inputs):
            raise ValueError("multipole inputs must be wires")
        work = circuit.allocate(self.qubit_count-self.data_width)
        layout = tuple(w.index for w in inputs+outputs)+tuple(w.index for w in work)
        for g in self.iter_gates():
            circuit.gates.append(Gate(g.op, tuple(layout[w] for w in g.wires)))
        circuit.release(work)


def mass_plan(k, coordinate_bits, *, star=False, bits=12, padded=False):
    """Construct the near-linear public mass program for any fixed capacity."""
    if min(k, coordinate_bits) < 1 or bits < 0:
        raise ValueError("invalid plan dimensions")
    n = 2*k-int(star)
    d = coordinate_bits
    order = bits+6*d+2*n.bit_length()+24
    frac = order+3*order.bit_length()+8
    width = frac+2*d+n.bit_length()+d.bit_length()+9
    return MassPlan(k, d, bool(star), bits, bool(padded), order, frac, width)
