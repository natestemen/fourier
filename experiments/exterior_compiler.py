"""Coherent exterior transform on public-capacity, strict interlacing lists.

I/O is in physical contents translated to d unsigned bits. The extra label
2**d is the star, ordered last. A slot contains a label, not a node rank.
The active count, exterior degree, and node records are quantum inputs.
Repeated amplification blocks and a large multipole XOR remain iterable
instruction sequences. No classical numerical table of allowed shapes is used.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import pi
from types import MappingProxyType

if __package__:
    from .audit_lookup import Lookup
    from .exterior_angles import _atan_reciprocal, rotate_probability
    from .exterior_masses import mass_plan, masses
    from .exterior_wedge import antisymmetrize
    from .reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire
    from .finite_gate_lowering import CCX_WORD, GridSynthesizer
else:
    from audit_lookup import Lookup
    from exterior_angles import _atan_reciprocal, rotate_probability
    from exterior_masses import mass_plan, masses
    from exterior_wedge import antisymmetrize
    from reversible_gate_ir import BooleanBuilder, Circuit, Gate, Wire
    from finite_gate_lowering import CCX_WORD, GridSynthesizer


def _zero(n):
    return (0,)*n


def _words(c, count, width, name):
    return tuple(c.allocate(width, name) for _ in range(count))


def _bits(b, condition, word):
    return tuple(b.band(condition, v) for v in word)


def _xor(c, data, targets):
    for v, q in zip(data, targets, strict=True):
        c.xor_into(v, q)


def _scale(terms, rounds, fraction):
    """Public dyadic approximation to [J sin(pi/(4t+2))]²."""
    precision = fraction+terms.bit_length()+24
    angle = (16*_atan_reciprocal(5, precision)-4*_atan_reciprocal(239, precision))/(4*rounds+2)
    u = total = angle
    for i in range(1, precision//3+2):
        u *= -angle*angle/((2*i)*(2*i+1))
        total += u
    return round((terms*total)**2*(1 << fraction))


def _descriptors(d, star):
    # l free bits in an interval of width 2**l; j = x-box minus y-box.
    terms = [(0, -1), (0, 1)]
    for l in range(d-1):
        terms.extend((l, j) for j in (-3, -2, 2, 3))
    if star:
        terms.append((d, 0))
    return tuple(terms)


def _prefix_table(c, coords, mass, d, width):
    """One live row per occupied prefix. Inputs are sorted with a masked tail."""
    table = []
    b = BooleanBuilder(c)
    live = [b.any_bits(w) for w in mass]
    entries = []
    for l in range(d+1):
        acc = _zero(width)
        for i, (node, weight) in enumerate(zip(coords, mass, strict=True)):
            if i:
                acc = _bits(b, b.eq(coords[i-1][l:], node[l:]), acc)
            acc = b.add(acc, weight, width)
            end = live[i]
            if i+1 < len(coords):
                same = b.band(live[i+1], b.eq(node[l:], coords[i+1][l:]))
                end = b.band(end, b.bnot(same))
            # A leading sentinel bit makes lengths part of the address.
            key = tuple(node[l:])+(1,)+_zero(l)
            entries.append((key, acc, b.bnot(end)))
    source = []
    outputs = []
    for key, word, off in entries:
        dst = c.allocate(width+1, "tree")
        table.append((key, dst[:-1], dst[-1]))
        source.extend(word+(off,))
        outputs.extend(dst)
    b.copy_then_uncompute(source, outputs)
    return tuple(table)


def _join(b, rows, keys, width, network):
    """All requests are simultaneous, including misses on failure branches."""
    if not keys or not rows:
        return [_zero(width) for _ in keys]
    if not network:
        # Only selected at bounded K. The table has O(K * d) rows.
        result = []
        for key in keys:
            value = _zero(width)
            for address, word, off in rows:
                hit = b.band(b.bnot(off), b.eq(address, key))
                value = b.mux(hit, word, value)
            result.append(value)
        return result
    plan = Lookup(len(rows), len(keys), len(keys[0]), width)
    # Bind a clean local XOR circuit to physical wires. Save all copies
    # until the enclosing BooleanBuilder reverses them after their last use.
    w = tuple(b._fresh() for _ in range(plan.width))
    c = b.circuit
    for (address, value, off), rec in zip(rows, plan.table, strict=True):
        for x, i in zip(address+value+(off,), rec.key+rec.data+(rec.inactive,), strict=True):
            b._call(c.xor_into, x, w[i])
    for key, rec in zip(keys, plan.queries, strict=True):
        for x, i in zip(key, rec.key, strict=True):
            b._call(c.xor_into, x, w[i])
    for dst, *controls in plan.gates:
        b._call((c.x, c.cx, c.ccx)[len(controls)], *(w[i] for i in controls), w[dst])
    return [tuple(w[i] for i in q.data) for q in plan.queries]


@dataclass(frozen=True)
class Particle:
    x: tuple
    y: tuple
    term: tuple
    bad_x: Wire
    bad_y: Wire
    reject: Wire

    def clean(self, left):
        return (self.y if left else self.x)+self.term+(self.bad_x, self.bad_y, self.reject)


@dataclass(frozen=True)
class Context:
    valid: object
    special: object
    negative: object
    prefix: tuple
    free: tuple
    source_key: tuple
    partner_key: tuple


def _context(b, p, descriptors, left, enabled):
    """Match one source to the partner box, retaining the tag and interval."""
    src = p.x if left else p.y
    d = len(src)-1
    valid = special = negative = 0
    free = _zero(d)
    prefix = sk = pk = _zero(d+1)
    for index, (l, j) in enumerate(descriptors):
        chosen = b.band(enabled, b.eq(p.term, b.const(index, len(p.term))))
        if j == 0:
            # The only special column is the single canonical star code.
            allowed = b.bnot(src[-1]) if left else b.eq(src, _zero(d)+(1,))
            hit = b.band(chosen, allowed)
            special = hit
            partner = _zero(d)+(int(left),)
            source_key = partner_key = (1,)+_zero(d)
        else:
            delta = -j if left else j
            count = d-l
            box = src[l:d]
            # Two extra signed bits detect wraparound and out-of-grid matches.
            wide = count+3
            other = b.add(box, b.const(delta % (1 << wide), wide), wide)
            ok = b.bnot(b.any_bits(other[count:]))
            # For a gap of three, only one of the two parities has
            # neighboring parents. For gaps of two both parities do.
            if abs(j) == 3:
                ok = b.band(ok, box[0] if delta < 0 else b.bnot(box[0]))
            hit = b.all_bits((chosen, ok, b.bnot(src[-1])))
            partner = _zero(l)+other[:count]+(0,)
            source_key = box+(1,)+_zero(l)
            partner_key = other[:count]+(1,)+_zero(l)
        valid = b.bor(valid, hit)
        if j < 0:
            negative = b.bor(negative, hit)
        prefix = b.mux(hit, partner, prefix)
        sk = b.mux(hit, source_key, sk)
        pk = b.mux(hit, partner_key, pk)
        if j != 0 or not left:
            free = tuple(b.bor(f, hit) if i < l else f for i, f in enumerate(free))
    return Context(valid, special, negative, prefix, free, sk, pk)


def _prepare(c, regs, desc, left, network, bits, frac, rounds):
    b = BooleanBuilder(c)
    slots, v, d, width = regs.slots, regs.degree, regs.d, regs.width
    enabled = [b.ult(b.const(i, len(v)), v) for i in range(len(slots))]
    for p, active in zip(slots, enabled):
        for bit in p.term:
            c.ry(pi/2, bit, active)
    ctx = [_context(b, p, desc, left, active) for p, active in zip(slots, enabled)]
    # Same public read schedule for valid, inactive and unmatched slots.
    a = _join(b, regs.xt, [u.source_key if left else u.partner_key for u in ctx],
              width, network)
    m = _join(b, regs.yt, [u.partner_key if left else u.source_key for u in ctx],
              width, network)
    m = [b.mux(u.special, b.const(1 << frac, width), z) for u, z in zip(ctx, m)]
    good = [b.all_bits((u.valid, b.any_bits(i), b.any_bits(j))) for u, i, j in zip(ctx, a, m)]
    dest = [p.y if left else p.x for p in slots]
    for p, target, active, u, hit in zip(slots, dest, enabled, ctx, good):
        c.xor_into(b.bxor(active, hit), p.bad_x if left else p.bad_y)
        _xor(c, _bits(b, hit, u.prefix), target)
    for l in reversed(range(d)):
        # Keys use only already-prepared high bits, so all lookup tapes can
        # be cleared immediately even when the next qubit is entangled.
        stage = BooleanBuilder(c)
        keys = [(bit,)+word[l+1:d]+(1,)+_zero(l) for word in dest for bit in (0, 1)]
        table = regs.yt if left else regs.xt
        n = len(table)//(d+1)
        weights = _join(stage, table[l*n:(l+1)*n], keys, width, network)
        for i, (word, u, hit) in enumerate(zip(dest, ctx, good)):
            low, high = weights[2*i:2*i+2]
            denom = stage.add(low, high, width)
            rotate_probability(c, low, denom, word[l], bits=bits,
                               control=stage.band(hit, u.free[l]))
        stage.uncompute()
    if not left:
        s = bits+6
        factor = _scale(1 << len(slots[0].term), rounds, s)
        for p, u, hit, ma, mb in zip(slots, ctx, good, a, m):
            # A single signed ratio per prepared coordinate, evaluated
            # coherently. No pairwise array of angles or Taylor ranks.
            local = BooleanBuilder(c)
            neg = local.band(hit, u.negative)
            if isinstance(neg, Wire):
                c.z(neg)
            diff = local.mux(u.negative, local.sub(p.y[:d], p.x[:d], d),
                              local.sub(p.x[:d], p.y[:d], d))
            gap = local.mux(u.special, local.const(1, d), diff)
            num = local.mul(local.mul(ma, mb), local.const(factor, s))
            den = _zero(2*frac+s)+local.mul(gap, gap)
            rotate_probability(c, num, den, p.reject, bits=bits, control=hit)
            local.uncompute()
    b.uncompute()


def _reflect(c, slots, degree, left):
    # Left reflection I-2P_L. Right reflection 2P_R-I. Each is local.
    # Project on clean work for every raw label. The valid cross block is
    # invariant since a matched partner is sampled only on occupied nodes.
    b = BooleanBuilder(c)
    for i, p in enumerate(slots):
        active = b.ult(b.const(i, len(degree)), degree)
        dirty = b.any_bits(p.clean(left))
        sign = b.band(active, b.bnot(dirty) if left else dirty)
        c.z(sign)
    b.uncompute()


@dataclass
class Registers:
    x: tuple
    y: tuple
    active: tuple
    alpha: tuple
    beta: tuple
    degree: tuple
    slots: tuple
    d: int
    width: int
    xt: tuple = ()
    yt: tuple = ()


class Program:
    """Gate blocks plus a public call sequence. All inverses are physical.

    An optional mass program is a Boolean XOR and is its own inverse.
    Its extra wires are disjoint from the rest of the compiler's scratch.
    """
    def __init__(self, regs, blocks, work, multipole, rounds, bits, frac, network, wedge):
        self.regs = regs
        self.blocks = MappingProxyType({name: tuple(gates) for name, gates in blocks.items()})
        self.core_width = work
        self.multipole = multipole
        self.rounds = rounds
        self.bits = bits
        self.frac = frac
        self.network = network
        self.wedge = wedge
        self.qubit_count = work + (multipole.qubit_count-multipole.data_width if multipole else 0)
        self.schedule = (
            ("mass", "prefix", "wedge", "right", "-left")
            + ("reflect_l", "left", "-right", "reflect_r", "right", "-left")*rounds
            + ("swap", "-wedge", "-prefix", "-mass")
        )
        self.histograms = {name: Counter((g.op, g.angle) for g in gates)
                           for name, gates in self.blocks.items()}
        if multipole:
            self.histograms["mass"] = Counter({(op, None): n
                                               for op, n in multipole.gate_counts().items()})

    def ir(self, name):
        if name.lstrip("-") == "mass" and self.multipole:
            plan = self.multipole
            delta = self.core_width-plan.data_width
            for g in plan.iter_gates():
                yield Gate(g.op, tuple(i if i < plan.data_width else i+delta for i in g.wires))
        elif name.startswith("-"):
            for g in reversed(self.blocks[name[1:]]):
                yield g if g.op in {"x", "z", "h", "cx", "ccx"} else g.inverse()
        else:
            yield from self.blocks[name]

    def lower(self, tolerance=1e-9, *, synthesizer=None):
        return FiniteExterior(self, synthesizer or GridSynthesizer(tolerance))


class FiniteExterior:
    """Exact finite word counts and lazy Clifford+T iterator, including cleanup."""
    def __init__(self, program, synthesizer):
        self.program = program
        self.synthesizer = synthesizer
        self.gate_counts = Counter()
        self.block_counts = {}
        self.rotation_matrices = {}
        self.rotation_counts = Counter()
        self.records = {}
        self.synthesis_bound = 0.
        self.qubit_count = program.qubit_count
        self.aux = None
        self.ir_count = 0
        for name, copies in Counter(program.schedule).items():
            counts = Counter()
            for (op, angle), count in program.histograms[name.lstrip("-")].items():
                self.ir_count += copies*count
                if op == "ccx":
                    counts.update({k: n*count for k, n in Counter(g.op for g in CCX_WORD).items()})
                elif op in ("cry", "ry"):
                    phi = -angle if name.startswith("-") else angle
                    if phi not in self.records:
                        rec = synthesizer.synthesize(phi)
                        if rec.angle != phi:
                            raise ValueError("synthesis record has the wrong target angle")
                        self.records[phi] = rec
                    rec = self.records[phi]
                    self.rotation_counts[phi] += copies*count
                    self.rotation_matrices[phi] = rec.active_matrix
                    self.synthesis_bound += copies*count*rec.operator_error
                    counts.update({k: n*count for k, n in rec.gate_counts.items()})
                    if op == "ry":
                        self.aux = program.qubit_count
                        self.qubit_count = program.qubit_count+1
                        counts["x"] += 2*count
                elif op in {"x", "z", "cx", "h", "s", "sdg", "t", "tdg"}:
                    counts[op] += count
                else:
                    raise ValueError(f"unlowered instruction {op}")
            self.block_counts[name] = counts
            self.gate_counts.update({k: n*copies for k, n in counts.items()})
        for phi, rec in self.records.items():
            if phi <= 0:
                continue
            adjoint = tuple(g.inverse() for g in reversed(rec.controlled_word))
            if -phi not in self.records or self.records[-phi].controlled_word != adjoint:
                raise ValueError("rotation inverse must be the actual adjoint word")
        self.records = MappingProxyType(self.records)
        self.rotation_counts = MappingProxyType(self.rotation_counts)

    def error_budget(self):
        """Uniform error bound on clean inputs, with exact emitted-word checks.

        The arithmetic proof (docs/qft/compiler/exterior-compiler.md) requires the default
        mass guard bits. A custom coarser run can still be simulated.
        """
        if __package__:
            from .exterior_certificate import certified_error
        else:
            from exterior_certificate import certified_error
        p = self.program
        k, d = len(p.regs.slots), p.regs.d
        if p.frac < p.bits+2*d+2:
            raise ValueError("error bound requires at least b+2d+2 mass bits")
        arithmetic = Fraction(3*k*(d+1)*(8*p.rounds+2)+p.wedge.rounded_rotations,
                              1 << p.bits)
        # pi is the only non-dyadic constant passed through binary64, with
        # exact binary rescaling. Charge a conservative extra ulp per use.
        synthesis = sum(n*(certified_error(self.records[a])+Fraction(1, 1 << 51))
                        for a, n in self.rotation_counts.items())
        return dict(arithmetic=arithmetic, synthesis=synthesis, total=arithmetic+synthesis)

    def iter_gates(self, *, adjoint=False):
        order = self.program.schedule
        if adjoint:
            order = tuple(n[1:] if n.startswith("-") else "-"+n for n in reversed(order))
        for name in order:
            for g in self.program.ir(name):
                if g.op in ("ry", "cry"):
                    w = self.records[g.angle].controlled_word
                    ids = g.wires if g.op == "cry" else (self.aux,)+g.wires
                    if g.op == "ry":
                        yield Gate("x", (self.aux,))
                elif g.op == "ccx":
                    w, ids = CCX_WORD, g.wires
                else:
                    yield g
                    continue
                for local in w:
                    yield Gate(local.op, tuple(ids[i] for i in local.wires))
                if g.op == "ry":
                    yield Gate("x", (self.aux,))

    def report(self):
        calls = Counter(self.program.schedule)
        costs = Counter()
        for n, count in calls.items():
            costs[n.lstrip("-")] += count*self.block_counts[n].total()
        return dict(qubits=self.qubit_count, elementary=self.gate_counts.total(),
                    t=self.gate_counts["t"]+self.gate_counts["tdg"],
                    ir=self.ir_count, by_block=dict(costs), rounds=self.program.rounds,
                    rotations=sum(self.rotation_counts.values()),
                    synthesis_bound=self.synthesis_bound)


def compile_exterior(capacity, coordinate_bits, *, star=False, bits=8, mass_bits=None,
                     lookup="auto", mass_method="auto"):
    """Generate an in-place, padded exterior transform with all controls live.

    Supply K x nodes, K-int(star) y nodes, active x count k, degree v<=k,
    v sorted occupied y labels followed by zero slots. Star is 2**d, last.
    Strict interlacing applies on the live prefixes. All other wires are zero.
    The inverse is supplied by the adjoint of the compiled program.
    """
    k, d = capacity, coordinate_bits
    frac = max(bits+2*d+2, 8) if mass_bits is None else mass_bits
    if k < 1 or d < 1 or not 1 <= bits <= 48 or frac < 2*d:
        raise ValueError("positive capacity, 1..48 angle bits and at least 2d mass bits required")
    if lookup not in ("auto", "network", "scan") or mass_method not in ("auto", "direct", "multipole"):
        raise ValueError("unknown compilation strategy")
    if k > 4 and (lookup == "scan" or mass_method == "direct"):
        raise ValueError("quadratic backends restricted to constant-size base cases")
    network = lookup == "network" or k > 4
    multi = mass_method == "multipole" or k > 4
    c = Circuit()
    blocks = {}
    def save(name):
        blocks[name] = tuple(c.gates)
        c.gates.clear()

    # The first physical wires exactly match the multipole program's I/O.
    x = _words(c, k, d, "x")
    y = _words(c, k-int(star), d, "y")
    active = c.allocate(k.bit_length(), "active")
    mw = frac+2*d+1
    alpha, beta = _words(c, k, mw, "alpha2"), _words(c, len(y), mw, "beta2")
    desc = _descriptors(d, star)
    term_bits = (len(desc)-1).bit_length()
    rounds = 4*(1 << term_bits)
    degree = c.allocate(k.bit_length(), "degree")
    slots = tuple(Particle(c.allocate(d+1, "row"), c.allocate(d+1, "slot"),
                           c.allocate(term_bits, "term"), *c.allocate(3, "flags"))
                  for _ in range(k))
    regs = Registers(x, y, active, alpha, beta, degree, slots, d, mw+k.bit_length())
    plan = None
    if multi:
        plan = mass_plan(k, d, bits=frac, star=star, padded=True)
    else:
        masses(c, x, y, alpha, beta, bits=frac, active=active, method="direct")
        save("mass")
    regs.xt = _prefix_table(c, x, alpha, d, regs.width)
    regs.yt = _prefix_table(c, y, beta, d, regs.width)
    save("prefix")
    report = antisymmetrize(c, [p.y for p in slots], degree, bits=bits)
    save("wedge")
    for left, name in ((False, "right"), (True, "left")):
        _prepare(c, regs, desc, left, network, bits, frac, rounds)
        save(name)
        _reflect(c, slots, degree, left)
        save("reflect_"+name[0])
    for p in slots:
        for a, b in zip(p.x, p.y):
            c.swap(a, b)
    save("swap")
    return Program(regs, blocks, c.qubit_count, plan, rounds, bits, frac, network, report)


def compile_for_error(capacity, coordinate_bits, error, *, star=False):
    """Compile and check a worst-case clean-input isometry error target.

    Uses an arithmetic allowance of half the budget. Raises if this
    executable's angle width or finite synthesis fails to meet the target.
    """
    k, d, goal = capacity, coordinate_bits, Fraction(error)
    if k < 1 or d < 1 or not 0 < goal <= 1:
        raise ValueError("require positive dimensions and 0 < error <= 1")
    t = 4 << (len(_descriptors(d, star))-1).bit_length()
    multiplier = 3*k*(d+1)*(8*t+2)+k*k.bit_length()
    b = 1
    while multiplier*2 > goal*(1 << b):
        b += 1
        if b > 48:
            raise ValueError("target exceeds the executable 48-bit angle limit")
    p = compile_exterior(k, d, star=star, bits=b)
    count = sum(n for name in p.schedule
                for (op, _), n in p.histograms[name.lstrip("-")].items()
                if op in ("ry", "cry"))
    f = p.lower(tolerance=min(1e-9, float(goal/(4*max(1, count)))))
    if f.error_budget()["total"] > goal:
        raise ArithmeticError("finite exterior circuit exceeds the requested error")
    return f
