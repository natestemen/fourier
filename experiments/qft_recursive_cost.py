"""Top-down slot allocation and bottom-up prices for F, P, G and B.

All gate figures are circuit budgets. The scope of the paper and finite
kernel choices is described in data/qft_recursive/README.md.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache

from . import qft_grid as packed, qft_recursive_kernels as local
from .direct_qft_precision_schedule import ceil_log2
from .qft_recursive_kernels import Fee, join, logic
from .qft_recursive_grid import grid, support
from .qft_recursive_plan import corner_cap, tree
from .qft_recursion import allowance
from .slab_crossover import digit_angles

TARGET = Fraction(1, 1000)
GRADIENT = TARGET/7
ROOT = 4*TARGET/7
TAIL = 2*TARGET/7


def digits(node):
    """Uniform rotation slots across all extractions, including their inverses."""
    return sum(count*digit_angles(c.b) for c, count in node.children if c.op == "F")


def exchange_counts(ex):
    """Slot counts for the primary and every active exchange."""
    copies = len(ex.pieces)
    if ex.adjacent:
        return 0, ex.rectangles, 4*ex.width*copies*ex.ordinary.blocks
    ribbons = ex.ordinary.ribbons+copies*ex.active.ribbons
    visits = ex.ordinary.visits*ex.ordinary.slots+copies*ex.active.visits*ex.active.slots
    # Per exceptional tie, compress/expand real pieces on the outer
    # boundary and expand/recompress at the cut. Never expand virtual strips.
    deletions = 2*visits+4*ex.width*copies*ex.ordinary.blocks
    return ribbons, ex.rectangles, deletions


def slots(node):
    """Units for distributing the non-root error. An F leaf is one weighted slot."""
    if node.call.op == "F":
        return allowance(node.call.b)
    if node.exchange:
        return sum(exchange_counts(node.exchange))+digits(node)+node.switches
    return node.switches


def allocate(nodes):
    """One gradient for the whole tree. No favorable-size average or cutoff loss."""
    if nodes[0][0].terminal:
        raise ValueError("a comparison needs a genuine grid at the root")
    units = sum(slots(node)*count for node, count in nodes[1:])
    return TAIL/units


def layout_fee(records, events, k, d):
    """Read-only schedules, movable strip banks, reversal, and idle events."""
    # Root and internal union discovery, ordered gather and payload return.
    width = 16*d
    bank = 4*records+events
    circuit = local.route(bank, events, 4*k+1, width)
    schedule = 32*join(records+events, width)
    return logic(circuit+schedule)


@lru_cache(maxsize=16384)
def merge_fee(merge, d, unit, paper):
    """Public fixed strip order. No virtual recursion in this routine."""
    exterior = Fee()
    sizes = Counter()
    for capacity, multiplicity in merge.pairs():
        sizes[capacity] += multiplicity
    assert sum(sizes.values()) == merge.ribbons
    for k, count in sizes.items():
        exterior += count*(local.kernel(k, d, unit, paper)+local.conversion(k, d, paper))
    # Pad each band independently. Within a merge, one orientation per
    # key suffices, even if empty. Reserve the larger directional charge.
    strips = Fee()
    for h, v, x, y in merge.bands:
        costs = [count*length*local.strip_step(min(merge.cap, length), d, unit, paper)
                 for count, length in ((h, x), (v, y)) if count]
        if costs:
            strips += Fee(*(max(getattr(f, a) for f in costs) for a in vars(strips)))
    # Compact by prefix, scatter by rank and return the immutable schedule.
    # Each crossing acts directly on the two fixed ports, including blanks.
    scatter = 8*join(2*merge.slots, 12*d)
    if not paper:
        scatter = min(scatter, 128*d*merge.slots**2)
    return exterior+merge.visits*(2*strips+logic(scatter))


def extract(node, d, paper):
    """Local shape, index, sorted interval, and matching controls for each rank."""
    b = node.call.b
    calls = sum(count for c, count in node.children if c.op == "F")
    base = 24*join(4*b, 12*d)
    network = (calls+4)*base
    if paper:
        return logic(network)
    w = node.exchange.width
    # No pending edges inside a skew action. Select in the full word
    # but only transfer the requested rank slot, then clear its controls.
    reads = sum(count*support(b, c.b, d) for c, count in node.children if c.op == "F")
    seeds = 256*d*w*w*node.exchange.ordinary.blocks*(1+len(node.exchange.pieces))
    return logic(min(network, reads+seeds+128*d*b*b))


def exchange_parts(node, unit, paper):
    """One stable exchange excluding its Fourier and permutation descendants."""
    ex, n = node.exchange, node.call.area
    d = (2*n+2).bit_length()
    precision = max(16, ceil_log2(4/unit))
    yield "index", extract(node, d, paper)+local.uniform(digits(node), d, precision)
    if ex.adjacent:
        # Leave the words expanded. Rotate an interval to the front from its
        # coherent start, and restore it before changing the description.
        # Each pair's immutable keys select its adjacent gate at i+j.
        b = node.call.b
        rounds = 2*ex.ordinary.blocks-2
        ladder = logic(rounds*32*b*d*d+16*ex.ladder*d)
    yield "ordinary", ladder if ex.adjacent else merge_fee(ex.ordinary, d, unit, paper)
    if not ex.pieces:
        return
    copies = len(ex.pieces)
    yield "active", copies*(ladder if ex.adjacent else merge_fee(ex.active, d, unit, paper))
    k = corner_cap(n)
    cell = local.kernel(k, d, unit, paper)+local.conversion(k, d, paper)
    # V_AB^dagger and V_BA. Column labels and the suffix are on fixed
    # wires. Additional vertex transport never calls another exterior.
    yield "virtual", ex.rectangles*(cell+logic(512*d*k))
    boxes = ex.width*ex.ordinary.blocks
    yield "virtual", (copies*4*boxes)*local.strip_step(min(ex.z, ex.width), d, unit, paper)
    # Build and erase suffix, compute active lengths, transpose parity,
    # pending sign and permutation. Transpose twice including both signs.
    control = copies*(16*join(4*boxes, 12*d)+256*ex.ell*k*d)
    control += 64*d*ex.ell*sum(ex.pieces)
    yield "virtual", logic(control)


def paper_grid(node, tol, paper=True):
    """Near-linear local primitives in the two Fourier regions, without children."""
    n, m = node.call.b, node.chunks
    k, d = corner_cap(n), (2*n+2).bit_length()
    # Per ordered block pair, strict and weak triangles together cost
    # <= 4|Y|+2|X|. Two boundaries per region and two axes.
    cells, deletions = 6*m*n, 8*n
    uniforms = digits(node)+4*n*n.bit_length()
    unit = tol/(cells+deletions+uniforms)
    rotation = max(16, ceil_log2(4/unit))
    cell = local.kernel(k, d, unit, paper)+local.conversion(k, d, True)
    # Public variants are fixed by the region. The leaf can be a move,
    # a cell with vertex transport, or idle. Charge both at every clock step.
    events = 3*cells+4*n
    body = events*(cell+logic(256*k*d))+deletions*local.strip_step(k, d, unit, paper)
    body += local.uniform(uniforms, d, rotation)+extract(node, d, True)
    body += layout_fee(8*n+cells, events+deletions, k, d)
    # Boundary joins and signed shuffles on occupied records.
    body += logic((512+64*n.bit_length())*join(8*n+cells, 16*d))
    return body


def parts(node, unit, paper, root=False, *, include_grid=True):
    call = node.call
    b, n = call.b, call.area
    if call.op == "F":
        tol = ROOT if root else slots(node)*unit
        if node.terminal:
            c = packed.child(b, tol)
            yield "induction", Fee(c.total, 7*c.total+2*c.controlled_h,
                                   64*c.total+c.lookup_cx+c.controlled_h, c.bits)
        else:
            if include_grid:
                cost = paper_grid(node, tol, paper) if paper else grid(b, node.chunks, tol)[0]
                yield "root" if root else "inner_grid", cost
            if not root:
                # Invert the extraction's rank digits, mask tails and return
                # variable-sized one-line I/O. Erase only after the subcall.
                s = b.bit_length()+2
                change = 32*(s+1)*join(4*b, 8*s) if paper else s*b*(16*b+1000)
                yield "index", logic(change)
        return
    if node.switches:
        precision = max(16, ceil_log2(4/unit))
        yield "young", node.switches*local.generator(n, precision, paper)
    if call.op == "P":
        yield "controls", local.action_controls(call, node.terminal, paper)
        if not node.terminal:
            yield "controls", local.benes_pad(b, n, paper)
    if node.exchange:
        yield from exchange_parts(node, unit, paper)


@lru_cache(maxsize=256)
def preparation(bits):
    gate, cx = packed.gradient_counts(bits, packed.EPS)
    # Grid synthesis can return different certified words on different
    # runs. Quote a stable per-wire allowance, checked after synthesis.
    reserve = 256*(bits+2)
    if gate.t_count > reserve:
        raise ArithmeticError("certified gradient exceeded its T allowance")
    return Fee(0, reserve, cx, bits)


def price(n, policy, *, paper=False, synthesize=True):
    """Price the complete call multiset at one common clean-operator budget."""
    if not isinstance(paper, bool) and paper not in ("series_short", *local.d5.MODES):
        raise ValueError("unknown recursive kernel")
    backend = ("series" if paper else "packed") if isinstance(paper, bool) else paper
    nodes = list(tree(n, policy))
    unit = allocate(nodes)
    counts, sums = Counter(), Counter()
    max_layers = {nodes[0][0].call: 1}
    aggregate = Fee()
    for i, (node, count) in enumerate(nodes):
        call = node.call
        counts[call.op+("_leaf" if node.terminal else "_split")] += count
        counts["switches"] += node.switches*count
        if node.exchange:
            ex = node.exchange
            counts["extremes"] += len(ex.pieces)*count
            for key, size in zip(("ribbons", "rectangles", "deletions"), exchange_counts(ex), strict=True):
                counts[key] += count*size
        for child, _ in node.children:
            depth = max_layers[call]+int(child.op == "F" and call.op in ("F", "B"))
            max_layers[child] = max(max_layers.get(child, 0), depth)
        for key, fee in parts(node, unit, paper, i == 0):
            aggregate += count*fee
            sums[key] += count*fee.gates
    assert aggregate.gates == sum(sums.values())
    if synthesize:
        aggregate += preparation(aggregate.bits)
    root = nodes[0][0]
    info = {} if paper else grid(n, root.chunks, ROOT)[1]
    keys = ("root", "inner_grid", "induction", "young", "controls", "ordinary",
            "active", "virtual", "index")
    metrics = ("F_split", "P_split", "G_split", "B_split", "F_leaf", "P_leaf",
               "G_leaf", "B_leaf", "switches", "ribbons", "extremes", "rectangles", "deletions")
    return dict(n=n, kernel=backend, **vars(policy),
                chunks=root.chunks, block=info.get("block", 0), moves=info.get("moves", 0), nodes=len(nodes),
                fourier_chain=max(max_layers.values()), **{k: counts[k] for k in metrics},
                **{k: sums[k] for k in keys}, tail_units=int(TAIL/unit),
                gradient_bits=aggregate.bits+2, toffoli_class=aggregate.gates,
                t_budget=aggregate.t, two_qubit_budget=aggregate.two, synthesized=int(synthesize))
