"""Analytical logical allocation for the paper's one-column Fourier base.

See hexagon/grid.tex (cut), circuits.tex (moments, prefix registers) and
data/qft_d5/model.md (word sizes). The proof split M=2**70 reaches only
this base for n up to a million. This is one serial space plan for the
existing PaperCall graph, not an optimized circuit or a native whole-graph
QubitCount. No hardware overhead, classical masks or synthesis factories.
"""
from fractions import Fraction
from functools import lru_cache

from ..exterior_resources import precision
from .benchmark import qubits
from .boundary import ScanStep, SortedCopy
from .paper import Angle, Cauchy, ExpMass, Join
from .paper_arithmetic import AtanSeries, MultiplyAdd, Quotient


@lru_cache(maxsize=512)
def join_space(join):
    """One sorted copy, with every scan tape retained through use."""
    size = 1 << (join.records-1).bit_length()
    sort = SortedCopy(size, join.width, compact=True)
    return qubits(sort)+16*size*qubits(ScanStep(join.width))


def exp_space(exp):
    """Keep one numerator per Horner step, reusing the two clean oracles."""
    (mul, count), (div, _) = exp.operations()
    # Inputs/result ports of one multiply or divide include its own
    # coefficient or denominator. Allow separate storage for the initial
    # coefficient and every successive numerator through output copying.
    return sum(exp.widths.values())+(count//2+1)*mul.w+max(qubits(mul), qubits(div))


def angle_space(angle):
    """Series history and a serial workspace for ratio, root and finish."""
    r = angle.bits+8
    series = AtanSeries(r)
    (mul, _), (div, _), *_ = series.operations()
    value = r+2
    # The product and short quotient survive until the reverse Horner
    # sweep. Also keep each updated value. A width-value ripple suffices
    # to subtract the public coefficient and reverse the operation.
    history = r*(mul.w+2*value)
    atan = history+sum(series.widths.values())+max(qubits(mul), qubits(div), value)
    span = max(angle.w+2*r+4, mul.w+angle.kick)
    # At full setup width reserve a restoring trial per bit for the
    # division or digit-by-digit square root. Each root trial also fits
    # the subtract/mux tape of one quotient trial. Keep ratio, root,
    # reduced pair, their squares and two final adjustment words.
    setup = max(qubits(Quotient(span, span)), qubits(MultiplyAdd(span, span)))
    return sum(angle.widths.values())+8*span+max(setup, atan)


def moment_space(k, d, p):
    """Process a single offset at one width. The last width is largest."""
    level, f, g = d-2, (2*k).bit_length(), p.bit_length()
    records = 4*k
    join = join_space(Join(records, 4*d+2*f+12))
    # Per sorted slot keep a power and one segmented sum for every
    # i=0..p, using U_i=i*level+f+4. Compute prefix[i] into fresh
    # storage by masked copy of the preceding prefix and in-place add.
    # The adder carries are recycled. The reverse scan erases each sum.
    vector = level*p*(p+1)//2+(p+1)*(f+4)
    powers = 2*records*vector
    # One request at a time. Keep the signed numerators and quotients
    # of the Horner recurrence at V_i=U_i+p+g+6 and the product and
    # quotient of the logarithm series. Copy each box answer before
    # reversal. A short-divisor long division does V trials at divisor
    # width, retaining differences and muxes like Quotient.
    v = p*level+f+4+p+g+6
    divisor = level+4+g+1
    acc = p+2*(level+5)+6
    history = 2*(vector-f-4+p*(p+g+6))+2*p*acc
    work = max(qubits(MultiplyAdd(v, level+2)), qubits(MultiplyAdd(v, g)),
               v*(6*divisor+1), qubits(Quotient(acc, acc)))
    return join+powers+history+work+records*v


def estimate(root):
    """Stage estimates include common storage and are mutually exclusive."""
    if root.call.op != "F" or root.node[0] or root.call.b <= 1:
        raise ValueError("requires a nontrivial one-column PaperCall base")
    (cell, copies), (matching, _) = root.local()
    n = root.call.b
    assert isinstance(cell, Cauchy) and copies == n*n and isinstance(matching, Join)
    k, d = cell.k, cell.d
    spec = precision(k, d, Fraction(1, 1 << cell.error_bits))
    ops = tuple(child for child, _ in cell.operations())
    exp = next(x for x in ops if isinstance(x, ExpMass))
    angles = [x for x in ops if isinstance(x, Angle)]
    gradient = max(x.kick for x in angles)
    # One-line data and both output words, two partner and absolute
    # coordinate arrays, three current diagram row-length arrays and
    # shared gradient. Only the current cut and current cell are live.
    ports = sum(root.widths.values())+2*n*3*d+3*n*d+gradient
    # Reserve a mass and a log per endpoint, the complete pair of prefix
    # tables and a pair of descriptor records and requests per particle.
    width = spec.mass_bits+2*d+k.bit_length()+2+4*d+16
    table = 2*k*(sum(exp.widths.values())+(d+1)*width)
    held = sum(cell.widths.values())+table+4*k*width
    # A lookup join stays live through its consuming angle. Process
    # depth layers, slots, rounds, cells and matching joins serially.
    read = max(join_space(x) for x in ops if isinstance(x, Join))
    stages = dict(matching=join_space(matching),
                  moments=held+moment_space(k, d, spec.order),
                  exponential=held+exp_space(exp),
                  launch=held+read+max(map(angle_space, angles)))
    peak = max(stages, key=stages.get)
    return dict(qubits=ports+stages[peak], peak_stage=peak, resident_qubits=ports,
                **{key+"_qubits": ports+value for key, value in stages.items()})
