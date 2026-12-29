"""Price the paper's recursive schedule using Qualtran's QECGatesCost and RRZ v1.0.0."""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from qualtran.resource_counting import QECGatesCost, get_cost_value

from .benchmark import DATA, save, upstream
from .paper import ArithmeticAllowance, Join, PaperCall, Region
from .paper_plan import EPS_BITS, PROOF_M, call_bits, expand, plan
from .plot import read_costs
from .resources import toffoli_class

TRIAL_M = 256
OUTPUT = DATA / "qft_paper"


class CostCache(dict):
    """Keep subproblem totals without retaining their private routing schedules."""
    def __setitem__(self, key, value):
        if isinstance(key, (Join, Region, ArithmeticAllowance)):
            return
        if isinstance(key, PaperCall):
            # Avoid keeping all the cached properties on the expanded node.
            key = PaperCall(key.call, key.m, key.bits)
        super().__setitem__(key, value)


def weight(c):
    """Equation (weights). Only used as a diagnostic, never to price a node."""
    if c.op == "F":
        return 4*c.b**1.5
    return c.area**.3*c.b**1.2 / {"P": 1, "G": 20, "B": 100}[c.op]


def price(n, m=PROOF_M, *, operator=False):
    order, counts, depth = plan(n, m)
    calls = sum(counts.values())
    bits = EPS_BITS+(calls-1).bit_length() if operator else call_bits(n, calls, m)
    root = PaperCall(order[-1], m, bits)
    cache = CostCache()
    cost_key = QECGatesCost()
    # Independently reconcile costs by where in the recursion they were incurred.
    local = Counter()
    visits = Counter()
    contraction = largest = ties = 0
    for c in order:
        node = PaperCall(c, m, bits)
        gc = get_cost_value(node, cost_key, costs_cache=cache)
        children, _, _, ex = expand(c, m)
        key = c.op+("_split" if children else "_base")
        visits[key] += counts[c]
        child_cost = sum(t*toffoli_class(cache[PaperCall(k, m, bits)]) for k, t in children)
        fee = toffoli_class(gc)-child_cost
        assert fee >= 0
        local[key] += counts[c]*fee
        fraction = sum(t*weight(k) for k, t in children)/weight(c)
        contraction = max(contraction, fraction)
        largest = max(largest, node.slot_bits)
        if ex:
            ties += counts[c]*len(ex.pieces)
    gc = cache[root]
    total = toffoli_class(gc)
    assert sum(local.values()) == total and gc.t == gc.rotation == 0
    assert m != PROOF_M or contraction <= 39/40
    d = 12+n.bit_length()
    keys = [op+bound for op in "FPGB" for bound in ("_split", "_base")]
    return dict(n=n, m=m, allocation="operator" if operator else "paper", D=d,
                call_bits=bits, max_slot_bits=largest, unique_calls=len(order), calls=calls,
                f_depth=depth, max_child_weight=contraction, extreme_ties=ties,
                **{key+"_calls": visits[key] for key in keys},
                **{key+"_class": local[key] for key in keys},
                ands=gc.and_bloq, cswap=gc.cswap, allowance_class=gc.toffoli,
                total_class=total, normalized=total/(n**1.5*d**5))


def compare(verify):
    refs = [(n, ref) for n, _, ref in read_costs(False)]
    refs.extend((n, None) for n in (TRIAL_M-1, TRIAL_M, *(10**e for e in range(9, 13))))
    for n, ref in sorted(refs):
        if verify or ref is None:
            live = upstream(n)["toffoli_class"]
            if ref is not None and live != ref:
                raise ValueError(f"RRZ drift at n={n}: {ref} -> {live}")
            ref = live
        for m in (PROOF_M, TRIAL_M):
            for operator in (True, False):
                row = price(n, m, operator=operator)
                yield dict(**row, rrz_class=ref, over_rrz=row["total_class"]/ref)


def scaling():
    """Include off-power samples and the last base before each Fourier split."""
    sizes = {2**e for e in range(20, 151, 5)}
    sizes.update(3*2**(e-1) for e in range(70, 150, 10))
    sizes.update((PROOF_M-1, PROOF_M**2-1))
    sizes.update(2**e for e in (155, 160, 170, 180))
    for n in sorted(sizes):
        yield price(n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-rrz", action="store_true", help="Re-run RRZ at each plotted n")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if version("qualtran") != "0.7.0" or version("snqft-resources") != "1.0.0":
        raise RuntimeError("use the pinned RRZ v1.0.0 environment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("comparison", compare(args.verify_rrz)), ("scaling", scaling())]:
        path = args.output_dir / (name+".csv")
        save(path, list(rows))
        print(path, flush=True)


if __name__ == "__main__":
    main()
