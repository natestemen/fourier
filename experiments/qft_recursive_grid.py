"""Finite grid without any F or P descendant. See data/qft_recursive/README.md."""
from functools import lru_cache

from . import qft_grid as packed
from .qft_recursive_kernels import Fee, logic
from .slab_crossover import ranked_caps


def support(n, v, s):
    """Axis gather, selected shape/seed data, supported action and ranks."""
    return s*(64*n*v+96*v*v)


def transfers(n, chunks, s):
    w = (n+chunks-1)//chunks
    descriptors = chunks*w.bit_length()
    return (12*s*n*n + 2*chunks*256*s*w*w + 2*32*s*(n*n+descriptors**2)
            + 4*support(n, n, s) + 8*chunks*support(n, w, s)
            + 4*chunks*sum(support(n, v, s) for v in ranked_caps(w)))


def boundary(n, c):
    """Odd-even sorts with saved comparisons. Strip scans use fresh words."""
    s, k = n.bit_length()+2, c.mode_cap
    ell = (8*n-1).bit_length()
    records = 1 << ell
    comparisons = records*ell*(ell-1)//4+records-1
    scans = 512*s*(48*comparisons+80*records)
    strips = 2000*s*(c.steps*k+c.steps//2*k)
    # Retain the toggle-list merge budget in elementary gates.
    return scans+strips, 10000*s*c.runs*k*(1+k.bit_length())


@lru_cache(maxsize=8192)
def grid(n, chunks, tol):
    """Choose a clock and charge the local operations exactly once."""
    eps = 4*tol
    g, c = packed._schedule(n, chunks, eps)
    k, d, b, s = c.mode_cap, c.bits, c.angle_bits, n.bit_length()+2
    star = packed.tabs.star(n, k, d, b, retain=True)
    _, q, moves, ticks, route, clock, geometry = packed._layout(n, chunks, star, True, None, eps)
    walks = packed.walk.cost(k, d, q, b)
    strips = packed.tabs.signed_grid(g, c, retain=True)
    _, placements, adapters = packed.boundaries(g, c)
    positions, toggle = boundary(n, c)
    directory = 256*s*n*n
    scan = ticks*packed.decoder(n, moves, True)[0]
    # Preserve old elementary accounts only where we have no replacement.
    clock -= 20000*s*n*n
    launches = c.uniform*(packed.sw.kickback_cost(b).total+500*s+4*(b+1))
    assert min(clock, geometry, route, toggle, launches) >= 0
    residual = clock+geometry+route+toggle+launches
    transfer = transfers(n, chunks, s)
    body = logic(positions+placements+adapters+directory+transfer)
    body += Fee(scan, 4*scan, 32*scan)
    body += Fee(residual//15, residual, residual)
    body += ticks*Fee(star.toffoli+walks.toffoli, star.t+walks.t_count,
                      star.two_qubit+walks.two_qubit, b)
    body += Fee(strips.toffoli, strips.t, strips.two_qubit)
    info = dict(block=q, moves=moves, ticks=ticks, grid_bits=b,
                star_walk_qubits=star.qubits+walks.qubits, signed_qubits=strips.qubits,
                frontier_qubits=packed.sw.dynamic_cost(n).persistent_bits,
                star=ticks*star.toffoli, walk=ticks*walks.toffoli, signed=strips.toffoli,
                positions=positions, directory=directory, transfer=transfer,
                placements=placements, adapters=adapters, decoder=scan,
                residual_class=residual//15, routing_ct=route, geometry_ct=geometry,
                clock_ct=clock, toggle_ct=toggle, launches_ct=launches)
    return body, info
