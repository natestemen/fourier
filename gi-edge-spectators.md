# Fill the doubled point-score code with spectator registers

The [two-copy score encoder](gi-edge-score-encoder.md#keeping-the-absolute-coordinate)
retains the absolute coordinate \(x\), but uses only basis pairs
\((x,xh_u)\). One can use **every** physical basis pair and preserve the
same logical action, making \(2m!\) disjoint copies of the code. This
improves the unconditional bias of this particular readout by \(2m!\).
It also reveals an exact limitation: once the relative flip bit is
dephased, the data contain precisely *one* hidden copy and a maximally
mixed spectator.

## All pairs have the right coordinates

Write \(N=m!\), \(G=S_m\wr C_2\), \(d=2N^2\), and
\(h_u=(u,u^{-1},1)\). For a pair of physical basis labels \((x,z)\),
form the **absolute relative coordinate** \(\eta=zx^{-1}=(v,g,c)\).
Let \(u\) be the parameter of \(x^{-1}h_v x=h_u\).
The coordinates \((x,u,g,c)\) range independently over
\(G\times S_m\times S_m\times\{0,1\}\). Indeed, given these four
values, recover \(v\) from \(xh_ux^{-1}=h_v\), set
\(\eta=(v,g,c)\), and output \(z=\eta x\). No orbit search, codebook,
or condition on permutation cycles is needed. All of this is reversible
with polynomially many elementary gates.

Dephase \(c\) (measure and retain it, accepting either outcome).
Right-multiplying just one physical register by \(h_s\) changes \(c\)
and therefore vanishes in the dephased operator. Under simultaneous
right multiplication, \(\eta\) is fixed and
\[
       (x,u,g,c)\longmapsto(xh_s, su^{-1}s,g,c).
\]
In particular \(g,c\) are genuine spectators of this surviving term,
regardless of the choices of \(x,u\). Dephasing only \(c\), not \(x\)
or \(u\), is enough.

## Exact readout probabilities

Let \(r=m-1\), \(P=(I-\mathbf1\mathbf1^*/m)^{\otimes2}\) on the two
vertex registers, and \(L_s|i,j\rangle=|s^{-1}(j),s(i)\rangle\).
In each \((g,c)\) fiber, decode the \(u\) register with the efficient
centered score isometry from the [encoder](gi-edge-score-encoder.md).
Conjugating its permutation amplitudes by \(u\mapsto su^{-1}s\) acts
as \(L_s\) on the two vertex registers. The physical pullback in every
fiber is thus the same *unnormalized* operator
\[
       [I\otimes P+R_{h_s}\otimes L_sP]/d^2 .
\]
On null only the first term remains. Consequently the flag, with all
\(2N\) fibers used, has probability \(r^2/N\) on either promise.
Read the signed degree-\(m\) class filter on \(x\): on plus keep the
logical edge, on minus replace its destination by a uniform different
vertex, and on zero or decode failure return a uniform pair. Each
fiber has the single-spectator signed bias derived in the encoder note.
Including *all* branches and spectators gives
\[
      \delta_{\rm full}
       =2N\frac{b_m(m-2)}{2d}
       =\frac{b_m(m-2)}{2N},\qquad
       b_m=\frac{1}{N^2}\sum_{\lambda\vdash m}d_\lambda^3 .
\]
The same circuit is used independently of the hidden permutation.
For \(m=3\), \(b_m=5/18\), the flag is \(2/3\), and the excess
accuracy is \(5/216\), up from \(5/2592\) with only one spectator
fiber's worth of data. One trial costs polynomially many gates; even
synthesis errors much smaller than this tiny advantage require only
\(O(m\log(m+1))\) precision bits. Since \(b_m\le N^{-1/2}\), the
new unconditional advantage is only \(O(m/N^{3/2})\). It is not
competitive with the [optimal one-copy predictor](gi-edge-benchmark.md).

## Why the chart cannot beat the one-copy optimum

This limitation holds for **any** subsequent readout, not just the score
encoder. Before the logical reencoding, use coordinates \((x,\eta)\)
and dephase the relative flip. Of the four terms in the physical density
matrix \(d^{-2}(I+R_{h_s})^{\otimes2}\), only the identity and simultaneous
flip survive. Simultaneous right multiplication fixes \(\eta\) pointwise.
The resulting state in these coordinates is *exactly*
\[
                 \rho_s\otimes I_d/d .
\]
On null it is \((I_d/d)^{\otimes2}\). Thus one supplied copy and fresh
input-independent randomness simulate the entire dephased experiment,
including the recorded \(c\). The factor \(2N\) gain recovers previously
discarded space; it does not demonstrate multi-copy superiority. More
generally, a density operator retaining only identity and one common
nonempty flip mask likewise reduces to a single hidden register: keep
one anchor in the mask and change the other selected registers to their
left-relative coordinates. A genuinely stronger joint strategy must
retain or use information beyond this single-mask reduction.

[Finite checks](tests/test_gi_edge_spectators.py) verify the entire
coordinate permutation, the one-copy equivalence, and the physical
flag and output law for every hidden permutation at \(m=2,3\).
