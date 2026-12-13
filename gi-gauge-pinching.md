# A basis change cannot cheaply hide the discarded anchor

Research checkpoint, 12 December 2026. Can the relative permutation itself
control how we relabel the anchor *before* we discard it? For a classical
reversible relabeling, the following bound closes this loophole. It allows
arbitrary joint quantum processing **after** the specified loss of coherence.
It does not bound unrestricted measurements performed before that loss.

Let \(N=m!\). In active coordinates \((c,x,y)\) the null state is
\(\tau=I/(2N^2)\) and the hidden state for fixed \(s\in S_m\) is
\[
 \rho_s=(I+X_c\otimes U_s)/(2N^2),\qquad
 U_s(x,y)=(ys^{-1},xs).
\]
We use the same \(s\) on every hidden copy (including \(s=e\), which
still has a nontrivial flip). An acceptance gap is the absolute difference
of two acceptance probabilities, not success above one half.

**Operation under test.** For one copy, partition the \(N^2\) permutation
pairs into cells \(C\) of size at most \(B\); remove coherences between
different cells, keeping all coherences inside each cell. The flip is not
measured. This *pinching* includes measuring the cell label and retaining
it, or tracing a garbage coordinate after any reversible permutation of
the data basis. In the latter case we upper-bound distinguishability by
allowing the measured garbage and all within-cell data to be kept. Cell
membership may depend arbitrarily on both permutation registers.

**Claim.** After one such pinching on each of \(t\) copies, the acceptance
gap of any subsequent joint measurement, averaged in absolute value over
uniform \(s\), is at most
\[
 \min\!\left(1,\ t\big[p(m)B/N^2\big]^{1/4}\right),
\]
where \(p(m)\) is the number of partitions of \(m\). Different fixed
partitions on different copies are allowed; independent-of-input randomized
schedules are allowed by conditioning. This is not a bound on a general
adaptive sequence of intermediate quantum measurements.

**Proof.** For each fixed \(s\), the pinch of \(U_s\) is a partial
permutation: a basis vector survives if and only if its partner is in
the same cell. Each surviving column has a distinct unit-norm output;
all remaining columns vanish. Let \(w_s\) be the fraction surviving.
The one-copy trace distance from the (pinched) null is **exactly**
\(w_s/2\); indeed the hidden-minus-null operator is the partial permutation
tensored with \(X\), divided by \(2N^2\). Tracing further garbage cannot
increase this distance.

Let \(v_C\) be the normalized indicator vector of a cell and
\(A=N^{-1}\sum_s U_s\). Counting surviving columns yields
\[
 \mathbb E_s w_s=\sum_C \frac{|C|}{N^2}\langle v_C,A v_C\rangle .
\]
This is a nonnegative count, *not* an assertion that \(A\) is positive.
To bound it, write \(U_s=(R_{s^{-1}}\otimes R_s)S\) where \(S\) swaps
the two permutation registers and \(R_s|x\rangle=|xs\rangle\). In the
Fourier decomposition of each regular representation the right action is
on an index of dimension \(d_\lambda\), repeated \(d_\lambda\) times
on its left. On right labels \((\lambda,\nu)\), matrix coefficient
orthogonality says the averaged inverse/direct tensor of representation
matrices vanishes for \(\lambda\ne\nu\), and for equal labels is the
swap of the right indices divided by \(d_\lambda\). The whole-register
swap therefore leaves on each equal sector a swap of *left* indices
divided by \(d_\lambda\). Write \(P_\lambda\) for the projector onto
this sector. The norm there is \(1/d_\lambda\).

The rank of \(P_\lambda\) is \(d_\lambda^4\); its computational-basis
diagonal is constant \(d_\lambda^4/N^2\) by transitive independent left
translations. The triangle inequality applied to \(P_\lambda v_C\)
gives \(\|P_\lambda v_C\|^2\le |C|d_\lambda^4/N^2\). For any real
\(D>0\), sum the sector contributions with \(d_\lambda\le D\) using
that bound; for the others use orthogonality and \(1/d_\lambda<1/D\):
\[
 |\langle v_C,A v_C\rangle|
 \le \sum_\lambda \frac{\|P_\lambda v_C\|^2}{d_\lambda}
 \le p(m)BD^3/N^2+1/D.
\]
Set \(D=[N^2/(p(m)B)]^{1/4}\), average the cell weights, and divide
by two. For a **fixed** \(s\), telescope the difference of the two
product output states in trace norm, then average over that same \(s\).
This proves the claim without replacing the hidden shift independently
from one copy to the next.

**Consequence.** Write \(g=x^{-1}y\). A gauge \(x' = \phi_g(x)\)
with each \(\phi_g\) any permutation, followed by discarding \(x'\)
and retaining \(g\) coherently, has cells of size exactly \(N\): for
each fixed \(x'\) there is one possible \(x\) per \(g\).
Even retaining \(r\) anchor values per garbage cell for each fixed
\(g\) gives \(B\le rN\). For polynomial \(r,t\), the bound is
negligible in \(m\), since \(p(m)\le2^{m-1}\) and \(N=m!\).
This excludes a uniform inverse-polynomial detector by this route, not
all individual shifts, all coherent coordinate processing, or a truly
joint encoding before pinching. Copying a cell label into a reversible
ancilla, *without* dephasing or tracing it, is not a pinch if that
ancilla can later interfere or be uncomputed.

## A quantum basis change can preserve the state exactly

Here is a constructive counterexample to extending the bound to *all*
pinches of small rank. In the same active coordinates, Fourier transform
each ordinary permutation register. Its left label is \(\ell=(\lambda,i)\)
(irrep and left index), leaving a right index of dimension \(d_\lambda\).
Instead of recording which register has which left label, measure the
**unordered** pair \(L=\{\ell_1,\ell_2\}\), retaining that classical
label and its entire associated subspace. Right translations preserve
the left labels, and \(U_s\) just exchanges their order. Hence every
projector for \(L\) commutes with every \(U_s\). The null and hidden
densities are already block diagonal: pinching in this basis changes
neither state, at any number of copies.

For distinct labels the data cell has dimension \(2d_\lambda d_\nu
\le 2N\); for identical labels it is \(d_\lambda^2\le N\). The flip
qubit doubles these dimensions and remains coherent. The order of distinct
labels must **not** be measured along with their unordered pair: the
superposition of the two orientations can carry the entire signal within a
cell. A reversible sorting circuit can retain that orientation in a qubit.
The measurement uses ordinary symmetric-group QFTs and a polynomial-size
label comparison (allowing arbitrarily small inverse-polynomial synthesis
error). The small ranks do not make the remaining joint measurement easy;
they identify where it can act without losing information. This is a
multiplicity-space reduction, in the spirit of the established Fourier
decompositions in [§6](gi-pgm-note.md#6-what-our-representation-machinery-can-already-reach)
and [§11](gi-pgm-note.md#11-explicit-anchor-reduction-and-a-structured-erasure-target),
not a priority claim or an inverse-polynomial detector.

[Finite checks](tests/test_gi_gauge_pinching.py) exhaust the small
regular actions and compare literal pinched matrices, survival counts,
the Fourier-square identity, and preservation by an actual Fourier-basis
unordered-label pinch; these are checks, not the proof.
