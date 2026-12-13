# Reuse Fourier failures across overlapping masks before predicting a pair

This is an explicit joint circuit, not a simulation of a freely available
optimal measurement. On \(t\) shared-secret copies, pick any ordered list
of \(r\) distinct nonempty subsets of the copies (called masks). For
polynomial \(r,t\), its advantage is
\[
 \Pr[j_{\rm output}=s(i)]-\tfrac1m=(1-o(1))r\delta_{\rm F},
\]
where \(\delta_{\rm F}\) is the [one-copy Fourier edge bias](gi-point-detector.md#a-group-aware-circuit-keep-the-signal-in-the-fourier-indices).
In particular, one can check **all** \(2^t-1\) masks of \(t=O(\log m)\)
copies in polynomial time, gaining a factor about \(2^t\) in signal from
just \(t\) copies. The price is one test per mask, and even the amplified
bias is still factorially small at polynomial cost. A different filter
retaining just two sectors achieves \(\Omega(1/m)\) bias with
\(O(m\log m)\) copies, but its proved implementation tests
\(\Theta(((m-1)!)^2)\) masks. No optimality or priority is claimed.
A commuting tree below admits an exact finite-size evaluation.

## Circuit

Fix a uniform source vertex \(i\) and a uniform trial vertex \(j\), not a
destination set for a block. On every supplied copy use the known conjugation
sending \(s\) to \(s w^{-1}\), where \(w(i)=j\), then
[restrict to the point stabilizer](gi-pgm-note.md#131-subgroup-restriction-is-deterministic-not-a-rare-projection).
Each child is an independent copy of the *same* degree-\(n=m-1\) hidden
state when \(j=s(i)\), and exactly the child null state otherwise.
Equivalently, derive \(j\) uniformly from the first input using the two
point readings of the edge sampler, then restrict subsequent fresh inputs
using that \(j\) and the same \(w\).

Write \(H=S_n\wr C_2\), \(N=n!\), \(d=2N^2\). Use the right regular
representation \(R_g|x\rangle=|xg^{-1}\rangle\), let \(h=h_r\) be the
child's cross-half involution and let \(C=N^{-1}\sum_rR_{h_r}\).
Set \(B=\operatorname{sign}(C)\) (sign zero on the kernel), \(P=B^2\).
As in the [Fourier construction](gi-coherent-mask-detector.md), \(B\)
is an efficient **three-outcome** observable: the two signed equal
sectors give \(\pm1\), unequal sectors give zero. In particular the
projector for the zero outcome is \(I-P\). Do not measure which of the
unequal sector labels occurred: compute the coarse flag and undo the
Fourier changes of basis and workspace before proceeding. This gives the
Lüders measurement, preserving the rest of the state.

For each mask \(J\) in the list, measure \(B_J\), defined by replacing each
right translation in \(B\) by *the same* translation on all registers
of \(J\). This is not the tensor product of \(B\)'s. It is efficient:
route one selected register as anchor, store \(x_jx_a^{-1}\) on the
others, apply the single-register filter on the anchor and undo the
coordinates. Return the first nonzero sign, or a fair sign if all tests
gave zero. On \(+\) emit \((i,j)\); on \(-\) replace \(j\) by a
uniform different vertex. The cost is at most \(O(rt)\) reversible
group operations and \(r\) single-register Fourier filters, in addition to
restriction and readout. Precision \(O(m\log(m+1)+\log(r+1))\)
bits with a sufficiently large constant suffices to preserve even the
small bias below. Polynomial circuit cost does not make repetitions to
resolve the bias polynomial.

## Why even crossing masks work

Let \(\tau(Z)\) denote normalized trace in the appropriate regular
space. From the equal-sector calculation,
\[
 b=\tau(|C|)=\sum_{\lambda\vdash n}d_\lambda^3/N^2,\qquad
 w=\tau(P)=\sum_{\lambda\vdash n}d_\lambda^4/N^2,\qquad
 \delta_{\rm F}=b/(2m).
\]
A lift to a nonempty mask preserves normalized trace and products. Write
\(X_J\) for the diagonal lift of \(X\). If \(K\ne J\) are nonempty,
\(\tau(X_J Y_K)=\tau(X)\tau(Y)\): in the regular trace of a product of
two group elements, at least two of the three regions \(J\setminus K\),
\(K\setminus J\), and \(J\cap K\) are nonempty, forcing both group
elements to be the identity. This says nothing about commutation.

Suppose \(k\) masks have already failed. Write \(Q_K=I-P_K\) and let
\(F=Q_{K_k}\cdots Q_{K_1}\), in physical order, without treating this
product as a projector. The unconditional signed contribution of the
next test \(J\) on a fixed matched child is
\[
 \operatorname{Tr}(\rho_h^{\otimes t} F^\dagger B_J F)
      =\tau(C_J F^\dagger B_J F).
\]
Indeed, expand \(d^t\rho_h^{\otimes t}=\sum_S R_h^{[S]}\).
Each \(Q_K\) preserves every flip bit, whereas \(B_J\) flips precisely
\(J\), so only \(S=J\) contributes; in particular the null contribution
is zero. Simultaneous conjugation on **all** copies preserves all the
central tests and averages the surviving \(h\) over its conjugacy class.
This argument does not require \(K\) and \(J\) to commute.

To control disturbance, use the analysis-only density matrix
\(\omega=|C_J|/(d^t b)\). Purify it as \(v\) in a common eigenbasis of
\(C_J,B_J\), recording the sign as an observable \(Z\) on the
reference: \(Av=v\) for \(A=B_J\otimes Z\), with \(-I\le A\le I\).
Then the desired contribution divided by \(b\) is exactly
\(\langle Fv,A Fv\rangle\) (all data operators act trivially on the
reference). For each earlier \(K\), trace factorization gives
\(\|P_K v\|^2=\operatorname{Tr}(\omega P_K)=w\).

Here is a sequential estimate that keeps the *sign*, not just the
probability of reaching this test. Put \(v_0=v\),
\(v_i=Q_{K_i}v_{i-1}\), and
\(\ell=1-\|Fv\|^2=\sum_i\|P_{K_i}v_{i-1}\|^2\).
By telescoping the overlap against the original \(v\) and applying
Cauchy–Schwarz,
\[
 1-\Re\langle v,Fv\rangle
   =\sum_i\Re\langle P_{K_i}v,P_{K_i}v_{i-1}\rangle
   \le\sqrt{kw\ell}.
\]
Thus \(\|Fv-v\|^2\le 2\sqrt{kw\ell}-\ell\). Since \((I-A)v=0\)
and \(0\le I-A\le2I\),
\[
 1-\langle Fv,A Fv\rangle
 \le \ell+2\|Fv-v\|^2\le4\sqrt{kw\ell}-\ell\le4kw .
\]
The upper bound on the contribution is \(b\), since \(F,A\) are
contractions. Summing over the \(r\) masks gives the finite bound
\[
 r\delta_{\rm F}\bigl(1-2(r-1)w\bigr)
 \ \le\ \Pr[j_{\rm output}=s(i)]-1/m\ \le\ r\delta_{\rm F}.
\]
The factor \(1/(2m)\) converting child signed mean to edge bias follows
from the correct trial occurring with probability \(1/m\), and all
incorrect trials having zero signed mean. The collision probability
\(w\le\max_\lambda d_\lambda^2/N=\exp(-\Omega(\sqrt n))\) by the
[Vershik–Kerov maximal-dimension bound](https://www.mathnet.ru/eng/faa1333).
Thus the envelope is relatively tight for polynomial \(r\). Nevertheless,
\(b\le N^{-1/2}\) makes the upper bound factorially small in this regime.
Using polynomially many registers does not give a free polynomial-cost
search over exponentially many tests.

### A narrow filter reaches inverse-polynomial advantage, at factorial-squared cost

Change only the filter: **keep both** the trivial/trivial and sign/sign
base sectors, resolving the swap sign there and returning zero everywhere
else. Write \(P'\) for their joint support, \(B'=P'B\), \(C'=P'C\). For
\(n\ge2\) these are two different one-dimensional base representations,
\(|C'|=P'\), and \(w'=b'=\tau(P')=2/N^2\). Both are needed for the
spectral gap: outside their support every nonzero eigenvalue of \(C\) has
absolute value \(1/d_\lambda\le1/2\). There are no other one-dimensional
irreducibles of \(S_n\). This filter can use the same Fourier circuit,
replacing its equal-label flag by a test for these two specific labels.

Why this works despite noncommutation: the actual source still supplies the
full \(C_J\), **not** \(C'_J\). Apply the signed-disturbance proof above to
\(C'_J\) and the narrow tests. It lower-bounds that part of the next
signed contribution by \(w'(1-4kw')\) after \(k\) previous masks. For
the discarded part, Hölder's inequality and the contraction \(F\) give
\[
 |\tau((C-C')_J F^\dagger B'_J F)|
 \le \tfrac12\tau(|F^\dagger B'_J F|)
 \le \tfrac12\tau(|B'_J|)=w'/2 .
\]
The second inequality uses the trace norm under left/right multiplication
by contractions. This bound does not assume \(F\) preserves the retained
sectors. Therefore the total hidden signed mean is at least
\(r w'[1/2-2(r-1)w']\). The null signed mean is still zero.

For \(m\ge5\) set \(r=N^2/16\) (an integer),
\(t=\lceil\log_2(r+1)\rceil\), and use, for example, the first
\(r\) nonempty binary masks. Now \(rw'=1/8\), so the signed mean is
at least \(1/32\). The resulting **ideal edge advantage is at least
\(1/(64m)\)** on every hidden permutation. An additional \(O(\log(rm))\)
bits of synthesis precision suffices to retain a constant fraction of
this advantage by the circuit hybrid bound. Costs side by side:

| Copies | Individual masks tried in the worst case | Gates per trial | Excess over random edge guessing |
|---|---:|---:|---:|
| \(O(m\log m)\) | \(((m-1)!)^2/16\) | \(((m-1)!)^2\operatorname{poly}(m)\) | \(\Omega(1/m)\) |

Here “trial” means one run of the whole predictor. This is **not** a
polynomial-time predictor or an improvement on the existing exponential-time
decoder. It does separate a circuit-synthesis problem from signal loss:
these particular low-rank masks *collectively* have enough signal, without
guessing a block destination. Evaluating their ordered first hit without
performing a factorial-squared number of tests remains open.

Small check on the leakage: for the crossing masks in the next example
and \(n=3\), the second narrow signed contribution from the physical
source is \(49/972\); retaining only the truncated source would give
\(73/1458\). The difference \(1/2916\) is nonzero on each of the six
actual matched inputs, as checked by ordered group-algebra contractions.

### A noncommuting worked check

Take three registers with masks \(K=\{1,2\}\), \(J=\{2,3\}\).
The second signed mean after the first zero is exactly
\(b(1-2w+\kappa)\), where
\[
 \kappa=\sum_{a\in S_n}|p(a,a)|^2,\qquad
 p(a,c)=N^{-2}\sum_\lambda d_\lambda^2\chi_\lambda(a)\chi_\lambda(c).
\]
Here \(p(a,c)\) is the coefficient of the base element \((a,c,0)\)
in \(P\), the sum of equal-sector central idempotents in the base group.
Expand \(\tau(C_J Q_K B_J Q_K)\) into four terms. The two linear
subtractions are \(bw\) each by cyclicity and distinct-mask factorization.
In the last term \(\tau(C_J P_K B_J P_K)\), write the four translated
elements as \(h,u,l,v\). Trace on copy 1 forces \(v=u^{-1}\), on copy 3
forces \(l=h\), and on copy 2 forces \(u h=h u\). The coefficient of
\(h\) in \(B\) is \(b\) by centrality and \(\tau(C B)=b\).
Conjugate \(h\) to the pure swap, whose even centralizer elements have
equal permutation coordinates. This gives the formula. For \(n=3\),
\(b=5/18\), \(w=1/2\) and \(\kappa=17/54\): the second signed mean is
\(85/972\), strictly smaller than the commuting expression \(5/36\).
The
reference checks against a direct Lüders word contraction on every
hidden state, without assuming either commutation or class-averaged input.

## A commuting subfamily: the tree

Arrange the \(t\) copies at the leaves of a binary tree. A node's mask
is its set of descendant leaves. Visit children before parents. This uses
\(r=2t-1\) tests and a balanced tree has total mask size \(O(t\log(2t))\).
The \(B_J\)'s are central in the corresponding diagonal group algebras.
For disjoint masks the tests commute. If \(K\subset J\), every diagonal
translation on \(J\) conjugates the central test on \(K\) to itself, so
the two tests commute in this case too. All masks in the tree are
nested or disjoint.

At node \(J\), let \(F\) be the product of the preceding zero-outcome
projectors. Its hidden signed contribution is
\[
   \operatorname{Tr}(\rho_h^{\otimes t} B_J F)
     =\tau(R_h^{[J]} B_J F)=\tau(|C|^{[J]} F).
\]
Here superscript \([J]\) denotes simultaneous lifting. To see the first
equality, expand \(\rho_h^{\otimes t}=d^{-t}\sum_S R_h^{[S]}\).
In ordinary wreath coordinates \(B_J\) changes the flip bits exactly
in \(J\), whereas \(F\) preserves every flip. (The involution class
average changes the flip, its odd sign still changes it, and its
squared sign preserves it.) Only \(S=J\) contributes to the trace.
On null the same signed expectation is therefore zero. For the second
equality, every earlier mask is contained in \(J\) or disjoint from it.
Thus \(F,B_J\) commute with conjugation by the diagonal action on \(J\);
average \(h\) over its class and use \(C B=|C|\).

This last positive operator makes a lower bound possible, not just an
upper bound. If \(k\) tests have preceded \(J\), then
\(I-F\le\sum_{K\ \mathrm{earlier}}P_K\). For distinct masks, normalized
trace factorizes on two lifted group-algebra elements: in a product
contributing to trace, at least two of the regions \(K\setminus J\),
\(\ J\setminus K\), and \(J\cap K\) are nonempty and force both group
parameters to be identity. Hence
\(\tau(|C|^{[J]}P_K)=bw\). The node contributes between
\(\max(0,b(1-kw))\) and \(b\). Summing over \(r=2t-1\) nodes gives
\[
 \frac{rb}{2m}\left(1-\frac{r-1}{2}\,w\right)
       \ \le\ \Pr[j_{\rm output}=s(i)]-\frac1m
       \ \le\ \frac{rb}{2m}.
\]
This improves the finite-size lower bound for these commuting tests.

## The joint part, isolated

For \(m=4\), a single Fourier readout has edge bias \(5/144\).
Two ordinary local readouts, emitting their first nonzero sign, give
\(5/96\). The two leaves **and the joint root** give \(5/81\).
Here the null and hidden probabilities of both leaves failing are the
same; on that retained branch the unnormalized signed root mean is
\(25/324\) under hidden and zero under null. This beats the specified
local baseline, not an asserted optimum over all local strategies.

The reference computes larger examples without allocating all the
quantum registers. For a subtree, store the normalized character of the
simultaneous \(S_n^2\) action on the all-failed subspace (divide by the
*original* dimension of the subtree). For children the pretest character
at their parent is the product of their failure characters. At a leaf it
is the delta function at \((e,e)\). Expand it in
\(\chi_\lambda\otimes\chi_\mu\); write \(c_{\lambda\mu}\) for its
nonnegative normalized multiplicities. Testing \(P_J\) removes exactly
the equal sectors and leaves the other coefficients unchanged. The signed
gain at this root, with both child subtrees failed, is
\(\sum_\lambda d_\lambda c_{\lambda\lambda}\) because \(|C|\) has
eigenvalue \(1/d_\lambda\) on each equal sector of dimension
\(d_\lambda^2\) in the base representation. The failure mass is the
new character at identity. In postorder add the left-subtree signed mean,
the right-subtree mean times left failure mass, and this root gain.
This exact character computation is for validation, not a proposed
polynomial-time character table enumeration.

The [reference calculation](experiments/gi_edge_coupling.py) and
[tests](tests/test_gi_edge_coupling.py) check this recursion against
literal sequential quantum measurements for small groups and a direct
group-algebra contraction for all six degree-three hidden permutations.
