# A joint matched-pair benchmark: when does the point score pay off?

**Result.** An explicit joint edge measurement, defined by the pretty-good
measurement (PGM), beats the optimal one-copy predictor at two copies for
\(m=3\) and at three copies for \(m=4\). For general \(m\), it achieves
inverse-polynomial excess accuracy with \(\lceil\log_2((m-1)!+1)\rceil\)
copies. This is an information and measurement target, **not a
polynomial-gate circuit** for those joint effects. For explicit alternatives,
the [subset circuit](gi-edge-coupling.md) trades runtime for edge bias and
the [collective filter](gi-edge-collective.md) isolates a single spectral
threshold. We can, separately,
compile the exact optimal **single-copy** predictor to arbitrary precision.

Here both endpoints are chosen by the measurement. This is important: a
measurement required to predict the destination of a *preassigned*
source is a different optimization. We work with the unpinched states
in the [point-score model](gi-point-detector.md): \(N=m!\),
\(K=(m-1)!\), \(d=2N^2\), \(L_s=I+R_{h_s}\), and \(\rho_s=L_s/d\).
Results are averaged over uniform \(s\). Known independent vertex
relabelings make that performance uniform if required.

## The direct joint measurement and its copy threshold

Write \(D=d^t\), \(\operatorname{tr}=\operatorname{Tr}/D\). For edge
\(e=(i,j)\) form \(A_e=N^{-1}\sum_{s(i)=j}L_s^{\otimes t}\), and
let \(A=\sum_e A_e=(m/N)\sum_s L_s^{\otimes t}\).
For any edge POVM, success is \(\sum_e\operatorname{tr}(E_e A_e)\);
subtracting \(1/m\) recovers exactly the centered point-score objective.
The legal joint POVM \(E_e=A^{-1/2}A_eA^{-1/2}\) uses the inverse on the
support of \(A\), with arbitrary uniform completion on the kernel. It
can also be viewed as the ordinary *permutation* PGM followed by reporting
a uniform edge of its guessed permutation. This equality of effects does
not supply an implementation.

Let \(r=2^t-1\). Its edge success satisfies
\[
 p_{\mathrm{edgePGM}}\ \ge\
 \frac{(K+r)^2}{KN+(N+2K-1)r+r^2}.
\]
To verify this, Hilbert–Schmidt Cauchy–Schwarz on the support of \(A\)
gives
\[
 \operatorname{tr}(A^{-1/2}A_eA^{-1/2}A_e)
 \ \ge\ \frac{\operatorname{tr}(A_e^2)^2}
 {\operatorname{tr}(A^{1/2}A_eA^{1/2}A_e)}
 \ \ge\ \frac{\operatorname{tr}(A_e^2)^2}{\operatorname{tr}(A_e^2A)} .
\]
For the first inequality pair \(A^{-1/4}A_e A^{-1/4}\) with
\(A^{1/4}A_e A^{1/4}\); for the second use Cauchy–Schwarz on
\(A_eA^{1/2}\) and its adjoint. A zero-mass term is omitted. By the
regular trace, the one-copy normalized overlap for two \(L\)'s is
2 for equal secrets, 1 otherwise; for three it is 4 if all are
equal, 2 for exactly two equal, and 1 otherwise. The product of three
cross-half flips cannot equal the identity. Taking \(t\)-th powers and
counting index coincidences gives
\[
 \operatorname{tr}(A_e^2)=K(K+r)/N^2,\qquad
 \operatorname{tr}(A_e^2A)=mK[KN+(N+2K-1)r+r^2]/N^3.
\]
Multiplying the ratio by the \(m^2\) edges proves the claim.
It increases with \(r\); the derivative has the sign of
\(K(N-2K+1)+(N-1)r\). At \(r\ge K,\ m\ge3\) success is at least
\(4/(2m+3)\ge 1/m+1/(3m)\).

This is close to the information threshold. The
[point-score identity](gi-point-detector.md#which-signal-should-a-circuit-optimize)
implies \(D\sum_e\operatorname{Tr}T(B_e)^2=(m-1)r/N\).
Since \(\sum_e \operatorname{Tr}E_e^2\le D\), Cauchy–Schwarz gives
\(|\delta|\le\sqrt{(m-1)r/N}\) for *every* POVM's excess accuracy.
For \(\delta\ge1/(3m)\) the lower and sufficient copy counts therefore
differ by at most \(O(\log m)\). The favorable Hilbert–Schmidt geometry
does not synthesize the inverse square root on a \(d^t\)-dimensional
space. We make no improvement to the proved large-\(m\) decoder runtime.

## Exact one-copy optimum and a polynomial implementation

Fourier transform on \(G=S_m\wr C_2\). In a single wreath irrep \(W\) of
dimension \(b\), the score matrix is \(A_e^W=N^{-1}\sum_{s(i)=j}
[I+W(h_s)]\). Left multiplicities are maximally mixed and contribute a
factor \(b\). Conjugation by \(G\) is transitive on edges (the flip exchanges
source and destination), and carries the edge-score matrices into one
another. Hence \(\lambda_{\max}(A_e^W)\) is independent of \(e\) and
\(\lambda_{\max}(A_e^W)I\) is a feasible dual bound in this block.
It is tight: let \(P_e\) be the **whole** top spectral projector. The sum
\(\sum_eP_e\) commutes with the irreducible group, so equals
\(cI,\ c=m^2\operatorname{rank}P_e/b\). The POVM \(P_e/c\) attains
the bound, including degenerate and zero-score blocks.

To evaluate it, take \(i=j=m\) and use Young branching to \(S_{m-1}\).
Let \(d_\lambda\) denote a Young dimension and \(\lambda^-\) the set of
shapes obtained by removing one corner. The mean of \(W(h_s)\) over
\(s(m)=m\) has the following diagonalization:

- In unequal-pair sectors \((\lambda,\mu)\), the only nonzero spaces are
  common children \(\alpha\in\lambda^-\cap\mu^-\). Orthogonality of
  matrix coefficients makes the operator a swap of the two restricted
  tableaux times a swap of the two orientations, divided by \(d_\alpha\).
  Both signs occur. If there are no common children the mean is zero.
- In equal-pair sectors \((\lambda,\lambda,\pm)\), the outer wire swap
  cancels the restricted tableau swap on equal children. The eigenvalue
  is \(\pm1/d_\alpha\) on equal children \(\alpha\), zero on unequal
  children. With a single removable corner all eigenvalues are equal
  within that signed irrep.

Consequently the exact adaptive one-copy optimum is \(p_1=(1+Z/(2N^2))/m\)
with
\[
 Z=\sum_{\lambda:\,|\lambda^-|>1}
       \frac{d_\lambda^4}{\min_{\alpha\in\lambda^-}d_\alpha}
 +\sum_{\substack{\lambda<\mu\\\lambda^-\cap\mu^-\ne\varnothing}}
       \frac{4d_\lambda^2d_\mu^2}
              {\min_{\alpha\in\lambda^-\cap\mu^-}d_\alpha}.
\]
The first term pairs the signed sectors (their shifts cancel for a
single child). The second includes the two orientations in the
dimension \(2d_\lambda d_\mu\).

The block POVM also has an implementation: conjugate a tested edge to
\((m,m)\), compute the two removable corners in the Young basis, and
test exactly the maximizing eigenspaces above (coherently test the
involutory swap on common children in the unequal case). Dimensions,
ties and ranks are computable from the hook formula and the polynomial
number of removable corners. Known permutations of labels or destinations
are implemented with group actions. The wreath Fourier labels/basis are
obtained from the two symmetric-group transforms, sorting the two shape
labels while retaining orientation, and resolving the equal-shape flip
extension as in the usual index-two decomposition. Preparing a uniform edge
and testing its projector yields input-independent success \(c/m^2
=\operatorname{rank}P_e/b\ge1/m^2\) within the observed \(W\), since
\(\sum_eP_e=cI\succeq P_e\). Amplify this known singular value with
\(O(m)\) coherent tests to implement the normalized isometry
\(\sum_e|e\rangle P_e/\sqrt c\); no reflection about the input is
needed. All angle precisions are charged, to arbitrary target error
with polynomial cost in \(\log(1/\epsilon)\). The partition enumeration
in the reference evaluates the *performance*, not the circuit schedule.
The lower bound from the earlier explicit Fourier sampler and the score
upper bound above show the optimal single-copy bias is still
\((m!)^{-1/2+o(1)}\).

## Small joint instances: proof versus numerical benchmark

| \(m\) | copies | exact certificate for attainable edge success (rounded down where indicated) | edge PGM, numerical | optimized numerical success |
|---:|---:|---:|---:|---:|
| 3 | 1 | \(5/9\), optimal | 0.456790 | 0.555556 |
| 3 | 2 | \(3405977/5733585>0.594039\) | 0.635001 | 0.765069 |
| 3 | 3 | \(>0.721436\) | 0.791491 | 0.886031 |
| 4 | 1 | \(47/128\), optimal | 0.282227 | 0.367188 |
| 4 | 3 | \(>0.413174\) | not computed | not computed |

For the rigorous multi-copy column apply the quadratic-over-cubic
inequality *separately* in each tuple of regular Fourier irreps. This is
sharper than using the global moments. The implementation computes those
traces with integer characters and sums exact rational numbers, including
the left multiplicity and the number of distinct orderings of each label
multiset. For each block one need only count \(u\in S_{m-1}\),
\(v\in S_m\) in products \(L_eL_u\) and \(L_eL_uL_v\), with \(e\)
here denoting the identity *permutation*: the first permutation in
the stabilizer can be translated to the identity by covariance.
This proves an attainable advantage over *every one-copy POVM*, not
a separation from the best strategy allowed two or three separate copies.

For the numerical benchmark each tuple uses the unconditional edge score
matrices, restricts to their joint support and starts at the edge PGM.
Each numerical update takes \(A_e E_e A_e\) plus small positive
regularization and normalizes the sum to identity. An upper comparison
uses \(Y=\operatorname{Herm}\sum_e A_eE_e\), shifted by the largest
positive violation of \(Y\succeq A_e\). In exact arithmetic these are
primal and dual bounds; eigenvalues here use floating point, so the
numerical brackets are **not rigorous interval arithmetic**. For \(m=3\)
at two and three copies their widths were below \(10^{-8}\) after 16
updates. Dense computations, including the eigenvalue tests on a joint
block, are not scalable compilation arguments. Reproducible
[benchmark](experiments/gi_edge_benchmark.py) and
[tests](tests/test_gi_edge_benchmark.py) cross-check the integer
characters, a direct regular-basis calculation, the exact one-copy
dual and the uniform-bias threshold.
