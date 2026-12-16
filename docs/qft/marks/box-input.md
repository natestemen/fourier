# A near-linear incoming polar circuit for one marked pair

15 December 2026. Use the one-mark residual lift $S$ in
[the column calculation, §5](box-closure.md). The margins
are $R=S_{\rm margin}=(r+1,r^{p-1})$ and $\alpha=\beta=(r^p)$,
so there is **one marked row and one marked column**.
Let $N=p+r-1$. The estimate below sharpens the
[Gaussian bound](box-conditioning.md) to
$$
 \boxed{\quad [1+16(N+1)(1+\log(2N+2))]^{-1/2}
             \le \sigma_{\min}(S)\le\|S\|\le1.\quad}          \tag{1}
$$
The incoming polar isometry $S(S^\dagger S)^{-1/2}$ then
costs $\widetilde O((N+1)^2)$ gates, near-linear in the letter
count on balanced rectangles. This bound is for the incoming
map. The four-marked-margin problem includes another pair of
indices, including the crossed pairing.

## 1. Keep the last increment when bounding cross terms

We use the notation and transfer (3) of
[the conditioning proof](box-conditioning.md). In a generic
triangularization there are $p$ rank-one terms $F_i$ of the
equivariant field $F$, one for each eigenline. They transform
under a change of unitary bases with the same left and right
unitary factors and common determinant character. In particular,
their Hilbert–Schmidt inner products are unchanged by reordering
the flag. The diagonal entries themselves describe maps of quotient
lines, whose norms can depend on the order. Only their expectations
in the first and last positions are needed here.

Write $D=\mathbb E|F_{11}|^2$ for the first triangular diagonal
entry. The diagonal term for any position has the same mean,
since the joint scalar weight including the squared alternant is
symmetric and the diagonal polynomial is equivariant under simultaneous
permutation. Hence $pD=p^2\|Su\|^2$ for coefficient vector $u$.
For a term placed first, $F_1=F_{11}e_1w_2$ with $w_2$ the normalized
left eigenrow at the first column vertex. Define
$$
 A=\mathbb E|F_{11}|^2\|w_2\|^2,\qquad
 B=\mathbb E|F_{11}|^2|(w_2)_p|^2 .
$$
For $p>1$ put any ordered pair of distinct spectral terms first and
last. A term placed last has the form $F_p=F_{pp}v_1 e_p^\dagger$,
where the right eigenvector $v_1$ at the first row vertex has last
coordinate one. Consequently
$$
 |\langle F_1,F_p\rangle|
     =|F_{11}(w_2)_p|\,|F_{pp}(v_1)_1| .
$$
The second squared expectation is the first for the adjoint field
on the adjoint matrix, reversing all four flags. Indeed conjugate
transpose exchanges the row and column vertices and swaps the
off-diagonal blocks $B,D$ of the conditioning note. Reversing coordinate
order makes all the blocks upper triangular again. The resulting
polynomial $Z\mapsto F(Z^\dagger)^\dagger$ has the same covariance
and Gaussian diagonal norm. Its spectral order is reversed with
conjugated eigenvalues, so a uniform random ordering remains uniform.
Thus it suffices to bound $B$ for every such field. By Cauchy–Schwarz
and exchangeability, bounds $A\le a_0D$, $B\le b_0D$ imply
$$
       \mathbb E\|F\|_F^2\le pD\,[a_0+(p-1)b_0].              \tag{2}
$$
This compares spectral term norms in different choices of flag.
It does not assume that terms belonging to different eigenlines
are orthogonal.

Let $l=p-1$, and let $G,H,R=H-G$ be the spectator forms in the
conditioning proof. At fixed distinguished diagonal entries
$a,b,c,d$, put $s=|bd|$, $t=|ac|$ and
$$
        M=\frac{\max(|c|/|a|,|b|/|d|)}{s+t}.
$$
The comparison there gives, after absorbing the Jacobian factors,
$$
 h_2\preceq G^{\otimes l}
      +(N+1) M (H^{\otimes l}-G^{\otimes l}).
$$
The term for just the last increment $|(w_2)_p|^2$ is bounded by
$$
              (N+1) M\,H^{\otimes(l-1)}\otimes R.              \tag{3}
$$
Indeed in transfer (3) of that proof retain only the last
$h'_2-Gh_2$ term, with the same comparison for $h_1,h_4$.
The spectator polynomial belongs to the alternating subspace.
On this subspace (3) has the same compression as its average over
the $l$ possible positions of $R$. Conjugate by
$(H^{-1/2})^{\otimes l}$. The resulting sum of single-site
operators has norm at most $\operatorname{tr}(H^{-1/2}RH^{-1/2})$
on that subspace since its eigenvalues are sums over distinct
modes. This trace is at most $\log(\det H/\det G)$ by
$1-z\le-\log z$ for $0<z\le1$. From the continuant bound in §3
of that proof, $\det H/\det G\le2(N+1)$. Also
$H^{\otimes l}\preceq 2(N+1)G^{\otimes l}$ on this subspace
by the same exterior-power determinant argument. Together these
estimates imply that the increments for $A$ and $B$ cost,
respectively, at most
$$
       2(N+1)^2 M,\qquad
       2(N+1)^2 M\frac{\log(2N+2)}{p-1}                       \tag{4}
$$
times the diagonal form. Only $A$ includes the initial unit term.

## 2. Integrate the distinguished variables with their degrees

The diagonal integral, with all Jacobian factors restored, has
only the following monomials in the distinguished variables:
$$
             a(ac)^x(bd)^{N-x},\qquad 0\le x\le N.
$$
This follows by the normalized site expansion in §1 of the
conditioning note, or directly from the partial character times
the Vandermonde. The multiplier $M$ depends only on the radii.
Angular integration therefore allows a separate expectation for
each $x$. Relative to the squared monomial measure, the squared
radii of $a,c,b,d$ are independent unit-scale gamma variables
of shapes $x+2,x+1,h+1,h+1$, where $h=N-x$.

For $x\ge N/2$, use $s+t\ge |ac|$ and bound the maximum by a sum.
The expectation of the first term is $1/(x+1)$. In the second,
$\mathbb E(|b|/|d|)\le2$ by Cauchy–Schwarz for $h\ge1$ and by
the half-integer gamma moment for $h=0$. Also
$\mathbb E(1/|ac|)\le1/\sqrt{x(x+1)}$. Thus the sum is at most
$4/(x+1)$. For $x<N/2$ use $s+t\ge|bd|$. The second term has
mean $1/h$, and the first has mean at most $1/h$ since
$\mathbb E(|c|/|a|)\le1$. In either case the integrated multiplier
costs at most $8/(N+1)$, including both endpoints.
Now (4) gives $a_0=1+16(N+1)$ and
$b_0=16(N+1)\log(2N+2)/(p-1)$. Equation (2) proves (1).
For $p=1$ the input map is the identity. The upper bound in (1)
also follows from the next construction.

## 3. An explicit projected circuit

Use one mode per site $0,\ldots,N$. The raw isometry $J$ from
[the residue formula](box-closure.md) has entries
$$
 J_{(a,Y),(X,m)}
 =(-1)^{i-1}\mathbf1_{a+\sum Y=\sum X}
      \det U_m[Y,X\setminus\{m\}],
$$
where $m$ is at position $i$ of the decreasing list $X$ and
$m+1\notin X$. To prepare the successful block $J/\sqrt{N+1}$:

1. Extract the marked site $m$ from $X$ and phase by its position.
   Store $\sum X$ in a reversible accumulator and use occupation
   bits for $X\setminus\{m\}$. Clear obsolete shape data using
   the inverse labeling.
2. On modes $0,\ldots,m$ use an initially empty carry at $m$.
   Visit $x=0,1,\ldots,m-1$, mixing rows $x,m$ by
   $$
       \begin{pmatrix}c&s\\-s&c\end{pmatrix},\qquad
            c=\sqrt{d/(d+1)},\quad s=1/\sqrt{d+1},
            \quad d=m-x.
   $$
   On the right use an empty carry at $m+1$ and visit $x=N$
   down to $m+2$ with $d=x-m-1$. Omit the right pass for $m=N$.
   The lower column $x$ has amplitude $c$ at $x$ and the negative
   constant $-1/\sqrt{d(d+1)}$ on the $d$ sites toward the carry.
   This follows by telescoping successive carry retentions. The
   reflected columns obey the same rule, giving exactly the
   normalized Helmert contrasts. Their second quantization gives
   the minor, with no ordering sign change when both lists are
   reversed. The carry may be moved beside each site with adjacent
   fermionic swaps, returning it to its original position. Masked
   whole sweeps do this in $O(N+1)$ two-mode gates even for a
   superposed $m$.
3. Subtract $\sum Y$ from the accumulator to obtain $a$. On the
   ideal support $0\le a\le N$ by the weight support in the
   residue identity. Erase $m$ by projecting it onto the uniform
   site state, implemented with a clean success flag. This is the
   source of the $\sqrt{N+1}$ loss.

The actual map $S$ has the extra entry multiplier
$\exp(-|u-v|)$, for the input and output scores
$u=\sum_{x\in X}\log\binom Nx-\tfrac12\log(m+1)$ and
$v=\sum_{y\in Y\cup\{a\}}\log\binom Ny-\tfrac12\log(a+1)$,
where the output union is a multiset. This follows from the
two majorizations of the residue proof. It is an overlap of unit
vectors. For example $f_u(t)=\sqrt2\,e^{t-u}\mathbf1_{t\le u}$
in $L^2(\mathbb R)$ has exactly this inner product with $f_v$.
Since $J$ is an isometry, preparing on the input and testing on
the output are contractions without any additional normalization.

To implement these overlaps coherently, round both scores to a grid
of spacing $\eta$. The $L^2$ change is at most $\sqrt{2\eta}$
per vector. On grid points the normalized tails are discrete
geometric states with amplitudes proportional to
$e^{-\eta j}$, $j\ge0$, shifted and reflected about the score.
Indeed the restrictions to successive grid cells have identical
normalized profiles. Truncate after $D$ terms, a power of two
with $\eta D\ge\log(2/\delta)$, for vector error at most $\delta$.
These states factor over the bits of $j$ with ratios
$e^{-\eta 2^k}$. Use signed integer offsets with enough guard
bits to avoid wraparound. Taking $\eta=O(\delta^2)$ costs only
logarithmic register width. This bounds the error in operator
norm via the two controlled preparations, even on an exponential
number of labels. Evaluate scores by scanning all sites and
accumulating the successive logarithms of binomial ratios.
Use $O(\log((N+2)/\delta))$ bits including guard bits, with a
sufficient constant, and reverse all arithmetic before changing
its controls. Binary range reduction and convergent power series
suffice for logarithms, square roots and angles. Synthesize each
elementary rotation to inverse-polynomially smaller error.
All these operations take $\widetilde O(N+1)$ gates per call.

The encoded block is now $S/\sqrt{N+1}$ with least singular value
$\Omega(1/((N+1)\sqrt{\log(N+2)}))$. The projected singular-vector
transformation of [Gilyén et al., §3.4, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
uses $\widetilde O(N+1)$ calls to this unitary and its inverse,
plus comparably many phase reflections about simple input and
output flags. Give the projected approximation error $O(\epsilon^2)$
to bound the norm of the leaked amplitude by $O(\epsilon)$.
Choose grid, arithmetic and synthesis errors small enough to
telescope over this fixed schedule. This proves the claimed
$\widetilde O((N+1)^2)$ gate bound for the incoming polar map.

The [dense sweep reference](../../../experiments/box_input.py) and
[tests](../../../tests/test_box_input.py) check the projected matrix
including the mark erasure, gamma envelopes, last-increment
trace bound and the finite geometric tails. They do not simulate
the singular-vector transformation or the outgoing circuit.
