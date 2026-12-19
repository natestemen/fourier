# Odd degrees on the full spin space

The odd frequencies of the [square](square-spin.md) and
[rectangular](rectangle-spin.md) copy transfer also have a meaning
**before** restriction to the ordinary rectangular isotype. In the
hidden Clifford algebra every spectator axis has a single degree.
Each is an alternating sum over cycles of that length, with a closed
normalization. The first is the uniform axis, accessible explicitly
for a square.
The next is an alternating sum of three-cycles. It obstructs
extending the small copy swap unchanged to the full space.

More precisely, write $m=pq$, $c=q-p$, with $p$ even and $q\ge p$.
Let $U$ be the physical swap used in those constructions. For the
spectator axis $W_2$ of frequency three we obtain the exact formula
$$
 \boxed{\displaystyle
 \frac{\|[W_2,U W_2 U^\dagger]\|_F^2}{\dim(\text{full space})}
        =\frac{18(m-4)}{(m-1)^2-c^2}.}
$$
This vanishes on the $2\times2$ example and equals $3/2$ already
on the $2\times3$ example. On the rectangular **isotype**, the
commutator vanishes in every size by the existing transfer theorem.
A circuit that swaps all spectator axes into a subsystem disjoint
from the spectator on the *whole* space therefore has operator
error $\Omega(m^{-1/2})$ for $m>4$. This is a limitation of that
circuit ansatz. A general implementation of $U$ remains open.

## 1. Spectator monomials have a single hidden degree

Use the factorization from the
[orientation argument](rectangle-spin.md#2-resolving-the-orientation)
or the [square argument](square-spin.md#2-the-remaining-ordinary-representation-has-to-be-square),
$$
 V_\beta\otimes W=B\otimes [R]\otimes L,\qquad R=(q^p).
$$
Write $d_i$ for the **corrected** hidden axes on $B$, so $d_i=D_i'$
for $c>0$ and $d_i=D_i$ for $c=0$. The shifted action $T$ permutes
the axes and acts by the ordinary $Z=[R]$ on the residual, with
identity on $L$. The physical swap interchanges $d_i$ with the
explicit conjugate axes $\bar\gamma_i$ on $A$ and fixes all
residual matrices. Write $W_j=\Gamma(u_j)$ in the public moment
directions of increasing frequency $h_j=2j-1$. For a subset $J$
let $W_J$ be its ordered product.

**Claim.** In the expansion
$$
 W_J=\sum_{I\subseteq[m]} d_I\otimes C_I,\qquad
 C_I\in\operatorname{End}([R]\otimes L),
$$
only $|I|=\sum_{j\in J}h_j$ occurs.

Consider $\mathcal L(X)=\sum_i d_i X d_i$. On a monomial of
degree $s$ it has eigenvalue $(-1)^s(m-2s)$. These eigenvalues are
distinct since $m$ is even, and the monomials form an orthogonal
basis on $B$. Now $W_J$ is invariant under $T$, so
$\mathcal L(W_J)$ is $m$ times the group average of
$d_m W_J d_m$. For a square the terminal operator is
$\sum_x P_x\Gamma(b_x)$. For a nonsquare rectangle write it
as $E\sum_x P_x(\Gamma(b_x)+d_x^{\rm tip} M\Pi_W)$ with the
notation of [the parity computation](rectangle-spin.md#3-the-parity-term-on-the-copy-space),
where $M=-\mathrm i\gamma_m\Pi_T$ and $d_x^{\rm tip}=c/\sqrt{x(x+1)}$.
The orientation $E$ commutes with $W_J$ and the raw terminal operator,
so cancels. The averages of $P_x$ and $P_x M$ are $p_x I$ and zero
respectively. With $d_x^{\rm tip}=0$ in the square case, this gives
$$
 \mathcal L(W_J)
 =m\sum_x p_x\left(\Gamma(b_x)W_J\Gamma(b_x)
           +(d_x^{\rm tip})^2\Pi_W W_J\Pi_W\right)
 =\sum_j h_j W_j W_J W_j + pc\,\Pi_W W_J\Pi_W .
$$
The last equation diagonalizes the same public moment matrix used
in the copy proof. Hence the eigenvalue is
$(-1)^{|J|}(m-2\sum_{j\in J} h_j)$ since $pc+\sum_j h_j=m$.
All $h_j$ are odd, proving the claim.

## 2. Corner orthogonal polynomials and alternating cycles

Take $E=I$ in the square case. For nonsquare rectangles the
orientation involution $E$ commutes with $T$, $W$, and all the
corrected $d_i$, by the [orientation proof](rectangle-spin.md#2-resolving-the-orientation).
Consequently it also commutes with $Z_i=S_i(d)^\dagger T_i$, and
acts only on $L$. In particular $E W_j$ has the same degree as
$W_j$, and $U$ fixes $E$ under conjugation.

Let $a_x=x(x+1)/2$ for each of the $p$ terminal contents. Define
$f_j(a_x)=b_x\cdot u_j$. These functions are **orthogonal polynomials
of degree $j-1$** with the normalization
$$
  m\sum_x p_x f_j(a_x)f_k(a_x)=h_j\delta_{jk}.
$$
The normalization follows directly from the moment eigenvectors.
For the degree claim take a Clifford derivative at the last label,
$$
 B_{m,j}=\tfrac12\{d_m,E W_j\}=\sum_x f_j(a_x) P_x .
$$
Here $E^2=I$ and the parity correction in the rectangular terminal
operator anticommutes with $W_j$. The derivative of an odd monomial
removes $d_m$ if present and is zero otherwise. Thus $B_{m,j}$
is homogeneous of degree $2j-2$.

The shifted Jucys–Murphy element has the expansion
$$
 L_m=\frac{\mathrm i\Pi_d}{\sqrt2}
             \left(\sum_{a<m}d_a Z((a\,m))-c d_m\right)
$$
by the [spin recurrence](square-spin.md#2-the-remaining-ordinary-representation-has-to-be-square)
and $\sum_{a<m}Z((a\,m))=cI$. Squaring gives
$$
 \sum_x a_x P_x=L_m^2
  =\frac{m-1+c^2}2 I+
    \frac12\sum_{a\ne b<m}d_a d_b Z((a\,m)(b\,m)).
$$
In the sum both $a,b$ are less than $m$. Hence $(L_m^2)^k$ has
degree at most $2k$. The normalized trace against $B_{m,j}$
vanishes for $k<j-1$, giving orthogonality of $f_j$ to the
first $j-1$ powers on the corner distribution. Since the $p$
functions form an orthogonal basis, the first $j$ span exactly
the polynomials of degree at most $j-1$. Choose the sign of each
$u_j$ so the leading coefficient $l_j$ is positive.

Write $r=j-1$, $s=2r+1$ and $\mathcal C_s$ for the ordered
$s$-tuples of distinct labels in $[m]$ modulo cyclic rotations.
Do not identify opposite orientations. The blade order is
well-defined because $s$ is odd. Then
$$
 \boxed{\displaystyle
 E W_j=\frac{(-1)^r l_j}{2^r}
       \sum_{(i_1,\ldots,i_s)\in\mathcal C_s}
       d_{i_1}\cdots d_{i_s}\,Z((i_1\,\cdots\,i_s)).}             \tag{1}
$$
Indeed $B_{m,j}=f_j(L_m^2)$ has only its top degree. In that
degree only the leading power contributes, taking $r$ quadratic
terms with $2r$ distinct labels. By covariance the same argument
holds at every center $i$. Summing the derivatives yields
$$
 s E W_j=\sum_i d_i B_{i,j}.
$$
Each right-hand term is a sum of products $d_i d_{a_1}\cdots
d_{a_{2r}}$ times the representation of $(a_1\,i)\cdots
(a_{2r}\,i)=(i\,a_{2r}\,\cdots\,a_1)$. Reversing the last
$2r$ axes introduces $(-1)^r$, and the $s$ choices of center
cancel the factor on the left.

### The closed normalization

The scalar in (1) has magnitude
$$
 \frac{l_j}{2^r}=
   \sqrt{\frac{s}{m\prod_{k=1}^r(p^2-k^2)(q^2-k^2)}} .        \tag{2}
$$
Here is a proof that also identifies the local support of each
coefficient. Fix a single $s$-set and collect its terms in (1) by
sorting the axes increasingly. The resulting group algebra element
$C$ is the sum of all $(s-1)!$ cycles with the sign of the tuple
relative to increasing order. Only the hook $\mu=(r+1,1^r)$ of
$S_s$ contributes to $C$.

To verify this last claim, let $C_\nu$ denote its action in each
ordinary shape of dimension $f^\nu$. The squared Frobenius norm
of left multiplication on the regular representation gives
$$
 \sum_\nu f^\nu\|C_\nu\|_F^2=s!(s-1)! .
$$
Use the usual hook model $\bigwedge^r\mathbf1^\perp$ on $s$
points and let $*$ be its Hodge star. This orthogonal operator
intertwines the action with its sign twist. For the standard
cycle $\tau$ of length $s$,
$$
 \left|\operatorname{Tr}(*^\dagger\rho_\mu(\tau))\right|
 =\prod_{k=1}^r 2|\sin(2\pi k/s)|=\sqrt{s}.
$$
Indeed the zero-sum space splits into $r$ real rotation planes of
the displayed angles. Only wedges with one vector in every plane
contribute to the trace because the star complements each plane's
degree. On this component the star is the tensor product of quarter
turns up to a common sign. The sine product follows by evaluating
$(z^s-1)/(z-1)$ at one and pairing conjugate roots, since doubling
permutes the nonzero residues modulo odd $s$. The trace for each
other cycle differs by exactly its orientation sign. Thus
$|\operatorname{Tr}(*^\dagger C_\mu)|^2=s!(s-1)!$, attaining
the whole regular norm bound by Cauchy–Schwarz. This proves the
support claim and $\|C_\mu\|_F^2=s!(s-1)!/f^\mu$.

In the rectangle the multiplicity of that hook under restriction
to $S_s$ is $f^{\mu^c}$ for the rotated complement. The ratio is
$$
 \frac{f^{\mu^c}}{f^R}
   =\frac{(m-s)!}{m!}\frac{f^\mu}{s!}
        \prod_{x\in\mu}(p+\operatorname{ct}(x))(q-\operatorname{ct}(x)).
$$
For example, apply the ordinary hook and hook-content formulas
$f^\nu=|\nu|!\,s_\nu(1^p)/\prod_{x\in\nu}(p+\operatorname{ct}(x))$.
The $GL_p$ dimensions of $\mu^c$ and $\mu$ agree by determinant
duality, the dimension for $R$ is one, and the removed boxes
under rotation have contents $q-p-\operatorname{ct}(x)$.
Since the hook contents run from $-r$ to $r$, orthogonality of
the blades in (1) gives the normalized squared norm of its
unscaled sum as
$$
 \binom ms\frac{f^{\mu^c}}{f^R}\frac{s!(s-1)!}{f^\mu}
    =\frac m s\prod_{k=1}^r(p^2-k^2)(q^2-k^2).
$$
This proves (2) because $E W_j$ is unitary. Formula (1) also
describes $U W_j U^\dagger$ by replacing the $d$ axes with
$\bar\gamma$ and multiplying by $E$. The cycles still act on
the implicit residual representation, so this formula alone
does not implement the swap.

### A three-term recurrence with public coefficients

Index from $r=0$ and put
$Q_{xr}=\sqrt{m p_x/(2r+1)} f_{r+1}(a_x)$. This orthogonal
matrix transforms corner labels to frequencies. Multiplication
by the corner value is represented by the symmetric tridiagonal
matrix $J=Q^T\operatorname{diag}(a_x)Q$ with entries
$$
 \begin{aligned}
 J_{r-1,r}&=\tfrac12\sqrt{(p^2-r^2)(q^2-r^2)} &&(1\le r<p),\\
 J_{00}&=(m-1+c^2)/2,\\
 J_{rr}&=m+c^2/2-r(r+1)-1/2 &&(1\le r<p).
 \end{aligned}
$$
Tridiagonality follows by polynomial degree and symmetry. The
off-diagonal follows by taking the ratio of consecutive leading
coefficients in (2) after dividing by the square roots of the
frequencies. The first diagonal entry is the normalized trace
of $L_m^2$. To get the rest, let $H_0=\operatorname{diag}(2r+1)$
and $P_0=|0\rangle\langle0|$. Then
$$
 [J,[J,H_0]]=\{J,H_0\}-m(JP_0+P_0J-c^2 P_0).
$$
Indeed $QH_0Q^T$ has entries $m\sqrt{p_x p_y}\,b_x\cdot b_y$
and $Q_{x0}=\sqrt{p_x}$, so this is the corner Gram formula
after clearing denominators. For the square at $a_x=a_y=0$
both sides vanish. The $(r,r+1)$ entry gives
$2(J_{rr}-J_{r+1,r+1})=4r+4-m\mathbf1_{r=0}$, yielding the stated
coefficients. Thus all the corner functions can be generated by
the same recurrence, starting with $f_1=1/\sqrt m$.

## 3. The first two modes

At degree one we have $W_1=E\sum_i d_i/\sqrt m$. In particular,
on a square, **globally**
$$
 W_1=m^{-1/2}\sum_i d_i,\qquad
 U W_1 U^\dagger=m^{-1/2}\sum_i\bar\gamma_i .
$$
This part of the swap can be separated as a known commuting
rotation. The pair sum $H=\sum_i\bar\gamma_i d_i$ is invariant
under a simultaneous real orthogonal change of both sets of axes.
Choose the uniform axis first. Its term is
$(\sum_i\bar\gamma_i/\sqrt m) W_1$ and commutes with every
other pair in that basis and the total parity. Its exponential
takes $O(m+p)$ plane rotations plus a Pauli rotation and inverses.
The remaining terms still require a circuit.

At degree three take
$$
 C_{ijk}=Z((i\,j\,k))-Z((i\,k\,j)).
$$
This alternating family transforms correctly under all permutations.
Write $r_\rho$ for the normalized character of $R$ on a permutation
with nontrivial cycle lengths $\rho$. The ordinary last
Jucys–Murphy operator is $cI$ on the rectangle. The normalized traces
of this operator and its square give
$$
 r_2=\frac c{m-1},\qquad
 r_3=\frac{c^2-m+1}{(m-1)(m-2)} .
$$
Consequently $\operatorname{tr}(C_{ijk}^\dagger C_{ijk})
=2(1-r_3)>0$ using normalized trace. In our leading coefficient
convention, (1) and (2) give
$$
 W_2=-\lambda E\sum_{i<j<k} d_i d_j d_k\otimes C_{ijk},
 \qquad
 \lambda^2=\frac1{2\binom m3(1-r_3)}
           =\frac3{m((m-1)^2-c^2)}
$$
where $\lambda>0$.

## 4. Size of the commutator

After conjugation by $U$ the same expansion has $\bar\gamma_I$
in place of $d_I$. These two families act on separate spins.
Using $E^2=I$ and normalized trace on the full space gives
$$
 \operatorname{tr}\bigl|[W_2,U W_2 U^\dagger]\bigr|^2
 =\lambda^4\sum_{|I|=|J|=3}
                      \operatorname{tr}|[C_I,C_J]|^2 .
$$
Disjoint and identical triples commute. The remaining terms are
as follows, where $22$ denotes two disjoint transpositions.

| Intersection size | Choices of $J$ per $I$ | Normalized squared commutator |
|---|---|---|
| $2$ | $3(m-3)$ | $4-4r_{22}$ |
| $1$ | $3\binom{m-3}2$ | $8+16r_{22}-24r_3$ |

For the last column expand
$-\operatorname{tr}([C_I,C_J]^2)
=2\operatorname{tr}(C_I^2 C_J^2-C_I C_J C_I C_J)$
on $I=123$ and $J=124$ or $145$, grouping products by cycle
type. The [finite checks](../../../tests/test_swap_degrees.py)
also enumerate these two group-algebra identities.

Multiplying the last Jucys–Murphy operator by $(1\,2)$ and taking
normalized trace gives $c r_2=2r_3+(m-3)r_{22}$. Substituting the
character formulas yields
$$
 1-r_{22}=\frac{m-4}{m-3}(1-r_3),\qquad
 1+2r_{22}-3r_3=\frac{m-1}{m-3}(1-r_3).
$$
The sum is now $6m(m-4)\lambda^2$, giving the boxed formula.
The Frobenius norm divided by the square root of the full dimension
is a lower bound on the operator norm. If a unitary $V$ sends
$W_2$ to an operator commuting with $W_2$, then
$$
 4\|U-V\|\ \ge\ \|[W_2,U W_2 U^\dagger]\|
 \ \ge\ \sqrt{\frac{18(m-4)}{(m-1)^2-c^2}} .
$$
In particular any putative full-space extension of the copy swap
acting into $A\otimes V_\beta$ alone fails this test for $m>4$.
The estimate is silent about implementations permitted to keep
acting on $W$, and about the first use of the swap restricted to
the rectangular isotype.

The tests also check all spectator degrees, the uniform and cubic
identities and the full commutator on the $2\times2$ and
$2\times3$ systems. Independent checks cover polynomial leading
coefficients through height eight and the regular norm identity
on hooks through degree seven.
