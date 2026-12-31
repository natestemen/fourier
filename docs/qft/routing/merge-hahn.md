# Fast scattering on rectangular sectors, including finite coupling

The [two-axis merge](merge-fusion.md#1-one-scattering-gate-on-a-permutation-of-size-m)
has an exact solution on the two families of rectangular margins
in the [crossed Hahn identity](../recoupling/crossed-hahn.md).
The **entire time-dependent problem** there is an exterior power.
Its one-particle scattering matrix factors into an ordinary Hahn
transform, two explicit phase functions and a real Hecke transform.
The latter has exponentially small tails about a reversed diagonal.
The band bound in §3 is independent of the size of the matrix.

For coupling $g$ and inverse coupling at most polylogarithmic in
the size and inverse error, the proposed gate costs are

| Input convention | Clean gates |
|---|---|
| One-row channel, supplied hit count | $\operatorname{polylog}(m/\epsilon)$ |
| One-row channel, physical uniform double cosets | $\widetilde O(m)$ |
| Rectangle channel, compact particle or hole subset | $\widetilde O(1+\min(p,h))$ |

Here $m$ is the number of letters, $p$ the smaller rectangle
height and $h$ the minimum width. In compact coordinates all
four carrier indices are spectators. The polylogarithmic
one-particle cost uses the [ordinary integer Hahn circuit of Prakash et al.](https://arxiv.org/abs/2612.17727).
The [elementary spin cascade](../recoupling/hahn-circuit.md#4-independent-linear-cost-construction)
also suffices for a quasilinear bound in $m$ on these sectors.
No efficient change from arbitrary physical permutations to
rectangular coordinates is assumed or proved. Generic four-way
multiplicities are still open.

## 1. A one-particle scattering identity

Use positions split $r,m-r$ and values split $s,m-s$. Write
$x$ for the number from the first position list going to the first
value list. It differs from the bottom-right hit by a constant,
which cancels from the high reference. Use the uniform unit vector
on each double coset. Let $u=\max(0,r+s-m)$, $v=\min(r,s)$,
$N=v-u$. In increasing $x=u,\ldots,v$ the transposition sum less
$\binom m2 I$ has the tridiagonal matrix
$$
  B_{xx}=-(a_x+b_x),\qquad B_{x,x+1}=\sqrt{a_x b_{x+1}},\qquad
  a_x=(r-x)(s-x),\quad b_x=x(m-r-s+x).
$$
Indeed $a_x,b_x$ count swaps increasing and decreasing the hit,
and undirected edges give the geometric mean after normalization.
The real orthogonal matrix $H$ with rows of increasing polynomial
degree $y=0,\ldots,N$, positive leading coefficient and weight
$\binom r x\binom{m-r}{s-x}$ diagonalizes $B$ with eigenvalues
$-y(m+1-y)$. This follows either by the two-row content formula
or the leading term of the difference operator. Let $J$ be the
connection of
$$
 i\tau\partial_\tau \psi=(\tau\,\mathrm{diag}(x)+gB)\psi
$$
from infinity to zero, removing at infinity the diagonal phase
of both terms and at zero the $gB$ logarithmic phase, exactly as
in the two-axis merge.

Set $\ell=\pi g$, $q=e^{-\ell}$, $Q=q^2$. Define $H_q$ by the
[real Hecke transform](../reductions/hecke-barrier.md#1-basis-trace-and-conventions)
at $t=-\ell$. For each $x$ use the normalized positive sum of
words weighted by $q^{\mathrm{inv}(w)}$ on the double coset. For
each $y$ take the output shape $(m-y,y)$, with the positive
horizontal strip vectors for both splits, first $s$ and first
$r$ respectively. This is the entire bi-invariant block. The
generators within the four lists have eigenvalue $q$ on the input
and the two Pieri restrictions occur once each. In particular
$H_q$ is square and orthogonal, with ordinary limit $H$.

Use the continuous branch $h(k)=\Im\log\Gamma(1+igk)$ and
$F(k)=\sum_{j=1}^k h(j)$, $F(0)=0$. Here $F$ is a scalar sum.
The exact formula is
$$
 \boxed{\displaystyle
       J=H^\mathsf{T}\,\mathrm{diag}_y(e^{iA_y})\,
                          H_q\,\mathrm{diag}_x(e^{iD_x}) }       \tag{1}
$$
where
$$
 \begin{split}
 A_y&=2F(m-2y)+h(m-2y+1)-F(m-y+1)-F(y)\\
    &\quad - F(r-y)-F(m-r-y)-F(s-y)-F(m-s-y),\\
 D_x&=F(x)+F(r-x)+F(s-x)+F(m-r-s+x).
 \end{split}                                                     \tag{2}
$$
All four terms in the last line count with multiplicity.

**Derivation.** Make both splits the final join in their respective
trees, using combs inside the four children. The scattering on a
single positive Hecke-symmetric line of length $k$ takes it to the
uniform line with phase
$\sigma_k=d_g((k))^2=\exp(i[F(k)-kh(1)])$.
Indeed the comb formula on a row telescopes to this expression.
Changing the tree on the trivial representation has phase one
in the separated limit since the leading site differences are
powers of $M$ with coefficient one and $g\log M\in4\pi\mathbb Z$.

Use first a position split at $r$ and a value comb. The children
supply $\sigma_r\sigma_{m-r}$ and the remaining root is the
[two-list product with one signed child](merge-charge.md#1-the-identity)
with positive sign and first shape $(r)$. Thus in the full
factorization, including the edge phase of the right index, the
positive right Hecke line in shape $\mu=(m-y,y)$ maps to the
ordinary right line with scalar
$$
 z_r(y)=\sigma_r\sigma_{m-r}
          e^{i\eta_+((r),\mu)}\,\overline{d_g((r))}.
$$
This follows on every input subset by comparing the two Pieri
matrices in that identity. The other side gives $z_s(y)$ by
inversion. The [two-axis product identity](merge-fusion.md#2-the-two-trees)
makes the entire map on these lines
$H^\mathsf{T}\mathrm{diag}(z_r z_s)H_q$ in the ordinary hit
basis at output.

We must remove the operations **before** the final cell.
First process the two position children. Conditional on their
value sets their internal weights are independent Hecke-symmetric
lines. Afterward the placement is symmetric inside each position
child. The remaining weights on the two binary masks, one for
each value child, are $q$ to their inversion numbers. The
inversions between the two value children across the position cut
have a fixed count. This is just length additivity for a sorted
representative. The root position operations internal to each
value child now carry its weighted mask to the uniform mask with
phase $\sigma_{\rm child}$ divided by the two $\sigma$ factors
of its intersection sizes. This last assertion follows by
applying the preceding one-sided identity in the trivial total
shape, or by supplying the two missing child preparations.
Thus the total phase before $J$ is
$$
   \frac{\sigma_r\sigma_{m-r}\sigma_s\sigma_{m-s}}
        {\sigma_x\sigma_{r-x}\sigma_{s-x}\sigma_{m-r-s+x}} .
$$
The resulting physical vector is the ordinary uniform double
coset, so divide out this phase. For clarity, the simplification
of the two remaining strip phases uses
$$
 \eta_+((r),\mu)-\arg d_g((r)) =
 F(m-2y)+\tfrac12[h(m-2y+1)-F(m-y+1)-F(y)+m h(1)]
          -F(r-y)-F(m-r-y).
$$
To check it in [the strip sum](merge-charge.md#1-the-identity),
the old contents run from $0$ to $r-1$, giving
$\theta_{(r)}(d)=h(d-r)+h(d+1)-h(d-r+1)$.
The new intervals are $[r,m-y-1]$ and $[-1,y-2]$.
For each pair of intervals sum
$2K(d-e)=h(d-e+1)-h(d-e-1)$ first over $e$, leaving
only the two endpoints at each end. Within one interval of
length $l$ the unordered sum of $2K$ is
$F(l)+F(l-1)-lh(1)$ for $l\ge1$, zero at $l=0$.
Substitution gives the displayed identity. The two $m h(1)/2$
terms cancel those of the intersection phases, proving (1)–(2).
Empty margins may simply use identity scattering.

## 2. One short sum for a deformed entry

Consider binary masks in **value order**. A letter $A$ indicates
a value sent from the first $r$ positions. For the column $x$ set
$$
   b=s-x,\quad k=r-x,\quad e=m-r-s+x,\quad z=\min(k,b)=v-x .
$$
Use the single mask $I=A^x B^b A^k B^e$. Its amplitude in the
normalized weighted mask on that hit is
$$
        a_x^{\rm mask}=
        \left({s\brack x}_Q {m-s\brack k}_Q\right)^{-1/2}
$$
by the binary inversion generating function. The brackets here
are Gaussian binomials. Let $U_q$ be positive strip induction
from the row $(r)$ and the $m-r$ stars, with the
[Hecke convention](../reductions/hecke-hooks.md#2-a-global-transform-and-its-last-letter-recurrence).
Take its output against the positive strip vector $V_s$ at
$\mu=(m-y,y)$ starting with $s$ top boxes. Since the pullback of
this vector is Hecke-symmetric inside both value lists, each
mask of hit $x$ contributes in proportion to its known weight.
Consequently $(H_q)_{y,x}=\langle V_s,U_q I\rangle/a_x^{\rm mask}$.

To evaluate this inner product, fix the second-row length $l$
just after $A^k$. Take one output order
$$
   T_l=1^s\,2^l1^{k-l}\,2^{y-l}1^{e-y+l},
        \qquad \max(0,y-e)\le l\le\min(y,z).
$$
On that fiber both vectors are multiples of the **same** product
of positive strip vectors on the last two runs of lengths $k,e$.
Indeed the input mask is fixed with eigenvalue $q$ on swaps
inside those two runs and inside the first $s$ labels.
The output $V_s$ has those same eigenvalues. At fixed intermediate
shape each invariant line occurs once. The required strips are
horizontal since $l\le s$ and $y\le r\le s+k-l$.
Let $a_l,b_l$ denote their respective amplitudes on the displayed
orders. With the real conventions this gives
$$
       (H_q)_{y,x}=
       \frac1{a_x^{\rm mask}}\sum_l
          \frac{ (U_q)_{T_l,I}\,V_s(T_l) }{a_l^2 b_l^2}.         \tag{3}
$$
All three strip amplitudes use
[the product of quantum integers](../reductions/hecke-hooks.md#1-signed-parabolic-restriction),
with positive sign. Unlike a projection onto one path of the
full transform, the denominators here have a uniform bound.

The binary induction entry in (3) is a product along this *single*
output order. Let $a',b'$ count $A,B$ through the new letter,
let $j$ be the old second-row length and put $u'=a'-j$,
$v'=b'-j$. In rows $1,2$ and columns $B,A$ the factors are
$$
   \begin{pmatrix}c&d\\d&-c\end{pmatrix},\qquad
   c^2=\frac{1-Q^{v'}}{1-Q^{u'+v'}},\qquad
   d^2=Q^{v'}\frac{1-Q^{u'}}{1-Q^{u'+v'}} .                     \tag{4}
$$
These are the two surviving warped residues of the Hecke stream,
or their one-dimensional limits. In particular the only sign
in (3) comes from the $l$ lower outputs of $A$. Each factor
of type $d$ has magnitude at most $q^{v'}$. The $k-l$ upper
outputs of the last $A$ run have $v'=b-l$. The $y-l$ lower
outputs of the final $B$ run have $v'=b-l+1$. Hence
$$
        |(U_q)_{T_l,I}|\le q^{(k-l)(b-l)+(y-l)(b-l+1)}
                     \le q^{(z-l)^2+y-l}.                       \tag{5}
$$

## 3. An operator bound independent of the matrix size

Let $C=\prod_{i\ge1}(1-Q^i)^{-1}$. Expanding logarithms and using
$e^{2\ell j}-1\ge 2\ell j$ gives
$\log C\le \pi^2/(12\ell)$. Each Gaussian binomial above is at
most $C$, so $a_x^{\rm mask}\ge 1/C$. Both of the other denominators
satisfy $a_l^2,b_l^2\ge 1/C$. Indeed in a two-row horizontal
strip the bottom-first order is canonical. Moving an upper box
ahead of a lower box multiplies the squared weight by
$[d-1]/[d+1]\le Q$ for the positive content gap $d\ge2$.
The sum of weights relative to that order is at most the
binary inversion generating function, again bounded by $C$.

In (3) retain only $0\le z-l,y-l\le L$, writing the resulting
matrix as $G_L$. It has bandwidth $L$ after column reversal.
The following error estimate needs **no dimension multiplier**:
$$
    \boxed{\ \|G_L-H_q\|_{\rm op}
                  \le \frac{2 C^3 q^{L+1}}{(1-q)^2} .\ }        \tag{6}
$$
For fixed row or fixed column the pair $i=z-l,j=y-l$ identifies
the other index and $l$ uniquely. The sum of absolute errors in
either case is bounded by the tail of $C^3\sum_{i,j\ge0}q^{i+j}$
by (5). The geometric mean of maximum column and row sums bounds
the operator norm.

At large $g$, $G_0$ is supported on $y=v-x$ with signs $(-1)^y$.
Since $H_q$ is orthogonal, the magnitudes there differ from one
by at most the right side of (6). Replacing $H_q$ in (1) by the
signed reversal therefore costs at most $4 C^3 q/(1-q)^2$.
The phases in (2) must still be applied. At fixed positive coupling
the wider band permits arbitrarily small error.

### Compiling the band

For target error $\delta$ choose $L$ making (6) at most a small
constant times $\delta$. It is
$O(1+\ell^{-2}+\ell^{-1}\log(2/(\delta(1-q))))$.
An entry uses $O(1+L)$ terms. Formula (4) involves a bounded
number of constant-row, constant-letter runs. On each run the
arguments in $1-Q^i$ are constant or progress by steps of one
in either direction. In a strip amplitude, each run of consecutive
contents contributes a quantum factorial internally. Across two
runs the ratios $[d+1]/[d]$ telescope in the first run, then give
factorial ratios in the second. Thus all magnitude computations
use logarithms of a bounded number of factorials or products
of $1-Q^i$, elementary powers and counts. Use
$$
   \log [n]!=\ell n(n-1)/2-n\log(1-Q)+\sum_{i=1}^n\log(1-Q^i).
$$
The sum after $t$ terms has absolute tail at most
$Q^{t+1}/((1-Q)(1-Q^{t+1}))$. A polylogarithmic cutoff suffices
under the stated bounds on $\ell$. Compute log magnitudes before
exponentiation. Terms are bounded by $C^3$, so $O(\log C)$ extra
bits absorb cancellation and $O(\log(mL/\delta))$ more cover
integer factors, summation and entry accuracy. Underflowing
terms may be clipped at the allotted absolute tolerance.

For example, take a power of two $B_0\ge 2L+1$ less than twice
that bound. Uniformly select a signed offset, flag invalid entries,
compute its column-to-row shift after reversal, and encode the
real entry as a rotation amplitude with scale two. Reverse the
arithmetic, implement the shift cyclically on a padded register,
then undo the uniform offset preparation. The good block is
$G_L/(2B_0)$ on valid inputs, with additional entry error
$O(\delta/B_0)$ **before** normalization if needed. This entry
error adds $O(\delta)$ in the unscaled matrix by its bandwidth.
The least singular value on the valid space is at least
$1/(4B_0)$ after scaling. [Projected singular vector transformation,
Theorem 26](https://arxiv.org/pdf/1806.01838#page=27) implements
its polar isometry with $O(B_0\log(2/\delta))$ calls, using
projected tolerance $O(\delta^2)$ for clean error $O(\delta)$.
If the unscaled matrix is within $\eta$ of $H_q$, its singular
values are within $\eta$ of one, so its polar factor is within
$2\eta$ of $H_q$. This charges all indexed access by arithmetic.

For $F(k)$ in (2) use dyadic intervals $[t,2t)$ truncated at $k$.
On the disk of radius $t$ about $3t/2$, the analytic difference
of $\log\Gamma(1\pm igz)$ divided by $2i$ extends $h$ and has
polynomial growth in $m$ and $g$ by Stirling's bound. The real
interval has half that radius. As in the
[edge-phase computation](frame-geometric.md#6-extracting-an-ordinary-young-carrier)
one can interpolate to error $O(\delta/m)$ with logarithmic degree
and polylogarithmic precision. Sum each polynomial on integer
arguments by power sums, using the binomial recursion for
$(i+1)^{j+1}-i^{j+1}$. The powers require at most
$O(\log(m/\delta)\log(2m))$ additional bits. This prices the
phases even on superposed lengths. The ordinary $H$ uses the
[positive-parameter Hahn construction](../recoupling/hahn-circuit.md).
This proves the first gate bound. To expand or compress a
physical double coset from $x$, choose the child subsets of
positions and values with the specified counts and the four
internal bijections uniformly. These choices are uniquely
recoverable from the permutation. Sorted uniform preparations
and their inverses give the second bound.

## 4. The time-dependent exterior power

Return to the two [rectangular margin families](../recoupling/crossed-hahn.md#1-statement).
Write the heights $p,t$ with $t\ge p$, widths $(r,s,a,b)$,
$r+b=s+a$, with $r=s$ and $a=b$ if $t>p$. The physical size is
$m=pr+tb$. The effective one-row parameters in (1) are
$$
          R=r+p-1,\qquad S=s+t-1,\qquad M=r+b+p+t-2 .
$$
The number of sites is $p+h_0$, $h_0=\min(r,s,a,b)$.
Use the coherent line convention of the crossed Hahn identity.
For the incoming corner $\kappa$ and outgoing shape $T$ let
$$
     X=\{\kappa_i+p-i-\max(0,r-a)\}_{i=1}^p,\qquad
     Y=\{T_{t+i}+p-i\}_{i=1}^p .
$$
These are increasing $p$-subsets after sorting. All four external
carrier indices are fixed spectators.

**Claim.** In the incoming subset basis, the full central cell
is exactly
$$
                        \bigwedge^p J_{M,R,S}(g).                 \tag{7}
$$

To prove this, the hit count is $|\kappa|$ plus a constant and
thus $\sum_{i\in X}i$ plus a constant. The transposition sum
has eigenvalue equal to the content sum of $T$. Up to a constant
this is $\sum_{j\in Y}-j(M+1-j)$. Indeed incrementing
$T_{t+i}$ by one removes the last box from its complementary
top row $p+1-i$. The change in content sum is $2j-M$ with
$j=T_{t+i}+p-i$ before the move. The ordinary change of basis
between $X$ and $Y$ is $\bigwedge^p H$ by the crossed Hahn identity.
Therefore the two Hamiltonian terms are the **sums** of the
one-body operators on the exterior space, up to scalars.
The resonant high block is also additive. A nondiagonal
one-particle move changes just one site and so changes the total
hit. In particular tied total hits introduce no extra mixing.

The exterior power of the single-particle propagator solves
this differential equation by the product rule. Both reference
propagators lift the same way, and each additive scalar is
removed by its corresponding reference. This proves (7) for
every $g>0$, including at degenerate total energies.

To implement (7), antisymmetrize the sorted input sites, apply
(1) in parallel on the labeled registers, and undo antisymmetrization
by sorting. The sign of the sorted order is computable reversibly.
For $h_0<p$ use holes. In fact $\det J=1$ since the full and
resonant generators have the same trace and the high diagonal
phase is removed. Complementary minors therefore use
$\bigwedge^{h_0}\overline J$ with known signs
$(-1)^{\sum X+\sum X'}$ on a transition from $X$ to $X'$.
The complementary sums are computed by subtracting from the full
site sum. This cost assumes the shorter list is supplied and
returned. Conversion from a longer list costs an additional
linear scan. Divide the error budget over the particles actually
used. With the elementary fallback, the cost is
$\widetilde O(1+h_0p)$ by the
[aspect-ratio bound](../recoupling/hahn-circuit.md#5-exterior-powers-and-aspect-ratios).

## 5. Checks and scope

The [simulator](../../../experiments/merge_hahn.py) and
[tests](../../../tests/test_merge_hahn.py) compare (3) with an
explicit sum over binary masks and a Hecke Pieri stream. They
compare (1) with independent integration through size eight and
with permutation-basis cells through size four. The exterior
tests build the diagonal energies from actual parent diagrams
and integrate the resulting many-body equation. They include
unequal heights, coincident total hits and complementary minors.

For equal splits at $g=0.25$, the following are operator norms
of the discarded part of $H_q$ in a dense floating-point run.
These numbers are before the polar correction. Width $L$ means
up to $2L+1$ diagonals.

| Letters | Channels | $L=6$ | $L=10$ | $L=16$ | $L=24$ |
|---:|---:|---:|---:|---:|---:|
| 32 | 17 | 0.00712 | 0.000288 | 0 | 0 |
| 64 | 33 | 0.00745 | 0.000321 | $2.85\cdot10^{-6}$ | $5.04\cdot10^{-9}$ |
| 96 | 49 | 0.00750 | 0.000324 | $2.90\cdot10^{-6}$ | $5.39\cdot10^{-9}$ |

At $m=10^{12}$ with the same coupling and equal splits, the
short-sum calculation evaluates 53 consecutive entries around
$x=m/4$ in each of the rows $y=m/4,m/4+1$. Their two-by-two Gram
matrix is the identity to $10^{-14}$ entrywise. This checks the
entry arithmetic at large size. The operator bound comes from (6).

This implements the full connection on the specified multiplicity
coordinates. In a general two-axis tree the four margins are
arbitrary representations and the matching spaces can carry
large multiplicities. The proof of (7) relies on a specific
ordinary determinant identity and has no such extension here.
For [four copies of $(2,1)$](merge-algebra.md) even the final
connection generally fails the two-particle spectral test.
