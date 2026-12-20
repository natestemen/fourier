# Locality of the Hecke logarithm and a wider transport interval

The [uniform calculation](hecke-uniform.md) uses these pattern
identities with a time-dependent generator to reach $|t|\le c/n$.

Let $F_n(t)$ be the [orthogonal Hecke Fourier matrix](hecke-barrier.md#1-basis-trace-and-conventions)
with real parameter $t$, and let
$$
                W_n(t)=F_n(0)^T F_n(t).
$$
For each **fixed** integer $K\ge2$, and some $c_K>0$ independent
of $n$, there is a proposed $\widetilde O_K(n)$ circuit for
$W_n(t)$ on the entire interval
$$
                     |t|\le c_K n^{-1-1/K}                     \tag{1}
$$
It reduces to **one** simulation of an explicit skew matrix on the
permutation register, with $\widetilde O_K(n)$ other bounded-arity gates.
Tildes include logarithms of size and inverse clean operator error.
There is no call to either Fourier transform. The simulation is
$$
 V=\exp G,\qquad
 G=\sum_{k=1}^{K-1}t^k
       \sum_{r=2}^{k+1}\ \sum_{\substack{A\subseteq[n]\\|A|=r}}
                                 (C_{k,r})_A .                 \tag{2}
$$
Each $C_{k,r}$ is a fixed real skew-symmetric $r!\times r!$
matrix acting on the relative order of the $r$ entries at the
selected positions, independently of their values or spacings.
For example $C_{1,2}$ is the signed half swap in
[the tangent calculation](hecke-barrier.md#2-the-derivative-on-the-actual-permutation-register).
Thus the case $K=2$ recovers the previous $n^{-3/2}$ window,
with only one exponential. The new windows approach $1/n$ in
the exponent. There is no assertion of uniform cost as $K$ grows.
By taking $K$ sufficiently large, the result covers
$|t|\le C n^{-1-\delta}$ for any fixed $C,\delta>0$ with the
constant-size exceptions handled directly. This is a relative
transformation. It does not give $F_n(0)$ from the
large-deformation limit.

## 1. Pattern operators and marked pairs

On a permutation word, $(C)_A$ preserves all entries outside
$A$ and the sorted list of values inside $A$. Within these
fibers it acts by $C$ on the permutations of that list in
increasing **position** order. Denote the sum over all $r$-sets
by $\Phi_{r,n}(C)$. For $r=n$ this map is the identity.
The position and value descriptions are interchangeable for
the sum. For $I_n$ the permutation inversion matrix,
$$
 I_n\Phi_{r,n}(C)I_n=\Phi_{r,n}(I_r C I_r).
$$
Indeed for each input the contributing position sets correspond
bijectively to the sorted value sets, and inversion inverts both
local permutations at the corresponding matrix entry. This also
holds for transposes by the fixed-fiber definition.

Write $s_i$ for the right adjacent swap of positions $i,i+1$.
For matrices $M_{r,j}$ indexed by $1\le j<r$ set
$$
 \Psi_{r,n,i}(M)=
       \sum_{\substack{|A|=r\\\{i,i+1\}\subseteq A}}
                       (M_{r,j(A)})_A ,
$$
where $j(A)$ is the rank of $i$ in $A$. Call the two specified
positions the marks. The left convention uses the same definition
on inverse words, so the marks are a pair of consecutive values.
The following rules will be used on either side.

* $[\Phi_{r,n}(C),s_i]=\Psi_{r,n,i}(([C,s_j])_j)$.
  Conjugation by $s_i$ permutes the terms containing fewer than
  two marks, since no relative order of chosen positions reverses
  on those terms. Subtract the conjugate and multiply by $s_i$.
* The commutator of a sum of order $r$ with a marked sum of
  order $l$ is a sum of marked terms of orders at most $r+l-1$.
  Disjoint terms commute. On a union of intersecting sets the
  commutator is a matrix on the relative ranks, since comparisons
  before and after each local rearrangement can be done in these
  ranks. Summing over ways to choose the two sets inside the union
  produces a coefficient depending only on the union's size and
  the local ranks of the marks.
* Products of marked sums on the same pair require only the
  union of the two supports. In particular a fixed adjacent
  swap or its diagonal ascent sign costs no extra positions
  when multiplying an already marked sum.

In each statement the matrices defining the sums are independent
of $n$. A marked expansion is unique as a **family across all**
$n\ge2$. Take the order-two coefficient by setting $n=2$,
subtract its lifts, and continue at $n=3,4,\ldots$ for every
possible location of the marks.

## 2. Exactly $k+1$ sites suffice at order $k$

Use the centered regular and pulled-back Young generators
$r_i(t), b_i(t)$ of [the relative circuit](hecke-barrier.md#2-the-derivative-on-the-actual-permutation-register).
One has $W r_i W^T=b_i$, with $W=W_n(t)$, and on each side
$$
 r_i(t)=\operatorname{sech}(t)s_i-\tanh(t)D_i,\qquad
 b_i(t)=s_i+B_i(t)
$$
for the corresponding diagonal ascent sign $D_i$. Use a formal
logarithm at the identity
$$
          \log W_n(t)=\sum_{k\ge1}t^k A_{k,n}.
$$
Every coefficient is real skew-symmetric by orthogonality.
No convergence estimate on the logarithm will be required.

For $d\ge2$, $[t^d] B_i(t)$ has a marked expansion of orders
at most $d+1$. In fact [the JM formula](hecke-barrier.md#41-pulling-back-the-young-corrections-without-the-qft)
and its [divided series](hecke-barrier.md#5-a-wider-interval-by-removing-the-first-derivative)
give
$$
 B_i(t)=t^2 s_i K_2(tD,t)+t^2 D H_2(tD,t),\qquad
 D=J_{i+1}-J_i.                                                \tag{3}
$$
The $J$'s are ordinary JM sums in permutation coordinates.
The scalar functions are analytic around zero. The degree in
$D$ at this order is at most $d-1$. Each factor $D$ touches a
mark and at most one other position, constrained to precede
the marks. In fact
$D=s_i+\sum_{a<i}((a\,\, i+1)-(a\,\,i))$. Thus all conditions
in the expansion depend only on ranks in the union, even for
repeated indices.

Assume by induction that for every $l<k$,
$A_{l,n}$ has the form $\sum_{r=2}^{l+1}\Phi_{r,n}(C_{l,r})$.
The induction starts with the empty sum, and $A_{k,1}=0$ for
all $k$. Put $G_{<k}=\sum_{l<k}t^l A_{l,n}$. Expanding
$W r_i W^T=b_i$ formally gives
$$
 [A_{k,n},s_i]=[t^k]\left(b_i-
             \exp(\operatorname{ad}_{G_{<k}})r_i\right),
 \qquad \operatorname{ad}_X(Y)=[X,Y].                          \tag{4}
$$
The right side has a marked expansion through order $k+1$.
For terms starting at $s_i$, the innermost commutator of
degree $l$ costs at most $l+1$ positions by the first rule.
For a positive-degree coefficient of $r_i$ we already have
two marks. Each further commutator of degree $l$ adds at most
$l$ positions. Both arguments apply to the left generators by
inverting the old coefficients.

Define $C_{k,r}$ for every $r$ successively by
$$
 C_{k,r}=A_{k,r}-\sum_{j=2}^{r-1}\Phi_{j,r}(C_{k,j}).
$$
Taking the right commutator gives exactly the triangular marked
expansion with coefficients $[C_{k,r},s_j]$. The left commutator
gives the analogous coefficients on inverse words. By uniqueness
and (4), for $r>k+1$ the matrix $C_{k,r}$ commutes with both
ordinary regular actions of $S_r$. It is therefore a real scalar
on each two-sided block, since those blocks are multiplicity
free. Being skew-symmetric it vanishes. This proves (2) for the
truncated logarithm by induction.

All the finitely many constants for fixed $K$ can be computed
over the rationals. Solve (4) at $n\le k+1$ with the linear
constraint of skew-symmetry, using both sides. The same
two-sided argument gives uniqueness, and existence was proved
using the formal logarithm. Equation (3), the regular series
and the induction give rational right sides. This calculation
does not require the numerical Fourier transform.

## 3. A small residual in linear-combination normalization

Let $\theta=n|t|$ and
$$
                   E_i=V r_i(t) V^T-b_i(t).
$$
Uniformly in either side and mark, the residual has a linear
combination of elementary products of normalization at most
$$
                        C_K n^{-1}(C_K\theta)^K                 \tag{5}
$$
for sufficiently small $\theta$. Here a normalization $a$ means
that a block-encoding circuit gives the matrix divided by $a$ in
its clean corner. A signed coefficient bound with a coherent
sampling procedure suffices. In particular no implementation of
$V$ is used in this step.

Keep the tails of degree $d\ge K$ of the adjoint series and
of (3). All smaller-degree terms cancel by (4). The latter
tail has normalization at degree $d$ at most $C^d n^{d-1}|t|^d$,
by the analytic coefficient bounds and the $2n$-term padded
expansion of $D$. For the former, fix a coefficient of degree
$a\ge0$ in $r_i$, then $j$ successive commutators with
$t^{k_l}A_{k_l,n}$, where $1\le k_l<K$ and
$a+\sum_l k_l=d$. The coefficient of $r_i$ has normalization
at most $C^{a+1}$ and acts on the two marks. At commutator
number $l$ the current union has size at most $2+(l-1)K$.
Choose a term of order $r\le k_l+1$ meeting this union.
There are at most $C_K l n^{k_l}$ choices, including its
matrix normalization and the two product orders. At $a=0$
use the first rule of §1 at the first commutator. The chosen
support has to contain **both** marks, so this first count
is at most $C_K n^{k_1-1}$. At $a>0$ the degree of $r_i$ already
supplies the required saving of one power of $n$. Thus at
fixed degrees the product normalization is at most
$$
           \frac{C^{a+1} C_K^j j!}{j!}\,n^{d-1}|t|^d .
$$
The denominator is from the exponential. The number of
compositions and the choices of $a$ can be absorbed into
$C_K^d$. This proves the convergent bound (5).

Here and below the sums have efficient coherent selectors.
For clarity, one implementation uses the following padding.

1. Use degree slots $K\le d\le J$ weighted by a geometric
   majorant, with $J=O_K(\log(n/\eta))$ for target additive
   error $\eta$ in the small block. Use a public upper bound
   for $\theta$ in (1), with the magnitude and sign of $t^d$
   included in the selection flag. This gives a fixed
   normalization across parameter values. A composition can be
   sampled from independent break bits, with a separate choice
   of the initial degree, rejecting invalid choices.
2. At a commutator choose one already used site in at most
   $2+(l-1)K$ slots and the remaining $r-1$ sites by independent
   ranks in $[n]$. Require the first chosen site to be the
   smallest in the intersection with the current union, with
   the other chosen sites distinct and sorted. This counts each
   support once. At the special first step include both marks
   and draw only $r-2$ additional sites. Pad ranks to the next
   power of two if desired. At most $C_K^j j!$ is lost apart
   from the displayed powers of $n$. The factorial is canceled
   before normalizing. Choose either product order with the
   appropriate sign at each commutator. A constant-size matrix
   on relative ranks can use a blocked linear combination of
   entries or a unitary dilation. The output has the same sorted
   values, so the auxiliary sorted list is erasable.
3. The $D$ powers use individual swaps or their negatives,
   rejecting padded indices. Scalar coefficients through degree
   $J$ use the [series arithmetic](hecke-barrier.md#41-pulling-back-the-young-corrections-without-the-qft).
   All products, compositions and rejection tests have bit costs
   polynomial in $J$ and $\log n$ at fixed $K$. Retain the term
   choices through the product, use fresh success flags, then
   undo the selector. Each requested position uses a scan.
   Positions specified on the left can use inverse words by
   sorting. The charge per block is $\widetilde O_K(n)$.

## 4. Solve the commutator system before the global average

The earlier direct fixed point would still pay $O(n^3t^2)$
for the Young deformation. Here the required contraction for
that part will be $O((nt)^2)$.

Let $U=W V^T$, and let $X_i=[U,s_i]$ on either side. Since
$U(b_i+E_i)=b_i U$,
$$
                   X_i=-U E_i-[U,B_i].                        \tag{6}
$$
Write $[U,B_i]=(\mathcal B X)_i$ by expanding (3) and
telescoping the commutator through each word. Each factor $D$
chooses from at most $2n$ signed transpositions. Write such a
transposition as an adjacent word of length at most $2n$ on the
same side. For the coefficient of degree $d$ there are at most
$1+2nd$ slots at which to put an $X_j$. The degree bound in
(3) gives total normalization
$$
      \|\mathcal B\|_{\rm sel}\le
       \sum_{d\ge2} (1+2nd)\, C^d n^{d-1}|t|^d
                             \le C'\theta^2 .                  \tag{7}
$$
The norm on the left denotes the selector bound per output
index. It also bounds the operator norm for lists in the maximum
of their operator norms. Select one adjacent slot uniformly,
rejecting padding. Its prefix and suffix involve only the other
transpositions and two partial strings of a single adjacent
transposition word. Each partial string is a product of at most
two interval cycles. Compute their position maps by comparisons
and perform the whole permutations by sorting. The cost of
implementing a slot is $\widetilde O(n)$, including its inverse.

Use $c_K$ small enough for (7) to be below $1/4$. For any
matrix $Y$ define the list
$$
       \mathcal X(Y)=-(I+\mathcal B)^{-1}(Y E_i)_i .
$$
Then $\mathcal X(U)=X$. Select the Neumann series using geometric
weights. Each selected term contains exactly one $Y$, with
known products on both sides. Its total normalization summed
over all lengths is at most twice (5). Truncating lengths and
degrees to $O_K(\log(n/\eta))$ gives additive error $O(\eta)$
for $\|Y\|\le1$ by the geometric bounds. The nested selections
generate a **single** sequence of active indices, followed by
one residual call and reversal of the controls.

## 5. Recover the small relative correction

Let $\mathcal P$ average conjugation by the two ordinary
regular actions. Use their padded adjacent words of total
length $N=n(n-1)$ for an independent uniform pair of
permutations. Write $p_l$ for the ordinary prefix before slot
$l$ and $i_l$ for the marked side and index there. Define
$$
      \mathcal S(Y)=\mathbb E\sum_{l=1}^{N}
          p_l\,\mathcal X(Y)_{i_l} s_{i_l}\,p_l^T ,
$$
setting dummy slots to zero. The identity
$X_i s_i=U-s_i U s_i$ telescopes to
$\mathcal S(U)=U-\mathcal P(U)$. A uniform slot with its public
multiplier $N$ and [the insertion prefix decoder](hecke-barrier.md#43-coherent-selection-and-cleanup)
implement the selection with normalization
$$
                  O_K\left(n\theta^K\right).
$$
This is at most $1/32$ on (1) after decreasing $c_K$.
In particular we have charged the full twirl word length
**only once** outside the commutator inverse.

For $D_*=U-I$ we now have
$$
 D_*=\mathcal S(I+D_*)-\tfrac12\mathcal P(D_*^T D_*).
$$
Indeed $\mathcal P$ has symmetric real image and $U$ is orthogonal.
Continuity from $t=0$ and the norm inequality keep $\|D_*\|<1/4$.
The [tree construction](hecke-barrier.md#42-a-fixed-point-with-a-small-linear-part)
therefore applies with $\mathcal S$ in place of the former unary
map. Its total weight is less than two including the identity,
and degree $J=O(\log(1/\epsilon))$ suffices for compressed error
$O(\epsilon^2)$. Only $O(J)$ nodes occur in a selected term.
Each unary node places its unique child once, with polynomially
many slots in $\log(n/\epsilon)$ from §§3–4. The binary-node
average, adjoint products, and the single cubic amplification
are unchanged.

Allocate inverse-polynomial shares of $\epsilon^2$ in $n$ and
the truncation lengths to the analytic truncations and the
compressed blocks. For example a per-index residual error is
multiplied by at most $2N$ in the linear map, and an inverse
error is bounded using (7) on each side of the perturbation.
All selector bounds allow a constant margin by reducing $c_K$.
In the ball of radius $1/4$ the fixed point has contraction
factor at most $1/32+1/4$, so map errors cost only a constant
extra factor. Use the real transposed product for each ideal
adjoint. The elementary implementations and their literal
inverses can then share a separate unitary hybrid budget.
As in the [earlier compilation](hecke-barrier.md#43-coherent-selection-and-cleanup),
the compressed error after amplification gives at most its
square-root order in clean vector error. This proves
$\widetilde O_K(n)$ additional gates and workspace, including
control preparation, synthesis and cleanup. Run $V$ first and
this correction second, since $U V=W$. The simulation itself
needs clean error $O(\epsilon)$, with no dependence on the
truncation degrees or the number of twirl slots.

## 6. Simulation of the truncated logarithm

Use one site per permutation entry, with alphabet size $n$.
Extend each local matrix by zero when its arguments have ties.
It remains real skew-symmetric, and the permutation subspace
is reducing. Let $H_A$ collect the terms of (2) for a single
$r$-set $A$. With $(n-1)_{r-1}$ the falling factorial,
$$
 (n-1)_{r-1} \sum_{k=r-1}^{K-1}|t|^k\,\|C_{k,r}\|
      \le \sum_{k=r-1}^{K-1}\theta^k\,\|C_{k,r}\|
      \le C'_K\theta .
$$
An enlarged $C'_K$ also works with the sum of absolute matrix
entries instead of the norm. For public $\eta=C'_K c_K n^{-1/K}$
we can thus block encode $(n-1)_{r-1}H_A/\eta$ at unit
normalization when the selected sites are together. Compute
their relative ordering in increasing site order, act on
the constant-size rank register and erase the sorted values.
Ties use a zero success block. All entries use constant-degree
polynomials with known coefficients and polylogarithmic
arithmetic. The [short dense evolution circuit](mean-field.md)
therefore applies with $R=K$ and $\delta=1/K$. This completes
the gate bound on (1).

The [tests](../../../tests/test_hecke_packets.py) reconstruct
the low-order constants from small linear systems and compare
their lifts to the actual relative matrix and both sets of
marked commutators. These are finite checks of the identities.
The full gate sequence has yet to be compiled.
