# An auxiliary target for every fixed sublinear power

Consider [signed replacement](merge-flow.md) at exact balance
$p=k$ after twisting parity. Put $L=2+\log((k+2)/\epsilon)$.

**Proposed quasilinear range.** Fix any $\tau>0$. On one
specified marked axis suppose the marked diagram $\beta$ has
$$
       \max(\beta_1,\ell(\beta))\le w\le k^{1-\tau}.
$$
Then the proposed physical circuit costs
$\widetilde O_\tau(k)$ bounded-arity gates at all ranks, with
both carriers arbitrary and no representation labels supplied.
Fixed logarithmic factors in the hypothesis can be absorbed by
decreasing $\tau$. The same compressed circuit works through
any $s=\sqrt{k/p}\le1$. As usual actual orbit conversion adds
$\widetilde O(k+p)$.

The [order estimates](#7-keeping-track-of-the-order) extend
this to $w\le k\exp(-c\log k/\log\log k)$ for fixed $c>0$,
and give a separate $\widetilde O(k\exp(O(\sqrt{\log k})))$
bound with arbitrary height under the one-axis width gap.
The [rectangular obstruction](#8-a-fixed-depth-obstruction-at-linear-width)
shows what fails at half-width.

This strengthens the square-box case of the
[third-commutator sweep](merge-cascade.md). The new point is
an **all-orders** bracket estimate. The order used depends
on $\tau$. Its constants deteriorate rapidly as $\tau$ tends
to zero. This proof gives no quasilinear bound at $w=c k$.

For a sense of scale, $\tau=0.1$ permits $w\le251188$ at
$k=10^6$ in the asymptotic family. Even the simple choice
of order 22 for the outer sum uses $3^{10}=59049$ copies
of a second-order sweep before precision extrapolation.
The parameter-dependent part can need higher order still.
This illustrates the overhead of this particular construction.
The actual gate count at this size remains unpriced.

Enlarge $w$ to at least $\sqrt k$, decreasing $\tau$ to at
most $1/2$. Fixed constant multiples of the box side are
harmless. Write $\sigma=\sqrt{w/k}$. We can assume $k$ exceeds
any needed fixed polynomial in $L$ depending on $\tau$, using
the [polynomial circuit](merge-shift.md) otherwise. In
particular $\sigma$ times any particular fixed polylogarithm
used in the proof can be made small.

## 1. Closing the brackets without expanding the diagrams

Allow $m=k$ or $m=k+w$ sources and $k$ targets. Each source is
a register with values $0$ (blank) and $1,\ldots,k$. Put the
unused targets in a symmetric Fock register, one particle per
unused value. With $b_a$ the ordinary boson annihilation
operator, legal states have one occurrence of each target
across the sources and this register. An insertion on a set
of sources with weights $f_i$ of modulus at most one is
$$
   C_f=k^{-1/2}\sum_{i,a>0} f_i |a\rangle\langle 0|_i\,b_a .
$$
Creation and its adjoint preserve the legal space with the
desired unit amplitudes before the common scaling. These
reservoir coordinates are for **analysis** only.

Use an auxiliary alphabet of size $k+1$, $o=|0\rangle$,
$P=I-oo^\dagger$, a column $B$ with entries $b_a$ and
$b_0=0$, and the operator matrix
$$
  (S_f)_{ij}=\sum_v f_v |j\rangle\langle i|_v .
$$
This is a weighted sum of swaps with the auxiliary letter.
Then $\sqrt k C_f=o^\dagger S_f B$. Extend $C_f$ by identity
on an open auxiliary index when taking brackets. The exact
relations are
$$
 \begin{aligned}
 \sqrt k[C_f,S_g]&= S_{fg}B o^\dagger-B o^\dagger S_{fg},\\
 \sqrt k[C_f,B^\dagger]&=o^\dagger S_f P,\qquad [C_f,B]=0 .
 \end{aligned}                                                   \tag{1}
$$
Follow by matrix-unit multiplication and $[b_a,b_b^\dagger]
=\delta_{ab}$ on positive indices. Take adjoints for deletion.
The order of operator products in (1) matters. In particular
there is no free sum over an auxiliary index after taking norms.

Here is why each $S_f$ costs $O(w)$ and each $B,B^\dagger$
costs $O(\sqrt w)$ in products of polylogarithmic length.

* Initially the occupied permutation type $\nu$ is contained
  in $\beta$ and $N=k-|\nu|\le O(w)$ by Pieri. The source
  position type is obtained by a horizontal strip of
  $m-k+N=O(w)$ blanks. Hence its width and height are
  $O(w)$. This is a statement about the permutation action
  on the source **positions**, even in reservoir coordinates.
* For an indicator $f$ the restricted positions still have
  shapes inside that box by branching. On adjoining the
  auxiliary position the sum of swaps is the last JM
  element, of norm at most the maximum possible absolute
  content of an added box. General $f$ is an integral of
  indicators with total variation at most four by thresholding
  real and imaginary parts. A weighted sum of swaps can
  enlarge the bounding box by at most one on output. For
  each individual swap restrict to the other $m-1$ positions
  and reinduce one. This argument requires no promise about
  the auxiliary state after an earlier operation.
* $B^\dagger B$ is the particle count, so the column on
  degree $n$ and its adjoint on degree $n-1$ have norm
  $\sqrt n$. Only polylogarithmically many particles can be
  added in the products under consideration.

Consequently every length-$r$ Lie word in these insertions
and deletions has norm
$$
                  (Cr)^{Cr}\,w\,\sigma^r                       \tag{2}
$$
as an upper bound on the target sector, for $r$ through any
fixed polynomial in $L$ needed below. Start with $C_g$ or
its adjoint, of cost $O(w\sigma)$. In the derivation rule,
replacing a swap by (1) adds a factor $O(\sigma)$, and
replacing a reservoir endpoint by a swap has the same ratio.
There are at most $O(r)$ choices at a derivation. Jacobi
handles other bracketings. All complete letters preserve
the target type.

Allow also unscaled counts of blanks in any fixed source
subset, or $N$. A count has cost $O(w)$ on the sector and
its bracket with $C_f$ is a signed restricted $C_f$. Move
count brackets down by the derivation rule. Thus in (2) use
the total length in the combinatorial factor but count
only insertions and deletions in the exponent of $\sigma$.

## 2. From small high brackets to precision

Here are details of the extrapolation rule used below. Suppose
mixed Lie words of lengths $a$ from a **fixed constant** $a_0$
through $O(L)$ have norm at most $L^{C a}$ on a common reducing
space. For lower orders allow $k^{O(1)}L^{Ca}$. For a sum of
polylogarithmically many terms, absorb their absolute weights
and their number in the powers of $L$. We can simulate a sum
or a bracket to inverse polynomial error using only
polylogarithmically many controlled exponentials of its letters
and polylogarithmic additional arithmetic. The same applies
to a right equation by including translation as in the
[echo splitting proof](merge-echo.md#1-precision-convention-and-splitting),
counting each derivative in the length. Pure translations
cancel from the error.

For a sum take a **fixed** symmetric formula of order at
least $a_0$ by the triple compositions of that proof.
For a bracket take the fixed group-commutator formula there
raised to log error degree at least $a_0+2$. Let $V(t)$ be
the formula, $H$ the target, $d=1$ or $2$ respectively. For
integer $r$ use $V(t/r)^{r^d}$. For $J=\lceil C_0 L\rceil$
and $|t|$ sufficiently small inverse polylogarithmic, the
following expansion holds for the cubic interpolation nodes
$r=\mathrm{poly}(J)$:
$$
 e^{-t^d H} V(t/r)^{r^d}
       =I+\sum_{a=1}^J t^a P_a(1/r)+O(2^{-J}),
 \qquad \deg P_a\le a,\quad P_a(0)=0.                           \tag{3}
$$
In fact the formal logarithm of the repeated product is
$t^d H+\sum_{a>d}t^a r^{d-a} V_a$, proving the polynomial
assertions without assuming convergence. For the norm bound
differentiate the left side times its inverse on the right.
Expand the resulting conjugations by iterated integration
through weight $J-1$, counting a target bracket as two letters.
All nonzero coefficients involve lengths at least $a_0$
by the order condition. At degree $a-1$ the bracket length
is $a$, and the first remainder has length $J+1$ or $J+2$.
The exact outer conjugations preserve the norm. The number
of copies, coefficients and choices cost $L^{O(a)}$ since
the node cap is polynomial in $J$. Thus coefficients are
bounded by $L^{O(a)}$ and the remainder by
$L^{O(J)}|t|^J$. Solve for the error product by coefficient
matching. The same bounds hold after summing compositions
of each degree. Substituting the truncated polynomial gives
exponentially small defect by the geometric bound. Integrate
against the exact skew generator as in the
[sweep estimate](merge-sweep.md#3-extrapolating-a-sweep).
For translation the product has zero net shift and acts
pointwise, so the same argument uses shifted sampling points
on an extended interval.

Use the [cubic interpolation weights](merge-fixed.md#7-stable-interpolation-even-with-growing-h)
at zero and clean the constant-weight combination by oblivious
amplification on the reducing sector. The ideal adjoint has
the same guarantee. Repeat short segments for polylogarithmic
times. Every use below has fixed nesting depth depending on
$\tau$, so the total overhead remains polylogarithmic. Local
errors can be reduced polynomially throughout.

## 3. A narrow outer sweep and unrestricted inner echoes

Take $a_0$ sufficiently large compared with $1/\tau$. The
factor $w\sigma^{a_0}$ is at most one. Partition the sources
deterministically into groups of size at most $w$. Use §2 on
the sum of their insertion quadratures. A fixed-order formula
uses a constant number of full forward and backward sweeps
per copy. The estimate (2) applies to **ordered sums** of
brackets within each sweep by the
[Fourier ordering argument](merge-cascade.md#2-extrapolation-with-only-third-brackets-small).
Indeed for each weak order of group indices expand successive
equalities and inequalities in discrete Fourier series of
absolute sum at most $O(\log k)$ per constraint. The resulting
letters have arbitrary bounded source weights. The choice of
sweep and weak order costs only $(Ca)^{Ca}$ at length $a$.
The integral remainder can fix the last group at an extra
factor $O(k)$ so its exact outer conjugation is shared.
This polynomial loss at degree $J$ is absorbed in the
remainder. This replaces the polylogarithmic term count
assumption of §2. It also works when inserting only on an
indicated subset or changing signs on any sources.

Every sweep passes the unused target list of size $O(w)$
between groups. The active alphabet for a group comprises
these targets and those already used in the group. Its size
is $O(w)$, and remains fixed through the update. Recode to
local names by sorting. Use a global list size check at both
ends as in the [two-sweep circuit](merge-cascade.md#3-one-outer-sweep-with-an-inner-sweep-at-each-group).
Overflow is zero on the ideal target sector. The local
simulation below is accurate on arbitrary legal local inputs,
so this check does not require a local shape promise.

For the local update use the [collision parity echo](merge-echo.md#2-collision-parity-and-two-counts)
on $O(w)$ slots and targets, **still at edge weight**
$1/\sqrt k$. The free rotations here are local blank to
uniform-target rotations, with their angles scaled by the
square root of the active alphabet size divided by $k$.
An empty alphabet gives the identity. Each free factor and
the parity cost $\widetilde O(w)$ gates.

For precision, apply (3) to the two free terms with the
following modification for leakage. A length-$a$ bracket
on inputs of maximum target multiplicity $b$ has bound
$(Ca(1+b))^{Ca}w\sigma^a$ by the connected count of the
echo note with $O(w)$ choices per vertex and $a$ flips.
The combinatorial constant follows by enumerating the
equality patterns and product orders. The sector in the
coefficient argument may be enlarged to multiplicity
$1+3J$ since any degree-$a$ product of brackets adds at
most $a$ copies. For the integral remainder use the second
count of the echo note starting at multiplicity $1+3J$.
The interface norm is at most $C\sqrt{z+1}$ and total
absolute time is bounded, since only a fixed-order sum
formula is used with repetitions scaled by $1/r$. Thus
the tail above $b=C'J^3$ is smaller than
$k^{-O(J)}2^{-2J}$ for any needed fixed constant, by the
factorial estimate. This also covers conjugations by the
averaged generator, which has the same interface bound.
Use the crude whole-space bound $(Ck)^{J+2}$ on this tail.
Consequently the defect estimate holds on the coefficient
polynomial applied to legal inputs. The exact solution
preserves legality, so both directions can be cleaned.
No small local hole bound is required. The sweep costs
$\widetilde O((1+k/w)w)=\widetilde O(k)$.

This proves quasilinear rotations for each required $C_f$
quadrature with uniform, subset or sign weights, also on
the extra-source space.

## 4. Multiplication, counts and conjugation

For later use divide an extensive observable by $w$ and
assign it a nonnegative degree $d$ if it participates in
the following mixed estimates with the other normalized
observables:
$$
     \|\text{length-}r\text{ bracket}\|
       \le L^{C r}\,w^{1-r}\sigma^{\sum_i d_i}.                \tag{4}
$$
We need the estimates for $r$ through fixed polynomials
in $L$, increasing the polynomial when passing to earlier
construction levels. Counts divided by $w$ have degree zero
and $C_f/w$ has degree one. The following rules preserve
these estimates.

* Products add degrees, as does $w$ times a bracket.
  For products use Leibniz. The resulting products of
  brackets of lengths $r_i$ satisfy
  $\sum_i(r_i-1)=r-1$. For a scaled bracket contract one
  extra bracket and cancel its $1/w$.
* Bounded smooth functions of a fixed number of commuting
  Hermitian normalized quantities have degree zero if their
  Fourier coefficients have moments of order $r$ bounded
  by $L^{O(r)}$ for the required orders. This follows by
  the exponential integral rule of the
  [echo note](merge-echo.md#4-bounds-under-further-composition).
  At most two exponentials open per bracket. The resulting
  number of choices is $(Cr)^{Cr}$ for fixed construction
  depth, and the Fourier frequencies have total moment
  order $O(r)$. The smooth cutoffs of that note have these
  bounds by their stretched exponential decay. We can keep
  the positive degree of an argument for a function vanishing
  at zero by explicitly factoring the argument.
* Conjugating by $\exp(i t w F)$, with $F$ Hermitian of
  **positive** degree and $|t|=\mathrm{poly}(L)$, preserves
  degree. For precision in this assertion expand each such
  conjugation through $J'=C'(r+1)L^2$ brackets. Each extra
  extensive bracket supplies a factor $\sigma$ or smaller,
  paying for $|t|$ and all polynomial losses in its order.
  More explicitly the bound for a summand of total added
  length $u$ is (4) times $L^{O(r+u)}\sigma^u$, including
  choices of lengths. The single-conjugation integral tail
  has norm bounded by $(L^{C''}\sigma)^{J'}$ by (4) and
  unitarity. This absorbs even the loss $w^{r-1}$ and all
  fixed-degree factors in (4) when using crude products
  for terms containing a tail. Choose the power threshold
  for $k$ after fixing the required polynomial orders in $L$.
  Only a fixed number of levels are used.

Consequently sums and brackets of **positive-degree**
extensive skew observables can use §2, with $a_0>2/\tau$
if every degree is at least one. Products retain efficient
quadratures by the [scalar phase and polarization rules](merge-echo.md#5-scalar-phases-at-extensive-scale)
with extensive scale $w$. In those rules the sum or
difference of Hermitian parts needs positive degree, so
we explicitly center scalar functions before using
polarization. A pure count phase can always be applied
directly. The rules give polylogarithmic overhead per
construction level.

## 5. A small reservoir of additional sources

To implement the weighted erasure of the
[width-gap construction](merge-vacuum.md#3-computing-both-hidden-strip-phases-with-empty-sources)
one needs conjugation by $X$, the target move divided by $k$.
On the original space the identity
$$
    [C,C^\dagger]=2X+(k-N-N^2+c_\alpha-c_\beta)/k
$$
for full insertion $C$ gives these conjugations for equivariant
operators. Omit the marked scalar and implement the count
correction, dropping the constant as well. The normalized
generator has degree two by (4), since $w/k=\sigma^2$.
The exponential is quasilinear by §§2–4. All mixed bounds
here can use this representative for $X$ since only
conjugations are needed.

Append **$w$** blank sources for the target strip construction.
A new difficulty is that insertion on these sources alone
does not preserve the enlarged source type. Dropping that
type's central scalar in the preceding identity would be
incorrect. Here is a correction.

Let $b$ count occupied extra sources and $n=k-N$. On the
enlarged space the full insertion satisfies
$$
 [C,C^\dagger]=X+\frac{M_{\rm src}+n-N(N+w)}k ,
$$
where $M_{\rm src}$ moves occupied sources to blank ones.
This follows by cancellation of disjoint pairs, with the
two possible common endpoints giving the two move sums.
Average with conjugation by $(-1)^b$, equivalently changing
the signs of the extra insertion weights. This removes just
the moves between real and extra sources. On the symmetric
extra-source subspace their internal move sum is $b(w-b)$.
Subtract $[b(w-b)+n-N(N+w)]/k$ using count phases. The
remaining generator on this subspace is
$$
                        X+M_{\rm real}/k .                     \tag{5}
$$
Here $M_{\rm real}$ moves only between real sources. It
commutes with $X$ and with extra-source insertions and
deletions. Indeed it preserves the set of used targets,
and a target move follows the occupied edge when it changes
source. Thus (5) gives the correct conjugations. The
averaged generator on the whole enlarged target sector,
with count correction and irrelevant scalar removed, again
has normalized degree two. Use §2 on that sector. Only the
completed average has to respect the extra-source symmetry.

Let $G_0,G_f$ insert on the extra sources as in the
[blank compression](merge-vacuum.md#3-computing-both-hidden-strip-phases-with-empty-sources).
All normalized insertions have degree one. Apply the smooth
Fourier filter to the creation gap using (5). The cutoff
can be fixed on a constant interval because $|c_x|,N=O(w)$.
This gives quasilinear quadratures by (4) and §2, also of
degree one. Use the same procedure on the original space
for the weighted deletion. The compression identity becomes
$$
       s^2[G_0^\dagger,G_f]\big|_{b=0}=w L_\beta,
       \qquad L_\beta=1-B_\beta^{-1}.                          \tag{6}
$$
Take the Hermitian part as before. Its normalized degree is
two. Its evolution costs $\widetilde O_\tau(k)$, and the
original sector is recovered after the extra sources are
removed. To get the other phase, exchange the axes. The
opposing type has width at most $2w$ and height at most
$w+1$ by the horizontal strip, so the same circuit estimates
apply with constant changes of the caps.

## 6. Returning to the full signed replacement

We detail the mixed estimates across the two axes, since
separate circuit bounds for each factor would be insufficient.
On the enlarged target sector, the original insertions
restricted to real slots preserve $b=0$. Their brackets
with the completed commutator in (6) can therefore be
estimated before compression using (4). The representative
of the original move in §5 uses only the real insertions
and counts and can be included there too. On the original
space the resulting operators preserve both marked types.

On each fixed pair we may now write
$$
 B_\alpha/B_\beta=
 \frac{\prod_{x\in\alpha}(1+1/(p+N-c_x))}
      {\prod_{x\in\beta}(1+1/(p+N-c_x))}.
$$
The common boxes cancel, leaving at most $O(w)$ factors
since the two shapes contain a common channel of size
at least $k-O(w)$. Thus this ratio minus one is $\sigma^2$
times a uniformly smooth function of $N/w$, also with
uniform analytic bounds on a fixed neighborhood. This proves
the mixed estimates for $L_\alpha$ as well, with degree two.
The ratio is used solely for bounds. No marked labels enter
the circuit.

For $\widehat D$ of [equation (4)](merge-vacuum.md#2-a-sharper-norm-from-two-resolvents)
the normalized erasure factor has degree one. Its diagonal
factor
$$
       \big[(1-L_\alpha)(1-L_\beta)
                          (1+s^2(N+1)/k)\big]^{-1/2}
$$
is one plus a degree-two term by smooth factorization in
the three small arguments. Its centered extensive phase
uses joint scalar phases of $w L_\alpha,w L_\beta,N$, which
commute. Multiply by polarization after separating the
constant. Hence both quadratures of $\widehat D$ are
quasilinear, of normalized degree at least one.

Take a **fixed** $M_0> 3/\tau+3$. Implement the skew part
(here meaning the difference with its adjoint) of
$$
   H(s)=\sum_{m=1}^{M_0}\frac{(-1)^m s^{3m-3}}{m k^{m-1}}
                              \widehat D^m .                   \tag{7}
$$
Each term divided by $w$ is a fixed product of normalized
factors times a bounded scalar, so its quadratures have
the same positive-degree property and quasilinear cost.

**Parameter derivatives.** For total derivative count $l$
through $O(L)$ the mixed estimates for $r$ multipliers
retain $w^{1-r}\sigma^r$ with prefactor $L^{O(l+r)}$.
Indeed the $s$ dependence of the filtered insertions enters
only through scalar Fourier coefficients of functions with
uniform analytic $s$ dependence near $[0,1]$ and fixed
smooth gap cutoff. Their differentiated coefficient sums
obey these bounds by Cauchy estimates and Fourier decay.
The same holds for (6), the ratio above and the elementary
diagonal functions. For the latter one can use the ordinary
product, inverse and square-root derivative rules on the
commuting diagonal family. At total derivative count $l$
this gives $O(l+r)$ factors with $L^{O(l+r)}$ total
coefficient cost. Commute through as in §4. This also
follows by differentiating the smooth Fourier compositions
using the exponential integral rule.

Thus sufficiently many multiplier letters give small high
brackets even with translations. If there are fewer than
$a_0$ multiplier letters, use a separate estimate. In the
compact basis each entry of $\widehat D(s)$ is analytic for
$|s|\le c/\sigma$ with absolute value bounded by a constant
times the nonnegative entry of $E$. In (4) the denominators
stay away from zero after dividing by $p$, the strip logs
are $O(w |s|^2/k)$, and all root branches continue from
zero. Hence $\|\widehat D(s)\|\le Ck$ there by entrywise
domination. As (7) has fixed length, the complex norm of
each term and its analytically continued adjoint is at
most $k^{C_\tau}$. Cauchy gives derivative bound
$k^{C_\tau} l!(C\sigma)^l$ at real sampling points.
For fewer than $a_0$ letters, crude products therefore
suffice once the total derivative count exceeds a fixed
constant depending on $\tau$. All smaller lengths cost
at most a polynomial in $k$ and $L^{O(l+r)}$. This is
exactly §2 with a possibly larger constant threshold.
It proves quasilinear ordered evolution for (7) minus its
adjoint.

**Residual.** Use the [telescoping residual](merge-vacuum.md#5-restoring-the-residual).
Keep the true connection through $M=O(L)$ by (2) and (5)
of that note at constant width gap. For $m\le M_0$ use
the same telescoped difference. For $M_0<m\le M$ keep
the entire exact term. On the present range the block
for one weighted step has scale $O(w\,\mathrm{poly}(L))$,
using the rank cap $N\le w$, the physical missing-pair
proposal and a fixed denominator margin. If a cap is
needed outside the promise, impose it on both sides of
each step. Therefore the total scale of these higher terms
is at most
$$
       k\sum_{m>M_0}\left(\frac{w\,\mathrm{poly}(L)}k\right)^m
                   =O(1)
$$
for sufficiently large $k$ relative to $L$. This correction
and the reverse-ordered interaction picture cost only
polylogarithmically many calls to the evolution of (7).
All ideal factors reduce the needed sectors at the levels
where they are composed. Local synthesis errors telescope
with polynomially many guards in size and inverse accuracy.
This completes the proposed quasilinear bound.

The [dense tests](../../../tests/test_merge_auxiliary.py)
verify the open-index identities, the cancellation of
inter-group transfers and the small-reservoir compression.
They are finite checks. The all-orders estimates and circuit
complexity are analytical.


## 7. Keeping track of the order

The two proofs also give more quantitative versions. Here
$\widetilde O$ hides only fixed powers of $L$.

* On the [one-axis width gap](merge-vacuum.md), including
  arbitrary height, a bound is
  $\widetilde O(k\exp(O(\sqrt{\log(k+2)})))$.
* For any fixed $c>0$ one can take
  $$
       w\le k\exp\left(-c\,\frac{\log(k+2)}
                                      {\log\log(k+16)}\right)   \tag{8}
  $$
  in the square-box result with $\widetilde O_c(k)$ cost.
  The relative gap to linear size here is still substantial.

We give the order accounting since a naive substitution of
a varying $\tau$ into the fixed-$\tau$ statement is unjustified.

### Width gap with arbitrary height

Take $R=\lceil\sqrt{\log(k+2)}\rceil+2$.
Use §2 with threshold $R$ and replace the coefficient budget
$L^C$ by $D=L^C e^{C R}$, keeping $J=O(L)$ and the actual
interpolation nodes polynomial in $L$. The symmetric sum
and commutator recursions through order $R+2$ have at most
$e^{O(R)}$ stages and total absolute coefficient at most
$e^{O(R)}$ because the scale factors per recursion are
bounded by absolute constants. In (3) use $|t|\le1/D$
after increasing $C$. The term $k$ in a length-$a$ bound
can be absorbed as $k\le e^{Ra}$ whenever $a\ge R$.
This leaves the entire expansion and its remainder estimates
valid. Segment counts and calls per segment grow by at most
$e^{O(R)}$ times a polylogarithm.

For clarity the echo bounds here hold through order $O(L)$
with prefactors $L^{O(a)}$. The collision count has
$(Ca)^{Ca}$ patterns, and use the multiplicity cap of §3
also on the full alphabet. The short time absorbs the
increased stage count in the interface estimate. In the legal
word bound each derivation selects two factors among $O(a)$,
opens at most two exponentials, and introduces at most two
indices, hence again at most $(Ca)^{Ca}$ terms and patterns.
For normalized products and smooth functions there are
only a fixed number of levels. Fourier moments of total
order $O(a)$ cost $L^{O(a)}$, including derivatives as in
§4. In the Chebyshev construction the extra degree enters
only through polylogarithmic bounds on the smooth extension,
not through a chain of multiplications. For parameter
derivatives one can use the integral derivative rule for
the exponentials and the smooth scalar derivative estimates
at each level. There are $O(a)$ openings per level with
$O(a)$ possible factors at each opening. Thus each required
high bracket costs $k L^{O(a)}$, and there are only a
constant number of nested simulations. Telescoping over
$k^{O(1)}$ calls changes $L$ by at most a constant factor.
This proves the first estimate, with polylogarithmic
dependence on inverse error.

### Sublinear boxes with a growing order

Now take $R=\lceil C_c\log\log(k+16)\rceil+2$ so large that
$k\sigma^{R/16}\le1$. The number and weight of stages are
polynomial in $L$. For any fixed $A$ needed in the estimates,
we can suppose $\sigma\le L^{-A}$. Otherwise (8) implies
$\log k=O_{A,c}(\log L\log\log(k+16))$, hence
$\sqrt{\log k}=O_{A,c}(\log L)$. In this case the preceding
arbitrary-height estimate already costs $\widetilde O_c(k)$,
using a constant width gap for sufficiently large $k$.

Use the same estimates through §5 with threshold $O(R)$.
The inner echo total absolute time can still be bounded
by one on inverse polylogarithmic segments. Two adjustments
to §6 prevent a growing number of construction levels or a
quadratic loss in the order.

1. Use $M_0=R$ in (7). For each power of $F=\widehat D/w$
   use the [extreme Fourier coefficient](merge-vacuum.md#4-recovering-the-logarithm-from-hermitian-evolutions)
   of a Chebyshev polynomial of
   $(e^{i\theta}F+e^{-i\theta}F^\dagger)/2$. Its norm is
   below $1/2$ by the degree-one bound for sufficiently large
   $A$. The extensive phase of the polynomial is available
   by scalar phases. Center the underlying polynomial by
   subtracting its value at zero before the angular sum.
   Its quotient by the argument is smooth on a fixed
   smaller interval with derivative budget $L^{O(a+1)}$
   times a fixed factorial power at order $a$, by Cauchy
   estimates on disks of inverse polylogarithmic radius.
   Thus these centered terms have degree one at fixed $s$.
   The coefficients of $F^m$ in $H/w$ are
   $(-1)^m(s^3 w/k)^{m-1}/m$, bounded on the real sampling
   interval. Apply §2 to the frozen sum before using it
   in a time-dependent splitting. This keeps the nesting depth
   constant. The residual bound still holds since
   $k(\mathrm{poly}(L)\sigma^2)^R\le1$ after enlarging $A$.
2. For the time-dependent splitting use the **whole frozen**
   generator above as one letter. We verify a joint
   derivative and bracket estimate on that letter by analytic
   continuation in $s$. For complex $|s|\le \sigma^{-1/4}$
   the normalized generator and its analytically continued
   adjoint satisfy (4) with degree one. Here are details
   avoiding complex-time unitary bounds.

   On the real-slot space the gap operator on erasure is
   the derivation by the representative of $X$ in §5.
   On the symmetric enlarged space use (5) for extra
   insertion. Both have normalized degree two. Every
   relevant gap has magnitude $O(\sigma^2)$ by the content
   rule. Expand the rational and square-root multipliers of
   these gaps in powers of $s^2(d+O(1/k))$ with the
   appropriate sign. Each gap power $q$ on a letter is
   $q$ nested brackets with the extensive representative.
   Its degree gain $2q$ pays for $|s|^{2q}\le\sigma^{-q/2}$
   and the $L^{O(q)}$ overhead. Constants $1/k$ in place
   of a gap obey the same bound. Truncate for this estimate
   at $L^4$ terms. The true operator tail has norm
   $\exp(-\Omega(L^4))$ by the gap bound and the polynomial
   number of possible differences, each selected by a
   contractive average. This absorbs crude products in
   all final brackets of length $O(L)$.

   Equation (6) then has normalized degree at least $3/2$
   after allowing for the exterior $s^2$. On each marked
   pair the ratio argument of §6 has the same gain:
   the log ratio and every fixed-scale analytic extension
   in $N/w$ are $O(|s|^2 w/k)$. This proves the corresponding
   bounds for both strip factors. For complex-valued functions
   of the count use ordinary scalar Fourier expansions with
   that common size factored out. For inverse and root
   functions of the small diagonal factors use their ordinary
   power series, again cut at $L^4$ for estimates. Their
   norms go to zero after centering the inputs, and the
   tails are exponentially small as above. In a bracket of
   products of polynomial length only $r-1$ Leibniz joins
   are required. The resulting $L^{O(r)}$ choices and the
   powers of $L$ per extra factor are harmless by the
   positive-degree gain per extra factor. Thus $\widehat D/w$
   retains degree one. In (7) each extra power has the
   additional small coefficient $|s^3 w/k|\le\sigma^{5/4}$.
   This verifies the asserted complex bound. For adjoints
   use the reflected analytic function $F(\bar s)^\dagger$.

   Use a separate complex variable for each letter in a
   mixed bracket of $r$ multipliers. Cauchy's estimates
   on disks of radius $\sigma^{-1/4}/2$ around the real
   sampling points give for total derivative count $l$
   the extensive bound
   $$
                    w L^{O(r+l)} \sigma^{r+l/4}.
   $$
   Translation brackets distribute the derivatives with
   at most $(r+l)^{O(r+l)}$ choices. Thus threshold $O(R)$
   suffices for §2, with no loss quadratic in $R$.

These estimates use the analytic power series only in the
proof of the bounds. All implemented exponential times are
real. The constants controlling the polynomial orders in $L$
are fixed before choosing the large-$k$ cutoff $A$. This
establishes (8).

## 8. A fixed-depth obstruction at linear width

There is a simple test at the other end of the scale. Take
$\alpha=\beta=(a^b)$, $k=ab$, with fixed $b$ and $a$ growing.
The channels are $(a^{b-1},a-j)$ with $0\le j\le a$.
Write $E|j\rangle=e_j|j+1\rangle$ on the multiplicity space.
The last-row deletion has
$q_x=(a-j)(j+b)/((k-j)(j+1))$ by the dimension ratio and
both strip factors equal $j+1$. Thus
$$
 e_j^2=(a-j)(j+b)(j+1)/k .
$$
With $Q=[E^\dagger,E]$ and $e_{-1}=e_a=0$ the diagonal is
$e_j^2-e_{j-1}^2$. Its first difference gives the exact identity
$$
  \langle j+1|\operatorname{ad}_Q^r(E)|j\rangle
           = e_j\left(\frac{2(a-b-1)-6j}{k}\right)^r .          \tag{9}
$$
At $j=\lfloor a/2\rfloor$ the bracket factor approaches
$-1/b$ and $e_j=\Theta_b(k)$. Thus at **every fixed depth**
there are extensive brackets even for two equal rectangles
of half-width ($b=2$). This defeats a direct extension of
the small-high-bracket argument, including on the width-gap
promise. The formula also singles out a count-dependent
frequency that could be evolved exactly in a different
splitting. It is not a lower bound on circuits.

The [reservoir construction](merge-reservoir.md) keeps this
motion in the full generator and obtains a quasilinear bound
for the half-width rectangles and the entire width-gap promise.
It uses cancellation between evolutions on nearby partitions
of the physical records.
