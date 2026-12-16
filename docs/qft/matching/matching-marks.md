# A signed matching transform with marked vertices

15 December 2026. Research derivation. The representation identities are
exact. The gate bounds below are proposals in the clean, bounded-arity
model and use the circuit results identified in §§2 and 5. The numerical
checks test the identities, not a compiled circuit.

## What the factorization buys

Take $N=2k$ vertices in the [positive matching coordinates](threshold-geometry.md#1-coordinates-signs-and-adjoining-an-edge).
Use two runs of $a$ red and $b$ blue vertices, then $d=N-a-b$ individually
marked vertices of arbitrary prescribed colors. On the subspace fixed
by $K'=S_a\times S_b$ of the two runs there is a signed change of basis

$$
 (\nu,\ \text{Young suffix of length }d)
 \quad\longleftrightarrow\quad
 (D,\ \text{colors of the external partners},\ t_{11}).             \tag{1}
$$

On the left $\nu\vdash a+b$ has at most two rows and
$\nu_2\le\min(a,b)$. The prefix is the positive fixed line for the
sorted binary word. The final shape has even rows. On the right $D$
is the partial matching internal to the marks, and $t_{11}$ counts
unmarked blue-blue pairs. Each label denotes a **normalized orbit sum**.
The labels classify orbits since vertices of a given unmarked color
can be permuted freely.

* In these compressed coordinates the proposed cost of (1), in either
  direction, is $\widetilde O((d+1)^2)$ gates. At fixed $d$ it is
  polylogarithmic in $k$ and inverse error, even when the number of
  possible pair counts grows linearly in $k$.
* There is a separate result **without the fixed-line promise**.
  Read out and uncompute the entire internal matching on a terminal
  interval of $d$ vertices in $\widetilde O(k+d^2)$ gates, for an
  arbitrary superposition of matching columns. The residual carrier
  records how the remaining marks attach. It does not reveal their
  individual partners for free.
* On (1) one can count all blue-blue pairs, apply an arbitrary efficiently
  computed function of that count, then reverse (1). This includes
  the [central comparison](threshold-geometry.md) and the long-time
  [walk signal](threshold-walk.md) for balanced colors, on this
  subspace. One mark of each color already includes a two-channel
  standard-by-standard block (§6).

The two statements have different promises. Small $d$ does not implement
a global color comparison on an arbitrary tableau. In particular, a
*known matching on the last few vertices* in the unrestricted QFT
reduction does not imply any permutation symmetry on the first ones.

## 1. Exposing a vertex by transposed point induction

At an intermediate stage let $u$ denote the number of unmarked vertices,
$s$ the number of exposed vertices with unmarked partners (the free
marks, in increasing order), and $2\ell=u-s$. Fix $D$. The standard
representative pairs the first $2\ell$ slots consecutively, then joins
the last $s$ slots to the free marks in order. The remaining matching
space is the coset module $S_u/H_\ell$ where the wreath product $H_\ell$
acts only on the paired slots. Embed a coset as the uniform unit vector
of its representatives.

In ordinary real Young Fourier coordinates keep the left tableau $T$
of shape $\nu$. On the right keep an even-row $\mu\vdash 2\ell$ and
an $s$-letter path $A$ from $\mu$ to $\nu$, standing for
$|v_\mu,A\rangle$ with $v_\mu$ the positive domino invariant. These
are an orthonormal basis of the invariants by branching. Initially
$u=N$, $s=0$, and this gives exactly the matching transform, including
its factor $\sqrt{\dim[\nu]/(N-1)!!}$.

Promote vertex $u$ to a mark (one-based). Remove the last row letter
$t$ of $T$ and call the smaller endpoint $R=\nu-e_t$. Invert the
[one-point split](../reductions/point-hook.md) on the **transposed** Fourier
matrix. Indeed, for a representative $g$, write $i=g^{-1}(u)$ and
$g^{-1}=(i,\ldots,u)h^{-1}$ with $h$ fixing $u$. We are deleting
a slot from the right tableau, with $t$ supplied by the left one.
The surviving slots retain their order. The following is the resulting
small recurrence, in row labels. Use the signed interlacing matrix
$A_\kappa$ of [the time-cut construction, §1](../induction/time-cuts.md#1-one-induction-as-a-product-of-swaps).

1. Start the token at $t$ and scan $A$ backwards. At letter $q=A_j$
   with preceding shape $\kappa$, pass unequal $q$ and token unchanged.
   On equality use row $q$ of $A_\kappa$ as amplitudes over columns.
   A removable row $p$ replaces both the letter and the token by $p$.
2. A star deletes this slot and terminates the scan. Join $u$ to the
   $j$-th free mark, remove that mark from the list and keep $\mu$.
   This is exactly $i=2\ell+j$.
3. If still active at the beginning of $A$, write $r$ for the token.
   Replace $\mu$ by $\mu-2e_r$, **prepend** the letter $r$ to the
   restored path and put $u$ first in the free list. The coefficient
   of this final operation is $+1$.

Here is the normalization in step 3. This is the branch $i\le2\ell$.
At fixed physical matching in that branch each slot has an equal
number of representatives, by transitivity of $H_\ell$. Retain just
$i=2\ell$ and multiply by $\sqrt{2\ell}$. These representatives have
the remaining $H_{\ell-1}$ freedom, and slot $2\ell-1$ is now the
first external partner. Set $\xi=\mu-e_r$. The component of $v_\mu$
ending in $rr$ is $\sqrt{\dim[\xi]/\dim[\mu]}$ times the shorter
invariant. The inverse star amplitude at this slot is
$\sqrt{\dim[\mu]/(2\ell\dim[\xi])}$. The product cancels the rescaling
exactly. Even rows guarantee a removable domino. For $\ell=0$ no
removable row survives. For $s=0$ only step 3 is needed.

This argument takes place *after* restricting to the coset isometry.
It does not postselect or amplify a rare slot in the circuit. The new
edge, or the new initial letter if there is no such edge, determines
the branch and recovers the old base. In particular the choice of $i$
does not survive as garbage. Iterating $d$ times leaves a tableau on
the first $N-d$ letters untouched throughout, and exposes $D$.

## 2. Short time cuts with a nonempty base

There is a useful way to avoid a separate large interlacing transform
at each scanned letter. Fix $\mu,R$ and $s$ in one promotion. The
reverse of the preceding algorithm has two types of inputs.

* After a star deletion, insert at its recorded location using the star
  column.
* After a new free mark, restore $\mu$ from the initial letter $r$
  and delete that initial letter. The remaining $s$-letter input $B$
  goes from $\mu-e_r$ to $R$ and carries a live token $r$.

If $R$ does not contain $\mu$, only the second case occurs. The missing
box identifies $r$ and is never hit, so the entire suffix passes with
coefficient one. This also handles an empty suffix. In the other case
the live token has a first hit, the first row $r$ in $B$. Delete it at
position $j$ to obtain a word $w$ from $\mu$ to $R$. Moving that box
before all the preceding letters is legal since it was addable at the
start, and no earlier letter could have depended on it. At the vertex
just before position $j$ launch in the **removable column of that
original box**. The earlier detours had unit amplitude.

More explicitly, use $s$ time indices $0\le t\le s-1$, with current
word $w$ of length $s-1$ and shape $L=\mu+w[:t]$. Use contents for
the edge swaps. Every removable box of $L$ belongs either to the
initial $\mu$ or to the prefix of $w$.

* In the first case the corresponding source above is unique. Remove
  it from $\mu$ and insert it at position $t+1$ in $w$. Removability
  in $L$ guarantees that the intervening prefix stays legal and the
  insertion is the first hit.
* In the second case its column is the target of exactly one incoming
  swap. Move the last occurrence of that content in the prefix to the
  end of the prefix to recover the source, just as in the empty-base
  proof. Testing for the prefix occurrence avoids ambiguity on repeated
  diagonals.

Thus the initial columns are precisely the orthogonal complement of
incoming columns, including the star at every vertex. The same recursive
swap product applies. In the final word the outgoing box relative to
$R$ is in the suffix, since $R\supseteq\mu$. Its last occurrence
recovers the terminal vertex. This proves the short product **on the
entire input space**. Ignoring the additional initial columns would
give an incomplete isometry.

For gate accounting let $K$ bound the number of corners of the initial
base. Use padded interval lists for row lengths. Row coordinates
and repeated content ranks for the short path can be converted by
sorted joins against this list. The root has $O(K+s)$ records. Add
the initial addable and removable contents to the spatial marks at
the root, so every possible pole is isolated there. The orders and
regular logs at root singletons come from the charges of $f_\mu$ by
the batched log-potential algorithm of
[§3](../induction/time-cuts.md#3-moving-the-summary-without-reading-the-distant-rows).
There is no far support at the root. Initial column preparation and its
inverse are one controlled full interlacing transform, with
$\widetilde O(K+s)$ cost by the same grouped Cauchy circuit as in
[§5](../induction/time-cuts.md), or the degree-one case of the exterior circuit.
The operations use the current vertex, including its word.

Children drop the extra spatial marks. Only boxes in the local word
can label an internal edge. Thus all cost involving the extra $K$
is confined to the root and its two changes of frame. The remaining
cost is $\widetilde O(s)$ by the nested-frame analysis of
[§§2–6](../induction/time-cuts.md). The bounds on interlacing, potentials,
degree and precision use ambient size $N$ throughout. Variable $s$
is handled with a public time cap $d+1$, a fixed tree, and intervals
intersected with the valid initial range of times. Empty nodes are
disabled. Lists are padded to public bounds. The extra first-hit and
terminal conversions, matching updates and recovery of the old
controls take a constant number of scans and sorts per promotion.

For arbitrary input, $K=O(\sqrt k)$ by distinct row lengths. Compute
the original shape once. Over $d$ promotions this gives
$$
 \widetilde O(k+d\sqrt k+d^2)=\widetilde O(k+d^2).
$$
For compressed input the prefix shape at the end of exposure has two
rows. The original shape has at most $d$ cells below row two. All
intermediate bases are subdiagrams of it, so $K=O(1+\sqrt d)$ suffices,
and the long prefix is never expanded. This gives
$\widetilde O((d+1)^2)$. A simpler fallback runs the local inverse
matrices of §1 individually with $\widetilde O(1+\sqrt d)$ cost per
letter in compressed coordinates, hence $\widetilde O((d+1)^{5/2})$
in total. For fixed $d$ even dense local rotations have only
polylogarithmic cost.

## 3. Closing the unmarked end

Set $u=a+b$, $L=\binom ub$ and $c=0^a1^b$. The projection of $c$
to $[\nu]$ in the positive binary word transform $W$ is
$\sqrt{\dim[\nu]/L}\,u_\nu$, by transitivity. The normalized vector
$u_\nu$ is precisely our implicit left tableau. Indeed, the first $a$
row letters are 1 and the remaining strip is horizontal, with positive
coefficients by spin addition. For fixed $D$ the right label is
$v=|v_\mu,A\rangle$.

Let $w$ be the unit sum over one $H_\ell$-orbit of binary words in
the slice. Such a word is $g^{-1}c$ for a representative $g$ of the
matching. Its orbit records the colors on the last $s$ singletons
and the populations of the three kinds of pairs. If the orbit size is
$h$, its preimage has $ha!b!$ permutations. The corresponding normalized
matching orbit, embedded in the group algebra, is uniform over these
permutations. Its Fourier amplitude on $(u_\nu,v)$ is
$$
 \sqrt{\frac{\dim[\nu]\,ha!b!}{u!}}\,
 \langle v|\rho_\nu(g)^{\mathsf T}|u_\nu\rangle
      =\langle v|W|w\rangle.                                  \tag{2}
$$
This checks the normalization and the transpose without choosing
phases separately on different orbits. Invert $s$ ordinary spin-half
steps starting at magnetic weight $(a-b)/2$ using
[the positive coefficients](../spin/vacuum-radial.md#1-two-spherical-vectors-and-one-rotation).
This exposes the singleton colors and leaves a symmetric power of
$\ell$ spin-one particles, in magnetic weight $M$ determined by the
remaining red and blue populations.

## 4. One signed Hahn matrix for the remaining pairs

Write $A=|M|$ (reusing the path letter), $\ell-A=2n+p$ with
$p\in\{0,1\}$. At minority-pair count $t$ the three populations in
majority, split, minority order are $(A+t,2(n-t)+p,t)$. The spin of
$\mu$ is $J=(\mu_1-\mu_2)/2=A+p+2y$. Both $t,y$ range from $0$ to
$n$. In the Hahn convention with $Q_y(0)=1$ and positive normalization,
the spin-by-population matrix is
$$
 \boxed{B_{yt}=(-1)^{y+n-t}\widehat Q_y(t;A,p-\tfrac12,n).}          \tag{3}
$$
Here $\widehat Q$ includes the square root of the weight
$\binom{A+t}t\binom{n-t+\beta}{n-t}$, $\beta=p-\tfrac12$.

To see this, use bosonic variables $x_+,x_0,x_-$ for $00$,
$(01+10)/\sqrt2$, $11$, with squared monomial norms given by products
of factorials. For each allowed $J$ a highest vector is
$$
 x_+^J (x_+x_- - x_0^2/2)^{(\ell-J)/2}.
$$
The quadratic factor is invariant. These vectors exhaust the space
by weight counting. Their signs agree with the positive domino
coordinates. Indeed the bit string with $(\ell+J)/2$ initial full
red pairs followed by full blue pairs has positive coefficient,
and its projection at this highest weight has positive overlap with
the row-reading tableau in $v_\mu$. Upon lowering, the coefficient
at $t=n$ remains positive. For $p=0$ use only full pairs in the
lowered $x_+^J$ term, and for $p=1$ use exactly one split pair.
All other terms of the invariant factor have at least two split pairs.
The argument works at either sign of $M$.

For the smallest spin the vector at this weight is proportional, for
$M\ge0$, to $x_+^A x_0^p(x_+x_--x_0^2/2)^n$. Exchange $+$ and $-$
for $M<0$. Its normalized coordinates are $(-1)^{n-t}$ times the
square root of the normalized Hahn weight by the factorial norms.
The off-diagonal of total spin squared from $t$ to $t+1$ is
$$
 2\sqrt{(A+t+1)(t+1)(2(n-t)+p)(2(n-t)+p-1)}
   =4\sqrt{(A+t+1)(t+1)(n-t)(n-t+\beta)}.
$$
Subtract the smallest eigenvalue and conjugate by that smallest-spin
vector. After dividing by four the result on functions is
$$
 (A+t+1)(n-t)[f(t)-f(t+1)]
 +t(n-t+\beta+1)[f(t)-f(t-1)].
$$
Its eigenpolynomials are the Hahn polynomials of degrees $y$ with
eigenvalues $y(y+A+\beta+1)$, directly by substitution in the finite
hypergeometric series. Since $Q_y(n)$ has sign $(-1)^y$, the positive
endpoint gives (3). The singleton $n=0$ has matrix $(1)$.

## 5. Polylogarithmic half-parameter Hahn circuit

The parameter range matters. The fixed-parameter statement of
[Sethi and Bao](https://arxiv.org/abs/2612.12199) assumes both
parameters strictly above $-1/2$. Here the first may grow and the
second may equal the endpoint. Start at the integer matrix $H(A,0,n)$
from [Prakash et al., Theorem 7.6](https://arxiv.org/html/2612.17727v1#S7.SS2)
in the [coherent convention](../recoupling/hahn-circuit.md#3-the-fast-implementation-from-the-su2-preprint).
Vary **only** $\beta$ along the interval from zero to $p-1/2$.

For $H_{it}=\widehat Q_i(t;A,\beta,n)$, write $G=(\partial_\beta H)H^T$
and $s=A+\beta$. The generator formula of
[Sethi and Bao, §2.1](https://arxiv.org/pdf/2612.12199#page=6)
gives, for $i>m$,
$$
 2(i-m)G_{im}=(-1)^{i-m}
 \frac{\sqrt{(2i+s+1)(2m+s+1)}}{i+m+s+1}
 \sqrt{\prod_{j=m}^{i-1}
 \frac{(j+A+1)(j+1)(n-j)}
      {(j+\beta+1)(j+s+1)(n+j+s+2)}} .                         \tag{4}
$$
Complete by skew symmetry. All factors are regular throughout our
closed interval. Continuity of the finite orthonormal polynomials
extends the identity to the endpoint.

For $u=0,A$ the product of $(j+u+1)/(j+u+1+\beta)$ is bounded by
$C((i+u+1)/(m+u+1))^{1/2}$. For negative $\beta$ expand the log
with remainder $O((j+u+1)^{-2})$ and sum, while positive $\beta$
only decreases the product. The remaining product with $n-j$ is
at most one. The prefactor is at most
$C\sqrt{(m+A+1)/(i+A+1)}$. Consequently, uniformly in $A$,
$$
  |G_{im}| \le \frac{C}{i-m}
                 \left(\frac{i+1}{m+1}\right)^{1/4}.           \tag{5}
$$
Differentiation of the logarithm of the absolute value costs at most
an additional $C\log(2N)$ by harmonic sums.

Here is an explicit polylogarithmic normalization for (4).

* Group $i+1,m+1$ by their leading power of two. For equal or
  adjacent bins, use positive shifts $h=i-m$, binned into
  $2^r\le h<2^{r+1}$. For each $r$ take a uniform superposition of
  these $2^r$ shifts, compute the entry times $2^r/C'$ into the
  successful rotation amplitude, apply the shift and undo the
  superposition. Range and bin tests zero invalid terms. The
  amplitude is bounded by (5), so each bin costs constant
  normalization. Retain the shift until the controls are erased,
  and use a padded register to avoid wraparound.
* For separated bins of widths $I,M'$ with $M'\le I/4$, the entries
  are bounded by $C I^{-3/4}(M')^{-1/4}$. In a rectangular block,
  prepare a uniform output index of width $I$, rotate by the entry
  divided by this bound, and project the input index onto the
  uniform state of width $M'$. This is a unitary block encoding
  with the successful normalization equal to the entry bound times
  $\sqrt{IM'}$, hence $O((M'/I)^{1/4})$. Zero invalid entries in
  the final partial bins.

Use a linear combination over the public $O(\log^2(2N))$ blocks and
their negative adjoints. The same estimate applies to the time derivative
up to logarithms. Products in (4) are fixed numbers of gamma ratios,
evaluated in logs at arguments at least $1/2$. Shift an argument below
$Cq$ up by recurrence, then use Stirling's series through $q$ terms
with the first-omitted-term bound, for $q=O(\log(2N/\delta))$ and
sufficiently large $C$. Intermediate logs of size $O(N\log(2N))$
need only logarithmically many integer bits. The final entry is
bounded, and underflow can be clipped below the chosen absolute
tolerance. Taking per-entry error $\delta/\operatorname{poly}(N)$
also bounds the matrix error by $\delta$.

Simulate $\partial_\beta H=G H$ with the time-dependent simulation
of [Sethi and Bao, §1.2](https://arxiv.org/pdf/2612.12199),
using Hermitian generator $iG$ and reversing the parameter direction
as appropriate. Both the normalization and the time-register bit
length are polylogarithmic by the preceding estimates. This yields a
polylogarithmic clean circuit conditional on the cited integer
transform and simulation bounds. All registers use a common public
cutoff, including when $A,n,p$ are coherent. No loop over values of
the magnetic weight is needed. The phases of (3) are simple parity
gates. The input and output both determine the populations of each
color, so the parameters can be erased. Allocate inverse-polynomial
fractions of the desired error to each clean primitive in §§1–5 and
telescope against ideal intermediate states, also for the inverse.

## 6. The first multiplicity and the walk

Take $k$ vertices of each color. Mark one red and one blue, leaving
$a=b=k-1$. In each color group the representations with an
$S_{k-1}$-fixed vector are exactly the trivial and the standard,
each with a one-dimensional fixed line, by point induction. For
$k\ge2$ this accesses **every multiplicity** in those four products.
Indeed a color-invariant operator acts identically on the carrier
factor in each isotypic component. Restricting that factor to its
fixed line keeps its entire multiplicity matrix.

At a fixed level $j$ of blue-blue pairs there are $c=k-2j$ cross
edges. In a uniform matching there let $x,y$ be the indicators that
the two marks meet the other color, and $z$ the indicator that they
meet each other. The cross sets in each color are independent uniform
$c$-sets and the cross bijection is uniform. Thus $x,y$ are
independent Bernoulli variables of mean $p=c/k$ and
$\mathbb E[z\mid x,y]=xy/c$ for $c>0$. In the normalized counting
measure the standard-by-standard lines are
$$
  \frac{(x-p)(y-p)}{p(1-p)},\qquad
  \frac{z-xy/c}{p\sqrt{(1/c)(1-1/c)}} .                       \tag{6}
$$
Keep the first for $0<c<k$ and the second for $c\ge2$. These have
unit norm and are orthogonal to each other and to the nonzero
members of $1,x-p,y-p$. Together the functions span all possible
$(x,y,z)$ orbits, including the endpoints. They give a constant-size
conversion from orbit sums by multiplying by square roots of the
orbit probabilities. This explicitly displays the second channel
missed by using only the two cross flags.

In (1), sum $t_{11}$ with blue-blue edges in $D$ and the blue free
marks with blue partners. This computes $j$ exactly. One can flag
$j\ge k/4$ or implement the scalar block
$$
                T_L(1-4j/k)=\cos(L\arccos(1-4j/k))
$$
with one controlled rotation and the inverse basis change. Use
$O(\log((L+1)N/\epsilon))$ bits up to a constant factor for the
angle computation, allowing for the square-root modulus at the
endpoints, and handle $\pm1$ explicitly. The cost is polylogarithmic
in $L+1$, including the [revival time](threshold-walk.md#1-the-rotation-and-one-useful-time).
That block has the actual oscillatory response. The average sign
guarantee of the revival requires the distribution stated there.

## 7. From fixed lines to arbitrary carriers by random pair tests

If the input already has the fixed-line promise but uses a physical
Young register, add $\widetilde O(k)$ gates for expanding or erasing
$u_\nu$ by the [positive strip circuit](../spin/vacuum-radial.md#2-clean-circuit-and-its-scope).
The unmarked colors may be arbitrarily interleaved in their prefix.
Use the binary transform, a site permutation and its inverse basis
change on the two-row prefix. A different location of the *marks*
would require a further relabeling.

There is a more general reduction. For a shape $\alpha$ of $S_m$
write $r(\alpha)=m-\alpha_1$ and put $r(\varnothing)=0$.
Suppose an arbitrary matching state is supported on color-group
types $[\alpha]\otimes[\gamma]$ with $r(\alpha)+r(\gamma)\le R$.
Neither a carrier basis nor the types have to be supplied. For any
color-invariant count operation the following reduces this promise
to (1) with at most $2R$ marks, at a cost of logarithmically many
controlled relabelings and $\widetilde O(k+(R+1)^2)$ further gates.

Within one remaining color class of size $m$ do the following round.

1. Coherently permute its labels uniformly, keeping the permutation.
   Pair consecutive positions, leaving the last alone for odd $m$.
2. Record the simultaneous signs of the disjoint transpositions,
   by Hadamard tests with the result bits retained. All controlled
   swaps together are a single controlled permutation.
3. Move both endpoints of every negative pair out of the active class,
   preserving all records. Never use these endpoints in a later round.

On the branch with $h$ negative pairs every residual shape $\zeta$
of $S_{m-2h}$ has $\zeta_1\ge\alpha_1-h$. Indeed the restriction to
the selected $S_2$ signs removes $h$ vertical two-strips by Pieri,
and imposing the remaining signs only restricts the result further.
Thus $r(\zeta)\le r(\alpha)-h$. In particular the total number
of endpoints moved out, over both colors and **all** rounds, is
at most $2R$.

For an input in one type the mean number of negative signs is
$$
 \mathbb E h =
 \frac{\lfloor m/2\rfloor}{2}\left(1-
       \frac{\chi_\alpha((12))}{\dim[\alpha]}\right)
 \ \ge\ \frac{r(\alpha)}4 .
$$
For $m\ge2$ the character ratio equals the content sum divided by
$\binom m2$, at most $(\alpha_1-1)/(m-1)$ by summing each row's
upper bound. The ratio formula also follows by summing the diagonal
Jucys–Murphy operators. Smaller classes are already trivial.
The retained uniform permutation makes the average a group twirl.
Consequently the expectation inequality holds for arbitrary input,
including coherences between types and arbitrary reference systems.
Equivalently, pull the residual first-row deficit operator back through
one round, sum over the orthogonal sign records and twirl. The result
is at most $3/4$ times the old deficit operator on each type.

After $q$ rounds per color the squared norm off the two trivial
representations is at most $R(3/4)^q$. Group the remaining two
classes as a prefix and the excluded vertices as a suffix, carrying
the colors along. Apply the count circuit and reverse the grouping
and every round. This works because the ideal count operation
commutes with the relabelings within each color and all their sign
projectors. Hence the ideal work clears exactly. An arbitrary
unitary extension of the compressed circuit on the bad part changes
the output vector by at most $2\sqrt{R(3/4)^q}$ in addition to
synthesis errors. Use $q=O(\log((k+1)/\epsilon))$. No sign outcome
is postselected. Uniform permutation preparation can use independent
uniform insertion ranks and reversible sorting or divide-and-conquer
uniform interleavings. All masks and active sets are classical
reversible functions of the retained records.

For clarity, relabelings have a cost. Every original shape has at
most $R$ cells below row two. Indeed each color type contains a
fixed vector of its first-row subgroup by branching, and inducing
those two trivial rows gives two rows before adding the other
$R$ boxes. All permutations preserve the ambient shape. On returning
from (1) even the larger promise of at most $2R$ such cells suffices.
Use [the core embedding](../growth/core.md#1-a-core-and-a-short-list-of-strips)
with two outer rows and at most $2R$ singletons. Apply the permutation
to the word positions and undo the embedding. This costs
$\widetilde O_\eta(k\sqrt{R+1}+(R+1)^{3/2+\eta})$ per relabeling.
The whole physical cost including (1) is therefore
$$
        \widetilde O\big(k\sqrt{R+1}+(R+1)^2\big)
$$
by taking $\eta<1/2$. This is quasilinear for polylogarithmic $R$,
including the **full** standard-by-standard carrier.

There is an even shorter route for the physical count alone. The
[general hook comparison](threshold-frontier.md#1-a-circuit-without-a-radial-promise)
can use the new two-index circuit directly. Multiplication by a binary
word coefficient splits each of the two long letters into two and
preserves the same number of singleton names (the bit on each singleton
is spectator data). Thus the forward transform after the count has at
most $R$ boxes outside four rows by (2) of the core note. This removes
the quadratic term and works on **all** matching shapes with at most
$R$ cells below row two. The pair-test construction has the separate
advantage of reducing the operation to a small orbit matrix using
only relabelings. In general the required $R$ can be linear.

## 8. Checks

The [reference calculations](../../../experiments/matching_marks.py) and
[tests](../../../tests/test_matching_marks.py) compare (1) with all 94 choices
of $a,b,d$ through eight vertices, including the extremes of no marks
and every vertex marked. The comparison includes signs and uses the
full matching matrix built independently by adjoining a pair and
applying adjacent Young generators. A separate test runs the actual
recursive rank-one swaps of §2 on skew suffixes with nonempty bases,
compares the transpose with §1 and checks that all internal channels
are empty. Other checks cover (4), (5), the multiplicity channels,
the walk response and the pair-test contraction. These are finite
checks. They do not verify asymptotic gate counts.
