# Balanced one-hole inputs at arbitrary marked types

Take the [signed flow](merge-flow.md) at $p=k$. After twisting by
parity use partial matching coordinates. For every matching with
**one initially missing source and one initially missing target**,
in arbitrary coherent superposition, we propose a clean
$\widetilde O(k)$ circuit for the corresponding columns of $U$.
Every marked type and every output hit are included. The same
construction works together with the complete-input columns.

The key move is to delete a large random set of edges while
retaining a random set of comparable size as a buffer. The
computationally expensive part now acts only on a local
permutation whose relevant diagrams have few boxes off the
first row. The global marked diagrams can have unbounded
Durfee size.

## 1. Dual incidence and the size of each angular mode

Use the incidence matrix $Z$ and orthogonalization (4) of the
[signed flow](merge-flow.md#2-orthogonalize-by-degree). Set $n=k-1$
and assume $k\ge 3$, using direct synthesis for bounded sizes.
On the input rank $n$ define
$$
 D_l(y,x)=\mathbf1_{y\subseteq x,\ |y|=n-l}/\sqrt{(n)_l},
 \qquad D=\sum_{l=0}^n(-1)^l D_l .
$$
Here $(n)_l$ is falling. The output levels in this sum are
orthogonal. This is precisely the rank-$n$ block of
$(Z^\dagger)^{-1}$, since every matching interval is Boolean.
Let $P$ remove the image of the complete input, via the
[complete matching circuit](merge-limit.md#4-use-the-scale-and-erase-it-on-the-other-side).
Then $P D=U_n F_n$, with $F_n=(B_n^\dagger B_n)^{-1/2}$ as
in the signed flow. Indeed the dual columns annihilate all lower
incidence degrees, and their pairing with degree $n$ is identity.

In proofs only, label the internal permutation by $\lambda\vdash n$
and the two marked types by $\alpha,\beta\vdash k$ obtained by
adding boxes of contents $c_L,c_R$. On one side let $M$ sum the
swaps of the missing endpoint with each occupied endpoint.
It acts by $c$ since it is the full marked transposition sum
less the occupied sum. On these labels
$$
 F_n=\sqrt{\frac{k}{k+1}C_{k+1,n}(\lambda)}
              \prod_{i=L,R}(1-c_i/(k+1))^{-1/2}.               \tag{1}
$$
Here $C_{p,r}$ is the [top extension Gram](frame-algebraic.md#1-the-highest-rank-is-a-joint-kernel).
To verify, fix both masks. A column of $Z_n$ is a uniform
completion on $k+1$ remaining letters with norm $\sqrt{(k+1)/k}$,
by comparing its coefficient on the unextended matching. Projecting
onto its top degree gives a factor $C_{k+1,n}^{-1/2}$ and an
isometry. Allowing the masks to vary gives an intertwiner $J$
on each side. It places the extra top box before the lower tableau
of shape $\lambda$ and then shuffles to the designated hole.
Its Gram on the induced carrier is $I-M/(k+1)$. Indeed for two
distinct choices, place the hole first and exchange the first two
positions. The lower first box has content $-1$, the top box
content $k$, so the overlap is $-1/(k+1)$ times the identity
on the remaining tableau. Equivariance transports this calculation
to every pair, with the corresponding relabeling of the occupied
slots. Taking the inverse square root of the Gram proves (1).

## 2. Centering the missing endpoints

Use the [dyadic scale test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
on the marked left type, by physical relabeling of marked targets.
It gives a coherent estimate $s$ within fixed constant factors of
$k/(k+1-\alpha_1)$ except on a branch of arbitrarily small norm.
This is also within fixed factors of $n/(n+1-\lambda_1)$
and $(k+1)/(k+2-\lambda_1)$, for every compatible $\lambda$.
Clamp $s$ to $[1,k]$. Call these estimates good.
Set
$$
 R_i=I-M_i/n,\qquad W_i=R_i+s^{-1/2}I,\qquad
                Z'=P D W_L W_R .                              \tag{2}
$$
On every good sector all singular values of $Z'$ are
$\Theta(\sqrt{s})$ and its polar is $U_n$. Indeed $C_{k+1,n}$
is within constant factors of $s$ by the top Gram bound.
For a first-row addition $c=\lambda_1$, $1-c/(k+1)$ is
$\Theta(1/s)$ and $W_i=\Theta(1/\sqrt{s})$.
For a lower addition $c\le n/2$ and both factors are bounded
above and below by constants. All factors commute and are positive.
No test of which kind of box occurred is required.

Truncate (2) to $l\le H=\min(n,\lceil C s\log((k+2)/\delta)\rceil)$
for a large absolute constant. The omitted operator norm is
$O(\delta)$ on each good sector. To see this, keep the original
hole distinguished among the $l+1$ output holes on each side.
The resulting map is deletion of a uniform subset of $l$ occupied
edges followed by inverse uniform preparation of their permutation.
Its squared Gram is the central subgroup average at level $l$ of
the [complete-input test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
for parameters $n,n$ and shape $\lambda$. Erasing the two
distinguished labels by uniform projection multiplies the
normalization by $l+1$. Use the exponential tail there with
an extra polynomial factor for this loss. The remaining challenge
is to avoid this factor in the circuit for (2).

## 3. A random buffer exactly localizes the correction

Fix $l\ge2$, put $m=n-l$, $b=\min(l,m)$, $w=b+l$. On input
choose a uniform subset of $w$ occupied edges. Keep its endpoints
and the initial holes as the two local alphabets of size $w+1$.
The other edges pass through untouched. On output the inverse
preparation chooses a uniform $b$-subset of the $m$ surviving
edges and adds all output holes to recover the same alphabets.
For a local operator $V$ write $[V]$ for this sandwich of
isometries. It costs a constant number of sorted scans plus
the local operation. With a superscript $*$ denoting the local
version at $w$ in place of $n$, we have
$$
                        [D_l^*]=D_l .                          \tag{3}
$$
Each deletion has $\binom mb$ choices of buffer and
$\binom mb/\binom nw=(w)_l/(n)_l$.

If $b=m$, the whole register is local and no correction of
(3) is needed. Otherwise $b=l\ge2$. Write $a=(m/n)/(b/w)$.
For either or both endpoint types,
$$
 \begin{aligned}
 D_l R_i &=a[D_l^* R_i^*],\\
 D_l R_L R_R &= a^2 c [D_l^*R_L^* R_R^*]
                       +(m/n)^2(1-c)F_=,\qquad
                  c=\frac{b(m-1)}{m(b-1)}.                   \tag{4}
 \end{aligned}
$$
Here $F_=$ deletes the same edges as $D_l$ and averages the
two factors (identity minus endpoint swap) using **one common
surviving edge**. Each swap exchanges its endpoint with the old
hole. Labels of edges in this description follow the edges through
the swaps until deletion.

Indeed a swap on a deleted edge has no effect on the output,
so the centered difference vanishes for that choice. For one
swap the only remaining factor is the fraction surviving.
For two swaps the choices on the survivors are independent
with replacement, even for a common edge because source and
target actions commute. The probability of a common edge is
$1/m$ globally and $1/b$ in a uniform buffer. Conditioned on
equality or inequality the two laws agree. Matching the weights
gives (4). In particular $|1-c|=O(1/l)$ and $a\le2$.

The common-edge correction costs normalization $O(l+1)$ before
multiplication by $1-c$. For each of its four terms first
distinguish a uniform occupied edge on the input, apply the
desired endpoint swaps, and delete a uniform $l$-subset from
the other $n-1$ edges. On output undo the uniform distinction
among $m$ survivors. The input and output factors for the
distinction are $1/\sqrt{nm}$. With deletion scale
$1/\sqrt{(n-1)_l}$ their product is exactly
$1/(m\sqrt{(n)_l})$. Erase the original two hole labels as
in §2 with cost $l+1$. The small levels $l=0,1$ also use this
ordinary deletion procedure directly, with the centered swaps
as ordinary averages.

## 4. Why the local problem is cheap

We give an approximate block for each
$D_l^*\prod_{i\in I}R_i^*$, $I\subseteq\{L,R\}$.
First restrict the internal local permutation to shapes $\mu$
with defect $d=w-\mu_1\le d_0$, where
$d_0=C'\log((k+2)/\delta)$ with a sufficiently large constant.

**Error of the restriction.** The uniform $w$-subset preparation
makes the probability of the omitted local types on any global
internal $\lambda$ equal to the probability of a defect above
$d_0$ in the first $w$ entries of a uniform standard tableau
of shape $\lambda$. Indeed the averaged subgroup projector is
central on the occupied letters. Normalized trace and branching
give this probability. The masks are retained, so the estimate
is valid in norm on superpositions. The defect is stochastically
dominated by sampling $w$ times without replacement from $n$
positions of which $n-\lambda_1$ are bad. To prove this, fix
the order of the lower tableau and interleave it with the first
row. Among shuffles with given number of top letters in the
prefix, validity is more likely as that number increases.
Move a uniformly chosen late top letter to a uniformly chosen
early lower slot by exchanging the two. This gives the uniform
law at the next count and preserves every valid string.
Conditioning on validity therefore favors smaller defect.
On good scales the unconditioned mean is
$w(n-\lambda_1)/n=O(\log((k+2)/\delta))$ by the cutoff in §2.
A union bound on $d_0$ selected draws gives probability at
most $(e w(n-\lambda_1)/(n d_0))^{d_0}$. Take the constant
large enough to absorb squared polynomial losses from all
truncations and the elementary $O(l+1)$ normalization.
When $w\le d_0$ retain everything.

**Exact local matrix.** Write $q=l+1$. Resolve the two local
marked carriers into shapes $\rho,\tau$ obtained by adding
one box to $\mu$. For the $b$ remaining edges let the internal
shape be $\nu$. Use positive horizontal Pieri conventions
with occupied letters first. The map preserves both marked
carriers, and on this pair of types its matrix is
$$
 (D_l^*)_{\nu,\mu}=
 q\sqrt{\frac{f^\nu}{f^\mu}}\,
   \sqrt{\pi_\rho\pi_\tau},\qquad
 \pi_\rho=\frac1q\prod_{y\in\mu/\nu}
                       \left(1+\frac1{x_\rho-y}\right),         \tag{5}
$$
where $x_\rho$ is the content of $\rho/\mu$ and $f$ is tableau
dimension. Require all of $\mu/\nu,\rho/\nu,\tau/\nu$ horizontal
and use zero on invalid strips.

For a proof keep the old hole distinguished as in §2. At fixed
deleted masks the sum over the $l!$ permutations of the deleted
letters projects onto the symmetric suffix of $\mu$. At retained
type $\nu$ the matrix coefficient relative to the normalized
Fourier basis of $S_b$ is
$\sqrt{f^\mu/f^\nu}/\binom wl$ times the two shuffled Pieri
inclusions. The two ordinary mask inductions contribute
$\sqrt{f^\mu/(\binom wl f^\nu)}$ each, leaving
$\sqrt{f^\nu/f^\mu}$. On either side the uniform projection
forgetting the distinguished hole is the overlap between the
two-step chain $\nu\to\mu\to\rho$ and the single positive strip
$\nu\to\rho$. This is the square root of the
[last-box probability](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
in (5). To see the normalization explicitly the two-step
induction denominator on that axis is
$(w+1)\binom wl=q\binom{w+1}q$, with the factor $q$
removed by the uniform sum over distinguished slots.
Restoring the normalization $q$ on the two axes gives (5).

For a centered axis its additional coefficient is $1-x_\rho/w$.
If the added box is in the first row this is $d/w$. Otherwise
all first-row factors in (5) are at most one, and the positive
integer differences in the remaining factors are distinct,
so the product is at most $d+1$. In either case
$$
 (1-x_\rho/w)\sqrt{\pi_\rho}
                 \le 2(d_0+1)/\sqrt q .
$$
The uncentered coefficient is at most one. This is the
$\sqrt q$ saving per centered axis.

**Gate implementation.** Use the [hook transform](../growth/hook-recursion.md)
and [Pieri stream](../induction/batched-induction.md) on both
sides of (5), with all shapes of defect at most $d_0+1$.
For the forward block on arbitrary input use the adjoint of
the inverse encoder restricted to valid labels with blank work.
To block encode the square root of the dimension ratio, prepare
a uniform tableau of shape $\mu$. Keep only a prescribed
canonical ordering of its final $l$ entries on each valid
horizontal $\mu/\nu$. There are exactly $f^\nu$ accepted
tableaux at $\nu$. Reverse uniform tableau preparation on the
prefix, leaving the desired amplitude. This uses
[tableau preparation](../growth/sparse-tableau.md) or the
elementary hook-bounded deletion probabilities.
For the opposing overlap prepare a uniform candidate removable
corner of $\rho$ from a padded list of $d_0+2$ slots and
verify $\mu$ and the other constraints. Each valid pair
has one description. Apply the remaining factors by controlled
rotations using the above bounds. Products use sums of
logarithms on $O(k)$ entries with zero factors tested exactly.
All of these operations use $\widetilde O(k)$ gates with a
block normalization
$$
           \operatorname{poly}(d_0+1) q^{1-|I|/2}.
$$
This argument permits many possible $\nu$ and arbitrary global
Durfee size. In (2) the uncentered axes additionally cost
$s^{-(2-|I|)/2}$. Since $q/s$ is logarithmically bounded, (3)
and (4) give polylogarithmic absolute normalization at each level.

## 5. Assemble the columns

Stack the $H+1$ levels with a uniform superposition over $l$,
recovering $l$ from the final rank, including the signs $(-1)^l$.
Apply $P$ after stacking by the complete-column range test.
The resulting block has scale $\sqrt{s}$ times polylogarithms.
All length caps and buffers may be chosen coherently. The
cutoffs can depend on $s$ because the marked action on the
left commutes with the ideal block and its adjoint. In
particular the local input restriction of §4 is invariant under
relabeling of either local alphabet, and uniform subset averaging
therefore retains full marked equivariance. The common-edge
correction has this property too.

At each good fixed pair of marked type and scale, the exact
target (2) is bounded above and below on its domain by constant
multiples of $\sqrt s$ in singular value. The block approximates
this map to arbitrarily small absolute error there. Use singular
vector transformation with an inverse-polylogarithmic cutoff for
the polar. For example, after division by the common block scale,
the polar stability estimate follows by writing $X(X^\dagger
X)^{-1/2}$ and using the integral formula for the inverse square
root on the gapped interval. The loss is at most polynomial in
the inverse gap. Exact equivariance is used for the ideal truncated
blocks. Implemented block encodings may take inverse polynomial
local errors by telescoping over all uses. Bound the bad scale
component by twice its amplitude. The ideal output has the
unchanged scale-state tensor factor because the polar is $U_n$
at every good scale. Undo the scale test on the marked output
actions as in the complete case. This gives clean
$\widetilde O(k)$ gates in total at inverse precision included
in the logarithms.

The initial hole count can be retained as a branch bit when
combining with the complete input. Clear it at the end by
the complete-image range test since the two images are
orthogonal. Restoring parity and converting to physical
permutations costs $\widetilde O(k)$ by the signed flow.
This implements the prescribed isometry on these inputs.
A completion on larger initial hole counts remains unspecified.

The [dense tests](../../../tests/test_merge_angular.py) compare
(1), (3), (4) and (5) with small physical matrices. The new
ingredient relative to complete matching deletion is (4). A
single shared buffer creates a correlation between the two
averages. Its exact common-edge correction costs only a constant
after its $O(1/l)$ coefficient. For several initial holes one
would need simultaneous centering of several missing endpoints,
including their collision corrections.
