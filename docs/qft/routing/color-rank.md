# How much can the two actions compress the colors?

Use the [balanced staircase](balanced-rank.md) with $q=kt$,
$k$ divisible by four, $m=kt^2$ and $N=|\Lambda|$. Take
$$
 \Lambda=((kt)^t,((k-1)t)^t,\ldots,t^t),\qquad
 \theta=(((k-1)t)^t,\ldots,t^t),\qquad
 \beta=((2t)^{q/2}).
$$
Keep V on the column-reading index of $\beta$ with arbitrary copies.
Take the shortest H reference, the $t$ strips of length $q$.
It has type $\alpha=(q^t)$ with the row-reading index.
Indeed, only carriers dominating $\alpha$ can contain these
run symmetries, and all have width at most $q$ by the
product $s_{(t^t)}^k$. The unique H path gives one copy.

The two actions give one spectral saving and two obstructions
to simple ways to fuse the descent.

* The required peak is the zero eigenspace of a transposition
  sum on the joint sector, with gap at least $3t$ and norm at most
  $(2q+t)t^2$. This gives a polynomial filter of degree
  $O(\sqrt m\log(1/\epsilon))$. A fast circuit for the normalized
  operator and a way to load the eigenspace are still needed.

* Under the two symmetric group actions, almost all the input
  dimension must go into exponentially large Kronecker multiplicities.
  For the shortest H, on a common subspace of relative dimension
  $1-\exp(-\Omega(m))$, **at least $m/512$ edges must remain outside
  every plane of $\lfloor 2k/3\rfloor$ colors**. This allows arbitrary
  common unitary changes of color basis. The asymptotics here take
  $k\to\infty$ and $k^2\log m=o(m)$.
* There is a natural subspace with exactly the right dimension
  obtained by putting one square in each color. **No passive
  fermionic mode rotation** of this subspace gives the desired
  image, even allowing vacuum work modes. This holds at every $k,t$.
  The proof uses a gap in the expected first hit count.

These are restrictions on the proposed reductions. They leave open
efficient circuits mixing multiplicities and interacting modes.

## 1. Exact multiplicity space

Follow each original slot through the known reversals, labeling an
edge by its pass of emission, including the final closed inversion.
The [singleton equivariance argument](hit-expectation.md#4-a-cumulative-bound-on-every-h-carrier)
uses order transport on survivors, so the two actions permute just
the respective endpoint labels of these colored matchings.
With $b$ colors their ambient representation is
$$
 \mathcal X_b=\operatorname{Ind}_{\mathrm{diag}\,S_m}^{S_m\times S_m}
                    (\mathbb C^b)^{\otimes m}.
$$
Indeed the identity matching has diagonal stabilizer and that
stabilizer permutes its color slots. The actual descent uses $b=k$.
Frobenius reciprocity and Schur–Weyl duality give, for any H type
$\alpha$, the following multiplicity of $[\beta]\boxtimes[\alpha]$,
as a color representation.
$$
 M_{\beta,\alpha}(b)=
 \operatorname{Hom}_{S_m}([\beta]\otimes[\alpha],(\mathbb C^b)^{\otimes m})
 \simeq\bigoplus_{\nu\vdash m}
           \mathbb C^{g_{\beta\alpha\nu}}\otimes S_\nu(\mathbb C^b).
                                                               \tag{1}
$$
Here $g$ is the Kronecker coefficient and $S_\nu$ the Schur functor.
For the shortest H there is also an exact exterior realization
$$
 M_{\beta,\alpha}(b)\simeq
 \left[\bigwedge^m(\mathbb C^{2t}\otimes\mathbb C^t
                              \otimes\mathbb C^b)\right]^{SU(2t)\times SU(t)}.
                                                               \tag{2}
$$
Antisymmetrizing the slots asks for sign in the diagonal action.
The two special unitary invariants force the first two Schur shapes
to be $\beta^\top=((q/2)^{2t})$ and $\alpha=(q^t)$, respectively.
Transposing $\beta$ supplies the sign. This identification preserves
the color action, including the occupation of each color, which
counts edges with that tag. In particular $M(b)=0$ for $b<k/2$,
and $\dim M(k/2)=1$ by the top exterior power.

## 2. A common high-dimensional subspace for all color bases

Write $C=c^\Lambda_{\theta,\beta}$. The
[dimension formula](balanced-rank.md#1-rank-of-the-required-multiplicity-space)
gives, with natural logs,
$$
 \log C=(\gamma+o(1))m,\qquad
 \gamma=\int_0^1\!\!\int_0^1\log(1+1/(x+y))\,dx\,dy
        =\frac92\log 3-6\log 2>0.784 .
$$
Indeed the square dimension in that formula gives the midpoint
sum on the $t\times t$ grid. For $0<x+y<\delta$, each distance
$d/t$ has multiplicity $d$, so $\log(1+t/d)\le t/d$ bounds the
normalized omitted sum by $\delta$. The denominator in the rank
bound costs $O(t^2\log(2k))=o(m)$ in its logarithm.

Let $l=\lfloor 2k/3\rfloor$ and $s=\lfloor m/512\rfloor$.
First pick the first $l$ colors. The dimension in (2) with at
most $s$ edges outside them is bounded by
$$
 \sum_{j=0}^s \binom{2lt^2}{m-j}\binom{2(k-l)t^2}{j}
 \ \le\ \exp\big((0.766+o(1))m\big).
$$
Dropping both invariance conditions gives the sum. The binomials
increase up to $s$ in this range. With $H$ binary entropy in nats
and $u=1/512$, the exponent is bounded by
$\frac43 H(3(1-u)/4)+\frac23 H(3u/2)<0.766$.

Now take the span over *all* $l$-planes. The small-outside-count
test is a weight projection on the Schur factor in (1).
If it touches a type $\nu$, it takes at least one dimension
for **each** of its $g_{\beta\alpha\nu}$ copies.
Rotations fill at most $\dim S_\nu(\mathbb C^k)$ dimensions per
copy. By the Weyl dimension formula this factor is at most
$(m+1)^{k(k-1)/2}=\exp(o(m))$. Thus even the union of these
rotated subspaces has span of dimension $\exp((0.766+o(1))m)$
or less. Equivalently the types touched are precisely those
with $\sum_{i>l}\nu_i\le s$, by the highest weight and dominance.
Intersect the input with the inverse image of the orthogonal
complement of this span. Its codimension is at most the bound
just proved, since the two carrier indices are fixed. This gives
the common subspace and the asserted probability-one statement.

The same dimension comparison, using at most $(m+1)^k$ possible
$\nu$, discards every summand in (1) with
$g_{\beta\alpha\nu}\le\exp((\gamma-\epsilon)m)$ for any fixed
$\epsilon>0$, losing only an exponentially small fraction of
the input dimension. Thus rotating colors, or keeping only the
Schur labels and their unitary indices, leaves a large multiplicity
problem even on the specified column-reading lines.

### Allow any independent H reference

For arbitrary $\alpha$, the Kronecker bound still holds, and the
color bound holds with $l=\lfloor\sqrt k/12\rfloor$ and $s=0$.
Here the discarded probability is at most $\exp(-\Omega(m))$ on
a subspace of relative dimension $1-\exp(-\Omega(m))$ depending
on the fixed reference. This strengthens the color interpretation
of the [counting argument](hit-expectation.md#5-a-rank-obstruction-through-order-sqrt-k-passes-for-any-fixed-h)
by allowing arbitrary common color rotations at the end.

Indeed use the signed Durfee index on H with at most $2\sqrt m$
runs. For $l$ colors the orbit counts for the $2t$ V runs against
these H runs use at most $4lt\sqrt m\le m/3$ bins. Each orbit
supplies at most one signed line. Thus $\dim M_{\beta,\alpha}(l)$
is at most $\binom{m+\lfloor m/3\rfloor}{m}$, with log at most
$(\frac43 H(1/4)+o(1))m<0.75m$ eventually. The same rotation
argument applies in (1). For either discard test the projection
commutes with both actions. In each H carrier its pullback on
the multiplicities is a positive contraction of trace at most
the discarded rank. Contracting with a normalized H density
matrix cannot increase that trace, and the H carrier probabilities
sum to one. For trace bound $R$, keep the spectral subspace below
$\sqrt{R/C}$. At most $\sqrt{RC}$ dimensions are lost.
This proves both assertions and permits an independent
purification of H.

## 3. The two actions narrow the spectrum

Complete the open grid to a permutation of $N$ slots. Fix both
prefix types to $\theta$, the V tail type to $\beta$ and the H
tail type to $\alpha=(q^t)$, allowing all peaks. Let $T$ sum all
transpositions of $S_N$ by left multiplication. Since it is
central, it acts the same by right multiplication. At total
type $\lambda$ its eigenvalue is the content sum
$c_\lambda=\sum_{(i,j)\in\lambda}(j-i)$. The required $\Lambda$
has $c_\Lambda=0$ by self-transposition. For **every other peak**
on these types,
$$
                     3t\le c_\lambda\le(2q+t)t^2 .           \tag{3}
$$

Indeed $c^\lambda_{\theta,\alpha}>0$ implies $\lambda_i\ge q$
for $i\le t$ by containment of $\alpha$. Also
$\lambda_{i+t}\le\theta_i=\Lambda_{i+t}$ by adding $t$
horizontal strips to $\theta$. The second coefficient
$c^\lambda_{\theta,\beta}>0$ permits adding $2t$ vertical
strips, so $\lambda_i\le\theta_i+2t=q+t$ for $i\le t$.
Thus relative to $\Lambda$ at most $t^2$ boxes move up from
below the first $t$ rows. Each gains at most $2q+t$ in content.

For the gap let $\delta_i=\lambda_i-\Lambda_i$ and
$D_j=\sum_{i\le j}\delta_i\ge0$. The top $t$ rows have a
nonzero gain when $\lambda\ne\Lambda$, so every $D_j$ for
$1\le j\le t$ is at least one. Concavity of $D$ on $[t,2t]$
and $D_{2t}\ge0$ extend this to $2t-1$ by integrality.
Summation by parts gives
$$
 c_\lambda-c_\Lambda
 =\sum_{j\ge1}D_j(\Lambda_j-\Lambda_{j+1}+1)
      +\frac12\sum_i\delta_i^2\ge3t .
$$

Consequently put $a=3t$, $b=(2q+t)t^2$ and $R=I-T/b$.
With $T_d$ the degree $d$ Chebyshev polynomial take
$$
 f_d(x)=\frac{T_d(x/(1-a/b))}{T_d(1/(1-a/b))}.
$$
This has parity $d$ and absolute value at most one on $[-1,1]$.
On the required peak $f_d(R)$ is identity and it has norm at most
$2\exp(-d\sqrt{a/b})$ elsewhere on this sector. This follows
from $\operatorname{arcosh}(1/(1-a/b))=
\operatorname{artanh}\sqrt{1-(1-a/b)^2}\ge\sqrt{a/b}$. Thus degree
$O(\sqrt m\log(1/\epsilon))$ suffices for spectral approximation
at error $\epsilon<1/2$. The single condition on $\theta,\beta$
alone would allow $\lambda=\theta+\beta$ with content sum
$k(k+1)t^3/2$, larger by order $k$.

The spectral statement transports to the image of the all-peak
descent by conjugation. It does not give access to that conjugated
operator on arbitrary colored matchings. In particular the ordinary
sum of transpositions as a linear combination of unitaries has
normalization $\binom N2$, which loses the saving. Even a block
encoding of $T/b$ alone does not give a normalization-one block
encoding of $R$ just by adding identity. A projector alone does
not set a basis or guarantee overlap.

## 4. A first-hit gap for every required input

For the shortest H let $Z$ count matches of the two tails in
the completed $S_N$ permutation. This is the first color count
by [completion of the open pass](hit-expectation.md#1-a-formula-for-the-entire-first-moment-operator).
Then
$$
 Z\ge t^2,\qquad
 \Pr[Z>t^2]\ \ge\ \frac{q/2+t}{2q+t}>\frac14,\qquad
 \mathbb E Z\ >\ t^2+\frac14 .                                \tag{4}
$$

Here is the argument in singleton coordinates. On both sides
the prefix has type $\theta$ and the tails have types $\beta$
and $\alpha$. At fixed $Z=z$ there are four matched blocks.
Write $\kappa,\eta,\xi,\nu$ for the types on prefix–prefix,
V-tail–H-prefix, V-prefix–H-tail and tail–tail edges respectively.
The same type occurs at both ends of each block. This follows by
restricting to a representative of the orbit with count $z$,
whose stabilizer is the product of the four diagonal permutation
groups. Equivalently apply the ordinary Fourier transform within
each block. Thus all four LR coefficients
$$
 c^\theta_{\kappa,\eta},\qquad c^\theta_{\kappa,\xi},\qquad
 c^\beta_{\eta,\nu},\qquad c^\alpha_{\xi,\nu}
$$
must be nonzero. Since $\xi$ sits in both $\theta$ and $\alpha$,
$m-z=|\xi|\le(q-t)t$. Equality forces $\xi=((q-t)^t)$,
$\nu=(t^t)$ and $\eta$ the rotated complement of $\nu$ in
$\beta$, by rectangular duality. Also $\kappa$ is the staircase
with $k-2$ plateaus. Indeed the $t$ horizontal strips of width
$q-t$ each use every column of $\theta$, deleting $t$ cells
in each column.

Write $P$ for the event $Z=t^2$.
On that event a transposition preserves $Z$ exactly when the
two endpoints lie in the same prefix/tail part on at least one
side. Inclusion–exclusion of these two sums gives on the specified
prefix and tail types
$$
 PTP=(2c_\theta+c_\beta+c_\alpha-c_\kappa-c_\eta-c_\xi-c_\nu)P
     =(q/2+t)t^2 P .
$$
The subtracted sums are precisely the four within-block
transposition sums. Both staircases and the square have content
sum zero, and the two rectangular differences contribute
$(2t-q/2)t^2$ and $(q-t)t^2$.

For a unit input $\psi$ in the completed grid, $T\psi=0$ since
$\Lambda$ is self-transpose. The event $P$ commutes
with both prefix and both tail actions, so the upper bound (3)
applies to $P\psi$ too. Subtract its component along $\psi$,
which makes zero contribution to the quadratic form. With
$p=\|P\psi\|^2$ we get
$$
 (q/2+t)t^2p
   =\langle P\psi,T P\psi\rangle
   \le (2q+t)t^2(p-p^2) .
$$
This proves (4), including $p=0$.

There is also a support constraint through the whole descent.
For the first $r$ colors, $1\le r\le k$, one has
$$
        rt^2\le\sum_{j=1}^r Z_j\le \min(m,2rt^2).
$$
Indeed at the $r$th inversion the incoming H strips end at the
current anchor of width $q-rt$. Each of the $t$ surviving H
strips has length at most that width, which proves the lower
bound. At the final closed inversion no slots survive. The
upper bound follows from the $2t$ by $t$ binary tables.

## 5. Consequence for a product of squares

In (2) at $b=k$, impose exactly $t^2$ particles per color and
a separate $SU(t)$ invariance for each color. Keep the common
$SU(2t)$ invariance. In one color the separate invariance
picks out $S_{(t^t)}(\mathbb C^{2t})$ by exterior duality.
The common invariance then gives precisely the dimension $C$
from §2. Thus dimension alone would allow using this subspace
as the descent image.

But every normalized state there has one-particle density $I/2$.
Off-diagonal color blocks vanish by fixed occupations. Within
a color, the two unitary symmetries force a scalar on the
$2t^2$ modes, with trace $t^2$. Every passive rotation of all
$2kt^2$ modes preserves this density. With additional vacuum
modes the density stays bounded above by $I/2$, even after
discarding work modes. Hence the first color has expectation at
most $t^2$, contradicting (4). Since the observable has range
$[0,2t^2]$, the trace distance to the desired output is at least
$1/(8t^2)$. The argument allows an arbitrary encoding
of the input into this square subspace and arbitrary output
phases diagonal in the occupation basis.

There is a separate small example for fixed nonvacuum ancillary
states. At $k=4,t=1$, the compressed first-count operator on the
two required V copies has eigenvalues
$$
                     8/5\ \pm\sqrt{3/175}.
$$
For the exact calculation take the 24 orders of the disconnected
boxes. With adjacent generators $s_i$ let $B$ sum all six tail
transpositions. The projector to the specified line in all
$[2,2]$ copies is
$(1-s_1)(1-s_3)(B+2)(B+6)/48$ by the two column signs and
the three possible content sums. Compress the diagonal
$4/(2a-1)$, where $a$ is the last row, by this projector using
the [last-box formula](hit-expectation.md#2-bound-the-v-factor).
Its trace and squared trace moment are $16/5$ and $902/175$.
Any fixed independent ancillary state still gives an
input-independent one-body density after a fixed passive rotation,
so cannot implement these two expectations on the square encoding.
The [exact tests](../../../tests/test_color_rank.py) check this
calculation and the color dimension formula.
