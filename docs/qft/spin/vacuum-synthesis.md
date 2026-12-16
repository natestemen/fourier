# One simultaneous color query layer for the vacuum sign

15 December 2026. Define $n=2k\ge8$, $z=h^{-1}E$ for the alternating
half-set, and the [vacuum sign](blade-weak.md)
$$
   f(z)=(-1)^{\sum_{i=0}^{k-1}z_{2i}z_{2i+1}}.
$$
The model here is **one simultaneous layer** of $t$ binary queries
$|i,b\rangle\mapsto|i,b\oplus z_i\rangle$ with arbitrary entangled
input and arbitrary final measurement. All other operations on the
query system are independent of $z$. In Young coordinates a query
would have to act conditionally on $|\widehat h\rangle$, preserving it.
The bounds count slots in the layer. A cheaper joint implementation
of many slots, or a direct circuit on the Young labels, remains possible.

* Exact prediction takes **$k-2$ slots if $4\mid k$, and $k-1$ otherwise**.
* At any fixed error strictly between zero and $1/2$ the optimum is
  $k-\Theta(\sqrt k)$. For advantage $(\log k)^{-A}$, fixed $A>0$,
  it is $k-\Theta(\sqrt{k\log\log k})$. The constructions work on
  every input. The lower bounds allow arbitrary systematic errors
  under uniform balanced inputs.
* All gates surrounding the layer cost $\widetilde O(n)$ at these
  thresholds. The same concentration argument strengthens the
  [general shape-transition lower bound](blade-weak.md#4-high-two-row-support-even-for-weak-prediction)
  to $n/4-O(\sqrt{n\log(2/\delta)})$ at advantage $\delta$.

Section 5 also gives a matching degree tradeoff for the more general
[response criterion](vacuum-response.md). A Chebyshev walk of
degree $\Theta(n\sqrt\eta)$ attains mean squared change $\eta$.

In particular, reducing the required accuracy does little to shrink
this batch. A slot here reveals a color. A simultaneous action of the
full permutation on arbitrary input registers is a different model.

## 1. Exact prediction and the exceptional congruence

Write $M$ for the fixed pair involution, $\chi_S(z)=(-1)^{S\cdot z}$,
and $p_i=z_{2i}\oplus z_{2i+1}$. Then $|p|\equiv k\pmod2$ and
$f(z)=(-1)^{(k-|p|)/2}$. A phase $\chi_S(z)$ costs
$\min(|S|,2k-|S|)$ slots since complementing $S$ contributes the
known sign $(-1)^k$.

For odd $k$, prepare a uniform superposition of masks $S$ consisting
of any subset of whole pairs. All have even size, so $k-1$ slots
suffice. Their phases are the characters of $p$. A Walsh transform
reads the entire parity word. For even $k$ take a fixed singleton in
the last pair and freely choose whole pairs in the other $k-1$.
All sizes are now odd. The singleton contributes a common phase,
and the last parity follows from the public parity of $p$.

For $4\mid k$ use only odd-cardinality subsets of whole pairs.
The mask sizes are $2\bmod 4$, so $k-2$ slots suffice. An affine
parameterization by the first $k-1$ selector bits followed by Walsh
gives $p_i\oplus p_{k-1}$ for every $i<k-1$. Complementing all of
$p$ changes the exponent by $k/2-|p|$, even in this case. This
ambiguity leaves the sign exact.

For optimality take a pure input, including any purification.
Diagonalize each query target by Hadamards and group the basis
records by the parity set of active addresses. The output before
postprocessing is
$$
    \psi_z=\sum_{|S|\le t} \chi_S(z)v_S,\qquad
    v_S\perp v_T\ (S\ne T),\qquad \sum_S\|v_S\|^2=1.        \tag{1}
$$
On the group of even differences $e$ the overlap
$\langle\psi_z,\psi_{z+e}\rangle$ is the Fourier transform of the
probabilities $\|v_S\|^2$ aggregated modulo $S\sim S^c$. Exact
prediction forces zero overlap whenever **some** balanced $z,z+e$
have opposite signs.

Which differences survive? For $0<|e|<n$ a legal $z$ independently
chooses half the positions in $e$ and half outside. The ratio of
signs is $f(e)\chi_{Me}(z)$. For this to be constant, $Me$ must be
constant on each part, since either part allows arbitrary single
exchanges. As $|Me|=|e|$, we have $Me=e$ or $Me=e^c$. In the first
case $e$ comprises whole pairs and the ratio is $+1$, also for
$e=0,\mathbf1$. In the second case $e$ is a transversal with one
position in each pair. It has even size only for even $k$, and the
ratio is $(-1)^{k/2}$.

Thus the overlap has support in the subgroup of whole-pair masks,
enlarged by one transversal precisely when $4\mid k$. By Fourier
inversion the aggregated probabilities are invariant under toggling
any collection of whole pairs, with the restriction to an even
number of toggles when $4\mid k$. In any supported mask with $d$
singletons, these toggles attain every size $d+2j$, $0\le j\le k-d$,
if unrestricted or if $d>0$. A singleton pair can absorb an extra
toggle without changing the size. Some supported class therefore
has minimum representative size at least $k-1$. In the remaining
case $4\mid k$, $d=0$, double-pair counts of one fixed parity
are possible, reaching within one of $k/2$. This gives the matching
$k-2$ bound.

## 2. A pointwise predictor below half the addresses

Adapt [van Dam's Walsh interrogation](https://arxiv.org/abs/quant-ph/9805006)
to the known parity. For $t<k$ set
$$
   B=\{S:\min(|S|,n-|S|)\le t\},\qquad
   q=|B|/2^n=2\Pr[\operatorname{Bin}(n,1/2)\le t].
$$
Prepare the uniform state on $B$, apply $\chi_S(z)$ as above and
Walsh transform on all $n$ qubits. The measured word is $z+e$, with
$$
  \Pr(e)=\frac{1}{2^n|B|}\left|\sum_{S\in B}\chi_S(e)\right|^2.
$$
This law depends only on $|e|$, with $\Pr(e=0)=q$. Simply report
$f(z+e)$, including on unbalanced outputs. For every balanced $z$
the signed correlation satisfies
$$
     f(z)\,\mathbb E[f(z+e)]\ \ge\ q-\frac5{n+1}.              \tag{2}
$$

Indeed let $d$ count the $11$ pairs, also the number of $00$ pairs.
The mean sign ratio at error weight $l$ is
$$
  \frac{[x^l]\,(1-6x^2+x^4)^d(1+x^2)^{k-2d}}{\binom nl}.
$$
This follows by multiplying the pair contributions to
$f(e)\chi_{Mz}(e)$, grouping each $11$ pair with a $00$ pair.
The ratio is one at $l=0,n$. Otherwise its magnitude is bounded by
replacing $-6$ by $6$. The resulting ratio is the probability that
a uniform $l$-set meets each prescribed block of size four or two in
even cardinality.

Odd $l$ gives zero. By complementation assume $2\le l\le n/2$.
Each good set has at least $l(n-l-2)$ swaps to bad sets, since each
chosen element has at most two unchosen positions in its own block.
A bad set adjacent to a good one has two odd blocks. With block
sizes $a,b\le4$ and odd occupancies $u,v$, at most
$u(b-v)+v(a-u)\le10$ swaps repair it. Double counting gives a good
fraction at most $10/(l(n-l-2)+10)\le5/(n+1)$ for $n\ge8$.
This proves (2) even on the atypical words with all or no pairs mixed.

**Gate charge.** To implement the mask phase, compute the shorter
representative, sort its selected positions to the front and run
$t$ parallel slots, parking unused targets in $|+\rangle$ and active
ones in $|-\rangle$. Apply the complement correction, then reverse
all address work before Walsh interference. Reversible sorting,
the parity tests in §1 and the final sign cost $\widetilde O(n)$.
For $B$, start with uniform masks and flag membership. Prepare
$O(q^{-1}\log(2/\eta))$ independent copies, reversibly select the
first flagged copy and swap it into the active register. Within
every flag pattern with a hit the active state factors as exactly
the same uniform vector on $B$. The all-miss branch has norm at
most $\eta$ with an appropriate constant. Keep the flags and
remaining copies until reversal. This uses one query layer and
$\widetilde O(n/q)$ surrounding gates and space. No binomial table
or address memory is needed.

For fixed desired correlation less than one, choose
$t=k-c\sqrt k$ rounded down for sufficiently small fixed $c>0$.
The excluded middle has mass $O(c+k^{-1/2})$ by the maximal
binomial atom. For $r=k-t=O(\sqrt{k\log\log k})$, summing
$\lfloor\sqrt k\rfloor$ atoms just below $t$ gives
$q\ge c_0\exp(-C_0 r^2/k)$ for absolute constants. Indeed the
central atom is $\Theta(1/\sqrt k)$ and the ratio at distance $j$
is $\prod_{i=1}^j(k-i+1)/(k+i)\ge\exp(-O(j^2/k))$ in this range.
Thus a sufficiently small multiple of $\sqrt{k\log\log k}$ can
be saved at any prescribed inverse-log-power advantage. Choose
the all-miss probability smaller than the desired margin.
Conditional on preserving $|\widehat h\rangle$, majority, sign
and reversal then use the
[clean amplification](blade-weak.md#1-from-the-blade-to-a-quadratic-boolean-phase).

## 3. A uniform spin bound with arbitrary linear twists

On the weight-$k$ subspace of $2k$ qubits put
$$
  |u_S\rangle=\binom{2k}k^{-1/2}
             \sum_{|z|=k}f(z)\chi_S(z)|z\rangle .
$$
For the total-spin projector $P_{\ge r}$ onto spin $J\ge r$,
uniformly in every $S$ and $0\le r\le k$,
$$
        \|P_{\ge r}u_S\|^2\le4\sqrt\pi\exp(-r^2/(5k)).        \tag{3}
$$
The uniformity in the twist is important for arbitrary query inputs.

Write $J_x=\tfrac12\sum_i X_i$. For each pair let $a,b\in\{\pm1\}$
be its two character signs from $S$. Form the tensor product
$w_\theta$ of the normalized two-qubit states
$$
      \tfrac12(e^{-i\theta},b,a,-ab e^{i\theta}).
$$
Averaging $w_\theta$ over the circle gives $\sqrt{p_0}\,u_S$
where $p_0=4^{-k}\binom{2k}k\ge1/(2\sqrt k)$ by induction.
Each pair is maximally entangled for every angle. Its single-site
spin expectation vanishes, eliminating a linear drift in the
exponential moment.

More explicitly put $c=\cosh(s/2)$, $v=\sinh(s/2)$,
$x=\sin((\theta-\phi)/2)$, $0\le s\le1/2$. The pair matrix element
between angles $\theta,\phi$ of $(cI+vX)^{\otimes2}$ equals
$$
    c^2(1-x^2)+abv^2\sin^2((\theta+\phi)/2)
       +\tfrac i2 cv(a+b)(\sin\theta-\sin\phi).
$$
Its squared modulus is at most
$$
  c^4(1-x^2)^2+2c^2v^2+v^4+4c^2v^2 x^2
  \le \cosh^2(s)-c^2(c^2-4v^2)x^2
  \le \cosh^2(s)(1-x^2/2).
$$
Here $v^2<1/15$ and $\cosh^2(s)<4/3$. Multiply over all pairs
and integrate both angles. For the difference $d\in[-\pi,\pi]$,
$|\sin(d/2)|\ge |d|/\pi$, so
$$
 \langle u_S|e^{sJ_x}|u_S\rangle
 \le \frac{\cosh^k(s)}{p_0}
    \int_{-\pi}^\pi e^{-kd^2/(4\pi^2)}\frac{\mathrm d d}{2\pi}
 \le 2\sqrt\pi\, e^{ks^2/2}.
$$
The angular integral cancels the cost of conditioning on the slice.

Within each spin-$J$ copy the weight-zero state has symmetric
$J_x$ law and second moment $J(J+1)/2$, by rotations around $z$
and the Casimir identity. Its exponential moment is therefore at
least $\cosh(s\sqrt{J(J+1)/2})$ by the even power series and Jensen.
On $J\ge r$ this is at least $e^{sr/\sqrt2}/2$. Set $s=r/(2k)$
to get (3).

## 4. From spin to prediction

Use normalized counting measure on balanced words. Every character
$\chi_S$ with $|S|\le t$ lies in spin at least $k-t$. Indeed the
constant function is the fully symmetric weight-zero state of spin
$k$. A single-site $Z$ preserves the spin of the remaining sites
and can change total spin by at most one by coupling a spin $1/2$.
This also proves the inclusion for vector-valued functions.

In (1), let $A$ be the final signed observable with $\|A\|\le1$.
It acts on the query system only. The uniform correlation is the
inner product of $f\psi$ with $A\psi$, whose second vector is in
spin at least $r=k-t$. Orthogonality in (1) gives
$$
 |\mathbb E_z f(z)\langle\psi_z|A|\psi_z\rangle|^2
 \le \|P_{\ge r}(f\psi)\|^2
 =\sum_S\|v_S\|^2\|P_{\ge r}u_S\|^2
 \le 4\sqrt\pi\,e^{-r^2/(5k)}.                                \tag{4}
$$
A success probability $1/2+\delta$ has correlation $2\delta$.
Together with (2) this gives the stated orders.

For the more general point-degree model, use instead $S=\varnothing$
in (3). A degree-$t$ experiment with diagonal signed observable has
expectation function supported on shapes with first row or column
at least $n-2t$ by applying the experiment, sign and inverse to
the trivial label. The balanced slice has shapes $(n-j,j)$ of
spin $k-j$. For $2t<k$ the overlapping shapes have $j\le2t$,
so the squared correlation is at most $4\sqrt\pi\exp(-(k-2t)^2/(5k))$.
This argument does not require (1). Conversely the stronger (4)
uses orthogonality of the coefficients, which can fail for adaptive
queries. Neither bound charges a general circuit by its gate count.

The [reference calculations](../../../experiments/vacuum_synthesis.py) and
[tests](../../../tests/test_vacuum_synthesis.py) check exact distinguishability,
the actual Walsh experiment, pointwise error shells, the pair matrix
element and a direct spin projection on small slices.

## 5. Sharp point degree for a varying response

The [parallel decoder](vacuum-response.md) can use a much weaker
signal than prediction. Let $n=4m$, $m$ even, let $j$ count the $11$
pairs, and take $1\le L$ with $L+1\le m/4$. For a signed response
$a(j)$ define
$$
 D=\frac1{2L+1}\sum_{|j-m/2|\le L}|a(j+1)-a(j)|^2 .
$$
In the point-degree transition model, the minimum cost of supplying
some hidden-diagonal response
with $D\ge\eta$ is
$$
                 \boxed{\Theta(n\sqrt\eta)},\qquad 1/n\le\eta\le1.
                                                               \tag{5}
$$
The lower bound allows free shape transposition. It also survives
small operator-norm errors even for the restricted suffix promises
of the parallel decoder, as shown by the second proof below. The upper
bound uses ordinary sequential color queries with only polylogarithmic
additional gates per query. A smooth response can replace the hard
parity when small variation suffices.

### A polynomial bound that tolerates free sign twists

As in §4, with total transition cost $t$ the diagonal entries of the
signed observable have Fourier support in first row or first column
at least $n-2t$. Consequently these entries are a polynomial of
degree at most $2t$ in permutation matrix entries plus the sign of the
permutation times another such polynomial. For the long-row part,
each allowed representation occurs in the $2t$-fold point tensor
power by branching from the trivial representation of $S_{n-2t}$.
Products of matrix entries span its matrix coefficients. Transposing
partitions multiplies by the sign. We may assume $2t<n$.

In each disjoint consecutive quadruple choose either identity or
the swap of the middle two letters followed by the swap of output
letters zero and two within that quadruple. Both choices are even.
The first gives two mixed pairs, the second one $11$ pair and one
$00$ pair. On the resulting Boolean cube $x\in\{0,1\}^m$ we have
$j=|x|$ and each permutation matrix entry is affine in a single
variable or constant. Symmetrizing over $x$ of each weight therefore
gives a polynomial $P(j)$ of degree at most $2t$ with $|P(j)|\le1$
on every integer $0,\ldots,m$. Indeed a multilinear monomial of
degree $b$ averages to $\binom jb/\binom mb$. For an exact radial
observable $P(j)=a(j)$.

Here is a direct discrete derivative estimate. Let $d=\deg P\ge1$,
$D_0=\lfloor(d-1)/2\rfloor$ and $w=j+1/2$. Assume
$d\le m/4$, since the larger case already gives (5)'s lower bound.
Define a polynomial of degree at most $D_0$ by
$$
   R(y^2)=\frac{P(w+y)-P(w-y)}{2y}.
$$
Pick the largest odd $h$ with
$h(D_0+1/2)\le\min(w,m-w)$. Then $h\ge m/(6d)$ in the stated
window. At $y_i=h(i+1/2)$, $0\le i\le D_0$, both evaluation
arguments are integers and $|R(y_i^2)|\le1/y_i$.
The Lagrange basis at $1/4$ for these nodes has absolute values at
most those at zero, which equal
$$
   \frac{2\prod_{a=0}^{D_0}(a+1/2)^2}
   {(i+1/2)(D_0-i)!(D_0+i+1)!}
   \le \frac{2}{i+1/2}.
$$
For the inequality use
$\prod_{a=0}^{D_0}(a+1/2)=(D_0+1)!\binom{2D_0+2}{D_0+1}4^{-D_0-1}$
and $4^{-b}\binom{2b}b\le1/\sqrt{b+1}$ by induction.
Consequently
$$
   |P(j+1)-P(j)|=|R(1/4)|
       \le \frac2h\sum_{i\ge0}\frac1{(i+1/2)^2}
       =\frac{\pi^2}h=O(t/m).
$$
The constant polynomial case is immediate. This proves the lower
bound, also if the diagonal entries approximate $a(j)$ uniformly
to $\xi\le\sqrt\eta/4$, since the maximum desired difference is
at least $\sqrt\eta$.

### A stronger bound for noisy compressed observables

There is a second proof that also covers the
[fixed-suffix compressions](vacuum-response.md#2-moving-the-count-with-fixed-points)
with **operator-norm error and no global diagonality assumption**.
The key is to bound a commutator on the small radial space.
Here write $N=n$ for physical size, $b=N/2$ for logical size,
$16\mid b$, and $\ell=b/2$. Assume $2L\le b/8$, as in that decoder.
Let $A$ be the actual physical signed block, $\|A\|\le1$. For each
allowed suffix shift $s$, let $V_s$ extend $b$ letters to $N$ and
apply the suffix permutation. It suffices that, on the logical
radial space alone,
$$
    B_s=(V_s^\dagger A V_s)_{\rm radial}
             \quad\text{is within }\xi\text{ of }\quad
    D_s=\operatorname{diag}_{i} a(i+s)
$$
in the basis of unit uniform sums of hidden labels with $i$ full
pairs. The argument even allows different physical blocks of the
same degree bound for different shifts.

**Bandwidth.** Let $M$ act by $\max(\lambda_1,\lambda'_1)$ on
each physical shape. It is unchanged by transposition. A point
transition removes and adds one cell, so $A$ has bandwidth at most
$2t$ in $M$ and
$$
                     \|[M,A]\|=O(t).
$$
Indeed every unit-vector matrix element of
$e^{i\theta M}Ae^{-i\theta M}$ is bounded by one and has frequencies
in $[-2t,2t]$. To see the derivative bound, multiply the Laurent
polynomial by $z^{2t}$ for $z=e^{i\theta}$. The resulting polynomial
is bounded by $\max(1,|z|^{4t})$ by the maximum principle applied
also to its reversal. Cauchy's estimate on the circle of radius
$1/(4t)$ about one gives an $O(t)$ derivative. The case $t=0$
is immediate.

**Extension adds bounded error.** On the logical balanced slice,
the subspace of functions of $z$ alone, write $R$ for first row
length. All its shapes have at most two rows and $R\ge b/2$.
Uniformly on this space
$$
                       \|M V_s - V_s R\|=O(1).                 \tag{6}
$$
By the [exact extension formula](../growth/fourier-extension.md#1-the-exact-isometry),
squared coefficients follow Plancherel growth by $b$ boxes, with
distinct prefix basis states having disjoint path supports before
the shape-preserving suffix action. It suffices to bound the second
moment of the increase in the larger of first row and first column.
To increase it, a currently longest row or column must grow. If
the first row has length $r\ge b/2$, its growth probability is
$\prod_{j=1}^r h_{1j}/(h_{1j}+1)$ by the hook formula. For
$j\ge\lceil r/2\rceil$ the column has height at most $2b/j\le8$.
Thus $h_{1j}\le r-j+8$ on this half and the telescoping product
is at most $8/(\lfloor r/2\rfloor+9)\le32/b$. The transpose gives
the same bound for a long first column. In every history the chance
of incrementing $M$ is at most $64/b$. Summing individual and paired
increment probabilities bounds the second moment by $64+64^2$.
The suffix action commutes with $M$, proving (6) for superpositions.

**One radial edge.** The radial space is invariant under $R$ since
it consists of subgroup invariants and $R$ is central. Inserting
(6) on both sides of the commutator shows
$\|[R,B_s]\|=O(t+1)$. On the logical slice, $J=R-\ell$ is the
spin label. Hence the total-spin Casimir $C=J(J+1)$ satisfies
$\|[C,B_s]\|=O(b(t+1))$. In the weight-zero basis $C=J_-J_+$
is $\ell I$ plus Johnson adjacency, which exchanges a selected
position with an unselected position. For adjacent radial counts
its matrix element is
$$
           C_{i+1,i}=2(i+1)\sqrt{(\ell-2i)(\ell-2i-1)} .
$$
Indeed there are $(\ell-2i)(\ell-2i-1)$ ordered ways to use two
mixed pairs to increase the count, and $4(i+1)^2$ ways to reverse
the change using a full and an empty pair. Normalizing uniform
orbit sums gives the geometric mean of the degrees.

At $i=b/8$ this entry is $\Theta(b^2)$. Since $\|C\|=O(b^2)$,
$$
  |a(i+1+s)-a(i+s)|\, C_{i+1,i}
      =|[C,D_s]_{i+1,i}|
      \le O(b(t+1))+2\|C\|\xi .
$$
Choosing $s=j-i$ covers every desired physical $j$ in the window.
Consequently $\sqrt D\le O((t+1)/N+\xi)$. For sufficiently small
$\xi/\sqrt\eta$, (5) follows even under these compressed promises.
The same commutator argument without extension applies to a noisy
block on the full physical space by taking $b=N$ and $s=0$ and
using every central edge. This proof only constrains implementations
with the stated transition bandwidth.

### An explicit response attaining the bound

Let $u$ be a uniform superposition of all $2m$ pair addresses.
On address $i$ apply
$$
    Q_z(i)=-(-1)^{z_{2i}\oplus z_{2i+1}} .
$$
This takes two color phase queries and a known sign. Exactly $2j$
pairs have equal bits, so $\langle u|Q_z|u\rangle=1-2j/m$.
The walk $W_z=(2|u\rangle\langle u|-I)Q_z$ rotates the plane spanned
by $u,Q_zu$ with this cosine. A Hadamard test of $W_z^d$ has mean
$$
     a(j)=T_d(1-2j/m),
$$
including the one-dimensional endpoints. For odd $d$ this is up
to a common sign $\sin\phi(j)$ with
$\phi(x)=d\arcsin(2(x-m/2)/m)$. Use $1\le d\le m/8$. On the
window and the extra upper endpoint, increments
$\Delta_j=\phi(j+1)-\phi(j)$ obey
$$
     2d/m\le\Delta_j\le 4d/(\sqrt3 m).
$$
Write $b_j=(\phi(j)+\phi(j+1))/2$. The squared differences of
$a$ are $4\sin^2(\Delta_j/2)\cos^2 b_j$. The mean of $\cos^2 b_j$
over the window is at least $1/16$. To see this, the intervals
$[\phi(j),\phi(j+1)]$ together span a single interval containing
zero. On either side of zero,
$\int_0^x\cos^2 y\,\mathrm dy\ge x/4$ for $x\ge0$ by the double
angle identity. Trading integrals for midpoint samples of the
1-Lipschitz function $\cos^2$ gives a mean at least
$$
      \frac{\min\Delta_j}{4\max\Delta_j}-\frac{\max\Delta_j}2
         \ge \frac{\sqrt3}8-\frac1{4\sqrt3}>\frac1{16}.
$$
Since $\sin(\Delta_j/2)\ge\Delta_j/\pi$, this yields
$D\ge d^2/(\pi^2m^2)$. Choose the least odd $d\ge\pi m\sqrt\eta$
if it fits the cap. Otherwise $\eta$ is already bounded below by
a positive constant for large $m$, and §1 supplies $D=4$ at linear
cost.

Each color query has point degree one, including controlled uses.
Prepare $u$ by binary interval splitting with the exact ideal rotations,
and conjugate a zero reflection by that preparation. All addresses
and counts have logarithmic width. There is no rotation table since
at each prefix length only one prefix has an incomplete dyadic
interval. Synthesizing the preparation and its inverse to error
$O(\xi/(d+1))$ per call suffices by a gate hybrid. Thus the
nonquery cost is $\widetilde O(1+d)$ and the
[sequential Young implementation](../reductions/point-hook.md#1-one-hidden-image-in-full)
would cost $\widetilde O(n(1+d))$ under the single-induction
proposal. A faster collective walk on Young labels is still needed
to get a quasilinear full transform by this route.
