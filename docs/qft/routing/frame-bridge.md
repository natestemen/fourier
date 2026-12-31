# From an average parity test to a clean carrier

A parity phase is easier to route when one or both Young indices
are kept in physical permutations. This gives two different tests
for the [fixed phase reduction](../reductions/mask-phase.md).
The weaker error requirements matter even for an input entangled
with an arbitrary reference.

* **Two physical indices.** One fixed contiguous cut at error
  $O(1/\log n)$ in root-mean-square over each irreducible block
  suffices for [hidden exchange](frame-resource.md) on all equal
  shapes. A separate matching action would still be needed for
  the conventional coordinates.
* **One physical index.** On the other index keep the ordinary
  Young display. One fixed cut, contiguous on the physical side
  and alternating on the display, suffices for the **full Young
  QFT**. Here we need clean error $O(\epsilon/\log n)$ averaged
  over the physical index, uniformly on all unit vectors on
  the display in each shape.

The costs are quasilinear if the indicated test circuits are.
Constructing the fixed reflection in either encoding remains open.
The new step in the reduction is to spend a logarithmic number
of deliberately unused queries making the input to the rest of
the decoder almost completely mixed. The unused queries themselves
need only the indicated averages.

## 1. The two encodings

Write $G=S_n$, $D=n!$, $b^\lambda_{ij}=F_n^\dagger|\lambda,i,j\rangle$,
and let $R,C$ denote row and column reading. Define isometries
by their action on this abstract basis:
$$
 \begin{split}
  T b^\lambda_{ij}&=|\lambda\rangle b^\lambda_{iR}\otimes b^\lambda_{jC},\\
  Y b^\lambda_{ij}&=|\lambda,i\rangle\otimes b^\lambda_{jC}.
 \end{split}                                                     \tag{1}
$$
All permutations appearing on the right are physical. Compressing
the within-row uniform and within-column alternating orders gives
exactly the [signed incidence coordinates](sign-grid.md) for $T$.
The argument also works with $C$ and $R$ exchanged everywhere.
A prescribed
$T|x\rangle$ can be prepared with $x$ retained. Prepare the
[character transform](word-roof.md) of the identity cycle type,
giving amplitudes $d_\lambda/\sqrt D$. Attach the
[signed seed](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
$b^\lambda_{CR}$ by inversion, split a product into two uniform factors,
invert the first and exchange the factors. This gives
$d_\lambda^{-1/2}\sum_i b^\lambda_{iR}\otimes b^\lambda_{iC}$
at fixed shape. Multiply the first factor by $x$ on the left.
This preparability does not include erasing $x$. The decoder
below does not need this preparation.

Use $Z=T$ or $Y$ and write $|\tilde x\rangle=Z|x\rangle$.
On this code we want the single reflection
$$
       D_{B,A}|\tilde x\rangle=(-1)^{|B\cap x A|}|\tilde x\rangle.
                                                                    \tag{2}
$$
Put $b=\lfloor n/2\rfloor$, $a=\lfloor(n-1)/2\rfloor$.
For $T$ use $A=[a]$, $B=[b]$. For $Y$ use odd $n\ge3$
and take $A=[a]$, $B=\{2,4,\ldots,2b\}$. For even target
sizes use odd size one larger in the $Y$ reduction as in §5.
Handle sizes below three directly.

Let $E$ be the difference between a unitary trial on initialized
work and (2) with clean work, on this code only. Flags, leakage
and work all contribute. With $d=d_\lambda$, the respective
promises on **every** shape are
$$
 \begin{array}{ll}
 T: & d^{-2}\sum_{i,j}\|E T b^\lambda_{ij}\|^2\le\eta^2,\\
 Y: & \displaystyle\sup_{\|v\|=1}
       d^{-1}\sum_j\left\|E Y\sum_i v_i b^\lambda_{ij}\right\|^2
            \le\eta^2 .
 \end{array}                                                       \tag{3}
$$
Equivalently the squared error expectation is at most $\eta^2$
on any input density invariant under both translations for $T$,
or under right translations for $Y$. Indeed such densities are
respectively mixtures of the full block identities or of arbitrary
first-index pure states times maximally mixed second indices.
All references are allowed.

Left translations act on the first bank and right translations
on the second. On a physical bank arbitrary permutations cost
$\widetilde O(n)$ by sorting. On the display we only use parallel
layers of adjacent swaps, by the ordinary two-term Young rule.
Thus conjugating the trial to relabel either mask preserves its
averaged guarantee. The control for a coherent relabeling must
be independent of the data density when using this observation.

## 2. Independent probes before decoding

A probe prepares masks in uniform superposition, retains the
random keys and applies (2) by relabeling. With masks discarded
in the analysis the ideal channel multiplies the matrix entry
$(x,y)$ in the tilde basis by
$$
                K(x,y)=\mathbb E_{A,B}
                   (-1)^{|B\cap x A|+|B\cap y A|}.
$$
For $T$, take independent uniform masks of sizes $a,b$.
For $Y$, take $A$ uniform of size $a$, and choose $B$ by
independently swapping or keeping each disjoint pair in one of
the two matchings
$$
       (1,2),(3,4),\ldots,(2b-1,2b),\qquad
       (2,3),(4,5),\ldots,(2b,2b+1).
$$
Use the matchings in alternation, always with fresh randomness.
The kernel is invariant under both translations in the first
case and under right translations in the second. Prior ideal
probes therefore preserve exactly the symmetry required by (3).
This works even when the keys are retained coherently, since
the next probe uses its own independent keys.

**Decay estimate.** If $x,y$ differ in $m>0$ places, there
is an absolute $c>0$ such that $|K(x,y)|\le e^{-cm}$ for $T$.
For $Y$ the same bound holds for the product of the two kernels.

For a uniform mask of size $b$ and a fixed even difference
of size $r$ its parity expectation is
$$
        \phi(r)=(-1)^{r/2}\binom b{r/2}/\binom n r .              \tag{4}
$$
Indeed sample the $r$ positions against the fixed weight-$b$
sign word and use the coefficient of $z^r$ in
$(1-z^2)^b(1+z)^{n-2b}$. For $0<r<n$ one has
$|\phi(r)|\le 1/(n-1)$ by the successive ratios or by the
binomial formula. Also
$|\phi(r)|\le 2^{-\lfloor\min(r,n-r)/2\rfloor}$.
For the latter, count the choices with the smaller side split
evenly, or as evenly as possible at odd $n$, over two blocks
of size $b$ and at most one extra point. This gives a denominator
at least the numerator in absolute value times
$\binom b{\lfloor\min(r,n-r)/2\rfloor}$, which proves the bound.

For $T$ average over $B$ first. In (4) we have
$r=|A\mathbin\triangle y^{-1}x A|$. Its mean is
$2a(n-a)m/(n(n-1))$, between $m/2$ and $2m/3$.
Reveal membership of the moved points in $A$ one at a time.
The two possible completions couple by swapping membership at
the revealed point with a uniformly chosen eligible remaining
point. This changes at most four edge indicators in the difference.
The bounded-difference martingale bound therefore puts
$r$ between $m/4$ and $5m/6$ except with probability
$2e^{-\Omega(m)}$. On this interval (4) is exponentially small.
For bounded $m$, $r>0$ with probability at least $1/2$ by
the mean bound, and $r<n$ since $2a<n$. This supplies a
uniform constant loss as well.

For $Y$ average over $A$ first and use
$r=|B\mathbin\triangle xy^{-1}B|$. The two endpoints of a
moved edge disagree with probability one if paired, and
$1/2$ otherwise. There is just one unpaired vertex. Each
directed edge is paired in at most one of the two matchings.
Choose the matching with at most $m/2$ paired edges. Its mean
lies in $[m/2,3m/4]$. At most $m$ independent pair choices
matter, and each affects at most four indicators. The same
bounded-difference argument applies, with $7m/8$ as the upper
cutoff. For small $m$ use $r<n$ and the same constant loss.
The other kernel has modulus at most one.

**Operator comparison.** Starting with the symmetry of (3),
the diagonal in the tilde basis is $1/D$ and each entry has
modulus at most $1/D$. After $O(\log(2n))$ probes, the output
density $\rho$ on the code satisfies
$$
                            \rho\preceq 2 I/D .                  \tag{5}
$$
Indeed make the decay at most $(2n)^{-2m}$. Each row has at
most $n^m$ entries at distance $m$, so the absolute off-diagonal
row sum is below $1/D$. The comparison is on the code and
does not claim that the keys are disentangled.

## 3. Decoding after the probes

Now deterministic coherent masks are safe. For either fixed
cut we can implement variable masks using a bounded number of
conjugated calls. For $Y$ use the
[two-layer rule](../reductions/exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase)
on both sides, as arbitrary permutations on the physical side
include these layers. For $T$ we need the following even-size
detail. For any $0<t<n$ every even mask is the XOR of at most
$O(n/\min(t,n-t))$ masks of size $t$. Break it into even pieces
of size at most $2\min(t,n-t)$. For a piece of size $2l$,
pad its two disjoint halves by the same $t-l$ outside points.
Each piece is their XOR. This takes a constant number of masks
for both $t=a,b$ here. For an odd mask first XOR any one
fixed weight-$t$ mask if $t$ is odd. For odd $n$ either
weight works since complementing a mask changes the phase by
a known sign. For even $n$, $a=b-1$ and $b$ have opposite
parity. When $t$ is even we can still read the permutation by
probing the even subspace, as detailed next.

For odd $n$ use ordinary binary label columns as source masks.
For even $n$ use only **even** source masks. The $n-1$ pairs
$\{1,i\}$ separate the points, and $O(\log n)$ explicit even
masks suffice. For example take the binary label columns on
points $1,\ldots,n-1$, appending point $n$ to odd columns.
If the resulting code at point $n$ duplicates a point $i$,
append the two-point mask $\{n,j\}$ with $j\ne i,n$.
For even $n$ also use only even target masks for the Walsh
probes. On a given source mask $A'$ the target probe is
$B'=\bigoplus_{i<n} z_i(\{i,n\})$ for uniform bits $z_i$.
Hadamards before and after the phase return all bits of
$x A'$ relative to its bit at $n$. For an unambiguous
orientation choose the source masks to have weight different
from $n/2$. If any proposed code mask has weight $n/2$,
split it into two smaller even masks. This is possible for
$n\ge 8$ and preserves separation. At $n=6$ the half weight
is odd so no such split is needed. Use the direct circuit
for $n=4$. The cardinality fixes the orientation. For odd
$n$ use the full Walsh probe which returns $x A'$ directly.

The resulting strings identify $x$ by a sorted join. XOR it
into an external register and reverse the decoder. Thus with
the ideal phases the action is
$$
              |\tilde x\rangle|z\rangle\longmapsto
                          |\tilde x\rangle|z\oplus x\rangle .     \tag{6}
$$
Call the decoder before copying $Q$, including the probes
in §2. The external register does not participate in $Q$.

**Error ledger.** On an initial density as in (3), each initial
probe in the forward $Q$ incurs norm error at most $\eta$ on
its ideal input. The later queries in $Q$ incur at most
$\sqrt2\eta$. To see this, first take the maximally mixed code.
The previous Walsh queries are diagonal on the code for each
classical key and each completed query leaves $|\tilde x\rangle$
unchanged. The current Walsh variable is fresh, with uniform
probabilities even after earlier phases of the same query.
Each routed call therefore sees the maximally mixed code
conditional on that variable. Taking the expectation of its
positive squared error operator costs at most $\eta^2$ by (3).
For a general input after the initial probes use (5) and
linearity of the squared error expectation. The probe keys
are untouched in the rest of $Q$. These conclusions bound a
hybrid over actual unitaries, without assumptions on their
behavior off the code.

After ideal copying, the inverse $Q$ is compared by running
the same forward error argument from its ideal final state.
Indeed $\|\widetilde Q^\dagger Qv-v\|
=\|(Q-\widetilde Q)v\|$. Thus it suffices that the reduced
code densities at both ends of (6) satisfy (3). The total is
$O(\eta\log(2n))$ plus arbitrarily small synthesis error.

## 4. Two physical banks give hidden exchange

Start the code at the trivial shape and the two trivial
physical states, i.e. $D^{-1/2}\sum_x |\tilde x\rangle$.
Use (6) to copy $x$. Replace an external input $h$ by
$x^{-1}h$, keeping the separate copy of $x$, then uncopy it
using (6). The result is the isometry
$$
 U_Z|h\rangle=D^{-1/2}\sum_x Z|x\rangle |x^{-1}h\rangle,
 \qquad
 U_Z b^\lambda_{ij}=d^{-1/2}\sum_l Z b^\lambda_{il}\otimes b^\lambda_{lj}.
                                                                  \tag{7}
$$
The last equality follows from matrix multiplication.
For $Z=T$ test (7) on the normalized purification of the
maximally mixed input on a single shape. At the start of
the first copy the code is trivial. Whenever $x$ is copied
it is maximally mixed. At the end of the second copy, (7)
gives the maximally mixed state of the same shape on the code.
Thus the estimate of §3 applies to all four endpoints. In
particular at sufficiently small $\eta=c_0/\log(2n)$ the
normalized Hilbert–Schmidt error of (7) on each shape is
less than $1/16$.

Allocate the first physical permutation to one bank and
everything else to the other. At each shape (7) factors as
$b^\lambda_{iR}$ times an isometric function of $j$. The ideal
purity in the [two-bank test](frame-resource.md#4-an-encoder-with-no-tableau-readout)
is one. Replacing both copies of the normalized purification
by the trial changes the swap expectation by at most $4/16$.
Thus the trial has purity at least $3/4$ for every shape.
The averaged exchange and sign circuit in that test gives
clean hidden exchange with $O(\log(2/\epsilon))$ trial calls.
The [character transform and one fixed action](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
suffice to calibrate the standard coordinates. That fixed
action remains a separate requirement here.

## 5. A physical second index and a standard first index

Use (7) for $Z=Y$, now on **any** input. The trivial and
maximally mixed endpoints are as before. The final reduced
code density is a mixture of arbitrary first-index states
times maximally mixed second indices by (7). Thus §3 proves
clean operator error $O(\eta\log(2n))$ for (7) on the whole
input. Its first index is the ordinary Young basis, and the
rest is an isometric function of the second index per shape.

For a target on fewer letters pad the input permutation
by fixed points to the next odd size. Equation (7)
intertwines left translations with the ordinary action on
the first display. Restrict that display to the desired
prefix. By the Young branching rule it is a one-sided
isometry also at the smaller size, with the larger shape
and suffix among the spectators. The
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
therefore gives the full unrestricted transform. For target
error $\epsilon$ use $\eta=c_1\epsilon/\log(2n)$ with
sufficiently small $c_1$. There are $O(\log(2n))$ calls
to the trial or its inverse and $\widetilde O(n)$ other
bounded-arity gates, including independent masks, controls,
and the signed seed. A uniform random subset and its routing
keys use a uniform permutation, with reversible sorting.
All nontrial primitives can use inverse-polynomial shares
of the precision by telescoping.

The [finite checks](../../../tests/test_frame_bridge.py) test
the dephasing estimate, the even decoder and both density
promises directly. These checks do not implement the fixed
parity reflection at the claimed target cost.
