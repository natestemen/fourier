# How far a collective matching comparison reaches

15 December 2026. This gives a circuit for the actual central
comparison in [the single-tableau reduction](threshold-geometry.md)
on certain large subspaces, and identifies where that construction
runs out of room. In particular it handles **every call** needed to
read the first $t$ point-code bits from the crossing seed in
$\widetilde O(n4^t)$ gates, including the coherent shifts, comparisons
and their inverses. It is quasilinear for $2^t=\operatorname{polylog}n$.
The alphabet growth here is real. By half the ordinary binary code
length the exact state has exponentially little squared mass on
diagrams of Durfee size below $c\sqrt n$, for an absolute $c>0$.
This is a limitation of a shape promise, not a gate lower bound.

## 1. A circuit without a radial promise

On $2n$ vertices let $\mathcal M_n$ denote the perfect matching
module in its multiplicity-free Young encoding. Let $Q$ be the
number of all-odd edges, diagonal in matching columns. For any
$a+b=D>0$, on the entire subspace of shapes $\lambda_{a+1}\le b$
we can compute $[Q\ge z]$ into a target bit for a coherent integer
$z$, with cost
$$
                     \widetilde O(nD^2).                       \tag{1}
$$
In fact the same circuit can write the exact count. The target
and threshold can have arbitrary references. We use the project's
[hook transform](../growth/hook-recursion.md) and
[all-shape fixed-line circuit](threshold-domino.md#4-two-independent-projectors).

Use $J$ to add the right hyperoctahedral invariant factor. The
promised inverse hook transform now gives the uniform right coset
of all explicit permutations mapping the consecutive matching to
the specified one, extended linearly. Compute the count by a scan
of the image pairs, act on the target, and erase the arithmetic.
We have to justify transforming back after changing the target.

Every resulting multiplier on a permutation $h$ is a function of
$h^{-1}E$, where $E$ is the odd set. Its matrix coefficients are
in the two-letter word module. In fact for any function $f$ on
half-sets we can take $\langle E|\pi(h)\sum_S f(S)|S\rangle$,
where $\pi$ permutes sites.
A product of two matrix coefficients is a tensor product
coefficient. The original shapes occur in a signed word module on
$a$ even and $b$ odd symbols, by the
[hook seed](../growth/hook-recursion.md#1-the-signed-word-transform).
Tensoring that module with ordinary binary words is a signed word
module on $2a$ even and $2b$ odd symbols, by pairing letters site
by site. Only shapes satisfying $\nu_{2a+1}\le2b$ can occur.
Indeed horizontal Pieri for the even symbols gives at most $2a$
rows, and each odd symbol adds a vertical strip. This argument
works for each matrix element of a target operation. Thus the
forward hook transform with doubled parameters is on its promise.
The resulting state is right invariant, so $J^\dagger$ is legal.

The resulting clean isometry of (1) is specified only on the
starting sector. When using its inverse, take the adjoint of the
whole circuit on its ideal image. Reapplying a forward circuit
with the original undoubled cap to arbitrary outputs is not
justified. All the errors below are bounded by summing errors
on the ideal intermediate states, including image adjoints.

## 2. Removing the dummy pairs on arbitrary active inputs

Let $B_s$ denote the suffix matching with $s$ changed quadruples
as in [the comparison promise](threshold-geometry.md#3-using-just-the-comparison).
For any active matching $M$, the last absent consecutive pair in
$M\sqcup B_s$ lies at pair index $2s$ within the suffix, in
one-based pair numbering, or there is none in the suffix if $s=0$.
The [fixed-suffix reflections](threshold-domino.md#4-two-independent-projectors)
therefore recover $s$ by binary search. This does not require
being told the padding label. The reflections commute in matching
coordinates and the reversible decisions are deterministic there.
They use the same total quasilinear cost including inverses.

Controlled by this count, undo the local swaps and the fixed-pair
extension. The active threshold is now $z=(n+m)/4-s$, with $m$
the number of dummy pairs. Apply (1) to the active matching alone,
then restore the suffix and erase $s$ by reversing its readout.
This works for superpositions of all the pads and all promised
active Young labels. It constrains the shape **after unpadding**.
The physical space can include diagrams of unrestricted Durfee size
because the fixed-pair extension grows into them.

## 3. Actual trajectories of the crossing decoder

Use the exact $m=n$ search of the matching reduction. Read the
ordinary binary codes of $0,\ldots,n-1$ from least significant to
most significant. After $t$ completed bits write $d=2^t\le n$.
For a fixed valid transcript, the active state is uniform on the
matchings $M_\pi$ for which the images of the $d$ residue classes
are specified. The identity follows by applying each Walsh
sandwich to a fixed $\pi$ and then summing over $\pi$. The searches
and their phase computations are reversed, so no $\pi$-dependent
garbage is left. This is a description of the conditional vectors,
with no actual measurement.

These vectors are invariant under separate permutations of the
$d$ classes on the second half and their $d$ reported images on
the first half. By reciprocity and horizontal Pieri they have at
most $2d$ rows in the ambient active matching representation.
They can have arbitrary second index or multiplicity when further
restricted to the first $n$ vertices.

During the next bit query, fix the Walsh mask register in the
computational basis. The [local decomposition](threshold-geometry.md#3-using-just-the-comparison)
uses at most nine pairs of public half-sets. Refine the classes
in each half by membership in those sets, giving at most
$2^9 d$ classes per side. Every partial search record, phase,
and their inverses depend on $\pi$ only through the corresponding
intersection counts. All of these counts are invariant under the
refined class permutations. Thus, conditional on any such
computational record, the active shape still has at most
$2^{10}d$ rows. Public Young relabelings preserve shape. This
argument is applied at the interfaces of the exact comparison
calls, after removing the pad. It also holds for the span over
all control values and transcripts.

Use (1) with $a=\min(2n,2^{10}d)$ and $b=0$. A logarithmic
number of calls at each bit, the shift operations and their
reversals cost $\widetilde O(nd^2)$. Summing over earlier bits
is geometric. In particular this supplies a collective partial
readout without charging a separate full-size point query per
vertex. This estimate is for the forward read from its specified
seed and reversal on its image. It does not grant a free unread
after changing arbitrary data as a function of the hidden $\pi$.

## 4. A sharp change in the required shape cap

Let $D(\lambda)$ be the side of the largest square in the diagram.
For every valid transcript after $t$ bits and $1\le d=2^t\le\sqrt n$,
the squared norm of the projection onto ambient $D(\lambda)\le r$
is at most
$$
    \frac{(2r)^n}{M}\sqrt{\binom{n+d^2-1}{n}}
       \ \le\ (n+1)^d\left(\frac{4r}{d}\right)^n ,
     \qquad M=\frac{n!}{\prod_{i=1}^d m_i!},                   \tag{2}
$$
where $m_i$ are the residue class sizes. Thus for $d$ tending to
infinity in this range, essentially the entire state has Durfee
size $\Theta(d)$, uniformly in the reported words. At
$t=\lfloor(\log_2 n)/2\rfloor$ even $r=\lfloor\sqrt n/32\rfloor$
keeps only exponentially small mass. The same upper bound on
retained mass holds at finer binary resolutions, as explained below.

**Proof.** Restrict to permutations of the first $n$ vertices.
The $M$ distinct conditional unit vectors form a transitive
permutation module on words of content $(m_1,\ldots,m_d)$.
They are orthogonal because they are supported on disjoint sets
of matchings. A central prefix projector has identical diagonal
on all these vectors. Write $b_\sigma$ for the multiplicity of
$[\sigma]$ in this word module. The probability of prefix shape
$\sigma$ is therefore exactly $d_\sigma b_\sigma/M$.

The commutant dimension $\sum b_\sigma^2$ counts orbits on ordered
pairs of words, since each commuting matrix is constant on each
orbit. An orbit is specified by a $d$-by-$d$ contingency table
with the given margins. Dropping the margins but keeping the total
$n$ bounds the dimension by $\binom{n+d^2-1}n$. Each $b_\sigma$
is at most the square root of that number. On the other hand
$\sum_{D(\sigma)\le r}d_\sigma\le(2r)^n$ since the signed word
module with $r$ symbols of either parity contains every one of
these shapes. By branching, a small ambient square forces the
prefix square to be at most as small.
Finally the histogram is balanced, maximizing $M$, so
$M\ge d^n/(n+1)^d$, and $d^2\le n$ bounds the square root by
$2^n$. This proves (2).

For $\sqrt n\le d\le n$ retain the first inequality of (2).
Now $M\ge n!/\lceil n/d\rceil^n\ge(d/(2e))^n$ and
$\binom{n+d^2-1}n^{1/2}\le(\sqrt{2e}\,d/\sqrt n)^n$.
Thus an upper bound is
$(4e\sqrt{2e}\,r/\sqrt n)^n$, exponentially small at the same
choice $r=\lfloor\sqrt n/32\rfloor$. For a completed code with
empty classes take $d=n$. These prefix bounds persist with any
fixed suffix, since the prefix action and orthogonality are
unchanged. They also hold without conditioning on a transcript
because the reports are in orthogonal registers.

In particular the half-code barrier is present before either
index of the final full transform has to be decoded. Extending
the same implementation by simply throwing away its large
diagrams cannot work. This argument does not preclude a gate
implementation on those diagrams, a different choice of
intermediate states, or a different comparison circuit.

[Small checks](../../../tests/test_threshold_frontier.py) compare the
prefix law to literal conditional matching states in the
[single-tableau matrices](../../../experiments/threshold_geometry.py)
and to a [Pieri calculation](../../../experiments/threshold_frontier.py).
They also test the promised doubled support after comparison.

## 5. A local test for proposed shortcuts on the crossing span

Does restricting the input to crossing matchings also remove the
linear point-degree requirement of the comparison? The answer is
no, even when we demand just the compressed operator. This follows
by transporting the [transposition commutator](../spin/vacuum-response.md#8-a-lower-bound-that-survives-coherent-error-and-padding)
through the crossing embedding. The earlier argument for a subgroup
of permutations does not directly apply to a matching space.

Use $N=2(n+m)$ vertices with $n,m=2\bmod 4$, $2\le m\le n$.
Fix one pad $s=(m-2)/4$ and let $V$ map $|\pi\rangle$ to
$|\widehat{M_\pi\sqcup B_s}\rangle$. Let $T$ be the average of the
$\binom N2$ single transpositions acting by relabeling matchings,
and let $T_n$ be the corresponding left average on $S_n$.
Set $B=\binom N2$. Then
$$
 T V=V L+E,\quad L=\alpha T_n+\beta I,\quad
 \alpha=2\binom n2/B,\quad \beta=(n+m)/B,\quad
                       \|E\|\le2/\sqrt B.                     \tag{3}
$$

Indeed transpositions inside either active half give the same
average since the transposition class sum is central. The $n+m$
edge flips fix the matching. Every other transposition leaks out of
the span. In the matching basis the remaining incidence matrix has
column sums at most $B$ and row sums at most four before normalization.
For two active edges the new matching has a unique internal edge in
each half. There are two ways to reconnect them across the halves
and two swaps for each reconnection. For a change involving the
suffix the original suffix is known. Two crossed active-suffix
edges identify their two predecessor edges, and a suffix-only change
also leaves the predecessor unique. Each of these has at most two
swaps. The row and column sum norm bound proves (3).

Let $A$ be the signed block of a binary circuit of total physical
point degree $t$ on the matching register, allowing arbitrary gates
within shapes and free transposition whenever available. As in the
cited proof, summing contents makes $T$ scalar on each Young shape,
and the trigonometric polynomial estimate gives
$\|[T^2,A]\|\le16(2e+1)t/N$.
Equation (3) and $\|T^2 V-V L^2\|\le2\|E\|$ imply
$$
                  \|[L^2,V^\dagger A V]\|
                     \le16(2e+1)t/N+8/\sqrt B .              \tag{4}
$$
Take the uniform normalized sums of $\pi$ at levels
$b=|A_0\cap\pi A_0|$ for $A_0$ the odd set of a half.
On this invariant space the upward and downward probabilities
of $T_n$ are $(n/2-b)^2/\binom n2$ and $b^2/\binom n2$.
The matrix entry connecting neighboring levels is the geometric
mean of the two opposite probabilities. The hold probability is
at least $2\binom{n/2}2/\binom n2$. Thus $L^2$ has a positive
constant-order entry from $(n-2)/4$ to $(n+2)/4$ uniformly in $m$.
Precisely these levels straddle the physical cut $(n+m)/4$ after
adding $s$.

If the compressed block approximates the threshold sign within
operator error $\xi$, this entry of its commutator has magnitude
at least twice the entry of $L^2$ minus $2\xi$. Even a constant
gap in a diagonal signed block suffices with correspondingly small
$\xi$. Equation (4) forces $t=\Omega(N)$. The same calculation
uses only the compression **between uniform level vectors**, since
their span reduces $L^2$. It does not rule out a quasilinear circuit
which crosses that many shapes in one collective operation.
