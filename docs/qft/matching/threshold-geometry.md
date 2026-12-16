# The central comparison on a multiplicity-free matching module

15 December 2026. A full two-index Young transform reduces to **one
tableau, only shapes with even row lengths, and no multiplicities**.
The primitive is a central threshold on perfect matchings in their
Young coordinates. It is enough for it to work on bipartite matchings
with a short, specially prepared suffix. There is no need to prepare
the matching transform of a specified matching.

Let $n\equiv m\equiv2\pmod4$ with $m\le n$. Write $k=n+m$,
$N=2k$. On the perfect matchings of $N$ letters use the permutation
action by relabeling. Its Young space is
$$
            \mathcal V_k=\bigoplus_{\lambda\vdash k}[2\lambda].
$$
Let $|\widehat M\rangle$ denote the orthonormal matching columns in
the real gauge fixed in §1. Count edges with both endpoints odd,
numbering letters from zero, and write the result as $q(M)$. The
desired comparison on $\mathcal V_k$ is
$$
 |\widehat M\rangle |b\rangle\longmapsto
 |\widehat M\rangle |b\oplus [q(M)\ge k/4]\rangle .             \tag{1}
$$
Only the action on clean work and its inverse on the image are
needed. Even the restricted promise in §3 suffices.

**Reduction.** At clean error $\epsilon$ choose
$m=O(\min(n,\sqrt{n\log(2n/\epsilon)}))$ as in §4. If (1) costs
$C(N,\xi)$ then the unrestricted $F_n$ costs
$$
 O(\log^2(2n))\,C(N,\xi)+\widetilde O(n),\qquad
         \xi=c\epsilon/\log^2(2n) .                           \tag{2}
$$
The tilde suppresses logarithms of size and inverse error.
Use the next size $2\bmod4$ and undo
[Fourier extension](../growth/fourier-extension.md) for other sizes.
The comparison is still open. The new circuit constructs its
input and uses its answer without a general coupling or a
Fourier call on any large child.

The [collective circuit](threshold-frontier.md) handles the
early point-code bits and quantifies the shape growth at later
bits. The [coherent extension](threshold-coherence.md#6-the-same-relaxation-on-the-one-tableau-matching-module)
permits noncommuting errors in a band around the threshold.

## 1. Coordinates, signs and adjoining an edge

The multiplicity-free decomposition and point induction are
classical. See [Srinivasan, The perfect matching association scheme](https://alco.centre-mersenne.org/articles/10.5802/alco.104/).
We include the argument to fix the signs and normalization used by
the circuit.

Write $D_j=(2j-1)!!$ and $M_0$ for the consecutive pairing.
Its stabilizer $H_j=S_2\wr S_j$ permutes pairs and flips endpoints.
For completeness every even-row diagram $\mu$ of size $2j$ occurs.
Fill it in row-reading order and apply the row symmetrizer followed
by the column antisymmetrizer to $M_0$. This is nonzero by taking
the coefficient of $M_0$. A column permutation can take a matching
within rows to $M_0$ only if its permutations on columns $2i-1,2i$
agree for every $i$ (columns one-based). Those columns have equal
heights, and the total sign is then positive. The identity contributes.
The Young symmetrizer therefore witnesses the occurrence.

On restricting the matching module to $S_{2j-1}$, the mate of the
last letter gives the point induction of the matching module on
$2j-2$ letters. Inductively the result contains every shape with
exactly one odd row once, by ordinary branching. The even-row
modules already exhaust it since every such odd row has a unique
completion to all even rows. This proves the decomposition, starting
with the empty matching. By reciprocity $[\mu]^{H_j}$ is one line.

Choose its positive unit vector $v_\mu$ in domino coordinates.
Indeed the prefix subgroup $H_l$ forces the first $2l$ entries
to have even row lengths for every $l$. Thus the supported paths
are horizontal dominoes and correspond to standard tableaux of half
shape. Two paths differing by the order of successive swappable
dominoes are joined by the permutation exchanging the two label
pairs. Its real symmetric compression to these paths has strictly
positive off-diagonal entry. The unique full exchange in the reduced
four-swap word uses four positive off-diagonal Young entries, since
the dominoes are incomparable. No other domino path is possible on
these four cells. The fixed-vector equations therefore force the
two coefficients to vanish together or have the same sign, since
both diagonal entries are bounded by one. Adjacent exchanges connect
the linear extensions of the half shape. This proves positivity.

In the real orthogonal convention set
$$
 |\widehat{gM_0}\rangle=\bigoplus_\mu
      \sqrt{d_\mu/D_j}\,\rho_\mu(g)v_\mu .                      \tag{3}
$$
Orthogonality follows by summing the column projectors and applying
Schur orthogonality. Equivalently, the matching module is the
right-$H_j$-invariant part of the ordinary Fourier space after
removing a known right factor $v_\mu$. The circuit here operates
in the abstract direct sum (3). It never needs to synthesize that
right factor on an arbitrary shape.

The isometry appending a fixed final consecutive pair acts by
$$
 |\mu,P\rangle\longmapsto
   \sum_{a\ {\rm addable}}\sqrt{\frac{d_{\mu+e_a}}{(2j+1)d_\mu}}\,
               |\mu+2e_a,Paa\rangle .                         \tag{4}
$$
Here $|\mu|=2j$ and $Paa$ appends both labels in row $a$. The
isometry intertwines $S_{2j}$, so these are its only possible
blocks and they are scalar on $P$. In the point induction above
the $2j+1$ choices of mate are equivalent orthogonal fibers.
The projection onto $\mu+e_a$ therefore has trace
$d_{\mu+e_a}/(2j+1)$ on the reference fiber. Only $\mu$ there
can contribute, giving the stated squared coefficient. Apply (4)
to $M_0$ and compare its positive amplitudes in (3) to fix every
sign. The intermediate dimensions in (4) are those after **one** box.

## 2. A crossing orbit at quasilinear cost

Let $M_\pi$ pair $n+i$ to $\pi(i)$ for $0\le i<n$, $\pi\in S_n$.
Start on $2n$ letters in
$$
             \frac1{\sqrt{n!}}\sum_\pi|\widehat M_\pi\rangle .
                                                               \tag{5}
$$
This is a single orbit of $S_n\times S_n$ permuting the two
halves separately. It is precisely level zero for the half-set
consisting of the **last** $n$ letters. The
[radial circuit](../spin/vacuum-radial.md#2-clean-circuit-and-its-scope)
prepares it in $\widetilde O(n)$ gates. Use the all-split-pair
word, the positive binary word transform and the inverse domino
preparation, then supply the left carrier for the sorted half-set.
Omit the right carrier, in accordance with (3). In particular
only two-row shapes occur at this stage, with coefficients
$(-1)^{(n-r)/2}\sqrt{p_{n,r}}$ at shape $(n+r,n-r)$ in the
notation of the radial circuit.

Append $m$ consecutive pairs using (4). This **one-time** preparation
only needs the elementary bound $\widetilde O(n+m^2)$. At each
step there are at most $2m$ cells below row two. The number of
different positive row lengths below row two is $O(\sqrt m)$
by summing distinct lengths. Maintain the shape as a padded list
of constant-row-length intervals. Its addable and removable contents
$X,Y$ follow by neighboring differences. For $x\in X$ the squared
amplitude in (4) equals the ordinary hook-ratio residue
$$
          \prod_{y\in Y}|x-y|\bigg/
                \prod_{x'\in X\setminus\{x\}}|x-x'| .
$$
Compute every mass with $O(m+1)$ pairwise factors. Ordered
interlacing lets one pair each numerator with the denominator
farther from $x$ on the same side, making all ratios at most one.
All masses are at least $1/(2j+1)$ by branching. Fixed-point
multiplication, cumulative binary splitting and synthesized rotations
therefore need only $O(\log(N/\epsilon))$ bits with a sufficiently
large constant. For example absolute ratio error $\delta$ propagates
to $O((m+1)\delta)$ error in the total list in one-norm. Nonempty
prefix probabilities are at least $1/(2j+1)$, and the angle error
is at most a constant times the square root of the conditional
probability error. Choose a sufficiently small inverse polynomial
in $N$ and $1/\epsilon$ for $\delta$, with exact tests for empty
branches. The list computations and reversible binary splitting
cost $\widetilde O(m+1)$ per pair, scanning padded arrays.

Erase the rotation controls against the old shape, append the row
twice and update the intervals by sorted joins, retaining the new
tableau symbols. The old shape is recovered by removing these two
cells. The final interval copy can be cleared against the output
tableau by sorting. This supplies (5) with a fixed suffix without
repeated scans of the long tableau. Subsequent operations have
no two-row promise.

## 3. Using just the comparison

Let $A$ be the odd positions in an $n$-letter half. Now use the
alternating coloring of **all** $N$ letters. In the suffix of $2m$
letters let $B_s$ be the consecutive matching relabeled by swapping
the two middle letters of the first $s$ consecutive quadruples,
$0\le s\le m/2$. Thus $B_s$ has $s$ full odd pairs. It suffices
to implement (1) on the span of
$$
                    |\widehat{M_\pi\sqcup B_s}\rangle
                \qquad(\pi\in S_n,\ 0\le s\le m/2).           \tag{6}
$$
Apply the known permutations $P,Q$ on the first and second halves,
respectively, and the suffix swaps for $s$. The resulting matching
has count
$$
           b+s,\qquad b=|P^{-1}A\cap \pi Q^{-1}A|.
$$
All $P,Q$ used will be disjoint adjacent swaps. They and the suffix
swaps use $\widetilde O(N)$ gates by the Young orthogonal rule, with
the swaps selected coherently. Undo them after (1). The first positive
shift is $k/4-b$ whenever $|b-n/4|\le m/4$. Search the interval
$[0,m/2]$ with a virtual positive at $m/2+1$, keeping the decisions.
Phase by the parity of $k/4$ minus the answer and reverse. This takes
$O(\log(2m))$ comparison calls including adjoints. Outside the stated
range this is still a deterministic sign in the exact circuit.
The input suffix is restored. A signed observable with a constant
gap on (6) also suffices via the
[clean comparison construction](../spin/vacuum-response.md#9-a-different-sufficient-primitive-with-just-one-jump),
at an extra polylogarithmic cost. In that variant compress on the
full matching module and require the comparison observable to
act diagonally on (6) with no leakage in the ideal comparison,
or assume an available reflection about the promised subspace.
Mere matrix elements on (6) need not suffice.

For arbitrary binary masks $I,J$ on the two halves use the
[nine-mask decomposition](../reductions/mask-phase.md#1-moving-an-alternating-mask-by-local-swaps).
Here $|A|$ is odd. For $I$ express the even vector
$I\oplus (|I|\bmod2)A$ in the path-edge basis by prefix sums.
Split the selected edges by parity into two disjoint-swap layers
$P_1,P_2$. Then $I=(|I|\bmod2)A\oplus P_1A\oplus P_2A$.
Likewise for $J$. Up to nine of the preceding signs give
$(-1)^{I\cdot\pi J}$ if the relevant counts stay in range.
Select an unused sign by suppressing its computed phase, then
uncomputing normally.

For each bit of the point labels fix $J$ to its one-set, and Walsh
sandwich the mask $I$ to obtain $\pi J$. These words give the whole
$\pi$ by sorting. All settings are fixed in advance. Prior readout
words need not control any subsequent probe.

## 4. Tail error, the prefix action and clean output

For each fixed $I,J$ and each of the nine settings, $b$ under
uniform $\pi$ is hypergeometric with mean $n/4$. Exposing a uniform
half-set sequentially gives Doob increments at most one by coupling
two choices by a transposition. Consequently
$$
                   \Pr(|b-n/4|>m/4)\le 2e^{-m^2/(16n)}.
$$
If $m=n$ the failure probability is zero. In the ideal computation
of every bit the matching label is retained, uniform in squared
amplitude by (5), and the fresh $I$ is uniform independently.
Even an entangled original input is still untouched. Replacing
one exact parity by the search version therefore costs at most
$2\sqrt{2}\exp(-m^2/(32n))$ in vector norm, regardless of the
dimension of the mask register. This uses orthogonality of the
matchings and of $I$ before the final Walsh transform. Sum over
at most $9\lceil\log_2 n\rceil$ phases. Choose $m$ by rounding
$C_0\sqrt{n\log(2n/\epsilon)}$ up to $2\bmod4$ and capping at
$n$, for a large universal $C_0$. Thus $m^2=\widetilde O(n)$.

With the readout, change the explicit input $g$ to $\pi^{-1}g$
and unread. Check permutation validity and use a total fallback
on invalid reports. In the ideal circuit the resulting map is
$$
     |g\rangle\longmapsto\frac1{\sqrt{n!}}\sum_{\pi\in S_n}
        |\widehat{M_\pi\sqcup B_0}\rangle\,|\pi^{-1}g\rangle . \tag{7}
$$
For unread, begin on the ideal state after the change of $g$.
Its branches just have an additional unit vector depending on
$\pi$. The same read error bound holds if those vectors were
already present before read, since the matching labels remain
orthogonal. Unitarity gives the inverse error on this ideal
image. This proves the error bound for (7) with arbitrary input
and reference. Add synthesis errors by replacing individual
unitaries on the ideal promise. All physical comparison uses,
including reversals, cost $O(\log^2(2n))$ calls. For the finite
search with clipped counts, the exact inverse is used on its own
image, so imperfect read branches do not require correctness of
the physical inverse on arbitrary inputs.

A left translation by $a\in S_n$ reindexes (7) by $\pi=a\pi'$.
It acts just by relabeling the **first** $n$ vertices of the
matching. Reading the prefix of its one standard tableau now gives
a [one-sided regular extractor](../reductions/one-sided.md#1-the-precise-one-sided-condition).
Keep all remaining data as opaque multiplicities. Its
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
gives both standard indices in (2), charging inverse calls only
on ideal images. This avoids compiling a basis change between
the bipartite matching span and the ordinary $S_n$ Fourier basis.

## 5. Scope and converse

With [the general domino construction](threshold-domino.md)
one may alternatively take $m=n$ throughout. The binary searches
are then exact for every matching in (6), without any tail argument.
The short-pad proof above does not require that general sampler.

That construction also supplies $v_\mu$ for every even-row
diagram. Consequently a full Young QFT at size $N$ implements
(1) by adding the right factor, applying the inverse transform,
computing the comparison on the explicit permutation, transforming
back and removing the right factor. The sign is constant on each
right $H_k$ coset, so this removal is on its promised image.
Under that sampler, (1) and the full QFT are equivalent up to
quasilinear overhead and constant sizing factors, even though
the list of irreducibles in (1) has no repeated copies.
The regular-space subspace in this converse is much larger than
the radial double-coset space. Its dimension is $(2k-1)!!$.

With a **parity phase** on the matching module the same proof
dispenses with all suffix pairs and all searches. Use the
bipartite seed (5), conjugate the phase by the two local layers
and make the Walsh queries directly. For variable masks one
may control each selected phase when its circuit is supplied,
or use a controlled swap with a known matching eigenstate.
The threshold reduction avoids assuming this stronger access
to the count.

The [finite model](../../../experiments/threshold_geometry.py) and
[checks](../../../tests/test_threshold_geometry.py) verify the matching
action, the crossing orbit preparation, the domino extension, the
threshold queries and the prefix intertwining relation.
