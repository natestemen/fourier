# A larger first-row range and a way to use it on both axes

Keep the [physical peel](merge-peel.md) notation. Write
$L=2+\log(n+2)$. The following bounds include arbitrary
clean error $\epsilon$, suppressed inside polylogarithms.

**Proposed first-row bound.** On permutations whose Fourier
support satisfies
$$
    \gamma=(a,\omega),\qquad
    t=n-a\le c n\frac{\log L}{L},                               \tag{1}
$$
for a sufficiently small absolute $c>0$, the entire isometry
$V=E_a/\sqrt{C_\gamma}$ of the peel costs $\widetilde O(n)$.
Allow superpositions over all such types, both carriers and
**arbitrary tail shapes**. The output gives $a$ by the number
of holes. The remaining matching has internal type $\omega$.
The inverse uses the same cost on the image. In particular
on the occupied permutation of a signed rank-$k-h$ input one
may apply this at $n=k-h$ after sorting both masks, retaining
the masks. For $h\le k/2$ and either marked first row at least
$k-d$, the internal first-row defect is at most $d$ by
containment. Thus $d\le c' k\log L/L$ suffices there.

The proof keeps only a coarse accuracy in the recursive step.
There is an exact multiplicity-one correction **after** the
entire recursion. This removes a dependence of the shape
promise on the desired accuracy.

## 1. Revisiting the local bounds

At a size-$m$ node use the local promises of
[§1](merge-peel.md#1-the-merge-problem) with its width and
height condition weakened to
$$
       (Q+1)(W+Q+1)/m\le 10^{-8}.                              \tag{2}
$$
Only the following estimates require checking.

* In [§2](merge-peel.md#2-a-lower-bound-on-the-surviving-two-row-component)
  the content gap is at least $b-2W-2$, and the final
  ratio bound uses $(Q+1)(W+1)/b$. The bounds $b\ge .99m$
  and $r\le .001m$ are unchanged.
* In [§3](merge-peel.md#3-turning-the-overlap-into-a-small-block)
  $q_i$ restorations multiply the scale relative to
  $l_i^{q_i/2}$ by at most
  $$
   (1+1/(10(Q+1)))^{q_i}
       (1+(W+2Q+1)/l_i)^{q_i/2}=O(1),
  $$
  since $l_i\ge .49m$ at a split above the leaf cutoff.
  The falling products only need $Q^2/\min l_i=O(1)$.
  The same relative margin $\Omega(1/(Q+1))$ below saturation
  is available per step.
* The child width readout in
  [§4](merge-peel.md#4-range-tests-and-polar-normalization)
  uses an additive error bounded by $Q(W+3Q+1)/n_i$
  when comparing the mean count to $d_i h_i/n_i$.
  This remains below $1/10$. The minimal-width tests use
  just the large missing fraction.

## 2. Random splits

Use leaves of size $O(L^4)$ with a sufficiently large constant.
Use $Q=\lceil C L/\log L\rceil$. We give a short version of
the [tree argument](merge-peel.md#5-getting-the-local-promises-on-a-whole-tree)
that avoids estimating either dimension of a random subshape.
Bound both dimensions by its **size**.

As there, the root type is a summand of induction from the
symmetric row and $\omega$, of dimension ratio
$C_\gamma\le \exp(t/(a-\omega_1+1))=O(1)$. Under normalized
trace on the enlarged space the number $u$ of tail letters in
a block of size $m$ is hypergeometric. Except with probability
$O((n+2)^{-10})$ it satisfies
$$
              u\le C_0(m t/n+L).
$$
This follows by a union bound on sampled subsets, since
$\Pr(u\ge v)\le (em t/(n v))^v$. If the block is above
the cutoff or a child of such a block, $u/m$ is at most
$C_0(c\log L/L+O(L^{-3}))$. Its first row is at least $m-u$
so its own defect is at most $u$.

For a given split let $b_i=m_i-u_i$ be the two symmetric
counts. Conditional on them the chance of a child width
$l_i=b_i+j$ is at most $(u_i/b_i)^j$. Indeed for an active
child type $\mu$ sum the dimensions of the possible induced
types $(b_i+j,\rho)$ using $\rho\subseteq\mu$ and
$\sum_{|\rho|=u_i-j} f^\rho\le f^\mu$ over such subshapes
by branching. Divide by $\binom{m_i}{b_i} f^\mu$.
This estimate applies to either child separately. The parent
width is at least $b_1+b_2$ on that total-count summand. Thus
an excess above $Q$ requires one of the child surpluses to
exceed $Q/2$. The parent count commutes with all three type
projectors. One may drop the parent projector for this upper
bound before resolving the separate child counts. The
geometric tails are $O((n+2)^{-10})$ for $C$ sufficiently
large, since $\log(b_i/u_i)\ge (\log L)/2$ eventually.

The three tail dimensions in (2) are therefore bounded by
$W=C_0(m t/n+L)$ except for the stated small probability,
as a claim about their joint **type** law. Choose $C,C_0$
first, then $c$ small enough for (2) and the local fractions.
All bounded small sizes can use the leaf algorithm. A union
bound, the dimension ratio and the random source relabeling
give coarse error below $1/40$ in operator norm as in the
original proof. Budget another $1/40$ for circuit synthesis.
Call the resulting clean block $B$. This gives
$\|(B-V)\Pi\|\le1/20$ for the promise projector $\Pi$.

## 3. Correcting the entire tree with one polar

Use the group $G=S_n\times S_n$ acting independently on
sources and targets. Average the block over $G$ by preparing
two uniform permutations, applying them at input and their
inverses at output, then unpreparing. The real part means
the entrywise real part, implemented by averaging the circuit
and its complex conjugate. Retain only outputs with hole count
$a\ge .9n$ and with **both** marked widths equal to $a$,
using the uniform occupation tests of
[§4](merge-peel.md#4-range-tests-and-polar-normalization).
Write $P$ for this exact output projector and
$$
   A=P\,\Re\bigg(\frac{1}{|G|}
       \sum_{g\in G}D_{\rm out}(g)^\dagger B D_{\rm in}(g)
                      \bigg).
$$
The reference block uses the actual coarse circuit for $B$.
The average and projection can now be synthesized to whatever
accuracy is required. The reference $A$ is real and equivariant.
On a promised $[\gamma]\boxtimes[\gamma]$ the output contains
exactly one such copy, at $a=\gamma_1$ with internal type
$\omega$ by Pieri. Thus $A$ there is a real scalar times $V$,
and the scalar lies in $[19/20,1]$ by the norm estimate.
The promised sectors reduce the singular transformation, even
if $B$ had arbitrary leakage elsewhere. Singular value
transformation at constant threshold gives the desired polar
to error $\epsilon$. Its polylogarithmic overhead occurs
only once. All the permutations, projections and rank tests
use sorted scans or the same uniform occupation circuit.
This proves (1) with $L$ independent of $\epsilon$.

## 4. A carrier display without a large Young transform

Here is a second application. For the [signed replacement](merge-flow.md)
at $p=k$, use the parity twist and assume the two marked types
satisfy
$$
            k-\alpha_1,\ k-\beta_1\le d,\qquad
            d\le c k\log L/L,\qquad L=2+\log(k+2).
$$
We propose cost $\widetilde O(k+(d+1)^2)$ on **every rank**,
including coherent ranks, with no labels supplied. This is
quasilinear up to $d=\widetilde O(\sqrt k)$. Both tail
diagrams can have polynomial Durfee size. For example take
$k=s^4$, $d=s^2$, $\alpha=\beta=(k-d,s^s)$. The internal
shapes $(k-h-d,s^s)$ permit every $0\le h\le k-d-s$,
including linear $h$ and linear $k-h$. The circuit includes
all other compatible internal shapes too.

First construct the [group-key display](../induction/two-dimensional.md#1-choose-both-subgroup-indices-coherently)
for either marked action $D$ on the physical permutation.
Prepare a uniform key $g\in S_k$ and apply $D(g)$.
The usual display would Fourier transform the key, whose
types satisfy our promise by matrix coefficient orthogonality.
Instead use §§1–3 on the key and Fourier transform just its
remaining permutation, of size $t=k-a\le d$. This costs
$\widetilde O(k+(d+1)^2)$ by the
[full-cap hook circuit](../growth/hook-recursion.md).
Write $J_\gamma$ for the isometric embedding from
$[\gamma]$ to the induced space with a size-$t$ mask and
an index of $[\omega]$, using the positive strip of size $a$.
The key transform on each Fourier sector is
$J_\gamma\otimes J_\gamma$ after the ordinary Fourier
transform, with $\gamma=(a,\omega)$ explicit. This follows
from (1) of the [peel](merge-peel.md) by resolving the
internal permutation, with the same positive line on the
two suffixes. Thus on any copy $I$ of $[\gamma]$ in $D$,
an input $I|j\rangle$ gives
$$
     \frac1{\sqrt{f^\gamma}}\sum_i
        |\gamma\rangle J_\gamma|i\rangle J_\gamma|j\rangle
                            I|i\rangle .                       \tag{3}
$$
The displayed carrier is already separated. We only need
one efficiently preparable seed in the same embedding.

Choose the standard tableau $z_\gamma$ with the first $a$
boxes in row one, then a prescribed standard tableau $z$
on $\omega$. In the induced space take the last $t$ positions
as mask and $z$ as tail index, giving a unit vector $u$.
Then
$$
           J_\gamma J_\gamma^\dagger u
             =\pm C_\gamma^{-1/2} J_\gamma|z_\gamma\rangle.   \tag{4}
$$
Indeed $J_\gamma^\dagger$ on this fixed mask intertwines
$S_a\times S_t$. The trivial $S_a$ type leaves exactly the
straight skew shape $\omega$ below the top row. This copy
has the ordinary Young action without any sign change,
as all contents are shifted by the same constant. The
squared scalar is $f^\gamma/(\binom kt f^\omega)$ by trace
and transitivity of the masks. It is bounded below by a
constant. The projector in (4) is just the width-equals-$a$
test on names, since this is the unique type of that width
in the induced space. To implement it append a dummy
$[\omega]$ index, inverse transform on $t$ letters, test
the resulting injection by [free uniform occupation](merge-peel.md#4-range-tests-and-polar-normalization)
and reverse. Thus (4) gives a normalized seed by a
constant-threshold polar. On a coherent mask-size summand
the type is known from $a$ and $\omega$.

Save the last key index in (3), substitute this induced
seed and reverse the display. The physical register now
has the seed $z_\gamma$ on that marked action. Use this
on both axes and undo both resets at the end. The possible
real sign in (4) cancels once per axis because the signed
gate intertwines the marked actions. The transformation
between resets may therefore work entirely with the
standard top-first seeds, independently of all carrier
dimensions.

## 5. A grid with two long runs and a small remainder

We need the ordinary Fourier transform on normalized
signed permutation orbits with the following runs on
each axis, in either direction.

* At most two horizontal runs have unrestricted lengths.
* The other runs have either sign, $O(\sqrt{d+1})$ public
  slots and total padded length $\widetilde O(d+1)$.

At each use the sum of all lengths is at most $2k$.
The output is a pair of signed-strip chains. The two long
runs can occur anywhere in the original lists. We claim
cost $\widetilde O(k+(d+1)^2)$, including orbit conversions.

Move the long runs first, preserving their relative order.
On the permutation side this is literal relabeling. On the
chain side use [adjacent run exchanges](../induction/two-dimensional.md#5-exchanging-two-adjacent-signed-runs)
to restore the original order. Every intermediate diagram
has at most $O(d+1)$ boxes below its first two rows. For
the long horizontal steps this follows by interlacing,
which shifts each old row bound down by at most one.
Other steps add at most the total short length. The same
property holds for every grid vertex by its chain from the
empty diagram. Thus the number of distinct parts is
$O(\sqrt{d+1})$, including after transposition. Strip interval
lists have this same bound. With $D=\lceil\sqrt{d+1}\rceil$,
the mixed exchanges cost $\widetilde O(D)$ each and the
equal-sign exchanges cost $\widetilde O(D(1+u))$ for
short-run capacity $u$ by singleton expansion. There are
no long-long exchanges.

Apply the [signed grid](../induction/two-dimensional.md#2-the-two-bases-and-the-sweep)
with the two long runs first on both axes. The four long-long
cells see at most two rows throughout, so the ordinary
equal-sign rule costs $\widetilde O(k)$ for all four.
In the other cells, of public capacities $H,K$, the cost is
$$
               \widetilde O\big(D(1+\min(H,K))\big).            \tag{5}
$$
Indeed the plateau-list conversion in the
[local cell rule](../induction/two-dimensional.md#3-the-cell-identity-and-its-mirror)
uses only the $O(D)$ distinct parts. In an equal-sign
cell expand the shorter side. Its intermediate paths are
contained in its endpoint, so the same bound holds on
all successive lists. The opposite-sign exterior rule
needs only $O(D)$ modes since free modes require distinct
descents. All vertex sizes and long coordinates have
logarithmic bit lengths. Summing (5), charge each
nonconstant term to a short run, repeated at most $O(D)$
times. Including the $O(D^2)$ cells themselves gives
$\widetilde O((d+1)^2)$. The normalized orbit conversions
and coherent regroupings by sorted scans have the claimed
cost as well. These estimates use public capacities and
a fixed padded grid.

For each top-first seed of §4 choose $z$ by filling complete
rows of length above $D$ then the remaining columns,
as in the signed grid. There are at most $D$ runs of each
kind, with harmonic length caps $\lfloor d/i\rfloor$ within
each list. In the corresponding chain the seed has one
fixed path per run. Include its known comparison sign
with the increasing-content convention, given by the
vertical-run inversion parity. This also works for
the empty seed and zero-length runs.

## 6. Joining the seeds through the occupied permutation

Use the positive realization of
[the signed gate](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs).
An abstract label after both resets is
$(h,\lambda,\alpha,\beta)$, with $n=k-h$, $\lambda\vdash n$
and $\alpha/\lambda,\beta/\lambda$ horizontal. Its two
marked indices are the prescribed seeds. The internal
defect $n-\lambda_1\le d$ by containment, so the same
top-first seed convention is available there. Empty
diagrams have first row zero. We describe both encoders
on these labels.

**Incoming.** On the $\alpha$ side make the pair of
indices in $[\alpha]$ consisting of the marked seed and,
on the other axis, the internal seed of shape $\lambda$
followed by the positive $h$-strip to $\alpha$. Inverse
transform this pair by §5 on $k$ letters. Split the
permutation into occupied and hole assignments in
increasing ambient order. Unprepare the uniform hole
order. The occupied mask together with its permutation
still has a normalized signed orbit for the marked seed
runs. Conditional on the mask **counts** within these
runs, factor the mask into its uniform placements within
each run and the standardized occupied permutation.
The latter has the inherited marked runs with lengths
reduced to their occupied counts. This factorization
follows directly by sorting within each marked run.
For negative runs remove the sign of the stable shuffle
between occupied and hole slots. There is at most one
hole in a negative run since the hole character is
positive. Hence the placements can be unprepared with
no residual hole order or sign.

Apply §5 forward on the occupied permutation with these
inherited marked runs and the internal seed runs.
The internal index returns **exactly** the chosen
$\lambda$ seed. Indeed this is the inverse of the
positive induction with a fixed child index, as in
[the binary factorization](merge-six.md#1-exact-binary-maps).
Equivalently restrict the second parent index to the
occupied and hole subgroups before evaluating the
Fourier matrix coefficient. The hole subgroup is trivial
and the occupied one acts on that seed. Clear the seed,
keeping the other occupied index as a compressed chain.
Do the same on the $\beta$ side with the axes interchanged.
The two remaining occupied indices share shape $\lambda$.
Inverse transform them together by §5, restore the
uniform mask placements with their shuffle signs and
assemble the partial matching. The saved counts are
recoverable from the masks. This implements the input
encoder with positive inductions on both axes, including
relative signs. The order of expansion can equivalently
be implemented directly on the signed orbit tables.

**Outgoing.** Use the same two marked seeds followed on
each axis by the positive ordinary strip of length $k$
to $(k+h,\lambda)$. This is again a §5 inverse transform.
The total recovers $h,\lambda$, so they need no separate
copies at the transform. Convert the ordinary uniform
orbits to physical matchings. There is no restriction on
the resulting hole count.

Retain $\alpha,\beta$ as common display controls throughout.
Run the incoming adjoint followed by the outgoing encoder,
undo §4 and restore parity. This proves the stated bound
on the promised sector. This second construction uses the
ordinary Young transform only at the short sizes in §4.
It still has a quadratic term in the marked defects. For
example it does not give a quasilinear estimate from
$d=k/\log k$ alone, even though the physical peel of §3
applies at this scale.

The [dense reference](../../../experiments/merge_peel_wide.py)
and [tests](../../../tests/test_merge_peel_wide.py) check
the real twirl on perturbed physical blocks, the common
fixed-mask sign in (4), and the occupied-index recovery and
join against the direct partial-matching carrier. They do
not test asymptotic tree errors or compile the full circuit.

## 7. A stronger partial reset with no tail Fourier transform

If a computation can leave the lower carrier in place there
is a useful improvement to §4. With the full range (1), the
following isometry costs $\widetilde O(k)$ on a physical
marked action $D$. In the same copy $I$ as in (3) it gives
$$
       I|j\rangle\ \longmapsto\
          \sum_{N,q} (J_\gamma)_{Nq,j}\,|N\rangle
                               I|z_q\rangle ,                   \tag{6}
$$
up to a common sign per type. Here $N$ is a mask of size
$t=k-a$ and $z_q$ is the ordinary standard tableau with
first $a$ boxes in the top row and lower tableau $q$.
The sum is only a description. On output the first $a$
physical letters are symmetric and the remaining letters
carry the full lower action. Neither $q$ nor the tail shape
is extracted. The sign cancels when reversing the reset
across any equivariant transformation.

Use the same uniform group key and controlled action.
Peel the key, retaining its two masks $M,N$ and the actual
permutation $w$ of the remaining $t$ letters. Expand (3)
for the proof by undoing its final size-$t$ Fourier
transform. Let $\pi_M$ move the final $t$ labels to $M$,
preserving both internal orders. Equation (4) and
equivariance give
$$
      J_\gamma^\dagger|M,l\rangle
          =\pm C_\gamma^{-1/2}\rho_\gamma(\pi_M)|z_l\rangle.
$$
The coefficient of $|M,N,w\rangle$ in the physical
register is consequently
$$
 \frac{\pm1}{\sqrt{\binom kt t!}}
    \sum_{l,q}(J_\gamma)_{Nq,j}\,\rho_\omega(w)_{lq}
                        D(\pi_M) I|z_l\rangle .
$$
The normalization uses $C_\gamma f^\gamma=\binom kt f^\omega$.
Apply $D(\pi_M^{-1})$ and then $D(w^{-1})$ on the last
$t$ letters. The sum on $l$ now gives exactly $I|z_q\rangle$.
Thus $M,w$ have become uniform and independent, and may
be unprepared. Their sizes are recoverable from $N$.
All physical permutations and unpreparations use sorted
scans. If $D$ is a marked action on a matching, work on the
physical permutation or use the equivalent action on its
marked names.

This reduction works on both axes with arbitrary entangled
multiplicities. In particular it gives a physical problem
with one large symmetric marked run and $t$ unrestricted
letters on each side, and the two saved masks are spectators.
The tests also compare (6) with the direct key expansion
for every mask, permutation and carrier in small examples.

## 8. Low holes to a physical tail matching

Here is a use of (6) with **no** quadratic tail term.
Let $n=k-h$, $\lambda=(b,\rho)\vdash n$, $l=|\rho|$,
$\alpha=(a,\eta)\vdash k$, $r=|\eta|$, and similarly
$\beta=(a',\zeta)$ with $r'=|\zeta|$. Take
$$
      h,r,r'\le c k\log L/L                                    \tag{7}
$$
for a sufficiently small absolute $c$, with the same $L$
as §4. Horizontal containment implies $l\le r,r'$ and
$0\le r-l,r'-l\le h$. There is a proposed quasilinear
**incoming decoder** which does the following.

* Save the masks in (6) for $\alpha,\beta$. Keep $h$.
* Output a physical matching on $r$ against $r'$ with
  rank $l$, internal type $\rho$, and marked types $\eta,\zeta$.
  The two carrier indices are precisely the lower indices
  $q$ of (6), in the positive horizontal induction convention.

No shapes need to be read. The output matching determines
$l$, and $b=k-h-l$. This is an incoming encoder by reversal.
The [outgoing encoder](merge-exit.md) uses the same registers
to separate the two large rows. The
[joint transport](merge-joint-transport.md) corrects the remaining
action throughout the range needed at balance.

To begin, perform the two partial resets. Sort the occupied
masks and peel the occupied permutation at size $n$ using
§§1–3. Its first-row defect is $l\le r$. Uniformly order
the $l$ surviving edges, assigning them the same distinct
labels on the two sides. Order the $b$ blanks and $h$
original holes independently and uniformly on each side.
This gives two physical permutations of $k$ slots. On the
first side the image slots are $a$ symmetric and $r$ marked.
The domain has $b$ symmetric slots, $l$ active labels, then
$h$ symmetric holes.

In Fourier coordinates the desired factor on that side,
for each fixed pair of indices $i$ of $\eta$ and $q$ of
$\rho$, is
$$
       Y_b(i,q)=F_k^\dagger
       |\alpha, z_i,\ (z_q\text{ in }\lambda)
                       +\text{ positive }h\text{-strip}\rangle. \tag{8}
$$
The notation $z$ always uses the appropriate top row.
This follows by (6) and the same binary factorization as
in §6. More explicitly, expanding the common ordering of
the $l$ edges in their Fourier matrix splits that matrix
into two matrix coefficients with one shared index $q$
in the normalized maximally entangled state. For the
occupied permutation the resulting masks on either side
are the induction from the internal $\rho$ plus the $b$
blanks. Its fixed index is symmetric on these $b$ labels.
After reordering the labels with blanks first, the
index is $z_q$ up to a common sign by the straight lower
shape in (4). This sign occurs twice. The old $h$ holes
append the usual positive final strip. This proves (8)
even on entangled carrier states.

We give a unitary reducing (8) to its infinite-$b$ limit.
At that limit match all $r$ marks, using all $l$ active
labels and $r-l$ of the $h$ holes. The hole assignment is
uniform conditional on its positions. The remaining
injection is the positive induction from $\rho$ to $\eta$
with $r-l$ holes and fixed internal index $q$. Call this
isometry $Y_\infty(i,q)$. Unprepare the uniform hole
assignments on both sides, join on the shared active
labels and unprepare their common ordering. The result
is the claimed tail matching. It remains to prove the
transport, including its signs.

## 9. Two nested width conditions

Compress the permutations in (8) as partial matchings of
$r$ sources and $l+h$ targets with the $h$ target labels
symmetric. Work first with all labels ordered. For any
rectangle with $R$ sources and $C$ targets use total size
$b+C$ and the positive degree polar $V_{R,C}(b)$.
Write $M$ for a public size at least $8(r+l+h+1)$ and
$s=\sqrt{M/b}$. We use $0\le s\le s_0$ for a sufficiently
small constant $s_0$. A public cap $M$ of order the upper
bound in (7) plus a constant suffices, taking $c$ small
and treating bounded $k$ directly. Denote by $D_j$ the
physical rank-$j$ projector, zero if impossible. Use two
families of unitaries on the same matching space.

* $V_A=V_{r,l+h}(b)$, with $P_A=V_A D_r V_A^\dagger$.
* Fix all assignments of the $h$ hole labels. If $i$
  are assigned, remove those $i$ sources and act on the
  remainder by $V_{r-i,l}(b)$. Take the direct sum $V_B$
  with $P_B=V_B D^{\rm active}_l V_B^\dagger$, where this
  rank counts assignments to active labels only.

For integer $b$, $P_A$ is exactly the projector to total
width $k-r=a$. The other projector is precisely width $b$
for the domain subgroup on the first $b+l$ labels. Indeed
at fixed assignments of the last $h$ labels, the images
of the remaining domain labels range over the remaining
marked sources and $b+l-r+i$ symmetric slots. Choosing
which symmetric slots are left and their hole orders is
a uniform orbit factor. The restricted permutation is
exactly the rectangle defining $V_B$, with its normalized
orbit basis. Thus $P_A,P_B$ commute. They also commute
with the $S_r,S_l,S_h$ actions. The rectangle formula in
§10 is analytic in $s$ at zero, so these identities persist
for real $s$ by the identity theorem. At zero both unitaries
are identity. On the trivial $S_h$ sector the simultaneous
range is multiplicity free under $S_r\times S_l$, with
one copy of $[\eta]\boxtimes[\rho]$ per compatible pair.
At zero this is ordinary Pieri for the $r-l$ unused
sources. At finite integer $b$ it is (8) by the two
width conditions. Multiplicity also follows at all real
parameters by continuity of the rank in each sector.

Put $X_A=V_A^\dagger V_A'$ and $X_B=V_B^\dagger V_B'$,
where prime is $d/ds$. Form
$$
       G= V_A^\dagger V_B X_B V_B^\dagger V_A,\qquad
       K=\sum_j D_j G D_j .                                    \tag{9}
$$
Evolve $W'=KW$, $W(0)=I$, then apply $V_A$. This implements
the desired transport. In fact $Q=V_A^\dagger P_B V_A$
commutes with $D_r$, and $Q'=[G-X_A,Q]$. Since $X_A$ has
zero rank diagonal, sandwiching with $D_r$ gives
$$
            (D_r Q D_r)'=[K,D_r Q D_r].
$$
Here $[K,D_r]=0$. Thus $V_A W$ transports the exact
intersection. All maps are real and equivariant. Only
a sign per pair of types remains.

**Fixing the sign.** On the trivial $S_h$ sector the
overlap $Y_\infty^\dagger Y_b$ at integer $b$ is a
positive scalar on every pair. To see this, take the
reference rank-$r$ assignment using all $l$ active labels
in order followed by the last $m=r-l$ holes. Under the
physical representative the $l$ lower letters pass the
first $h-m=a-b$ holes to the right. In (8) the only terms
contributing to the top row of length $a$ have those
$h-m$ holes in the first row. Each must cross all $l$
lower letters by the off-diagonal Young entry. Indeed
when moving each next hole to just after the current
symmetric prefix, only that moving letter could bring a
top box into this prefix. All these factors are positive,
with a product independent of the lower tableau order.
The remaining holes give exactly the positive strip on
$\eta/\rho$, since all lower contents have shifted by one.
Hence the reference coefficient is a positive multiple
of the reference coefficient of $Y_\infty$. All other
assignments follow by equivariance.

This comparison also fixes continuous transport. The
square of that positive scalar is rational in $b$ and
strictly positive for every real $b$ in the large-$b$
range. In detail the forced prefix probability is a
product of the [first-box probabilities](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
for the $h-m$ upper boxes, with all lower contents
separated. Each squared crossing is $1-1/(x-y)^2$ for
a separated pair. The remaining squared normalization
from (8) is the orbit size times $f^\alpha/k!$.
The reference orbit has size $a!\,b!/b!=a!$ since
all $r$ marks are assigned. By the hook formula
$a! f^\alpha/k!=f^\eta/(r! C_\alpha)$.
All other reference normalizations are positive and
independent of $b$. This proves the assertion. The
squared overlap with the transported isometry equals
this same rational expression, since both compute the
overlap with the intersection projector at infinitely
many integer $b$ and are analytic at $s=0$. Consequently
the real scalar overlap of the transported frame never
vanishes and starts at one. This proves the plus sign.

## 10. A common local expansion for the two derivatives

Fast separate rectangle transforms would not alone justify (9).

**Rectangular specialization.** For $R,C$ as above let
$N=b+C$, $j$ be the occupied rank, $z=N-j$ and $u=b-R+j$.
Use the [degree polar](merge-flow.md#2-orthogonalize-by-degree)
of incidence with each edge added at rank $j$ having factor
$1/\sqrt{u+1}$. The physical orbit size is $(N-R)!\,b!/u!$.
At rank $j$ the selected total width is $z$ and the remaining
shape is the internal type $\nu$. Indeed completion on $z$
letters forces width at least $z$. Dimensions agree at each
exact width by Pieri on both axes, since $z\ge R,C$ here.
The inverse Gram scalar is
$$
 F_j(\nu)^2=
 \frac{(b)_{R-j}(z)_{C-j} C_{(z,\nu)}}
 {\prod_{\gamma\in(\alpha,\beta)}
         \prod_{y\in\gamma/\nu}(z-c_y)},                       \tag{10}
$$
where $\alpha,\beta$ here denote the rectangular marked
types. The squared completion multiplier is the ratio
of $z!$ to the physical orbit size, namely
$(z)_{R-j}/(b)_{R-j}$. Apply the
[mask Gram](merge-fixed.md#2-gram-of-the-mask-intertwiner)
separately on the two axes to obtain (10).

The replacements in the
[triangular proof](merge-determinant.md#2-the-triangular-change-of-basis-has-a-product-formula)
on deleting $m$ boxes from $\nu$ to $\lambda$ are
$$
    (Z^{-\mathsf T})_{\lambda\nu}
     =(-1)^m B(\nu,\lambda)\sqrt{(j)_m/(u)_m},\qquad
    T_{\lambda\nu}
     =\frac{ B(\nu,\lambda)\sqrt{(j)_m(u)_m} }
            { F_{j-m}(\lambda)\prod_{x\in\nu/\lambda}(z+m-c_x)} .
$$
Use the actual marked sizes in the two independent strip
splitting factors defining $B$. The unscaled transposition
lowering block now has factor $\sqrt{ju}$ times $B$ since
a removed edge has $u$ ordinary-ordinary partners. The
energy difference is $\sum_{x\in\nu/\lambda}(z+m-c_x)-\binom m2$.
These are all changes in the triangular recurrence. In
its [derivative](merge-product.md#1-differentiating-the-triangular-factors)
use $s=\sqrt{M/b}$ and diagonal logarithmic derivative
increments $-1/(2(u+1))$ in $b$ for increasing rank.
The common diagonal derivative cancels. The same
Vandermonde sum gives the strict rank-lowering block
$$
 X_{\lambda\nu}
   =(-1)^m\frac{b}{s}(m-1)! B(\nu,\lambda)
      \sqrt{(j)_m(u)_m}\,\frac{F_j(\nu)}{F_{j-m}(\lambda)}
       \prod_{x\in\nu/\lambda}
         \frac1{(z+m-c_x)(z+1-c_x)} .
$$
There is no same-rank skew term since the diagonal rank
blocks of $T$ are diagonal in the internal type.

Thus use [reservoir formulas (3)–(6)](merge-reservoir.md#4-three-lists-of-transpositions)
with scale $M$ in place of their $k$, and $q=(C-j)/M$.
Indeed consecutive ratios of (10) give
$$
  u\frac{F_j(\nu)^2}{F_{j-1}(\nu-x)^2}
    =\frac{(z+1-c_x)^2}{z+1}
       \frac{C_{(z,\nu)}}{C_{(z+1,\nu-x)}}
       \prod_{\gamma}\prod_{y\in\gamma/\nu}
                  (1+1/(z-c_y)).
$$
This is precisely the one-step factorization with $z=b+Mq$.
The bare edge deletion has weight $1/\sqrt M$, and its
$m$th power has entries $m!\sqrt{(j)_m/M^m}B$. Thus
the generator is $M$ times their (6) with **no contraction
extension**, summing lengths $1\le m\le M$.

**The common register.** Use $M$ records with a source slot
(pad past $r$) and two reserve slots each. The unused targets
among the $l+h$ labels have uniform injective storage in the
$2M$ reserve slots. For $A$ use all sources and targets.
For $B$ exclude any source carrying a hole label from the
source list, and exclude the hole labels themselves from
all target and occupied lists. The deletion moves only
active labels for $B$. Both ends of each JM swap have to
be eligible, so source swaps never change excluded slots.
This gives the three required central lists on each block
of fixed hole assignments. Both derivatives use the same
reserve denominator
$$
       (2-q_{\rm all})^{-1/2},\qquad
       q_{\rm all}=(l+h-\text{all occupied sources})/M .
$$
Indeed each deletion has $2M-Mq_{\rm all}$ possible reserve
destinations and a unique predecessor at fixed erased
source. This proves the analogue of the
[reserve identity](merge-reservoir.md#1-physical-slots),
including its adjoint on the symmetric code. Only the
JM and scalar factors for $B$ use $q$ referring just to
the active labels. Compute $q$ as the constant $C/M$ minus
the appropriate averaged source count. No varying list
length has to be read globally.


**Local absolute expansion.** For an averaged operator write
$$
      A_n=M^{-n}\sum_{i_1,\ldots,i_n\in[M]}
         A(i_1,\ldots,i_n).
$$
Its blocks act only on the listed records, with local
block-encoding scale $a_n$. Count repeated indices as
separate slots in this formula. Sums and products of such
expressions have the usual additive and multiplicative
bounds on $\sum_n a_n x^n$ by concatenating lists. A
constant can use an empty list or a dummy record.

For both $X/M$ the scales have a common exponential bound
$$
                     \sum_n a_n x^n\le B_0                      \tag{11}
$$
at some absolute $x>1$, uniformly in $M$ and $0\le s\le s_0$
after reducing $s_0$ to a sufficiently small constant.
Here is a constructive check. Use $x=6/5$. The scale of
$q$ is at most $9x/8$ and that of any normalized star
with a given outer name at most $3x$. Hence the argument
$q_{\rm all}/2$ of the reserve binomial series has scale
strictly below one. Every other denominator is $1+s^2 A$
with scale of $A$ bounded by an absolute constant,
including the shifts by $m/M$. Expand reciprocals, logs
and square roots about one. For the log multiplied by $M$
in the JM formulas, the argument beyond one has a factor
$s^2/M$, canceling this prefactor. The sum of logs in
the exponential in (5) of the reservoir note therefore
has bounded scale, and its exponential does too. Thus
each deletion step there has scale at most an absolute
$B_1$. The total length sum is bounded by
$2\sum_{m\ge1} B_1^m s_0^{3m-3}/m$, proving (11).
Both the original blocks and their adjoints admit the same
bound on all records. Slot eligibility conditions are
local projections. Take each skew difference explicitly.

The positive majorants give a circuit without listing
all the monomials. For a coefficient at list length
$n\le D$, keep tables up to that length for each expression.
Add tables at a sum and convolve at a product. Count one
dummy slot for the constant in $q_{\rm all}$, and likewise
for each constant **inside** the argument of a power
series, so the argument has no degree-zero term. The
reserve bound above includes this slot. Other bounds
have constant slack on decreasing $s_0$. Every power
then costs at least its order in slots, and each deletion
uses at least two. Thus only orders through $D$ are needed.
Take absolute bounds at $s_0$ and implement residual
factors in $s/s_0$ by attenuations. Given a degree, sample
summands and length splits coherently by their positive
table weights, apply the corresponding ordered local
blocks and reverse the choices. The expression has fixed
nesting depth aside from powers and ordered products, and
these consume the indicated slots. Table construction,
selection and local application use $\operatorname{poly}(D,\log M)$
gates including polynomially many precision bits in these
parameters. Equivalently all majorants may be rational
upper bounds at fixed rational $s_0$, with binomial and
exponential coefficients computed by short recurrences.
The table entries are sums of products with polynomial
bit length at these orders. Very small weights can also
be discarded at sufficiently small absolute error.

## 11. Conjugation and connected commutators

It remains to implement (9) without paying separately for
the large conjugations at every simulation step. The
following argument applies to any fixed number of such
short conjugations. In particular it does not require
an oracle for the action of the large transforms on a
small subset.

Use $M$ times the averages of §10 as the unit of
normalization. Two terms of list lengths $n,m\ge1$
have commutator of list length $n+m-1$ at scale at most
$2nm\,a_n b_m$. To see this, sum over the first pair of
equal names between the two lists in lexicographic order.
Disjoint lists commute. For a chosen pair, identify
exactly those two slots and sample the remaining list
freely, testing that the pair really is the first overlap.
Further equalities are allowed. The two normalization
factors give $M^{2-n-m}$, exactly the required power for
the merged list. Use both product orders with opposite
signs. This identity applies to local terms even when
they do not preserve the global code individually.

Expand the two conjugations of $X_B(s)$ in (9) in their
ordered commutator series. For $V'=V X$, conjugation by
$V$ has the action of the right-ordered evolution of
$\operatorname{ad}_X$, obtained by differentiation.
Conjugation by $V^\dagger$ is its inverse, using the
opposite sign and order. For $q_1$ inner brackets and
$q_2$ outer ones let $q=q_1+q_2$, let $n_0$ be the
initial list length and $n_1,\ldots,n_q$ the successive
lengths from inside to outside. Put $T=\sum_i n_i$.
The resulting list has length $T-q$. The scale including
time integration is bounded by
$$
       a_{n_0}\prod_{j=1}^q(n_j a_{n_j})\,
                  \frac{(2s_0 T)^q}{q_1!q_2!}.                 \tag{12}
$$
Use a common majorant in (11). Indeed the inner list
before each bracket has length at most $T$. The time
volumes are $s^{q_i}/q_i!$ on the two ordered simplexes.
For $0<\delta<(\log x)/3$ use
$T^q/q!\le e^{\delta T}\delta^{-q}$ and sum over the
two bracket counts. The sum of (12) weighted by
$e^{\delta T}$ is bounded by
$$
    \bigg(\sum_n a_n e^{2\delta n}\bigg)
    \sum_{q\ge0}
    \bigg(\frac{4s_0}{\delta}
                  \sum_n n a_n e^{2\delta n}\bigg)^q .
$$
Choose $s_0$ small enough for convergence using (11).
The constants there are uniform as $s_0$ decreases.
Thus total length $T>D$ loses $O(M e^{-\delta D})$
in norm. Take $D=O(\log((k+2)/\epsilon))$ with a
sufficiently large constant.

For a constructive implementation group (12) by $T,q_1,q_2$.
The sum over compositions of $T$ is obtained by ordinary
convolution with $a_n$ once and $n a_n$ thereafter.
Sample the composition by the same tables. At a bracket
sample one of the $n_j$ new slots and one of $T$ inner
slots, rejecting excess inner slots. These are exactly
the upper bounds paid in (12). Build the identified
lists and perform all first-overlap tests locally. The
$2^q$ signed orderings cost just $q$ superposed bits
since a nested choice places each new factor on one
end or the other of the current product. Ordered
times are obtained by sorting independent uniform nodes
in each group, retaining the sorting information for
uncomputation. Include $(s/s_0)^q$ in the attenuation.
Thus the entire local block uses polynomial cost in $D$
and the precision bits. The dephasing in (9) is an
average of conjugations by rank phases on a cyclic grid
larger than $M$. Rank is a sum of source occupations,
so outside the local list the phases cancel. Apply this
average on just the listed records. Take the skew part
after all truncations.

For completeness an average over lists of length $d$
is already in the form required by the
[shared partition simulation](../reductions/shared-partition.md).
Condition on the $a$ distinct names as in
[the reservoir argument](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages).
They form a uniform $a$-subset and the ordered list on it
is a uniform onto word. Generate it by the small completion
table there. The conversion of $M/\binom Ma$ to the
normalization with denominator $\binom{M-1}{a-1}$ costs
a factor $a\le D$. Include the list lengths, bracket
counts and scales above in the positive weight table.
This gives a polynomial local budget with arity at most
$D$. Taylor factors in $s$, the ordered times and the
finite sums have derivative bounds at most
$2^{\operatorname{poly}(D,\log M)}$ by their displayed
forms. A binary time mesh with polynomially many bits
and correspondingly small local errors suffices by
norm telescoping and Duhamel. Comparisons distinguishing
active slots use actual record names supplied to these
local circuits. No global membership query is used.

The exact lifted generators preserve the common reserve
code. Their conjugations and rank dephasing do as well.
All truncations were in norm on the whole lifted space.
Apply the shared partition simulation to $K$, and to
$X_A$ for the last transform using the reversed schedule.
The result has cost $\widetilde O(M)$ besides the initial
and final permutations and peeling. This proves the
claimed incoming bound under (7), subject to the shared
partition and physical peel circuit arguments.


The [same tests](../../../tests/test_merge_peel_wide.py)
also compare the rectangular connection to independent
compact QR derivatives. They check the two width projectors
and the sign of (8) directly against Young matrix coefficients,
including $\eta=(2,1)$, and check the dephased transport
identity by centered differences at nonintegral $b$.
The connected expansion and its cost estimate are analytical.
