# Adversarial audit of the six-band QFT

15 December 2026. Internal proof review of the
[band grid](band-grid.md), [band routing](band-routing.md),
[exterior transform and interval exchange](../induction/two-dimensional.md),
and [signed window identity](../induction/exterior-lemma.md).

**Implementation follow-up.** The [coherent exterior compiler](../compiler/exterior-compiler.md)
now implements the strict free-mode transform of §2. It uses the
actual coordinate gap once a box pair is selected, avoiding the
interaction Taylor expansion. The new note gives the finite-word
checks, full error budget, counts and simulation limits.

**Verdict.** The six-band recursion closes under the local bounds.
I found no counterexample to the proposed $\widetilde O(n^{5/3})$
gate count. The initial account of the coherent implementation left
several choices unspecified. Some natural implementations fail even
at two modes or two queries. Sections 1–3 give a more explicit
construction, including a different way to encode the same sum of
rectangles. Section 4 bounds actual recursive invocations, independent
of precision. This is an internal derivation with targeted tests. A
complete finite-gate implementation and an independent review of the
assembled argument remain outstanding.

| Attack | Result | Resolution |
|---|---|---|
| Mask the entire operation at an empty run | Leaves the old valley in the middle register | Mask only the mixing and replace the vertex by XOR against its neighbors |
| Reuse sorted records as XOR answers | Can corrupt the table and leave a query unanswered | Separate answer wires and reverse the payload routing before copying |
| Share one term-selection register across particles | Can annihilate the entire second exterior power | Share the read-only data. Give each particle independent signal registers and reflections |
| Keep the original internal matching or masks during a rectangle | Destroys interference between distinct legal inputs | Encode only the live boundary and unconsumed cells, plus the fixed exterior |
| Pay for a smaller transform per band pair | Violates the proposed induction with this cost model | Reseed all participating bands once per class pair |
| Charge a full ambient action at every panel exchange | Introduces an uncontrolled same-size recurrence | Only the two final grid unsorts use whole-word actions |
| Use a hidden size-dependent number of modes or conditional recursion | The worst-case gate count would be unjustified | Public capacities, fixed slots and supported permutations with identity padding |

The first row corrects an ambiguous identity instruction in the
original cell cost discussion. The others test implementation
choices. The original proposal already calls for independent particle
reflections and grouped reseeding. These counterexamples show why
those requirements and the precise cleanup order matter.

## 1. A lookup circuit whose inverse works on failure branches

The access claim in [§4 of the grid primitives](../induction/two-dimensional.md)
needs the following unitary. Let $T$ be a coherently supplied table
with unique active keys. Each of $Q$ requests has an address $a_i$,
activity bit and **arbitrary** answer word $z_i$. Implement
$$
 |T\rangle |a_i,z_i\rangle_{i=1}^Q
 \longmapsto |T\rangle |a_i,z_i\mathbin{\oplus}T[a_i]\rangle_{i=1}^Q
$$
with inactive requests and missing keys returning zero. A legal table
can be in superposition with other tables. The addresses may repeat
and the answers need not start at zero. The latter is essential for a
unitary adjoint inside amplitude amplification.

Use a public bitonic network on the combined records, padded to a
power of two. Keys are ordered by inactivity, address, then type with
the table entry first. Keep all switch bits. **Exclude answer wires
from the sort.** A forward scan puts the table value, or the preceding
scan value for a query at the same active address, in a fresh payload
at each position. A missing table entry starts with zero. Apply the
recorded switches in reverse to the payloads only. XOR from the now
public request positions to the separate answer wires. Invert the
entire computation, including the reverse payload routing. The
computation being inverted never reads the answer wires. Hence no
comparison history, duplicate count or address remains on scratch.

For $S$ padded records of width $b$, comparisons and controlled swaps
take $O(b)$ gates each and the scan uses $O(Sb)$ gates. The total
is $O(Sb\log^2(2S))$ gates including reversal. Each gate can be
X, CNOT or Toffoli. No comparator or access is counted as one
arbitrary-width gate. Basis correctness with no phases proves the
same XOR on entangled inputs. On every fixed table branch it acts
as a tensor product of the independent lookups. This statement
does not require copying a quantum state into independent tables.

**Failing example.** Table $(0\mapsto1,1\mapsto0)$ and two active
queries for zero, with answers initially zero. An attempted in-place
copy using the physical pre-sort answer slots while the records are
still sorted yields table values $(1,1)$ and answers $(1,0)$.
The correct output is $(1,0)$ and $(1,1)$, respectively.
[The gate generator](../../../experiments/audit_lookup.py) retains this
deliberately broken option for the [regression test](../../../tests/test_audit_lookup.py).
With separate answers all 3,584 valid two-row, two-query, one-bit
cases pass, including every scratch bit and a second application
of the lookup. Larger tests include inactive rows, missing keys,
unsorted inputs and repeated queries. This is a literal bounded-arity
circuit for this subroutine.

## 2. A fully specified way to share the interlacing transform

Let $K$ denote a **public cap** on modes, $v\le K$ the occupied
degree after deleting forced wires, and $A$ the real orthogonal
one-particle matrix. Allow the actual node lists and $v$ to be
coherent. At a grid cell the preserved controls are $R,S,h,k$.
In a mixed interval exchange they are the canonical ribbon geometry
and run lengths. In neither case can the table depend on which
free subset was selected. Encode labels by their translated integer
contents and a separate star tag. Validity of a coordinate is a
membership lookup. Missing keys, unused addresses and zero children
have fixed defaults. A vacuous mode list takes the identity.

### Weights and finite data

In the square case $y_1<x_1<\cdots<y_K<x_K$, using the actual
length in this display, let $D\ge1$ bound the span. With the notation
of the grid primitives,
$$
 f=1+\sum_i\frac{\alpha_i^2}{z-x_i},\qquad
 1/f=1-\sum_j\frac{\beta_j^2}{z-y_j}.
$$
The sums of the two sets of squared weights are both
$\sum_i(x_i-y_i)\le D$, by expansion at infinity and disjointness.
Differentiate at the zeros on the respective sides. Integer separation
gives $\beta_j^{-2}=\sum_i\alpha_i^2/(y_j-x_i)^2\le D$ and likewise
$\alpha_i^{-2}\le D$. Each squared weight is in $[D^{-1},D]$.
For the star case the [interlacing bounds](../../../NEW_METHODS.md#135-closing-the-finite-precision-core)
gives $1/D\le\alpha_i\le1$ and $1\le\beta_j\le D$.
All positive mass-tree nodes therefore have an inverse-polynomial
lower bound after normalization.

Use signed charges $+1$ at zeros and $-1$ at poles and exclude self
terms. The log potentials give the log squared weights at poles and
their negatives at zeros. The [integer moment calculation](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses)
applies unchanged for either list length. Its common
dyadic denominators for each moment, polylogarithmically many
far terms per target and final rounding are important. Forming
unrounded long products of distinct large rationals at every query
would require separate accounting. Round the positive weights to a
common dyadic grid **before** mass sums. At a given term, each side
belongs to disjoint dyadic boxes. All weight trees can be built by
grouping occupied coordinate prefixes at each of $O(\log(n+2))$
depths. At most $O(K)$ records per depth suffice. Build and reverse
these data once per exterior transformation from the invariant controls.

### Two preparations with explicit failure labels

This construction replaces the unspecified extensions of partial
coordinate permutations in the original account. Use the dyadic
rectangles and degree-$p_0$ expansion of
[§4](../induction/two-dimensional.md). Pad the **public** list of terms to
$J$, optionally a power of two. Within a term, the row box $B$ and
column box $F$ identify each other by the fixed offset and scale.
Let $a=\|\alpha_B\|$, $b=\|\beta_F\|$. Denote by $d_{txy}$
the expansion coefficient **including** both monomials, so that
the contribution to entry $(x,y)$ is $\alpha_x\beta_y d_{txy}$.
Write $s_{txy}=ab\,d_{txy}$. The rectangle norm argument gives
$|s_{txy}|\le3/2$ for separated pairs and at most one for neighboring
singletons. For the star use one term with all rows, $\beta_*=1$ and
$d_{tx*}=1$. The same norm bound holds. Terms on unused slots are zero.

Take $t_0=2J$ and $\nu=\csc(\pi/(4t_0+2))>2J$. For each particle
independently prepare a uniform term register. The following are
the two **conditional** states for a matched term $t$. The row
preparation $L$ keeps $x$ and the column preparation $R$ keeps $y$.
Use $u_{txy}=J s_{txy}/\nu$.
$$
 \begin{aligned}
 L_t|x\rangle&=\sum_{y\in F}\frac{\beta_y}{b}|t,x,y,0\rangle,\\
 R_t|y\rangle&=\sum_{x\in B}\frac{\alpha_x}{a}|t,x,y\rangle
       \left(u_{txy}|0\rangle+\sqrt{1-u_{txy}^2}|1\rangle\right).
 \end{aligned}
$$
For an unmatched term use two other orthogonal tags, one per side,
retaining the starting coordinate. Both maps are isometries. Each
keeps its source, so there is no implicit many-to-one erasure. Use
the retained source and term to obtain the opposite box by a lookup,
and prepare the opposite coordinate one bit at a time by its positive
weight tree. Compute the signed rotation from the displayed coordinates
and reverse its arithmetic. The input determining the match predicate
is still present. Any stored predicate must either be erased or agree
on the two good branches. The product of the two amplitudes, summed
over terms with factor $1/J$, gives
$$
                  L^\dagger R=\widehat A/\nu .
$$
Here $L,R$ include the uniform term amplitudes and $\widehat A$ is
the Taylor truncation. In particular there is no division by a
possibly tiny norm of a monomial vector. All work beyond the two
coordinates, term and flags is either local or cleared by §1.

### Amplification, error and the tensor product

Starting in $R$, iterate
$(2RR^\dagger-I)(I-2LL^\dagger)$ exactly $t_0$ times and undo $L$.
In this formula each range projector is implemented using the
corresponding preparation, a reflection on the clean **valid**
input sector and the inverse preparation. Include all signal work,
valid-mode membership and the displayed relative signs. The shared
table remains a control. Its lookup scratch is already zero at
the end of each query. This is the two-reflection calculation behind
[robust oblivious amplitude amplification](https://arxiv.org/pdf/1806.01838#page=28).
For a singular value $z$ of $\widehat A$, the success amplitude
is $\sin\theta(z)$ and the failure norm is $|\cos\theta(z)|$, with
$$
 \theta(z)=(2t_0+1)\arcsin(z/\nu),\qquad
 \theta(1)=\pi/2,\qquad |\theta'(z)|\le2
 \quad(3/4\le z\le5/4).
$$
The last bound follows from $\sin u\le u$ and $t_0\ge2$.
At unit singular value both the sign and clean output are correct.

For desired exterior isometry error $0<\xi\le1$ put
$\eta=\xi/(32\max(1,K))$. Take
$\sqrt K\,2^{-p_0-1}\le\eta$. The Frobenius bound on truncation
is then at most $\eta$. Even allowing another $\eta$ of scaled
block error, the singular values differ from one by at most $2\eta$.
The polar isometry differs from $A$ by at most $4\eta$. In each
singular plane the norm to the clean polar output, **including the
orthogonal failure component**, is at most $4\eta$ by the angle bound.
These comparisons are operator norms, so reference systems are allowed.

For clarity one may instead charge all finite arithmetic and
synthesis by a hybrid against the exact truncated walk. On an
occupied prefix the tree angle is $2\arctan\sqrt{m_R/m_L}$. Its
derivative with respect to the log ratio is at most $1/2$. A
relative weight error $\rho$ gives $O(\rho)$ angle error also for
small positive children. Mask exact zero children. The monomials are
dyadic powers of degree $O(p_0)$ with $O(p_0\log(n+2))$ bits,
and $|u|\le3/4$ gives constant slack for its signed rotation.
The needed constant $1/\nu$ can be computed to absolute accuracy
$O(\rho/J)$ by the sine series at a small public argument. The
arctangent and controlled-rotation constructions in the
[synthesis analysis](../compiler/exterior-resources.md#probability-rotations-and-synthesis) give polynomial bit
cost in the logarithms, with relative phases preserved using a
synthesized rotation and its actual circuit inverse. Choose
$\rho$ a sufficiently small multiple of
$\eta/((t_0+1)(1+\lceil\log_2(2n+2)\rceil))$ for stored weights
and the net rotation error per tree level and final flag. At a level
these are multiplexed rotations with the same operator error bound
on every address. Arithmetic and XOR lookup are reversible Boolean
operations. On missing or ill-formed prefixes use fixed defaults
in both the ideal and implemented circuits. This gives $O(\eta)$
total per-particle synthesis error with an arbitrarily small constant
by decreasing $\rho$. The hybrid uses a polynomial number of
logarithmic-precision bits, with no recursion in the precision choice.

Run all $K$ slots, masking those beyond $v$. Each address layer uses
the parallel XOR of §1. Every particle has its **own** term choice,
flags, validity test, and reflection. Conditioned on the same invariant
data the resulting unitary is the tensor product of the individual
walks. Sharing does not require a reflection on the joint success of
the particles. A product hybrid costs at most $K$ times the one-slot
error, with slack in the choice of $\eta$. Antisymmetrize and undo
using the factorial-digit permutation method on the first $v$ slots.
The unitary extending the inverse ranking calculation to repeated
or invalid labels on leakage branches need not give a meaningful
sorted subset there. Run a reversible total Boolean circuit with
deterministic tie-breaking. Compare it only on the ideal distinct
antisymmetric image, and bound leakage by the unitary hybrid.

There are $\widetilde O(K)$ total table records, $K$ requests per
layer, and a polylogarithmic number of layers and walk iterations.
Thus the gate cost remains $\widetilde O(K+1)$ at the **public**
cap. The calculation never uses access proportional to the number
of actually occupied slots on one branch.

**Failure control.** For $X=(0,3)$ and $Y=(1)$ plus star, each
individual term has rank at most one. Using the same random or
superposed term for both particles, with one inverse term preparation,
sums zero degree-two minors. The desired exterior coefficient has
modulus one. [The flagged preparation test](../../../tests/test_audit_exterior.py)
checks that failure and iterates the reflections literally on this
case. It also checks both types of lists, all exterior degrees in
small examples and finite rounding of the weights and scalar.
[The numerical witness](../../../experiments/audit_exterior.py) stores dense
amplitudes for the audit. It does not synthesize those rotations.

## 3. Open rectangles, no hidden copies and no long scans

The main algebraic risk in [§§2–3 of the band grid](band-grid.md)
is the distinction between **changing** a band's index, which acts
on the whole band, and **crossing** it, during which some of its
positions may be matched outside the rectangle.

For an index change retain the current exterior matching long
enough to compute the old ordered subset $U$ and the induced
permutation $\operatorname{rank}_{gU}\,g\,\operatorname{rank}_U^{-1}$.
Gather the growing skew word in increasing band position. Apply the
supported action on that word with fixed-point padding. Both endpoints
are preserved, so padding erases using the same endpoint. Reverse
the rank computation while $U$ is still present. Relabel pending
endpoints by $g$ and place the acted-on word in increasing $gU$ order.
The bijection has its inverse with $g^{-1}$. In particular the
variable gather and scatter use maps determined by the matching,
not comparison decisions depending on the acted-on boxes. These
steps cost a bounded number of full-boundary scans per reseeding.
They never occur at an individual cell of the compressed sweep.

For a crossing leave the exterior assignments in place. Restricting
a character to permutations of the complementary slots gives the
same sign on that shorter list, even when the exterior holes are
interspersed. There is no independent measurement or projection of the
outside assignments. One can enumerate each inside match by its two
run indices. Opposite characters ensure at most one for each pair.
The two endpoint placements, with undistinguished old slots kept
in order, and the two old skew words are bijective with the uncompressed
data at a fixed table. Sorted joins by the index pair recover every
internal matching edge. All run shuffles can be unprepared, with
their signs, using that table before any of its bits changes. The
old counts are computed from margins minus table sums. Clear them,
their rank maps and any sorting history **before the first cell**.

**Invariant at a run corner.** On either incident run let $m$ be
the number of positions after deleting fixed outside holes. With
the new pair about to cross, write $m=a+s+f$ for the old word,
the possible current match, and the future distinct partners. The
signed placement has $m!/a!$ possibilities. First place the $f$
labeled future partners, leaving $a+s$ active slots. Then place the
current match among those slots. Indeed
$$
          \frac{m!}{a!}=\frac{m!}{(a+s)!}\binom{a+s}{s},
          \qquad s\in\{0,1\}.
$$
The permutation taking the canonical old, current, future order to
a placement is the product of these two shuffles. The signs multiply.
The first factor depends on $m-f$ and the future partners, which
are unchanged by the cell. The second factor, on both axes, is
exactly the stars-last shuffle in the open-window formula. This
factorization holds coherently as $s$ varies. After consuming the
cell the same first factor describes a run with $m-f$ old letters.
Induction proves the compressed sweep without expanding a word at
any internal crossing.

**Wire layout.** Number the compact path vertices southwest to
northeast starting at zero. For $r$ row runs, column-major cell
$(i,j)$ with zero-based indices touches only vertices
$r-i+j-1,r-i+j,r-i+j+1$ and table bit $C_{ij}$. The middle vertex
is overwritten, the other two are controls. Even when a run has
zero active length the repeated vertices occupy distinct public
slots. The incoming size controls $h,k$ are recovered from the
outgoing endpoint differences and cleared. A table bit that was
encoded as the star is consumed by the exterior transformation.
The input and output degrees agree after subtracting the number of
forced coordinates. That number and the lists of forced and blocked
ties are functions of the fixed neighbors. Intersect their plateau
lists, isolating the last row of each plateau for the next-row
comparison, and use prefix counts for the cofactor signs. This takes
$\widetilde O(\sqrt n)$ gates regardless of how many ties occur.
An empty run can leave an identical **edge** while the middle
vertex still has to be changed to the correct neighbor. The one-state
transform has coefficient one, but blindly skipping the vertex
replacement would give a malformed path. For example with $R=(1)$,
$S=(2)$ and $h=0$, the middle shape must change from $(1)$ to
$(2)$. On fixed-width canonical encodings use
$\kappa\mapsto\kappa\oplus R\oplus S$ when either length is zero.
This is its own inverse, and both size controls can still be erased.

Entering or leaving the rectangle can use one scan for its two
exterior endpoints, plus at most the harmonic capacity sum in
individual box updates at $\widetilde O(\sqrt n)$ each. The
exterior holes determine the scatter map on exit. Only this
rectangle has a dense count table. Its area is at most $w^{7/6}$
by the orientation rule. Thus the cell cost does not contain a
hidden scan over all pending endpoints or the whole path.

**Skew word preparation.** The conversion bound also needs clean
last-box deletion on long runs. For $m$ remaining boxes and a legal
last content $q$ the probability is
$m^{-1}\prod_{p\ne q}(1+\sigma/(q-p))$. All factors less than
one are $(d-1)/d$ for distinct integers $2\le d\le D$ with $D$
the content span bound. Their product is at least $1/D$ by filling
the missing distances. Hence each positive probability is at least
$1/(mD)$, even when the skew strip has many orders. Along a whole
interval the products telescope to endpoint factors. For the
interval containing the candidate remove that endpoint first.
For example the H interval $[l,u]$ contributes
$(q-l+1)/(q-u)$ off the interval, and $u-l+1$ at its own last
box $q=u$. For V reflect the contents. Thus a common signed
log-potential evaluation on all endpoints, with self terms omitted,
computes all legal weights on the compact list. Endpoint ranks
give the inversion signs. The selected box and the new list recover
the old list by insertion. This permits erasing the old controls
after the rotation without retaining a copy of an earlier word.
Once more the number of iterations is the public length capacity.

**Independent comparison.** The earlier full small reference
[expands after every pair](../../../experiments/band_grid.py). The
[new check](../../../experiments/audit_frontier.py) actually overwrites the
middle vertex and consumes a bit each time. It expands only on exit.
The comparison enumerates all old-word shuffles and ordinary singleton
induction on four open rectangles in both orientations, with exterior
holes, unequal lengths and an all-exterior run. All 257 columns
agree to within $3.34\times10^{-16}$ per amplitude. The largest
Gram entry discrepancy is below $1.8\times10^{-15}$. Both methods
use the same skew weights. This is a check of their composition and
normalization, not independent evidence for the skew weight formula.

The [negative control](../../../tests/test_audit_frontier.py) inputs an
equal superposition of two valleys differing in the first table
bit. Keeping that bit on unused wires changes output probabilities
by approximately $0.4851$ in total variation. Omitting the alternating
shuffle phase gives vector error $\sqrt2$ on a test column. A
basis-only check of success probabilities would miss the former.

## 4. Recursive cost accounting

This part is conditional only on the local costs and call interfaces.
Put $q=7/6$, $p=5/3$, $w=\lfloor b/M\rfloor$, $M\ge4$ fixed,
$b\ge2M$. Then $b/w<3M/2$. Rounding the two panel chunk counts
separately gives at most $2M$ chunks in total. Both grid axes together
have at most $4M$ chunks. Save plus restore costs at most four
invocations of each smaller primitive per chunk, counting adjoints.
A change of index costs at most two per band.

| Parent | Visits per band, including final reset | Calls of each small primitive |
|---|---:|---:|
| Panel exchange | $3\ell+1$ | $\le 2M[4+2\ell(3\ell+1)]=464M$ |
| Full grid | $\ell+1$ | $\le 4M[4+2\ell(\ell+1)]=352M$ |

For the first row each band participates in at most $\ell$
collection, $\ell$ group exchange, and $\ell$ reverse collection
stages. For the second row each band sees the $\ell$ opposing
classes. A change takes place once for the **whole class pair**
even if there are $M^2$ nonrecursive crossings. There are also
two final full-word actions on the grid. Both must be charged.
The constants above count invocations, not gates of a single call.

**Order of induction.** Fix top capacity $N$. Prove the four
bounds for interval widths $b\le N$. At width $b$ prove panel,
gather, and arbitrary permutation action for **all** ambient caps
$b\le n\le 2N$, in that order. Then prove $F(b)$ using actions
already established at that width. A panel uses a window of $w$
actual records from within its own $b$ records even if the active
band is shorter or has a coherent start. Extend the desired
permutation by fixed points on the window. Thus $P_n$ recursion
never increases $n$. Only a full grid can need the larger ambient
cap for a frontier pad, and each smaller $F(w)$ starts at its own
capacity. The argument would be incomplete if each recursive
$P_n$ arbitrarily appended new spectator boxes.

A direct sum over actual sizes uses the same padded public circuits
with identity-supported permutations. There is no loop of length
$w$ around $F(w)$. A variable permutation is **data** for the
controlled action. A parent does not continuously add controls to
the descendants' physical gates. No recursive operation occurs
inside the exterior amplification. At bounded sizes one can use
the original one-box circuit for each possible size in a finite
direct sum, using phase-correct controlled rotations. This avoids
assuming that individually synthesized transforms with arbitrary
relative phases are interchangeable in a coherent size register.

### Exact slack at a sufficient, deliberately loose split

Use $C=464$ and $c=2$. Take the four induction coefficients
$A(\beta^2\delta,\beta\delta,\delta,1)$ in the order panel,
gather, action, full grid. The first three multiply $\sqrt n\,b^q$
and the fourth multiplies $b^p$. All share a single logarithmic
factor. As in [the routing proof, §5](band-routing.md), set
$$
 \gamma=1-2^{-1/6},\qquad \beta=\gamma/8,\qquad
 \delta=(8C\sqrt2)^{-1}.
$$
For either split of width $b\ge4$ the smaller fraction $x$ is
in $[1/4,1/2]$. Convexity bounds $x^q+(1-x)^q$ by the chord
$1-2\gamma x\le1-\gamma/2$. This covers rounding without an
unspecified asymptotic threshold. The gather adds at most $\beta$
and the action adds $2\beta$ in units of their respective budgets.

Let $M=r^6$. The normalized panel child cost is at most
$C(r^{-1}+\delta^{-1}r^{-4})/\beta^2$, using $\sqrt{b/n}\le1$.
For the full grid the corresponding bound is
$1/8+1/(8r)+C/r^4$, even enlarging the two whole actions to $C$.
It suffices that $r\ge4C/\beta^2$ and $r^3\ge1/\delta$ for
panel cost at most $1/2$, and the grid inequality can be checked
at the chosen $r$. Use the rational enclosures
$\gamma\ge109/1000$ and $\sqrt2\le1415/1000$, verified by taking
powers. Rounding the first sufficient lower bound up gives
$9{,}997{,}812$. Choose $r=2^{24}$, so **$M=2^{144}$**. This
is one proof witness. It is neither a necessary split nor a proposed
practical choice.

| Parent | Upper fraction consumed by all children |
|---|---:|
| Panel | 0.1489790028 |
| Gather | 0.959125 |
| Controlled permutation | 0.972750 |
| Full QFT including whole actions | 0.1250000075 |

[The certificate](../../../experiments/audit_recurrence.py) uses rational
comparisons, rounding up only for display. The
[schedule tests](../../../tests/test_audit_recurrence.py) check real stage
visits and rounded splits. Because all four fractions are below
one, the common $A$ can absorb additive costs after choosing $M$.
The very large sufficient constant makes these estimates unsuitable
for predicting a speedup on a particular input size.

**Falsification test for hidden calls.** For a multiple of $M$,
just $M^2 F(b/M)$ would charge $M^{2-p}=2^{48}$ times the
candidate full induction budget. A per-level multiplier of
$\log_2 b$ on $M F(b/M)$ would also exceed that budget eventually,
at $\log_2 b>2^{96}$ for this witness. These are failures of the
specified inductive bounds, not lower bounds on the problem.

### Global precision

Use a single local tolerance
$\tau=(\epsilon/(C_0(2N+2)))^{10}$ at the top level, with
$L=\lceil\log_2(4N/\tau)\rceil$. Each local primitive, such as
§2 with $\xi=\tau$, includes its internal approximation costs
in an additive term bounded using one fixed $L^D$. Each local
invocation counts at least once. No child invocation count is
multiplied by $L^D$. The induction then bounds the number of
primitive errors by $K_0 N^p L^D$ for constants depending on the
chosen fixed split. Put $Z=C_0(2N+2)/\epsilon$. For $C_0\ge2$,
$L\le12\log_2 Z$ and
$$
 \frac{K_0 N^p L^D\tau}{\epsilon}
 \le K_0 C_0^{-p}\,12^D Z^{p-10}(\log_2 Z)^D .
$$
The last function of $Z$ is bounded for $Z\ge2$. Increasing
$C_0$ suffices uniformly. This argument requires local errors
on the entire promised **isometry**, including work and reference
systems. In particular if a physical unitary $V$ approximates
$U$ there, then on the ideal image
$\|V^\dagger U|\psi\rangle-|\psi\rangle\|
=\|(U-V)|\psi\rangle\|$. Telescope with ideal prefixes and
physical suffixes. There is no need for an error guarantee on
an arbitrary extension of a skew representation to malformed
tableau words.

## 5. Reproduction and limits

Run these in the project's configured environment.

    .venv/bin/python experiments/audit_recurrence.py
    .venv/bin/python -m pytest -q tests/test_audit_lookup.py tests/test_audit_exterior.py tests/test_audit_frontier.py tests/test_audit_recurrence.py

In these four original test files only the lookup is
enumerated as a bounded-arity gate list. The exterior and frontier
checks use dense small matrices or explicit paths. The certificate
verifies the induction inequalities assuming the specified local
costs. The [subsequent compiler tests](../../../tests/test_exterior_compiler.py)
exercise the composite exterior kernel with quantum input tables,
finite arithmetic, synthesized rotations and the two reflections.
The full six-band QFT still needs a reversible implementation and
independent review. The manuscript and space claims are unchanged.
