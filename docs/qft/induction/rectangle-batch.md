# Batched one-row induction, including all masks on tall rectangular windows

15 December 2026. Let $U$ be the horizontal [Pieri stream](batched-induction.md#the-local-rule)
on $n$ letters. The old partition, tableau, and shuffle are unrestricted.
The following proposed bounded-arity circuit uses
$\widetilde O(n^{5/4})$ gates, including precision and cleanup, for **each** map
$$
 |i,0\rangle\longmapsto |i\rangle U|i\rangle,\qquad
 |j,0\rangle\longmapsto |j\rangle U^T|j\rangle .                 \tag{1}
$$
Here $i$ labels the shuffle and old tableau, $j$ the final shape and
tableau, and the old shape and number of stars are external. The
error is clean isometry error $\epsilon$, with logarithms of
$(n+2)/\epsilon$ suppressed. No random-access memory is assumed.

This is a power saving for preparing arbitrary rows and columns.
Keeping $i$ or $j$ matters. The first map alone does **not** intertwine
the [unsigned subset action](../spin/blade-group.md). Even a swap of
unequal bits leaves the old label behind. Section 5 removes all
labels on a restricted family of dimension
$\exp(\Theta(n\log n))$, with arbitrary large shuffle displacement.
Section 6 allows all masks inside certain windows, with exponentially
many shuffles across the word. Section 7 gives the remaining gap.

## 1. Two walks with the same estimate

Divide time into windows of at most $h$ letters. Inside a window
freeze the compact old and emitted shapes at the entrance. At an
active step let $f$ be the current filtered resolvent of the stream,
with poles $x$, zeros $y$ and positive weights
$$
 f(z)=\sum_x\frac{w_x}{z-x},\qquad
 -1/f(z)=-z+c+\sum_y\frac{v_y}{z-y}.
$$
Thus $w=\alpha^2$, $v=\beta^2$. These are partial fractions at
strictly interlacing integer sites after exact cancellations.

* Forward, the old addition (if any) has already happened. An old
  letter of content $p$ chooses $x$ with probability
  $v_p w_x/(x-p)^2$. A star chooses $x$ with probability $w_x$.
* Backward, remove the known emission $q$ first. Choose old $y$
  with probability $w_q v_y/(q-y)^2$, or star with probability $w_q$.
  Undo the old addition only for an old choice.

Use the deterministic detour in either direction when the intermediate
containment test fails. For each fixed starting label and realized
sequence there is just one history. Multiply by the sign of each
old Cauchy entry, using $\operatorname{sgn}(x-p)$ forward and
$\operatorname{sgn}(q-y)$ backward. No paths are summed at a fixed
pair of labels. All fixed letters in the sweep direction are known at
the window entrance.

Write $G=f$ forward and $G=-1/f$ backward. Its spectral masses
$u_x$ are respectively $w_x$ or $v_x$. For a nonstar fixed letter
$z_0$ at an active step, $G(z_0)=0$ and
$$
 d=-G'(z_0)=b+\sum_x u_x/(x-z_0)^2,
 \qquad b=0\ \text{forward},\quad b=1\ \text{backward}.
$$
So site probability is $u_x/(d(x-z_0)^2)$ and the extra reverse
star has probability $1/d$. A fixed forward star is handled separately.

In unreduced row coordinates the roots of $f$ are $\lambda_i-i$
and the poles are $\nu_i+1-i$. Each addition or deletion moves one
root or pole one lattice unit. Between the entrance $G_0$ and $G$
there are at most $2h$ such edits, including both halves of detours.
Their multiplicative factors are ratios of two linear terms with
neighboring roots. We only use the spectral interpretation at the
entrance and at active intermediate pairs. At height $a=8h$,
$$
 |G_0(z_0+ia)|\le e^{1/4}|G(z_0+ia)|\le e^{1/4}a d.          \tag{2}
$$
The first inequality uses $(1+1/a)^{2h}$. The second subtracts
$G(z_0)=0$ term by term, including $-bz$. Consequently
$$
 \sum_{|x-z_0|>a}\frac{u^0_x}{(x-z_0)^2}
 \le -2\operatorname{Im}G_0(z_0+ia)/a\le 2 e^{1/4}d.         \tag{3}
$$
This bound survives a pole or zero appearing at the fixed letter
during the window. Comparing to a frozen derivative at that letter
would require extra hypotheses.

## 2. A small moving set of exceptions

After each step record the contents of its old and emitted boxes,
omitting stars. For each recorded center $s$, mark $s$ if necessary.
Then mark the first $B$ still unmarked integer sites strictly to
its left and the first $B$ to its right, where
$B=64(2+\lceil\log_2(2n+2)\rceil)$. Marks persist to the end
of the window. Process coincident centers with their multiplicities.
The marked set $S$ always has $O(hB)$ sites.

If $x\notin S$, the number of earlier centers in $[x-r,x)$
is at most $r/B$. Their rightward placements could never have
passed the unmarked site $x$. The same argument works on the
right. Summing in dyadic shells gives
$\sum_s1/|x-s|\le 4(2+\lceil\log_2(2n+2)\rceil)/B$ for sites
of interest in $[-n,n]$. Also $|x-s|>B$. The log modulus of
each previous unit edit at $x$ is at most $2/|x-s|$.

Make the special list the union of $S$ and the lattice interval
$[z_0-a,z_0+a]$ for a fixed nonstar letter. Include the reverse
star as special. A fixed forward star needs only $S$. Off this
list the current half-step edit has log modulus at most $1/a$.
Every site outside the list keeps its pole status, and
$$
                  u_x\le e^{1/2}u_x^0.                        \tag{4}
$$
For a nonstar fixed letter use the static proposal $r$ proportional
to $u^0_x/2^{2\lfloor\log_2|x-z_0|\rfloor}$ on $|x-z_0|>a$.
Its normalizing sum is at most $8 e^{1/4}d$ by (3).
For a forward star use $r_x=w_x^0$. Equations (3)–(4) give
$$
                 P(x)\le K r_x\qquad(x\text{ nonspecial}),\quad K=32,   \tag{5}
$$
where $P$ is the true transition law. Use a rejecting dummy if
the proposal is empty. A detour has its whole mass on the special
fixed letter. Crucially, $r$ depends only on the entrance and
the fixed letter. A fresh $W$-site state is never needed in the middle
of a forward simulation.

## 3. Charging actual gates for the moving set

Let $W=O(1+\sqrt n)$ bound the compact entrance description.
The filtered lists are subsets of actual removable and addable
corners, computable from the compact run boundaries. We use
$O(\log((n+2)/\epsilon))$ attempts per step. Section 4 explains
their reversible use. The following operations together cost
$\widetilde O(W+h^2)$ per window.

1. Prepare the static proposals of **all** attempts together.
   Each fixed letter uses logarithmically many distance shells
   split into left and right intervals. Prefix sums of frozen
   masses give their weights. Choose a shell and side, then descend
   a binary coordinate tree within that interval by conditional
   mass ratios. At each level batch all endpoints by sorting and
   joining to the frozen prefix table, reversing the lookup after
   the rotations. The final coordinate determines the chosen
   interval and all branches, so the path scratch erases. Dummy
   and zero intervals are treated by exact support counts.
2. Prefetch a packet of radius $D=10h(2B+1)+2a$ around every
   static proposal coordinate and every fixed letter, including
   the entire near interval for the latter. There are
   $\widetilde O(h^2)$ sites counting copies. For each site $x$
   compute the frozen signed root count $e(x)$ (zeros minus poles
   of $G_0$) and the log potential
   $\sum_{y\ne x} e(y)\log|x-y|$, as well as the initial diagonal
   box count in each shape. Use the
   [batched signed moment calculation](../growth/sparse-tableau.md#3-a-reversible-time-recursion)
   for the potential and sorted joins for counts. In particular
   this works at sites which are initially neither poles nor zeros.
   Within a step update these records for the $\widetilde O(h)$
   special sites, fixed letter and trial coordinates using the
   at most $2h$ edits by another batched potential calculation.
   Coincidences are integer counts. At a pole the exponential of
   this potential is its mass, and at a zero the exponential is
   $d$. Box identity follows from the diagonal count and the
   northwest-to-southeast order on a diagonal. Thus containment
   and detours are exact. Special weights and their sum can be
   prepared or evaluated by scans of the current list.
3. To supply future special sites, keep each marked interval's
   two outward lists of unmarked neighbors from its end packets.
   A newly marked center has a packet from the fixed letter,
   its near interval, or one of this step's static proposals.
   If the center was already marked, no new packet is needed.
   Each additional mark extends a connected component by one,
   reading the next packet record at its boundary. On joining
   components keep their two exterior lists. One may process the
   $O(B)$ marks serially by scans of the $O(hB)$ marked records.
   No list ever advances more than the total number of marks.
   When a center arises in the near interval, shift the fixed
   letter's packet to the chosen center once by a controlled
   permutation. This is covered by the extra $2a$ in $D$.

Here is the gate accounting for those conditional list reads.
Use a public binary time tree. Each center born at time $t$
has two possible lists indexed by its birth slot, even if unused.
At a node of $m$ steps, carry only the next $O(mB)$ records of
each preexisting list. Give the left child its prefix. After it
returns, slice the right prefix by a barrel shift using the actual
left consumption of that list. Lists born inside the node can
be returned in full with their front counters, since there are
only $O(m)$ births, each of length $O(hB)$. In particular the
right child can also see the correct prefixes of left births.
All slicing, padding and counting use $\widetilde O(hm)$ gates
per node, giving $\widetilde O(h^2)$ over the tree. Leaves see
all $O(h)$ possible fronts at once, with $O(B)$ records per
front. Scanning a full array of $h$ length-$h$ lists at every
step would spoil this bound. Save classical reversible scratch,
then undo the entire calculation once from the trial records.

For clarity, the signed moment calculation groups noncoincident
pairs at the coarsest dyadic scale with box indices separated by
at least two. There are constantly many interacting boxes per
box at each scale. The Taylor series of the log about box centers
has displacement ratio at most $1/2$. Logarithmic degree with
guard bits suffices for polynomially many charges and targets,
and distances one contribute zero. Power sums and target
evaluations use sorted segmented scans. This also applies to
the entrance pole weights in step 1.

## 4. Returning the trial registers to zero

At each attempt use two equally weighted coherent branches.
In the static branch prepare $r$ and accept nonspecial $x$
with probability $P(x)/(K r_x)$. In the other branch prepare
the normalized special law and accept with probability $\mu/K$,
where $\mu$ is its total mass. If $\mu=0$ use a rejecting dummy.
The static branch, including its branch bit, can be prepared for
all slots before the simulation. Its prefetch packet is blank
on the special branch. The special preparation and both accept
rotations use the moving records. Prepare all attempts for a step,
then use the first accepted one. Each succeeds with probability
$1/(2K)$ independent of the history. Conditional on the chosen
site the successful slot is a **single** basis record, since its
branch is determined by membership in the special set.

Keep branch, coordinate and accept flag in each attempt. All
other work consists of deterministic functions of the entrance,
fixed word and these records. One can compute the history as
the records are generated, copy the chosen sites, apply their
Cauchy signs, and reverse the classical work without reversing
the generating rotations. Prefetched static packets erase against
the static branch coordinates. A flagged timeout can stop the
ideal walk on that branch with arbitrary padded subsequent work.

Given the copied trajectory, recover the conditional trial state
as in [conditional tape cleanup](../growth/sparse-tableau.md#4-restoring-the-raw-bits).
The first success index is truncated geometric with the same
parameter at every step. Earlier slots are independently conditioned
on failure, the successful slot is prescribed, and later slots are
free copies of the original attempt state. Recompute the index
from the trial flags to erase the index register. For a failure
slot, dilute its known failure probability $1-1/(2K)$ to $1/4$
with a separate coin and make one ordinary Grover iteration,
giving the normalized failure vector with the coin fixed.
Reflect about the zero input of that slot only. Condition on a
success within the allotted attempts when preparing the index.
The omitted squared norm is at most the sum of the step timeout
probabilities. Inverse conditional preparation clears the trials.

In this cleanup all histories are given. Compute their special
lists by the same marking scans and join all requested sites to
the entrance in one batch. Every layer of the individual state
preparations and their inverses now has simultaneous access by
sorted joins, including the trial-coordinate queries. On fixed
histories these are tensor products of individual slot operations
with clean lookup scratch. No simultaneous postselection is used.

Use exact integral support tests. At a pole of $f$, interlacing
gives $w_x\ge (2n+2)^{-2}$ by pairing roots on either side
and telescoping. At a zero $v_y\ge 1$ by
$1/v_y=\sum_x w_x/(x-y)^2\le1$. Thus every positive transition,
positive special total and occupied frozen bin has an
inverse-polynomial lower bound. Only legal masses are exponentiated.
Logarithmic precision with guard bits suffices for the ratios,
square roots, synthesized rotations and per-gate errors by
telescoping, allowing squared tolerances at zero. Arbitrary
bounded extensions on invalid trajectories suffice. The initial
label is retained, so the maximum column error bounds the
isometry error even with references.

Update the compact endpoints by sorted counts of the window sites.
The input and chosen output words determine all boundary data,
which can be recomputed and cleared in the same cost. Summing gives
$\widetilde O(\lceil n/h\rceil(\sqrt n+h^2))$ gates. Set
$h=\lceil n^{1/4}\rceil$. The work for a window can be recycled
and the words and saved compact boundaries fit in the gate bound.

## 5. Removing all labels on large subspaces

There is a stronger use of (1) than projecting out the initial
label of the entire word. Use a **separate** projection after
each window, and do not count the dimension of an irreducible old
carrier against the projection cost.

### The common unitary

Fix the old shape $R$ at the right of a window of length $l\le h$,
and the emitted shape $S$ at its left. Put $k=|S|+l-|R|$.
Take all inputs consisting of

* an old start $A$ such that $S/A$ is horizontal,
* an old standard skew word $R/A$ of length $r\le l$,
* a mask specifying its $r$ positions among $l$.

The output is the emitted word of length $l$ from $S$ to any $T$
with $T/R$ horizontal. These spaces have a common orthogonal map
$U_{R,S}$ even when the columns have **different** $A$ and $r$.
Indeed take full induction of $k$ stars into $R$ and change basis
on the prefix ending at position $|S|$ first. For each old start
and each suffix, the prefix map is the full unitary for $|S|-|A|$
stars and old shape $A$. It is onto the direct sum of all admissible
emitted prefixes. The remaining map leaves each such prefix intact,
and is exactly the window stream. Restricting to a single emitted
prefix of endpoint $S$ proves the assertion. The same cancellation
proves [window equivariance](two-dimensional.md) for $S_l$.
In particular overlapping output supports do not imply a loss
of orthogonality between columns.

Only $R,S$ are controls. At entry form $R$ by adding the old
window boxes to the carried $A$. Erase $A$ by deleting the same
boxes from $R$ in reverse. After changing the old word to its
encoding below, there must be **no leftover copy** of $A$, $r$,
or the mask outside that encoding. After the window $R$ is the
carried old shape. Update $S$ to $T$ from the emitted word,
erasing $S$ by the inverse. The compact updates use sorted row
counts in $\widetilde O(W+h)$ gates. The final old shape erases
against the supplied endpoint. Neither the already emitted prefix
nor the unread suffix needs scanning at a window.

### A list can contain whole irreducibles

Suppose the promised input to each window, at fixed $R,S$, is
in at most $k_0$ disjoint items, with reversible indexing and
decoding costing $C$ per window. An item can be an individual
annotated word. It can also specify just $A$ and a mask if
$R/A$ is a translated straight diagram $\delta$. In this case the
item contains **every** standard tableau of that diagram, including
arbitrary superpositions with other items. The encoding is an item
index and the local old tableau in standard coordinates. The
promise need only hold on the ideal trajectory of the algorithm.
In particular a list depending just on $R$ can be intersected with
the test $S/A$ horizontal without enumerating the surviving entries.

For a translated straight item the masked old subgroup $S_r$
acts on its old words as $[\delta]$ since all content differences
are preserved. In the output it acts by the Young representation
$D$ on the same $r$ slots, conjugating by the mask permutation.
Writing $J$ for the restriction of $U_{R,S}$ to this item, we have
$D(g)J=J\rho_\delta(g)$. Prepare $J|u_0\rangle$ by the forward
labelled sampler, with $u_0$ a prescribed old tableau. Its retained
seed label erases from the item index. Apply
[carrier extraction](../routing/skew-action.md#3-a-signed-grid-for-u_a-with-arbitrary-right-labels)
to $D$. Real Schur orthogonality gives
$$
 E_D J|u\rangle=\frac1{\sqrt{d_\delta}}
        \sum_v|\delta,v,u\rangle J|v\rangle .
$$
Swap the actual old tableau into the exposed $u_0$ register,
erase the known $u_0$ and apply $E_D^\dagger$. This consumes
the input carrier and produces $J|u\rangle$ with only the item
index retained. The $r=0$ case is trivial. The extraction uses a
[local QFT](time-cuts.md) of size $r\le h$ and its inverse
at $\widetilde O(h^2)$ cost under the project's near-quadratic
construction. Variable sizes can truncate its public induction
loop at $r$. A controlled permutation on the $l$ output slots
uses $O(h^2)$ adjacent gates via a fixed adjacent sorting network
and its recorded routing decisions. Each Young gate needs only
the adjacent contents. This requires no scan of the large $S$.

Project the retained index on the uniform vector of $k_0$ slots,
including unused indices. By the common unitary above the projected
map has **common amplitude** $1/\sqrt{k_0}$ on the promised subspace.
For the amplification reflection one must actually recognize the
source subspace. Take the promised list to have a reversible
membership test (valid item, valid tableau, and admissible start)
within $C$, and reflect about that space with zero work. Alternatively
use a clean extension whose valid index test is part of the source
flag. Dilute to $\sin(\pi/(4s+2))\le 1/\sqrt{k_0}$ with one coin
for an integer $s=O(\sqrt{k_0})$. Then $s$ ordinary amplitude
amplification iterations give the restricted isometry exactly in
ideal arithmetic. Reflections and the inverse use the same
invariant $R,S$. Take inverse-polynomial shares of the error per
physical call. At fixed item the sampler is used only on its seed,
and distinct retained items are orthogonal before projection.
One can also compare ideal and physical amplitude amplification via
the clean forward isometry: reflection about the prepared source
image differs by at most twice its operator-norm preparation error,
without any assumption on how the sampler acts off the source.

The whole unlabelled cost is
$$
 \widetilde O\!\left(\left\lceil n/h\right\rceil
             \sqrt{k_0}\,(\sqrt n+h^2+C)\right).               \tag{6}
$$
For $h=\lceil n^{1/4}\rceil$, $C=\widetilde O(\sqrt n)$ this saves
a power over three halves whenever $k_0\le n^{1/2-\eta}$ for fixed
$\eta>0$. The item choices can vary independently across windows.

For example put $a=b^4$ and begin with a prescribed old prefix
of shape $(a^a,a-1,a-2,\ldots,1)$ and no stars. Tile the
$a$-by-$a$ extension to the right of the first $a$ rows by
$b$-by-$b$ squares and add them in row-major tile order. Use
$b^2$ arbitrary old letters inside each successive tile and
$b^2$ stars per window. The lower staircase keeps $\Theta(\sqrt n)$
old corners. With $n=\Theta(b^8)$ and $h=2b^2$, even **one**
prescribed mask per window gives a subspace of dimension
$(d_{(b^b)})^{b^6}=\exp(\Theta(n\log n))$ by the hook formula.
The global shuffle can have $\Theta(n^2)$ inversions. The cost is
$\widetilde O(n^{5/4})$. Allowing two public masks independently
per window also gives $2^{b^6}$ coherent shuffle choices at the same
asymptotic cost. These fixed lists and tiled endpoints have the
stated membership and indexing costs by direct arithmetic and scans.

## 6. All masks on a tall rectangle

A list item can in fact include **every** mask of its population.
Let $R/A$ be a translated straight shape $\delta$ of size $r$,
let $m=l-r$, and fix $A$ but no mask or tableau. On this entire
item the input action is
$D_{\rm in}=\operatorname{Ind}_{S_r\times S_m}^{S_l}
([\delta]\boxtimes 1)$. Its image in the output action $D_{\rm out}$
is given by the same equivariant $J=U_{R,S}|_{\rm item}$.
Pieri gives one copy of each $[\gamma]$ with $\gamma/\delta$
horizontal of size $m$. Let
$$
         p_\gamma=\frac{d_\gamma}{\binom{l}{r}d_\delta}.
$$
**Every** input basis vector $e$ has squared projection
$p_\gamma$ onto that copy. Indeed the compression of the central
projector to a single fixed mask commutes with the stabilizer,
so is scalar by irreducibility. All masks have the same scalar
by transitivity and the trace gives the formula.

Perform extraction for $D_{\rm in}$ on the unknown input.
Condition on its exposed $\gamma$. Separately prepare
$E_{D_{\rm out}}J|e\rangle$ from a fixed seed column and project its
shape onto $\gamma$, by amplitude amplification with known success
$p_\gamma$. With $v_\gamma$ the normalized projected seed in the
standard carrier, the two states have form
$$
 |u\rangle|\Phi^{\rm in}_\gamma\rangle,\qquad
 |v_\gamma\rangle|\Phi^{\rm out}_\gamma\rangle .
$$
Here the $\Phi$ registers include the shape and the entangled
spectator in the extraction formula of §5. Multiplicity one on the
input makes the first spectator independent of $u$. Use the output
copy identified by $J$, which fixes even the relative seed phase.
Swap the two standard carrier registers. The first state is now
**exactly** the normalized shape projection of $E_{D_{\rm in}}|e\rangle$.
Unprepare it by the inverse amplified input-seed circuit controlled
by the shape on the output side. Apply $E_{D_{\rm out}}^\dagger$
to obtain $J|u\rangle$. In this expression $u$ denotes the carrier
coordinate in the selected summand. The procedure is coherent
across all summands. In particular it needs no multiplicity basis
and no classical computation of $v_\gamma$.

The input controlled action also costs $\widetilde O(h^2)$.
Store each old content directly at its mask position, swap unequal
types and apply the adjacent Young gate for two old letters. The
overhead over one window in (6) is $O(1/\sqrt{\min p_\gamma})$
provided the probabilities can be computed at the same per-call
cost. A common iteration count with shape-dependent dilution
avoids any shape-dependent stopping time.

### A uniform estimate, including the small summands

Take $\delta=(w^b)$, $r=wb$, and $m=r$, with $b\ge 2$.
The summands are $\gamma=(m+d,w^{b-1},w-d)$ for $0\le d\le w$.
Write $x^{\overline d}=x(x+1)\cdots(x+d-1)$. Then
$$
 p_d=\binom wd\frac{b^{\overline d}}{(m+1)^{\overline d}}
      \prod_{j=1}^w
       \frac{m+d-j+1}{m+d-j+1+b-\mathbf1_{j>w-d}}
          \ \ge\ (12w)^{-w}.                                  \tag{7}
$$
To see this, remove the first row of $\gamma$, leaving
$\xi=(w^{b-1},w-d)$. The hook formula expresses $d_\gamma$ as
$\binom{l}{m+d}d_\xi$ times the displayed product, by evaluating
the first row hooks. In $d_\xi/d_\delta$ the deleted bottom hooks
contribute $d!$, the remaining bottom row contributes $\binom wd$,
and the changed columns above contribute $b^{\overline d}/d!$.
The factorial ratio is $(r-d)!/r!$, giving (7). For the bound
each rising-factor ratio is at least $b/(m+w)\ge1/(2w)$
and each factor of the product is at least
$(m-w+1)/(m+w+b)\ge1/6$. The formula needs just $O(w)$
logarithmic-precision factors for the stated constant-width case.

For **fixed** $w$ the overhead is constant, so one may remove
every mask label inside the window at $\widetilde O(n^{5/4})$
total cost. Here is a family where the old prefix keeps a large
number of corners. Take $a=b^2$ divisible by $w$. Begin with
$(a^a,a-1,a-2,\ldots,1)$ entirely old, with no stars and arbitrary
tableau, so this prefix passes unchanged. Tile the $a$-by-$a$
extension to the right of its first $a$ rows by $b$-by-$w$
rectangles added in row-major tile order. In every length-$2bw$
window allow all $\binom{2bw}{bw}$ masks and all $d_{(w^b)}$
old tableaux. There are $a^2/(bw)$ independent windows, $n=\Theta(b^4)$
and $h=2bw=\Theta(n^{1/4})$. The untouched staircase retains
$\Theta(\sqrt n)$ corners throughout. These subspaces allow
$\exp(\Theta(n))$ masks and need no extra copy of any input.

## 7. Other consequences and the gap

* If all stars are last, the old tableau is the output prefix.
  Erasing the input is then immediate, even in superposition over
  all old tableaux. A fixed public shuffle with $L$ inversions
  follows at $\widetilde O(n^{5/4}+L)$ by adjacent Young actions
  on the emitted word.
* More generally, on a list of $k$ orthogonal input labels with
  reversible indexing and inverse indexing, change the retained
  label to its list index and project it on the uniform vector.
  The desired restricted isometry has common amplitude $1/\sqrt k$.
  Exact amplitude amplification after dilution to
  $\sin(\pi/(4r+2))\le 1/\sqrt k$ for $r=O(\sqrt k)$ costs
  $\widetilde O(\sqrt k(n^{5/4}+C))$ for indexing cost $C$.
  In particular $k\le n^{1/2-\delta}$ gives a power saving for
  quasilinear indexing and fixed $\delta>0$.
* Take the overlap of the row and column preparations in ordered
  registers $(i,j)$. Removing both signs gives a normalization-one
  block encoding of $(|U_{ji}|^2)_{ji}$. Keeping one sign gives
  $(U_{ji}|U_{ji}|)_{ji}$. Neither overlap equals $U$ in general.
  A direct uniform erasure over the full set of shuffles can
  require exponentially many iterations.

The [small-instance checks](../../../tests/test_pieri_parking.py) exercise
the two laws, changes at cancelled sites, moving exclusions, and
the conditional trial identity. They also check orthogonality across
different old starts and star counts in one window, and both masked
Young generators on a translated $(2,1)$ carrier. They do not
compile the circuit. Independent hook dimensions also verify (7)
through width six and height seven. For the induction of $(2,2)$
and a row of length two, all thirty diagonals of each of the
three shape projectors agree with the seed law.

The mask construction uses the old starting shape, the local
population and a straight old carrier as promises. A general
old skew interval can have multiplicities, and even a straight
shape can give very small projected seed probabilities. A
two-row induction with both old and new rows of length $s$ has
a trivial summand with probability $1/\binom{2s}{s}$. Thus the
projection argument alone gives no power saving for an unrestricted
one-row merge or a full QFT.
