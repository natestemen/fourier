# One shared partition for a full mean-field evolution

Use the local record model of [the short-time simulation](mean-field.md).
Here we allow time dependence, growing arity and a larger local
interaction budget. Put $\Lambda=\lceil\log_2((n+2)/\epsilon)\rceil+2$
for $0<\epsilon\le1/2$. On $n$ sites take
$$
 H(t)=\sum_{r=1}^R\frac{\gamma}{\binom{n-1}{r-1}}
       \sum_{|e|=r} B_e(t),\qquad 0\le t\le1 .                 \tag{1}
$$
Each $B_e$ is a skew-Hermitian contraction acting on the indicated
records, addressed by their original names. Given the names and
records together, assume its unit-normalized matrix corner can
be implemented with polynomial cost in $\Lambda$ and the number
of precision bits, including time and control arithmetic. Each
record contains $\operatorname{poly}(\Lambda)$ bits. Assume the
arity $R$ and budget $\gamma$ are at most polynomial in $\Lambda$
and that $\gamma$ is a public computable upper bound. The Lipschitz
constants in time are at most $2^{\operatorname{poly}(\Lambda)}$.
Shared read-only controls and inverse circuits are allowed. All
bounds are uniform over their basis values.

**Claim.** The time-ordered evolution from 0 to 1 has a clean
operator-error $\epsilon$ implementation with
$n\operatorname{poly}(\Lambda)$ bounded-arity gates and qubits.
For fixed-arity interactions of size $O(n^{1-r})$ this covers
constant time, even though the total term norm can be linear
in $n$. The normalization in (1) concerns the individual accessible
terms. A bound on the norm of the sum would be insufficient.

Two details are needed for more than a constant recursion depth.

* All the random partitions occurring on a selected branch will
  agree except on a polylogarithmic set of sites. Thus almost
  all children run once, for the whole time interval.
* A raw call will have amplitude close to one. Use [coherent
  repair](sparse-repair.md) on all the children together so that
  the multiplicative gate overhead is $1+O(\Lambda^{-2})$
  per level, with only polynomial error losses.

## 1. Parameters and the node problem

Take $q=\Lambda^{-3}$, $s=\sqrt{1-q^2}$ and take $J$ a power
of two in $[\Lambda^{16}(R+1)^4,2\Lambda^{16}(R+1)^4)$.
Use a tree with exactly $J$ children per internal node. To avoid
an exponential padding factor in $R$, choose the largest $D$
with $J^D\le n/(2R)$ and round $n$ up to a multiple of $J^D$.
For $n<2R$ or $D=0$ use the leaf algorithm directly.
The padded $N$ satisfies
$$
 \frac{\binom{N-1}{r-1}}{\binom{n-1}{r-1}}
 \le (1+(N-n)/(n-r+1))^{r-1}\le e .
$$
Set terms touching extra sites to zero and absorb this ratio
into the normalized blocks by enlarging $\gamma$ by a factor
of three. Leaves have between $2R$ and $2RJ+1$ records when
padding was used.

Split time into a public polynomial number of equal pieces,
rescaling each to $[0,1]$. Let $\eta$ be the resulting budget
per piece, including the padding allowance. We can make
$\eta$ smaller than any fixed inverse polynomial in $J,R,\Lambda$.
At a node of size $d$ use (1) with denominator
$\binom{d-1}{r-1}$ and budget $\eta$, retaining the original
normalized blocks and names. Let $V(t,a)$ be its propagator,
$t\ge a$, with derivative $H(t)V(t,a)$ in $t$. We need a
**raw** unitary whose corner on all data with blank packet work
is close to $s V(t,a)$. The same schedule handles all intervals.
At a leaf the sum of term weights is at most $dR\eta$.
Choose $\eta$ small enough that $e^{dR\eta}\le1/s$ for every
leaf. Select the time-ordered series by order with weights
$(dR\eta)^j/j!$, ordering independent uniform times and sampling
$r$ and an $r$-subset by their ranks. The actual total weight
at each insertion is $\sum_r d\eta/r$ with absent arities
omitted. Attenuate for interval length and any overestimate.
Truncate at polynomial precision as in §5, multiply the weights
by $s$ and pad with a zero block. The leaf cost is polynomial
in $\Lambda$.

## 2. Keeping one free bijection

At an internal node let $b=d/J\ge2R$. Put the names in a
uniform bijection to $d$ numbered slots grouped in packets of
$b$. Write $K_\pi(t)$ for the sum of generators of these packets
and $U_\pi(t,a)$ for their joint propagator. The child rule
gives $\mathbb E K_\pi=H$ by the subset probability calculation
of [the short-time proof](mean-field.md#1-an-averaged-product-with-a-small-differential-error).

At an intermediate stage a term has the form
$$
                V(t,c)\,\mathbb E A .
$$
Here $A$ is a chronological product on $[a,c]$ of child layers
$U_{\pi_i}$ with inserted contractions between them. Initially
$c=a$ and $A=I$. At most $l$ logical names have been marked,
together with their $l$ slots. The marked assignment in each
layer is fixed and may vary with the layer. Every other slot
has the **same uniform free bijection** in all layers. Insertions
depend on the marked information and times alone. In particular
they act on marked records. All conditioning below is on a
selected history of this form.

Pick one assignment $\pi$ agreeing on free slots and using any
fixed bijection of the marks, for example from the latest layer.
Use the exact identity
$$
 \begin{split}
 V(t,c)\mathbb E A
   &=\mathbb E[U_\pi(t,c)A]\\
   &\quad+\int_c^t V(t,u)\,
         \mathbb E[(H(u)-K_\pi(u))U_\pi(u,c) A]\,du .           \tag{2}
 \end{split}
$$
It follows by differentiating $V(t,u)U_\pi(u,c)$. The first
term finishes the branch. For the integral we will restore
the same invariant with $c$ replaced by $u$, revealing only
a few additional marks. In particular we never multiply two
independently repartitioned global layers.

### Marked and excess terms

For either generator the total weight on sets touching the $l$
marks is at most $R l\eta$, by charging one mark first. Use
these terms directly, along with the sign for $-K_\pi$. Reveal
all the names and placements of the selected sites. This takes
at most $R$ more marks. For example in $K_\pi$ choose a marked
name and then $r-1$ other slots uniformly in its block, and
reject unless the first name is the smallest mark in the set.

For unmarked sets of size $r$, let $f_j$ count free slots in
block $j$. The two total weights are
$$
 a_r=\frac{\eta\binom{d-l}{r}}{\binom{d-1}{r-1}},\qquad
 b_r=\frac{\eta\sum_j\binom{f_j}{r}}{\binom{b-1}{r-1}} .
$$
Their absolute difference is at most $2l\eta$ since the total
weights before removing marked sets both equal $d\eta/r$.
Use any excess directly, choosing unmarked names uniformly in
the first case or a uniform collocated set of free slots in
the second. Reveal those positions and names. Zero populations
have zero weight. These direct contributions cost $O(Rl\eta)$
in total weight, and vanish when there are no marks.

### Common unmarked weight

For the common weight $\min(a_r,b_r)$ choose a uniform ordered
tuple of distinct free names and insert its $B_e(u)$ at the
left. On the $H$ side all free assignments are uniform.
On the $K_\pi$ side the tuple occupies a uniformly chosen
ordered list of collocated free slots, with the other entries
uniform. This second law holds because the free bijection is
uniform. Sample such a list independently of the first assignment.
Send the tuple there by at most $r$ slot swaps in **all**
layers, including $U_\pi(u,c)$. Conditional on the original
tuple slots and destinations, this permutation of slots is fixed,
so the new extension is uniform. Mark the occupants and slots
of both lists. The other names remain uniformly placed.

Telescope the change over these swaps. For each swap use the
[one-mark cancellation](mean-field.md#2-cancelling-the-contributions-with-just-one-marked-site)
on the entire product $U_\pi(u,c)A$, with the fixed insertion
$B_e(u)$ outside. Here are the changes to that proof.

* A changed interval $[a',t']$ contributes the integral of
  $U_+(t',v)(K_+(v)-K_-(v))U_-(v,a')$ on it. Intervals
  partition $[a,u]$. Picking the interval proportional to
  length with a dummy outcome for unused time costs at most one.
  The fragments still partition the very same interval.
* With the binomial normalization, terms touching a moved name
  and a second mark cost at most
  $4l'\eta\sum_{r=2}^R(r-1)/(b-1)$ for $l'$ current marks.
  Choose an **unordered** subset of $r-2$ additional slots,
  suppressing duplicates by a canonical description. The two
  one-mark weights for a moved anchor are now
  $\eta\binom{f_\pm}{r-1}/\binom{b-1}{r-1}$. Their difference
  has size at most $\eta l'(r-1)/(b-1)$ by changing one slot
  at a time. Their common weight is at most $\eta$. The
  shared tuple swap telescope uses at most $r-1$ swaps. These
  rules give polynomial dependence on $R$ even when it grows.
* Thus an inner cancellation either finishes the difference at
  weight $O(R^2 l'\eta/b)$ or continues it at weight $O(R^2\eta)$,
  with at most $2R$ new marks and one more interval. At termination
  reveal any additional sites of the inserted generator. The
  surviving product is of the form required for (2), with no
  difference left and no free site in any inserted contraction.

## 3. Summing the histories

Write $j$ for the number of integral choices in (2), and $k_i$
for the number of **continuations** of the inner cancellation
before it terminates at the $i$th integral. Set $k_i=0$ for a
direct term. Put $k=\sum k_i$. The outer ordered integration
has weight at most $1/j!$ by sorting $j$ independent uniform
times and taking the interval-length factor. The inner integrals
already cost at most one each. At any stage the number of marks
is at most $8R(j+k+1)$ by the construction above.

For a fixed list of continuation counts, including both kinds
of terms at count zero, a weight bound is therefore
$$
 \frac{(1+j+k)^j}{j!}
   \left(P(R)(\eta+J\eta^2)\right)^j (P(R)\eta)^k,             \tag{3}
$$
for an absolute polynomial $P$. For example one may take
$P(R)=10^6(R+1)^8$. Indeed each direct part costs $O(Rl\eta)$.
For the common part, take weight at most $Rd\eta$, at most $R$
initial swaps, the $k_i$ continuing factors and one termination
at weight $O(R^2l'\eta/b)$. The factor $d/b=J$ occurs only
once per common part. The displayed polynomial allows padding
the mark list, interval and arity selections as above. No
factorial in $R$ is spent on ordering subsets. In (3) the
exponential inequality $(1+j+k)^j/j!\le e^{1+j+k}$ and the
at most $2^{j+k}$ choices of continuation counts give a
geometric majorant. For $j\ge1$, after summing histories at
total order $h=j+k$, a bound is
$$
             \left(100P(R)(\eta+J\eta^2)\right)^h .
$$
Reduce $\eta$ until the base is at most $q^2/32$, which still
uses polynomially many time pieces. The zeroth term has weight
one. The full weight is less than $1/s$. Truncating at total
order $L=\lceil\Lambda^2\rceil$ costs $2^{-\Omega(\Lambda^2)}$.
For a direct convergence justification, a remaining outer
$V$ has norm one. Unfinished inner differences have norm at
most two, with continuing weight geometric and their initial
factor at most $R^2d\eta$. Thus at any fixed outer depth the
inner expansions converge, and the successive completed outer
remainder goes to zero by (3). The bound on omitted terms then
uses the absolutely convergent expansion.

Choose total order by this geometric majorant, scaled by $s$,
padding with a zero corner. Select a composition by break bits,
then the term types and the prescribed integrations and
assignments. Known weight ratios to the positive bounds are
success amplitudes. In particular the factorial from sorted
times is included **before** final normalization, using (3).
At $k_i=0$ one can use a fixed binary choice with a factor
of two absorbed into $P$. All binomials have polynomial bit
length in $\Lambda$ because their lower indices are at most $R$.
Uniform collocated selections use a scan of the free counts,
then sampling without replacement. Revealing a fresh logical
name at a free slot, or the slot of a new name, is a uniform
choice among the remaining possibilities. Store each decision
until the selection is reversed. The unexposed bijection needs
one uniform permutation at the end. The [short-time wiring](mean-field.md#4-gates-uniform-selection-and-recursion)
therefore costs $d\operatorname{poly}(\Lambda)$ apart from child
calls, including all terms of the selected product.

## 4. One full layer and a sparse list of exceptions

A completed term of order at most $L$ uses $O(L+1)$ fragments,
whose intervals partition $[a,t]$, and at most $8R(L+1)$ marked
slots. The fragments may use different placements of the marks.
Call a block touched if it contains any of the marked slots.
For every untouched block its names and slots are the same
throughout the term. All inserted contractions act outside it.
Commute that block's propagators together. They compose to
**one** child evolution on $[a,t]$, including for nonconstant
generators, since they occur in chronological order.

Route the records once by a reference assignment. Execute one
parallel layer of $J$ raw child calls, with the untouched blocks
active and a dummy on the others. For the dummy use the same
clean amplitude $s$ on the identity by a single flag rotation,
with blank raw work. Use the same child schedule with a local
enable bit. Apply the [sparse repair lemma](sparse-repair.md)
to this layer with $\xi=2^{-\Lambda^2}$. This gives the desired
untouched operations with
$$
    J+O((Jq^2+\Lambda^2)/q)
$$
calls, counting each raw call and inverse. All child parameters
travel with their packet. The fixed control sector used in the
lemma includes the choices of the term, the record names and
the selected placements. These choices are unchanged by the
propagators. Within this sector the child data can be arbitrary
and entangled.

Execute the affected part in chronological order, using the
record names to route each fragment and the inserted contractions.
There are $O(R(L+1)^2)$ affected child calls including padding.
One can gather the touched blocks into a public number of leading
slots for each layer, process those slots and restore the layout.
Each costs a constant number of raw calls by thinning $s$ to
$1/2$ and amplifying once. At corner error $e$ the polar completion
in [§3 of the repair lemma](sparse-repair.md#3-linear-stability-for-imperfect-raw-calls)
bounds its clean error by $O(e/q)$. Any unused slots are bypassed.
Return to the parent layout before undoing the selectors.

Thus the raw unitary of a parent uses at most
$$
     J+O(Jq+\Lambda^2/q+R(L+1)^2)
           = J(1+O(\Lambda^{-3}))                             \tag{4}
$$
raw child calls. Crucially the raw parent only needs to encode
a corner. It does not contain an amplification of that corner
around the whole parent calculation. Products can use common
child workspace. After a call copy the test that its work is
nonzero to a fresh failure bit. Continue only if all earlier
bits are zero. On the successful branch the scratch is reusable.
When unpreparing the selector, preserve these failure bits and
the failed work. The clean matrix corner is exactly the product
of the successive corners. This convention also works for the
jointly repaired layer. All these operations are reversible,
with literal physical inverses. Any copied control data such as
a site's name are independent of the site's evolving record.

## 5. Precision, width and work

Here are details of uniform resource accounting. All polynomial
degrees below are fixed once those in the hypotheses are fixed.

**Time approximation.** After truncation, each term can be
integrated on dyadic grids. In the outer integral take independent
uniforms on the requested interval, sort them and include the
factor $(t-a)^j/j!$. For inner intervals use the fragment duration
as a selection probability and a uniform point on that fragment.
Empty intervals contribute zero. The following coarse bound
suffices to justify a common polynomial bit length.

Fix all discrete choices and regard the integration variables as
uniforms in $[0,1]$. Positions and supports are independent of
time. The ordered times are Lipschitz under the maximum norm.
Every later split is an affine interpolation of two available
endpoints. Products of polynomially many such maps have Lipschitz
constant at most $2^{\operatorname{poly}(\Lambda)}$. The same
bound applies to each integrand in operator norm, including
selection **weights**, by (1), the record hypothesis and
$\|U_\pi(t,a)-U_\pi(t',a')\|\le dR\eta(|t-t'|+|a-a'|)$.
Here one can expose interval choices as a sum with durations
as scalar weights to avoid derivatives of square roots. There
are at most $2^{\operatorname{poly}(\Lambda)}$ discrete histories
of the polynomially many local choices, each specified by a
polynomial number of site names, slots and indices. The final
unexposed bijection can have more values, but it is a uniform
average independent of time and costs no such factor. These
bounds also apply to the time-ordered leaf series. Rounding
uniforms and intermediate endpoints to a sufficiently fine
dyadic grid therefore gives error at most $2^{-\Lambda^2}$ per
node with polynomial bit length. Use one common grid for
recursive endpoints, splitting at a rounded point within each
fragment. Shared endpoints are rounded once. If two times
coincide, retain the specified product order. All controls for
later products depend on the same selected history. Any copy
of those controls can be reversed after use.

**Other errors.** Integer products, ratios and the finite
geometric majorants have polynomial bit length. Use public
upper bounds for $\eta$ and attenuate inactive terms. Allocate
inverse-polynomial shares of $2^{-\Lambda^2}$ over local
rotations and blocks, using squared tolerances near endpoints.
Uniform choices can use reversible interval splitting with
controlled square roots. The error from inaccurate elementary
gates is bounded by a unitary hybrid. All exact local blocks
are contractions even on selector branches of small probability.
For a raw child with corner error $e_b$ the parent error obeys
$$
           e_d\le 2^{-\Omega(\Lambda^2)}
                      +\operatorname{poly}(\Lambda)e_b.         \tag{5}
$$
Indeed the repaired layer satisfies the linear stability bound
of the lemma, and the remaining individual calls use its polar
completion estimate. For each chosen product telescope their
clean errors or their contracted matrix corners, with the
failure convention of §4. A direct sum over controls uses the
maximum error. Preparations and their inverses are outside
this sum. This argument avoids repeated square roots of the
child precision.

At the root amplify the raw corner once after thinning, and
compose the polynomial number of time pieces. Even the bound
$D\le\log_2 n$ loses only
$2^{O(\Lambda\log\Lambda)}$ in (5). Increasing the absolute
precision and cutoff constants if necessary gives error
$\epsilon$, also for the adjoint on the ideal image.

**Size.** Let $w_d$ be the entire footprint of a raw node,
including its parameters, data and all scratch. Its leading
allocation is $Jw_b$. The packet test, sorting and repair
need $O(w_b+J\operatorname{poly}(\Lambda))$ additional scratch
by the [repair wiring](sparse-repair.md#4-nonquery-cost-and-use-in-a-recursion).
Other selected layers reuse the packet spaces on success.
All remaining control logic, permutations of the site data and
the tapes for histories use $d\operatorname{poly}(\Lambda)$
bits. Thus
$$
           w_d\le(J+O(1))w_b+d\operatorname{poly}(\Lambda).
$$
The normalized width $w_d/d$ remains polynomial in $\Lambda$.
The local routing and repair overhead, including packet tests
on the entire child work, is consequently at most
$d\operatorname{poly}(\Lambda)$ gates. Equation (4) gives the
raw gate recurrence
$$
      T_d\le J(1+O(\Lambda^{-3}))T_b+
                                      d\operatorname{poly}(\Lambda).
$$
For nested controls count the concatenated schedule first,
retaining one list of ancestor conditions on each elementary
gate. After expansion compute each conjunction into fresh
scratch, control the gate once and reverse the conjunction.
The list length is polynomial in $\Lambda$, with the bits
unchanged during that gate. This charges a single polynomial
factor for the entire schedule, avoiding a constant multiplier
at each recursive level. The scratch for these exact control
computations is returned on every input and may be external
to the packet. Dividing by $d$ and summing over the levels
proves the claim.

### Scope

This construction supplies a simulation subroutine. To obtain a
Fourier transform from it one still needs a path with the term
normalizations of (1), or a different way to reach a known basis.
An interaction estimate at a single endpoint of a deformation
does not establish such a path.

The [shared history checks](../../../tests/test_shared_partition.py)
test the free and marked contributions after prior insertions,
and the chronological collapse of untouched packets. The
[repair tests](../../../tests/test_sparse_repair.py) include
failure recovery, relative phases, overflow and unitary extension.
The [short evolution tests](../../../tests/test_mean_field.py)
cover the inner cancellation. These check individual identities
and small circuits. The full recursive schedule is analytical.
