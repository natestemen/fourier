# Joint transport for the balanced signed replacement

**Proposed theorem.** For the [signed spectator](merge-flow.md)
at $p=k$, the degree polar on physical partial matchings, or
equivalently the signed replacement on the corresponding
physical permutation space, admits a clean bounded-arity circuit
with gate count
$$
                 k\,\operatorname{polylog}((k+2)/\epsilon).
$$
This includes **all** marked types, ranks, carrier indices and
coherent superpositions. The error is at most $\epsilon$ in
operator norm on clean inputs. There is no supplied Fourier
label or branch flag. The proof uses the proposed
[shared partition theorem](../reductions/shared-partition.md)
and the earlier reductions listed below. This is an analytical
circuit construction. The numerical checks test finite
representations. They do not compile the entire circuit.

The ordinary group on each axis has the sign character.
The parity twist changes both to the symmetric character.
The marked permutations are unrestricted in this problem.
A general four-margin replacement in the unrestricted
$S_n$ Fourier algorithm allows other ordinary types and
multiplicities. This result alone does not give a quasilinear
$S_n$ Fourier transform.

## 1. What changes in the two-letter repair?

The [two-letter example](merge-exit.md#12-the-smallest-failure-of-a-common-correction-angle)
required a rotation depending on the row of the high letter
and a change to the weights of those two rows. A rotation
fixing the exchange alone gave incorrect amplitudes. With
many letters we can specify both changes without multiplying
conditional two-letter repairs in a guessed order.

| Condition on the output | How it is maintained |
|---|---|
| All active exchanges act correctly | Move the whole symmetric group representation with the average of its logarithmic derivatives. |
| The enlarged marked row has minimal width | Transport the zero eigenspace of a sum of positive projectors. Use the derivative in the moving representation. |
| The signs on different types agree | Start at infinite row separation, use real continuous transport and pair the two axes. |
| The cost stays quasilinear | Expand only connected lists of records. The zeroth-order width operator is a sum of individual spin tests. |

The crucial simplification is that the width operator is
allowed to have an extensive norm. Its positive spectrum is
separated from zero, and its large leading term has a local
exponential. Moving the entire subspace lets us keep the
individual diagrams implicit.

## 2. Reductions and parameters

Write $h$ for the input hole count. On the two marked axes
let $r=k-\alpha_1$, $r'=k-\beta_1$ after twisting parity.
Use $L=2+\lceil\log_2(k+2)\rceil$ and
$\Delta=\lceil c k/L^{12}\rceil$ for a sufficiently small
fixed $c>0$. Assume $k$ above a large absolute threshold,
using [polynomial simulation](merge-shift.md) below it.

* For $\max(h,r,r')\ge\Delta$, the
  [reservoir](merge-reservoir.md) and
  [short last interval](merge-cone.md) give the stated cost,
  using an inverse polylogarithmic relative gap. This is
  the part that includes half-width rectangles at all ranks.
* For $h,r,r'<\Delta$, use the two
  [partial resets and incoming decoder](merge-peel-wide.md#8-low-holes-to-a-physical-tail-matching).
  The output retains the two display masks, the integer $h$
  and a physical matching between $r$ and $r'$ letters of
  rank $l$. Its occupied permutation has type $\rho$.
  For the proof, the three original shapes are
  $$
    \lambda=(b,\rho),\quad b=k-h-l,\quad
    \alpha=(k-r,\eta),\quad \beta=(k-r',\zeta),
  $$
  with $\eta/\rho,\zeta/\rho$ horizontal strips of sizes
  $m=r-l$, $m'=r'-l$, both at most $h$. In particular
  $l\le\min(r,r')$. Only the counts are explicit.

From here on work in the second branch. On one side the
input carrier is the ordinary induced embedding $J$ of
$[\eta]$ into a choice of $l$ low positions and an index of
$[\rho]$. The other side has the corresponding embedding
for $\zeta$. The two low indices occur as the two indices
of the **same physical permutation**. No transform of that
permutation is assumed.

The target is the [outgoing array](merge-exit.md#5-an-explicit-remaining-map-on-one-side)
$D$ on each side, with total shape
$$
                  T=(k+h,b,\rho),\qquad B=(k+h,b).
$$
The run $X$ of $a=k-r$ marked letters is symmetric, $P$
is the symmetric run of $k$ ordinary letters, and $Y$
consists of the $r$ active letters. The marked width is
$a$ on $X,Y$. In order $X,P,Y$, the active letters have
$l$ low steps below the two large rows and $m$ high steps
in those rows. In [separated coordinates](merge-exit.md#4-what-survives-when-the-two-tails-grow-independently)
their two subsequences and mask are kept separately.
That construction includes the inverse to physical permutations,
with the signs fixed by the [positive strip convention](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs).

Use a public $M=32(\Delta+1)$ and parameter
$$
                 0\le s\le s_*=M/k,\qquad K=M/s .
$$
The variable large size $K$ falls from infinity to $k$.
Replace $k$ in the large rows and group lengths by $K$
in analytic formulas, keeping $h,r,r',l$ fixed. Then
$M\ge8(h+r+l+1)$ on both sides and $M\le k$ for large
$k$. The gate construction never allocates $K$ records.
Only $M$ records are needed in the new transport. Its
accuracy prior to the final polar can be a small constant.
In particular $M$ and the degree cutoffs below are chosen
independently of $\epsilon$.

## 3. A fixed space for the changing operators

Use the [reverse spin representation](merge-spin-frame.md).
Each occupied slot stores a target name. Each blank slot
stores a high qubit. Add $t=2h+l$ symmetric reference qubits
and pad with empty spectator records to $M$. The high and
reference qubits together have exactly $h$ downs. Slots are
tagged, so the ideal permutation action $R_0$ on $Y$ is a
literal permutation of the active records. The ordinary
low action is the regular action on the ordered occupied
permutation. For the proof work in any fixed low type
$[\rho]$ and leave its opposite index as a spectator.

The high path is read backwards with rows interchanged,
starting at the one-row shape $(t)$. Its computational
basis is the spin basis with magnetic weight $r/2$.
The reverse spin change of basis is independent of $K$.
For adjacent mixed letters the content gap is
$$
                     K+h-J_{\rm high}^{\rm rev}-J_{\rm low}.
$$
The first star sums swaps with later high letters and
the reference qubits. The second sums swaps with earlier
low letters. Thus the true exchange is an ordinary
swap followed by a rotation of angle
$\arcsin(1/(K+h-J_{\rm high}^{\rm rev}-J_{\rm low}))$
with orientation determined by which letter is low.
The [explicit formula](merge-cocycle.md#1-the-exchange-on-two-moving-wires)
defines the full action $R_s$ without measuring a content
or a shape. This incorporates both gaps of the two-letter
example in a common operator.

Let $P_i(s)$ symmetrize $X$ with active letter $i$.
The [first test](merge-spin-frame.md#2-the-first-letter-projector)
vanishes on a low letter. On a high letter it is the
up projector conjugated by a real rotation coupling that
spin to the remaining high and reference spins. Obtain all
other $P_i$ by conjugating with $R_s$. Put
$$
       H_s=\sum_{i=1}^r P_i(s),\qquad
       Q_s=\mathbf 1_{\{0\}}(H_s).
$$
At $s=0$, $H_0$ counts **up qubits on high slots only**.
Its kernel, at the prescribed total weight and reference
symmetry, is the entire induced space of the input. To
initialize it, put down qubits at every high position
and prepare the positive uniform state with $h-m$ downs
on the $t$ reference positions. Call the resulting map
from the induced space $F_0$.

### A uniform gap

For integer $K$ the projectors permute by conjugation under
$R_s$, so $[H_s,R_s(g)]=0$. On active type $\tau$ and
marked type $(a+d,\omega)$, now with $a=K-r$, the
[eigenvalue calculation](merge-exit.md#8-a-larger-range-from-squared-errors-of-single-exchanges)
gives
$$
      \frac{d(a+1)+\binom d2+c_\omega-c_\tau}{a+1},             \tag{1}
$$
where $c$ is total content. Pieri gives $\omega\subseteq\tau$
with difference of size $d$. Thus $d=0$ gives zero and
otherwise the eigenvalue is at least $1-r/(a+1)\ge1/2$.
The latter inequality uses $K+1\ge3r$. It need not hold
on every tiny example.

These identities persist for real $s$ including zero.
Indeed the group law, the commutation relations and
annihilation of $H_s$ by the product of the linear factors
in (1) hold at $s=M/K$ for all sufficiently large integers
$K$. The list of possible $d,\omega,\tau$ is finite and
independent of $K$ if one includes every nested pair of
the indicated sizes. The formulas are analytic near zero
throughout the interval, and the points accumulate at zero.
All nonzero roots stay separated by the same lower bound.
The kernel projection is analytic there as well.

### Multiplicity and phase

On $Q_s$ the marked shape has its minimal first row of
length $a$. Its remaining diagram is precisely the active
type because the $X$ run is symmetric of length $a$.
Adding the $P$ strip to $T$ is multiplicity free. Thus
at integer $K$ each $[\eta]$ with $\eta/\rho$ horizontal
occurs once, as at $s=0$. This multiplicity is constant
by continuity of the trace of $Q_s$ times each active
group isotypic projector. The real outgoing isometry
$D_s$ is the continuous positive-strip frame of the
[one-box continuation](merge-exit.md#why-the-sign-cannot-change).
The same continuation proves $D_s^\mathsf T D_s=I$ and
$R_s(g) D_s=D_s V_\eta(g)$ for the usual action $V_\eta$.
Its orientation is
$$
                       D_0=(-1)^l F_0 J .                       \tag{2}
$$
Indeed the [sorted-component identity and estimate](merge-exit.md#6-repair-for-unequal-tails-by-a-triangular-map)
apply with fixed $r,h,l$ and $K\to\infty$. Their error
tends to zero, and the positive high seed tends to the
[all-down state](merge-spin-frame.md#4-the-exact-seed-and-its-orientation-at-infinite-separation).
The sign in (2) cancels across the two axes, even for
different active types or numbers of high letters.

## 4. A single real unitary for the rotations and amplitudes

Define
$$
 \begin{aligned}
     A_s &= \mathbb E_{g\in S_r} R_s'(g)R_s(g)^\mathsf T,\\
     C_s &= H_s'-[A_s,H_s],\\
     B_s^{\rm ex} &= Q_s C_s H_s^+ - H_s^+ C_s Q_s ,
 \end{aligned}                                                  \tag{3}
$$
with $H_s^+$ the inverse on the positive space and zero on
the kernel. The first and third matrices are real skew.
The group law gives $R_s'(g)=[A_s,R_s(g)]$ by averaging
over a second group element. Differentiating the commutation
relation of $H_s$ with $R_s$ gives $[C_s,R_s(g)]=0$.
Consequently $B_s^{\rm ex}$ commutes with $R_s$ as well.

Differentiating $H_s Q_s=0$ gives
$$
       (I-Q_s)Q_s'Q_s=(I-Q_s) A_s Q_s-H_s^+ C_s Q_s .
$$
The diagonal blocks of $Q_s'$ are zero, so for $G_s=A_s+B_s^{\rm ex}$
we have **both** $R_s'=[G_s,R_s]$ and $Q_s'=[G_s,Q_s]$.
The solution of
$$
                  U_s'=G_s U_s,\quad U_0=I                       \tag{4}
$$
therefore sends $F_0J$ exactly to $(-1)^l D_s$.
In fact it gives a real isometric intertwiner into $Q_s$
on each input type. By multiplicity one the sign is the
only possible freedom. It is continuous and fixed by (2).
This proof also covers $m=0$ or $l=0$ with the empty runs
removed. For $r=0$ the action and tests are empty.

Equation (3) is a description of the exact target. A direct
implementation of the group average or the pseudoinverse
at extensive normalization would not establish the cost.
The circuit below uses a filtered generator in place of
$B_s^{\rm ex}$. Its effect inside the positive space may
be different. Only transport of the kernel and the group
action is required.

## 5. Gate cost of the joint evolution

Here is the normalization argument, including how the three
local constructions fit together. A list of length $d$ and
scale $b$ represents $M b$ times an average of contractions
on $d$ independently drawn records. If a record name occurs
twice it denotes the same data. Individual contractions need
only be accessible as matrix corners with polynomial cost in
the logarithmic size and the precision. This is a stronger
requirement than an operator norm bound on the sum.

**The row controls.** For a specified crossing the logarithm
of its correction has coefficient at degree $n\ge1$ in $s$
of scale at most $C^n/M$ on the pair plus $n-1$ draws.
Indeed the reciprocal uses the shift from the two bounded
averaged stars, and the arcsine series has an explicit
coefficient table. For the first-letter projector the
[analytic spin formula](merge-spin-frame.md#3-a-local-analytic-extension)
has degree-$n$ coefficient of scale $C^n$ on one anchor
plus $n$ draws. Constant terms have dummy draws as needed.

**Averaging the permutation derivative.** The
[local cocycle expansion](merge-cocycle.md) sorts each
permutation only in the proof. Name the wires by their
final positions. After moving literal swaps out of the
product, each correction is on the two crossing wires
and their two stars. A derivative insertion is conjugated
by later corrections. Expand these conjugations into
nested commutators. Disjoint lists commute, so each new
list must touch an earlier one. Identifying one common
name costs $1/M$ in the average, canceling one extensive
factor. The events, their order, and which side of an
event every selected star letter lies on are all determined
by the final names and a **single shared relative order**
on the sampled names. That order is easy to sample
coherently. The fixed shifts giving $P_i$ from $P_1$
obey the same counting argument with a distinguished
anchor. No random global permutation is queried in the
local formula.

More precisely, for $D=\lceil C_D L\rceil$, use the
degree cutoffs of [the finite remainder estimate](merge-cocycle.md#4-stop-at-the-first-excessive-order).
The coefficients of $s^{n-1}$ in $A_s,H_s'$ and of
$s^n$ in $H_s-H_0$ use lists of length $n+1$ of scale
at most $(C(n+1))^{3n}$ for $1\le n\le D$. The sum
of the three truncation errors is at most
$$
                   M^2(C(D+1))^{3(D+1)}s_*^D .                 \tag{5}
$$
This is a finite-order estimate, obtained by stopping
at the first event that exceeds the degree budget and
keeping the remaining conjugations unitary. It does not
sum factorial majorants out to infinite order. With
$s_*=O(L^{-12})$ the error is smaller than any required
fixed inverse power of $k$ for large $k$. The aggregate
list scales of the two derivatives are $O(L^3)$ and that
of $H_s-H_0$ is $O(L^{-9})$, by summing the geometric
majorant with ratio $(C(D+1))^3 s_*$.

**Moving the kernel.** For $\mathcal T=C_T L$ replace
$B_s^{\rm ex}$ by
$$
  \frac{i}{2}\int_0^{\mathcal T}
   \operatorname{erfc}\!\left(\frac{t}{\sqrt{2\mathcal T}}\right)
   \left(e^{itH_s}C_s e^{-itH_s}-e^{-itH_s}C_s e^{itH_s}\right)dt .
                                                                    \tag{6}
$$
This is real skew and still commutes with $R_s$. On a
kernel-to-positive matrix element at energy $x$, the
infinite-time integral with the same filter gives
$-(1-\exp(-\mathcal T x^2/2))/x$ times the entry of $C_s$.
The [filtered transport bound](merge-dressing.md#2-the-generator-and-its-signs)
therefore gives inverse polynomial error in kernel transport,
using (1). Only the gap from zero matters. On a kernel
input this is one-sided functional calculus, so the estimate
is independent of the dimension. On every type the projected
reference evolution has positive overlap with (4) since it
is a real intertwiner, varies continuously and never vanishes.

To implement (6) use the three polynomials above, including
both terms of $C_s$ from (3). Take out $H_0$ exactly by
on-site rotations. For $P=D+1$ and aggregate list scale
$b_V$ of $H_s-H_0$ we have
$$
             2P^2\mathcal T b_V=O(L^{-6})\le1/4 .
$$
This verifies the [local filter hypothesis](merge-dressing.md#3-a-sufficient-local-hypothesis).
The ordered commutator series after $q$ insertions has
length at most $(q+2)P$. Its scale is at most a
polylogarithmic factor times $(q+1)4^{-q}$ by (8) of
[the filter construction](merge-dressing.md#4-filter-synthesis-on-a-short-list-of-sites).
Keep $q=O(L)$ orders. The time simplex cancels the
factorial growth from choosing the intersecting slots.
Power-series choices, overlaps, multiplication order
and time nodes use polynomial-size local tables.
Conditioning the list on its number of distinct names
costs at most the list length in normalization, as in
[the sampling lemma](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages).
The resulting skew generator has polylogarithmic local
arity and budget and is simulable by
[one shared partition](../reductions/shared-partition.md)
on $M$ records. The time interval can be rescaled to
$[0,1]$ by multiplying the generator by $s_*$. These
bounds give $\widetilde O(k)$ gates including coherent
selection and the controls. In particular there is no
call to a size-$k$ simulation *inside* a local block.

## 6. The two physical axes, precision and cleanup

It is important that there are two distinct accuracies
in this argument. The *reference* circuit before projection
uses the exact finite polynomials and nested integrals
with the above order cutoffs. It needs only constant
accuracy relative to the desired transport on the kernel.
The actual implementation of that reference and of the
subsequent projection, average and polar uses the requested
precision, with polylogarithmic overhead.

Here is why the reference has the exact sector properties
needed for this distinction.

1. The full expressions for $R_s$, $P_i(s)$ and their
   derivatives preserve the number of occupied slots and
   the set of occupied target names. Between two fixed
   occupancy masks their matrix elements are sums of
   permutations of the $l$ occupied letters with operators
   on the high and reference spins. They do not depend
   on the values of those distinct names. Hence they
   preserve $\rho$ and act on only the chosen index of
   the low permutation. They preserve reference symmetry
   and total spin weight.
2. All these properties are linear matrix identities on
   fixed subspaces independent of $s$. They hold for each
   **complete Taylor coefficient**, and so for the exact
   polynomials in (5). They are also preserved by products,
   the on-site rotations generated by $H_0$, the complete
   commutators and the definite integrals in (6) at finite
   order. Use real skew parts of the resulting generators.
   Individual sampled terms need not preserve the code.
   Roundoff in evaluating local blocks is charged to the
   final synthesis accuracy, not to these identities.
3. Thus after the first transport one can pack its high
   spins in active order, recording their mask by the
   matching itself. Sort the matching into inverse storage
   and initialize and run the second transport. It acts
   on the opposite low index, preserves the set of occupied
   names on the first axis and leaves the packed spin data
   there unchanged. Equivalently the two reference maps act
   on separate factors at fixed $\rho$. Reversibly split
   the final matching into its two masks and the permutation
   in increasing orders. Use the reverse spin changes to
   get the two high paths, including the two $X,P$ prefix
   shapes. All the sizes needed in these conversions are
   available from the display masks, $h$ and $l$. No low
   tableau has been read.

Apply [the physical unsorting circuit](merge-exit.md#4-what-survives-when-the-two-tails-grow-independently).
It uses the high indices of $B$ and the permutation of
type $\rho$ to form the common $T$ carrier. This consumes
$h$ in the label $B$, and $l$ can be cleared against the
two masks before those masks are uncomputed by reading
the separated steps. Thus even the finite reference is
exactly in the correct total type and is symmetric on
$X,P$ separately. In particular different $(h,l,\rho)$
have orthogonal images.

Now use the [output projection and average](merge-exit.md#7-removing-the-entire-remaining-error-at-once).
Project to minimal marked width on both sides, and
take the average of the whole block over the two independent
active permutation groups, permuting the matching input and
undoing the actions at the output. These are cheap physical
operations. At fixed display masks, $h,l,\rho$ and active
types $\eta,\zeta$, the resulting reference is a **real
scalar** times the desired paired isometry by multiplicity
one. By (2), (5), (6) and the filtered transport estimate,
the scalar is positive and can be kept in $[3/4,1]$.
Indeed choose the per-axis reference errors below $1/16$
after projection. Averaging is contractive and the two
initial signs multiply to one. The error bounds are uniform
over types. No operator estimate is inferred just from
a typical basis input.

Use a count test for $0\le m,m'\le h$ on the tail data,
rejecting impossible sizes. For these legal counts every
input type of the tail matching is compatible, since
$a\ge b\ge \eta_1$ and likewise on the other side.
The reference is zero on rejected inputs. A constant-gap
singular value transformation therefore gives the desired
orientation to clean error $\epsilon$ with polylogarithmic
overhead. Approximate the reference blocks to the smaller
error needed by the unitary hybrid over this transformation.
Use the incoming decoder, this output circuit and the
inverse partial resets in that order. All size tests and
the newly initialized spin registers are consumed or
uncomputed on success.

Finally the [coherent first-row tests](merge-exit.md#10-one-circuit-across-the-ranges)
separate the two branches of §2 using only the initial
matching. The direct hole count and marked first-row
thresholds commute. Sum the two input-restricted blocks
at scale two and take the constant-threshold polar.
Their ideal images are orthogonal because both agree
with the same signed degree polar on disjoint inputs.
This removes the selection without needing the input
hole count at output. Undo the parity twist. This proves
the proposed balanced bound, including coherent control
and the inverse on the physical signed space.


## 7. Spectator surplus

The same argument gives $\widetilde O(k)$ in matching
coordinates and $\widetilde O(p+k)$ including orbit
conversion for every integer $p\ge k$, allowing logarithms
of $p$ for the parameter arithmetic. Here are the changes
to check in the narrow interval just above balance.

Write $u=p-k$. If $u\ge\Delta$ use the off-balance
[reservoir bound](merge-reservoir.md) on all inputs.
Otherwise the large-count branch of §2 still works.
For a marked width gap the bound holds on the entire
path. For many holes the endpoint in the reservoir
variable is $\sqrt{k/p}\le1$. Intersect the short last
interval of [the cone argument](merge-cone.md#3-travel-time-and-composition)
with the shortened path. The traversal bound can only
improve. If the interval is empty the endpoint already
has the off-balance gap used there.

For the small-count branch keep $u$ fixed and replace the
length of $P$ by $K+u$, retaining $a=K-r$. Use
$M=40(\Delta+1)$, so the same local estimates hold with
the small parameter $M/k$. The incoming operation has
no $p$ dependence. In the output use
$$
 \begin{array}{c|c}
 \text{quantity} & \text{value}\\ \hline
 N & 2K+u\\
 \text{two large rows} & K+u+h,\ K-h-l\\
 \text{reference count }t & u+2h+l\\
 \text{magnetic weight }\mu & (u+r)/2\\
 \text{high content} & K+u+h-2-J^{\rm rev}_{\rm high}
 \end{array}
$$
The positivity argument for the signed degree polar only
changes the symmetric suffix lengths from $k+h,k$ to
$p+h,p$. Interlacing and the two changed hook rows in
the [placement and sorting argument](merge-exit.md#2-put-the-two-large-rows-on-a-separate-permutation)
are unchanged with these substitutions. The bottom row
of the two still has length $\Omega(K)$. When read in
reverse, the minimum terminal spin is $(t-m)/2\ge\mu$
and the total number of downs is still $h$.

For the first high test, the prefix just after that
letter has rows $x=a+\mu+d,\ y=a+\mu+1-d$ with $d$
the spin of the remaining qubits plus $1/2$. The first
kernel coefficient squared is again
$y(x-a)/((a+1)(x-y+1))$ by exactly the same telescoping
of the strip. Substitution yields (3) of
[the spin calculation](merge-spin-frame.md#2-the-first-letter-projector)
with the new $\mu$. The analytic rotation uses only
$a+1,\mu$ and the same collective spin, so its series
bounds persist. For the mixed exchange just replace
$h$ by $u+h$ in the constant part of its content
difference. The width eigenvalues (1) only use the
marked group and stay unchanged. The one-box signs in
(2) are governed by the same two shifted low contents.
In the large-$K$ limit the mixed gaps are still
$K+O(u+h+r+1)$, and the seed has the same positive
orientation. This gives the same transport with no
additional factor depending polynomially on $p/k$.

## 8. Checks and limitations

The [dense reference](../../../experiments/merge_joint_transport.py)
uses a different way to compute (3). It averages derivatives
by symmetric-group cosets directly in separated Young
paths, and integrates the equation in $1/K$. A separate
target implementation moves all $P$ letters past the
active letters by the actual adjacent Young matrices,
then contracts the $X,P$ prefix against its positive line.

For $k=9,h=2,\rho=(2,1),\eta=(3,2)$ the array has 80 rows
and five columns. These are Frobenius errors against the
signed target over **all five columns**.

| Evolution | Error |
|---|---:|
| Exchange generator alone | $0.9280084$ |
| Exchange plus exact kernel correction | $2.93\cdot10^{-12}$ |
| Exchange plus finite filter (6), cutoff 96 | $1.57\cdot10^{-9}$ |

The [joint tests](../../../tests/test_merge_joint_transport.py)
also compare the paired construction with an independent
incidence polar at $k=4$. For four pairs of active types,
including unequal tails, the Euclidean error in each
tested column over the 209 physical matching orbits is
less than $1.3\cdot10^{-12}$ with the exact generator.
Other checks include empty runs, unequal numbers of low and high
steps, positive spectator surplus, the two differential
identities and the orientation at infinite separation.
The [spin checks](../../../tests/test_merge_spin_frame.py),
[permutation checks](../../../tests/test_merge_cocycle.py)
and [filter checks](../../../tests/test_merge_dressing.py)
test the three component constructions. For example the
reference at $1/K=0.111,r=5,h=2,\rho=(2,1)$ has first
positive eigenvalue about $0.40108$. It fails the
large-size half-gap condition $K+1\ge3r$. The test checks
the size-dependent expression there. The proof uses the
constant gap only on the small-count branch.

The cutoff $L^{12}$ is a sufficient asymptotic choice.
The local simulation, recursive partition and earlier peel
have large hidden logarithmic powers and constants. These
results supply no practical crossover estimate. The dense
experiments use exact group matrices and numerical integration,
not a compilation of the proposed bounded-arity circuit.
