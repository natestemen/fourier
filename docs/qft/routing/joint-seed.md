# One recursive call for both paths at a rounded endpoint

The [rounded seed](rounded-seed.md) can be solved for a growing
number of plateaus, conditional on the same [physical Bell](physical-bell.md)
and [collective reset](collective-reset.md) estimates. The central
observation is that one can keep both remaining chains in a **single**
inverse transform. Splitting them into separate preparations before
recursing would give two children per level. Here each level removes
one distinct positive row length and never increases the active area.

Let $X(v,h)=G^\dagger |v,h\rangle$ for the signed closed grid, with
the physical table in row-major order. Use an anchor $\mu$ with
$g$ distinct positive parts, $A=\mu_1$ and $r=\ell(\mu)$, setting
both dimensions to zero for the empty shape. Take arbitrary V and
H paths $u,w$ from $\mu$ to the same $\lambda$. Let $p,q$ be
their numbers of steps and $m$ a public cap on $|\lambda|-|\mu|$.
Put $L\ge\max(A+p,r+q,2)$. The **joint task** consumes both paths
and returns the physical state
$$
              L_\mu(u,w)=X(h_V(\mu)u,h_H(\mu)w),                \tag{1}
$$
where the highest prefixes have lengths $A,r$. The anchor stays
available as a control. In particular the final shape need not be
measured or retained. Use a common reset and Bell saving
$0<\delta\le 1/2$ and suppress polylogarithms in $L/\epsilon$.

| Circuit ingredient | Cost for the entire joint task |
| --- | ---: |
| [Boxed open growth](boxed.md#3-a-quarter-power-for-the-open-grid) | $\widetilde O((1+g)(L^{3-\delta}+\sqrt L\,m^{5/4}))$ |
| [Open growth near a known shape](rectangle-mass.md#5-open-growth-near-a-diagram-with-few-plateaus) | $\widetilde O((1+g)(L^{3-\delta}+m(g+1+\sqrt{(g+1)m})))$ |

The first estimate is independent of the newer open cost argument.
The [consequence for one path](#4-from-two-paths-to-one) includes
a fixed power saving for arbitrary tails at endpoints with sufficiently
few plateaus. Neither estimate yet gives a power saving for the full
range needed by the unrestricted Young transform. At the full
plateau count, [§8](#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
gives a separate saving for carriers with sufficiently small
total distance of their column heights from zero or full height.

## 1. Reversing the two paths together

For $\mu\ne\varnothing$, divide the table at its two prefix lengths.
Write the four blocks as
$$
 \begin{array}{c|cc}
     & r & q\\\hline
 A   & N & E\\
 p   & D & C
 \end{array}.
$$
Invert just the open rectangle on $C$ with exterior shapes both $\mu$
and output paths $u,w$. This returns its physical hits and two paths
$a:\kappa\to\mu$ of type V and $c:\kappa\to\mu$ of type H.
They can be in an arbitrary entangled state. With $|C|$ denoting the
number of hits, both reduced areas are
$$
        |\mu|-|\kappa|=|\lambda|-|\mu|-|C|\le m.               \tag{2}
$$
All parts of $\kappa$ fit in the $A$ by $r$ frame.
Define $\rho^*=(A-\rho_r,\ldots,A-\rho_1)$, dropping zeros.
For a path, apply the same involution to each vertex in reverse
order. Put $\nu=\mu^*$.

Use **one call** to $L_\nu(a^*,c^*)$. Both paths now go from $\nu$
to $\kappa^*$. Rotation and reversal preserve each strip type and
reverse each list of lengths. Insert vacuum padding between the
highest prefixes and the two tails to give the prefixes lengths
$A,r$ again. Empty runs are wires. Since the largest part of $\mu$
is $A$ and its last padded part is positive, the positive lengths
of $\nu$ are precisely $A-x$ for distinct parts $x<A$ of $\mu$.
There are $g-1$. The child has the same numbers of tail steps and
a no larger frame. Its anchor depends on $\mu$ alone.

The empty anchor costs $\widetilde O(L^2+m^{3/2})$ by the
[small closed grid](rectangle-residual.md#4-preparation-cleanup-and-cost).
If the paths have zero total degree, the output is the signed
Ferrers state with vacuum padding. The description also works
without short-circuiting a zero-degree branch.

## 2. Splitting the child and bending both legs

We need two elementary index transfers. Write $X_\rho(i,j)$
for a closed state of shape $\rho$ with its two arbitrary indices
$i,j$, and use $+$ to mark the respective highest index.

* To split $X_\rho(i,j)$ into $X_\rho(i,+)X_\rho(+,j)$, add a
  signed Ferrers copy $X_\rho(+,+)$. Reset the row representation
  on the original array. Undo that reset on the added copy with
  the same history, then order the two outputs as shown.
* The inverse combines these two states into one physical array
  and a signed Ferrers copy. The opposite index in each case can
  be entangled with other systems. This follows from the common
  matrix units of the [row reset](collective-reset.md#1-reset-disjoint-blocks-in-one-layer).

The split uses the common shape, accessible from the input paths
to a call. If it was not saved, reset one group, copy its highest
occupation counts, and undo the reset. This works in direct sum.
For the child the shape is $\kappa^*$. Split its indices. Remove the
vacuum columns from the first result and the vacuum rows from the
second. The resulting two states have path pairs
$$
 \big(h_V(\nu)a^*,h_H(\kappa^*)\big),\qquad
 \big(h_V(\kappa^*),h_H(\nu)c^*\big).                          \tag{3}
$$
In the first pair the H path has $r$ steps. In the second the V
path has $A$ steps. The extra columns or rows were empty because
$\kappa^*$ fits inside the prefix frame.

Apply the [normalized tensor reversal](physical-bell.md#the-phase-of-the-reversed-tensor)
to the first pair, and its signed transpose to the second pair.
This gives the two physical states
$$
  X(h_V(\kappa)a,h_H(\mu))_{N_1D},\qquad
  X(h_V(\mu),h_H(\kappa)c)_{N_2E}.                              \tag{4}
$$
For the first reversal use the common width $A$ and rank $r$,
including all padding, and the phase $(-1)^{\sum_i\binom{|a_i|}2}$
where $|a_i|$ denotes a strip size. For the second, first apply the
[signed transpose](collective-reset.md#5-a-sufficient-block-preparation)
to the second pair in (3), bend in width $r$ and rank $A$ with
strip sizes $|c_i|$, then transpose back to (4).
Complement in the rotated frame commutes with transposition.
Apply both occupied-site parities on the physical arrays.
One can apply all chain-dependent transpose parities and both reversal
phases **before** consuming $a,c$ at the child call. Alternatively
§6 shows how to apply them all **after** that call without recovering
either path.
The signs in these choices depend on the grid gauge.

## 3. Joining the northwest indices

In (4) the northwest block $N_1$ has V index $h_V(\kappa)$.
Its H index $j$ need not be highest. The block $N_2$ has H
index $h_H(\kappa)$ and an arbitrary V index $i$. Apply the
inverse transfer of §2 on these two blocks. It leaves
$X_\kappa(i,j)$ in $N$ and a signed Ferrers copy. Clear that
copy and $\kappa$ using the highest counts during the transfer,
before restoring the unknown index. The reset schedule is common
across shapes. One can also clear a retained shape by reversing
the nondestructive read on $N$.

To verify the map, expand the inverse grid for the first half of
(4) in the order $D,N_1$ and the second in the order $E,N_2$.
Write the first expansion as
$\sum_j X_\kappa(+,j)|d_j\rangle$ and the second as
$\sum_i X_\kappa(i,+)|e_i\rangle$. Tensor notation here groups
the ordinary bit positions of each subtable. The product after
joining is
$$
              \sum_{i,j} X_\kappa(i,j)|d_j\rangle|e_i\rangle .
$$
These are exactly the two independent strip inversions followed
by the single inverse on $N$. Inverting $D$ and $E$ in either
order is legal since they share only the unchanged vertex $\kappa$.
Together with the spectator $C$ this is the inverse order
$C,D,E,N$ of (1). Reassembling ordinary bit positions at this
last step incurs no fermionic permutation sign.

At every level use fresh controls for the reduced lengths, computed
from the parent lengths and hits. Lengths preserved through a
transform can be erased against physical margins on its output.
The enclosing anchor labels are deterministic functions of the
root anchor. No old corner or path copy survives. Each transfer or
bend is invoked on its ideal image in a hybrid estimate. Its inverse
error on that image equals the corresponding forward error. Giving
the operations inverse-polynomial shares of the error proves the
clean estimate on superpositions with references. Importantly the
child circuit is only applied **once**, with no inverse call to
uncompute it. Each of at most $g$ stages uses one open inversion,
a constant number of resets and Bell states and $\widetilde O(L^2)$
layout work. This gives the two bounds above.

## 4. From two paths to one

Consider the [one-path seed](collective-reset.md#5-a-sufficient-block-preparation)
in a $K$ square with $p=O(K)$ V steps $u:\mu\to\lambda$ and area
at most $m=Kb$, $b=\lceil K^{1-\gamma}\rceil$. We allow arbitrary
intermediate shapes and arbitrary coherent lengths. Choose
$0<\gamma<\delta/12$. Choose an H reference $w$ by transposing
the following known V path from $\mu^\top$ to $\lambda^\top$.
Visit consecutive row intervals of size at most
$d=\lceil K^{1-2\gamma}\rceil$ in order. Within each interval
add one box to each unfinished row per step for $K$ steps, allowing
empty steps. Each intermediate diagram is legal by monotonicity,
as in the [two-end rounding](rounded-seed.md#2-a-rounded-path-with-inexpensive-ends).
The path depends only on the endpoints. With $R=\lceil K/d\rceil$
this uses $q=RK$ steps, so take $L=O(K^{1+2\gamma})$ in (1).
Pad further by vacuum modes if needed for the requested column rank.

Apply (1) once with this $w$. We can independently prepare the
reference $X(h_V(\lambda),h_H(\mu)w)$ by signed transposition and
the [localized whole-irrep maps](rounded-seed.md#3-removing-both-ends-without-a-probability-loss).
Apply the known interval factors in reverse order. Each active
factor uses only $O(K)$ physical rows and columns, since completed
factors are spectators and the current representation is in its
ordinary physical copy. The common rank is $A+p$ on this transposed
side, which covers $\lambda_1$. The reference costs
$$
 \widetilde O\!\left(R(K^{3-\delta}+Kd^2+L^2)\right)
          =\widetilde O(K^{3-2\gamma}).
$$
The $L^2$ term even permits a full layout scan per interval.

Reset the row group on the result of (1), unprepare the reference
at highest row index, install the signed Ferrers table at $\lambda$,
and undo the row reset. The H label has changed to highest without
access to $u$. Discard only the resulting vacuum padding. This is
$B_u e_\lambda$ with the original V index. The endpoint controls
of the seed suffice for generating and erasing $w$ and its phases.
When the bound on distinct positive lengths holds on the final
shape, first reverse the coupling problem. Allow one extra
plateau from a padded zero tail.

For $g=O(K^\zeta)$ the second estimate of (1) now gives
$$
 \widetilde O\!\left(
 K^{3-2\gamma}
 +K^{(1+2\gamma)(3-\delta)+\zeta}
 +K^{2-\gamma+2\zeta}
 +K^{3-3\gamma/2+3\zeta/2}\right).                            \tag{5}
$$
Every term beats $K^2 b$ by a fixed power if $\zeta<\gamma/3$.
For instance $\zeta=\gamma/6$ gives
$\widetilde O(K^{3-5\gamma/4})$. A closed inverse whose two
chains have this plateau cap at every growth-block start would
then cost $\widetilde O(K^{3-\gamma/4})$ by the reset reduction.
This is a promise on the block endpoints, with no localization
requirement on the steps inside a block.

One can keep the original boxed estimate alone by packing the
long H reference before the joint call. Use the transposed
[singleton transfer](determinant-seed.md#3-the-two-singleton-descriptions)
on the H suffix, expanding physical H factors in the transposed
convention. Conjugate the entire transfer by the signed transpose
if working on the V side is simpler. The carrier identity holds
for an arbitrary opposite chain. This replaces the long suffix
inside the joint call by $O(K)$ runs and restores it on the
physical output. The two transposes, including path parities, are
performed at the two ends. One must apply any output chain phases
before its labels are consumed. The extra charge is
$\widetilde O(K^{1/3}m^{4/3}+L^2)$ outside the joint recursion.
The outer reset still uses $L$. The boxed term inside the recursion
is then $O(\sqrt K m^{5/4})$ up to logarithms. This gives a saving
for $\zeta<\gamma/4$ without the edit-neighborhood action estimate.

## 5. Why the unrestricted power is still open

The [determinant reduction](determinant-seed.md) can leave
$\Theta(K^{\alpha\gamma})$ plateaus with $\alpha>3/4$, and
the [original reduction](rounded-seed.md) allows even more.
Neither satisfies $\zeta<\gamma/3$. On a unit staircase the
minimum area lost by rounding down to $g$ positive levels is
$\Omega(K^2/(g+1)-K)$. Indeed each consecutive group of $l$
rows loses at least $\binom l2$ boxes and there are at most
$g+1$ groups. Thus lowering $g$ to the range of (5) by this
padding alone exceeds the $Kb$ active budget.

There is also no automatic rapid decrease in (2). Let
$\mu_j=((jt)^t,((j-1)t)^t,\ldots,t^t)$ where superscripts indicate
repetition. The tight-frame complement of $\mu_j$ is $\mu_{j-1}$.
Take $k$ even, $K=kt$ and $p=q=t$. At $\mu_k$ append a $t$ by $t$
square on the right of each of the first $k/2$ plateaus. Both
tails reach this same peak by adding one column of each square
per V step or one row of each per H step. Every step has length
$kt/2$. There are $m=kt^2/2$ added boxes and only $t^2$ possible
hits per pass. For the first $k/4$ levels **every branch**
therefore retains at least $m/2$ boxes. This holds with fixed
peak and fixed margins. The peak fits a side $K+t$ frame.

Allowing a superposition of peaks, an exact no-hit vector exists
through $k/2$ levels. At $\mu_{k/2}$ use the same squares and
margins. Lift the state one level by undoing the path reversal,
supplying the zero hit table and applying the forward open grid.
Every possible child peak fits the parent frame since $t$ V steps
increase width by at most $t$ and $t$ H steps increase height by
at most $t$. All the lifts are isometries on these spaces.
Iterate to $\mu_k$. Running the joint path reduction on this vector
gives the prescribed zero hits with norm one. This last statement
concerns the path map without a retained copy of the peak and
does not assert that a specified reference $w$ realizes this vector.

These examples concern the active mass in this recursion. They
give no lower bound on a different circuit or on the cost of
fusing many passes. The remaining issue is to process many
plateaus without paying the whole open-grid budget at each one.

## 6. A sufficient fast circuit on the paths alone

Define $W_\mu$ by just the descent of §1. At each nonempty anchor
apply the inverse open rectangle, emit its hit table $C$, then
reverse and complement the two remaining paths. Stop at the empty
anchor and output the terminal pair of paths with all the hit
tables. There is no closed transform, Bell state or reset in this
definition. In particular the outputs **omit** all intermediate
chains, corners and peaks. This is an isometry. Given the new
paths and the hits, one recovers the old two margin lists by
reversing the new lengths and adding the corresponding hit counts.
The coherent margin controls of each pass can therefore be erased.
The successive frames depend only on the initial anchor.

### Cancellation of the two path phases

For $S\subseteq T$ write, modulo two,
$$
 P(S,T)=e_H(h_H(S))+\sum_i(T_i-S_i)\sum_{j>i} S_j .
$$
For any H path $c:\kappa\to\mu$ with reversed complement
$c^*:\nu\to\kappa^*$, the exponents of the two horizontal chains
in the signed transposes satisfy
$$
 e_H(h_H(\kappa)c)+e_H(h_H(\nu)c^*)
       =P(\kappa,\mu)+P(\nu,\kappa^*)\pmod 2 .                 \tag{6}
$$
Use row reading within each added strip. Inversions between the
prefix and the suffix count exactly the old boxes in lower rows
for each added box, giving the double sum. In the remaining skew
part a half turn reverses the row-reading order. Reversing the
chain and reading each turned strip in row order also reverses the
list of all added boxes. Reversing both orders preserves the
inversion count. Within each strip the contents change from $x$
to $A-r-x$ in reverse sequence, so the inversion count on negative
contents is preserved too. The two skew contributions cancel.

Thus the entire chain exponent is the right hand side of (6)
plus $e_V(h_V(\kappa^*))+e_V(h_V(\mu))$. All four terms are
available from the child's shape and public frame. The reversal
signs use the physical tail populations in (3). The two occupied-site
parities still act on their respective physical tables. With
these corrections, apply the small closed inverse to the terminal
pair, then perform §§2–3 from inside out, reading and clearing the
required child shape at each level. This proves that the work
*in addition to* $W_\mu$ is
$$
          \widetilde O((1+g)L^{3-\delta}+m^{3/2}).
$$
In particular a circuit fusing passes of $W_\mu$ has no obligation
to recreate the phase history of the individual paths.

### A short reference for the determinant case

Use $\alpha=1$ in the [determinant target](determinant-seed.md#1-sufficient-target).
Take $\mu=\theta$, $\lambda=\Lambda=\theta+(t^q)$, padding $\theta$
to $q$ parts. In the H reference $w$ add one box to each unfinished
column per step. After $j$ steps the column heights are
$\min(\Lambda^\top_i,\theta^\top_i+j)$, so every shape is legal.
This uses the minimum possible number of nonempty H steps,
$\max_i(\Lambda^\top_i-\theta^\top_i)\le q$. Pad to $q$ steps.
For a known V tail $v_0$ add
$t$ full strips of height $q$, then pad by empty runs. In the
following identity $P$ can be **any** H path to $\Lambda$.
Let $U$ be the ordinary bit permutation moving the $t$ full rows
of the physical array in front of the $A$ prefix rows. Then
$$
      U X(h_V(\theta)v_0,P)=X(h_V(\Lambda),P).                \tag{7}
$$
Both sides use the same padding. To see this first take $P$
highest. The row populations on the left are the column heights
of $\theta$ followed by $t$ copies of $q$. For every $j$ the
first $j$ column populations sum to the sum of $\min(j,h)$ over
these row heights $h$. Thus every row is filled from the left.
The highest-column sign is $(-1)^{\sum_h\binom h2}$ in either
order by the signed strip convention, where the sum is over the
row list with repetitions. This verifies (7) on the highest
vector. Both embeddings intertwine the column action. Ordinary
permutation of the wedge factors commutes with it, so the
identity holds on the entire irreducible copy. No permutation
of fermionic modes is used.

Use $L_\theta(u,w)$ on the arbitrary V input. Reset the row group.
The remaining physical reference has H index $P=h_H(\theta)w$
and highest V index. Equation (7) prepares exactly this reference
by $U L_\theta(v_0,w)$, so its adjoint clears it. Install the signed
Ferrers state for $\Lambda$ and undo the row reset. This gives the
required one-path output with vacuum padding. Both joint calls
now have side $O(K)$, with the same **fixed** H reference. Only
the first call has an unknown input. Neither needs a bound on
the plateaus of any intermediate path.

### The remaining exponent

Take $M=2K\ell=O(K^{2-\gamma})$ and $G=O(K^\gamma)$ as public
caps on mass and plateau count. It would suffice to implement
$W_\theta$ on the preceding inputs and its adjoint on their image
at cost
$$
  \boxed{\ \widetilde O\big(M^{3/2}(1+G)^{1/2-\tau}
                      +(1+G)K^2\big)\ },\qquad 0<\tau\le1/2 . \tag{8}
$$
The first term is $O(K^{3-\gamma-\tau\gamma})$ up to logs.
The ascent costs $\widetilde O(K^{3-\delta+\gamma}+M^{3/2})$.
At $0<\gamma<\delta/12$ this and the layout fit. The
[carrier transfers](determinant-seed.md#5-counting-the-two-actions)
cost $\widetilde O(K^{3-4\gamma/3})$ per block, including padding
and removal of the known segments. After $O(K^\gamma)$ growth
blocks the closed saving is $\min(\tau\gamma,\gamma/3)>0$.
The [four-call reduction](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains)
then gives a strict saving for the unrestricted transform under
the existing hypotheses.

**Equation (8) is a sufficient target, still unproved.** Paying
for $G$ independent boxed inversions gives the leading allowance
$G\sqrt K M^{5/4}=O(K^{3-\gamma/4})$ at these caps. It exceeds
the break-even budget by a factor of order $K^{3\gamma/4}$.
The next example concerns the specific short reference too.

The [two-sided reduction](color-kernel.md#3-the-normalized-problem-on-representatives)
replaces this whole target, including the terminal inverse, by a
normalized map on multiplicities. It also [removes the known reference
call](color-kernel.md#5-a-deterministic-reference-on-the-balanced-staircase)
in the next family. The [overlap bound](color-overlap.md) applies
even if a [valid-image projector](color-spectral.md) is available.

The [two-pass construction](pass-fusion.md) combines a second
inverse rectangle with the removal of a strip of the prefix.
The [mixed-path argument](mixed-closure.md) handles its auxiliary
path. The [sparse pass estimate](sparse-pass.md) gives a saving
for short or narrow H carriers. None yet proves (8).

## 7. Slow mass loss on the required multiplicities

Take $k$ divisible by four, $K=q=kt$, and set
$$
     \theta=\mu_{k-1},\quad \Lambda=\mu_k,\quad
     \beta=((2t)^{q/2})
$$
using the thick staircases of §5. The last $t$ parts of the
padded $\theta$ vanish. This is the determinant family with
$t=2\ell$. It occurs on arbitrarily large scales in §6, for
example by taking powers of two for $K$ with $\gamma\log_2K$
integral and at least three. The skew diagram consists of $k$
disjoint $t$ by $t$ squares, sharing neither rows nor columns.
The short H reference takes $t$ nonempty steps of length $q$.
The V carrier's column reading takes $2t$ steps of length $q/2$.

Here the carrier really occurs with many copies. The skew Schur
function factors as $s_{(t^t)}^k$ since fillings in different
squares have no shared inequalities. In a product of four factors
the multiplicity of $((2t)^{2t})$ is $\binom{2t}t$. Indeed the
product of two equal squares has the
[multiplicity-one constituents](dense-carrier.md#1-a-weighted-pattern-for-the-v-output)
$(t+A_1,\ldots,t+A_t,t-A_t,\ldots,t-A_1)$ for every $A$
inside the square. Each is its own rotated complement in the
$2t$ square, so pairs of these constituents contribute exactly
when equal, with coefficient one by rectangle duality. Combining
$k/4$ such groups by vertical concatenation gives $\beta$ with
multiplicity at least
$$
                        \binom{2t}t^{k/4}.
$$
Vertical concatenation occurs by transposing the highest-weight
sum constituent. The column-reading line contributes one dimension
per copy. The bound therefore concerns the promised input space
of the determinant reduction, even after fixing its carrier index.

On this entire subspace the initial mass is $m=kt^2$. Empty runs
cannot acquire positive lengths by reversal and subtraction of
hits. At every pass at most $2t^2$ sites can hit, independently
of all interference. Hence every branch through $k/4$ passes
retains at least $m/2$ letters. This rules out rapid decay as a
uniform explanation for (8) even with these fixed endpoints,
the chosen shortest reference and a prescribed carrier. It does
not rule out a different reference or lower cost per pass.

For general fixed H references, including longer ones, the
[rank argument for the hit histories](hit-expectation.md#how-many-passes-would-have-to-share-one-charge)
obstructs a saving from fast mass loss alone. The
[multiplicity calculation](balanced-rank.md) also rules out
reducing (8) to the current per-segment estimates at a cheap
early stopping point on the short reference. These restrictions
apply to particular ways of costing the transform.

## 8. Full plateau count with nearly full and nearly empty columns

There is a positive case at **all** the plateau counts of the
$\alpha=1$ determinant reduction. For its prescribed lengths
$r_j=\beta^\top_j$ define
$$
               D=\sum_j\min(r_j,q-r_j).
$$
Suppose $D=O(K^{2-2\gamma})$. Under the same hypotheses the
one-path circuit costs $\widetilde O(K^{3-3\gamma/2})$, even
when $g=\Theta(K^\gamma)$ and $qt=\Theta(K^{2-\gamma})$.
This applies to *all* paths of the given lengths, so in particular
to every required multiplicity. The gate bound needs a promise
on the supported carriers, since testing the inequality coherently
does not reduce the circuit size charged for other branches.

### Change only the dense part to holes

Here is a one-path identity valid without any plateau assumptions.
Let $a=(\rho^0,\ldots,\rho^c)$ be a V chain on $q$ parts with
$\rho^0_1\le A$. Define
$$
        \widehat\rho^j_i=A+j-\rho^j_{q+1-i}.
$$
Keep the steps in the original time order. They have new lengths
$q-r_j$. On a physical $(A+c)$ by $q$ array let $T$ complement
all bits, reverse all columns, and reverse **only the first $A$
rows**. With $h$ running over the row degrees of the whole input
array including the highest prefix, one has
$$
 T B_a e_{\rho^c}
   =(-1)^{\sum_h(\binom h2+\binom{q-h}2)}
                  B_{\widehat a} e_{\widehat\rho^c}.            \tag{9}
$$
Use width $A$ on both highest prefixes, with vacuum padding.

To prove the identity, apply real Hodge duality on each wedge
factor, then the longest column permutation and the stated
permutation of whole factors. At a cut after $j$ steps the original
type is carried to its contragredient twisted by $\det^{A+j}$,
of shape $\widehat\rho^j$. The column permutation takes lowest to
highest at the final cut. The highest prefix goes to the highest
prefix since its Ferrers table is turned to the complementary
Ferrers table. These data determine a line by Pieri at each step.
The Hodge and column permutation signs are constant on each
sector of fixed margins. Indeed Hodge sums the occupied column
indices minus $\sum_h\binom{h+1}2$, and reversal contributes
$\sum_h\binom{q-h}2$. Both margins are fixed on the seed.
Thus the raw bit operation also maps the two lines. Compare
the [highest probes](physical-bell.md#the-phase-of-the-reversed-tensor).
The prefix is Ferrers and the tail rows occupy precisely their
selected columns. $T$ carries this probe to the new one. Their
nonzero real amplitudes have signs $(-1)^{\sum_h\binom h2}$
and $(-1)^{\sum_h\binom{q-h}2}$ respectively, proving (9).

### Two small preparations suffice

Since $r$ is nonincreasing, all $r_j>q/2$ form a prefix $a$.
Write $u=af$ with intermediate diagram $\rho$. Apply (9) to
the preparation for $a$. Its new anchor is the complement of
$\theta$ in a fixed frame, hence has at most $g+1$ positive
lengths. The remaining suffix $f$ has a known **final** endpoint
$\Lambda$, so use the [reversed tensor](physical-bell.md#5-reversing-a-restricted-preparation)
to start from its complement. Both new masses sum to $D$.
There is no plateau condition on $\rho$.

First consume $f$ to make $B_f e_\Lambda$. Use the whole-irrep
version of the preparation of $a$ on the $V_\rho$ factor by
resetting its column index and restoring it on the new copy.
This gives $(B_a\otimes I)B_f e_\Lambda=B_u e_\Lambda$ by
[concatenation](rounded-seed.md#1-the-seed-and-concatenation).
Clear the temporary label $\rho$ against the column type of the
first $A+c$ rows by a nondestructive reset and read. The copied
endpoint controls are used only until this erasure. As in §4,
empty factors and coherent cut positions use vacuum padding and
reversible routing. The intermediate shape is never measured.

Use §4 with public mass cap $M'=O(K^{2-2\gamma})$ and the same
reference intervals as before. In the second estimate at the top
of this note, writing $G=O(K^\gamma)$ for the plateau cap including
padding, the leading open charge is now
$$
         G^{3/2}(M')^{3/2}=O(K^{3-3\gamma/2}).
$$
The terms $G^2M'$, $G L^{3-\delta}$ and $K^{3-2\gamma}$ fit for
$\gamma<\delta/12$. Equivalently the packed boxed route in §4
gives $G\sqrt K (M')^{5/4}=O(K^{3-3\gamma/2})$. With the
[outer carrier transfers](determinant-seed.md#5-counting-the-two-actions)
the per-block cost on this promise is $\widetilde O(K^{3-4\gamma/3})$.

### Same endpoints, same width, different cost

On the staircase in §7 replace its carrier by
$$
              \beta'=((2t)^t,t^{q-2t}).
$$
Its first $t$ columns have height $q-t$, its last $t$ have height
$t$. Thus $D=2t^2$ fits this result. It occurs with multiplicity
at least $\binom{t+k/2-1}{k/2-1}$. Pair the $k$ square factors.
In pair $i$ choose the constituent of §7 for $A=(t^{d_i})$,
where $\sum_{i=1}^{k/2} d_i=t$ and all $d_i\ge0$. It has $d_i$
rows of length $2t$ and $2t-2d_i$ rows of length $t$. Vertical
concatenation gives $\beta'$ for every such composition.
In contrast the equally wide carrier in §7 has $D=qt$.
Thus the saving covers a family with many copies at the full
plateau count while leaving balanced columns unresolved.

## Checks

The [reference](../../../experiments/joint_seed.py) evaluates the
recursive child, the normalized tensor reversals including Hodge
and transposition signs, and the two index transfers. Its contractions
are for numerical verification only. In particular projecting a tensor
to read its highest column in this calculation is not a proposed
implementation of the reset. The [tests](../../../tests/test_joint_seed.py)
compare complete columns against independently inverted signed grids
through three positive plateaus. They also construct the no-hit
vectors by the lifts above, check (6) on horizontal chains, and
test (7) on entire opposite indices with extra column space,
enumerate small multiplicities for §§7–8 and compare (9) with
full signed columns including zero amplitudes.
Run the following from the repository root.

~~~sh
.venv/bin/python -m pytest -q tests/test_joint_seed.py tests/test_rectangle_mass.py \
  tests/test_rectangle_residual.py tests/test_determinant_seed.py
~~~
