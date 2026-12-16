# One schedule for the unrestricted QFT with a vanishing exponent loss

**Follow-up.** The [three-halves construction](three-halves.md)
removes the superpolylogarithmic factor below by changing how
smaller intervals are processed in large ambient diagrams.

15 December 2026. This is a uniform-in-band-count refinement of the
[banded proposal](band-grid.md) and the
[six-band audit](five-thirds-audit.md#4-recursive-cost-accounting).
It inherits their local circuit hypotheses and error model. A single
size-dependent choice of public parameters gives the proposed cost
$$
 \boxed{\displaystyle
 N^{3/2}\,2^{O(\sqrt{\log(2N)\log\log(4N)})}
             \operatorname{polylog}((N+2)/\epsilon)}
                                                               \tag{1}
$$
for the full approximate Young QFT of $S_N$, including a direct sum
over smaller sizes and the inverse. At inverse-polynomial error this is
$N^{3/2+o(1)}$. It eventually beats every fixed $N^{3/2+\eta}$.
The extra factor in (1) is superpolylogarithmic. Neither a bound of
$\widetilde O(N^{3/2})$ nor a power saving below $3/2$ follows.

The fixed-exponent argument by itself did not specify how fast the
loss could vanish. The two things to control are the dependence of
the branching constants on the band count and the cost of a base
case whose size now grows with $N$.

## 1. One set of parameters for the whole tree

For any integer $\ell\ge6$ put
$$
 q=1+1/\ell,\quad p=q+1/2,\quad C=16\ell^2,\quad
 \beta=1/(16\ell),\qquad \delta=1/(16C).
$$
Take $r$ to be the next power of two at or above $4096C\ell^2$
and set $M=r^\ell$. Fix these values **at the root**, also inside
all smaller Fourier calls, including the controlled and inverse calls.
Thus $\log M=O(\ell\log(2\ell))$. Use subdivision only at public
width $b\ge 2M$, where $w=\lfloor b/M\rfloor\ge2$.

Use the panel, gather, arbitrary action and full-transform recurrences
[(4)–(6) of band routing](band-routing.md#4-controlled-action-and-the-full-transform-recurrence).
The number of children of each small kind in the panel and full grid
respectively is at most
$$
 2M(4+2\ell(3\ell+1)),\qquad 4M(4+2\ell(\ell+1)).
$$
In fact the rounded panel chunk count is at most $2M$ and the two
grid axes have at most $4M$ chunks. Save and restore cost four
extractions per chunk. Reseeding takes two per band visit. A panel
band sees at most $\ell$ collection, $\ell$ opposing, $\ell$ return
visits and a reset. A grid band sees one visit per opposing class
and a reset. All the crossings within that class use the same seed.
Both displayed counts are bounded by $CM$. There are also two
whole-word actions, bounded by $C$. No small transform is enclosed
in a local amplification or called for each band pair.

Use induction budgets with coefficients
$A(\beta^2\delta,\beta\delta,\delta,1)$ in the same four orders.
The first three multiply $\sqrt n\,b^q$ for ambient cap $b\le n\le 2N$.
The fourth multiplies $b^p$. Give every budget one common factor
$L^d$ where $L$ is the working logarithm in §3 and $d$ is absolute.
At width $b$ prove the first three bounds at every allowed ambient
cap before using them in the fourth. Only an isolated grid padding
enlarges the ambient by a factor at most two relative to that grid.
Inside an action use a fixed window of the existing word, extended
by fixed points as in [the routing interface](band-routing.md#1-interfaces-and-reseeding).
There is no compounding of ambient sizes.

The fractions of budget spent on children obey the following bounds.

* For a panel the fraction is at most
  $$
    \frac C{\beta^2}\left(\frac1r+
                   \frac{1}{\delta\,r^{1+\ell/2}}\right)
           \le \frac18,
  $$
  since $M^{1-q}=1/r$, $M^{1-p}=r^{-1-\ell/2}$,
  $r^{\ell/2}\ge16C$ and $C/(\beta^2 r)\le1/16$.
* For either integer bisection the smaller fraction $x$ is in
  $[1/4,1/2]$. Convexity gives
  $x^q+(1-x)^q\le1-2x(1-2^{-1/\ell})\le1-1/(4\ell)$.
  The last inequality uses concavity of $1-2^{-z}$ on $[0,1]$.
  A gather adds at most $\beta$ and an action at most $2\beta$.
  Thus both leave at least $1/(8\ell)$ for nonrecursive work.
* In the full grid the whole-word terms cost at most
  $C\sqrt2\delta\le1/8$. Smaller calls cost at most
  $1/(8r)+C/r^{1+\ell/2}$, leaving more than half of the budget.

These inequalities include all ceiling effects. A polynomial loss
in $\ell$ in the **additive** budget is harmless, whereas a factor
at each physical recursive gate would need a different proof.

## 2. Why an absolute polynomial in the parameters suffices

Here are bounds on all the coefficients formerly hidden by fixing
$\ell,M$. In this section a common polylogarithm in size and
primitive tolerance is implicit.

* Public cuts $\lfloor w^{j/\ell}\rfloor$ use comparisons of integer
  powers on $O(\ell\log(2N))$ bits. Empty bands remain on the
  schedule. Each pair has at most $w^q$ mixed cells by the
  [row-capacity inequality](band-grid.md#1-why-complete-rows-are-useful),
  and each orientation has $O(w\log(2w))$ total run capacity.
  The strip, ribbon and exterior compilers have no $\ell,M$ in
  their local approximation orders. They use the ambient size and
  target tolerance only.

* There are $O((M\ell)^2)$ band pairs. In a panel the total per
  pair is bounded by $O(\sqrt n\,b^q)$ up to logarithms for
  exchanges, conversions and record routing. A full-width scan
  **per band pair or reseeding** fits. It is important that
  [the mixed exchange](../induction/routing.md) accesses only local slots
  per run crossing. In the grid the corresponding bound is
  $O(b+\sqrt b\,w^q)$ up to logarithms, using the local
  three-vertex update of [the audit](five-thirds-audit.md).
  The external boundary and matching can be scanned per band
  pair. Stage controls, orientation schedules and sorting the
  groups use polynomially many passes in $M,\ell$ over these
  same arrays. For instance even a scan of all $O(M\ell)$
  band headers for each stage and each pair is polynomial in
  those parameters. The gather and permutation controls use
  the original near-linear reversible routing, independent of
  $M,\ell$. All four additive bounds therefore have coefficients
  at most $(2M\ell)^{O(1)}$ with an absolute exponent.
* Below $2M$ use adjacent actions for permutations and an explicit
  polynomial one-box algorithm for a full transform. One may loop
  over all actual sizes at this base alone. At a fixed size use
  the [streaming induction](../../../subcubic-qft-theorem.tex) with padded
  row arrays, polynomial-cost interlacing, and phase-correct
  controlled rotations. A polynomial implementation also follows
  from the [degree-one exterior compiler](../compiler/exterior-compiler.md).
  The size-dependent loop contributes at most $2M$ and preserves
  the real convention across the sectors. An arbitrary synthesis
  of a unitary of dimension $(2M)!$ would invalidate this estimate.

The smallest coefficient in the induction is $\beta^2\delta$ and
the smallest available fraction is at least $1/(8\ell)$. Thus
$A=(2M\ell)^{O(1)}$ suffices for all additive costs and all bases.
The exponent of $L$ stays fixed. Recursive calls are composed as
circuits with variable **data**, without re-synthesizing a child
or adding a growing list of controls at each ancestor.

## 3. Optimization and one precision budget

Put $t=\lceil\log_2(2N)\rceil$, $u=\lceil\log_2(2t)\rceil$ and
$\ell=\max(6,\lceil\sqrt{t/u}\rceil)$. This public schedule is
computable by integer arithmetic. Before the working logarithm,
the preceding estimate is
$$
   N^{3/2} 2^{O(\ell\log(2\ell)+t/\ell)}
       =N^{3/2} 2^{O(\sqrt{tu})}.
$$
For small sizes the whole circuit may be in the polynomial base.
No practical crossover is implied.

Use a local clean tolerance $\tau$ and
$L=\lceil\log_2(2(N+2)/\tau)\rceil$. The count of local invocations
is bounded by the same cost since each is charged at least once.
The pre-log bound is at most $C_0(N+2)^B$ for absolute $C_0,B$,
including all finite small sizes. Choose
$\tau=(\epsilon/(C_1(N+2)))^{B+3}$ with $C_1$ sufficiently large
and $0<\epsilon\le1$. Then $C_0(N+2)^B L^d\tau\le\epsilon$
after increasing $C_1$, since any fixed power of the logarithm
is absorbed by the spare powers. Telescoping on ideal prefixes
with an arbitrary reference also bounds the adjoints on their
promised images. This yields (1).

The [exact arithmetic check](../../../tests/test_growing_bands.py) evaluates
the margins over a range of growing band counts and tests the public
cutoffs on large integers. It is independent of the correctness of
the primitive circuit proposals. In particular, plugging (1) into
[the core construction](../growth/core.md) replaces its last term by
$(R+1)^{3/2}2^{O(\sqrt{\log(2R+2)\log\log(4R+4)})}$ up to the common
precision logarithm. The same improvement applies to the small core
in [hook extraction](../spin/hook-batch.md#7-keep-an-arbitrary-smaller-carrier-intact).
