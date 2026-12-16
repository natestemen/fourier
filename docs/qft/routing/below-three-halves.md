# What would break the three-halves exponent?

**Follow-up.** The [crossed recoupling formula](../recoupling/square-recoupling.md)
now eliminates the internal histories of a whole square. A
[two-tree schedule](../recoupling/recoupling-tree.md) gives a second route
to a conditional gate bound. For the
[dense open examples with sparse holes](../recoupling/square-gaussian.md)
one can bypass the square entirely. The general synthesis problem
below remains open.

15 December 2026. **Open for the full symmetric-group QFT.**
There is a proposed power saving for signed strip preparation, a
restricted lower bound for fusing crossings and a sufficient
condition on a genuinely two-dimensional transform. The numerical
example $1.44$ below is conditional.

## 1. The three square roots

Use $n$ for the ambient tableau size, $b\le n$ for a routing
interval ($b=n$ in the full grid), $M$ for the fixed subdivision,
$w=\lfloor b/M\rfloor$ for a chunk and $\ell$ for the band count.
All gate counts include bounded-arity arithmetic and reversals.
Tildes hide fixed powers of logarithms of size and inverse error.

The [band schedule](band-grid.md) uses at most
$$
 A=H_jV_k\le w^{1+(j+1-k)/\ell}\le w^{1+1/\ell}
                  \quad (j\le k)
$$
run pairs per band pair. The analogous count holds for
[panel routing](band-routing.md). This is where $1/\ell$
enters. Balanced carriers of square shape already have about
$\sqrt w$ runs in each orientation, hence $\Theta(w)$ pairs.
Increasing the number of bands alone cannot reduce that product.

A partition with $c$ different positive row lengths has area at
least $c(c+1)/2$. Staircases attain this order. That observation
appears in three different charges.

| Operation | Work in the current construction | What is being counted |
|---|---|---|
| Open growth cell | $\widetilde O(K+1)$ per pair | $K=O(\sqrt n)$ free interlacing modes after ties are removed, including the possible match channel |
| Routing exchange | $\widetilde O(\min(\sqrt n,H+J))$ per pair | Ribbon components and compressed intervals in runs of capacities $H,J$ |
| Signed word conversion | Previously $\widetilde O(Hm)$ per run | A first-box law refreshed after each deletion, with $m=\min(H,1+\lceil\sqrt{2n}\rceil)$ chains |

The [exterior compiler](../compiler/exterior-compiler.md) is already nearly
linear in the first two tables. Its precision, rotations, amplification
and cleanup add logarithmic factors to the asymptotic count. A
$\sqrt n$-iteration amplification loop is absent. In the balanced
case $b\asymp n$ one can have $\Theta(n)$ pairs with $\Theta(\sqrt n)$
modes. The [mixing example](mixing-grid.md) and the lower bounds
below explain why merely caching the corner table misses a cost
of changing the quantum state.

An independent unrestricted bound in the computational basis is
$\Omega(n\log n)$. On input the identity permutation each Fourier
coefficient has squared modulus at most
$\max_\lambda d_\lambda/n!\le1/\sqrt{n!}$ since
$\sum_\lambda d_\lambda^2=n!$. Clean error below one requires
constant probability on the circuit's support, which has size at
most $2^{ag}$ after $g$ gates of arity at most $a$. This leaves
a large gap.

## 2. The square root we can batch

For directional contents $q$, one signed strip is a set of
integer chains. A newly deleted prefix $S$ changes the initial
first-box weights by a rational function. Its useful form is
$$
 \prod_{p\in S}\left(1+\frac1{z-p}\right)
  =1+\sum_{p\in S}\frac{b_p}{z-p},\qquad
 b_p=\prod_{v\in S\setminus\{p\}}\frac{p-v+1}{p-v}\ge0,
 \qquad \sum_p b_p=|S|.
$$
For a surviving original head evaluate at $z=q-1$. For a head
newly exposed by removing $q-1$, use the residue $b_{q-1}$
times the original weight with the predecessor omitted. This
includes sites with zero original first-box probability.

The [one-level proposal](../induction/skew-batching.md) refreshes heavy
chains and covers the remaining changes with offsets from the
earlier draws. It gives $\widetilde O(Hm^{2/3})$. The
[dyadic schedule](../induction/skew-calendar.md) lets each chain keep
a baseline for an interval appropriate to its weight. Each batch
of order $\sqrt m$ labels costs $\widetilde O(m)$ including
[local weight summaries](../induction/chain-oracle.md), unused candidate
inverses, erasure of the choice of proposal, and one joint
amplification. Its pointwise ratio bound is $P/Q\le e^{1/8}$
on every legal word. This gives the proposed charges
$$
 \widetilde O(H\sqrt m)\ \text{per run},\qquad
 \widetilde O(b n^{1/4})\ \text{per conversion stage}.
$$
The second follows by summing the public harmonic capacities.
At full size this is $\widetilde O(n^{5/4})$. It removes the
conversion term as the immediate obstacle. These are circuit
derivations with exact small arithmetic checks. The new preparation
has yet to be compiled end to end.

## 3. Fusing rows, columns and thin tiles

The [stripe proof](stripe-barrier.md) gives a restricted
$\Omega(n^{3/2})$ gate bound **in both crossing problems** on
equal-length families. It allows arbitrary synthesis of each
entire row or column. The interface requires clean correctness
on every legal signed input to each batch. If each middle
frontier position is written only once, every internal choice
survives in the output. For a large family of inputs many of
those choices spread over exponentially many labels. A joint
circuit must still create that support. The argument survives
a small constant fraction of repeated positions.

A $2\times2$ square is the first place two histories can meet.
The [dense calculation](../../../experiments/fused_frontier.py) gives
maximum probability differences $4/81$ in a panel and $1/54$
in a grid between the actual product and squaring each local
matrix first. Interference is real. Its mere presence is
insufficient for a power saving.

The [thin-tile proof](thin-tiles.md) allows arbitrary positive
run lengths. On a $t\times t$ family with $n=\Theta(t^2)$,
batches containing no $(d+1)\times(d+1)$ square require
$\Omega(n^{3/2}/d^2)$ gates when $d^2\log t=o(t)$. Here $d$
measures thickness, and the other side may be arbitrarily long.
A phase average bounds the contribution of interfering histories.
In particular even subpolynomial thickness fails to give a fixed
power improvement in this model.

These statements rely on the complete legal sector **at every
batch boundary**. The harder positive-spacing example also uses
interleaved long and short runs. The QFT can exploit its saved
irrep indices, keep work between batches, change representation,
or synthesize a growing square jointly. None of the above rules
out those possibilities.

## 4. A sufficient saving, including all recursive scales

Here is one precise target. It is stronger than necessary. For
the public run rectangles of both constructions, suppose that
for some fixed $0<\delta<1/2$ one can implement a whole band
pair of area $A$ in
$$
 \widetilde O\left(\sqrt n\,(1+A)^{1-\delta}
                                  + b n^{1/4}\right).        \tag{1}
$$
Require this for all relevant aspect ratios, padded lengths,
phases, adjoints and reference systems with clean error. The
open grid has two nonempty incoming edges and consumes its
matching bits. It can scan the outer path once in
$\widetilde O(n)$ at full size. The fixed exchange must also
work on short intervals with their actual box coordinates.
There is no ambient scan in a short panel and no extra recursive
extraction in (1). Only the carrier promises actually used by
the enclosing algorithms are needed. Include the cost of making
and erasing the input representation. For $\ell\ge6$, a scan
of the $O(b^{1+1/\ell})$-entry table fits $b n^{1/4}$.

Set
$$
 a=(1+1/\ell)(1-\delta)<1,\qquad q=1+\gamma,\quad 0<\gamma<1,
 \qquad \alpha=\max\left\{\frac14,\frac{2-q}{2(2-a)}\right\},
 \qquad p=\alpha+q .
$$
The inequality $a<1$ is achieved by choosing a sufficiently
large **fixed** $\ell$. For small enough positive $\gamma$,
$p<3/2$. The one-level preparation would work with $1/3$
in place of $1/4$ whenever the remaining costs obey that variant
of (1).

The direct adjacent-generator circuit costs $\widetilde O(b^2)$
for a panel and makes no recursive calls. Choose it by public
size when $b^2\le\sqrt n\, b^a$ and use the fused band
construction otherwise. The resulting additive term is bounded by
$$
 b n^{1/4}+\min(b^2,\sqrt n\, b^a)
       \le 2 n^\alpha b^q.                                  \tag{2}
$$
Indeed the minimum is at most the geometric interpolation with
weight $(2-q)/(2-a)$ on the second term. The crossover is
$b=n^{1/(2(2-a))}$. This step is needed because $b$ can be much
smaller than $n$ during the action recursion.

For completeness, use the child counts in
[the simultaneous induction](band-routing.md), with one
common logarithmic accuracy budget. In units of $D n^\alpha b^q$
give the panel, gather and action budgets $\beta^2 c_0,\beta c_0,c_0$
respectively, and give the full transform budget $D b^p$.
Here $D$ includes the shared logarithmic power,
$\beta=(1-2^{1-q})/8$, $C$ bounds the call coefficients
independently of $M$, and $c_0=1/(16C)$. The normalized
fractions of the respective budgets consumed by recursive calls
in the panel and full transform are at most
$$
 \frac C{\beta^2}\left(M^{1-q}
       +c_0^{-1}M^{1-p}(b/n)^\alpha\right),\qquad
 C2^\alpha c_0+C(2^\alpha c_0 M^{1-q}+M^{1-p}).
$$
The $2^\alpha$ allows the ambient padding of isolated frontier
words. Take $M$ large after fixing the powers. Both bounds are
then strictly below one. For the gather and action the two
children have total fraction at most $1-(1-2^{1-q})/2$ by
convexity for integer splits with smaller fraction at least
$1/4$. The additional calls cost at most $\beta$ and $2\beta$.
Thus there is slack for (2) in the same order of induction.
The [error accounting](five-thirds-audit.md) uses one local
tolerance for all levels. The hypothesis includes this precision
and excludes amplification around recursive calls.

**Example.** Suppose $\delta=1/4$. A balanced square of $r$ runs
per side in ambient size $\Theta(r^2)$ would need a cost of order
$\widetilde O(r^{5/2})$ in (1), down from $\widetilde O(r^3)$.
With $\ell=15$ and $\gamma=1/25$ the resulting exponents are
$$
 a=4/5,\qquad \alpha=2/5,\qquad q=26/25,\qquad p=36/25=1.44 .
$$
The [exact recurrence calculation](../../../experiments/fusion_budget.py)
gives a sufficient $M=2^{750}$ using conservative constants. This
is an existence calculation. It certifies no rectangle circuit.
In the limit of large fixed $\ell$ and small fixed $\gamma$,
the sufficient exponent approaches $1+1/(2(1+\delta))$ from above.

## 5. Where to look next

There are two useful tests for a new algorithm.

1. **A growing balanced square.** The
   [elongated-band reduction](skinny-bands.md) orders the
   two axes oppositely to bound the heights or widths on the
   ideal carrier image. A virtual signed-color induction
   expresses long panel exchanges using open growth rectangles.
   Under its hypotheses a subcubic balanced open rectangle
   suffices for a power saving in the full grid's local work
   and on long panels. The [partial-cut check](../../../experiments/color_cut.py)
   verifies that the right action mixes the processed skew word
   and the pending colors with the required signs. The cost
   of the square transform remains open.
2. **A short skew interval.** At $b\asymp\sqrt n$ the putative
   budget is $b^{2\alpha+q}$ with $2\alpha+q=2p-q<2$.
   A separate quadratic action for each of $\Theta(n/b)$
   intervals at that depth already costs order $n^{3/2}$.
   A staircase with $b$ widely spaced addable boxes gives a
   concrete test. The [rounded cut](skew-uniform.md#9-a-different-bound-that-closes-the-short-interval-gap)
   now covers this scale under the local circuit assumptions.

The remaining sufficient target is a [balanced open rectangle
with rounded exterior shapes](rounded-target.md). This
reduction still permits both old chains and a coherent table of
unknown hits. The $1.44$ example in §4 uses stronger hypotheses.
