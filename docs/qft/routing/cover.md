# Paying for a row and column cover throughout the staircase recursion

The [three-halves algorithm](slab-free.md) budgets up to $\sqrt n$
modes per crossing. One can replace this with a bound on how many
rows and columns together cover the **moving cells**. This applies
to the interior crossings and all recursive calls. Even for a skew
interval the bound ignores how far the cells are from the origin.

For a skew diagram $A$ let $c(A)$ be the least number of rows and
columns whose union contains $A$. They can be nonconsecutive. For
a straight diagram,
$$
       c(\lambda)=\min_{i\ge0}(i+\lambda_{i+1}).
$$
Indeed after choosing $i$ rows, some one of the first $i+1$
remains, and choosing the first $i$ attains the bound. Every shape
of Durfee size $r$ has $r\le c\le2r$. The number of positive
plateaus is at most $c$.

Here are two proposed bounded-arity circuits, with a public cover cap
$d\ge1$. Neither needs the cover itself or a measurement of a shape.

* The full two-index inverse Young transform on the span of labels
  with $c(\lambda)\le d$ at size $n$, and the forward map on its
  preimage. Both indices and all multiplicities are unrestricted.
* The action of a supplied permutation on a skew interval of $n$
  letters with $c(A)\le d$, with an arbitrary inner diagram and
  arbitrary coherent order. All cell coordinates are explicit.

Use $N=2n$ in the first case and twice a cap on the outer area in
the second. The following common cost holds under the circuit
hypotheses of [binary refinement](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint).
For $1\le d\le\sqrt N$, put
$$
  b_0=\max(d,d^4/N),\qquad X=\max(1,n/b_0),\qquad
  S(X)=\exp\!\left(O\big(\sqrt{\log(2X)\log\log(4X)}\big)\right).
$$
The gate bound is
$$
              \boxed{\ \widetilde O(n d\,S(X))\ }.                 \tag{1}
$$
The tilde hides fixed powers of $\log((N+2)/\epsilon)$ at clean
isometry error $\epsilon$, including entangled references. In the
skew action one may instead use $b_0=d$ and the direct action at
the leaves, removing dependence on the ambient area except in
logarithms. At $d>\sqrt N$ use the unrestricted bounds.

For the Fourier circuit $X\le\max(1,2(n/d^2)^2)$. Thus the bound
improves on the unrestricted three-halves budget by a power for
every $d\le n^{1/2-\delta}$ with fixed $\delta>0$. At $d=n^{1/4}$
it gives $n^{5/4+o(1)}$ in place of the $n^{3/2}$ budgets from
both [hook recursion](../growth/hook-recursion.md) and the general
circuit, at inverse-polynomial error. One can still use hook
recursion with both hook parameters $d$ for polylogarithmic $d$.
The same Fourier bound applies to the [signed word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
with $d$ positive and negative symbols in total. Its normalized
within-symbol permutation embedding uses sorted uniform digits and
its entire Fourier output lies on the stated hook by Pieri. Compress
its image strips by [quasilinear conversion](../induction/strip-fast.md)
at harmonic length caps.

This leaves a genuine gap. On a square the cover has size $\sqrt n$.
For a skew word even $n$ scattered isolated cells can require $n$
different lines. Formula (1) is a circuit on a promised space.
It gives no procedure for projecting an unknown input onto that space.

## 1. Why a cover survives a change of representation

**Skew restriction.** Suppose the cells of $\mu/\kappa$ are covered
by $a$ rows and $b$ columns. Every constituent $[\nu]$ of its skew
action obeys $\nu_{a+1}\le b$. It suffices to use the
[Littlewood–Richardson tableau rule](https://www.symmetricfunctions.com/littlewoodRichardson.htm)
for the multiplicity $c^\mu_{\kappa,\nu}$, reading rows right to
left from top to bottom. We use it only to prove support.

Start with counter $i=1$ and track the number of entries equal to
$i$ read so far. At each selected row advance from $i$ to $i+1$.
The tracked count after that row is at most its value before it.
All $i+1$ entries in the row come before its $i$ entries, and
the word is ballot. At an unselected row charge each increase
to its column, necessarily one of the $b$ selected columns.
No column can be charged twice. Between two such entries separated
by $k$ row steps the tracked index increases by at most $k-1$,
whereas the entries increase by at least $k$ by column strictness
and contiguity. The final tracked count is $\nu_{a+1}$, proving
the assertion. Empty selected rows may be omitted.

**Restriction at an arbitrary cut.** Let $U_I$ be the
[singleton transform to an order ideal](band-grid.md#2-the-uncompressed-boundary-of-a-partial-transform).
For every Fourier label $(\lambda,P,Q)$ all path vertices in
$U_I F_n^\dagger|\lambda,P,Q\rangle$ are subdiagrams of $\lambda$.
Indeed undo the complement of $I$ starting at the full grid.
Each inverse corner either passes a flat step or introduces a
new northwest shape contained in both neighbors. This proves the
claim on every legal reverse path.

For the forward schedule this is a statement about the state at
each cut. A particular input permutation history need not obey it.
All saved-index branches, turns, grouping permutations and
restorations on a common-reach band act, pulled back through $U_I$,
by the left and right group algebras. This follows from the
[whole-band action](band-grid.md#action-of-a-whole-band-at-a-cut)
and [matrix-unit extraction](carrier-resources.md#2-what-is-called-by-an-extraction).
They preserve every full $\lambda$ sector. Keeping the controls of
those operations causes no change to the support statement. Within
a region the compressed state represents $U_I$ at the end of
each whole run pair by the signed placement identity. Projecting
onto the run boundaries or expanding a strip only uses paths
between those boundaries.

This addresses the two different children of an extraction.

* The whole group on a band of $v$ positions includes its pending
  positions. It acts in the restriction of the full representation
  to $S_v$, so each extracted shape is contained in $\lambda$ by
  ordinary branching after relabeling. In the skew action use the
  skew restriction argument on the actual interval instead. By
  orthogonality, just before the forward Fourier child the joint
  state belongs to the preimage of precisely those allowed labels.
  The inverse child receives those labels explicitly. This uses
  coherence of the entire extraction. An individual sampled group
  element would not meet the Fourier input promise.
* The supported permutation acts on the **old ranks** only, for
  each fixed subset and permutation. These letters are a skew
  subinterval of a path vertex, hence covered by the same lines.
  Within a panel, every ordering, ribbon crossing and further
  subinterval uses cells in the parent skew set. Its restriction
  on a contiguous group is a direct sum over fixed outside paths.
  The skew restriction argument therefore applies again.

Thus passing between the two types of frame preserves the same
cover bound. Appending fixed boxes on the first row to pad a
supported action costs at most **one** further line. Use
[gap completion](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes)
from the actual cell set when needed. This preserves their
coordinates. Along a branch each extraction edge shrinks the width
by at least two, with at most one additional full-width action
edge from a Fourier grid at any width. Reserve
$d_* = d+2\lceil\log_2(2n)\rceil+2$ lines once, including these
temporary extensions. The area reserve $N$ follows the
[usual padding rule](carrier-resources.md#2-what-is-called-by-an-extraction).
No padded cell persists across a return.

## 2. The circuit change

Use the staircase grid and the **ordinary** three-turn panel of
[the slab-free schedule](slab-free.md#3-stable-exchange-with-at-most-three-batches-per-chunk)
at every nonleaf. Omit all virtual suffixes at these nodes.
Use the same arity $M$ throughout. At width $b\ge M$ take
$w=\lfloor b/M\rfloor$.

In a grid the preceding argument bounds all plateau lists by
$d_*$. In the [open cell](../induction/local-circuits.md#one-open-cell)
the free columns occur only at descents and the other sites are
encoded as intervals. Use capacity $O(1+d_*)$ for all refinements,
including the one additional output mode. A single horizontal
extension of an allowed shape adds at most one to its hook
parameter by interlacing, and likewise for a vertical extension.
A constant enlargement covers candidates before any cancellation.
The moving vertex uses the same cap.

For a panel the inner shape may have many more corners. **Never
materialize it at ribbon crossings.** Any horizontal strip in a
set covered by $a$ rows and $b'$ columns occupies at most $a+b'$
rows. Outside the chosen rows there is at most one cell per
chosen column. The transposed bound holds for vertical strips.
This works for both orders of the crossing. The
[ribbon compiler](../induction/local-circuits.md#one-mixed-ribbon-exchange)
uses only these two lists, so $O(1+d_*)$ slots suffice even if
a single run has length comparable with the parent. In both frames
use reversible defaults for overflow outside the ideal support.
At a run use the smaller of its seed length and the record cap.

For clarity the cost polynomial in $M$ matters here. There are at
most $2M+2$ chunks per list. One pair of chunks contributes $O(w)$
mixed events by [linear volume](slab-free.md#4-linear-volume-in-each-schedule).
Each pair meets constantly often. There are $O(M)$ merges with
$O(b)$ conversion capacity apiece and a bounded number of full
grid regions. The [descriptor circuit](slab-free.md#5-routing-variable-schedules-with-ordinary-gates)
uses $O(Mb)$ events and records up to logarithms, with at most
$O(1+d_*)$ requests per event. The $O(M\log(2b))$ rank calls may
each scan $O(b)$ ordinary records. At arbitrary coherent run
lengths use rounded-down harmonic capacities in decreasing rank
and sorted joins for [strip conversion](../induction/strip-fast.md).
The local gate bound excluding children is
$\widetilde O(M^2 b d)$, allowing a spare factor $M$. No factor of
$\log b$ multiplies a child cost.

## 3. Arity and termination

Take an integer $\ell\ge4$, $q=1+1/\ell$ and
$M=(2^{20}\ell^3)^\ell$. Give each frame at width $b$ the common
weight
$$
             W(b)=bd(b/b_0)^{1/\ell}
$$
times the following coefficients for Fourier, action, gather and
panel respectively,
$$
                4,\qquad 1,\qquad (32\ell)^{-1},
                     \qquad (512\ell^2)^{-1}.
$$
Use the following leaves before expanding a frame.

* At $b\le b_0$ the unrestricted $b^{3/2}$ Fourier bound fits
  $W(b)$ since $b_0\le d^2$. When $b_0=d$ use $b^2$ adjacent
  gates for any action. Otherwise $N^{1/4} b^{5/4}\le W(b)$ by
  equality at $b_0$ and $q\le5/4$. Use the same unrestricted
  action for a gather or fixed panel. These are independent
  earlier circuits, with no call back into this recursion.
* At $b_0<b<M$ use a direct adjacent action or the direct
  successive-induction Fourier circuit. Even $b^{5/2}$ fits
  $M^2 W(b)$ here. For coherent lengths the direct circuit
  runs only the prefix specified by that length with controlled
  arithmetic and rotations.

In a turn the sum of $q$ powers of capacities $\lfloor w/r\rfloor$
is bounded by $(1+\ell)w^q$. In the ordinary panel charge
$4+6(1+\ell)$ per chunk for each child type. In the grid charge
$4+2(1+\ell)$ and two whole-word actions. The child-to-parent
ratios are respectively bounded by
$$
 \begin{aligned}
  &512\ell^2\,5(4+6(1+\ell))(1+2/M)M^{-1/\ell},\\
  &1/2+(2\cdot5/4)(4+2(1+\ell))(1+1/M)M^{-1/\ell}.
 \end{aligned}
$$
Both are below $3/4$. The two
[bisections](../induction/routing.md#5-a-stable-gather-from-fixed-exchanges)
have largest part at most $0.51b$. Their split children use at
most $0.51^{1/\ell}\le1-1/(2\ell)$ of the weight. A gather
adds one smaller panel and an action adds two gathers, costing
at most $1/(16\ell)$ in either case. Thus the entire tree has
weight at most $4\ell$ times the root. All leaf charges and
local charges fit $\widetilde O(M^2\ell^2)$ times their weights.
One may always upper bound qubits by the input plus the total
gate count. This claim does not optimize workspace.

For $n\ge b_0$ choosing
$\ell=\max(4,\lceil\sqrt{\log(2X)/\log\log(4X)}\rceil)$ gives
$M^2\ell^3 X^{1/\ell}=S(X)$. Integer choices within a constant
factor suffice, using bit lengths. For $n<b_0$ use the first leaf.
The resulting public schedule has polynomially many calls and
gates apart from precision factors. Give the primitive calls
inverse-polynomial shares of the target error, counting a leaf as
one call with its own error rule. The hybrid on ideal prefixes
works for the support bounds in §1. The physical adjoint is
accurate on the ideal image by unitarity. This proves (1) under
the same primitive assumptions as the original algorithm.

[Reference tests](../../../tests/test_cover_routing.py) check
support at intermediate cuts, restrictions to selected subgroups,
the skew cover claim and the recursive charges separately.
