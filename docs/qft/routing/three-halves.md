# Reaching three halves for the unrestricted Young transform

15 December 2026. **Recurrence and circuit interfaces.** The
[finite-gate theorem draft](finite-resources.md) supplies constructions
for the interfaces below, gives an explicit choice of slab count and
tracks precision, live qubits and error through the full recursion.
This note develops the underlying width-sensitive bound. In the real Young
orthogonal basis, use the convention
$$
 \langle \lambda,P,Q|F_n|g\rangle
    =\sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}.
$$
Write $F(n)$ for the cost of the size-controlled transform through
$n$, including its inverse. Write $P_N(b)$ for the cost of applying
a permutation, supplied coherently, to $b$ consecutive letters of a
standard tableau. The exterior tableau and all copy registers are
spectators. For the area convention in §3, the proposed bounds are
$$
 \boxed{\displaystyle F(n)=\widetilde O(n^{3/2}),\qquad
 P_N(b)=\widetilde O\left(\min\{b^2,\,N^{3/10}b^{6/5}\}\right).} \tag{1}
$$
Both counts use bounded-arity gates, without free indexed memory.
The tildes hide **fixed** powers of the logarithms of size and inverse
error. Clean error means vector norm on the promised input subspace,
including all work registers and an arbitrary reference system.
The first estimate removes the superpolylogarithmic factor of the
[growing-band bound](growing-bands.md). A fixed saving below
$3/2$ for unrestricted inputs remains open.

**Circuit dependencies.** The following are the interfaces charged in
the proof. Each must preserve amplitudes and phases on coherent inputs.

| Operation | Required cost or identity |
| --- | --- |
| [Mixed open cell](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary) | $\widetilde O(\sqrt N)$ for area at most $N$, including the pending matching bit and three compact boundary vertices |
| [Mixed ribbon exchange](../induction/routing.md#local-cost-of-a-mixed-exchange) | $\widetilde O(1+c_1+c_2)$ for runs with $c_1,c_2$ interval records, using the [exterior compiler](../compiler/exterior-compiler.md) |
| [Signed-run conversion](../induction/routing.md#2-what-travels-with-a-run) | $\widetilde O(h(1+c))$ for length cap $h$ and chain cap $c$, by successive one-box operations |
| [Carrier transfer](band-routing.md#1-interfaces-and-reseeding) | A constant number of smaller controlled actions and Fourier transforms per transfer, counted in (6), plus reversible routing |

The proof uses the [cut identity](skew-uniform.md#91-canceling-a-prefix-of-the-color-induction)
and [endpoint construction](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes).
The spin simulation, the faster signed-run preparation and a
subcubic balanced rectangle are independent of this derivation.
The component tests in §5 leave end-to-end compilation open.

## 1. Where the previous exponent loss went

In a mixed grid the dyadic bands already cost only
$\widetilde O(n^{3/2})$ *at one level*. The issue was that a
panel of width $b$ could cost $\sqrt N\, b$ at each much smaller
scale in the same ambient shape. Recursive extraction needs several
calls per chunk, so a linear budget in $b$ cannot absorb them.
We gain a factor $(b/N)^{1/5}$ in this panel cost. This makes
the width exponent strictly larger than one **at fixed ambient
size**, while retaining total degree $3/2$.

The [binary refinement](skew-uniform.md#10-binary-refinement-of-the-rounded-endpoint)
improves the second term in (1) to
$\widetilde O(N^{1/4}b^{5/4})$. The single rounding below suffices
for the unrestricted bound and uses a uniform cap through both
auxiliary sweeps.

There is a second issue. Growing the number of bands increases
the number of changes of index. We do every repeated change on
smaller slabs. This keeps every logarithm in the additive work or
in a contractive coefficient. No per-depth logarithmic multiplier
appears in (1).

## 2. A uniform public layout

Fix one sufficiently large constant $M$. At a node of width $b$ put
$$
 t=1+\lceil\log_2(2b)\rceil,\qquad w=\lfloor b/M\rfloor,\qquad
 J=t^{30},\qquad u=\lceil w/J\rceil.                           \tag{2}
$$
Use fixed-size base circuits below a threshold so that whenever these
definitions are used $w\ge 2$, $u\le w$, and
$4\sqrt{2w}\le u$. Such a threshold exists independently of the
ambient size and precision, since $\sqrt w/t^{30}$ tends to infinity.
All sizes in (2) are public. An H run carries the trivial character
of its symmetric group and a V run carries the sign character.
Their normalized tableau vectors are indexed by horizontal and
vertical strips respectively.

Split each panel, or each grid axis, into consecutive chunks of
cap $w$. There are $O(M)$ chunks. Extract and save the shape and
standard index of each chunk and supply a prescribed standard index
in the same copy of that irrep. Divide its
straight shape by complete row bands
$$
        2^j\le i<2^{j+1},\qquad j=0,\ldots,\lfloor\log_2 w\rfloor .
$$
Band $j$ has horizontal run count at most $H_j=2^j$ and vertical
count at most $V_j=\lfloor w/2^j\rfloor$. Thus $H_j V_k\le w$
for $j\le k$. The labels of each band are consecutive.

Inside each band subdivide by **complete columns** if $H_j\le V_j$,
and by complete rows otherwise. Greedily pack consecutive columns
or rows in slabs of cap $u$. Items have length at most $\sqrt w$,
so all slabs except the last have size greater than $u/2$ and
$2J+1$ public slots suffice. Each slab is a translated straight
diagram. Filling each slab with its interval of labels in order,
with any standard filling inside it, gives a standard index of
the chunk. Use these actual indices in the initial chunk transfer
so no separate width-$w$ band work is needed. The carrier identity
[for extraction](band-routing.md#1-interfaces-and-reseeding)
then changes the seed of each slab between its row and column
readings using one extraction and its inverse at cap $u$. Translation
adds a constant to the contents of all slab cells, so the adjacent
Young matrices are those of the straight slab. This checks the
carrier hypothesis for every slab. Stable transport preserves its
copy, including the phase, by intertwining.

Both the number of H or V runs and their total public length
caps grow by at most $O(J)$ compared with the original bounds
using harmonic padding $\lfloor w/i\rfloor$ for run $i$ in each
slab. The sum of caps per band is $\widetilde O(w)$. Compute
offsets from saved shapes and the public order. Empty slots have
the same wires. Reversibly gather and scatter active records by
sorting, expanding the signed sector before changing indices.

**Primary schedule.** There is no grouping permutation at this
level. Exchange the two lists of bands by stable adjacent band
crossings in a panel. In the full grid keep both original lists
and process their band rectangles in northwest order. At every
encounter change only the participating slabs to the prescribed
orientations. Return them to their default indices afterwards.
Each slab has constant reach at such a cut in the grid. The
[whole-band cut action](band-grid.md#action-of-a-whole-band-at-a-cut)
applies verbatim to a consecutive slab. It acts by the induced rank
permutation on the exposed skew word and relabels all pending
endpoints. The cut map intertwines this action with the corresponding
action after the encounter. Thus each change of index commutes
through the encounter and cancels its inverse on the far side,
even in a superposition of copies. The same reasoning applies to
stable panel exchanges. At the end restore the chunks.
The initial and final chunk transfers are the only calls at cap
$w$, and there is no whole-word unsort in the grid.

The number of primary encounters is $O(M^2 t^2)$. For the **full
grid** always use H at the smaller index and V at the other, with
a public tie break. Per encounter there are $O(J^2 w)$ opposite
sign cells at $\widetilde O(\sqrt b)$ each since the full grid's
own ambient size is $b$. The ordinary frontier conversions cost
$\widetilde O(b^{3/2})$ or less per encounter by harmonic padding.
A full scan per encounter or reseed fits. The total nonrecursive
grid work is therefore $\widetilde O_M(b^{3/2})$. We next prove
the stronger width-sensitive bound needed for its child actions.

## 3. A panel at every ambient scale

For an input of actual tableau area $m\ge b$, take $N\ge m+b$.
This reserves up to $b$ cells for padding during the recursion.
The full transform at size $n$ uses $N=2n$ for its child actions.
Write $r=b/N$ and choose scales
$$
 L=\sqrt N\,r^{2/5},\qquad
 W=\sqrt N\,r^{-1/5},\qquad
 Z=\sqrt N\,r^{1/5}.                                         \tag{3}
$$
The equalities below use real scales. Round register capacities up
and compare integer powers for all decisions. If $b^8\le N^3$ use
direct adjacent actions.
Then $b^2\le bZ$. In the remaining range
$$
 W/L\le Z,\qquad N/W=Z,\qquad \sqrt{bW/L}=Z,\qquad
 L\sqrt N\le b Z,\qquad \sqrt N\, L=Z^2,\qquad b\le Z^2.       \tag{4}
$$
The first and fourth inequalities are equalities at $b=N^{3/8}$.
Here $Z\ge N^{3/8}$.

Consider a primary encounter $j\le k$ with the roles of the two
panels interchangeable. Use the **unslabbed** public $H_j,V_k$
for the tests.

* If $V_k\ge Z$, use H on both bands. Their H run counts before
  slab factors are at most $w/Z$ since $H_j\le H_k$ and $H_kV_k\le w$.
* Otherwise if $H_j\ge Z$, use V on both and transpose the whole
  encounter. The V counts before slab factors are at most $w/Z$.
  Include the parity of the change of tableau gauge at both ends
  and the sign of the stable permutation.
* If neither, use H on $j$ and V on $k$. The two counts are at
  most $Z$ before slab factors.

**Conversion without a faster preparation hypothesis.** Before
compressing the chosen orientations, split each public run into
consecutive pieces of capacity at most $\lceil Z\rceil$. This
adds at most $\widetilde O(b/Z)$ run slots, since a run of cap
$h$ needs at most $1+h/Z$ pieces. The labels within each piece
still carry the restricted character. Use the original
[elementary signed preparation](../induction/routing.md#2-what-travels-with-a-run)
on the pieces. This costs at most their total padded length times
$\widetilde O(Z)$ by the bound on the number of chains within a
piece. The longer run can be in a superposition of piece chains.
Do not keep copies of those chains. Expand the pieces back into
ordinary words after the encounter. The overall permutation
preserves the order within every band and therefore restores
the original larger-run character. This subdivision changes no
carrier and invokes no extraction.

The mixed case now has $\widetilde O(Z)$ runs on each side by
$b/Z\le Z$. A mixed exchange of piece caps $h,k$ costs
$\widetilde O(1+h+k)$ by the [local ribbon formula](../induction/routing.md#local-cost-of-a-mixed-exchange).
Summing over pairs costs $\widetilde O(bZ)$ using the two total
capacity bounds. In the two same-sign cases there are
$\widetilde O(b/Z)$ runs altogether. We use a different operation
on those cases.

### 3.1. Same-sign exchange using only a virtual suffix

Work in the horizontal case. Use the
[cut identity and sign](skew-uniform.md#91-canceling-a-prefix-of-the-color-induction)
on the two bands of total length $d\le 2w$. At outer shape $\mu$
let $l=\lceil L\rceil$ and supply the virtual left chain ending at
$\mu$ with prefix $\lambda_i=l\lfloor\mu_i/l\rfloor$ followed by
the $l$ vertical steps through the shapes
$\min(\mu_i,\lambda_i+s)$, $1\le s\le l$. Each step is a
**normalized signed strip**, even when it spans several columns.
Write $U=VP$ for the induced transform split after this prefix.
Its right permutation acts as
$$
               U R(g)U^\dagger=V R_{\rm cut}(g)V^\dagger .
$$
The pending slots at the cut are the suffix colors. The remaining
slots form a skew word ending at $\lambda$. Transport the pending
table columns with their runs, multiply by
$(-1)^{\sum_i n_{iX}n_{iY}}$ for the numbers of pending hits of
each vertical color $i$ in the two bands $X,Y$, and stably exchange
the two **active** subsequences. This phase counts exactly the
inversions of equal negative colors. The hit table determines
the active length of each run. Retain the intervening old suffix
chain. The virtual left vector is restored by intertwining, without
any test on the intermediate whole shape. The prefix transform
$P$ is never executed.

If only physical cells are supplied, reconstruct endpoints as in
[the rounded endpoint proof](skew-uniform.md#92-a-rounded-endpoint-and-all-possible-active-subshapes).
Fill an unchanged gap by the next changed row's outer length or zero
at the bottom. This preserves the interval and does not increase
area. The cell set survives the exchange. Compressed endpoint
reconstruction and the strip list cost
$\widetilde O(b+l\sqrt N)=\widetilde O(bZ)$ by (4). The mixed
sweeps of $V^\dagger,V$ use $l$ virtual runs against
$\widetilde O(b/Z)$ real runs. A virtual strip may be very long,
but uses only $O(\sqrt N)$ changed intervals. Use the compact
mixed open cell, touching only its three adjacent vertices and
table bit at $\widetilde O(\sqrt N)$ gates. Thus the sweeps cost
$\widetilde O(\sqrt N L b/Z)=\widetilde O(bZ)$.
For an empty word skip the action by a masked identity.

### 3.2. Paying for the active panel

Every active intermediate shape $\theta$ sits inside $\lambda$
within $b$ deletions. Long rows of $\lambda$ above length $W$
number at most $N/W$. The shorter positive lengths form at most
$W/l$ plateaus. With $d_i$ deletions in a plateau, at most
$1+\sqrt{2d_i}$ different lengths remain, since $a$ lengths
require at least $\binom a2$ deletions. Consequently its total
number of corners is bounded by
$$
      N/W+W/l+\sqrt{2bW/l}=O(Z).                              \tag{5}
$$
This holds at every ordering of the active letters, including
those reached by changing a carrier index. It does not rely on a
typical shape or average over tableaux.

Expand just the active words and apply **one level** of the
[grouped panel schedule](band-routing.md#3-a-panel-schedule-with-linearly-many-reseedings)
to them, with chunk cap $u$ and ordinary dyadic bands, without
further slabs. There are $O(J)$ chunks. Keep the two active
lengths as controls recovered from the pending table. Mixed ribbon
exchanges cost $\widetilde O(Z)$ by (5), since a horizontal strip
changes at most one row per plateau plus a new row, and likewise
after transpose. Each pair of secondary bands uses at most $u$
crossings. The total is $\widetilde O(J^2 u Z)=\widetilde O(bZ)$.
Elementary signed conversions fit the same bound by (5) and
harmonic padding. No expanded word is left behind.

The secondary panel uses at most $O(J t^3)$ calls of each kind
$P_N(u),F(u)$. Indeed there are $O(t^2)$ grouped stages of at
most $O(Jt)$ bands, including collection, exchange, return and
resets. Seed each participating band at most once per stage.
Doing a separate extraction at each secondary pair would cost
an extra factor of $J$. It is essential that these stages group
the bands. The elementary swaps between bands within a stage
need no such extractions.

## 4. Closing the recursive cost without an exponent loss

Write $B_N,U_N,P_N$ for panel, even-odd gather and arbitrary
action. The full-grid node has its own size $b$ and uses $N=2b$
in action calls. The joint **child** bound for $B_N(b)$ and
$F(b)$, with an absolute $C$, is
$$
 CM\left(P_N(w)+F(w)\right)
 + C M^2 t^5 J\left(P_N(u)+F(u)\right).                        \tag{6}
$$
The first coefficient counts only the initial and final transfers
of $O(M)$ chunks. Each of the $O(M^2 t^2)$ primary encounters
requires $O(J)$ slab transfers and at most one secondary grouped
panel with $O(Jt^3)$ transfers. Multiplying gives the second
coefficient. The full grid uses only the slab transfers at this
level and has zero whole-word calls.
All conditional group elements and their inverses are data on
the same registers. As in the original grid use the active rank
permutation plus the classical exterior permutation on a cut.
A supported action can use a surrounding window or temporarily
pad an isolated active word by at most the child width $v$.
For parent area at most $N-b$, $v\le b/2$ gives area at most
$N-v$. Erase the padding before any corner-restricted crossing.
Within the grid area $b$ and cap $2b$ give the same reserve.
No ambient growth compounds in the recursion.

Give the first three operations budgets
$$
  A(\gamma^2,\gamma,1)\, N^{3/10} b^{6/5} D^a,\qquad
  \gamma=1/256 ,
$$
and the full transform $A b^{3/2} D^a$. Here $D$ is one common
working logarithm at the root. All additive costs above have
some common fixed power $a$ because $J=t^{30}$, all extra
stage counts are fixed polynomials in $J,t$, and none of
the local primitives needs recursive extraction. In either
budget the fraction spent in (6) is at most
$$
 C'\gamma^{-2}\left(M^{-1/5}
                + M^{4/5}t^5 J^{-1/5}\right)
 = C'\gamma^{-2}\left(M^{-1/5}+ M^{4/5}/t\right).              \tag{7}
$$
For a child of cap $v\le b$, the relative cost of an action in
units of $A N^{3/10}b^{6/5}D^a$ is $(v/b)^{6/5}$. For a Fourier
child it is $(v/b)^{6/5}(v/N)^{3/10}$, which is no larger. Hence
$w\le b/M$ and $u\le2b/(MJ)$ give (7) for the panel after allowing
for its smaller coefficient $\gamma^2$. In a full-grid parent,
$N=2b$ costs at most an additional fixed factor $2^{3/10}$,
absorbed in $C'$. Fix $M$ so the first term costs at most $1/8$, then
raise the fixed base threshold so the second costs at most
$1/8$ too. The construction is asymptotic and these constants
need not be practical.

Use [the two bisections](band-routing.md#4-controlled-action-and-the-full-transform-recurrence)
for $U_N,P_N$. Each has a sum of relative child costs
$x^{6/5}+(1-x)^{6/5}$ with $x\in[1/4,3/4]$ above the bases.
It is at most $(3/4)^{1/5}<19/20$. The gather spends at most
$\gamma$ more for its panel, the action at most $2\gamma$ for
two gathers. Increase $A$ to cover every additive term and the
fixed bases. The small-$b$ direct option is used only for actions,
panels and gathers when $b^8\le N^3$. A full transform uses its
own grid or a fixed base. Induct at each width in order of
panel, gather, arbitrary action, full transform, for every
admissible ambient cap. This proves (1) under the cited local
assumptions.

At root cap $N_0$ use $D=\lceil\log_2((N_0+2)/\tau)\rceil$
for a local clean tolerance $\tau=(\epsilon/(C_0(N_0+2)))^c$.
The number of local invocations is at most the polynomial gate
bound with this $D$. Large fixed $c,C_0$ suffice for telescoping
on ideal prefixes, with adjoints on their promised images.
This is the [one-budget convention](five-thirds-audit.md)
including local amplification, reversals, arithmetic and rotation
synthesis. None of the recursive extractions occurs inside a
local amplified primitive. Additive work can be padded by public
capacities depending on $b,N$ and the root precision. No
logarithm in (7) is paid once per descendant gate.

## 5. Checks and the remaining issue

[Schedule tests](../../../tests/test_three_halves.py) check the critical
cutoffs, dyadic capacities, slab layouts, corner bounds and
contractive factors with integer or rational arithmetic. The
[cut tests](../../../tests/test_skew_uniform.py) separately compare the
signed suffix calculation with the Young matrices, including
off-seed leakage. The [original grid](../../../tests/test_band_grid.py)
tests the local open-boundary and extraction identities.

At $b$ comparable to $N$ the saving $(b/N)^{1/5}$ is constant.
The full grid still pays $\Theta(\sqrt n)$ per padded mixed cell
with a linear number of cells up to logarithms. The
[conditional reduction](skew-uniform.md#95-conditional-consequence-for-the-full-qft)
isolates the remaining sufficient target, a genuinely subcubic
balanced open-star rectangle in the side length. The
[complement construction](open-window.md) covers dense
near-saturated margins. [Rounding the open rectangle](open-round.md)
further improves that cost. The [two-endpoint reduction](rounded-target.md)
shows that it suffices to handle exterior shapes with at most
$O(K^\xi)$ corners for any one fixed $\xi>0$ in the stated range.
Half-filled inputs with two large active boundaries remain outside
the current power-saving guarantee.
