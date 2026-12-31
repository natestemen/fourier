# A growing number of marked points in quasilinear time

Take $n=m+k$ points. Use ordinary labels first and $k\ge1$ marked
labels last. The input is invariant under conjugation by $S_m$.
Starting at mark $i$, follow its outgoing arrows until reaching a
mark. Let $\ell_i$ be the number of ordinary points along this path.
The successor permutation of the marks is **arbitrary**. All remaining
ordinary points belong to closed cycles.

**Proposed bound.** For a public promise
$$
              k-1+\sum_{i=2}^k\ell_i\le B,
$$
the complete two-index transform has gate bound
$$
             \widetilde O\big(n+B(\sqrt n+k)\big).               \tag{1}
$$
In particular $k$ can grow on the order of $\sqrt n$, all paths
can contain one ordinary point, and the total remains quasilinear.
The first path can be arbitrarily long and the closed cycles are
unrestricted. At two marks [§6](#6-very-long-paths-and-the-closed-cycles)
allows either path to be the shorter one and gives quasilinear
cost when its length is $O(\sqrt n)$. The promise
allows superpositions of all the lengths, permutations and
cycle types. It also allows both skew tableaux to vary independently.

This is a circuit argument using the [one-point circuit](word-mark.md),
[time-cut induction](../induction/time-cuts.md) and
[paired tableau preparation](../growth/sparse-tableau.md). Those
are research proposals. The new ingredient is a unitary step with
a **common, unexpanded ordinary prefix**. Its incoming copies can
start on a removable corner as well as the usual star. This
changes the initialization and the root of the time-cut circuit.

The [sufficient marks-last family](mark-order.md) uses linearly
many marks with lengths zero and one. Its parameter $B$ is linear.
The new bound is quadratic there. It gives no exponent improvement
for unrestricted $S_n$.

## 1. Orbit and Fourier registers

Write $H_{m,k}$ for this invariant space. An orbit basis consists of
the lengths $\ell$, the successor permutation $\sigma$ and the closed
cycle counts $\rho$. The orbit size is $m!/z_\rho$. Its unit vector
is the uniform sum. The conversion uses a uniform permutation of
the ordinary points, putting the prescribed initial segments on
the marked paths and the rest on cycles. Only the closed cycles
require erasure of rotations and ordering of equal lengths. To
extract paths cut after the marks, list-rank the resulting chains
and use [ordinary cycle compression](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
on the rest. These are reversible sorted joins with quasilinear
overhead, in either direction.

By restriction and Schur orthogonality an orthonormal basis for
the Fourier output is
$$
       |\mu,P,Q\rangle
       =d_\mu^{-1/2}\sum_{S\in{\rm SYT}(\mu)}
                     |\lambda,SP,SQ\rangle ,                   \tag{2}
$$
where $|\mu|=m$ and $P,Q$ are independent saturated paths of
length $k$ from $\mu$ to the same $\lambda$. We manipulate only
$\mu,P,Q$ until the final expansion. The shape uses corner lists
or Frobenius coordinates. A path uses one content per step. All
corner lists have length $O(\sqrt n)$.

## 2. Removing a point costs one branch label

For $k\ge2$ write $t_i=(i,i+1,\ldots,n)$, with $t_n=1$.
Permutations act from right to left. We decompose
$$
        H_{m,k}\ \simeq\
          \bigoplus_{b=1}^k H_{m,k-1}
                \ \oplus\ H_{m-1,k},                           \tag{3}
$$
omitting the last summand when $m=0$. The selected mark is $n$.

* If $g(n)=m+b$ is marked, use branch $b$ and let
  $h=t_{m+b}^{-1}g$ on the first $n-1$ points. This drops an empty
  path. Delete the last entry from $\sigma$ and decrease targets
  above $b$ by one, in one-based mark order.
* Otherwise use branch zero. Conjugate so $g(n)=m$, and now put
  $h=t_m^{-1}g$ on the first $n-1$ points. The old ordinary label
  $m$ is promoted to the **first** mark. The child has $m-1$
  ordinary points. Changing the chosen conjugation only changes
  the representative of its orbit. In the child orbit move the
  promoted mark to the **last** place by cyclic relabeling.
  Then the outgoing lengths stay in their original order, with the
  last one decreased by one. All target ordinals decrease cyclically
  by one. Closed cycles are untouched. The rotation of the child
  is undone on **both** paths of (2) upon return, using $k-1$
  adjacent Young generators per path.

For instance, on branch zero the original mark $n$ points to $m$.
Deleting that arrow makes the label $m$ inherit its remaining path.
The old targets $m+1,\ldots,n$ become $m,\ldots,n-1$ before rotation.
This proves the ordinal rule, even when a path returns to its source.
For every fixed child orbit there are $m$ equally sized choices
of the original ordinary image. This factor accounts for the
normalization on branch zero. In particular the orbit-label change
itself is a bijection and has no probability factors.

Repeated removal reaches one mark after exactly
$k-1+\sum_{i=2}^k\ell_i$ steps. A branch symbol suffices to undo
each update on the compressed labels. The closed cycles can be
left on separate wires throughout this computation, using their
total size and zero padding. The list of at most $k$ targets and
lengths costs $\widetilde O(k)$ per step, with no scan of the
ordinary points.

## 3. Why an incoming corner is enough

Use the [one-box induction convention](../induction/time-cuts.md#1-one-induction-as-a-product-of-swaps).
On Fourier transforming $t_i h$ from transformed $h$ with left and
right tableaux $D,E$ of type $\alpha$, the new right tableau is
$E x$ for $\lambda=\alpha+x$. The left amplitudes at $D'$ are
$$
   \sqrt{\frac{d_\lambda}{n d_\alpha}}\,
                 \rho_\lambda(t_i)_{D',D x}.                    \tag{4}
$$
This follows by multiplying the two representation matrices and
using orthogonality on $S_{n-1}$. Denote the unitary from
$(i,D)$ to $(\lambda,D')$ at fixed $\alpha$ by $U_n$.

On a marked branch start at $\mu$, the common ordinary shape of
the child. Let its two paths be $w,R$ of length $k-1$. Run
ordinary induction starting its star after the first $b-1$
letters of $w$. Append the final extra box $x=\lambda/\alpha$
to $R$. Equation (4) acts wholly after the ordinary prefix.

On branch zero undo the cyclic relabeling. Write the child as
$(\beta,w,qR)$ with $|\beta|=m-1$, and put $\mu=\beta+q$.
The left path $w$ now has length $k$ and the right remainder $R$
has length $k-1$. The shape $\mu$ will be the output ordinary
shape. The first cell of the right path becomes an incoming
extra cell on the **left**. No explicit ordinary tableau is used.

To prove this, for $i\le m$ let $s_i=(i,\ldots,m)$. The physical
lift of the child averages $s_i t_m h s_i^{-1}=t_i h s_i^{-1}$
over $i$ with amplitudes $1/\sqrt m$. Right multiplication by
$s_i^{-1}$ applies $\rho_\mu(s_i)$ on the second tableau's first
$m$ cells, in the real convention. At the first $m$ stages the
joint state on the two prefixes, including the induction index, is
$$
 \frac1{\sqrt{m d_\beta}}
 \sum_{i=1}^m\sum_{S\in{\rm SYT}(\beta)}
                |i,S\rangle\otimes\rho_\mu(s_i)|S q\rangle .
$$
By (4) this is exactly $(U_m^\dagger\otimes I)\Phi_\mu$ in the
$\beta$ induction, where $\Phi_\mu=d_\mu^{-1/2}\sum_T|T,T\rangle$.
Thus the entire ordinary computation up to this point cancels.
The left prefix has the extra cell $q$ over $\beta$ and the two
ordinary indices are paired, independently of every other field.
This is why the single corner is sufficient, with positive phase
and no residual dimension factor.

For clarity, the remaining [streaming rule](../../../experiments/streaming_induction.py)
uses the orthogonal matrix
$$
 f_L(z)=\frac{\prod_{y\ {\rm removable}}(z-y)}
                {\prod_{x\ {\rm addable}}(z-x)},\quad
 A_L[x,*]=\sqrt{\operatorname{res}_{z=x}f_L},\quad
 A_L[x,y]=\frac{\sqrt{\operatorname{res}_{z=x} f_L}
                        \sqrt{-1/f_L'(y)}}{x-y}.                \tag{5}
$$
Carry the extra cell $q$ over the current original shape, initially
$\beta$. When an original letter $p$ arrives, add it to that
original shape, giving $L$. If $p\ne q$ emit $p$ without changing
the extra cell. If $p=q$ emit $x$ with column $A_L[:,q]$ and
replace the extra cell by $x$. On a marked branch the initial star
instead emits an extra cell by $A_L[:,*]$ before resuming the same
rule. The carried cell at the end is appended only to the right
path, since it has already been included in the left output.
The equality tests compare actual boxes, equivalently their
contents when both are addable to the same shape.

## 4. Implementing a merge in a sparse prefix budget

The target cost is $\widetilde O(\sqrt n+k)$, **including** the
incoming orthogonal columns for a superposition of both kinds of
branches. Doing a fresh scan of the whole corner list at every
streaming letter would lose the bound.

Fix $\mu$ and the right remainder $R$ from $\mu$ to $\alpha$.
These fields are spectators during the induction. If
$\mu\not\subseteq\alpha$, only branch zero can occur. The missing
cell is uniquely $q$, it is never hit, and both paths are produced
by the detour rule with no matrix call. This sector is identifiable
from the output since deleting the last right letter recovers
$\alpha$. Otherwise a promoted input necessarily hits $q$.

Use the vertices $(t,w')$, $0\le t<k$, of the ordinary
[time-cut circuit](../induction/time-cuts.md), with $w'$ now a path
of length $k-1$ from $\mu$ to $\alpha$. Its local space has coordinates
the addable cells of $L=\mu+w'[:t]$. The following initialization
is made before the time recursion.

* Branch $b$ starts at $(b-1,w)$ in the star column.
* For promotion find the first $q$ in $w$, say $w=a q d$.
  Start at $(|a|,a d)$ in the removable column $q$. The earlier
  detours emit precisely $a$. The path $a d$ is legal from $\mu$
  since the boxes of $a$ can be added before $q$ or after it.
  At this vertex $q$ is removable and has no occurrence in the
  prefix $a$.

These initial labels are bijective with the star columns and
the removable columns having **no prior occurrence** in the path.
For the converse, a removable box at a vertex whose content did
not occur in the prefix belongs to the base $\mu$. It remained
removable, so deleting it from $\mu$ and reinserting it at this
vertex recovers the unique promoted input. The other removable
columns have exactly one incoming edge. Indeed the inverse edge
moves the last matching occurrence in the prefix to its end.
Thus all initial data can be reversibly replaced by vertex and
column labels. There is no stored record of the branch.

At initialization compute the corner lists of $L$ by sorting the
base plus the edits from $a$ (or the indicated marked prefix).
Each edit has charges $2,-1,-1$ at its content and its two
neighbors for the order of $f_L$. Use the
[batched log potentials](../induction/time-cuts.md#3-moving-the-summary-without-reading-the-distant-rows)
to obtain all residues and inverse derivatives at once. Apply (5)
on the **joint** column space by the
[dyadic rectangle construction](../induction/time-cuts.md#5-applying-all-the-crossing-columns-in-near-linear-cost)
in singleton coordinates. The same disjoint rectangles apply to
all removable columns. Include the star as one extra normalized
rank-one term supported on its own column. This leaves
polylogarithmic block normalization. Amplify on the whole matrix.
The domain is orthogonal even when different branches start on
the same vertex. The work for $L$ is erased from the unchanged
vertex and base. All lists here have size $O(\sqrt n+k)$.

At a coordinate $x$ move the first future occurrence of that
content back to the current output position. The intervening
original letters are detours. This deposits the amplitude at
the later vertex in the corresponding removable column. If no
future occurrence exists the coordinate is terminal. The
[time-cut swaps](../induction/time-cuts.md#1-one-induction-as-a-product-of-swaps)
therefore apply unchanged. At a terminal vertex insert $x$ in
the path at the current position and append it to $R$. Its last
occurrence in the output left path specifies the vertex for the
inverse conversion. Repeated occurrences in earlier positions
cause no ambiguity.

There is one more change to the time-cut proof. At the root its
base function is $f_\mu$ instead of $1/z$. For the **root only**
also mark every addable and removable content of $\mu$ in the
spatial subdivision. The number of root records is then
$\widetilde O(\sqrt n+k)$. Every possible nonzero residue sits
in a singleton since edits only affect their content and its
neighbors. Initialize the near orders and regular logs by the
same batched computation. Far masses initially vanish. Once
either child takes over, coarsen to the marks of its own time
slice, keeping the moment summaries of the other regions as in
the original proof. The additional root marks are determined by
$\mu$ alone and do not change under any edge. The cost of the
first coarsening is charged to the root. Each subsequent node
of time length $h$ has just $\widetilde O(h)$ records. The
residue bounds and precision estimates there refer to the
ambient size $n$, so they still apply to a nonempty base. Thus
the two children together cost $\widetilde O(k)$, and the entire
merge costs $\widetilde O(\sqrt n+k)$. Coherent shorter paths
can use a public tree with unused times inactive, padding with
symbols outside the content range that cause no edits or edges.

## 5. Coherent schedule and the remaining scale problem

Use a stack of $B$ branch symbols with a blank value, pushing
from the original size downward. Stop when only one mark remains.
At the bottom call the one-mark transform **once** with the
current size, using capacities for $n$, and retain the compressed
form (2). There is no ordinary tableau preparation in the loop.
The size is recoverable from the branch stack until the first
active merge. The one-mark transform may use the original
[amplified sweep](word-mark.md#4-erasing-the-distinguished-content)
or the [smaller window circuit](mark-erase.md).

Visit the stack backwards in fixed order. At the slot for depth
$d$ the parent size is $n-d$ and the number of parent marks is
$k$ minus the number of marked-image branches at earlier depths.
These are known before consuming this slot. They can be maintained
by prefix counts computed on the initial stack. Erase each count
before discarding its last control, using the preceding prefix
count and branch. If the parent has one mark the slot is blank.
Otherwise implement the entire direct sum (3), which consumes
the branch and unifies different child sizes of the ordinary
prefix. No record of the total number of visits is left on the
output. The public loop length is $B$ even on a coherent input
whose paths finish at different times. Control on the parent
size and mark count is sufficient for blank handling.

Compute the two final tableaux from (2) once. Including the initial
orbit conversion, the cost is (1). Use clean errors at most a
sufficiently small inverse-polynomial share of the final tolerance.
The direct sums use the maximum error over spectator blocks and
the sequential hybrid bound includes inputs entangled with
outside systems. The adjoint is used on the image.

The [direct checks](../../../tests/test_mark_growth.py) compare the
entire transform on orbit bases with compressed traces of Young
matrices through six total points and four marks. They test promotion,
the rotations of both suffixes, the branch merge, corner initialization
and interference between different removal schedules. They use
dense matrices in place of the fast arithmetic of the time cuts.

At six total points the [recursive matrices](../../../experiments/mark_growth.py)
give the following double-precision discrepancies. The one-mark
base case here uses direct traces to isolate the new recurrence.
The tests also repeat the comparison with the inward sweeps
and normalized character matrix at the base.

| Marks | Matrix dimension | Largest absolute entry error | Operator error |
|---:|---:|---:|---:|
| 2 | 52 | $1.67\cdot10^{-16}$ | $4.22\cdot10^{-16}$ |
| 3 | 150 | $1.67\cdot10^{-16}$ | $5.61\cdot10^{-16}$ |
| 4 | 384 | $1.11\cdot10^{-16}$ | $5.49\cdot10^{-16}$ |

There are two different outstanding costs. For two long paths the
number of promotions can still be linear. For the isolated direct
links of the [marks-last reduction](mark-order.md), every path
is short, yet the sum of the lengths of the remaining tableau
records over all merges is quadratic. The present rule eliminates
the ordinary prefix scans inside a merge. Reusing the suffix
computation **between** merges is still necessary for that route.

## 6. Very long paths and the closed cycles

The number of ordinary points can overstate the size of the needed
corner lists. Fix the open data $(\ell,\sigma)$ and temporarily
express the closed cycle register in normalized character coordinates.
Suppose all its shapes $\nu$ have Durfee size at most $d$, uniformly
over open data. Then (1) sharpens to
$$
            \widetilde O\big(n+B(k+\min(\sqrt n,d+k))\big).
                                                                    \tag{6}
$$
This includes $d=0$ when there are no closed cycles. In particular
for polylogarithmically many marks and polylogarithmically many
closed cycles **all lengths** are allowed at quasilinear cost.
It also yields quasilinear cost for $k=O(n^{1/3})$, no closed cycles
and $B=O(n^{2/3})$, for example. These are input promises.

To see the bound, first set $\sigma=1$. A representative has
$k$ disjoint marked cycles of lengths $1+\ell_i$ and the remaining
permutation on the closed labels. On a fixed set of labels for
each of these cycles, averaging over their orders gives the **full
single-cycle class** on each set. This includes its mark since the
cycle can always be started at that point. Each class has Fourier
support on hooks by the ordinary Murnaghan–Nakayama rule, also
immediate from [one fermion hop](word-roof.md#1-the-continuous-circuit).
The closed register has type $\nu$ by assumption. Averaging over
assignments of ordinary labels conjugates the resulting group
algebra element and preserves its central support. There are
equally many assignments for all closed classes at that size,
since only the open lengths specify the required disjoint sets.
An arbitrary $\sigma$ is restored by left multiplication on the
marks, again preserving the total type.

Every constituent therefore occurs by outer induction from
$\nu$ and the $k$ hooks. A hook of size $a+b$ and first row $a$
occurs in the induction of a trivial row of size $a$ and a sign
column of size $b$. Thus each hook can be covered by one horizontal
and then one vertical strip. If before these strips row $D+1$
has length at most $D$, after the horizontal strip row $D+2$
has length at most $D$ by interlacing. The vertical strip increases
this by at most one. Hence the Durfee size increases by at most
one per hook. The same diagonal bound holds when the closed
register has at most $d$ cycles in the ordinary basis, since each
removed rim hook meets content zero at most once.

For instance at $n=9$ two marks and no closed cycles exclude
$(3,3,3)$. The checks evaluate the two allowed ordinary-prefix
traces for all eight length splits and both successor permutations.
They vanish to numerical precision. Two marked cycles of length
three and a third closed cycle of length three give a nonzero trace.

Every child in (3) has those same closed cycle amplitudes, with
possibly shorter paths or fewer marks. In fact the peel map on
fixed open data never reads the cycle types. This proves the
$d+k$ bound for each child independently, before any coherent
merge. The local shapes within a merge are subdiagrams of a
valid endpoint or differ from one by one box. A diagram of
Durfee size $D$ has at most $2D$ removable corners, since all
rows below the first $D$ have length at most $D$. The same
compressed root construction therefore costs
$\widetilde O(k+\min(\sqrt n,d+k))$ per visit. Lists can have
a constant number of extra entries for the interior arithmetic.
Overflow can be flagged reversibly outside the promise. Neither
$d$ nor the closed shape is retained as an output register.

For polylogarithmic $k+d$, the support argument also places the
input within the [earlier hook guarantee](../growth/hook-recursion.md).
The point of (6) is the linear dependence on the number of visits
and on the corner bound, useful when both grow as powers.

### Choosing the long path at two marks

At $k=2$ replace the bound by $1+\min(\ell_1,\ell_2)\le B$.
Compute which path to retain by a fixed tie rule. Move that mark
first by conjugation on the two marks, run the specified-first
circuit and reverse the relabeling on the output by one adjacent
generator on each Young tableau. Retaining the choice bit would
destroy interference. Project that bit onto the uniform state to
get exactly the desired isometry divided by $\sqrt2$. Attenuate
by a further $1/\sqrt2$ and use one amplification step with the
actual circuit and its adjoint. The input reflection can test
orbit validity and the smaller-length condition. Thus the claim
with this minimum holds at the cost of (1), including arbitrary
superpositions of which path is shorter. For an extra promise on
closed data in (6), perform the input reflection in the compressed
closed character coordinates, testing the Durfee bound directly.
For a computational cycle-count promise it can instead be tested
on the cycle list. Both checks fit the linear term in (6).
