# A polynomial tail below several long rows

For the physical [signed replacement](merge-flow.md) at $p=k$,
twist parity as usual. Fix $b\ge1$. Allow every input whose
occupied permutation type $\lambda$ has
$$
                     \sum_{i>b}\lambda_i\le d .
$$
Let $w$ bound both width and height of this tail. One may
always take $w=d$. In particular **one marked type** satisfying the same conditions
suffices, by containment. No labels are supplied. All compatible
hole counts, both carriers and superpositions are allowed.

**Proposed gate bound**
$$
                     \widetilde O_b(k+(d+1)(w+1)^2).                 \tag{1}
$$
This includes the entire unitary on two marked rectangles
with arbitrary tails of up to $k^{1/3}$ boxes, and even tails
inside a square of side $k^{1/4}$. For example
$(a,a,s^s)$ with $k=2a+s^2$ and $s\le k^{1/4}$ has unbounded
Durfee size and two linear rows. The actual output has no rank
cutoff. The bound also works for any fixed number of leading
rows with unequal lengths. Large unrestricted cores remain open.

Use the [positive realization](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs)
and the [core recursion](../growth/core.md) with only positive
letters. The new ingredient is a fast positive Pieri stream on
**interval-invariant density matrices**. Invariance is needed
only in the error proof. We obtain it from physical permutations
and the symmetries of the actual strip seeds. This does not
assert a fast transform on arbitrary single tableau inputs.

## 1. A small probability for a late box

Work on tableaux of height at most $D$, with any multiplicities.
Suppose the density commutes with permutations of a consecutive
interval of labels. At its $l$th slot call the box low if its
content is at most $2D$. Then
$$
         \Pr(\text{low})\le
            (4D+1)D/l .                                   \tag{2}
$$
The estimate still holds after conditioning on any future
tableau row observations, since these commute with permutations
of the first $l$ slots of this interval.

Indeed split the usual Jucys–Murphy element of the slot into
$X=Y+Z$, where $Y$ sums swaps with the preceding $l-1$ interval
slots, $Z$ with letters before the interval. Each sum has least
eigenvalue at least $-D$, by relabeling and restriction.
Put $P=\mathbf1_{X\le 2D}$ and $R=Y+D+1$. Since
$PRP\le (4D+1)P$, we have
$R^{1/2} P R^{1/2}\le (4D+1)I$ by the norm of $P R^{1/2}$.
Thus $P\le (4D+1)R^{-1}$. Under the trace on each interval
type $\mu\vdash l$ the $Y$ law is ordinary last-box removal.
Put $z_i=\mu_i-i$ padded to $D$.
The dimension ratio for removing in row $i$ is
$$
     \frac{z_i+D}{l}\prod_{j\ne i}
                   \left(1-\frac{1}{z_i-z_j}\right).
$$
The products are nonnegative and sum to $D$ by the residues
of $\prod_j(x-z_j-1)/(x-z_j)$. Nonremovable terms vanish in
the dimension ratio. Multiplying the
ratio by $1/(z_i+D+1)$ and summing bounds the expectation
of $R^{-1}$ by $D/l$. This proves (2) without any
hypothesis on the letters before the interval.

## 2. Place the expensive part on two ports

Use the [positive local rule](../induction/batched-induction.md#the-local-rule).
At most $r=O_b(1)$ leading rows can be long. Their complement
has width and height at most $w$ on both the old and emitted
tapes on the ideal trajectory. Take $D=w+r+4$ and window lengths $B\le D$. A star is always
high. Each old or emitted box is low exactly as in §1.
Here is a decomposition of each step.

* On low inputs only, do a change of coordinates of cost
  $\widetilde O_b(D)$. This includes updating the consumed
  shape for a low old box.
* Between the changes of coordinates the only nonidentity
  matrix acts on $O_b(1)$ modes and costs polylogarithmic gates.
* On low outputs only, do a second change of coordinates and
  the corresponding emitted-shape update in $\widetilde O_b(D)$.

The first and last charges define **ports**, respectively
just before the input operation and just before the output
operation. The nonidentity operations on high letters include
their own prefix updates. Each prefix retains its first $r$
lengths and a short list of moments of the remaining lengths
as well as the actual remaining array.

Here are details of the decomposition. In a local block write
$A$ for the interlacer at fixed post-consumption old shape
$\kappa$ and pre-emission shape $\nu$. The high input and
output lists use only the top rows and the star. Indeed the
lists before cancellation have coordinates $\kappa_i-i$ and
$\nu_i+1-i$ with one extra denominator node. All cancellations
involving high nodes can be checked among the top rows
(include the first short row in the cache). A detour outside
containment emits the very same box, with the same classification.
On a high old addition containment needs checking only at the
changed row. On a low one make the check inside the port.

The high-to-high block alone is cheap. In each of its residue
products, all factors from a short row have the form $|x-y|$
with $x>2D$, $|y|\le D$. Use the series for
$\log(1-y/x)$ with $O(\log((k+2)/\epsilon))$ terms, increasing
the constant for any required inverse polynomial accuracy.
Store exact sums of these powers of the short-row coordinates,
including zeroth powers. Canceled pairs have no effect. A short
row changes only at a port, and its old and new powers update
the moments. The remaining terms are individual top-row factors
and the Cauchy denominator. This computes the entries to the
required precision from logarithmic-size data, including the
signs. Logs may be accumulated before exponentiating the combined
entry of magnitude at most one.

To avoid singular submatrices, temporarily enlarge $A$ to
$$
     \widehat A=
       \begin{pmatrix} c A & s I\\ s I &-c A^\mathsf T\end{pmatrix},
          \qquad c=\sqrt{1-s^2},
$$
where $s$ is an inverse polynomial in $(k+2)/\epsilon$.
All dummy modes are low. Reject dummy emissions at each step
into separate failure spaces. The successful matrix is $cA$.
Equivalently use this dilation on the one-dimensional detours too.
For $\widehat A$ let $G$ be its high-to-high block and $C$
the low-to-high block. Write
$S=(I-GG^\mathsf T)^{1/2}$ and $T=(I-G^\mathsf TG)^{1/2}$.
Use as central operation the orthogonal dilation
$$
       J=\begin{pmatrix}G&S\\T&-G^\mathsf T\end{pmatrix}
                      \oplus I.
$$
It consumes as many special low input modes as there are high
outputs, and emits as many special low output modes as there
are high inputs. Both sizes and the contiguous low-mode numbering
on either side can be handled without scanning the low list.
In particular the identity remainder is indexed by offset past
the special modes. Its length is the same on both sides.

Choose a low input rotation $V$ with first columns
$C^\mathsf T S^{-1}$, which are orthonormal. These columns are
available from the [linear-cost interlacing weights](../compiler/exterior-compiler.md)
and $O_b(1)$ lists of $O(D)$ entries. Complete by Givens
elimination, costing $\widetilde O_b(D)$. Then
$$
       I\oplus W=\widehat A(I\oplus V)J^\mathsf T
$$
fixes the high outputs, by equality of the high rows. This
formula implements $W$ on low inputs with one interlacing
gate and its controlled transpose, using
$\widehat A=\operatorname{diag}(A,I)
\left(\begin{smallmatrix}cI&sI\\sI&-cI\end{smallmatrix}\right)
\operatorname{diag}(I,A^\mathsf T)$.
Thus the two port rotations are $V^\mathsf T$ and $W$.
Full local row and column sorting is paid only inside them.
The small square roots and inverses have spectra separated
from singularity by a power of $s$. For example compute
square roots by Newton iteration from identity. The scalar
eigenvalue iterations reach fixed relative precision in
$O(\log(1/s))$ rounds and then converge quadratically.
Logarithmically many bits with polynomial guard factors suffice.
For Givens steps skip pairs below inverse polynomial norm,
charging their discarded components additively in the
elimination. The number of columns is bounded. All errors,
including the dummy leakage, may thus be made inverse polynomial
at the displayed costs.

## 3. A short window with few ports

Take a logical window of at most $B$ consecutive stream steps.
At the entrance project onto at most $q$ low old letters in
that window, at the exit onto at most $q$ low emissions.
These are tape tests. On this projected matrix every
computational history uses at most $2q$ ports, including
histories with interference. The number of low old letters
read is fixed by the input tape and the number of low emissions
by the output tape. Dummy errors can simply be rejected.

Here is the gate accounting for this observation. Use a
direct sum of the two kinds of ports at all times, a source
at the start and a sink at the end. A transfer goes from
one port to the next, first paying for the starting port
if present and then traversing only cheap operations. Stop
immediately before the next costly operation. There is a
normalization-one block for this transfer in
$\widetilde O_b(B+D)$ gates.

To see this, a starting port comes with its time, type and
the mixed emitted and unread tape at that instant. Bring its
letter to the front by a scan, pay once for the appropriate
port operation and route back. Then scan the window in public
chronological order. At a cut before a costly operation, route
the incoming active component on its low subspace to the
outgoing port of that time. Into that vacant subspace route
the starting component already processed at this port.
Continue the complementary high subspace directly. This is
a swap of disjoint wires in the direct sum, allowing coherent
injection at precisely the time where other paths stop. A
single time register with waiting, active and stopped tags
implements the routing. At an input port the processed
component uses the updated old prefix and compressed low mode.
At an output port it uses the updated emitted prefix and
actual low row. In both cases the complementary continuation
has a high letter, so the inverse routing also distinguishes
the arms. No full-array validity scan is required for a high
letter. The gate at a given time touches its public letter,
the small prefix cache and the tags. The complete short-row
arrays move only in the initial port operation. Unused and
failed wires have orthogonal extensions. This construction
avoids a time-indexed memory query at each logical step.

For this transfer $L$, kill continuation from the sink and
sum $L^j$ for $1\le j\le 2q+1$, restricted to source and sink
and the two tape tests. Splitting paths at every port gives
exactly the twice-projected window, at block normalization
$2q+1$. Fresh success tests at each power suffice. Use
$q=O(1+\log((k+2)/\epsilon))$.

The projected matrix $M=P_{\rm out} U P_{\rm in}$ of an ideal
window is a contraction. Singular-value amplification of the
block gives the original window on any trajectory having
negligible rejected norm at both ends. More explicitly, use
an odd bounded singular polynomial approximating one on
$[1/(2(2q+1)),1]$ to inverse polynomial error. On the
unscaled singular values below $1/2$ the input weight is
at most $4(1-\|M\psi\|^2)/3$. Above $1/2$ the discrepancy
from the polar is small and its discrepancy from $M$ in
squared norm is at most $1-\|M\psi\|^2$. This also bounds
the failure workspace to the needed accuracy after increasing
the precision powers. One can equally run the adjoint on the
ideal output. Tiny dilation errors can be charged before
amplification by telescoping the bounded number of block
calls or by using $c^{\text{length}}M$ itself.

## 4. Why windows have few ports

Suppose the density on the merged tape is invariant under
permuting positions in each of a bounded number of known
intervals. On the input side the action is the usual induced
action on the mask and old tableau. On the output it is
ordinary Young action. By intertwining it suffices to check
one side. Conditional on the old count in an interval,
the old positions are uniform there. Conditional on the
entire placement, the old tableau density commutes with
permutations of the corresponding old subinterval by the
stabilizer of the placement. These assertions also hold for
reduced densities after ignoring other registers.

In each interval take an initial dense segment of
$t_0=\lceil C(D^2+q)\rceil$ letters, or the entire interval
if shorter. At each dyadic $t=t_0,2t_0,4t_0,\ldots$ process
slots $t+1$ through $2t$ in successive windows of length
at most
$$
       B=\min(D,\lfloor t/(C(D^2+q))\rfloor),
$$
using full windows except for the final remainder. For emitted
letters, by (2) the probability of low events on any specified
$q$ slots is at most $(5D^2/t)^q$, by conditioning from
last to first. Sum over at most $B^q$ sets.

For the old tape let $\rho$ be the old fraction on the interval.
If $\rho t<q$, a specified set of $q$ slots is all old with
probability at most $\rho^q\le(q/t)^q$ by sampling without
replacement. Otherwise the first $t$ slots contain at least
$\rho t/2$ old letters except with probability
$\exp(-\Omega(q))$ by the hypergeometric lower tail.
On the good placements, condition on the mask and apply
(2) backwards to the corresponding old subinterval. The
probability that all specified slots are old and low, with
good placement, is bounded by
$$
                \rho^q (10D^2/(\rho t))^q=(10D^2/t)^q.
$$
Thus the same union bound works even when the interleaved
old symbols are sparse. Choose $C\ge 100$.
These bounds concern the ideal
input and output tapes of each window. The earlier outputs
persist and the later inputs have not been touched, so their
probabilities are precisely those in the whole stream.
Taking $q$ a sufficiently large multiple of the logarithm
pays for all windows, amplification and clean errors.

For variable interval lengths, pack each interval and use
its own initial dense segment and windows, padding to public
capacity. All interval boundaries used here are preserved
controls. The initial segment
costs $\widetilde O_b(D^3)$. At scale $t$ the window count
is $O(1+t/D+D^2+q)$ and each costs $\widetilde O_b(D)$.
Thus the per-stream cost at length $m$ is
$\widetilde O_b(m+D^3)$.

## 5. Keeping the interval promises through Fourier recursion

Here are the precise Fourier uses. At size $m$ take shapes
with at most $d$ boxes below the first $a$ rows, for fixed
$a$. On input to an inverse transform assume the density
commutes separately with the image and domain actions on
each of a bounded number of consecutive intervals on that
axis. The two partitions into intervals may differ. Ignore
passive reference registers in stating this density condition.
The forward use is obtained by reversing on the image.

Follow [the core split](../growth/core.md#2-splitting-both-indices-and-paying-for-the-regrouping)
with hook parameters $(a,0)$. Its word transform $W$ uses
at most $d$ singleton names and at most $2a$ frequent letters.
Each intermediate tableau has at most $d$ boxes below the
first $2a$ rows, by horizontal strips. The singleton prefix
is handled by an ordinary polynomial QFT of cost
$\widetilde O((d+1)^2)$. The remaining streams use §4.

For the refined cost observe that the tail also fits in the
same $w$ by $w$ square throughout the ideal computation.
Indeed the full parent embedding and merged word have parent
type. The child subwords have subdiagram types by restriction.
Changing an index within a child type leaves this true. The
regrouping of the parent word preserves its type. Intermediate
endpoints in any word transform are subdiagrams of the respective
terminal shape by the chain labels. The emitted prefixes stay
in their tapes and the old prefixes are prefixes of those old
tableaux. Thus taking $r=2a$ gives the stated square bound.
One can reject steps leaving the padded frame, at zero cost
in ideal probability. This just inserts extra contractions in
the port transfer. The product of these contractions is the
ideal window on the incoming ideal state, since no step rejects
there. The tape projections still perturb this product on that
state by at most the sum of the two rejected norms. On the
high path, a proposed escape from a short-row cap is detected
at a port. Allocate a spare row and a spare column for the
boundary check.

For clarity, the position symmetry needed at each stream
follows from the following rules.

1. In a word transform, condition on the placements of all
   letters still outside the current merged alphabet.
   The remaining subword inherits interval invariance by
   the stabilizer, and relabeling its positions increasingly
   keeps the intervals consecutive. Its interval lengths
   are computable from the untouched masks. Transforming the
   old subword intertwines the action, giving exactly the
   condition in §4. The same justification works in reverse
   starting on the tableau side, by considering the ideal
   word before the forward transform. No consumed mask is
   retained to supply an interval length.
2. Embedding the parent image index by its fixed chain uses
   the parent image intervals. Transforming the two half
   words uses their intersections with the halves. After
   saving both child indices and inserting the child seeds,
   the position state is supported on the invariant line
   for every repeated-letter run of those seeds. The
   singleton prefix of each seed is exceptional and has
   length at most $d$. Process such a prefix densely in any
   subword, at cost $\widetilde O_b((d+1)^2)$. Thus the two
   inverse half transforms are covered too. Regroup the
   singleton packets by the prescribed position permutation.
   The repeated runs are still separate known intervals,
   with lengths from the saved child shapes. They supply the
   parent word transform returning the fixed chain. This
   argument uses invariance of the actual inserted vectors,
   even if the image history is no longer maximally mixed.
3. The merged inverse word transform consuming the parent
   uses the domain index, still untouched. Conditioning on
   any of the saved image-side data preserves the independent
   domain symmetries. The renaming is on image names only.
   Conditional on the child bit shuffle, the child subwords
   inherit domain interval symmetry by the stabilizer of
   that shuffle. Their interval lengths are computed by
   intersection counts from the shuffle, which survives the
   child word transforms and recursive calls.
4. For recursion the ideal split is exactly the binary
   mask decomposition of a physical permutation followed
   by Fourier transforms of its two pieces. Given the mask,
   the image intervals restrict by intersection with each
   image half and the domain intervals by intersection
   with the corresponding position sets. Thus the child
   states obey the original promise. The number of intervals
   on a recursive path never increases. The extra intervals
   of step 2 exist only within a single split.

These conditional symmetry arguments are on ideal trajectories.
The circuit retains coherent controls and restores them as in
the original recursion. Ordinary strip seeds and compression
use [quasilinear strip preparation](../induction/strip-fast.md).
The clean error estimates apply to purifications since they
bound norms by traces on the stated reduced densities.

For a stage on a level of the balanced recursion use the
parent core size before consuming the parent. For the merged
inverse transform consuming the parent and the remaining child
word transforms use the sum of the two saved child core sizes.
These quantities bound the number of singleton names at the
stage. In the latter case only the merged chain with that many
singletons and $2a$ strips is needed, even if the parent had
larger core. In each stage the bounds sum to at most $d$ by
[the core inequality](../growth/core.md#3-a-bound-on-the-sum-of-the-smaller-fourier-sizes).
The bound used for routing survives the stage.

For a node with this stage bound $u$ we can use
$D=2a+4+\min(w,u)$. All costs at that node, including the
singleton transform and the exceptional prefixes, are
$$
           \widetilde O_b(m+f(u)),\qquad
             f(u)=u^2+\min(w,u)^3 .
$$
At public node capacity $m$ give every node an ordinary slot
with the largest core cap $u$ such that $f(u)\le m$. Sort
the remaining records into bins of actual core bound
$v\le\text{bound}<2v$ for dyadic $v$, supplying at most
$\lfloor d/v\rfloor$ slots per bin. Here $m<f(2v)$,
so each such slot costs $\widetilde O_b(f(2v))$. Use a common
public capacity at each depth, padding the two child sizes and
coherent root sizes as necessary. Reversible sorting and its
inverse route the records and clear against the unchanged
bounds. Take $d\le w^2$ by decreasing a loose cap. The bin
charges sum to $\widetilde O_b(d^2+d w^2)$ per level since
$\min(w,2v)^3\le 2v w^2$. No parent flag is kept through its
consumption. Including the ordinary slots proves
$\widetilde O_b(m+(d+1)(w+1)^2)$ for the Fourier uses
at root size $m$.

## 6. Physical replacement

Prepare independent uniform relabelings of the two marked
alphabets, apply them coherently, and retain the two
permutations. Perform the positive realization with marks
first, ordinary letters last. Conditional on the two occupied
masks the internal permutation density is invariant on both
axes, by the stabilizers of the masks. Its forward Fourier
transform is therefore covered by §5. The two inductions with
the holes now satisfy §4 on the whole marked intervals by
equivariance. Appending the two positive ordinary suffixes
uses the usual strip preparation. The resulting total
$(k+h,\lambda)$ has at most $d$ boxes below its first $b+1$
rows. On each axis its density commutes with permutations of
the marked interval and of the ordinary suffix. The former
follows from the randomization and the latter from the
positive line. Hence §5 applies to the final inverse QFT.

Undo the marked relabelings on the physical output. The
ideal degree polar intertwines the actions exactly, so the
uniform permutation registers unprepare. The positive-line
signs are those of the
[local realization](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs).
Twisting and uniform orbit conversion add linear work up to
logarithms. This proves (1) on the promised physical span.
The proof needs neither typical tableau inputs from the
caller nor a measurement of a representation name.

## 7. Finite checks

The [dense model](../../../experiments/merge_tableau.py) and
[tests](../../../tests/test_merge_tableau.py) check the two low
rotations for unequal high input and output counts, including
empty lists. They check the interval resolvent inequality at
several sharper content cutoffs. They also build the first-next transfer and verify
that its nonsink columns are orthonormal. Each separate power
is compared to direct positive induction restricted to exactly
the corresponding sum of input and output low counts. Small
content caps force both kinds of ports to occur. These are
matrix checks of the algebra. They do not compile the entire
recursive circuit or measure its asymptotic constants.
