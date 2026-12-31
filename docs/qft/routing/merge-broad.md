# Sparse Pieri ports and high hole counts at balance

For the [signed replacement](merge-flow.md) put $p=k$.
Here is a proposed physical bound on the opposite end of
the rank interval from the [subset circuit](merge-subsets.md).
Allow any input with $k-h\le d$ occupied edges, both
marked actions and all carriers. Then the cost is
$$
               \widetilde O\big(k+(d+1)^5\big).                 \tag{1}
$$
The powers are deliberately loose. This gives quasilinear
cost for $d\le k^{1/5}$ up to logarithms. Both marked first
rows after twisting and the initial hole count are then at
least $k-d$. The output ranks are unrestricted.

The core claim is more general. Inverse Young Fourier transform
on **all** shapes $\theta\vdash N$ with $N-\theta_1\le d$,
including arbitrary tableau pairs, costs
$\widetilde O(N+(d+1)^5)$. A horizontal Pieri induction of
$t\le d$ old letters with $N-t$ stars, given both tapes
sparsely, costs $\widetilde O((d+1)^4)$ independent of $N$
except logarithms. All bounds concern bounded-arity gates,
including logarithms of inverse clean error.

## 1. Ports of a sparse stream

Fix an old endpoint $\eta\vdash t$, $t\le d$. Use the
[positive Pieri stream](../induction/batched-induction.md#the-local-rule)
of length $N$. At time $i$ the input letter is a star or
the next old tableau box. The output is a tableau row.
Store the unread tape by its at most $t$ nonstars and
the emitted tape by its at most $t$ boxes off the first row.
Include the two prefix shapes $\kappa,\nu$. Indeed
$\nu/\kappa$ is horizontal, so $|\nu|-\nu_1\le|\kappa|$.
Legal states after $i$ steps consist of such an emitted
tableau of size $i$ and any remaining interleaving of stars
with an old path from $\kappa$ to $\eta$, with the prescribed
counts. These spaces $\mathcal H_i$ have unitary steps
$U_i:\mathcal H_{i-1}\to\mathcal H_i$ by the local rule.
Legality is checkable with $\mathrm{poly}(d+1,\log N)$ gates
using the sparse records. A long default interval adds
only to the top row.

Use the following ports, meaning orthogonal direct-sum
registers with a time index and a state from the indicated
subspace. Write $P_i$ for the pre-step subspace reading an
old box, $Q_i$ for the post-step subspace having just emitted
a lower box. Use the same letters for their projectors.
Add a post-step source $Q_0=\mathcal H_0$ and a pre-step
sink $P_{N+1}=\mathcal H_N$. The chronological order is
$Q_0,P_1,Q_1,\ldots,P_N,Q_N,P_{N+1}$.

Define $D_i=(I-Q_i)U_i(I-P_i)$, the star-to-first-row
transition. It is a weighted partial permutation.
Construct a strictly lower triangular port matrix $L$ by
connecting one port to the next along all paths without an
intermediate port. Use these connections.

* A $Q_i$ injects its state directly. A $P_i$ can go
  immediately to $Q_i$ by $Q_i U_i P_i$, or inject
  $(I-Q_i)U_iP_i$ at the end of that step.
* Propagate the injected state by zero or more $D$ steps.
  The next port at time $j>i$ is reached by $P_j$ itself
  or by $Q_j U_j(I-P_j)$.

The sink has no outgoing edge. Linear superposition, including
all collisions of paths, is essential. Then
$$
        [(I-L)^{-1}]_{P_{N+1},Q_0}=U_N\cdots U_1 .             \tag{2}
$$
This follows by splitting each computational path at every
port it visits.

**Condition number.** Write $W_i=U_i\cdots U_1$. Stack the
maps $A_{P_i}=P_i W_{i-1}$ and $A_{Q_i}=Q_i W_i$, including
the identity at the source. Then
$$
                         \|A\|^2\le 2t+2 .                     \tag{3}
$$
Indeed $\sum_i W_{i-1}^\dagger P_i W_{i-1}$ over actual steps
is exactly $tI$, by telescoping the number of old boxes read.
The analogous sum for $Q_i$ is bounded by $tI$ by telescoping
the emitted defect. The strictly lower part of $(I-L)^{-1}$
is the strictly lower **block** triangle of $AA^\dagger$.
Between prescribed ports the sum over all intermediate
port histories just restores the original unitary trajectory,
including the case of two ports adjacent at the same cut.
Taking this triangle costs a factor $O(\log(N+2))$ in norm.
Split the ordered block list in halves recursively. At each
level the disjoint lower-left rectangles cost at most the norm
of the original matrix. Thus
$$
               \|(I-L)^{-1}\|\le 1+O((d+1)\log(N+2)).          \tag{4}
$$
This bound avoids paying for a clock that traverses $N$
steps unconditionally.

## 2. Block encoding the skipped intervals

For an idle step let the old and emitted shapes in the local
rule be $\kappa,\nu$. Write $X_1=\nu_1$ and use
$X_{a+1}=\nu_{a+1}-a$, $Y_a=\kappa_a-a$ for $1\le a\le d+1$,
padding with zeroes. From the interlacing residue the
star-to-first amplitude is positive with square
$$
                    \prod_a\frac{X_1-Y_a}{X_1-X_{a+1}}.         \tag{5}
$$
Here the top node cannot cancel, and equal lower nodes
cancel automatically. On an idle interval only $X_1$ changes,
increasing by one. Its entire amplitude is computable by
$O(d+1)$ ratios of falling products, via logarithms of
factorials. These use polylogarithmic precision and gates
per term, for instance by the Stirling expansion above a
large multiple of the desired bit precision and a direct sum
below it. Absolute error in the log suffices since the total
amplitude has magnitude at most one.

A transition from an old letter to row one at time $i$, or
from a star to a lower row at time $i$, has magnitude at most
$$
                    b_i=\min(1,\sqrt{C(d+1)/i}) .              \tag{6}
$$
Indeed in its local interlacing block use (5) with the
post-consumption old shape, of size at most $d$. The gaps
$Y_a-X_{a+1}$ are nonnegative and sum to at most $d$.
For $i>4(d+1)$ every denominator is at least $i/2$ up to
a constant correction, since the emitted lower rows have
total size at most $d$. Thus one minus (5) is $O(d/i)$.
Use the row or column norm. An old detour to row one needs
$i\le 2d+1$ since otherwise the emitted first row is already
longer than the old shape. Enlarge $C$ for small times.

**Proposal circuit.** The immediate $P_i$ to $Q_i$ block
uses the local interlacing entry directly, with at most
$d+1$ choices on each side. For the separated terms of §1
the following descriptions give every legal edge exactly once
in each direction.

* From any injected state, a destination $P_j$ is determined
  by the next old letter, or is the sink. For a destination
  $Q_j$ propose a time $j$ and one of at most $d+1$ lower
  rows, checking that the slot is a star before the next
  old letter.
* In reverse a source $Q_i$ is determined by the last emitted
  lower row before the interval, or is the initial port.
  For a source $P_i$ propose a time $i$ and one of at most
  $d+1$ old rows. This is a first-row emission, with only
  first-row emissions in the interior. The earlier old
  shape is recovered by removing that specified old box.
  When reversing from a $Q_j$ first undo its lower emission
  with a star input.

For both orientations check the tape, interval and endpoint
constraints. In particular no old letter may be skipped.
Use time probabilities proportional to $1/i$, or their
constant-factor dyadic upper envelope by leading bit.

**Importance sampling the rare row.** Conditional on time
$j$ in a forward proposal to $Q_j$, the state before the
star is known. Sample a lower row proportionally to its
squared entry in the star column. Conditional on time $i$
in a reverse proposal to $P_i$, the post-consumption old
shape and the pre-emission outer shape are already known.
Sample an old row proportionally to its squared entry in
the first-row output of this local block. A detour has a
unique choice in this direction. Reject illegal candidates
and empty lists. The two Euclidean norms used to normalize
the lists are each bounded by (6), by the same proof that
bounded the entries. Thus the cost in amplitude normalization
per nondeterministic endpoint is
$O(\sqrt{(d+1)\log(N+2)})$. On a fixed time and state the
entire list can be computed in $\widetilde O(d+1)$ gates by
the [interlacing residue computation](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses)
on the filtered coordinates, using the star column or one
specified row. Sum the actual squared entries for the rare
choices to avoid subtracting quantities near one. If a mass
is smaller than the desired inverse polynomial error, truncate
it, bounding the discarded amplitudes by its square root.
All relevant row and column degrees are polynomial in $N$.

Taking the product of the two preparations with both ports
as common record, erasing the proposals and using disjoint
failure flags, gives the desired block by a controlled signed
rotation. The interior weight (5) costs no additional
normalization. Including the immediate block and summing the
fixed number of orientations, the scale for $I-L$ is
$\widetilde O(d+1)$.

Each query costs $\widetilde O(d+1)$ gates. For sparse path
validity, assign each recorded addition its column by ranks
within its row plus the initial row length. A sorted join
checks that the box immediately above exists earlier or was
present initially, which suffices together with row order.
The first row of the emitted word is implicit. At each lower
entry its length is the elapsed time less the number of lower
entries, so second-row validity needs just a prefix count.
Sorted scans handle endpoints, membership and gap tests.
For the old tape check only the nonstar additions. The
products (5) have $O(d+1)$ terms. Use exact integer tests
for the filters and logarithms for products, allocating
inverse polynomial precision.

Apply singular value inversion to $I-L$ with (4). It takes
$\widetilde O((d+1)^2)$ block queries to produce its inverse
at normalization $\widetilde O(d+1)$, using the adjoint
orientation for the inverse. Restrict to (2) and clean by
singular value amplification with another
$\widetilde O(d+1)$ factor. This gives the fourth power.
One can pad the sparse labels to a common register,
use zero $L$ on illegal labels, and keep $\eta,t,N$ as
coherent controls.

## 3. Fourier recursion with only one frequent symbol

Use the [image-index recursion](../growth/hook-recursion.md#2-save-the-child-indices-on-the-fourier-side).
Splitting an image interval leaves **two**
long symmetric runs, whereas §1 permits only one. Here is a
repair by recoding their joint spin.

At length $m$ and $t\le d$, let $W$ be the orbit word
transform on $t$ distinct one-use names followed in image
order by one symbol repeated $m-t$ times. Its input is a
sparse word. The output consists of a tableau on $t$ cells,
a horizontal extension to a shape $\theta$ of size $m$,
and a standard tableau $Q$ of shape $\theta$. This is
[the orbit formula](../growth/hook-recursion.md#1-the-signed-word-transform)
with every character positive. It uses a size-$t$ QFT on the
distinct subword and one call to §2 with old shape retained.
One may use an ordinary polynomial QFT on $t$ letters,
for example the full hook circuit of cost $\widetilde O(t^2)$.
Noncontiguous distinct names can be relabeled in increasing
order and their list retained. A standard tableau of defect
at most $d$ is stored by its lower boxes.

For each desired shape $\theta$ use $t=m-\theta_1$ and
choose the canonical image seed $z_\theta$ consisting of
a fixed standard prefix of shape $(\theta_2,\theta_3,\ldots)$
followed by the positive strip to $\theta$. Write
$J_\theta|P\rangle=W^\dagger|z_\theta,P\rangle$, using the
compressed seed name. This intertwines $[\theta]$ with
permutations of word positions. In particular to apply
any known position permutation in $[\theta]$ use $J_\theta$,
permute the sparse entries and apply $J_\theta^\dagger$.
The permutations needed below are shuffles of a bounded
number of intervals.

Split the $m$ image slots in half and apply the first part
of the recursion to $\theta,P,Q$.

1. Convert $P$ by $J_\theta$, split the positions into two
   subwords, and transform each by $W$. Keep the subword
   histograms. Save their endpoint shapes $\mu_0,\mu_1$ and
   position indices. Write $m_i=|\mu_i|$, $a_i=(\mu_i)_1$.
2. Insert $z_{\mu_i}$ in place of each saved position index.
   Reverse the two subword transforms and the parent
   embedding as in the image-index recursion. This gives a
   new parent image state $P_s$ with the original shape.
   Indeed on the saved labels this implements the child
   matrix units tensored with identity on their copies,
   so it restores the same copy at the parent. The output is
   invariant under a final symmetric run of $a_i$ slots
   in each child. The two deficiencies sum to at most
   $m-\theta_1$, either by counting the distinct letters
   in the two subwords or by restriction.

**Two-run repair.** We must convert the seeded pair $P_s,Q$
to its permutation orbit word, with the two child runs
kept separate. Move those two runs to the front in their
given order, using the position action just described.
Let $a=a_0+a_1$. On the prefix of length $a$ the shape is
$\tau=(a-q,q)$ since it is invariant under
$S_{a_0}\times S_{a_1}$. Its standard index is on the
unique invariant line, the first $a_0$ entries in row one
followed by the positive horizontal strip. This may be a
superposition over $q$. In each branch replace this known
line by the standard tableau with $a-q$ entries in row one
followed by $q$ entries in row two. Keep $q$. The resulting
state is invariant under $S_{a-q}\times S_q$. Since $m-a\le d$
and $q\le d$ by containment in $\theta$, the new number
$m-a+q$ of distinct slots is at most $2d$.

Move the $a-q$ slots of the first row of the prefix to a
final interval, retaining the order of all other slots.
Compress the symmetric suffix of the parent image tableau
into its positive strip label. Apply $W^\dagger$ to the
compressed image and the parent domain $Q$ with $m-a+q$
distinct letters. This consumes the parent shape. The $q$
distinct names belonging to the second row of the prefix
are uniform in their internal order because the parent was
invariant under their permutations. Unprepare this uniform
order, treating them as a second repeated symbol. Their
positions together with the $a-q$ positions give the
subword of the original two runs, interleaved with the
unchanged $m-a$ singleton positions.

On that subword use the ordinary binary word transform of
[the same orbit formula](../growth/hook-recursion.md#1-the-signed-word-transform)
in the two frequencies $(a-q,q)$. Its endpoint is exactly
$\tau$, and its image index is the invariant line with
first $a-q$ boxes in row one and final $q$ in row two.
Erase the saved $q$ by the endpoint, restore frequencies
$(a_0,a_1)$ and invert the binary transform. To check this,
use the full permutation lift temporarily and split the
permutation into the placement of the $a$ slots and the
permutation within them. The latter Fourier transform
intertwines the left $S_a$ action on the prefix. Thus the
two consecutive changes of its image vector on $[\tau]$
cancel with identity on the subword domain and all other
copies, including the placement. Both binary lines use
positive Pieri conventions, so there is no relative sign.
Undoing the interval naming convention now gives the exact
desired orbit for the two original child runs.

Split by child identity, retaining the bit shuffle and
applying the one-frequent-symbol $W$ to each subword.
As in the [ordinary cleanup](../growth/hook-recursion.md#3-consume-the-parent-and-recover-the-child-fourier-inputs)
the child image labels equal the compressed seeds after
interference, so erase them against the saved shapes.
Restore the saved position indices as child image indices.
There is one inverse QFT call on each child, with permutations
finally merged by the bit shuffle. No amplification surrounds
these recursive calls.

## 4. Resource accounting

All sparse $W$ calls, interval permutations, and copies of
their controls in a single split cost
$\widetilde O((d+1)^4)$. For actual standard indices,
insertion and removal of a single long positive strip use
[quasilinear strip preparation](../induction/strip-fast.md).
These are dense linear-cost stages, as is the binary word
transform. At a node of size $m$ budget $\widetilde O(m)$
gates for each. Conversion between packed and actual tapes
uses sorted scans. The number of dense and sparse stages
per split is bounded by a constant.

A padding issue matters here. At each recursion depth the
sum of the shape deficiencies is at most the root deficiency,
so at most $d$ nodes have nonzero deficiency. For a sparse
stage, pack the nontrivial nodes into $d$ records of $O(d+1)$
words, run the sparse routines on the records, and unpack.
Use the smaller cap of $m$ and $O(d+1)$ for a node before
packing so initial capacities sum to $O(N)$. The routing
uses reversible sorting. Before the children are saved,
the nontrivial flag is the parent deficiency test. Keep
this flag through step 2 of §3 and erase it against the
unchanged parent shape. On a trivial parent these steps
just give two trivial children and the unique row words.

After this, flag by **nontrivial child** status, which
survives the consumption of the parent. If both children
are rows the parent can still be a two-row shape. For this
branch the required two-run conversion is simply the binary
inverse word transform at frequencies $m_0,m_1$, with no
sparse call. This avoids using a parent flag after it has
become unrecoverable. For all other branches the saved
child shapes suffice to pack and unpack each sparse stage.
Ordinary scan and sorting costs, including packing,
fit $\widetilde O(N+(d+1)^5)$ per recursion level. The
logarithmic number of levels and the precision split over
polynomially many calls yield the claimed bound.

## 5. Return to the balanced replacement

If $n=k-h\le d$, the internal permutation has size at most
$d$. Its two positive inductions with the holes use §2.
The output total is $(k+h,\lambda)$ with deficiency $n$.
Append the positive ordinary suffixes of length $k$ and
use §§3–4 on $2k$ letters. This is exactly the local
[positive realization](merge-subsets.md#1-local-balanced-gates-with-the-prescribed-signs),
including its signs. All steps use coherent ranks, with $h$
recoverable from the total before the last QFT. The usual
uniform orbit and parity conversions add $\widetilde O(k)$.
No bound on the output hole count is needed.

For example let $n=d=s^2$, $k=s^{10}$, $\lambda=(s^s)$
and $\alpha=\beta=(k-d,\lambda)$. Both marked widths and
the initial hole count are $k-d$. The Durfee size is at
least $s$, and the circuit allows arbitrary carriers and
the full input rank, including other shapes there. This is
a narrow region near the all-hole endpoint. It leaves
$h$ and $k-h$ simultaneously linear in $k$ open.

The [reference matrices](../../../experiments/merge_broad.py)
and [tests](../../../tests/test_merge_broad.py) check the
port inverse against ordinary Young matrices, the chronological
Gram and its norm bound, the idle probabilities and the
rare lists in both directions. They check the binary line
replacement also on a four-slot prefix of $(3,2,1)$ with
all choices of the remaining skew path and two placements.
The asymptotic circuit estimates
and recursive argument are analytical.
