# A full symmetric-group Fourier network using the crossed 9j alone

15 December 2026. This is an exact algebraic reduction and a
conditional circuit bound. It is a different use of the
[whole-square factorization](square-recoupling.md). No signed
boundary transforms or controlled skew permutations appear in the
network. The QFT output basis matters for the cost.

**Sufficient hypothesis.** For every cap $m$, implement the
crossed block (4) of that note in $\widetilde O(m^\rho)$
bounded-arity gates, $\rho\ge1$. Use a common real LR gauge and
a consistent, reversibly packable basis of $\widetilde O(m)$
bits. The four outside shapes are coherent controls, the sum
of either pair of parallel margins is at most $m$, and the
bound includes variable lengths, inverses, clean error and
polylogarithmic precision overhead. Empty factors have the
identity gauge. No extra recursive calls are included for free.

**Consequence.** The full $S_n$ QFT in balanced binary coupling
bases costs $\widetilde O(n^\rho)$. In particular **any**
$\rho<3/2$ here suffices in this basis. The assumption is
unproved. The [exterior Hahn circuit](crossed-hahn.md) meets
the bound with $\rho=1$ for two families of rectangular margins.
The [asymmetric marked circuit](../marks/box-balanced.md) also meets
it for four identical balanced rectangles with a box appended to
each first row. The [growing-diagram transfer](../marks/mark-transport.md)
and [single-box companion](../marks/mark-companion.md) extend this to
several growing perturbations with LR multiplicities. Both trees
generate more general margins and copies. Conversion to ordinary
Young indices is discussed in §4. An independent [word
reduction](../growth/hook-recursion.md#5-an-equivalence-for-the-unrestricted-young-transform)
uses the Young basis at every stage.

## 1. The two trees

Take ordered full binary trees on the image and domain labels.
A node $I$ or $J$ is an interval of leaves. On either side,
a coupled basis vector is a shape on each node with an LR
embedding joining its two children. A singleton has label $(1)$.
Fix the same shape $T$ at the roots. Recursively applying the
embeddings gives real orthonormal bases $b_I,b_J$ of $[T]$.
The Fourier convention is
$$
     \langle T,b_I,b_J|F|g\rangle
                =\sqrt{\Delta_T}\,\langle b_I|\rho_T(g)|b_J\rangle,
       \qquad \Delta_T=d_T/n!.
$$
Thus the tree indices retain both entire irrep coordinates.
A left comb that appends one letter at a time is the ordinary
Young basis when the singleton branching gauge is positive.

Consider the product of the two trees. At a live pair $(I,J)$
write $\lambda_{I,J}$ for a shape of size $|I\cap g(J)|$ on the
branch originating from a permutation $g$. There are two possible
copy indices at this pair. One joins the two image children, the
other the two domain children. Initialize every pair with at
least one leaf. Its intersection is empty or a singleton.
All applicable indices are unique. This initialization is a
reversible relabeling. The leaf-by-leaf data recover $g$.

For every pair of internal nodes, process children before parents
in both directions. At $(I,J)$ expose the following array.
$$
\begin{array}{c|cc|c}
 &J_0&J_1&J\\ \hline
 I_0& \kappa&\eta&S\\
 I_1& \xi&\omega&\alpha\\ \hline
 I&R&\beta&T
\end{array}
$$
Apply **one** crossed block. It consumes the four corner shapes
and the four indices joining them to $R,\beta,S,\alpha$. It
preserves those four edge shapes. It writes $T$ and the two
indices joining $S,\alpha$ and $R,\beta$ into $T$. Any other
index at an edge is a spectator.

Every shape that has two parents in the product, one along each
axis, is consumed as a corner exactly once. Its own split indices
have already been consumed at its two direct successors, if they
existed. An edge need only exist as a control after creation and
before its unique consumption. No two nodes demand the same
copy index. In the end the only remaining pairs are on the two
root edges. They form exactly the two representation bases above,
with the root shape shared. In particular no input permutation,
unprocessed contingency table or interior size record survives.

## 2. Why the amplitudes are Fourier coefficients

Temporarily omit the density factors from the crossed blocks.
In any complete assignment of labels to the two trees, including
the internal intersections, the product of the ordinary $W$'s
contracts the two coupling schemes of the permutation.

Here is a direct way to see the contraction. Associate with each
binary join its isometric map from the two factors to their
parent. At an internal product node, the two compositions from
four corners to the parent are
$X(v\otimes p)$ in row order and $Y(u\otimes q)$ in column order.
For fixed corner irreps and total $T$, the two lists over all
intermediate irreps and copy indices are complete orthonormal
frames of the same intertwiner space after swapping the middle
letter blocks. The change of frame is precisely (3) of
[the recoupling proof](square-recoupling.md). Its expansion
moves one row join past one column join. In the expansion it is
the ordinary orientation of $W$ that sums the new intermediate
labels. In the circuit the same contracted array is read with a
different input and output boundary.

More explicitly, start from the domain tree embedded in $[T]$.
At every domain leaf refine its one letter by the image tree, with
empty children wherever that letter is absent. These extra
embeddings are identities. Push the image splits through the
domain joins, using the four-factor change of frame above.
For a fixed image split, start at the bottom of the domain tree
and move to its root. Then do the same for each child image split.
The parent image split has now exposed the requisite subdiagram
for each child. Each pair of internal nodes is used once.
At the far end the image tree remains, with identity domain
joins inside each image leaf. The stable interchanges of the
middle two letter blocks order the original domain letters by
image, implementing $g$ with the destination convention. Each
internal LR index is summed between precisely the two adjacent
changes of frame where it occurs. Testing against the chosen image
basis therefore gives $\langle b_I|\rho_T(g)|b_J\rangle$.
This establishes the tensor contraction independently of the
order used to evaluate it.

Now restore the squared factors
$$
      \frac{\Delta_T\Delta_\kappa\Delta_\xi\Delta_\eta\Delta_\omega}
           {\Delta_R\Delta_S\Delta_\alpha\Delta_\beta}.
$$
Every interior intersection contributes once as a result, twice
as an edge in the denominator, and once as a corner. Nonroot
intersections along one root edge appear once as a result and
once as an edge. Pairs involving a leaf have density one.
Only the root-root factor $\Delta_T$ remains. Taking the
positive square root gives exactly the desired normalization,
path by path. Each individual crossed block is also unitary in
the direction of computation by the open-rectangle proof.
This argument explains why a circuit for an ordinary $9j$ with
different controls is insufficient.

## 3. Coherent size accounting

Use complete balanced trees, padding to a power of two by empty
leaves with trivial representations as needed. Order depth pairs
from leaves toward roots on both axes. There are
$O(\log^2(2n))$ pairs of levels. At any one such pair of levels
the products $I\times J$ partition the positions of the
permutation matrix. Their total number of hits is $n$. Each
current size is fixed by the incoming edge sizes and remains
that size on all output components. This is a support statement
on each input column, valid on their span. It does not justify
retaining a copy of any consumed corner sizes.

There can be quadratically many empty cells. Avoid even a loop
over their addresses. At a pair of levels keep canonical sorted
lists of just the nonempty intersections with at most $n$
records. Keep $\widetilde O(n)$ bits of payload per pair of
levels, distributed by actual sizes. Initialize by sorting
the $n$ permutation edges with the two endpoint ancestor keys.
At the leaf boundary there is at most one hit per key. Any
empty shape and absent unit coupling are implicit. All level
lists together still take $\widetilde O(n)$ bits under the
stated index assumption.

At the next level pair perform these operations.

1. Group nonzero outside edges by parent address. The two
   incoming parallel margins in either direction sum to the
   local mass $m_{IJ}$. These margins determine every live
   parent and supply a positive address even when some corners
   are absent. Empty parent pairs are the unique trivial map.
2. Assign each positive parent to the smallest dyadic cap $t$
   at least its mass. There are at most $2n/t$ parents of that
   class. Use fixed slots of cap $t$ for four padded corner
   ports, four edge ports and the outputs. Sorted joins,
   prefix sums and stable compaction implement the transfers.
   The padded storage summed over all caps is $\widetilde O(n)$.
3. **Before applying the unitary**, clear every offset, mask,
   old sparse key, length copy and sorting tape that depends on
   the four corners or the four consumed indices. This is a
   reversible change of encoding. From the padded ports one can
   reconstruct the original sparse lists by deleting empty
   records and sorting the four child keys. Compute the new
   encoding, swap and erase the old using this inverse. Edge
   addresses, bin choices and spectator fields are recoverable
   from the retained margins. Each edge index has a separate
   destination, even if its shape is a control in another step.
4. Apply the direct-sum circuits in their public slots. Return
   the new labels to address order and erase the bin and routing
   controls using the unchanged margins. Repack from the
   **output** lengths. No copy of a corner or hit count is
   needed in the inverse routing.

Variable length data can be scattered bitwise or by fixed small
words. Sorted joins of offsets and segment headers cost
$\widetilde O(n)$ per pair of levels. The size sums on empty
leaves and at the root cover the base cases as well. The
remaining cost per level pair is bounded by
$$
       \widetilde O\left(\sum_{t=1,2,4,\ldots\le 2n}
                               (2n/t)t^\rho\right)
       =\widetilde O(n^\rho).
$$
This includes the logarithmic sum at $\rho=1$. A common
accuracy $\epsilon/\operatorname{poly}(n)$ for the clean
controlled primitives suffices by telescoping with ideal
prefixes and physical unitary suffixes. In particular the
address promises are required only on the ideal prefixes.
No amplification or recursion surrounds the whole network.

## 4. Output basis and the remaining question

The balanced tree gives a full group Fourier transform in
explicit coupled bases. An application demanding the project's
**Young orthogonal output** needs a further basis conversion.
One can use two comb trees in the exact identity, but then
the level count of §3 no longer applies.

One sufficient extra primitive is an ordinary three-factor
associator
$$
 [\mu\,(\xi\,\eta)]\longleftrightarrow[(\mu\,\xi)\,\eta]
$$
with a large spectator prefix $\mu$. Require cost
$\widetilde O(b^\rho)$ for $b=|\xi|+|\eta|$ on the two
increment records, including access to enough prefix data
without a fresh ambient scan. To convert an index, first
expose that whole index as an increment above the empty
prefix. Reassociate its two children to expose the left
increment and then the right one above the updated prefix.
Recurse on both increments. After all splits, the increments
are single boxes with unique coupling, exactly a Young path.
At each increment depth the $b$'s sum to $n$.
If full prefix shapes are needed, a sufficient alternative
is a batched cost $\widetilde O(n^\rho)$ for the entire depth,
including producing and erasing them. An associator cost in
the **total** prefix-plus-increment size alone does not imply
either hypothesis.

The [two-tree reference](../../../experiments/recoupling_tree.py) keeps
and consumes the actual copy indices, with no remaining interior
labels. The [tests](../../../tests/test_recoupling_tree.py) compare all
permutations through $S_5$ and selected $S_6,S_7$ columns in
balanced, comb and mixed bases. They check three valid schedules
and an explicit full orthogonality test. An additional run of
the reference on all 720 permutations of $S_6$ in the balanced
bases gave maximum entry error below $2\cdot10^{-16}$. Selected
odd-then-even destination columns at $S_8,S_9$ in zero-based
order gave errors below $6\cdot10^{-17}$. The change to Young
coordinates for the comparison uses dense embeddings, with no
efficient implementation inferred from that check.
