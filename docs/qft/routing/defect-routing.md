# Routing mixed grids with few defects

A mixed growth grid can be sparse even if **all** its strips are
long. The useful condition here bounds the number of rows where
the incoming vertical and horizontal selections overlap, counted
with multiplicity, plus all pending hits. This gives an actual
bounded-arity circuit for both open grids and stable panel exchanges.

Take at most $K$ signed runs along each axis and let $K^2$ bound
the area of every encountered partition. Fix a public upper bound
$D$ on the defect defined below. Using the existing
[local cells](../induction/local-circuits.md), the two costs are
$$
 \begin{array}{ll}
 \widetilde O\big(K^{5/2}\sqrt{1+D}\big)
       & \text{with a single tiling},\\
 \widetilde O\big(K^2(1+D)\exp(O(\sqrt{\log K\log\log K}))\big)
       & \text{with recursive tiling}.
 \end{array}                                                     \tag{1}
$$
Logs in the exponential are bounded below by one. Both costs are
for signed input and output, including permutations of all the
records and coherent erasure. The ordinary $O(K^3)$ local charge
up to logarithms is still available. For $D=0$ one direct scan
suffices. For bounded positive $D$ the second bound is
$K^{2+o(1)}$ up to precision factors. Its overhead exceeds a fixed
power of a logarithm.

## 1. A conserved nonnegative count

**Open grid.** Use $R,S$ for the southwest and northeast endpoints
and $h_i,k_j$ for the final V and H run lengths. All counts use
physical rows on the same padded frame. Take a fixed set of rows
$A$. Assign one unit to each V selection **outside** $A$, one to
each H selection **inside** $A$, and one to every pending hit in
the unprocessed table. At an open cell let $v,w$ be the V and H
row-increment vectors before it and $v',w'$ the increments after
it. The hit bit is $z$. By the four vertex identities,
$$
               v'-v=w'-w,\qquad \sum_i(v'_i-v_i)=z.
$$
Hence the total count is conserved on every nonzero entry. This
uses the quantum hit directly. It does not copy the matching.

Take $A=\{i:R_i>S_i\}$. Write $V_i,H_i$ for total selections in
row $i$ along the two parts of any frontier, and $m$ for the
remaining number of hits. Then $V_i-H_i=R_i-S_i$ by the oriented
path from $R$ to $S$. The exact defect is
$$
       d=m+\sum_i\min(V_i,H_i)
          =\sum_j k_j-\sum_i(S_i-R_i)_+.                    \tag{2}
$$
Thus the minimizing choice of $A$ and even $d$ itself depend
only on endpoints and margins. At the root with both endpoints
empty, (2) counts the entire matching. The saving concerns
later open rectangles or other sparse sectors.

When a cell has zero defect, $z=0$ and the supports of $v,w$
are disjoint. Every selected V row is forced in the
[open interlacing matrix](../induction/local-circuits.md#one-open-cell).
Indeed at such a row the V neighbor exceeds the H neighbor by
one, giving $x_i=y_i$. There is no remaining occupied free mode
and both forced-wire signs are positive. The complete cell sends
$v,w$ to the identical two increment vectors with coefficient
$+1$. This applies even for nonempty strips with many rows.

**Mixed stable exchange.** Let $p$ V runs cross $q$ H runs in
a skew interval $\mu/\kappa$. Choose a fixed subset $A$ of $a$
rows. Charge each V run for rows of $A$ it misses and each H run
for its cells outside $A$. These counts are nonnegative even
when a V run has length less than $a$. Since $v'+w'=v+w$ and
individual strip lengths persist, the defect is again conserved.
Writing $c_i=\mu_i-\kappa_i$, its minimum over $A$ occurs for
$A=\{i:c_i>p\}$ and is
$$
       d=pa+\sum_j k_j-\sum_{i\in A}c_i
         =\sum_j k_j-\sum_i(c_i-p)_+.                         \tag{3}
$$
At zero local defect, V fills $A$ and H is entirely in $A$.
By the [full ribbon sign](ribbon-fuse.md#7-a-mixed-row-cut-without-any-change-of-seeds)
this also preserves both increment vectors with coefficient $+1$.
These criteria are local. A layer can simultaneously have many
zero tiles and tiles with genuine interference.

## 2. A public diagonal layer

A rectangle of cells is a tile. The charge of its two incoming
edge lists and, for the open problem, its **own** hit bits equals
the charge of its two outgoing lists. The same $A$ is used at
all depths. The charge, including a zero test, is therefore a
valid coherent control for the whole tile. In particular, a
zero tile can be crossed by simply advancing the public order
of its two edge lists. Every run keeps its own row-increment
vector. All internal bits in that branch are already zero.

Consider a parent tile with at most $s$ runs per side and defect
at most $d_0$. Divide each side into $r$ consecutive groups
of capacity $t=s/r$. Pad with inactive rows and columns as
necessary. A padding position always has charge zero and its
cells are fixed identities, including in the mixed problem.
Process the resulting $r$-by-$r$ grid in $2r-1$ layers of
constant sum of tile indices. In one layer all participating
tiles have disjoint strips and disjoint internal hit sets. They
may share fixed endpoint vertices. Their total charge is at
most $d_0$, because the rest of the parent frontier has
nonnegative charge. In decreasing charge order the tile of
rank $j$ therefore has charge at most $\lfloor d_0/j\rfloor$.

Here are details ensuring that this rank ordering saves physical
gates. Work with $s\le 2K$ and the public sort circuits of the
[carrier estimates](carrier-resources.md#1-uniform-controls-and-reversible-data-access).

1. Store a full frontier of $O(s)$ strip increments and a single
   endpoint. Each increment uses $O(K)$ row intervals. For V
   these are intervals of selected rows from its column chains,
   and for H they are the changed rows with their lengths.
   Keep all $s^2$ unspent hit positions, zero in processed cells.
   The row set $A$ has $O(K)$ intervals by the plateau description
   of its two defining partitions, including an all-zero tail.
   Counts and all storage here use $O(\log(K+2))$-bit records.
2. Scan the frontier once, applying compact interval additions or
   subtractions to recover all tile boundary vertices. Every
   intermediate partition has $O(K)$ plateaus. Use interval joins
   against $A$ to obtain each strip charge. Reduce the hits by
   tile and sum the tile charges. Keep only the external vertices
   of the tiles in this layer and the charges. Reverse all
   computations involving their interior paths or individual
   hits before any tile is applied. The vertices at the two ends
   of each tile path persist through the layer.
3. Sort tiles by decreasing charge, breaking ties by public
   address. Use the induced permutation to gather each tile's
   two path segments, fixed endpoints, active masks and hit
   rectangle into slots of $O(Kt+t^2)=O(Kt)$ records. Replicate
   the destination ranks over the payload records and sort by
   destination and internal address. There is one batched
   sort over the whole layer. The fixed row set $A$ can be
   shared by successive calls. Each slot now has local wires
   for its whole input and its own pending table.
4. Emit calls on the first $\min(r,d_0)$ slots, with empty
   positions masked and the rank caps just proved. The other
   slots have zero charge. For all slots the logical run order
   changes by the public tile crossing. Undo the gather using
   the unchanged charges and addresses. Recompute the charges
   from the new increments, now omitting the consumed hits,
   and erase the retained controls. The external vertices can
   also be cleared by a new scan. No input path, comparison
   history depending on a consumed bit, or estimate of an
   output charge is retained.

The cost outside child calls is $\widetilde O(Ks)$ per layer,
including the full parent hit array even if processed bits are
never read again. No per-child scan of the parent or indexed
memory assumption is needed. The only changed fields crossing a
recursive interface are the tile's real edge lists and internal
hit wires. The fixed row set $A$ need never be inferred from the
smaller tile's endpoints.

## 3. Accounting for all recursive calls

With just one subdivision at the root, use the ordinary
$\widetilde O(Kt^2)$ circuit on each active slot and choose
$t$ comparable to $\sqrt{K/(1+D)}$ for $D\le K$. The charge
including scans is
$$
        \widetilde O\left(K^3/t+K^2 t D\right).
$$
Larger $D$ needs only the ordinary bound.

For the recursive version take the public side $S=2^m$ with
$m=\lceil\log_2 K\rceil$, using the direct base case for small
$K$. Use $L=\lceil\sqrt{m/\log_2(m+2)}\rceil$ levels. Choose
powers of two $r_\ell$ whose product is $S$, with binary
logarithms differing by at most one. Put $r_*=\max r_\ell$.
All slots of a given depth have the same width. At a nonzero
capacity $d_0$, a call of side $s$ costs outside children at
most $\widetilde O(r_* K s)$. It emits at most $2r_\ell$
batches of children with widths $s/r_\ell$ and positive
capacities $\lfloor d_0/j\rfloor$ for
$1\le j\le\min(r_\ell,d_0)$. Their total width times capacity
is at most
$$
             2s d_0\sum_{j=1}^{r_\ell}j^{-1}.
$$
At side one use the ordinary cell or ribbon in
$\widetilde O(K)$ gates. A zero public capacity uses the
deterministic rule immediately. Summing the public call tree
gives for $D\ge1$
$$
 \widetilde O\left(
       K S D\,r_* (2+2\log r_*)^{L+1}\right),
$$
which implies (1) since $\log r_*=O(m/L)$ and
$L\log(m+2)=O(\sqrt{m\log(m+2)})$. The same tree with serial
calls needs only $\widetilde O(K^2)$ workspace. Retain one
parent layer per level with width decreasing geometrically,
recycling the child slots. All layouts and integer rank caps
are public. The power savings require a public bound on $D$.
Computing a small value in superposition while emitting the
worst-case circuit alone does not reduce gate count.

Only the original cell and ribbon calls need approximation.
Allocate their errors by the size of the public tree, polynomial
at $D\le K^2$, and compare with ideal clean prefixes, including
the reversals of the layer bookkeeping. Conservation and the
capacity claims are needed only on those ideal prefixes.
Adjoints follow by reversing the whole circuit.

The two conditions (2) and (3) concern different physical
operations. They give a power saving for $D=O(K^{1-\gamma})$
with fixed $\gamma>0$ and $K$ proportional to the square root
of the ambient area. Neither condition is guaranteed for the
unrestricted Fourier grid.

## 4. Long strips, one defect and a coherent hit anywhere

Take $k\ge2$ V runs and $k$ H runs, all of length $k$, with
$$
       R=(k+1,k^{2k-2},k-1),\qquad S=((2k)^k).
$$
The final area is $3k^2$ so $K=2k$ suffices. Formula (2) gives
$d=1$. All $k^2$ choices of a single hit are possible, as is
having no hit.

* For a hit at $(i,j)$ take the valley $(k+1,k^{k-1})$.
  The V path grows all bottom $k$ rows in each step, omitting
  the very last row at step $i$. On the top $k$ rows subtract
  $k$ from every length to describe the H path. It starts at
  $(1)$. Through step $j-1$ complete the current row to $k$
  and start the next with one box. At step $j$ just complete
  the row. Then fill the remaining rows one per step. These
  are horizontal strips since starting the next row uses
  column one and completing the preceding row uses the
  other columns.
* With no hit take the valley $(k^k)$. Fill one top row per
  H step with $k$ boxes. The V path grows all bottom rows,
  except that one step moves its bottommost selection to
  the first row.

These alternatives share endpoints and final margins. The
circuit preserves their coherent interference because the
input to an active tile still contains all its own hit bits.
The original full charge would be $\widetilde O(k^3)$ on this
frame. Recursive tiling gives $k^{2+o(1)}$ up to precision
factors even though the strips occupy order $k^2$ cells on
each side.

The [reference checks](../../../tests/test_defect_routing.py)
compare diagonal tilings with full column-order products on
small open and mixed sectors. They check the public rank
inequalities, charges before and after every tile, the zero
shortcut, coherent no-hit and hit inputs, and a layer whose
charge order varies between basis states.
