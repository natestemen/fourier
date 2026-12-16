# Large free interlacing lists on a whole signed-grid rectangle

This is a worst-support example for the [opposite-sign tile](../induction/exterior-lemma.md).
It tests a particular cost argument. Summing the lengths of the free
interlacing lists over a legal history can be as large as
$\Omega(n^{11/6})$ in the layout below, even when the occupied exterior
degree in each tile of the final rectangle is only $\Theta(n^{1/3})$.
Thus a bound of $\widetilde O(n^{5/3})$ cannot follow just by averaging
those list lengths on the support of the signed grid. The example
places **no** such lower bound on a jointly batched algorithm, on the
full QFT, or on the size of a circuit for an individual exterior map.

## 1. Margins and a table

Fix a small constant $c>0$. For large integer $d$ put
$$
 D=d^3,\qquad r=d^2,\qquad m=\lfloor c d^4\rfloor,\qquad m\ge r.
$$
Use the partition $\Gamma$ with $r$ equal first rows of length
$3m+D+r$, followed by $D$ rows of lengths $D+r-1,\ldots,r$.
Thus both $\Gamma$ and $\Gamma'$ have smallest part $r$.
Choose the image runs all vertical, of lengths $\Gamma'$ followed
by $2m$ further copies of $r$. Choose the domain runs all horizontal,
of lengths $\Gamma$ followed by $2m$ copies of $r$. They sum on
either side to
$$
 b=|\Gamma|+2mr
   =r(3m+D+r)+Dr+D(D-1)/2+2mr
   =\Theta(d^6).
$$

These lists occur as the run layouts of the biased seeds. Use an
image irrep whose column lengths are the specified image list and
a domain irrep whose row lengths are the domain list. The image
width is $5m+D+r$ and the domain height is $2m+D+r$. They both
fit a threshold proportional to $b^{2/3}$ for sufficiently small
fixed $c$. The long opposite runs are then empty. If the public
chunk size is $b=n/M$ with $M$ a fixed positive integer, one can
take $n=Mb$ and use this example in the first pair of chunks. One
can for example repeat these layouts and use a block diagonal table
with all off-block counts zero. No crossing with an additional
nonempty long run is needed. For a threshold with a smaller constant
depending on fixed $M$, reduce $c$ accordingly. The statement in
terms of $n$ requires $M$ fixed. For variable numbers of chunks
the single example is a bound in terms of $b$.

In the northwest corner put the Ferrers table
$C_{ij}=[i\le\Gamma_j]$ (one-based). Leave the two cross bands zero.
On the remaining $2m$ by $2m$ square put
$$
 \begin{pmatrix}0&P\\ P&0\end{pmatrix},
$$
where $P$ is any $m$ by $m$ zero-one matrix with all row and column
sums $r$, for instance the first $r$ cyclic offsets. This realizes
exactly the stated margins. Every occupied cell has count one, as
required for opposing characters.

## 2. A legal history with all local coefficients nonzero

The frontier shape at a northwest prefix $(i,j)$ is the Ferrers
shape restricted to its first $i$ columns and first $j$ rows. Across
a cross band extend this prescription by clamping the corresponding
prefix to the end of the Ferrers table. In particular the southeast
vertex of the Ferrers part is $\Gamma$.

In the last square let $s$ count the entries equal to one in its
current prefix, excluding the Ferrers part. At that vertex take
$\Lambda_s$, obtained from $\Gamma$ by adding $s$ boxes cyclically
in rows $r+1,\ldots,2r$ from top to bottom. There are at most $2mr$
additions, so each such row grows by at most $2m$. The upper plateau
has enough headroom. The moving rows start strictly decreasing and
remain strictly decreasing since the earlier rows in a cycle receive
their new boxes first. The other rows in the descending tail are
unchanged. In particular $\Lambda_s$ always has $D+1$ distinct
nonzero lengths.

Any at most $r$ consecutive additions use different rows and different
columns. For additions in one cycle this follows from strictly
decreasing row lengths. Across the wrap, the earlier positions in
the next cycle lie strictly above the later positions of the old
cycle and add at strictly larger column numbers. Thus each such
segment is both a horizontal and a vertical strip. Each grid edge
in the last square adds at most $r$ boxes by the margins. The assigned
shapes satisfy both required strip conditions throughout. This argument
also accounts for cells having zero height or width.

For any cell use $\kappa,R,S,T$ in the convention of the exterior
lemma. The difference of the two successive edge lengths is the
cell count. The chosen four shapes therefore give an admissible
input and output. After the forced coordinates are removed, the
coefficient is a minor of the strictly interlacing matrix, up to
sign. It is nonzero. With no star this is the ordinary Cauchy
determinant times nonzero weights. With star it is the same
determinant with one pole taken to infinity after rescaling its
column. Equivalently, an alleged dependence gives a rational
function with numerator degree strictly smaller than the number
of distinct evaluation points. Its zeros force it to vanish and
then all residues and the constant coefficient vanish. The empty
minor equals one.

## 3. Counting the large rectangle

Throughout the **last** $m$ by $m$ square of the final table,
each row and column has already received all its $r$ entries.
The cell count is zero. For some $s$ the four labels there are
$$
 \kappa=\Lambda_{s-r},\qquad R=S=\Lambda_s,\qquad T=\Lambda_{s+r}.
$$
Every tile has $h=k=r$ and no forced labels. The free lists are
precisely the ordinary corners of $\Lambda_s$. There are $D+2$
addable and $D+1$ removable contents. The matrix with star is
square of size $D+2$, and the exterior degree is $r$, neither zero
nor the top degree. Consequently this rectangle alone contributes
$$
 m^2(D+2)=\Theta(b^{11/6})
$$
free row records. In contrast its sum of exterior degrees is
$m^2r=\Theta(b^{5/3})$. The distinction between the full list and
the selected coordinates is material for this layout.

## 4. What support does and does not prove

The fixed table and the specified interior labels give a nonzero
**product of local coefficients**. Other histories can interfere at
a frontier or endpoint. No claim about the amplitude of that product
in the final sum for the fixed input table follows from the product
alone.

In the unrestricted signed-grid space a separate reachability argument
is available. Each chosen frontier label, including its unconsumed
counts, is a valid partial-sweep basis vector. The inverse partial
sweep maps it to a normalized signed-table input. Thus its amplitude
is a nonzero linear functional of the input, possibly with a different
witness at each frontier. A single generic superposition avoids the
finite union of their kernels. This statement gives no useful lower
bound on the probabilities. In particular it need not hold after
restricting the input to the image of any prescribed irrep-seeding
map. An argument relying only on legal local support, however, cannot
discard this history.

The [finite combinatorial test](../../../tests/test_grid_obstruction.py)
checks the margins, shape legality, nonzero minors at small sizes,
and the free-list count. It tests the construction without asserting
that a single fixed-table column avoids cancellation.
