# A rectangular residual is a Bell pair of smaller grids

Consider the [restricted inverse preparation](collective-reset.md#5-a-sufficient-block-preparation)
with $s\le b\le K$ vertical tail steps, $q\le K$ columns and
$O(K)$ physical rows. Suppose **the starting shape alone** is a
rectangle $\mu=(A^r)$. The tail and the final shape $\lambda$ are
arbitrary. Under the [physical Bell preparation](physical-bell.md)
hypothesis, a proposed gate bound for the whole seed is
$$
   \widetilde O\!\left(K^{3-\delta}+K^2+K(b+1)^2+(Kb)^{3/2}\right).
                                                               \tag{1}
$$
Here $\delta>0$ is the fixed Bell and reset saving. The bound is
strictly below $K^2b$ by a power when $b=\lceil K^{1-\gamma}\rceil$
and $0<\gamma<\delta$. The [reversal of the tensor](physical-bell.md#5-reversing-a-restricted-preparation)
gives the same conditional bound when **the final shape alone** is
rectangular. This is a promised family. A general rounded endpoint
can have several plateaus and need not give a one-dimensional row
representation.

The factorization below is exact, including its phase for coherent
shape and path controls. The gate count also uses the working
manuscript's signed grid and three-halves transform bounds.

## 1. The two short chains

Write $X_{p,q}(v,H)=G_{p,q}^\dagger|v,H\rangle$ for a physical
array in the row-major convention of the
[closed transform](collective-reset.md#3-what-the-reset-gives-on-a-closed-grid).
Let $J$ be any horizontal chain from empty to $\mu$ in $q=r+t$
steps. For $\rho\subseteq(A^h)$ set
$$
  C_h(\rho)=(A-\rho_h,\ldots,A-\rho_1)
$$
with zero padding and omission of trailing zeros. Put
$$
  Y_j=C_j(J_j)\quad(0\le j\le r),\qquad
  Z_l=C_r(J_{q-l})\quad(0\le l\le t),\qquad
  \alpha=C_r(J_r),\quad m=|\alpha|.
$$
The first chain is horizontal by complementary interlacing.
The second rotates a skew diagram by $180^\circ$ and reverses its
order, again giving a horizontal chain. Both have terminal shape
$\alpha$. Their common size is just the number of boxes added
**after** step $r$ of $J$. This is a bijection of chain labels
with pairs $Y,Z$ having the indicated common endpoint.

For a binary $A\times q$ table define $T$ to split after column
$r$, complement the bits of the left block and reverse the column
order in the right block. These are ordinary bit operations with
**no fermionic sign**. Let $v$ range over all vertical chains of
length $A$ to $\alpha$, with empty steps allowed. Their number
$D_\alpha=\dim V^{(A)}_{\alpha^\top}$ uses the row group.
Then
$$
 \boxed{\displaystyle
 T X_{A,q}(h_V(\mu),J)=
 \frac{(-1)^{A\binom r2}}{\sqrt{D_\alpha}}
 \sum_v X_{A,r}(v,Y)\otimes X_{A,t}(v,Z).}                     \tag{2}
$$
Zero-width and empty blocks have their vacuum convention.

## 2. Why the row labels form a Bell pair

The total $U(A)$ action on the physical rows has type
$\mu^\top=(r^A)$, the one-dimensional character $\det^r$.
First split the exterior space into the left and right blocks by
the signed permutation of modes. Apply the real Hodge complement
in the left block, taking its entire row-major list of $Ar$ sites
as one ordered basis. For an ordered occupied set $i_1<\cdots<i_n$
this complement has sign $(-1)^{\sum_l(i_l-l)}$. It intertwines
the left action with its conjugate times $\det^r$, since there
are $r$ columns. Finally apply the signed column reversal on the
right. The resulting state is invariant under the conjugate row
action on the left and the ordinary row action on the right.

These three operations agree with raw $T$ up to a scalar on a
fixed $J$. Indeed put $n_i$ for the left counts by row, $k_j$
for the left counts by column, and $n=\sum n_i$. The right row
counts are $r-n_i$ since the total row character is $\det^r$.
The three sign exponents sum to
$$
 \sum_{i<j}(r-n_i)n_j+
 \sum_i(i-1)r n_i+\sum_j j k_j-\binom{n+1}2+
 \sum_i\binom{r-n_i}2.
$$
Modulo two this is $A\binom r2-rn+\sum_j j k_j$, fixed by $J$.
Consequently the raw operation also gives a row invariant.

To identify the other labels, process any prefix of columns first
in the forward grid. The row type on that prefix of length $j$ is
$(J_j)^\top$, since the remaining sweep preserves the H prefix.
For $j\le r$ the first $j$ complemented columns therefore have row
type $C_j(J_j)^\top$, by the determinant twist. For a suffix of
$l$ columns the original row type is the determinant twist by
$r$ of the dual of the type on the other $q-l$ columns, hence
$C_r(J_{q-l})^\top$. Indeed the row tensor product contains
$\det^r$ only for such a pair. Reversal puts these columns first
in the right block. These statements hold also for raw $T$ by
the scalar-sign calculation. Equivalently the prefix row types
are the H chain labels of each block. This pins down exactly $Y$
and $Z$, leaving the row-invariant line on the right of (2).
The matrices are real in the occupation basis, so that line has
the displayed equal, positive coefficients up to one overall sign
which might still depend on the path.

## 3. Fix the sign across all sectors

The adjacent column raising operator $E_{j,j+1}$ on occupations
moves a bit from column $j+1$ to the empty site immediately to
its left in the same row, with coefficient $+1$. In the H chain
basis it has strictly positive entries for each legal transfer
of one box between those steps, with the other shapes unchanged.

For a direct check of positivity, refine the two horizontal runs
to ordered letters. For run lengths $k,l$, the raising matrix is
$\sqrt{(k+1)l}$ times the overlap of the two normalized symmetric
refinements at $(k,l)$ and $(k+1,l-1)$. This is the positive-run
version of the [split overlap](pair-polar.md#1-overlap-on-a-fixed-group-module).
On words, a distinguished letter of the second group is moved to
the first. Symmetrizing the other letters gives the square-root
factor by counting its possible positions. The common ordinary
grid intertwines these two embeddings. All legal horizontal
refinements have positive coefficients by the [strip formula](../hexagon/grid.tex).
For a legal transfer there is a common refinement adding the
transferred box immediately after the first $k$ letters.
The column action is independent of the V chain.

For $j<r$ or $j>r$, raw $T$ turns this operator into an adjacent
lowering operator on the corresponding block. Thus for fixed
$\alpha$ the sign is the same on chains linked by one such move.
The graph is connected separately on $Y$ and $Z$. In the
semistandard filling, change entries one unit at a time to their
row numbers, processing top to bottom and left to right. The
previous row is already minimal and entries to the right cannot
obstruct a decrease. A move in either small chain gives a legal
move in $J$ by the bijection in §1.

At the seam $j=r$, raw $T$ turns raising into
$\sum_i D_i^{(r)}\otimes D_i^{(t)}$, where $D_i^{(h)}$ deletes
a bit at row $i$ of the last column of the corresponding block,
with zero for an empty site. There is **no sign** on a deletion.
For a nonempty $\alpha$ delete the final box of its last row to
obtain $\alpha'$. To connect these two sectors choose $Y,Z$ to
fill the rows before the last in row order, insert empty steps,
then fill the last row in the last step. Use the same choices
with the shortened last row for $\alpha'$, keeping the final
step empty if necessary. This fits because the height of $\alpha$
is at most $\min(r,t)$. It gives a legal seam transfer in $J$.

Between the two positive Bell sums of (2), every contribution
indexed by $i,v,v'$ is a square up to positive normalization.
Indeed the two small arrays differ only by vacuum columns before
the last one. After deleting that padding the two deletion matrix
elements agree, and they are real. The sum is nonzero by the
strict positivity of the original seam transfer. Hence the two
sectors have the same sign. Repeating gives $\alpha=\varnothing$,
where the [Ferrers phase](collective-reset.md#3-what-the-reset-gives-on-a-closed-grid)
is $(-1)^{A\binom r2}$. This proves (2).

## 4. Preparation, cleanup and cost

On the original restricted seed, undo only the last $s$ V rows
against the highest H path to $\lambda$. The exposed bottom shape
at column $j$ is the truncation of $\lambda$ to its first $j$
parts. Above it each V step removes at most one box from each row.
Also $\mu_i\le\lambda_i\le\mu_i+b$. Thus every nontruncated part
is within $b$ of either $A$ or zero, including on intermediate
branches. There are $O(1+b)$ plateaus. The signed compact cells
therefore cost $\widetilde O(K^2+K(b+1)^2)$ for this part. They
leave a physical table on the last $s$ rows and a coherent chain
$J$ to $\mu$ on the earlier rectangle. In particular
$$
   m=\sum_{i\le r} (A-(J_r)_i)\le rb\le Kb.
$$
One must consume $J$ even when entangled with the new table.
The remaining $X(h_V(\mu),J)$ is supplied by (2).

Compute $Y,Z$ reversibly and remove $J$ by the inverse bijection.
Prepare the [physical Bell state](physical-bell.md) of row type
$\alpha^\top$ with the other chain highest, using common padded
dimensions. Its two factors are real copies with identical basis
conventions. Apply the ordinary closed transform to those two
arrays, giving the normalized sum of duplicate $v$ labels and
two known highest H paths. Erase those paths using $\alpha$,
supply $Y,Z$ instead and clear the extra $\alpha$ header from
their terminals. Apply the two smaller inverse grids, undo $T$
and insert the sign in (2). Extra empty V rows after the original
width $A$ can be reattached as vacuum. There is no retained copy
of $J_r$ or the Bell label. Row and column margins and the common
degree used as controls for the smaller transforms can be erased
against physical occupation counts. Use sorted joins and empty
padding for coherent dimensions.

All four small grids have mass at most $Kb$ even if their
physical tables have $O(K^2)$ sites. Each costs
$\widetilde O(K^2+(Kb)^{3/2})$ by embedding the normalized signed
matching orbit, applying the [ordinary Young transform](../hexagon/main.tex)
or its adjoint and converting the signed strips. Indeed every
straight subdiagram at this degree has $O(1+\sqrt{Kb})$ corners.
There are $O(Kb)$ actual letters, so even the [compact deletion
circuits](../hexagon/circuits.tex) fit this charge. Use public
total capacity, routing by rank as in [the open grid](open-window.md#2-paying-for-the-smaller-active-problem).
Empty runs are masked. The $K^2$ term includes scans of the
physical table. The Bell call costs $\widetilde O(K^{3-\delta})$.
All formulas hold with unchanged reference registers. Divide
the requested clean error by a polynomial in $K$ and telescope
the physical operations on the ideal inputs. This gives (1).

For rectangular $\lambda$ use the [reversed tensor](physical-bell.md#the-phase-of-the-reversed-tensor)
in a frame of width $\lambda_1$. Then $\lambda^*$ is rectangular,
and the specified Hodge and path phases and Bell conversions
return the original seed. For the empty rectangle the conversion
reduces to a small grid. Neither argument covers the case in which
both endpoints have several nontrivial plateaus.

The [tests](../../../tests/test_rectangle_residual.py) compare
every coefficient in (2) for small rectangles, including repeated
weights and variable intermediate shapes. They use explicit real
Bell sums. They do not implement the fast physical Bell preparation.
