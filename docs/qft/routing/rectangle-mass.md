# A rectangular starting shape and a bound on total added area

Let $\mu=(A^r)$ and $u:\mu\to\lambda$ be any vertical path of
$s=O(K)$ steps with $\lambda$ in a $K$ square, $q\le K$ and
$\ell(\lambda)\le q$. Allow empty steps. Let $m\le K^2$ be a public
upper bound on $d=|\lambda|-|\mu|$. In the notation of
[restricted preparation](collective-reset.md#5-a-sufficient-block-preparation),
the proposed gate bound for consuming $u$ and producing $B_u e_\lambda$
is
$$
              \widetilde O(K^{3-\delta}+K^2+m^{3/2}).             \tag{1}
$$
Here $\delta>0$ is a common saving for the [physical Bell preparation](physical-bell.md)
and [collective reset](collective-reset.md), and the claim assumes
their clean circuit bounds. It also uses the signed grid and
three-halves transform of the working manuscript. Tildes hide fixed
powers of $\log((K+2)/\epsilon)$ for clean vector error $\epsilon$
with arbitrary references and bounded-arity gates. The argument is
analytic. The same bound holds for $d$ singleton steps with **sparse**
output, one column number per singleton. For $s=O(K)$, reversal gives
the result also for a rectangular final shape.

In particular $m=Kb$ with $b=\lceil K^{1-\gamma}\rceil$ and
$0<\gamma<\delta$ gives a power saving over $K^2 b$ even when $s$
is much larger than $b$. At $m$ of order $K^2$ the bound is cubic.
The method needs a rectangular endpoint or an additional reduction.

The main idea is to give **both** axes a tail of degree $d$. Crossing
the tails leaves two rectangular residuals and a nearly full array.
Section 3 gives a direct cost using the [boxed open grid](boxed.md)
if the sharper estimate in §5 is omitted.

## 1. Crossing two tails

Write $X(v,H)=G^\dagger|v,H\rangle$ in the signed row-major grid
convention. Suppose first that, in addition to $u$, we have any H
path $w:\mu\to\lambda$ of $t=O(K)$ steps. The intermediate operation
consumes both paths and prepares
$$
                       X(h_V(\mu)u,h_H(\mu)w).                  \tag{2}
$$
The initial highest V and H paths have lengths $A,r$. Empty
padding after these prefixes can be reinserted later. The physical
table has the following blocks.
$$
 \begin{array}{c|cc}
             &r&t\\\hline
         A& N & E\\
         s& D & C
 \end{array}
$$
Invert the **open** southeast grid at output $u,w$ with southwest
and northeast endpoints both $\mu$. This leaves the physical hit
table $C$ and a pair of old paths $a:\kappa\to\mu$ (V) and
$c:\kappa\to\mu$ (H). They can be entangled. Conservation of
degrees gives
$$
     h=Ar-|\kappa|=d-|C|\in[0,m].
$$
Here $|C|$ counts the ones. The three remaining operations are
precisely the first three of the [four closed calls](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains).

1. Supply $h_V(\kappa)$ of length $A$ and prepare
   $X(h_V(\kappa)a,h_H(\mu))$ on $N,D$. Use the
   [signed transpose](collective-reset.md#5-a-sufficient-block-preparation).
   Before consuming the two paths apply its two chain phases, then
   prepare the transposed array with V highest for $\mu^\top=(r^A)$
   and H path $(h_V(\kappa)a)^\top$. On transposing back include
   the inversion parity of the occupied sites. This is exactly the
   [rectangular residual identity](rectangle-residual.md#1-the-two-short-chains)
   in a frame with $r$ rows and $A+s$ columns. Its small degree is
   $h$ since the H path at $A$ has shape $\kappa^\top$.
2. Apply the forward transform on $N$. This exposes the supplied
   $h_V(\kappa)$ and an H chain $J$ to $\kappa$. Erase that V
   prefix against the terminal shape of $J$. Every component of $N$
   has $h$ holes since its V margins sum to $|\kappa|$. Use the
   [complement identity](open-window.md#1-an-exact-change-of-the-two-boundary-bases)
   with offsets $P=Q=0$, including its input phase on the occupied
   table and its output phase on the recovered paths. Thus only
   degree $h$ needs the ordinary Fourier circuit.
3. Prepare $X(h_V(\mu),Jc)$ on $N,E$ by the rectangular residual
   identity in its original orientation. Here $J$ has length $r$
   and $J_r=\kappa$, again giving degree $h$. This consumes $J,c$
   together, including their common vertex.

Step 2 cancels just the inverse on $N$ in step 1. Step 3 inverts
$E$ and then $N$. Together with the initial inverse on $C$, this
is an allowed inverse order of the actual grid, so no change of
Pieri phases is implicit. Every call in steps 1 and 3 uses the sign
in the [Bell factorization](rectangle-residual.md#3-fix-the-sign-across-all-sectors).
For $h=0$ the degree-zero computations are vacuum maps with the
same phase rules. A zero-area starting rectangle can instead use
the ordinary small grid throughout.

## 2. Returning the H index to highest

Choose $w$ by extending each of the first $r$ rows to its length
in $\lambda$, in order, then appending the remaining rows of
$\lambda$ in order. This takes $q$ H steps with zero padding.
The chain is legal because the preceding row is already at its
final length whenever a row is extended. Put
$$
 Z=(\lambda_1,\ldots,\lambda_r),\qquad
 P=h_H(\mu)w,\qquad P_Z=P|_{[0,2r]} .
$$
The row reset requires one more reference,
$X(h_V(\lambda),P)$ on the same array. The old V prefix of this
reference need not be $h_V(\mu)$.

First prepare $X(h_V(Z),P_Z)$ by (2). Indeed the first $A$ columns
of $Z$ have height $r$, so $h_V(Z)$ **does** have the required
prefix, and both new tails have degree $|Z|-Ar\le m$. Pad V with
empty steps to the final physical row count. Append the physical
columns for the lower rows of $\lambda$ as fixed Ferrers columns.
That is, for $j>r$ the appended column corresponding to $j$ has
its first $\lambda_j$ sites occupied. Apply the phase
$$
 \phi(\lambda)\phi(Z),\qquad
 \phi(\rho)=(-1)^{\sum_i\binom{\rho_i^\top}{2}} .               \tag{3}
$$

To check this equality, replace $P_Z$ temporarily by an arbitrary
H chain $J$ of length $2r$ to $Z$. Both maps from $J$ to the
larger array intertwine the column group $U(2r)$ on the prefix.
For the desired state this follows by processing those columns
first, with the subsequent H steps fixed. For the padded state
the remaining sites are spectators. In row-major order the
infinitesimal generators between adjacent prefix columns act
within each row, so ordinary insertion of the fixed suffix needs
no table-dependent sign. For $J=h_H(Z)$ padded by empty columns
the two arrays agree by the [Ferrers phases](collective-reset.md#3-what-the-reset-gives-on-a-closed-grid)
and (3). This vector generates the prefix irrep, proving equality
also for $P_Z$. The extra $r$ empty H steps can occur before the
appended columns in this check since an empty run is a wire.

Now reset the row action on (2) with this choice of $w$. In the
highest subspace, invert the reference just constructed, prepare
the signed highest Ferrers table for $\lambda$ and undo the
matching reset. The desired change of H index is a row
intertwiner on **every** V path in (2). Consequently the reset
argument applies also when $u$ has been consumed. The $r$ extra
columns have zero degree after the change and can be dropped.
This gives the stipulated $B_u e_\lambda$.

## 3. Costs and controls

All array layouts, complement phases and path manipulations in
§§1–2 take $\widetilde O(K^2)$ gates by sorting and prefix sums.
Compute any subcall margins against the current labels and clear
them against the equivalent description on exit. In particular
$h$ is recoverable from $C$ while completing the other blocks.
It can be erased from $C$ before the outer reset. There is no
saved copy of a path, old corner or hit. Coherently varying
dimensions are padded to common public caps.

Each rectangular residual uses one physical Bell call and a
constant number of [small closed grids](rectangle-residual.md#4-preparation-cleanup-and-cost)
on at most $m$ boxes, costing
$\widetilde O(K^{3-\delta}+K^2+m^{3/2})$ in total. The
complemented grid on $N$ costs $\widetilde O(K^2+m^{3/2})$.
For $C$ both active totals are $d\le m$. Without any refinement
one can use [boxed growth](boxed.md#3-a-quarter-power-for-the-open-grid)
at cost $\widetilde O(K^2+\sqrt K\,m^{5/4})$, since the true peak
is in the $K$ square. This already gives a power saving for
$m=Kb$ in the indicated range. Section 5 below reduces this
charge to $\widetilde O(K^2+m^{3/2})$.

The reference construction uses the same bound once. There
are only a constant number of resets, irrespective of the path.
The isometry changing $P$ to highest commutes with the common
reset schedule. As in [the growth argument](collective-reset.md#5-a-sufficient-block-preparation),
comparing the two forward resets on the ideal inputs charges
the implementation errors and at most twice the leakage.
The inverse reference is used on its ideal image. Allocate
inverse-polynomial fractions of the clean error to the operations
and telescope on their ideal prefixes. This gives (1).

For rectangular $\lambda$ and $s=O(K)$, first reverse the
coupling tensor in a frame of width $\lambda_1$ using the
[signed Hodge maps](physical-bell.md#the-phase-of-the-reversed-tensor).
The new starting shape is rectangular, the total variation of
area is unchanged, and all Bell and reset calls still have
$O(K)$ sides. Apply the stated reversal phase while the strip
lengths are available.

## 4. Singleton tails without a large reset

For $d$ singleton steps allow a sparse input skew word and sparse
physical output on the last $d$ rows. Extract the carrier of the
$S_d$ action on that word, store the irrep $\beta$ and its
original index, and set the carrier to its column-reading
standard tableau. Use the [coherent transfer identity](band-grid.md#1-why-complete-rows-are-useful).
Every occurring $\beta$ fits the $K$ square. Indeed the skew
interval is the multiplicity of $\mu$ on restriction from
$\lambda$ to $S_{|\mu|}\times S_d$. By exchanging the two
subgroups and restricting to $S_d$ first, ordinary branching
requires $\beta\subseteq\lambda$.

The carrier now transforms by sign on consecutive blocks of
degrees $\beta^\top_i$. Compress these to V strips with the
[normalized signed coefficients](../hexagon/grid.tex), including
the content inversion sign. Only $\beta_1\le K$ such strips are
needed. Apply §§1–3 to this compressed path. Expand each physical
wedge row with occupied columns $j_1<\cdots<j_l$ to
$$
       (l!)^{-1/2}\sum_{\pi\in S_l}\operatorname{sgn}(\pi)
         |j_{\pi(1)},\ldots,j_{\pi(l)}\rangle .
$$
This gauge is the [signed placement](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
with partner columns in increasing order. The input compression
uses the adjoint of the signed refinement, so there is no extra
sign for the column-reading seed.

Restore the saved carrier and clear its labels by the inverse
transfer on these singleton registers. The [cut action](band-grid.md#action-of-a-whole-band-at-a-cut)
at the two ends is exactly the skew Young action on $u$ and
ordinary place permutation of the singleton output. In particular
there is no fermionic exchange of the singleton tensor factors.
The entire preparation intertwines these actions, so the transfer
cancels on all multiplicities. The sparse output is sufficient
for its controlled permutations, using sorted joins. Section 5
pays for the initial skew action and the $O(m)$ signed conversion
steps. The extra ordinary Fourier calls have degree at most $m$.
All reset calls occur **between** compression and expansion.

## 5. Open growth near a diagram with few plateaus

Here is a more general auxiliary estimate. Suppose both exterior
shapes of an open grid are within $O(m)$ edits of a known diagram
$\theta$ with at most $g$ positive plateaus, with $g,m\ge1$.
An edit adds or deletes one box, so distance is the sum of
absolute differences of corresponding row lengths. Both active
letter totals are at most $m$. The axes have $O(K)$ signed runs
or use sparse singleton records, with all coordinates polynomial
in $K$. Then the proposed open cost is
$$
            \widetilde O(K^2+m(g+\sqrt{gm})).                  \tag{4}
$$
In particular $g=1$ suffices for the southeast operation in §1.
For the $m=0$ case there is no open crossing.

Use [whole-axis extraction and complete-row bands](open-window.md#2-paying-for-the-smaller-active-problem),
with no virtual attachments to the grid itself. All actual shapes
are within $O(m)$ edits of $\theta$ since either exterior endpoint
can be reached in at most $2m$ unit changes along the current cut.
Reseeding at common reach preserves this property. If one old
plateau produces $k$ different lengths, the old rows there
require at least $\lfloor k^2/4\rfloor$ edits. Include the zero
tail as one additional plateau. Cauchy–Schwarz therefore bounds
all corner counts by $O(g+\sqrt{gm})$. There are
$\widetilde O(m)$ mixed cells and one-box strip conversion steps
by the dyadic band products and harmonic padding. With compressed
vertices, this gives (4) apart from the extraction calls.
Initial and final layouts include any dense $O(K^2)$ array.
There are polylogarithmically many extractions, using the ordinary
transform through $m$ and controlled actions of width at most $m$
in the same edit neighborhood.

### Controlled skew action

For $g>m$ direct adjacent actions fit (4). Otherwise use
$N=gm$ as a **scale parameter**, without assuming that it bounds
the area. At each width $b\le m$ we claim an action charge
$$
            \widetilde O(N^{3/10}b^{6/5}+\sqrt g\,b^{3/2}).     \tag{5}
$$
At $b=m$ this fits (4). Use the [staircase panel recursion](slab-free.md#3-stable-exchange-with-at-most-three-batches-per-chunk)
with [three-halves scales](three-halves.md#3-a-panel-at-every-ambient-scale)
$$
 Z=N^{3/10}b^{1/5},\qquad L=N^{1/10}b^{2/5},\qquad
W=N^{7/10}b^{-1/5}.
$$
Use adjacent generators if $b^8\le N^3$ or $b\le g$, since then
$b^2$ fits (5). The mixed primary pairs cost $\widetilde O(bZ)$
as before, from the lengths of the run pieces. The two same-sign
groups require a virtual suffix. Transpose the reference as well
as the real diagram if needed. The number of positive plateaus
and the edit distance are unchanged by transposition.

**Rounding in an edit neighborhood.** Let $\rho$ be the outer
endpoint of one such group, let $l=\lceil L\rceil$ and define
$$
    F_c(x)=\max(0,c+l\lfloor(x-c)/l\rfloor),\qquad 0\le c<l .
$$
Choose an integer $c$ minimizing the distance of
$\rho'=F_c(\rho)$ to $\theta'=F_c(\theta)$, applied row by row.
This minimum is no larger than the old distance. Indeed the
unclipped differences have fixed sign and average to $x-y$ on
a pair of lengths $x,y$, since the two rounding losses are
uniform on $\{0,\ldots,l-1\}$. Clipping at zero only decreases
absolute differences. The choice is coherent and cheap. Merge the
plateau lists with multiplicities, sort residues modulo $l$ and
compute the aggregate piecewise affine costs by prefix sums.
For each distinct length $x$ the formula changes just after
$c=x\bmod l$. Test both ends of every integer segment, breaking
ties by the smallest offset. The choice depends only on the
unchanged outer shape and reference.

Attach the virtual strips through $\rho_j=\min(\rho,\rho'+j)$
for $0\le j\le l$, a legal chain ending at $\rho$. The reference
$\min(\theta,\theta'+j)$ has at most $g$ positive plateaus.
The distance between these two diagrams is at most the sum of
the distances before and after rounding, by the Lipschitz
inequality for minimum. The reverse-column support argument of
[the virtual sweep](skew-uniform.md#102-coherent-support-through-the-sweep)
adds at most $b$ further deletions on each exposed vertex. Thus
all these vertices have $O(\sqrt N)$ corners since $g\le m$.
By $L\sqrt N=Z^2$ the $O(b/Z)$ real pieces each meeting $l$
virtual strips cost $\widetilde O(bZ)$ in all. The full signed
cut identity and pending-hit phase are unchanged.

At the active cut, each shape encountered during the ordinary
secondary exchange lies within $b$ deletions of $\rho'$. Mark
the rows where $|\rho'_i-\theta'_i|>W/g$. There are $O(N/W)=
O(Z)$ such rows. On the remaining rows there are
$O(g+W/L)$ possible coarse lengths, since each reference plateau
meets a rounded lattice in an interval of width $2W/g$, with
zero allowed separately. The plateau edit estimate now gives
$$
 O\big(Z+g+W/L+\sqrt{b(g+W/L)}\big)=O(Z+\sqrt{bg})
$$
corners, using $W/L\le Z$, $\sqrt{bW/L}=Z$ and $b>g$.
The [linear volume and packed routing](slab-free.md#4-linear-volume-in-each-schedule)
therefore charge $\widetilde O(b(Z+\sqrt{bg}))$ for each
secondary panel apart from children. No virtual cut is used
inside this one panel level.

**Inheritance and layout.** For an action specified by its skew
boxes alone, the changed rows fix their inner and outer lengths.
In each intervening unchanged gap clamp the reference lengths
between the following changed row's outer length and the preceding
changed row's inner length, with lower bound zero and absent upper
bound at the ends. This is a legal monotone filling because the
original interval exists. It minimizes each gap's distance to the
reference, leaves all box coordinates unchanged and hence preserves
every Young matrix. It can be formed by a sorted merge of $O(b+g)$
records in nonbase calls. The empty interval is skipped. The
reference is passed as a compressed list to each child that needs
it, transposed back as necessary. For a child in the secondary
exchange pass $\theta'$ in the appropriate orientation. Its
distance to the coarse endpoint did not increase on rounding.
Choosing a subinterval, reordering its letters and padding by a
supported final row together increase the edit budget by at most
$O(b)$ at this level. No inherited reference uses an intermediate
$\rho_j$. Along a branch widths shrink geometrically after a
bounded number of frames, so the accumulated additive increases
are $O(m)$. This proves the assumed uniform neighborhood bound
also for nested calls. The virtual setup fits
$\widetilde O(b+l\sqrt N)$ using plateau records, and
$l\sqrt N=O(Z^2)=O(bZ)$ outside the direct cases. No call scans
an entire ambient side for each child.

Finally the [staircase contraction](slab-free.md#6-an-explicit-contraction-and-error-budget)
applies separately to both terms of (5), with the same relative
gather and panel weights. The first has width exponent $6/5$,
the second $3/2$, so the latter has no larger child fractions.
Fourier children can be charged directly at their established
three-halves cost. This proves (5) and then (4) up to the same
fixed logarithmic and clean-error convention.

## Checks

The [finite tests](../../../tests/test_rectangle_mass.py) compare
the open inversion, signed transpose, complemented center and
assembled result with direct inverse grids. They also test (3)
with nonhighest prefix paths, the singleton wedge phase and
offset minimization. The [residual tests](../../../tests/test_rectangle_residual.py)
compare the Bell sum with the inverse used on the two sides.
These are amplitude and rounding checks. They do not compile
the reset, the Bell preparation or the recursive gate schedule.
