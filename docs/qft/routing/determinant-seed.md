# A short tail between determinant twists

**Conditional reduction.** The remaining [restricted preparation](collective-reset.md#5-a-sufficient-block-preparation)
can be narrowed to two endpoints that represent the same $SU(q)$
irrep. Every row gains the same number of boxes. One can also fix
the input index of each symmetric-group carrier of the tail to
column reading. One still needs **all its multiplicities** in the
prescribed signed basis. A [split into occupied and empty sites](joint-seed.md#8-full-plateau-count-with-nearly-full-and-nearly-empty-columns)
handles those multiplicities for nearly full and nearly empty
columns at $\alpha=1$. For a single old plateau and one new
coordinate, the [direct harmonic construction](color-harmonic.md#5-consuming-the-actual-column-reading-path)
handles **every** allowed carrier on the prescribed column-reading
line, including the input phase, in quasilinear cost in the layout
size. The general endpoint case is open.

This uses the [physical Bell and localization](physical-bell.md#5-reversing-a-restricted-preparation)
and [collective reset](collective-reset.md) hypotheses, with a common
saving $0<\delta\le 1/2$. The latter uses
[Schmidhuber and Harrow, §§4 and 6](https://arxiv.org/pdf/2612.37677).
We also use the existing three-halves QFT, [bounded-frame skew
action](boxed.md) and [signed strip conversion](../induction/strip-fast.md).
All costs are bounded-arity gate counts. A tilde hides fixed powers
of $\log((K+2)/\epsilon)$ with clean error on the promised input
space including references.

## 1. Sufficient target

Fix rational $0<\gamma<\delta/4$ and $3/4<\alpha\le1$. Use
$$
 b=\lceil K^{1-\gamma}\rceil,\qquad
 \ell=2^{\lceil(1-\alpha\gamma)\log_2 K\rceil},\qquad
 t=2\ell,\qquad m=qt,\quad 1\le q\le K.
$$
Take a diagram $\theta$ in the $K$ square with at most $q$ rows,
all row lengths multiples of $\ell$. Pad to $q$ parts. Set
$$
          \Lambda_i=\theta_i+t\quad(1\le i\le q).
$$
In particular $V_\Lambda\simeq\det^t\otimes V_\theta$ for the
column action of $U(q)$. The two shapes have $O(K^{\alpha\gamma})$
corners. For $\alpha<1$ the lattice spacing grows faster than $b$.

Use the [normalized maps $B_v$](rounded-seed.md#1-the-seed-and-concatenation).
For $\beta\vdash m$ contained in $\Lambda$, take the list of V run
lengths $r=\beta^\top$, padded to $K+t$ entries. The target consumes
a signed path $v:\theta\to\Lambda$ with those lengths, producing
$$
        |v\rangle\longmapsto B_v e_\Lambda
         =G^\dagger |h_V(\theta)v,h_H(\Lambda)\rangle .       \tag{1}
$$
The labels $\theta,\Lambda,\beta$ are retained controls.
The circuit and its adjoint on the image must work coherently.
In fact (1) need only hold on the subspace whose expansion into
singleton steps is in the column-reading line of $[\beta]$ in
each copy in $[\Lambda/\theta]$. Specifying the lengths alone
does not force this condition. A circuit valid on all signed paths
of those lengths also suffices.

If this target costs $\widetilde O(K^{2-\sigma} b)$ for a fixed
$\sigma>0$, the original closed grid has proposed cost
$$
   \widetilde O(K^{3-\Delta}),\qquad
   \Delta=\min\{\sigma,\gamma(4\alpha/3-1)\}>0.                 \tag{2}
$$
For example $\alpha=7/8$ permits an overhead saving of
$\gamma/6$ after all growth calls. The [four closed calls](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains)
and [rounded open reduction](rounded-target.md) then transfer a
fixed saving to the unrestricted Young QFT under their hypotheses.
The comparison scale in (1) is $K^2 b$ even when $\ell\gg b$.
Saving an arbitrarily small power on $K^2\ell$ need not suffice
in that case.

## 2. Making the two endpoints

Start from $u:\mu\to\lambda$ of at most $b$ V steps, with $\mu$
and $\lambda$ in the $K$ square and at most $q$ rows. Retain these
two shapes. Round $\theta_i=\ell\lfloor\mu_i/\ell\rfloor$
and take $\Lambda$ as above. Since
$\lambda_i-\mu_i\le b\le\ell$, we have
$\theta\subseteq\mu\subseteq\lambda\subseteq\Lambda$.

Attach the known paths $A:\theta\to\mu$ and $C:\lambda\to\Lambda$
of the [two-end rounding argument](rounded-seed.md#2-a-rounded-path-with-inexpensive-ends).
Visit consecutive intervals of $d=\lceil K^{1-2\gamma}\rceil$
rows from top to bottom, adding one box per unfinished row at
each step. Use $t$ steps per interval, including empty steps.
There are at most $R=\lceil K/d\rceil$ intervals per path.
Each interval is legal by monotonicity, and each changes at most
$d$ consecutive rows. The combined path $A u C$ has exactly $m$
boxes. It can have up to $2Rt+b$ runs, which can exceed $K$.
We will pass only $K+t$ runs to (1).

Once $B_{A u C}e_\Lambda$ is available, remove $A$ from the left by
the whole-irrep adjoints for its interval factors. Reset the resulting
$B_u$ copy of $V_\lambda$ to get $B_u e_\lambda$ and the history
of $B_C e_\Lambda$ together with its $C$ rows. Erase that history
and those rows by reversing the independent preparation from the
known $C$, as in [the suffix calculation](rounded-seed.md#3-removing-both-ends-without-a-probability-loss).
Only the $V_\mu$ and $u$ rows participate in this last reset.
For each whole-irrep adjoint the active array has the ordinary
prefix copy and one segment of at most $t$ rows. All later factors
are spectators. Thus every call to the physical subroutines is
on side lengths $O(K)$ despite the number of padded runs.

The localized cost is
$\widetilde O(R(K^{3-\delta}+Kd^2))=\widetilde O(K^{3-2\gamma})$.
Even a scan of the entire padded array at every interval costs
$\widetilde O(RK(K+Rt))=\widetilde O(K^{2+(4-\alpha)\gamma})$,
which fits that bound since $\gamma<1/8$.

## 3. The two singleton descriptions

Let $D$ be the ordinary skew Young action on
$[\Lambda/\theta]$. For a standard path $z$ of $m$ singleton
steps define the linear isometry
$$
        T|z\rangle=B_z e_\Lambda
              \in V_\theta\otimes(\mathbb C^q)^{\otimes m}.
$$
The last $m$ rows each have exactly one site occupied, so they
can be stored by their column names. On this space let $D'(g)$
act by **ordinary permutation of the tensor slots**. Then
$$
                         TD(g)=D'(g)T .                       \tag{3}
$$
Indeed, the [grid cut identity](../hexagon/grid.tex) relabels the
singleton image positions on the matching side, and acts on the
same consecutive tableau interval by the Young action. Neither
the prefix V strips nor the H strips are permuted. The latter
have positive sign, so relabeling the partners creates no phase.
In particular permuting two equal occupied column names acts as
$+1$. A fermionic mode permutation of the rows would introduce a
spurious sign here.

For any fixed list of lengths $a$ with sum $m$, let $S_a$ expand
each signed V strip to ordinary orders of its boxes. On contents
$c_1,\ldots,c_k$ in a legal order use the coefficient
$$
 (-1)^{\operatorname{inv}(c)}
 \sqrt{\frac1{k!}\prod_{i<j}\left(1-\frac1{c_j-c_i}\right)} .
$$
Let $P_a$ expand each physical row of degree $k$ into the
normalized alternating tensor of its $k$ column names with positive
amplitude on increasing order. Empty factors contribute scalar one.
The [signed grid convention](../hexagon/grid.tex) gives exactly
$$
                 T S_a|v\rangle=P_a B_v e_\Lambda .           \tag{4}
$$
To check the phase, resolve one V run at the initial cut. Its
partners are distinct H runs. Their reference order is increasing
column number, and permuting the V slots contributes their sign.
The H reference shuffle is positive. At the final cut the same
character line has the displayed increasing-content gauge. The
old prefix and the H path are unchanged under both resolutions.
The normalized shuffle factors therefore give (4) run by run.
All compressed physical factors use the same row order.

## 4. A single call on all the multiplicities

Apply $S_a$ to $A u C$, where $a$ is its list of lengths. Keep
$a$ so that its original blocks can be recovered on the physical
output. Use the [carrier extraction](band-routing.md#1-interfaces-and-reseeding)
for $D$. For any isometric copy $J$ of $[\beta]$, the extraction
acts by
$$
  J|j\rangle\ \longmapsto
       d_\beta^{-1/2}\sum_i |\beta,i,j\rangle J|i\rangle .
$$
Save $j$ and a copy of $\beta$, substitute the ordinary column
reading $s_\beta$ for $j$, and invert the extraction. The remaining
state is $J|s_\beta\rangle$ for **every** copy simultaneously.
Every constituent satisfies $\beta\subseteq\Lambda$. Indeed the
skew module embeds in the restriction of $[\Lambda]$ to the last
$m$ letters by fixing a prefix. Conjugate this subgroup to the
first $m$ letters and use Young branching. Hence $\beta_1\le K+t$
and $\beta^\top_1\le q$.

The successive column intervals act by sign on $s_\beta$.
Consequently $S_r^\dagger$ compresses $J|s_\beta\rangle$
with $r=\beta^\top$. It uses the actual signed inverse, retaining
all relative phases. Apply (1) once and then $P_r$. By (4) this
gives $TJ|s_\beta\rangle$. Equation (3) makes $TJ$ an isometric
copy with exactly the same carrier convention. Apply the extraction
for $D'$, restore $j$ in place of $s_\beta$ and clear the saved
$\beta$ using the exposed type. Erase the known column reading
from that same type before undoing the extraction. The result is
$TJ|j\rangle$ and no saved carrier data. No operation needs to
name $J$ or compare two independently chosen bases of copies.

Finally apply $P_a^\dagger$. The input is in the required image by
(4), even on entangled path superpositions. Erase $a$ against the
physical row populations. This produces $B_{A u C} e_\Lambda$
with the exact signed normalization used in §2. The original tail
lengths are never copied across an operation that mixes them
without first arranging this erasure.

## 5. Counting the two actions

Use public capacity $M=2K\ell$ for the $m$ new letters.
The two pairs of extractions cost a constant number of $F(M)$
calls, controlled skew actions on $M$ letters in an $O(K)$ frame,
and ordinary slot permutations. The [boxed action](boxed.md)
and [three-halves transform](slab-free.md) give
$$
 \widetilde O\big(M^{3/2}+K^{1/3}M^{4/3}+K^2\big)
          =\widetilde O(K^{3-4\alpha\gamma/3}).
$$
The physical action sorts $m$ column labels by destination and
leaves the old array alone. A layout with $q$ qubits per singleton
would exceed this estimate. Use a list of occupied columns,
sorting and taking the sign of each internal permutation for the
[wedge conversion](../hexagon/circuits.tex). This costs
$\widetilde O(M)$ beyond scans of the input and output arrays.
Use sorted joins on prefix lengths to generate the signed strip
lists, with capacity $\lfloor M/i\rfloor$ at decreasing length
rank $i$. The [signed strip preparation](../induction/strip-fast.md)
then costs $\widetilde O(M)$ for all nonempty runs. Coherent size
padding, the $O(K^2)$ array of the rounded call, and the $O(K(K+Rt))$
original array fit the same overhead. Use one polynomial division
of the error and telescope on the ideal images, including the
physical reset errors as in the [two-end reduction](rounded-seed.md).

The old $O(K/b)$ growth calls now cost the overhead above plus the
price of (1) at each call, giving (2). This proof only reduces the
remaining multiplicity problem. Even though $t$ full vertical
strips of height $q$ connect the same endpoints, that one vector
does not generate arbitrary carriers or their multiplicities.

The [small checks](../../../tests/test_determinant_seed.py) compare
all singleton grid columns with the signed compression and expansion,
then restore the whole matrix with the two sets of group matrix
units. They include the shift-one case with two copies of $[2,1]$
and shift-two cases. The identities in §§3–4 hold for any integral
shift. These tests do not implement the hypothesized cost of (1).
