# Separating the shared hits from the two multiplicity changes

The [incoming frame of a crossed grid](../recoupling/square-recoupling.md#the-two-frames)
has a factorization into two independent induction maps and **one**
smaller closed grid. All three factors are isometries with inverses
on their images. There is no postselection of a common hit irrep
or of the diagonal invariant. The factorization retains the LR
multiplicities even at rectangular cuts with a nonempty old corner.

Two consequences are useful for the search for a quasilinear QFT.

* For four identical square carriers of side $d$, the two induction
  maps become uniform interlacing patterns paired with their complements.
  Together with the [physical output frame](dense-carrier.md) and
  [exterior Hahn block](../recoupling/crossed-hahn.md), the proposed
  cost of the entire signed transform **on that carrier sector**
  is $\widetilde O(d^2)+F(\lfloor d^2/2\rfloor)$, counting a single
  smaller QFT on at most one quarter of the total $2d^2$ letters.
  The smaller call has arbitrary terminal shape. It cannot be
  charged by repeated use of the same square-sector promise.
* Two special cases of the induction map suffice for the
  **unrestricted Young QFT**. The recurrence in §2 has two child
  transforms of total size $n$ and charges the two maps once per
  node. The copy index produced by one is consumed immediately by
  the other. If copies may remain opaque until the root, one
  skew extractor on two widely separated straight diagrams
  suffices. A fast circuit for this extractor remains open.

Tildes in the proposed bounds hide powers of $\log((n+2)/\epsilon)$
for clean isometry error $\epsilon$ with references. Here $F(b)$
denotes one clean controlled QFT or adjoint on sizes up to $b$.

## 1. One induction map per axis

Use the [nine-shape notation](../recoupling/square-recoupling.md#1-the-nine-shapes-and-the-six-multiplicity-indices).
Fix $\kappa,\omega$, put $z=|\omega|$, and consider the V axis
of length $h$, with old part of size $a=h-z=|R|-|\kappa|$.
Take runs of lengths $h_i$ and character $\sigma=-1$.
The same definition on H uses $S,\eta,\beta,v,q,k,k_j,+1$
in place of $R,\xi,\alpha,u,p,h,h_i,-1$.

On one side of the map the registers are
$(\alpha,\xi,u,p,b)$ with
$$
 u:[\xi]\longrightarrow[R/\kappa],\qquad
 p:[\xi]\otimes[\omega]\longrightarrow[\alpha].
$$
Here $u$ is a skew LR embedding, $p$ an ordinary LR embedding,
and $b$ a normalized signed chain in $[\alpha]$ with the given
runs. On the other side store

* the counts $r_i$ of pending hits, with $\sum r_i=z$,
* an old signed chain $x$ from $\kappa$ to $R$ of lengths
  $h_i-r_i$,
* a hit chain $y$ from empty to $\omega$ with the **reversed**
  list of lengths $r_i$ and the same character.

Use the permutation $\pi$ taking the $a$ old positions in order
to the first $h_i-r_i$ slots of each run and taking the last $z$
positions to the remaining slots in **reverse** order. Define
$$
 L_{(r,x,y),(\alpha,\xi,u,p,b)} =
 \left(\frac{d_\alpha \prod_i\binom{h_i}{r_i}}
                  {\binom h z d_\xi d_\omega}\right)^{1/2}
 \left\langle x,y\left|(u\otimes I)p^\dagger
                           \rho_\alpha(\pi)^\dagger\right|b\right\rangle ,
 \qquad d_\nu=\dim[\nu].                                      \tag{1}
$$
A different hit order is possible with a consistent change in
the final matching. Formula (1) is an orthogonal matrix. Before
imposing the signed characters the second space is the induced
representation
$$
 \operatorname{Ind}_{S_a\times S_z}^{S_h}
              ([R/\kappa]\otimes[\omega]).
$$
The reference fiber map $(u\otimes I)p^\dagger$ has squared
Frobenius norm $d_\xi d_\omega$, and different copy choices are
Frobenius orthogonal. Sum its translates over the $\binom h z$
subsets. Taking traces and using Schur orthogonality gives the
normalizer in (1) without the product. Completeness follows by
restriction of $[\alpha]$ to $S_a\times S_z$ and decomposition
of $[R/\kappa]$. Restricting to the prescribed run characters
collects $\prod_i\binom{h_i}{r_i}$ placements with equal signed
coefficients, giving the remaining square root.

**Assembly.** Apply the two maps on their common $\kappa,\omega$,
duplicating only controls. Feed their two hit chains, with shared
terminal $\omega$, to the inverse closed grid on their reversed
margins. Reverse both axes of the resulting table. The two
reversals within $\pi$ put the partners in increasing order in
the physical runs. In particular a V run incurs no further
unrecorded reversal of its internal hit order. Erase the counts
from the table. The output consists of the two old chains and
the original signed table.

To check the assembly, let $s_j$ be the H hit counts and
$c=k-z$. The closed-grid entry on these hit chains and a fixed
table is the normalized signed-orbit matrix element in $[\omega]$.
Its multiplier is
$$
           \sqrt{d_\omega\prod_i r_i!\prod_j s_j!/z!}.
$$
Summing over the two hit chains contracts the two hit indices
against the permutation of their slots prescribed by the table.
This is because both vectors already have the prescribed characters
on the hit groups, so the two signed-chain resolutions of identity
act as identities. Multiplying all three normalizers gives
$$
 \sqrt{\frac{d_\alpha d_\beta}{D\,d_\xi d_\eta d_\omega}
       \prod_i\frac{h_i!}{(h_i-r_i)!}
       \prod_j\frac{k_j!}{(k_j-s_j)!}},
       \qquad D=\frac{h!k!}{a!c!z!}.
$$
Together with the hit contraction this is exactly the
[incoming frame](../recoupling/square-recoupling.md#3-compressing-both-signed-edges).
The $d_\omega^{-1/2}$ factor is the unit Bell normalization.
The hit irrep is consumed inside the inverse closed grid. Keeping
an extra copy would dephase the matching. In particular this
factorization charges the actual coherent hit transform even if
the two separate inductions happen to be easy.

## 2. A balanced merge for ordinary Young output

Split the **domain** positions of a permutation into groups of
sizes $a=\lfloor n/2\rfloor$ and $z=n-a$. Store the sorted subset
of images of the first group, and permutations $g_0,g_1$ of the
two groups using increasing rank on the first image set and
decreasing rank on the second. For singleton runs this is
$g=\pi(g_0\oplus g_1)$ with exactly the order in (1).
Compute the two child Young transforms, obtaining shapes
$\xi,\omega$ and an image and a domain tableau for each.

1. Apply $L^\dagger$ on the subset and the child **image** indices
   with singleton runs, $R=\xi,\ \kappa=\varnothing$ and common
   control $\omega$. The old embedding is identity. This produces
   the parent shape $\alpha$, its image tableau and one copy
   index $p:\xi,\omega\to\alpha$. The two child shapes are still
   needed by the domain indices. The matrix for fixed subset,
   shapes and copy is
   $$
      \sqrt{\frac{d_\alpha}{\binom n z d_\xi d_\omega}}\,
                              \rho_\alpha(\pi)p .
   $$
2. Use $L$ with **no hits**, outer endpoint $\alpha$, old corner
   $\xi$, and $z$ singleton letters of full length one each.
   In the notation of (1) the new hit shape is empty and the
   single old type is the second child $\omega$. This is just
   $p_{\rm skew}:[\omega]\to[\alpha/\xi]$, consuming the second
   child shape and the same copy index. Prepend the first domain
   word of shape $\xi$ to the resulting skew suffix. The prefix
   recovers $\xi$, so erase the remaining child header. This
   assembles the parent **domain** tableau in ordinary Young order.

Indeed the child normalization
$\sqrt{d_\xi d_\omega/(a!z!)}$ times the first multiplier is
$\sqrt{d_\alpha/n!}$. In a parent matrix coefficient the sum
over the stored copy and shapes is
$$
 \rho_\alpha(\pi)
   \sum_{\xi,\omega,p}p\,
     (\rho_\xi(g_0)\otimes\rho_\omega(g_1))p^\dagger
       =\rho_\alpha(g).
$$
This uses the same LR basis on both sides, with no preferred
gauge. It works with any orthonormal, coherently packable copy
basis. The parent prefix may be arbitrarily shaped but its size
never exceeds the local node size.

Let $I(n)$ and $S(n)$ be gate caps for the two operations,
including controlled shapes, multiplicities, cleanup and
precision. Computing or erasing the subset and child permutations
uses sorted joins on $n$ records. For $\widetilde O(n)$-bit
copy indices the recurrence is
$$
       F(n)\le F(a)+F(z)+I(n)+S(n)+\widetilde O(n).
$$
Every depth has total size $n$. With quasilinear $I,S$ this
would prove a quasilinear full transform in ordinary Young
coordinates. Use a per-call error $\epsilon/\operatorname{poly}(n)$
and telescope. Evaluating (1) from dense LR tables
does not give such bounds. The difficult case includes comparable
$a,z$ and arbitrary high-dimensional copy spaces.

### One-sided corollary with arbitrary multiplicity coordinates

For the weaker interface of [one-sided induction](../spin/blade-group.md#1-what-the-binary-subset-sees)
there is a single sufficient target. Given a skew word consisting of
two straight diagrams $\xi,\omega$ with $n$ actual cells in total
and large horizontal separation, extract its ordinary Young type and
one standard tableau, retaining arbitrary work on which the group
acts trivially. Require a clean adjoint on the image. The needed
cost is $\widetilde O(n)$ in the number of **actual cells**. The
word is a shuffle of the two internal standard orders. Use increasing
rank within each component, changing the second child's rank convention
in §2 accordingly.

To see this, choose an integer $M\ge 2n+4n^2/\delta$ for local
error $0<\delta<1/2$. Put $l=\ell(\xi)$ and take the skew diagram
$$
                 (M+\xi_1,\dots,M+\xi_l,\omega)/(M^l).
$$
The content gap between the two parts is at least $M-n$. On this
same order basis let $D$ be the skew action and $B$ the induced
action of [the separated clusters](../growth/skew-unit.md#1-an-induced-model-with-the-same-legal-orders).
Adjacent generators agree inside a component. Across components,
$B$ swaps the letters and the skew Young rotation differs from
this swap by at most $2/(M-n)$ in operator norm. Hence
$\max_g\|D(g)-B(g)\|\le n^2/(M-n)$ by adjacent decomposition.
The polar factor $U$ of the average of $D(g)B(g)^\dagger$
intertwines $B$ with $D$ exactly. Since the average is within
$n^2/(M-n)$ of identity, its singular values lie within the
same distance of one. Thus $\|U-I\|\le 2n^2/(M-n)\le\delta/2$.
The circuit can simply identify the two legal order bases, with
no average or polar computation. Composing the ideal extractor
with $U$ defines the nearby exact one-sided induction map.

Recursively extract just the image index and retain all copies and
child shapes. The [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
is needed just once at the root. This removes the second merge
call **and** the need to align copy bases. Sizes sum to $n$ per
level and a polynomial division of the error suffices. In fact the
[public list of rectangle partners](../spin/blade-group.md#3-a-logarithmic-list-of-rectangles-suffices)
would already suffice, with the same separation applied at its
larger size. Use $M$ within a constant factor of the stated bound,
so cell coordinates have $O(\log(n/\delta))$ bits. The enclosing
shape can have area of order $nM$. An extractor whose cost is
linear in **enclosing area** would not give this conclusion.

## 3. A determinant turns each induction into paired patterns

Now let $R=S=\alpha=\beta=(r^p)$, with $r$ V runs of length
$p$ and $p$ H runs of length $r$. The output and input spaces
in this section refer only to these outside types. The normalized
seeds $b$ in (1) are unique. The common incoming label is
$\kappa\subseteq(r^p)$, with $\omega=\kappa$ and
$\xi=\eta=\bar\kappa$ the rotated complement. All four
incident LR maps have multiplicity one.

Consider H first. Take an ordinary horizontal chain
$$
     \tau_0=\varnothing\subseteq\cdots\subseteq\tau_p=\kappa
$$
with any step lengths, allowing zero. Let $t_j=|\tau_{p-j+1}|-
|\tau_{p-j}|$, the number of hits in physical run $j$.
The only old chain paired with this hit chain is
$$
             \nu_j=(r^j,\tau_{p-j}),\quad 0\le j\le p.          \tag{2}
$$
It grows from $\kappa$ to $(r^p)$ by horizontal strips of lengths
$r-t_j$. On the V side use this same formula with $r,p$
interchanged and $\kappa$ transposed, then transpose the two
chains back. Thus the H hit register is a uniform pattern for
$\kappa$ and the V hit register one for $\kappa'$ in transposed
coordinates. In each case the old register is obtained reversibly
from the hit pattern. The two patterns can be prepared independently.

Here are the amplitudes, including their relative signs. Write
$D_b(\gamma)=\prod_{i<j\le b}(\gamma_i-\gamma_j+j-i)/(j-i)$,
padding by zeros. The H amplitude is, up to one common sign,
$$
            D_p(\kappa)^{-1/2}
                    (-1)^{\sum_{j=1}^p (j-1)t_j}.               \tag{3}
$$
Use the transposed version for V, with magnitude
$D_r(\kappa')^{-1/2}$. In addition multiply V by
$$
                 \operatorname{sgn}(\pi_*)\,
                   \zeta(\tau,\nu)\,\zeta(b).                  \tag{4}
$$
Here $\pi_*$ maps **hits first** in the reversed order of §1
and then old letters in order to their physical positions.
In $\zeta$ use original V coordinates. Concatenate all cells
of the indicated path in run order, sorting within each run by
increasing content. Compute the sign relative to globally
increasing content with ties broken by row. For $\zeta(\tau,\nu)$
concatenate the hit and old paths. For $\zeta(b)$ use the full
column-reading seed. The common sign in (3) is identical for the
two axes and cancels. All these rules are reversible sorts or
scans on $O(rp)$ cells.

**Proof of the matching rule.** The two embeddings into the
same rectangle, in orders $[\bar\kappa,\kappa]$ and
$[\kappa,\bar\kappa]$, agree after the stable block exchange up
to a scalar sign by multiplicity one. This comparison uses the
same two maps on both axes and therefore the same sign. The old
skew embedding is onto because the complement is the only type.
Consequently the matrix element in (1) reduces to the overlap of
the seed with the permuted concatenation of the hit chain and the
old chain, using $\pi_*$. This removes the LR maps from the
calculation.

In H coordinates the two adjacent central runs are now hit
group 1 and old group 1. The seed projects their combined slots
onto the trivial character. Their union must be a horizontal
strip of size $r$ and hence must add one cell in every column.
Starting from $\tau_{p-1}$ the endpoint is forced to be
$(r,\tau_{p-1})$. Project them to that single full strip.
Move it to the very front across the remaining hit runs. At
each exchange of a full strip with a strip of length $l$ the
intermediate shape is uniquely forced in both orders and the
coefficient is $(-1)^l$. For example, in the
[binary raising calculation](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs)
the $l$ two-cell columns are forced, and all $r-l$ free cells
change runs. The raising matrix elements on allowed additions
are positive, so the transfer between the two extremal weights
has positive sign after removing $i^{r-l}$. The full exchange
uses $i^{-(r+l)}$, giving the asserted factor. Equivalently
the free cells form the maximum spin string starting from zero
free selections, with highest weight $r-l$. The forced columns
contribute no raising terms.

The remaining chain is translated down one row. Repeat to
obtain (2) and the total crossing sign in (3). Within a full
positive strip the old-first versus hit-first permutation is
immaterial. For negative strips the Young transposition map
multiplies each ordinary word by its cell-order parity, twisting
the group action by sign. The [signed strip coefficient](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
then leaves exactly the two path parities and permutation sign
in (4).

**Magnitudes.** In an H fusion let $\gamma$ be the shape
before the hit and $\delta$ the shape immediately after it,
dropping the already translated full rows. Write
$x_c=c-1-\gamma'_c$ for the content in column $c$ of the full
strip, $J$ for columns of the hit strip, and $t=|J|$.
The squared overlap of the concatenation with the full strip is
$$
 \binom r t^{-1}\prod_{c\in J,b\notin J}
           \left(1+\frac{1}{x_b-x_c}\right)
       =\binom r t^{-1}\frac{D_r(\delta')}{D_r(\gamma')}.
$$
The first equality divides the full signed strip coefficient
by those for the two pieces. The second is the Vandermonde
ratio under $x_c\mapsto x_c-1$ on $J$. The binomials cancel
those of (1), and the dimensions telescope along the hit
chain, giving the same magnitude for every pattern. The half
map is an isometry and there are $D_p(\kappa)$ patterns. This
proves (3) and likewise (4) by transposition.

## 4. Circuit and scope

For a square set $p=r=d$. Uniform GT preparation has the
[weighted row sampler](dense-carrier.md#3-the-conditional-law-on-one-interlacing-row)
as a direct template. For precision, these are the needed
changes. With $j$ rows the predecessor coordinates $y_i$
lie between successive cuts $x_i=\lambda_i-i$, strictly
above the lower cut. Weyl dimension gives joint weights
$|\Delta(y)|$. Thus take $q(t)=u_t=t$ and $w(t)=1$ in that
construction. The cardinal polynomials $F_i$ on the cuts
now give columns $F_i(t)-F_i(t-1)$ of degrees at most $j-2$,
and the interval sums are still the identity. Their joint
determinant has exactly the desired normalized law. The proof
of [scaling](dense-carrier.md#4-scaling-works-even-for-rare-branches)
simplifies since distances between sites are now integer
differences, so the product comparison with roots moved to
the left ends telescopes without a second quadratic factor.
The half-unit shift again costs a polynomial by harmonic
summation. The contour estimates, off-diagonal ranks and
[adaptive elimination](dense-carrier.md#6-adaptive-elimination-and-erasure)
only use ordered integer cuts of polynomial magnitude, the
scaling bounds and $O(d)$ sites per row. This gives the same
proposed $\widetilde O(d^2)$ gates and workspace per pattern.

Prepare the two uniform patterns, compute their old partners,
and apply (3) and (4). The outer input label $\kappa$ is also
the initial shape of both old chains, so a temporary copy can
be erased from them. Apply one inverse closed grid to the hit
chains and erase the counts as in §1. In other words, for
each $\kappa$ the input frame prepares a normalized vectorization
of the terminal-$\kappa$ part of the closed transform, up to
the displayed gauges and a relabeling of the pattern registers.

The closed table has $z=|\kappa|$ hits. Use the
[complement identity](../recoupling/square-gaussian.md#a-signed-complement-identity-without-a-choice-of-gt-gauges)
when $z>d^2/2$, including its phases. This choice is controlled
by $\kappa$ from the old paths. A single variable-size adjoint
QFT on at most $\lfloor d^2/2\rfloor$ letters suffices. Expand
the signed hit chains by [strip preparation](../induction/strip-fast.md),
apply the adjoint QFT, and undo the normalized signed orbit
shuffles to obtain the binary table. The nonrecursive charge
is $\widetilde O(d^2)$ including coherent lengths, sorting,
synthesis and cleanup. The order-$d^2$ shape and table arrays
also suffice for the temporary data up to logarithms, in
addition to the recursive workspace. Use polynomially divided
error tolerances for all local isometries and their adjoints
on the ideal images.

For the forward square transform use the adjoint of this
preparation, the exterior Hahn block on $\kappa$, then the
physical output frame. In the common real conventions every
LR sign entering the crossed block occurs twice. The resulting
circuit acts on all coherent input channels of the specified
four carrier types. The whole space of binary tables with
equal margins includes other sectors. In particular general hit
sectors in the child QFT are not four-square sectors.

[Dense checks](../../../tests/test_recursive_frames.py) verify
half-map orthogonality including LR multiplicity two, reassemble
the signed incoming matrices including the 135-dimensional
open example, compare the determinant rule and signs through
side three, and merge ordinary Young columns through six
letters including a two-dimensional LR space. They do not
simulate the proposed finite-precision interlacing sampler.
