# The whole descent from one kernel per color histogram

The two symmetric-group actions let us reconstruct the **entire**
[joint descent](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
from one matrix at the identity matching per color histogram.
For the shortest horizontal reference, one index of that matrix
always belongs to a specified multiplicity-one irrep. The remaining
task in (5) is a single normalized isometry on multiplicities.
It includes no intermediate shapes or trajectories.

The reconstruction overhead at the determinant endpoints is
$\widetilde O(M^{3/2}+K^{1/3}M^{4/3}+(1+G)K^2)$, small enough for
$\tau=1/3$ **for the overhead alone**. A corresponding fast circuit
for (5) remains open. Section 4 gives a block-permutation formula
for every required scalar. Section 5 eliminates the known reference
call on the balanced staircase. An [overlap estimate](color-overlap.md)
rules out loading equal squares and simply projecting to the answer.

## 1. Use the two actions only once

Use singleton labels for a moment. Let $V_{\lambda}=[\lambda/\theta]$
with orthogonal skew action $D_\lambda$, and put
$n=|\theta|$, $m=|\lambda|-n$. Include the terminal closed inverse
at the empty anchor in the descent. A match is labeled by the
pass at which it was emitted, starting at zero. There are
$k=1+g(\theta)$ colors. Use the original slot names, undoing all
known reversals. For a permutation $\pi$ from H to V and a color
word $c$ indexed on V, the [cut action](hit-expectation.md#4-a-cumulative-bound-on-every-h-carrier)
gives the isometric intertwiner
$$
 W:\bigoplus_\lambda V_\lambda\otimes V_\lambda
    \longrightarrow \mathbb C[S_m]\otimes(\mathbb C^k)^{\otimes m},
 \qquad (a,b):(\pi,c)\longmapsto(a\pi b^{-1},ac).
$$
Here $(ac)_i=c_{a^{-1}i}$. The arrow may have proper image.
For one peak define the real kernel
$$
                  K_c[v,h]=\langle 1,c|W|v,h\rangle .
$$
Transport by $(1,\pi)$ and by $(a,a)$ gives
$$
 \langle\pi,c|W|v,h\rangle=(K_cD_\lambda(\pi))[v,h],
 \qquad K_{ac}=D_\lambda(a) K_c D_\lambda(a)^T.                 \tag{1}
$$
In particular, one ordering of each histogram suffices.

Let $J:[\alpha]\to V_\lambda$ be any real isometric embedding on H.
Fourier transform just $\pi$ in the real Young convention. For H
input $J|j\rangle$, the result has type $\alpha$, second index $j$
and the following isometry on V by Schur orthogonality,
$$
 C_J|v\rangle=
    \sqrt{\frac{m!}{d_\alpha}}\sum_{c,a}
          (K_cJ)[v,a]\ |c,a\rangle,\qquad d_\alpha=\dim[\alpha].
                                                               \tag{2}
$$
Its target action is the permutation of color slots times
$\rho_\alpha$ on $a$. This is also a useful one-sided form of the
task. No measurement of the identity permutation is involved.
Postselecting that permutation in a uniform right index would
have probability $1/m!$.

## 2. Why the prescribed H reference always works

For any skew diagram $\lambda/\theta$ put
$$
        \alpha_j=\#\{i:\lambda'_i-\theta'_i\ge j\}.
$$
The shortest reference adds one box in every unfinished column
per step. It is the **only** horizontal path of lengths $\alpha$.
After $j$ steps it attains the sum of all individual column
capacities $\sum_i\min(j,\lambda'_i-\theta'_i)$, forcing each
column height. This path exists by monotonicity of both endpoints.

The dimension fixed by the product of the row subgroups of $\alpha$
is thus one. Every copy of $[\alpha]$ contributes its row-reading
line. To see that this type occurs, take any contributing type
$\sigma$. Its row-reading vector gives a horizontal path of lengths
$\sigma$ in the skew module. Thus $\sigma$ is dominated by $\alpha$
by the same capacity bound. Conversely an $\alpha$-invariant
in $[\sigma]$ gives a horizontal path of lengths $\alpha$ to
$\sigma$ from empty. After $j$ steps it has at most $j$ rows, so
$\sigma$ dominates $\alpha$. This proves the claim and fixes $J$
uniquely by requiring the row reading to give the positive strip
expansion of the reference. Its preparation or a separate LR
transform is not a prerequisite for using (5) below.

## 3. The normalized problem on representatives

Fix the V type $\beta$. Use the following copy register, with no
choice of LR basis, for each isometric embedding $I:[\beta]\to V_\lambda$,
$$
        |I\rangle=\frac1{\sqrt{d_\beta}}\sum_i |i\rangle I|i\rangle.
$$
The notation extends linearly to the space of embeddings. In
particular orthogonal copies give orthonormal states. Use real
embeddings as a basis and extend amplitudes complex linearly.
By [carrier extraction](band-routing.md#1-interfaces-and-reseeding)
the input $I|b\rangle$ gives $|I\rangle$ and the saved index $b$.
Applying (2) to its path leg would give a diagonal invariant with
coefficients
$$
         \sqrt{\frac{m!}{d_\alpha d_\beta}}\ (I^T K_c J)[i,a].
                                                               \tag{3}
$$
This is the physical encoding of the
[Kronecker multiplicity](color-rank.md#1-exact-multiplicity-space).

Let $z=(z_0,\ldots,z_{k-1})$ be a weak composition of $m$, with
$L_z=m!/\prod_r z_r!$. For $c_z$ put the odd colors in increasing
order followed by the even colors in decreasing order. Thus all
hits of color zero are last. Erasing these and reversing the
other slots gives the same convention for the decremented colors.
Choose the stable permutation $a_c$ carrying $c_z$ to $c$.
By (1),
$$
       I^T K_c J=\rho_\beta(a_c)(I^T K_{c_z}J)\rho_\alpha(a_c)^T .
                                                               \tag{4}
$$
The middle matrix intertwines the stabilizer
$\prod_r S_{z_r}$. The choice of transversal does not affect (4).

It suffices to implement just
$$
 \boxed{\displaystyle
   |I\rangle\longmapsto
     \sum_z\sqrt{\frac{m! L_z}{d_\alpha d_\beta}}\,
       |z\rangle\sum_{i,a}(I^T K_{c_z}J)[i,a]\,|i,a\rangle .}     \tag{5}
$$
All parameters including $\lambda=\Lambda$ are retained controls.
This is an isometry by (2)–(4). Different copies are orthogonal
**after** the sum over histograms. No individual summand is assumed
to be an isometry.

Here is the circuit outside (5).

1. Expand the specified V strips to singletons and extract the V
   copy as above. Its column-reading index is known under the
   [determinant promise](determinant-seed.md#1-sufficient-target).
2. After (5) prepare the uniform word of the recorded histogram.
   A uniform permutation of $m$ slots, factored into the stable
   transversal and an independent uniform permutation within each
   color, suffices. Erase the latter by inverse uniform preparation
   using the known lengths. This works at coherent sizes using
   factorial digits and [sorted joins](carrier-resources.md#1-uniform-controls-and-reversible-data-access).
   Apply (4) on the two straight words, then erase $z$ by counting
   colors. This gives (3) with the correct norm on every orbit.
3. Restore the V index by inverse extraction for the action on
   (2). Attach the known H index $j$ and use the inverse $S_m$
   Fourier transform on $\alpha,a,j$. This returns the colored
   matching with its two prescribed carrier indices.
4. Compress the two run characters as below. Keep the terminal
   physical table for the [ascent](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone).
   The ascent needs no saved intermediate corner.

Every step reverses on its image. In particular (5) also follows
from a fast descent with the same overhead. The multinomial factor
in (5) matters. Expanding the orbit from a **normalized** block
has no further probability loss. A block encoding of the raw
matrix element in (1) does not automatically supply that
normalization. The same issue occurs for the
[fixed set of hit slots](colored-jm.md#6-a-whole-rectangle-component-from-two-interval-products).

### Removing the remaining indices inside each color

There is an alternative to an explicit Kronecker transform. Write
$H_z=\prod_r S_{z_r}$ on the consecutive equal-color intervals,
$\nu=\boxtimes_r[\nu_r]$ and $d_\nu=\prod_r d_{\nu_r}$.
In the restrictions to $H_z$ choose real orthonormal copies
$U:\nu\to[\beta]$ and $V:\nu\to[\alpha]$. These are two ordinary
iterated Littlewood–Richardson (LR) multiplicities. Schur's lemma
gives an orthonormal basis $UV^T/\sqrt{d_\nu}$ for the allowed
matrices in (4), ranging over the **same** tuple $\nu$ on both
sides. Thus the output of (5) can equivalently be the paired LR
copy registers with amplitudes
$$
      \sqrt{\frac{m! L_z}{d_\alpha d_\beta d_\nu}}\,
           \operatorname{Tr}(U^T I^T K_{c_z}J V).                 \tag{5a}
$$
This is a matrix of scalar coefficients between specified physical
copy spaces. No canonical enumeration of copies is needed.

In detail, store $U$ as $\sum_b |b\rangle U|b\rangle/\sqrt{d_\nu}$
and $V$ in the same way. Apply inverse extraction for the restriction
of $[\alpha]$ to $H_z$, taking the input index from the first
register of the $U$ encoding. This consumes the $V$ encoding and
produces
$$
                  d_\nu^{-1/2}\sum_b U|b\rangle V|b\rangle ,
$$
exactly the vectorized matrix needed by (5). In the other direction,
extracting just the H index creates both copy encodings. This
transfer is deterministic, requires no postselection and prepares
no separate maximally entangled tableau state. Give the one remaining
copy of the type tuple to the inverse extraction, so the tuple
disappears coherently. If the
copies are supplied on fixed reading lines instead, extract both
first and clear the known indices.

For all colors together this change costs
$\widetilde O(M^{3/2}+K^{1/3}M^{4/3}+(1+G)K^2)$ or less.
Use the [dyadic schedule](wreath.md#one-bucket-at-a-time) for the
interval Fourier calls and skew actions in the two straight
words. A size-$b$ interval is priced at
$\widetilde O(b^{3/2}+K^{1/3}b^{4/3})$, plus the common layout.
On the staircase $\nu_r\subseteq\alpha\cap\beta=((2t)^t)$
by branching, so $z_r\le2t^2$. With $k$ public intervals of
this capacity the extraction work, excluding the layout, is only
$\widetilde O(k^{4/3}t^3)$ compared with break-even $k^2t^3$.
The global reconstruction still incurs the cost below.
The open part in this version is preparing the joint amplitudes
(5a), including their phases across the two LR spaces.

The [polar construction](color-polar.md) implements (5a) in one
transfer through a common subspace, with an inverse singular-value
cost. [Balanced LR trees](color-tree.md) also give equivalent local
copy registers. A [unitary rotation](color-pulse.md) treats all hits
of a single color simultaneously, and the [two-color Hahn circuit](color-hahn.md)
solves the compact transformation for matched rectangles.

### Signed orbit convention

Within each V run order the edges first by the color priority of
$c_z$ and then by original H run. The sign is the parity of
returning that list to the actual V slot order, multiplied over
V runs. A repeated pair of runs in one color gives zero. Otherwise
the amplitude per labeling is this sign divided by the square
root of the product of factorials of **all** V and H run lengths.
Indeed the stabilizer inside the run groups is trivial and the
H character is positive. For the sign, hits follow survivors and
are in current H order. Passing to the child reverses both axes,
so the order within one color always agrees with the original H
order. For different colors the earlier one follows the later
one exactly when the earlier has even index. Reversing the
residual signed path introduces no extra sign since both the
contents and their order reverse. This proves the rule including
all relative phases across histograms.

### Cost

At $M=2K\ell$, $G=O(K^\gamma)$ and $\ell\asymp K^{1-\gamma}$,
the extractions, inverse QFT and controlled actions cost
$\widetilde O(M^{3/2}+K^{1/3}M^{4/3}+K^2)$ by
[bounded-frame routing](boxed.md). The two straight shapes fit
the peak by branching. Word permutations use sorted records.
The orbit conversions and scans of the tables fit
$\widetilde O(M+(1+G)K^2)$ by the [strip conversion](../induction/strip-fast.md)
and the factorial-digit method. Use a polynomial split of the
error on the ideal images, including reference systems. No
enumeration over histograms occurs **outside** (5).

If (5) costs $\widetilde O(M^{3/2}(1+G)^{1/2-\tau}+(1+G)K^2)$
for some $\tau>0$, then the [joint seed budget](joint-seed.md#the-remaining-exponent)
gives closed saving $\gamma\min(\tau,1/3)$ and a strict
unrestricted exponent saving under the stated Bell and reset
hypotheses. This remains conditional on the uniform implementation
of (5), including its adjoint on the image.

## 4. A formula for the matrices using just block swaps

For the canonical word write $s=m-z_0$. Let $v,h$ be two
singleton chains from $\theta$ to $\lambda$. Require the two
paths to agree at all times $s,s+1,\ldots,m$, or return zero.
Let $\rho$ be the shape at time $s$, and $v_-,h_-$ the first
$s$ steps. For each $\kappa\subseteq\theta$ of size $n-s$
write $a,c:\kappa\to\theta$. In $[\rho/\kappa]$ take $S_s$
to be the Young action of the **single permutation** exchanging
the first and last blocks of $s$ letters in order. With stars
denoting the joint rotated complement in the tight frame of
$\theta$ and $K'$ the kernel at $\theta^*,\kappa^*$ for the
histogram $(z_1,\dots,z_{k-1})$, we get
$$
 K_{c_z}[v,h]=
 \sum_{\kappa}
 \sqrt{\frac{d_\lambda d_\kappa(n!)^2}
             {d_\theta^2(n-s)!(n+m)!}}
 \sum_{a,c}
     \langle c\,v_-|S_s|a\,h_-\rangle\,K'[a^*,c^*].            \tag{6}
$$
Here concatenation identifies the shared endpoint. If $s>n$
there is no term. With $s=0$ the result is just
$\sqrt{d_\lambda n!/(d_\theta(n+m)!)}\,\delta_{v,h}$, including
the empty anchor. All canonical kernels are symmetric by induction.

To verify (6), complete both old prefixes in the full Fourier
transform of $S_{n+m}$ and fix the direct matches at the last
$z_0$ positions. With these and no other tail hits, every full
permutation has the form
$$
                (u\oplus 1_m)\,w\,(v'\oplus 1_m)^{-1},
$$
where $u,v'\in S_n$ and $w$ swaps the last $s$ old positions
with the first $s$ new positions. The common stabilizer is
$S_{n-s}$. In matrix entries, $w$ fixes the suffix after the
two exchanged blocks, enforcing the agreement at and after $s$.
It fixes the first $n-s$ slots, so their two indices agree and
have shape $\kappa$. On the middle slots its matrix is exactly
the one displayed in (6). The left old suffix is paired to the H
tail, hence its chain is $c$, and the right suffix has chain $a$.

For fixed old external indices, the product of the two
$[\theta]$ entries summed over the common $[\kappa]$ index has
squared norm $(n!/d_\theta)^2 d_\kappa/(n-s)!$ by orthogonality,
dividing out the stabilizer. Distinct internal labels are
orthogonal. These are the normalized old-side functions of the
[open cut](../hexagon/grid.tex). Explicitly the constant at the
cut is the product of the two $S_n$ Fourier normalizations divided
by the $S_{n-s}$ normalization. This fixes the positive gauge.
Multiplying the norm by $\sqrt{d_\lambda/(n+m)!}$ gives the
coefficient in (6). Both remaining chains are now turned and
the identity matching on the surviving ranks stays the identity.
This completes the contraction.

Thus the fixed-histogram computation can dispense with all
individual cell amplitudes. The inner expression is a contraction
of a realigned permutation matrix with the next kernel. Running
a permutation circuit on one pair of adjacent words does not
implement this contraction as a normalized isometry. This is
where the explicit formula stops short of a fast circuit.

## 5. A deterministic reference on the balanced staircase

For the [balanced staircase](balanced-rank.md) use the known V
reference $v_0$ of $t$ full strips and the shortest H reference of
$t$ steps. There are $k$ tables of $t$ by $t$ bits, including the
terminal one, and $kt^2$ hits. Every bit is one. The exact signed
amplitude in this basis is
$$
                          (-1)^{t\binom{kt}{2}} .              \tag{7}
$$
Here is a cell check of the phase. In a pass with $r+1$ remaining
colors put $w=rt$ and let $D$ be the staircase with $r-1$
positive plateaus, padded to $w$ rows (empty for $r=0$).
At vertex $(i,j)$ use $j$ rows of length $w+i$ followed by
$D+(i^w)$, dropping zeros. The boundaries are precisely the
given paths and the turned input gives the same reference one
size down. Every cell selects all $w+j$ V rows. Its weakly
interlacing matrix has no blocked row since each old finite
node is one above the next pole. Its full determinant in the
[star-last convention](open-window.md#1-an-exact-change-of-the-two-boundary-bases)
is $(-1)^{w+j-1}$. Hence this history has modulus one, and the
exponent summed over all passes is
$t^3\binom k2+kt\binom t2=t\binom{kt}2$. This removes the
second call to (5) on this family. Other rounded anchors may
require both calls.

## Checks

The [kernel reference](../../../experiments/color_kernel.py)
computes (6) using ordinary adjacent generators. The
[tests](../../../tests/test_color_kernel.py) compare every entry
of (1) with an [independent open-grid descent](../../../experiments/colored_jm.py),
including a $384$ by $212$ rectangular matrix. They also check
(2), the normalization in (5) on two copies at each of two
different peaks, the paired extraction in (5a), carrier restoration,
signed orbit compression and (7).
These are finite matrix tests, with no resource claim for the
enumeration.
