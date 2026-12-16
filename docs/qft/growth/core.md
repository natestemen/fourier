# A two-index QFT controlled by the number of boxes outside a hook

15 December 2026. Research proposal in the clean, bounded-arity model.
Write
$$
 c_{a,b}(\lambda)=\sum_{i>a}(\lambda_i-b)_+,\qquad D=a+b\ge1.
$$
Thus $c_{a,b}$ counts what remains after deleting the first $a$ rows
and first $b$ columns. Use a public bound $0\le R\le n$ on this number.

**Claim.** On the entire span of the real Young labels
$|\lambda,P,Q\rangle$ with $c_{a,b}(\lambda)\le R$, the inverse
Fourier transform has proposed gate count
$$
 \boxed{\displaystyle
  \widetilde O\!\left(nD(D+\sqrt R)+(R+1)^{3/2}\right).
 }                                                               \tag{1}
$$
The reverse circuit has the same bound on the image of that span.
Both indices and all multiplicities are arbitrary. Tildes hide
polynomials in $\log((n+2)/\epsilon)$ for clean isometry error
$\epsilon$. We use [the three-halves proposal](../routing/three-halves.md) at
**size at most $R$**, plus the signed-stream
and strip circuits used in the [fat-hook recursion](hook-recursion.md).
For $R=0$ no smaller general Fourier circuit is needed.

For fixed $D$, the bound is $\widetilde O(n\sqrt{R+1})$ throughout
the range because $R^{3/2}\le n\sqrt R$. At $R=\sqrt n$ the exponent is
$5/4$. At $R=n^{2/3}$ it is $4/3$. It is quasilinear for
polylogarithmic $R$. A square of side $\sqrt R$ can occur below
the long rows, so merely enlarging the old fat hook could cost
$\widetilde O(nR)$ on these shapes.

There is no unrestricted exponent improvement in (1). A square
of side $\sqrt n$ has $R=\Theta(n)$ for fixed $a,b$.
The final section quantifies how much of the Fourier space the
promise covers.

## 1. A core and a short list of strips

At a node of size $m$ use the [signed word convention](hook-recursion.md#1-the-signed-word-transform).
A word has $r$ distinct positive letters used once each, followed in
alphabet order by $D$ ordinary signed letters with repetitions. Here
"followed" specifies the **image intervals**, not the order of the
letters in the word. Call the first letters singletons. The signed word
transform at fixed histogram is the ordinary Young transform with the
image index in the subgroup character basis. It outputs a chain $C$
and the standard domain tableau $P$:
$$
 \langle C,P|W|y\rangle=
 \sqrt{|H|\,d_\theta/m!}\langle v_C|\rho_\theta(g_y)|P\rangle.
$$
Here $g_y$ sends each letter in order to its assigned image interval,
$H$ permutes within intervals, and $v_C$ uses increasing-content
strip phases. The first $r$ steps of $C$ are just an ordinary tableau.
In a subword a subset of singleton names may appear. Retain their
ordered dictionary as histogram data, and use ranks in that dictionary.

**Implementation.** Stably collect the singleton subword. Apply one
full $F_r$ to that permutation, obtaining the initial image and
domain tableaux. Then use one [signed Pieri stream](../induction/batched-induction.md#the-local-rule)
for each of the other letters and its subset of positions. The
formula follows from the usual signed-word proof since $H$ is trivial
on singletons. In particular no length-$m$ loop over all $r$ names
is used. Save the initial tableau as a row word, not a list of $r$
expanded shapes.

For the parent $\lambda$ put $\xi_i=(\lambda_{a+i}-b)_+$, deleting
zeros, and $r=|\xi|$. Choose its row-reading tableau. From $\xi$
prepend rows of lengths $(\lambda_i-b)_+$ for $i=a,\ldots,1$, then
prepend columns of heights $\lambda'_j$ for $j=b,\ldots,1$. Zero
lengths give empty steps. Prepending a row of length at least the
current width gives a horizontal strip since successive row lengths
interlace. Transpose this argument for columns. The result is
$\lambda$. Write $C_\lambda$ for this chain and $z_\lambda=v_{C_\lambda}$.
The appended strips may have many legal orders. The same signed
strip preparation is used to insert $z_\lambda$ and to compress it.
As in the [hook coupling](../spin/hook-batch.md#7-keep-an-arbitrary-smaller-carrier-intact),
the initial small diagram can be completely unrestricted.

The embedding $J_\lambda|P\rangle=W^\dagger|C_\lambda,P\rangle$
intertwines $\rho_\lambda$ with position permutations, including
the order sign for each repeated negative letter. This follows by
right multiplication on the word representative. The same action
restricted to two consecutive blocks acts on the two subwords
independently.

## 2. Splitting both indices and paying for the regrouping

Split the $m$ positions in halves of sizes $m_0,m_1$. Write
$K=S_{m_0}\times S_{m_1}$. We construct the isometry that factors
a permutation into a binary block mask $f$ and a pair of smaller
permutations, with the latter two still in Fourier coordinates.
Keep $Q$ aside until step 3.

1. Apply $J_\lambda$ to $P$, then $W$ on each half of the word,
   using its actual histogram. Save the resulting standard indices
   $i,j$ and their shapes $\mu,\nu$. Put $z_\mu,z_\nu$ into those
   two index ports. Invert the two half transforms keeping their
   original chains intact. On each saved branch this has applied
   $E=|z_\mu,z_\nu\rangle\langle i,j|\otimes I_{\rm copies}$ to
   $P$ inside $J_\lambda$. Indeed the two half transforms expose
   exactly the factors for the $K$-action, and these matrix units
   are in the group algebra of $K$. This is valid with different
   histograms and arbitrary restriction multiplicities.
2. The child seeds occupy image slots in the order
   $[\text{singletons}_0,\text{strips}_0,\text{singletons}_1,
   \text{strips}_1]$. Move the second singleton packet just after the
   first, preserving order within packets. Let $\tau$ send old slots
   to new ones. Implement $\tau$ on the **positions of the parent
   word before undoing its embedding**. This is a stable permutation
   and the sign of all inversions of equal negative parent letters.
   That sign can be nontrivial. A permutation network and parity of
   each induced reordering suffice. Apply the parent $W$. The chain
   is $C_\lambda$ exactly, because the result is
   $J_\lambda\rho_\lambda(\tau)E|P\rangle$ before $W$.
   Clear the chain against $\lambda$.
3. The resulting image vector has the character of both sets of
   child strips, in the regrouped order. Compress in the basis of
   **all chains** for this character. Keep the first
   $c_{a,b}(\mu)+c_{a,b}(\nu)$ tableau letters as ordinary letters,
   then invert signed-strip preparations on the remaining intervals.
   Use this chain and $Q$ in the inverse merged word transform.
   This consumes $\lambda$. The merged dictionary uses disjoint names
   for the two children and has all the singleton names first.
4. Rename the letters to restore their two child alphabets. This
   undoes $\tau$ on **image names**, with phase $+1$ since no letter
   changes its internal order within the image interval. Separate
   the binary mask $f$ and the two subwords. Apply the two child
   word transforms in their own dictionaries. Their chain labels are
   exactly $C_\mu,C_\nu$. Erase the chains against the saved shapes,
   leaving $f$ and the two Fourier labels with $i,j$ restored as
   their standard image indices.

For the last cleanup let $B$ split a group basis element as
$(g_0\oplus g_1)t_f$ and Fourier transform $g_0,g_1$, where $t_f$
routes occurrences to blocks stably. The conceptual action in steps
2–4 on a branch is $BF_m^\dagger E$. Indeed the image action by
$\tau$ cancels the renaming by $\tau^{-1}$, and the normalized
character sums in the two disjoint alphabets factor exactly at
fixed $f$. By intertwining, $BF_m^\dagger E$ is $BF_m^\dagger$
followed by the same matrix unit on the two child image indices.
Thus the two inserted seeds return with coefficient $+1$ in their
chain bases. They need not have been single standard tableaux.
Replacing the seeds by $i,j$ on the saved branches and summing
gives precisely $BF_m^\dagger$. This argument verifies coherence
across different parents, where keeping any spare copy of $\lambda$
would be incorrect. Recursive inversion of the children followed by
stable merging of the permutations finishes the transform.

## 3. A bound on the sum of the smaller Fourier sizes

A chain with $s$ singleton names, $u$ horizontal and $v$ vertical
strips ends at $\theta$ satisfying
$$
                        c_{u,v}(\theta)\le s.                 \tag{2}
$$
A horizontal strip gives $\theta^{\rm new}_{i+1}\le\theta_i$
and a vertical strip gives $\theta^{\rm new}_i\le\theta_i+1$.
Apply the corresponding inequality after every strip, starting
with the singleton diagram. This proves (2) in every sign order.
Ordinary intermediate prefixes are subdiagrams of their endpoint.

In step 1 the two subwords partition the original singleton names.
For any branch with $s_0,s_1$ of them, (2) implies
$$
 c_{a,b}(\mu)+c_{a,b}(\nu)\le s_0+s_1=c_{a,b}(\lambda).          \tag{3}
$$
The inequality involves only the saved shapes. Interference after
the histograms are erased cannot create an output outside it. This
gives a useful restriction inequality for every constituent of the
ordinary restriction to two blocks. In particular every level of
the recursion has total core size at most $R$ on each basis branch.
It would be wasteful to charge a size-$R$ transform per child.

On a level schedule the constant number of stages of §§1–2
simultaneously for all nodes. At any one stage the sum of the
initial Fourier sizes is at most $R$ by (3), including the call
with the two singleton packets merged. In a subword transform the
actual singleton count is obtained by stable packing and ranking
and recovered from its histogram. On the inverse it is known from
the chain or the supplied histogram. Preserve the size just for
the local $F_s$ and erase packing controls before consuming any
histogram. In particular no routing record can store a superposed
parent shape through step 3.

For an explicit no-QRAM schedule group the positive sizes into
$2^j\le s<2^{j+1}$. Supply at most $\lfloor R/2^j\rfloor$ slots
of capacity $\min(R,2^{j+1})$ for bin $j$. Sort records into those
slots with the old node addresses, apply the size-controlled
transform (or adjoint) at each public capacity, then route back and
erase the map using the unchanged sizes. Use valid empty calls in
unused slots. A stable sort and its inverse, or a computation of
the permutation on the size metadata, suffice. The data for a
size-$s$ transform use $O(s)$ logarithmic-size records in either
direction. There are $O(n+R\log(2R+2))$ records including nodes.
On ideal inputs no overflow occurs. Reversible bounded extensions
suffice elsewhere. The full-transform cost per level is bounded by
$$
 \widetilde O\left(\sum_{2^j\le R}
              (R/2^j)(2^{j+1})^{3/2}\right)
      =\widetilde O((R+1)^{3/2}).
$$
The summands grow geometrically in $j$. Each call uses the
independent unrestricted circuit, so the argument avoids assuming
(1) for arbitrary shapes.

## 4. Other costs, accuracy and scope

Any endpoint in a stream or strip preparation has at most
$2D+O(1+\sqrt R)$ distinct positive row lengths. There are at most
$2a$ top rows and $2b$ short lengths, and the remaining distinct
lengths after subtracting $2b$ sum to at most $R$ by (2), also for
the merged alphabet. Transpose for a vertical strip. A subdiagram
satisfies the same core bound, which handles every ordinary prefix.
Thus the [interlacing circuit](../compiler/exterior-compiler.md) costs
$\widetilde O(D+\sqrt R)$ per letter. For preparing or clearing
a single strip use the same bound per box by the
[interval-head calculation](../induction/chain-oracle.md). In a horizontal
strip the occupied contents in rows with the same final length
can occur only in the first row of that plateau. Thus there are
at most as many intervals as distinct final lengths. Deleting first
boxes shortens these intervals without splitting them. The initial
singleton paths require only ordinary reversible encodings.
The seed $z_\mu$ is prepared including all signed strip phases
*before* erasing the child word transform in step 1.

Use $O(D)$ public length-$m$ arrays per node. Dictionary construction,
stable merges, shape differences, parity and chain conversion use at
most $\widetilde O(mD(D+\sqrt R))$ gates in addition to the general
Fourier calls. This sums to the first term of (1) over a level.
Recursion has logarithmic depth with two disjoint child calls,
each used once. All small Fourier calls, preparations, arithmetic
and adjoints receive inverse-polynomial shares of the error
budget. Telescope on the ideal trajectory, including workspace and
reference. No amplification surrounds the recursion.

As a check on scope, every allowed shape has at least one embedding
in a word module of §1. Hence the sum of their dimensions is at most
$$
                  L=\sum_{r=0}^R\binom nr r!\,D^{n-r}.
$$
For every group element the squared mass of its Fourier column here
is at most $L^2/n!$ by Schur orthogonality. At fixed $D$ and
$R\le n^{1-\delta}$ this is $\exp(-(1-o(1))n\log n)$ or smaller.
Thus truncation to this sector would lose essentially the entire
input. The useful gain is processing a growing unrestricted diagram
inside a promised transform or coupling.

The [dense reference](../../../experiments/core_qft.py) implements both
regroupings and both checks of the seed identities. It realizes
the initial small Fourier matrices by successive singleton steps
for independence from the banded gate estimate. The
[tests](../../../tests/test_core_qft.py) compare every column through the
selected sizes four and five against the independent group transform.
At size six they compare all first indices for a fixed second index
of $(3,2,1)$, where restriction to $(2,1)\otimes(2,1)$ has two
copies. The tests include negative letters, nontrivial strip seeds
and a second child's singleton packet moving across the first
child's strip. These are algebra checks, not an end-to-end compilation.
