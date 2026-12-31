# A quasilinear Young QFT on fat hooks by splitting one index

15 December 2026. Fix public integers $a,b\ge0$, $D=a+b\ge1$.
Let $\mathcal H_{a,b}(n)$ be the span of **all** Fourier labels
$(\lambda,P,Q)$ with $\lambda_{a+1}\le b$, interpreting absent parts as
zero. Use the real Young convention
$$
  \langle\lambda,P,Q|F_n|g\rangle
    = \sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}.
$$

**Claim.** The inverse $F_n^\dagger$ on $\mathcal H_{a,b}(n)$ and
the forward transform on $F_n^\dagger\mathcal H_{a,b}(n)$ admit clean
bounded-arity circuits of cost
$$
                  \widetilde O(n D^2).
$$
The bound uses the [signed Pieri stream](../induction/batched-induction.md)
and the [degree-one interlacing circuit](../compiler/exterior-compiler.md).
The logarithms include inverse isometry error. There is no free indexed
memory. This gives quasilinear gates for polylogarithmic $D$, including
the entire sector of Durfee size at most $d$ by taking $a=b=d$.
Either the number of rows or the number of columns can be linear in
$n$, and both can be linear in the same diagram.

This is a **promised-subspace** result. A computational permutation
generally has weight outside that subspace. One can still flag
the hook sector on arbitrary inputs by conjugating the valid-label
and clean-work test by the inverse encoder, as in the
[range flag argument](../routing/merge-pulse-bound.md#4-from-promised-encoders-to-a-unitary-on-all-permutations).
The transform on the remaining component is open at this cost.
The choice covering all diagrams
has $D=\Theta(\sqrt n)$ and the displayed bound is then quadratic.

There is a quantitative obstacle to simply discarding the other
shapes. The word space in §1 has dimension $D^n$ and contains at
least one copy of every allowed representation by the seeds of §2.
For **every** permutation $g$, orthogonality of $\rho_\lambda(g)$
therefore gives
$$
 \|\Pi_{a,b} F_n|g\rangle\|^2
 =\frac{1}{n!}\sum_{\lambda_{a+1}\le b}d_\lambda^2
 \le \frac{1}{n!}\left(\sum_{\lambda_{a+1}\le b}d_\lambda\right)^2
 \le \frac{D^{2n}}{n!}\le (eD^2/n)^n ,
$$
where $\Pi_{a,b}$ keeps the stated Fourier labels. In particular
for polylogarithmic $D$ even the best unit vector supported there
has squared fidelity at most $\exp(-(1-o(1))n\log n)$ with the
true column. The same estimate with a factor equal to the number of
sets applies to a union of such sectors with the same cap on $D$.

The point of the recursion is to save child indices using a small
alphabet, and restore them with **one inverse Fourier call per child**.
It uses the ordinary Young output basis throughout. No circuit for
computing Littlewood–Richardson coefficients, labeling their copies,
or converting between coupling bases is assumed.

## 1. The signed word transform

For signs $s=(s_1,\ldots,s_k)$ and a word $y$ of length $m$ on $k$
letters, let $r_i$ be its histogram. Give the successive image
intervals of lengths $r_i$ the characters trivial for $+$ and sign
for $-$. Let $H_r$ be their product subgroup and $\chi$ the product
character. The permutation $g_y$ maps the $j$th occurrence of
symbol $i$ to the $j$th position in its interval. At **fixed**
histogram the isometry into the group algebra is
$$
 L_r|y\rangle=|H_r|^{-1/2}\sum_{h\in H_r}\chi(h)|h g_y\rangle .
$$
Use separate summands for different histograms whenever needed.

Let $C$ be a chain of signed strips of lengths $r_i$ starting at
the empty partition, ending at $\theta$. Write $|v_C\rangle$ for
its normalized image vector in $[\theta]$, in the increasing-content
gauge of the [signed grid](../induction/two-dimensional.md). This includes
zero-length strips. The word transform $W_s$ sends $y$ to labels
$(C,Q)$ with amplitudes
$$
 \langle C,Q|W_s|y\rangle
      =\sqrt{|H_r|d_\theta/m!}\,
          \langle v_C|\rho_\theta(g_y)|Q\rangle .             \tag{1}
$$
It is exactly $F_m L_r$ with the image index compressed in the
orthonormal chain basis. The chain recovers the histogram. Equation
(1) determines phases even for alternating letters.

The action on positions is right multiplication by $t^{-1}$ on
permutations. In the word realization it permutes positions by $t$
and multiplies by the product of the signs of the reorderings of
**equal** negative letters. This follows by reducing $g_y t^{-1}$
to its increasing representative. Under $W_s$ the action becomes
$\rho_\theta(t)$ on $Q$ alone. For the subgroup preserving two
successive position blocks, the action factors exactly on the
two subwords. No equal letter changes its relative order with a
letter in the other block. This factorization also holds if a
histogram is split coherently between blocks.

### Gate count for the word transform

For each $i$ form the subset of positions of symbol $i$ in the
subword on symbols $1,\ldots,i$. These subsets encode the word
bijectively, including empty letters. Stable partitioning in reverse
symbol order computes them and the inverse merges them back. Public
length-$m$ arrays, prefix sums and sorting suffice in $\widetilde O(mk)$
gates. Starting from the empty tableau, use the signed stream once for
each of the $k$ subsets, preserving its output endpoint as a chain label.
Indeed $g_y^{-1}$ sends the current image interval increasingly to the
chosen positions. Its other positions carry the previous inverse
representative, in order. Thus the coefficients of signed induction
multiply to (1) by orthogonality of the real representation and
telescoping the dimension ratios. The old endpoint is available from
the preceding chain label. Subset masks are consumed in place. Their
lengths can be erased from the output chain.

For $u$ positive and $v$ negative strips every intermediate endpoint
obeys $\theta_{u+1}\le v$. A horizontal strip gives
$\theta'_{u+2}\le\theta_{u+1}$ for the new diagram $\theta'$, and
a vertical strip increases a part by at most one. Every ordinary
prefix is a subdiagram of its endpoint. There are at most $u+v$
distinct positive row lengths, since everything below row $u$ has
length at most $v$. This works in any order of signs. Padded lists of
$O(k+1)$ equal-row intervals therefore suffice in every stream.
One letter uses a constant number of sorted boundary merges,
interlacing on $O(k+1)$ nodes and sign counts over $O(k+1)$ intervals.
The tests and phases are given in the
[local rule](../induction/batched-induction.md#the-local-rule).
One extra row or column is harmless.

Consequently $W_s$ and its inverse cost $\widetilde O(m k^2)$.
One can omit storage of empty rows in a chain by storing the endpoint
increments. Alternatively reserve $O(k)$ entries per endpoint, still
within the stated gate bound for $m\ge1$.

## 2. Save the child indices on the Fourier side

Use signs $s=(+^a,-^b)$. For every allowed $\theta$ let $C_\theta$
be the chain filling the first $a$ rows in order, followed by the
remaining portions of columns $1,\ldots,b$ in order. Pad absent runs
by zero. Each strip is a single row or column, with one possible
standard order. Write $z_\theta=v_{C_\theta}$. This is the corresponding
standard seed times the phase
$$
                 (-1)^{\sum_{j=1}^b\binom{h_j}{2}},
       \qquad h_j=\#\{i>a:\theta_i\ge j\}.
$$
Include this phase **when inserting the seed**. Its column contents
decrease. The right-position copy
$$
       J_\lambda |P\rangle=W_s^\dagger|C_\lambda,P\rangle
$$
is isometric and intertwines $[\lambda]$ into the word space by (1).

Split the image into consecutive blocks of sizes
$m_0=\lfloor m/2\rfloor,m_1=m-m_0$, with $K=S_{m_0}\times S_{m_1}$.
On input $|\lambda,P,Q\rangle$ keep $Q$ untouched and perform the
following operations on $P$.

1. Prepare $J_\lambda|P\rangle$. Apply $W_s$ separately to the
   two position blocks. Denote their chain endpoints by $\mu,\nu$
   and standard indices by $i,j$.
2. Save $\mu,i,\nu,j$ and insert $z_\mu,z_\nu$ in the standard
   index ports. Leave both chains intact. This is a reversible
   transfer of the indices, with the indicated phases.
3. Invert the two block transforms and apply the whole $W_s$.
   The whole chain is again $C_\lambda$. Erase it from $\lambda$.
   Call the remaining standard image state $P_s$.

To prove the cleanup, let $E_{\mu,i;\nu,j}$ denote the $K$-matrix
unit acting as
$$
       |z_\mu,z_\nu\rangle\langle i,j|\otimes I_{\rm copies}
$$
on this $K$-type and zero elsewhere. The notation includes its phase.
Each such operator is in the represented group algebra of $K$, by
Schur orthogonality. The split word transforms expose exactly these
matrix units, independently of how many chain labels occur. On each
saved branch, the state before the whole $W_s$ is therefore
$J_\lambda E_{\mu,i;\nu,j}|P\rangle$. In particular transforming back
restores the **same copy**, even for coherent branch labels and
repeated LR multiplicities. This proves step 3. Each child endpoint
satisfies the hook condition by the signed-chain argument. The
single parent copy of $\lambda$ is still present at this stage.

## 3. Consume the parent and recover the child Fourier inputs

On that branch concatenate the runs of $C_\mu$ and $C_\nu$,
using two disjoint alphabets, in that order. The image state $P_s$
has their prescribed character because the matrix unit inserted
$z_\mu,z_\nu$. It need not be a single chain of the concatenated
runs. Compress it by the adjoint of $C\mapsto v_C$ for these runs.
Apply $W_{s\Vert s}^\dagger$ to this compressed chain and $Q$.
This **consumes** the endpoint $\lambda$ as part of the chain. If
the encoder produces a duplicate endpoint, clear it by the last chain
entry before $W^\dagger$. The runs depend only on the saved children.
Keeping a copy of $\lambda$ after this step would be incorrect.

By (1), the word obtained is the seeded inverse Fourier state expressed
in the orbit coordinates $L_r$. Split the word into a bit string $f$
of block names and the two subwords $y_0,y_1$, preserving order.
Let $t_f$ map the $j$th occurrence of bit $i$ to the $j$th point
of block $i$. For the two child representatives,
$$
     g_y=(g_{y_0}\oplus g_{y_1})t_f .
$$
The signed orbit lift factors exactly the same way. Its normalization
is the product of the two child normalizations and there is no
cross-block sign because the alphabets are disjoint.

Apply $W_s$ to $y_0$ and $y_1$. The resulting chain labels are
**exactly** $C_\mu,C_\nu$. To see this, introduce the conceptual
coset transform $B$ which splits an arbitrary permutation as
$(g_0\oplus g_1)t_f$ and applies $F_{m_0}\otimes F_{m_1}$ to
$g_0,g_1$. Under the left action of $K$, $B$ exposes the two
standard image indices. The map $BF_m^\dagger$ intertwines this
action with the restriction on $P$. Hence
$$
 BF_m^\dagger E_{\mu,i;\nu,j}
   = (|z_\mu,z_\nu\rangle\langle i,j|\otimes I)
                          BF_m^\dagger
$$
where the right side acts only in the specified child sector.
The two actual word transforms compute this expression in compressed
image coordinates. The chosen phase of each $z$ means its compressed
coefficient is $+1$. This proves the asserted chain labels **on the
state**, after interference among words, with no measurement of $f$.

Erase the two chains against the saved shapes. Keep exactly one
copy of each shape and use the saved $i,j$ as the child image
indices. The new standard domain indices are the outputs of the
two word transforms. The result over all saved branches is precisely
$BF_m^\dagger|\lambda,P,Q\rangle$, since reinserting $i,j$ sums
the child coordinate projections to the identity. Recurse on the
two child inverse QFTs once each. Merge their permutations by $f$,
erasing $f$ and the local arrays by the inverse stable split.
This proves the inverse circuit by induction from sizes zero and one.
Its adjoint gives the forward circuit on the stated image.

## 4. Compression, gates and verification

For concatenated runs compute all boundary shapes from the standard
tableau by prefix counts and sorted joins. At most $2D$ distinct
positive lengths occur at any boundary in the character sector.
Split the standard word into the corresponding skew words. The
adjoint of signed skew preparation clears these words on the promised
linear span, even with the two endpoints entangled. For an explicit
cost bound, take directional contents $c=\sigma(\text{column}-\text{row})$
in a strip of sign $\sigma$. At each deletion its remaining contents
are disjoint integer intervals $[l_j,u_j]$ separated by at least one
missing site. There are $O(D)$ intervals by the equal-row bound for
a horizontal strip or its transpose for a vertical strip. The next
box is an interval head. With $h$ boxes remaining its probability is
$$
     p_i=\frac{1}{h}\,
           \frac{\prod_j |u_j+1-l_i|}
                {\prod_{j\ne i}|l_j-l_i|}.
$$
This follows by telescoping the signed first-box law. Include the
factor $\sigma^{\#\{\text{remaining actual contents below the chosen one}\}}$
for the increasing-content gauge. Clip intervals to count this exponent.
All heads and their positive weights can be obtained in
$\widetilde O(D)$ gates using the
[chain calculation](../induction/chain-oracle.md), recomputed after each
deletion. The factors are derived from integer endpoints. Flag
empty intervals exactly, prepare the weighted choice by binary
conditional rotations and reverse the arithmetic. The output box
and updated shape determine the old shape, so no draw index survives.

Public length-$m$ slots for each of the $2D$ strips suffice. Sorting
into those slots and the padded preparation thus cost at most
$\widetilde O(mD^2)$. All temporary bounds concern the ideal
subspace. The corresponding reversible encoders can use defaults
on unused classical inputs. On a valid word each prefix used by a
stream or the preparation fits the bounds. The coherent controls
for all steps are ordinary registers, with no unit-cost read oracle.

There are a constant number of word transforms and one compression per
node, with alphabet size at most $2D$. Stable splitting, seed creation,
the remaining record conversions and cleanup fit the same charge.
The sizes of the two child calls are public. Thus
$$
  T(m)\le T(\lfloor m/2\rfloor)+T(\lceil m/2\rceil)
                    +\widetilde O(mD^2).
$$
Each level has total mass $n$ and there are $O(\log(2n))$ levels.
There is no amplification enclosing a recursive call. Give each
local interlacing or preparation step and inverse an inverse-polynomial
share of the error budget. The [interlacing compiler](../compiler/exterior-compiler.md)
and [weight estimates](../induction/chain-oracle.md) use polynomial logarithmic
precision overhead. For the weights, relative errors $\delta$ in
positive probabilities perturb the normalized square-root vector by
$O(\delta)$, and rotation synthesis errors sum over the public gates.
Telescope errors on ideal inputs, including the scratch registers,
to obtain the stated isometry bound. The same bound holds for the
reverse on the exact target subspace by unitarity.

The [dense reference](../../../experiments/hook_recursion.py) uses signed
Pieri streams for (1), explicit signed skew vectors for compression
and the same recursion for both children. The
[tests](../../../tests/test_hook_recursion.py) compare whole columns against
independent Young matrices, including mixed signs, empty runs and all
left indices at a fixed right index for $(3,2,1)$. The latter test
checks rank two for the residual $(2,1)\otimes(2,1)$ multiplicity.
The reference checks both parent and child chain cleanup. These are
finite algebra tests, not an end-to-end gate compilation.

### A slower independent compilation for small alphabets

For the polylogarithmic-hook conclusion one may dispense with the fast
interlacing compiler. A direct finite-precision implementation costs
$m\,\mathrm{poly}(D,\log(2n/\epsilon))$ per node of size $m$.
For each small matrix, form every squared interlacing mass by exact
numerator and denominator products with $O(D\log(2n))$ bits, using
the known signs of differences. This also suffices for the strip-head
weights. Rational square roots to a given absolute precision use
integer comparisons and bisection. The orthogonal entries have modulus
at most one, so the arithmetic uses polynomially many bits and gates.

Here are stability details for one coherent compilation. Triangularize
an orthogonal active block by Householder reflections. At each step
choose $s=\pm1$ so the computed first entry of its current column $x$
has sign $s$ (choose $+1$ at zero). Reflect in the normalized direction
$x+s e_1$. In the ideal comparison use the **same computed signs**.
Then the ideal column is sent to $-s e_1$. While the column error is
at most $1/4$, the ideal unnormalized direction has norm at least
$\sqrt{3/2}$. Normalization and the rank-one reflection consequently
have constant Lipschitz bounds there. An update of the remaining
orthogonal matrix propagates operator error $e$ to at most
$C e+\mathrm{poly}(D)2^{-B}$ for absolute rounding precision $2^{-B}$,
by the norm-one ideal factors and polynomially many scalar operations.
Thus $B=O(D+\log(2n/\epsilon))$ with a sufficiently large constant
keeps every step accurate to the desired inverse polynomial share
of the error. The signs may differ across inputs and remain functions
only of the preserved interlacing controls.

For each computed direction prepare its normalized rounded vector by
a binary tree of squared integer weights and sign phases, and conjugate
a one-coordinate reflection by that preparation. Zero subtrees can
use zero-angle defaults. Each nonzero denominator in this preparation
has at most polynomial bit length. Approximating conditional rotation
angles to an additional inverse polynomial share of the tolerance
takes polynomial bit complexity, for example by bisection of cosine
on $[0,\pi/2]$ with square-root precision loss at an endpoint. Apply
the residual diagonal signs and the reflections in the required order,
then undo the arithmetic from the unchanged controls. This construction
makes the quasilinear restricted bound insensitive to the speed of
the interlacing subroutine. It leaves the sharper $D^2$ dependence to
the fast compiler.

## 5. An equivalence for the unrestricted Young transform

The recursion also gives a different sufficient primitive for the full
problem, with **no separate skew compression requirement**. At size $m$
take a signed alphabet with $O(\sqrt m)$ positions, each used at most
$O(\sqrt m)$ times. Empty symbols are allowed. The signs comprise at
most four successive constant-sign lists. On words of this kind define
$$
        \widehat W_s|y\rangle=|r(y)\rangle\otimes F_m L_{r(y)}|y\rangle .
                                                               \tag{2}
$$
The second factor uses ordinary expanded Young indices on **both**
sides. The histogram must stay in this definition because different
histograms need not have orthogonal images. Require a coherent uniform
circuit including its adjoint on the target image, with public alphabet
and multiplicity caps large enough for the constant factors below.

**Reduction.** For every $\rho\ge1$, a $\widetilde O(m^\rho)$
implementation of (2) implies a $\widetilde O(n^\rho)$ unrestricted
Young QFT. Conversely a full QFT of that cost implements (2) with the
same bound up to logarithms.

At each node of mass $m$ reset $a=b=\lfloor\sqrt m\rfloor$.
The hook then contains every diagram of size at most $m$ since
$(a+1)(b+1)>m$. Split each long canonical seed run in order into
pieces of length at most $L=\lceil\sqrt m\rceil$. There are at most
$a+m/L$ positive pieces and $b+m/L$ negative pieces. Reserve fixed
slots of each sign, padding with empty runs. A child's canonical seed
uses the same local caps as its parent in this split, and the recursive
call later starts afresh on that child. The two concatenated seeds use
at most twice this many symbols. Position restrictions only decrease
multiplicities. At child transform sizes $t=\lfloor m/2\rfloor$ or
$\lceil m/2\rceil$ with $m\ge2$, $m\le3t$, so these are also
constant multiples of $\sqrt t$. The order is positive, negative,
positive, negative, with some lists possibly absent.

Use ordinary row-then-column **standard seeds** throughout (2).
They are eigenvectors for each refined interval subgroup, regardless
of the subdivision. There is no conversion to an increasing-content
chain gauge in this variant. To make the initial copy $J_\lambda$,
apply (2) backwards to the histogram for the refined seed and the
two standard indices consisting of that seed and $P$. On the two
position blocks apply (2) forwards, keeping the two local histograms
and full first indices unchanged while saving and replacing the
second indices. The same matrix-unit proof applies because the
right action preserves each histogram. Undo both transforms, then
apply (2) forwards on the whole word. The histogram and first index
are restored from $\lambda$ and can be erased. This implements §2.

For §3 the seeded image index already has the required character
for the concatenated refined runs, even when the block coupling has
multiplicity. Compute the concatenated histogram from the saved
child shapes and apply (2) backwards directly. After splitting the
word by block names, use (2) on each subword. The coset identity of
§3 restores the two standard seeds and their prescribed histograms.
Erase them using the child shapes, and insert the saved indices as
before. There is no need to expand or compress an arbitrary signed
chain. Building a refined seed and its histogram from a diagram,
including variable lengths, takes $\widetilde O(m)$ gates by sorting
cell records and computing ranks. The node thus makes a constant
number of calls to (2) and two child inverse QFTs with total mass
$m$. Summing over the levels proves the claimed bound.

Conversely, compute $r$ and the stable occurrence ranks in $y$, and
prepare arbitrary signed within-interval permutations in the uniform
superposition of $L_r$. The
[orbit conversion](../induction/two-dimensional.md#2-the-two-bases-and-the-sweep)
costs $\widetilde O(m)$ here. In the resulting permutation basis both
the word and the local permutations are recoverable, so all extra
records except $r$ can be cleared before applying $F_m$. This gives
(2).

The interface in (2) contains only one color word as input. For a
fixed histogram its dimension is $m!/\prod_i r_i!$. The alphabet
cap makes the total word space at most
$\exp(\tfrac12 m\log m+O(m))$, compared with $m!$ for the original
transform. This change in input dimension alone implies no gate
saving. The fast implementation of (2) for a growing balanced
alphabet remains open.
