# Constant accuracy on one copy of a merge

There is a considerable restriction of the
[balanced scattering tree](frame-tree.md). At each public scale
one **constant-error** scattering gate on two identical child shapes
suffices, provided some smaller, higher-precision gates handle only
the **maximal shape**. The latter can instead be replaced by a
fast controlled Young action. In every call just one fixed right
tableau per child is used. A second version always has a rectangle
as one partner. Neither construction gives the missing fast gates.

## 1. The reduced pulse

Take shapes $a,b$ of sizes $u,v$, with $N=u+v$. Work on triples
$(S,p,q)$ with a $v$-subset of $[N]$ and one standard tableau of
each shape. The same bits have two meanings.

* In the ordinary induced representation $D$, $S$ is the second
  child's value set. Permute values, then use the rank changes on
  the two tableaux. Embedding $J$ in physical permutations means
  placing the two Fourier vectors $b^a_{p,D_a},b^b_{q,D_b}$ on
  their respective ordered alphabets, where $D_a,D_b$ denote
  column reading. This intertwines $D$ with left translation.
* As a word in $K(a,b)$, concatenate the two column readings of
  $p,q$ on the same sets, each column bottom to top. Conversion
  uses sorted scans. By the [column pair argument](../reductions/endpoint-pair.md#1-a-word-to-word-target),
  this is a union of **whole** insertion-tableau spaces at fixed
  recording. Write $(P,Q)$ for the joint RSK pair.

In the following formulas number values from **one**. Let
$P_j=[j\in S]$, $C_j=\sum_{i<k\le j}D((i\,k))$. Use the scattering
equation of [the tree](frame-tree.md#1-the-target-on-two-lists)
for $j=2,\dots,N$, replacing its $X_j$ by $C_j$ and its high-time
reference generator by
$$
                       C_{j-1}+\operatorname{diag}(c_j).
                                                               \tag{1}
$$
Here $c_j$ is the content of the box occupied by the corresponding
rank of $j$ in its child. Write $M_{a,b}(g)$ for the product in
increasing time-step order, with $j=2$ acting first. The quadratic
generator is now a nested center, the same on both sides of the
membership test.

Indeed, the physical merge commutes with all permutations of
positions inside the two children and hence preserves $\operatorname{im}J$.
Its cross-swap generator on that image is
$$
                    X_j=C_j-Y_j,\qquad Y_j=\sum_{k\le j}c_k .   \tag{2}
$$
The missing terms are within-child transpositions on two rank
prefixes, whose sums are the displayed content sums. $Y_j$
commutes with $P_j$ and with all $D(S_j)$. Within-child prefix
types are unchanged by permuting those values. Adding $Y_j$ to
the evolution generator and both reference generators leaves
the scattering unchanged, by the factor $\tau^{-igY_j}$.
The high reference becomes (1) since $Y_j-Y_{j-1}=c_j$.
Thus (1) uses just the ordinary induced coordinates.

## 2. Comparison with an exact intertwiner

Put $d(P)=d_g(P)$ from the [edge phases](frame-geometric.md#1-a-two-pulse-target).
Let $A_s$ on $K(a,b)$ act on $P$ by
$d^\dagger\rho_\lambda(s)d$ at fixed $Q$. For
$$
 B=M_{a,b}(g)\operatorname{diag}\big(d(p)d(q)\big),\qquad
 e_k=8\binom{k+1}2 e^{-\pi g},
$$
one has
$$
           \max_{s\in S_N}\|D(s)B-BA_s\|
                          \le 2(e_N+e_u+e_v).                   \tag{3}
$$
Use a position tree with **comb children** and this one merge.
On $K(a,b)$ the child combs agree with
$J\operatorname{diag}(d(p)d(q))$ up to a common phase and error
$e_u+e_v$. This uses the [crystal bound](../reductions/hecke-crystal.md)
and the fixed child recordings. The full tree agrees up to $e_N$
with a unitary intertwining $A$ and left translations. Its extra
right convolution commutes with those translations. Applying
these estimates on both sides gives (3).

The orthogonal group average
$$
             T=\mathbb E_s D(s)^\dagger B A_s                    \tag{4}
$$
is an exact intertwiner, within the bound in (3) of $B$. If that
bound is $\eta<1$, every singular value is at least $1-\eta$.
The polar isometry $U$ of $T$ is an exact unitary intertwiner within
$2\eta$ of $B$, since $T^\dagger T$ commutes with $A$. This argument
uses (4) mathematically before we have any circuit for $A$.

## 3. The only high-precision subproblems

If fast controlled Young actions are available, skip this section.
Otherwise take a shape $\gamma$ whose columns are split into two
consecutive groups of shapes $a,b$. Thus $\gamma=a+b$ rowwise
and every left column is at least as tall as every right column.

Only require $M_{a,b}$ on the following **dictionary**. For each
$P$ of shape $\gamma$, take its two groups of columns, standardize
them and keep their alphabet mask. Their concatenated column word
has RSK pair $(P,D_\gamma)$. Multiply on this input by
$d(p)d(q)/d(P)$ and apply the gate. By (3)–(4) the result is,
up to $2\eta$ in operator norm and a common unknown phase,
the unique isometric embedding
$$
                    [\gamma]\longrightarrow D .                 \tag{5}
$$
Indeed $U d(P)^{-1}$ on these words is an intertwiner, and the
Cartan component $a+b$ occurs exactly once in the induction
by the [maximal-shape argument](../spin/blade-group.md).
The same conclusion holds for restricted circuits agreeing on
this dictionary to the requested precision. Since $P$ is recovered
by joining the columns, no label needs to persist. Any implementation
of (5) suffices, including one that never implements scattering.

Repeat (5) on children, distributing the sets by sorted scans. At
a single column use the signed uniform permutation. This embeds
$[\gamma]$ in a physical permutation space. Induction in stages
proves equivariance. The unknown phases are common since every
shape and cut in this tree is fixed. Apply a controlled physical
left permutation and reverse the embedding to obtain the ordinary
Young action. Every adjoint acts on the ideal image.

For a power of two $r$ let $L=\log_2 r$. Build a public cover
$\Gamma_r$ from blocks of $2^i$ columns of height $r/2^i$ for
$i=0,\ldots,L$ in that order. Append blocks of $r$ singleton
columns until the block count is the next power of two at least
$L+1$. Each block has area $r$. In row $k\le r$ even the widest
single block of height at least $k$ has width at least $r/(2k)$,
and summing the widths gives at least $\lfloor r/k\rfloor$.
Thus every shape of size at most $r$ fits. Bisect the blocks,
then the columns in a block. All gates have equal-sized children
and total area $\widetilde O(r)$ over all levels. Distinct cuts
within identical rectangular blocks reuse the same gate family.
Take $g=O(\log(r/\epsilon))$ sufficiently large in this construction
and divide the error among the calls. Padding an arbitrary tableau
with a deterministic suffix before acting on its prefix, then
unpadding, gives all controlled actions through size $r$.

## 4. Why constant accuracy suffices at the main gate

At each power of two $r$ require $M_{a,b}$ with $a=b=\Gamma_r$
on **all triples**, to clean operator error at most $1/512$.
Take $g=O(\log(2N))$ sufficiently large that $2\eta\le1/512$.
With the input phases included this supplies a unitary trial $V$
on initialized work within $1/256$ of some exact $U$ of §2.
It can also be supplied in physical coordinates on $\operatorname{im}J$
if the embeddings of §3 use the right column copy. They do so
because the final embedding is antisymmetric on each column,
and vertical Pieri gives just the column-reading line at this shape.

**Recover the insertion and recording of a pair word.** For a
target of size $N$, use the same constant-error hypothesis at
the next power of two $r'\ge N$, with its own coupling. The action
$V^\dagger D(s)V$ there implements $A_s$ within $1/128$ plus
ordinary synthesis error. Implement $D(s)$ by sorted rank changes
and §3. The inverse trial is compared only on the exact image.
Complete the two children with higher labels to the larger cover
as in [low-value restriction](../reductions/endpoint-pair.md#2-two-restrictions-that-keep-the-input-legal).
All current shapes fit the cover. A prefix action leaves the
suffix untouched, since $d(P)$ is a product of edge phases and the
suffix depends on the prefix shape alone.

Use the [column doubling procedure](../reductions/endpoint-pair.md#3-reading-one-prefix-without-enlarging-the-public-shape)
to recover the entire insertion tableau. Each round is an
injective classical replacement up to a scalar phase, even with
the phased actions. In the rectangle exchange the moved insertion
tableau is $P_0 S$ with fixed prefix shape and variable suffix.
Replacing $P_0$ by $P_0'$ introduces only the ratio of their
edge phases, independent of $S$. Hence the inverse exchange
restores the suffix vector. The same reasoning applies to the
outer exchange of the previously canonical columns with the
remaining letters. The inner replacement depends only on the
remaining insertion tableau and the public rectangle, independent
of its recording and of the outer suffix. Thus the outer exchange
also reverses coherently.

Each round has at most four conjugated actions, so both directions
err by at most $1/32$ plus synthesis on each ideal basis input.
Use [majority, XOR and reversal](../reductions/hecke-accuracy.md#2-removing-all-errors-and-phases-from-the-classical-map)
on each round and its inverse to obtain arbitrary clean accuracy
with logarithmic repetitions. The canonicalized word has insertion
$D_\lambda$ and unchanged recording $Q$. Its inverse permutation
is the column reading of $Q$, so it exposes $Q$ by sorting.
This builds reversible RSK on the whole smaller $K(a,b)$.
The recording basis is unrestricted within that space.

**Correct the entire trial.** We now have arbitrarily accurate
$A_s$ for the smaller gate via this RSK, the edge phases and §3.
Use an independent uniform permutation, controlled actions and
inverse uniform preparation to realize (4) with the valid clean
block of $V$ in place of $B$. The average is within $1/256$
of $U$ and intertwines exactly in the ideal computation.
[Singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
implements its polar isometry with logarithmic repetitions.
Taking squared block tolerance bounds the clean error including
leakage. This argument corrects **arbitrary** constant trial error,
without a symmetry assumption on its left rotation. All other
circuits are used to inverse-polynomial shares of the requested
precision by a hybrid on the ideal inputs. Inverting the corrected
map on induced coordinates, computing RSK, and multiplying by
$d(P)$ gives a one-sided extractor with arbitrary multiplicity
basis.

Padding both incoming tableaux to $\Gamma_r$ and distributing
only the low values gives arbitrary induction on at most $r$
letters. Extract the low prefix and keep the rest as spectators.
The [one-sided recursion](../spin/blade-group.md#1-what-the-binary-subset-sees)
and [four-use cleanup](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
finish the full QFT. The extra scale $r'$ costs a logarithmic factor
in size. One larger gate is used for the classical recovery, with
no further recursion of accuracy improvements. The total cost is
quasilinear if the two kinds of supplied gates cost quasilinear
in their own sizes. Compared to $N!$ permutation inputs the main
gate has only $\binom{N}{u}d_a d_b\le N!/\sqrt{u!v!}$ columns.

## 5. Alternative with one rectangular partner

Use the [public list of rectangles](../spin/blade-group.md#3-a-logarithmic-list-of-rectangles-suffices)
instead. At each scale use exactly that note's $\Gamma$ as first
shape and $R_j$ as second. For the larger-scale RSK recovery,
keep the same $j$ and increase the scale to a power of two at
least $N$. The second shape still fits the new rectangle. During
column doubling the low letters of the second child are a
subdiagram of its old shape, and the extra rectangle is prepended
only to the **first** child. Thus all completions are legal.
The corrected extractors are precisely the list required in the
cited reduction. For §3 build the first shape by joining its
rectangular blocks from tallest to shortest, each new right
child a rectangle. Within a rectangle bisect the columns. The
sum of areas stays quasilinear, although the splits can now be
unequal. This trades balance for a rectangle in every gate.

The [dense checks](../../../tests/test_merge_gauge.py) verify (2)
against literal permutation swaps through six letters and compare
both scattering prescriptions through five. They also recover the
Cartan copy from a deliberately perturbed pulse and check the
projected polar map at a multiplicity-two coupling. The
[simulator](../../../experiments/merge_gauge.py) uses dense linear
algebra and does not supply the fast gate hypotheses.

## 6. A second use of maximal-shape loading

A fast [doubly balanced grid](merge-fusion.md#4-scope-of-the-resulting-transform)
can replace **all** the constant-error gates in §4. Its rotated
Fourier output allows nondestructive shape extraction by copying
the shape and reversing the transform. It also supplies the hidden
left-index exchange by swapping the two displayed first indices at
equal shapes and reversing. The rotations cancel because they are
common within a shape.

Use just §3 on the public cover to apply $\rho_\lambda(g)$ for
any $\lambda$ inside it. Now the
[uniform-action calibration](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
takes the known shape and a fixed visible tableau $p_0$ to
$d_\lambda^{-1/2}\sum_k |k\rangle b^\lambda_{p_0,k}$.
Exchange its hidden first index with the original physical
$b^\lambda_{i,j}$, then reverse calibration. This gives $i$ and
an opaque copy depending only on $j$. The four-use cleanup
applies. This route uses neither character preparation nor
explicit equal-tableau pairs. It isolates a set of high-precision
gates with multiplicity **one** as a sufficient basis correction
to the doubly balanced proposal.
