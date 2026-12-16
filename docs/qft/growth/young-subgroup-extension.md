# A quasilinear Young QFT on a product of many small consecutive groups

15 December 2026. Take a public decomposition into consecutive intervals
$$
       K=S_m\times S_{b_1}\times\cdots\times S_{b_l}\subseteq S_n,
       \qquad m+\sum_i b_i=n,\quad 1\le b_i\le b .
$$
Let $\iota_K$ include the permutation basis and let $F_K$ be the tensor
product of the ordinary real Young transforms on its factors. The first
factor can be empty or arbitrarily large.

**Circuit claim.** The following extension has candidate cost
$$
 W_K=F_n\iota_K F_K^\dagger,\qquad
 \widetilde O\big(n\,\exp(O(b\log(b+1)))\big)
$$
in bounded-arity gates, with clean isometry error $\epsilon$.
All logarithmic factors are fixed powers of $\log(2n/\epsilon)$.
In particular, if $b!$ is polylogarithmic in $n$, the cost is
quasilinear. For $m=0$, performing the small transforms first gives
the actual $F_n$ on **arbitrary superpositions of permutations
in $K$**. For example $b_i=2$ covers all disjoint consecutive
swap patterns at once, with $2^{\lfloor n/2\rfloor}$ orthogonal
inputs if an odd last letter is fixed. The output includes both
Young indices and all shapes, with no residual block labels.
For $m>0$ raw inputs also cost one $F_m$. The case $b=1$ is
[Fourier prefix extension](fourier-extension.md).

The [tilted construction](tilted-blocks.md) improves the
dependence on $b$ to polynomial. It reuses §§1–2 below and replaces
the independent block rejection step.

The new ingredients are a uniform second-moment comparison after
many blocks, and conditional erasure that keeps only the endpoint
of each small step before creating its two quantum tableau words.

## 1. The block law and its full multiplicity vector

Suppose the current diagram is $\mu\vdash a$ and the next block
has size $r$ with Young label $(\alpha,P,Q)$. For $\nu\supseteq\mu$
of size $a+r$ let $f=f^{\nu/\mu}$, $c=c_{\mu\alpha}^{\nu}$,
and let $D_{\nu/\mu}$ be the real skew Young matrices on the $f$
legal orders. Define the matrix unit
$$
  M^{\nu/\mu}_{\alpha,P,Q}
       =\frac{d_\alpha}{r!}\sum_{g\in S_r}
         \rho_\alpha(g)_{P,Q}D_{\nu/\mu}(g).
$$
In any real isotypic frame it is $|P\rangle\langle Q|\otimes I_c$
on type $\alpha$ and zero elsewhere. It has squared Frobenius norm
$c$. In particular the normalized vectorizations for distinct
$(\alpha,P,Q)$ form an orthonormal family whenever $c>0$.

The positive branching law and the associated local output are
$$
 \boxed{\displaystyle
 p_{\mu,\alpha}(\nu)=
       \frac{a!\,r!}{(a+r)!}\frac{d_\nu c}{d_\mu d_\alpha},
 \qquad
 \frac{\operatorname{vec}(M^{\nu/\mu}_{\alpha,P,Q})}{\sqrt c}.} \tag{1}
$$
Use the first skew word as row index of the matrix and the second
as column index. Zero-copy diagrams have zero probability and use
no normalized vector. The probabilities sum to one by the dimension
of induction from $S_a\times S_r$. Formula (1) follows by restricting
$[\nu]$ first to $S_a$ and then to the last $r$ letters, and summing
the Fourier coefficients on each subgroup. The prefactor before
the unnormalized matrix unit is
$\sqrt{a!r!d_\nu/((a+r)!d_\mu d_\alpha)}$. Iterating this calculation
cancels the intermediate dimension factors. The two final tableaux
recover every boundary diagram from their prefixes. This proves
the claimed identity with $W_K$, including signs and repeated copies.

For pairs, the two possible labels of $S_2$ select respectively a
horizontal or a vertical addition. When both orders survive, the
matrix unit is the rank-one projector onto the corresponding
signed two-letter vector. A single classical legal order as the
output would already give a wrong answer here.

## 2. Many prescribed types still give a diffuse growth law

Fix the starting diagram and **arbitrary** block labels. At a
boundary after $s$ added letters let $J=\prod_i S_{b_i}\subseteq S_s$
be the product so far, and let $\alpha$ now denote their outer
tensor product irrep. Compare the current diagram law from (1)
to ordinary one-box Plancherel growth from the same initial
$\lambda\vdash m$. The following bound is independent of $m$,
the number of completed blocks, and the labels:
$$
      \mathbb E_{\rm ordinary}
        \left(\frac{\Pr_{\rm blocks}(\nu)}
                    {\Pr_{\rm ordinary}(\nu)}\right)^2
                   \le \exp(C b^4).                           \tag{2}
$$
The statement is trivial for $s=0$. For positive $s$, under
ordinary growth adjoin an auxiliary shape $\beta\vdash s$ with
joint mass
$$
 \mathbb P(\nu,\beta)
   =\frac{m!}{(m+s)!}\frac{d_\nu}{d_\lambda}
                          c_{\lambda\beta}^{\nu}d_\beta .
$$
Summing over $\beta$ gives the ordinary law because the skew
dimension is $\sum_\beta c_{\lambda\beta}^{\nu}d_\beta$.
Summing over $\nu$ gives $d_\beta^2/s!$ by induction dimension.
Transitivity of restriction shows that the density in (2) is
the conditional expectation given $\nu$ of
$$
 R(\beta)=\frac{|J|}{d_\alpha d_\beta}
             \operatorname{mult}(\alpha,[\beta]\!\downarrow_J)
     =\sum_{g\in J}\frac{\chi_\alpha(g)}{d_\alpha}
                           \frac{\chi_\beta(g)}{d_\beta}.
$$
Indeed tilting by this function replaces the factor $d_\beta$
by $|J|\operatorname{mult}(\alpha,[\beta]\!\downarrow_J)/d_\alpha$.
This gives exactly the telescoped block law (1). Jensen and
column orthogonality of symmetric group characters bound (2) by
$$
             \mathbb E_{\rm Pl}R^2
       \le\sum_{\mathcal C}\frac{|\mathcal C\cap J|^2}{|\mathcal C|},
                                                               \tag{3}
$$
where $\mathcal C$ runs over conjugacy classes of $S_s$.

For completeness, let $t\ge2$ be the support size. At most
$\lfloor t/2\rfloor$ blocks can be active. Pick those blocks, then
the positive support sizes in order (at most $2^t$ choices), and
then their partial permutations. A block moving $u$ letters
has at most $\binom bu u!\le b^u$ choices. Thus the total count
in $J$ at support $t$ is at most
$$
 (2b)^t\sum_{l\le t/2}\binom sl
       \le (C_1 b)^t(s/t)^{t/2}.
$$
Each class there has size $s^{\underline t}/\prod_{i\ge2}i^{a_i}a_i!$
with $a_i$ the cycle counts. Its denominator is at most
$t^{\sum_i a_i}\le t^{t/2}$ and $s^{\underline t}\ge(s/e)^t$.
Bounding the sum of squared counts by the squared total, the
contribution to (3) is at most $(C_2 b^2/\sqrt t)^t$.
The terms past $4C_2^2 b^4$ have a geometric tail and each earlier
term is at most $\exp(O(b^4))$ by maximization. Add the identity
to obtain (2).

Apply Cauchy–Schwarz to transfer the [uniform arbitrary-start
growth estimate](fourier-extension.md#2-a-bound-independent-of-the-initial-shape)
at each boundary. Increase its logarithmic parameter to
$L=C_3(\log(2(n+2)/\epsilon)+b^4)$, then union bound over boundaries.
Except with probability $\operatorname{poly}(n,L)e^{-L}$, the
maximum ordinary addable probability of each true boundary is
at most $H/\sqrt{s+1}$ with $H=\operatorname{poly}(L)$.
No independence of successive shapes is required. The estimate
is uniform over the input labels. It does not use a Plancherel
assumption on the starting representation.

## 3. Proposals, tapes and contraction

Use the compressed complementary square of side $8(n+1)$ from
[the prefix extension](fourier-extension.md#3-an-auxiliary-square-of-quadratic-area-with-short-records).
At a block of size $r$ propose a path of $r$ successive additions
by the reflected hook walks, each with its own correction coin
from [the path preparation](plancherel-path.md#2-correcting-a-reflected-hook-walk).
Generate the whole path even if a coin failed. Require every
correction coin to pass and then a final coin with probability
$$
                           c d_\alpha/f .
$$
This number is at most one since $c d_\alpha$ is an isotypic
dimension in the skew space. Every legal path to $\nu$ has
corrected proposal mass $2^{-r} a!d_\nu/((a+r)!d_\mu)$.
Thus the one-attempt success probability, after summing all
endpoints, is
$$
                   u_\alpha=2^{-r}d_\alpha^2/r!,              \tag{4}
$$
between $1/(2^b b!)$ and $1/2$. The conditional endpoint law is
(1) and the accepted path is uniform given its endpoint.
Retry independently until success. Everything local to a proposed
skew diagram uses at most $\exp(O(b\log(b+1)))$ work. In particular
its legal orders can be tested using the coordinates of the added
cells alone. The contents and the order constraints determine
the skew generator matrices. Counts $f,c$ can be computed exactly
by enumeration of standard and LR tableaux with at most $b$ boxes.

A useful detail in comparing true and speculative blocks is that
the maximum **down** probability on the reflected complement
grows by at most a constant factor at each internal deletion.
Indeed the residue function (3) of [the characteristic proof](tableau-characteristics.md)
is multiplied at deletion content $x$ by
$(1-(z-x)^{-2})^{-1}$. Existing poles $y\ne x$ at distance
at least two gain at most $4/3$ in unnormalized mass.
All old corners other than $x$ survive and have nondecreasing
unnormalized mass. The new corners therefore share at most
the old mass of $x$, since the total decreases by one.
The complementary size stays above half its starting size, so
$2(4/3)^b$ bounds the factor over one proposal. At a true boundary
the maximum complementary down probability is at most twice the
ordinary up maximum.

Now batch whole blocks. Guess the sequence of reflected deletion
rows in each block and repair earlier guesses by clipping and sorting
as in [the parallel hook walk](square-sampler.md#4-a-parallel-batch-with-deterministic-wiring).
If $e$ earlier **blocks** disagree, the diagrams differ by at
most $2be$ cells. Couple with common tapes, including a common
batch-start cell code range. Until a first difference inside a
proposal the symmetric difference stays the same. The exit-cell
coupling, the last paragraph and a union bound over $r$ walks
give disagreement probability at most
$C_4 b^2(4/3)^b e H/\sqrt{s+1}$ on a good true boundary.
Coin thresholds agree whenever the cell histories agree. Use
the scheduled size for the correction even on repaired guesses.
The LR coin depends only on the skew cells and block type.
The expected number of reached attempts is at most $2^b b!$.
Thus at elapsed size $s_0$ take at most
$$
 \max\left\{1,\left\lfloor
    \frac{\sqrt{s_0+1}}{C_5 b^2(8/3)^b b!\, H}
                              \right\rfloor\right\}
$$
blocks per batch, shortening only at the end. The total number
of letters in a nonsingleton batch is $O(\sqrt n)$.
As before, a slot's old guessed prefix depends only on earlier
tapes. Expected wrong blocks contract by a factor of at least
two per sweep up to the true exceptional event. Single-block
batches run directly. Use $O(L)$ sweeps and
$O(2^b b! L)$ attempts, with $O(L)$-scale inner caps. A union
bound suffices even over speculative attempts because earlier
tapes alone determine the guessed starting shape.

There are $\widetilde O(\sqrt n\exp(O(b\log(b+1))))$ batches,
using that each block advances elapsed size by at least one.
The compressed row joins cost $\widetilde O(\sqrt n+b)$ per
layer. Inner hops, attempts and the $b$ sequential additions
within each proposal contribute only polynomial factors in
$L,b,2^b b!$. For an intra-block query, include that proposal's
own preceding deletions. Each slot can compute its local corrections
by comparing the at most $b$ crossed columns against the query,
after the common earlier-block prefix count has been supplied.
The start remains the common batch-start shape. This proves the
claimed gate budget for the forward classical computation.

## 4. Cleanup and producing both Young indices

First keep all input labels. Conditional on the sequence of
accepted **orders**, the between-block shapes are known. Prepare
the inverse tapes as in [the reflected rejection proof](plancherel-path.md#4-removing-the-extra-rejection-bits)
with the following modifications.

* The number of earlier failures is geometric with parameter (4).
  The failure predicate has probability at least $1/2$ and is
  prepared separately in each slot by constant-cutoff positive
  amplification. Each accepted proposal uses conditional walks
  for the known cells, the prescribed correction intervals and the
  final LR acceptance interval. Unused tapes are free. All queries
  at the same layer are done by sorted joins with read-only
  controls, including the inverse layers. The true earlier
  deletions used to rank invalid start codes now include the
  already supplied earlier cells of the same block.
* Allocate $O(L+\log(b!+1))$ bits per probability threshold with a
  sufficiently large constant. The positive LR acceptance
  probabilities are at least $1/b!$, and (4) is at least
  $1/(2^b b!)$. Rounding and cutoff errors on the joint state
  absorb these inverse factors. The finite geometric law uses
  rational arithmetic with bit length polynomial in $2^b b!,L$.
  The same hybrid on good records as in the path proof gives
  clean error. The extra polynomial factors in $b!$ are covered
  by the stated bound.
* Convert the accepted orders into unordered cell sets and local
  order labels. Conditioned on the cell sets, the orders are
  independent uniform legal orders, because subsequent steps
  depend only on the endpoints. Erase them by inverse uniform
  preparation using the explicit lists of legal orders. The cell
  sets determine every stored prefix and batch boundary. They
  occupy $O(n)$ records in total.

Finally use each cell set to apply the local isometry in (1) to
its input $(\alpha,P,Q)$. This **consumes** those labels. For a
fixed skew diagram the columns are orthonormal by the matrix-unit
calculation, even for $c>1$. One explicit implementation is to
construct the positive or signed real unit column $v_i$ for each
legal input basis label $i$, and use the reflections about
$(|{\rm in},i\rangle-|{\rm out},v_i\rangle)/\sqrt2$ in two
disjoint tagged spaces. The normals are orthonormal, and the
product exchanges each input basis state with its output vector.
Each reflection uses a dense state preparation on at most
$2(b!)^2$ principal coordinates with zero padding as needed.
There is no division by a potentially small pivot. Evaluate
the matrix sums with guard bits for their polynomial-in-$b!$
length and round in absolute error. A binary tree of squared
amplitudes prepares the normalized rounded vector, using
exact zeros for empty subtrees and phases for the signs. The
vector-norm normalization is stable since the ideal norm is one.
An inverse-polynomial error share in the total padded gate count
suffices for arithmetic and rotation synthesis. The order lists,
legal labels and circuit angles are deterministic from the
unchanged cell sets and are uncomputed. Both resulting words
recover those sets by their local row occurrence ranks together
with the prefix counts, so erase the cell records by sorted joins.

Before this last isometry distinct inputs retain orthogonal
control labels. The path error is therefore a maximum over
labels. Afterward orthogonal columns and the gate hybrid control
error on arbitrary superpositions. No global postselection is
used. As with the other path constructions this is an analytic
cost argument. The [reference](../../../experiments/young_subgroup_extension.py)
and [dense tests](../../../tests/test_young_subgroup_extension.py) check the
matrix-unit and Fourier identities.

The missing operation for the full transform is coherent mixing
between block cosets. Taking one block of size $n$ moves that
entire cost into the starting transform or the factorial-size
local implementation. Repeating the two-letter construction on
overlapping matchings is also outside the proof. Their permutation
products are not a direct product of commuting subgroups.
