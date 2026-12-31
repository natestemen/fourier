# Restarting the Young QFT from the older algorithms

**Recommendation.** Start from the mixed Schur transform and
the original coset induction, using the latter to specify what
the former has to do. A pair of color lists now gives a batched
circuit for insertions and exchanges with fixed fresh partners.
The next experiment is to put those partners in superposition
and consume their labels. Independently, the cyclic version of the
old tower gives a single Boolean phase sufficient for the full
transform. Both routes bypass the requirement to expose all
the intermediate shapes of a growth grid.

The unrestricted bound here is still the [manuscript's](hexagon/main.tex)
$O(n^{3/2}\Lambda^5)$, with $\Lambda$ logarithmic in size and
inverse error. The new results in the linked notes are research
derivations with component checks. Neither route gives a smaller
exponent yet.

## 1. Where each method spends its time

Use the [same two-index convention](README.md) throughout.
A gate is bounded in arity. Access, coherent arithmetic, signs,
unused labels and uncomputation are charged. Suppress logarithms
of size and inverse error. Where $m$ is the active size, sum
over $m=2,\ldots,n$. The second table traces the stages of the local research program.

| Prior algorithm | Operation or accounting | Reusable part |
|---|---|---|
| Diaconis–Rockmore, Clausen–Baum, Maslen–Rockmore and Maslen | Classical subgroup FFTs. The [Horner organization](routing/origins-tower.md#1-three-classical-ideas-to-retain-separately) gets down to $O(n^2 n!)$ arithmetic in the cited model. | Share partial sums along paths. Quantumly, provide an orthogonal accumulator and pay to remove the input address. |
| [Beals](https://doi.org/10.1145/258533.258548) and [Moore–Rockmore–Russell](https://arxiv.org/pdf/quant-ph/0304064#page=7) | Polynomial quantum time. A coarse tower-wide diameter charge gives the historical $n^4$ estimate. | Successor columns are isometries with orthogonal ranges. The choice of representatives and the way to merge those ranges are independent decisions. |
| [Kawano–Sekigawa](https://www.sciencedirect.com/science/article/pii/S0747717115001157) as decomposed by [BGO, Lemma 5.22](https://arxiv.org/pdf/2608.28569v2#page=25) | $\sum_m\sum_{r\le m} r^{3/2}$ gives $n^{7/2}$. This is the later coherent cost analysis. The 2016 article reported $O(n^3\log n)$ in its own accounting. | Mackey restriction leaves deterministic relabelings except when the two small shapes agree. Compress the corner matrix there. |
| [Bruinsma, Grinko and Ozols](https://arxiv.org/pdf/2608.28569v2#page=13) | $m$ accumulator updates costing $m$ each, giving $n^3$. | Cancel neighboring representation actions. Look for whole words or products that simplify before compilation. |
| [Rajakumar, Rathore and Zhou](https://arxiv.org/pdf/2612.17325v1#page=13) | $\sqrt m$ attempts costing $m$ each, giving $n^{5/2}$. | A single success amplitude for all inputs permits coherent amplification. Check the *least* singular value of a proposed replacement. |
| [Bacon–Chuang–Harrow](https://arxiv.org/abs/quant-ph/0601001), [Krovi and the correction](https://arxiv.org/pdf/2509.22640#page=3), [Nguyen](https://arxiv.org/abs/2310.01613) and related Schur transforms | High rank is expensive. In a distinct-letter word the alphabet has size $n$, and some implementations already call a symmetric QFT. [Details by circuit](routing/origins-duality.md#1-which-earlier-algorithms-give-both-indices). | Use both ordinary and dual letters. At final weight zero the multiplicity consists of exactly the two desired paths. |
| [Muchane](https://arxiv.org/abs/2610.16827), [Rathore–Zhou](https://arxiv.org/abs/2610.05752), [bosonic Howe transforms](https://arxiv.org/abs/2612.37677) | Class functions and equivariant embeddings. The central transform has one coordinate per shape. | Prepare coherent shape information or transport an action through a physical embedding. Preserving off-diagonal matrix units remains essential. |

| Local construction | Total gate power | What it changed |
|---|---:|---|
| [Time cuts](induction/time-cuts.md) | $2$ | Compress an entire one-letter stream using the nested Cauchy subspaces. Still $n$ separate transforms. |
| [Two-dimensional batching](induction/two-dimensional.md) | $11/6$ then $7/4$ | Choose both axes together, exploit determinants at opposite signs, then accelerate subgroup actions. |
| [Six bands and their refinement](routing/band-grid.md) | $5/3$ then $3/2+1/\ell$ | Change signs along the sweep to control the two kinds of work. |
| [Width-sensitive recursion](routing/three-halves.md) and [staircase](routing/slab-free.md) | $3/2$ | Schedule by actual widths, synchronize index changes and bound recursion on all shapes. The [compiler work](compiler/three-logs.md) targets logarithms. |

The last row has an instructive cost example. At balanced size
$n\asymp K^2$, there are order $K^2$ crossings and order $K$
active sites at a typical interior crossing of the random
binary grid with independent fair entries. Even perfect
arithmetic for the weights would leave a large changing
transformation. The [worst-case stripe bound](routing/stripe-barrier.md)
assumes clean exposed stripes on the whole legal sector.
A different path through the same representation space need
not expose them.

## 2. Three savings and their limits

1. **Move all the digits together.** The [tower reconstruction](routing/origins-tower.md)
   gives reversible extraction and restoration of all stable,
   cyclic or suffix-reversal digits in $\widetilde O(n)$ gates.
   Separately, the shortest literal walk between representatives
   at one level ending at identity has length $m(m-1)-L_0$
   when every representative has length at most $L_0$, for
   $m-1\le L_0\le\binom m2$. Reversals save nearly a factor
   of two on relative rotations. They cannot change the power.
2. **Charge the eraser.** The [modern circuit analysis](routing/origins-modern.md)
   gives $\Omega(n^2)$ gates if every induction boundary must
   display separate box contents, even with free choice of
   transversal. Requiring the individual RRZ attempt boundaries
   too gives $\Omega(n^{5/2})$. The scope of these statements
   matters. They do not bound the unrestricted QFT. The same
   analysis gives a way to price an eraser using output groups.
   For the specified isometric branches, if the normalized eraser
   for group $B$ costs a block scale $\beta_B$, choose proposal
   masses proportional to $\beta_B^2$. The amplification factor
   is $\sqrt{\sum_B\beta_B^2}$. Simply projecting a uniform tag
   puts back the entire old loss.
3. **Change which basis is physical.** The [singlet encoder](routing/origins-duality.md)
   uses the [Baer–Haah Pauli gap](https://arxiv.org/pdf/2607.20919#page=3)
   and recursive color buckets to orthonormalize all permutation
   contractions in quasilinear cost at a chosen rank
   $n\le d=O_\delta(n^{1+\delta})$ for fixed $\delta>0$.
   Both group actions become slot permutations. The remaining
   map consumes two tableaux to prepare a specific invariant
   matrix unit. Projecting onto the joint space alone cannot
   resolve them. This is a different place to start the algorithm.

## 3. What to build next

### First choice — erase the partners in the color-pair circuit

An old induction step appends a letter and then has to erase its
address. In the mixed singlet, appending Bell pairs already
approximates a whole string of the right growth weights. The
[operator comparison](routing/origins-duality.md#8-the-bridge-back-to-the-old-tower)
has error $O(n/d)$ for a fixed placement on **any** earlier
state. Yet at a balanced split the uncorrected map consuming
arbitrary placements has condition number
$\exp(\Theta(n^2/d))$ for $d\gg n$. At $d=n^{5/4}$ those
figures are $O(n^{-1/4})$ and $\exp(\Theta(n^{3/4}))$.
Testing individual columns would give a misleading verdict.

Now split a permutation into two uniform factors, add the
permutation sign on the second factor and apply the two
encoders. The middle records become an alternating list of
pairs of colors. The two content factors $1+c/q$ and $1-c/q$
multiply to the [old square Gram](routing/merge-square-frame.md).
The [new exterior realization](routing/origins-square.md)
gives the exact identity
$$
     W_h C_h=C_{h+1}\sqrt{I-J_{h+1}^2/q^2}\ \iota .
$$
Here $C_h$ encodes $h$ red matches, $\iota$ adds a fixed match,
$J_{h+1}$ sums its exchanges with the earlier matches, and $W_h$
appends a color pair, excluding duplicates. A run of such
insertions is one sample without replacement. Its normalized
isometry costs $\widetilde O(k)$ within the exterior coordinates,
including the sorting signs. At $q\ge k$ the unnormalized
squared norm on those inputs exceeds $1/2$ even for $k$
insertions. Converting to these coordinates at $q=Ck$ is a
separate open cost.

**Including the other outcome.** Sample with replacement.
Each repeated color pair now implements the complementary
$J_i/q$ exchange by replacing one target. The final blue edges
record the chains of replacements. Sorting by color pair and
time, then recovering those chains, implements the
[whole fresh run](routing/origins-square.md#3-both-outcomes-for-a-run-of-fresh-matches)
without keeping the draws or scanning after each step.

**Next experiment.** Consume an unknown matching of the fresh
partners. The [exact sum over set partitions](routing/origins-square.md#5-the-exact-sum-when-the-fresh-partners-are-unknown)
shows what has to interfere. Already at two fresh slots,
different assignments can give the same external colors. A
single rotation repairs the problem there. At three slots its
angle would have to depend on the representation. At growing
size the all-insertion columns alone become exponentially
ill-conditioned at $q=\Theta(k)$. The complementary outcomes
have to restore the missing norm coherently. General incoming
red slots also require removals. Even success for a shared square
would need an extension to the [packet merge](routing/frame-packets.md)
or a direct singlet path readout.

### Independent route — one phase for the whole cyclic tower

The inverse long-cycle exponents sum to the major index by
[Adin and Roichman](https://arxiv.org/pdf/math/0002245#page=5).
Its parity is the product of signs of comparisons in a fixed
perfect matching. We can recover both Young indices using
$O(\log^2 n)$ calls to that **one fixed phase** and
$\widetilde O(n)$ other gates. It has to act in the
[hybrid encoding](routing/frame-bridge.md), with one ordinary
Young index and the other in a physical permutation. Applying
the sign to an ordinary input array is trivial and cannot do
this job. The [decoder](routing/origins-major.md) changes
pairings to read circular comparisons in parallel, sorts once
around the circle, then uses two adjacent value swaps to recover
the absolute labels. Conversely the full QFT implements the
phase by decoding and re-encoding.

The reason to study this phase alongside the existing
[fixed cut](reductions/mask-phase.md) is its exact
[pair tensor structure](routing/origins-pairs.md). On the trivial
input each Fourier matrix has rank at most one and the output
has $\Theta(n^{1/3})$ rows with high probability. But the
probability of only two rows drops from $8/9$ at $n=4$ to
$4.42\times10^{-5}$ at $n=100$. And a phase accurate on nearly
all permutations can still erase every comparison that tells
two neighboring values apart. The [query bound](routing/origins-major.md#6-a-limit-of-the-averaged-error-strategy)
quantifies this failure for conjugated phase queries.
The next test is a controlled action on a nontrivial input
shape with uniform error. Preparing the uniform-input output
alone would be insufficient.

## 4. Scope and checks

This was a targeted search through primary papers, preprints,
publisher records, their references and the local derivations.
Searches covered the symmetric-group quantum Fourier transform,
subgroup chains and separation of variables, high-dimensional
and mixed Schur transforms, character transforms, cyclic bases
and the major index. The [companion survey](recent-transforms.md)
covers other finite and continuous groups, wreath products,
oscillators and compiler ideas. The original Beals proceedings
text was unavailable beyond its abstract. The circuit accounting
there relies on later explicit reconstructions. Version-specific
claims and theorem locations are in the three detailed surveys.
No priority claim is intended for the deductions here.

The [phase reference](../../experiments/origins_major.py) and
[tests](../../tests/test_origins_major.py) check the cyclic
projector identity, Walsh masks, the window shortcut against
three sorts and the small Fourier spectra. A separate exhaustive
run recovered all $8!$ permutations at size eight. The
[singlet and square checks](../../tests/test_origins_duality.py)
compute Gram matrices, explicit matrix units, polar overlaps,
wedge columns and the [batched exchange rule](../../experiments/origins_square.py).
The full set-partition sum passes a Gram check through five
slots. These are small instances of the identities. There is
no compiled end-to-end
quasilinear transform.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_origins*.py tests/test_qft_docs.py
```
