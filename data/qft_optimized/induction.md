# An induction base with prefix-dependent rotations

[base.csv](base.csv) reprices the entire RRZ induction at operator error
$10^{-3}$. It uses their native input and output registers. This is a
standalone base case for the hybrid strategy. It does not use the exchange
grid. The [schedule](../../experiments/qft_base.py) is independent of
Qualtran. The [counter](../../experiments/qft_base_qualtran.py) imports
the unmodified [RRZ v1.0.0 implementation](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/tree/v1.0.0)
at commit `9068d6bb445be0375ebe79664f7e88c2bec9c323`.

## Three changes

1. **Choose the read at each public position.** In a standard tableau
   the first $i+1$ boxes form a diagram. Its first row and first column
   together occupy at most $i+1$ boxes. The largest content minus the
   smallest is therefore at most $i$. Keep RRZ's full sort, difference,
   exchange, inverse sort and control counter. Feed only the low
   $d=\max(4,\operatorname{bitlength}i)$ bits of the absolute difference
   into the angle routine of $\sigma_i$ for $i\ge 2$. Use zero extension
   if needed. High bits bypass the read and are erased with the difference.
   For each $d$ minimize the sum of the actual forward and inverse
   Qualtran prices over the hybrid table widths $4\le k\le\min(d,13)$.
   This can select a pure table. RRZ use $k=4$ throughout. The controls
   never branch on an observed gap. Both paths of the series and table
   multiplexer are paid for whenever $k<d$.
2. **Complement the phase register.** In the $Y$ eigenbasis, a signed
   kick applies opposite translations to a shared gradient register.
   For $C(y)=2^b-1-y$, $C(C(y)+t)=y-t\pmod{2^b}$. Conjugate the
   controlled add by $2b$ CNOTs from the eigenbit, dropping two controlled
   negations of the angle. This saves $2b-2$ temporary ANDs and works on
   every gradient state, even with the external control off. The counter
   actually decomposes this replacement for both Young and Grow.
3. **Use fewer bits for Grow.** Use the same $b$ as RRZ for Young. Rebuild
   their weight products, tails, roots, CORDIC, angle cache and Grow slots
   at $g\le b$ subject to the following bound. Adding to the high $g$ bits
   is translation by a multiple of $2^{b-g}$, so the gradient is shared.

### Why the promise survives amplification

On a fixed incoming right path with shape $\lambda$, Grow writes an
addable content $a$ into the new left slot and copies it for the right
path. Move preserves standard tableaux of shape $\mu=\lambda+a$,
including for every reversed ladder. During amplification it suffices
to follow the attempt image and its success projection. Starting from
success, inverse Mix and Move still give standard left tableaux of
shape $\mu$. If the last box is $a$, the prefix has shape $\lambda$
and inverse Grow can rotate the empty slot and the addable contents.
If it is another box, that box is removable already in $\lambda$,
hence outside these planes. It cannot pass the blank-slot reflection.
Thus projecting back onto the source restores the original promise.
The next forward attempt on the unprojected part just cancels the
inverse. At corresponding intermediate cuts its states retrace the
valid inverse trajectory. Both spans are preserved, including for
superpositions of shapes and arbitrary reference systems.

All comparisons with ideal gates are on these ideal trajectories.
The actual map on out-of-range words can be any consistent reversible
extension. As usual, recycled clean work can be modeled by reuse of
physical wires with ideal value zero at the reuse points. The error
telescopes with the ideal prefix on the right. No postselection or
fresh assumption about the approximate state's validity is needed.

### A whole-unitary bound for sequential Grow

For fixed valid shape data, each live slot rotates the plane of the
blank vector $e$ and a different basis vector $x_j$. Interpolate its
matrix angle linearly with velocity $\delta_j$ between the ideal and
rounded versions. For the product $G=G_s\cdots G_1$,
$$
 G^T\dot G=\sum_j \delta_j(x_j u_j^T-u_j x_j^T),\qquad
 u_j=(G_{j-1}\cdots G_1)^T e .
$$
Each $u_j$ is unit and supported on $e,x_1,\ldots,x_{j-1}$, so the
summands are orthogonal in Frobenius inner product. The squared
Frobenius norm is $2\sum_j\delta_j^2$. Nonzero singular values of
a real skew matrix occur in pairs. Integrating its spectral norm
therefore bounds the **whole** Grow error by $\|\delta\|_2$.
The copy, controls, spectators, direct sum over shapes and physical
inverse preserve the bound.

Use RRZ's [Grow error lemma](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/docs/grow-angle-bound.md)
and [hybrid analysis](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/snqft/angle_hybrid.py).
Write $c_m=2k_m+1$ for the number of attempts including adjoints,
$S_m=1+\lfloor(\sqrt{8(m-1)+1}-1)/2\rfloor$ and
$N=\sum_m c_m(m-2)$. Choose the smallest supported $g$ with
$$
 2\pi\left(0.51 N 2^{-b}
 +0.67\,2^{-g}\sum_m c_m\lceil\sqrt{S_m}\rceil\right)
 \le 0.99\epsilon .
$$
The code rounds $\pi$ up to $355/113$ and compares rationals.
The other 1% uses RRZ's per-rotation tolerance, including the extra
$2b$ gradient rotations. The [width ledger](verified_ladders.csv)
records 2,394,288 tested addresses across all selected configurations.
The maximum numerical error was below 0.505 units of the last place.
The exhaustive checks use the upstream arithmetic gate lists in both
directions, check every packed table constant, and test Qualtran's
lookup and inverse at boundary inputs. They do not simulate millions
of whole transforms or prove the library implementation correct.

## What the totals include

For each size first reproduce the published implementation's bundled
unrounded totals, peak, ladder price and fixed rotation count. Subtract
all ladder calls and Grow slots and both calls to the cached arithmetic
per level, then add their replacements. The two directions have equal
non-Clifford prices. All other charges, including Mix, reflections,
initialization and RRZ's modeled shape update, stay in the total.
The level sums use the exact tie at $m=4$ and high-precision thresholds
for the other amplification changes, checked against the upstream totals.

* One CCX, temporary AND or controlled swap counts as one. Every four
  lookup T gates count as one. The two setup T gates are left over.
  `t_before_fixed` uses 7 T per exact CCX or Fredkin, 4 per temporary
  AND and the actual raw T field. `two_qubit_subtotal` includes 6, 8
  and 4 entangling gates respectively for these primitives, including
  the conditional correction on AND erasure. It excludes other Cliffords
  and lookup wiring. Fixed rotations are counted separately, unsynthesized.
* The estimated peak takes the maximum of the reduced-precision level
  with the unused gradient wires, the live attempt data plus the old
  ladder scratch **and** the largest new read allocation, and the input
  adapter. It inherits RRZ's last-level and shape-update models. This
  is not a liveness analysis of an emitted full transform.
* The primary interface takes zero-based coset digits and returns
  contents of the left tableau, successive corner ranks of the right
  tableau and the endpoint corner lists. The optional `with_one_line`
  starts with a one-based permutation. Subtract one per word, then
  process positions from the end. For each earlier $x$ and final $y$,
  subtract $[x>y]$ from $x$. Distinctness lets the flag be erased by
  $[x'\ge y]$. Two comparisons and a controlled decrement take at most
  $3w-1$ temporary ANDs using one carry per bit, $w=\operatorname{bitlength}(2n)$.
  The resulting digits invert the repository's transversal product.
  Output is still in RRZ's encoding.

## Reproduction in an isolated environment

~~~sh
d=/tmp/fourier-rrz-v1-0-0
git clone --depth 1 --branch v1.0.0 https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate.git "$d"
uv venv --python 3.13 "$d/.venv"
uv pip install --python "$d/.venv/bin/python" -c "$d/requirements.lock" -e "$d"
MPLCONFIGDIR="$d/mpl" "$d/.venv/bin/python" -m experiments.qft_base_qualtran --check --output-dir /tmp/qft-checked
~~~

Omit `--check` for pricing alone. No upstream package is needed to
run the [local tests](../../tests/test_qft_base.py) or the grid search.

## Matching the grid's external registers

[interface.csv](interface.csv) charges one-based one-line input and both
tableaux in row words plus the endpoint partition. Keep the optimized
RRZ induction above, adding the input adapter. Save the added content
of each level as the right tableau's next entry, replacing the compressed
corner-rank write. The first content of each tableau is the known zero
content. Keep even the redundant native shape-update charge, and **add**
the following prices from the [reversible emitter](../../experiments/qft_interface.py).

Write $w=\operatorname{bitlength}(2v)$,
$K=1+\lfloor(\sqrt{8v+1}-1)/2\rfloor$. Store contents offset by $v$.
Tableau entries can use zero as blank. Corner lists each have $K$
slots with separate validity bits, including for contents $\pm v$.
Use separate empty target lists for each update and alternate the
two banks.

1. Suppose the new box has content $c$. From the addables $X$ delete
   $c$. For each $c\pm1$ remove it from the removables $Y$ if present,
   else insert it into $X$. Put $c$ in $Y$. On the disabled sector
   simply copy both lists. Rank each valid candidate by the number
   of smaller survivors and scatter to the corresponding slot,
   undoing the rank work before advancing. The inverse update is
   the same rule with $X,Y$ exchanged. Use it to erase the original
   lists. Reverse the entire sequence from the right contents before
   output conversion, clearing the known initial lists.
2. For content $c_i$ let $h_i$ count occurrences of $c_i$ through
   position $i$. Boxes on a diagonal occur in increasing row order,
   so the row is $h_i+\max(0,-c_i)$. The inverse uses the count of
   the current row through $i$ minus its row number. Compute into
   fresh words and run the inverse writer backwards to clear the
   contents. Blank entries stay blank. Count each row in the left
   tableau to output the partition.

For a single scatter, the less-than predicate uses at most $3w$
CCXs, the live mask one and the conditional increment $w$. A rank
equality and conditional write use at most $2w+1$ more. Reverse the
Boolean work. There are two lists, two evaluations per update and
two sweeps. Each list has at most $K+2$ candidates. Computing the
candidate flags, neighboring words and their reversals costs at most
$32w(K+2)$ per evaluation across both lists. The allowance
$128wv(K+4)^2$ covers the sum. The row operations use two writers
per tableau, each with at most $v(v+1)/2$ match increments and $v$
offsets, plus $v^2$ matches for the partition. A masked match takes
at most $6w$ CCXs with carry cleanup and an offset costs at most
$16w$. Reserve $100wv^2+40wv$ including first entries and digit
adjustments. This is deliberately conservative. These same two
allowances also appear in the capacity-controlled grid children.

The qubit allowance adds $4vw$ wires for the right contents, two
outputs and partition, plus $256(K+4)(w+1)$ for alternating corner
banks, candidate flags and one rank or row computation. Each rank
visits the candidates serially and clears its scratch. Row counts
use one in-place ripple, with independent output counters. The native
peak and its unused corner-rank storage are retained in this estimate.
At $v=1,000$ this gives 242,960 wires versus 48,432 with native
registers. It would be misleading to pair the row-word price with
the compact native peak.

The [tests](../../tests/test_qft_interface.py) run the actual X, CX
and CCX instructions in both directions on every partition transition
through nine boxes and every standard tableau through eight boxes.
They check the full register including scratch, all blank tails and
the disabled transition. Reproduce with
`uv run python -m experiments.qft_interface`.
