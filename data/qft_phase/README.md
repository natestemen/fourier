# Phase lookups and retained growth arithmetic for the Young QFT

At 10,000 boxes the lowest of three previous full-transform estimates
falls from **8.795 trillion to 4.116 trillion Toffoli-class gates**.
The new estimate is **4.959 trillion** if Grow keeps its original
workspace schedule. [Keeping selected checkpoints](checkpoints.md)
gives **4.406 trillion** with 124,614 extra growth wires.
At one million the same grid layout falls from
$1.120\times10^{18}$ to $8.118\times10^{17}$ class gates.

All columns start with a one-line permutation and return two tableau
row words and the partition. They use the same $10^{-3}$ operator-error
target. The [integer ledger](comparison.csv) compares the
[optimized induction](../qft_optimized/interface.csv), the
[capacity-controlled induction](../qft_hybrid/README.md) run by itself
and the [finite grid](../qft_wide/gates.csv), each before and after the
substitutions below. The capacity-controlled baseline is recomputed at
all five sizes, including the two beyond its previous table.

| Size | Previous minimum | New minimum with the original Grow workspace schedule | New minimum with Grow tapes | Reduction with tapes |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 106,250,231 | 74,485,416 | 39,236,166 | 63.1% |
| 1,000 | 20,279,533,565 | 14,157,784,818 | 8,945,154,707 | 55.9% |
| 10,000 | 8.795e12 | 4.959e12 | 4.116e12 | 53.2% |
| 100,000 | 4.342e15 | 3.072e15 | 2.952e15 | 32.0% |
| 1,000,000 | 1.120e18 | 8.213e17 | 8.118e17 | 27.5% |

The optimized induction wins the new comparison through 100,000. The
16-chunk grid wins at one million. At 10,000 the previous minimum was
the separate capacity-controlled base. Holding the optimized induction
fixed instead gives $9.127$ trillion before and $4.116$ trillion after.
The corresponding changes are 3.770 trillion for reads, 0.398 trillion
for corner edits and 0.842 trillion for growth arithmetic.

The [three-log bound](../../docs/qft/compiler/three-logs.md) has a
separate, extremely large proof threshold. The
[induction](../../docs/qft/hexagon/bounds.tex) chooses direct bases
at every width below $2^{70}\simeq1.18\times10^{21}$. This sufficient
cutoff gives no estimate of the best practical crossover. The table
prices finite schedules with explicit choices of base and grid size.
The last two rows bracket a change of winner on the sampled sizes,
without measuring hardware runtime or verifying the three-log schedule.

## A table read with a measured inverse

The [emitter](../../experiments/qft_phase_lookup.py) adapts the rotation
sequence in [Sünderhauf, Eqs. (3)–(6)](https://arxiv.org/pdf/2612.24817)
to a pair of retained one-hot address banks. For a public bound $B$,
split the address at $c$ bits. Write $L=2^c$ and $H=1+\lfloor B/L\rfloor$.
Prepare indicators for each low column and high row with at most
$L+H-2$ temporary ANDs. A pruned decoder splits a parent flag $p$ into
$p\land x$ and $p\oplus(p\land x)$. Its leaves are one-hot even on
unused addresses. Fill the last partial row with zeros.

Fix one output bit. Rows constant across the low address use only
CNOTs from their row flags. Combine them into a single zero row for
the rotation sequence and XOR in any required ones afterwards. For
the remaining $h$ rows including that zero row when needed, write
$f_i$ for their values in the selected column. With no varying row
there is no rotation. Otherwise use even or odd $h$ as follows.

* The initial angle in units of $\pi/4$ is
  $(-1)^i+[h\text{ even}]$ for selected row $i$.
* For $j<h-1$ add $2(f_j-f_{j+1})+(-1)^{j+1}$ with a minus sign
  when $i>j$. Finally add $2(f_{h-1}+f_0)-1$.

The sum is $4f_0$ at row zero. Consecutive sums differ by
$4(f_i-f_{i+1})$, so every row has sum $4f_i$. The terms after the
initial offset lie in $\{\pm1,\pm3\}$. Each needs one signed $T$ and
one signed $S$. Negations use the parity of a known set of column
flags XORed with a prefix predicate from the row flags. Conjugating
by those CNOTs implements the signs. On a clean bit the sequence
$H$, $R_z(\pi f_i)$, $H$, $S$ produces the exact value $f_i$.

The $T$ count is $t(h)=h+2-(h\bmod 2)$ for $h\ge2$. We remove the
phase of the physical gates by replacing $t(h)/2+(h\bmod2)$ of the
$T$ gates with $X T^\dagger X$ and $\lfloor h/2\rfloor$ of the $S$
gates with $X S^\dagger X$. These replacements keep each rotation
but negate its fixed phase. The total phase is then zero.

After read-only use, measure the answer bits in the $X$ basis. For
outcome $m$ and table word $a_{ij}$ the phase is $(-1)^{m\cdot a_{ij}}$.
Apply a CZ between each pair of row and column flags where that dot
product is odd. This cancels the phase on all addresses simultaneously.
Reset the measured answer and undo the two indicator trees in reverse
order with [temporary-AND erasure](https://arxiv.org/abs/1709.06648).
Only workspace is measured. Inputs and the two indicator banks must
remain unchanged until their last use. An inverse transform can compute
the same classical answer, use the inverse controlled operation and
erase the answer by this same rule.

For signed star logarithms the price reserves $t(H)$ per output bit,
compares the full and odd-part reads and keeps the
[previous monomial option](../../experiments/qft_qualtran/lean_star.py).
The shift and exponent additions are charged when using odd parts.
For a $b$-bit nearest axial angle
$\operatorname{round}(2^b\arcsin(1/r)/(2\pi))$,
$\arcsin x\le\pi x/2$ for $0\le x\le1$. A nonzero bit $j$ therefore
requires $r\le2^{b-1-j}$. The top bit is zero for the widths used.
For each lower bit reserve at most
$t(\min(H,2+\lfloor 2^{b-1-j}/L\rfloor))$ gates, with one row
allowed for all constant contributions. Only public powers of two
are used for $L$. Each lookup rounds its own $T$ contribution up to
a whole class unit per four $T$ gates.

For $\sigma_i$ on a standard tableau the gap is at most $i$.
The [counter](../../experiments/qft_qualtran/phase_benchmark.py) rounds
the public cap upward in at most 32 bins per binary width. Each bin
chooses the cheaper of a full table and the previous implementation.
The previous hybrid series can itself take the new small-gap table.
All its series arithmetic and multiplexing remain charged. Every
adjoint call is charged. Skew actions use their full ambient bound.
The [earlier promise and error analysis](../qft_optimized/induction.md)
continues to apply since the new full tables round to the nearest word
and the small-gap substitution preserves the old table entries.

## Sorted corner edits

The [new emitter](../../experiments/qft_corner_shift.py) keeps both
sorted valid prefixes and all zero-padded tails. Delete the added
content from the addable list. For each of its two neighbors, delete it
from the removable list if present or insert it into the addable list
otherwise. Insert the content in the removable list. Each list has
enough space since deletions precede insertions. Swapping the roles of
the two lists implements the inverse for clearing the original banks.

An insertion scans for the first record at or beyond the new value,
treating blanks as larger than any valid word. At that slot write the
new record. Copy following records from their left neighbor. A deletion
copies from the right neighbor starting at the deleted slot. Each edit
of $K$ records of $w$ bits needs at most $K(5w+4)$ forward CCXs for a
comparison, validity and enable masks, and up to two multiplexers.
The two membership scans cost at most $2K(w+1)$, with another $6w+4$
for neighboring contents and enables. Charge physical reversal, both
bank writers and both sweeps at all $n$ levels. The total allowance
is $8n[6K(5w+4)+2K(w+1)+6w+4]$. This replaces the quadratic rank
scatter. Input conversion, row conversion, and even the redundant
native shape budget remain in the optimized induction price.

## Retaining the Grow computation

In [RRZ v1.0.0](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/snqft/arithmetic.py)
a level with $S$ addable slots runs the step, sum and angle oracles
$4S(S-1)$, $4(S-2)$ and $2S$ times. Keep every intermediate product,
partial sum and angle through the entire attempt sequence. The corner
data and angle controls are unchanged by those attempts. Use the
[compute-only form and measured inverse](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/snqft/reversible.py)
in reverse dependency order. The charged forward counts become
$S(S-1)$, $S-2$, and $S$. The counter compiles each original Boolean
program for its exact number of ANDs. It preserves the validity masks,
slot operations, controls and rotation precisions.

This trades substantial space for gates. The original tape for direct induction at
10,000 reserves **230,780,619 additional growth wires** at the largest
level when assigning a wire to every Boolean node and output. At
100,000 that allowance is **3,243,764,610**. The grid also inherits
the [large existing storage costs](../qft_wide/README.md).
The middle column of the comparison declines this particular trade.
[Reusing affine work](checkpoints.md) reduces the extra growth
allowance at 10,000 to 58,287,274 wires at the same Toffoli count.

## Reproduction and scope

From the repository root, in the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment),
run the following commands.

~~~sh
d=/tmp/fourier-rrz-v1-0-0
MPLCONFIGDIR="$d/mpl" "$d/.venv/bin/python" -m experiments.qft_qualtran.phase_benchmark
MPLCONFIGDIR="$d/mpl" "$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_phase_pricing.py'
uv run --no-sync pytest -q tests/test_qft_phase_lookup.py tests/test_qft_interface.py tests/test_qft_base.py tests/test_qft_lean_data.py tests/test_qft_hybrid_data.py
~~~

The replay checks the old ladder sum, grid star charges and entire
descendant total before substitution. The pinned tests check the
Grow program and inverse gate counts against Qualtran and recount
ladder multiplicities by level through 10,000. The local tests simulate phase
loads on superpositions, all measurement corrections at small widths,
and both directions of every corner update through nine boxes. The
unitary reference uses CCXs for forward temporary ANDs and their
reversal. The pricing uses measurement-assisted erasure of clean ANDs.

These estimates inherit analytical allowances for the complete
transforms. They count logical Toffoli-class gates with fixed rotations
priced separately. The CZ corrections can be dense and Clifford counts
are excluded. There is no new peak allocation for the complete
transform, gate-level compilation of the full recursion, physical
latency estimate, or change to the asymptotic exponent.
