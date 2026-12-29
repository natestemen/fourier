# Reusing the column scan across a particle reflection

The [walk counter](../../../experiments/qft_walk_tradeoff.py) prices a
replacement for the [uniform walk](uniform-particle.md) on the finite
**star** grids. Keep the [archived layouts](../../../data/qft_comparison/published.csv),
clocks, signed log interface and global $10^{-3}$ operator-error target.
At $n=10{,}000$ the revised walk budget is $8.40\times10^{12}$
Toffoli-class gates. This uses 31% of the entire published RRZ budget
before other grid work. Even with full coherent cleanup, the walk alone
uses about half of the former walk subtotal.

Run `uv run python -m experiments.qft_walk_tradeoff` from the repository
root. The old column follows the archived comparison's CCX extraction,
which omitted some walk gates including zero reflections, in-place
subtraction and output swaps. Both revised columns include them. The
coherent column reverses every temporary AND. The measured column charges
one temporary AND for computation, then an $X$-basis measurement and a
possible Clifford correction for erasure.

| $n$ | Old selected CCX | Revised coherent | Revised measured | Measured $T$ | Measured two-qubit | Walk qubits |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1.149e9 | 6.610e8 | 3.305e8 | 1.325e9 | 5.630e9 | 42,846 |
| 1,000 | 1.991e11 | 1.125e11 | 5.623e10 | 2.252e11 | 8.201e11 | 101,453 |
| 10,000 | 3.244e13 | 1.680e13 | 8.401e12 | 3.362e13 | 1.075e14 | 287,221 |
| 100,000 | 8.575e15 | 3.969e15 | 1.984e15 | 7.939e15 | 2.392e16 | 902,594 |
| 1,000,000 | 1.382e18 | 6.367e17 | 3.184e17 | 1.274e18 | 3.655e18 | 3,012,690 |

These are analytical construction budgets on an all-to-all model. They
exclude log formation, shared gradient preparation, geometry, wedges,
external routing, children and the rest of the grid. Walk qubits are
additional space during one tick. The extra signal cost is included.
In the measured variant without reusing either tape the $n=10{,}000$
walk costs $1.395\times10^{13}$, isolating a factor of 1.66 from reuse.

## 1. Two reusable tapes

Let $K$ be the public capacity, $r=\lceil\log_2 K\rceil$ and
$f=\operatorname{bitlength}(K)$. The star layout has sorted finite sites
$x_0<y_0<\cdots<y_{k-2}<x_{k-1}$, $k\le K$, and the star at column $k-1$.
Write $x,y$ for the **rank registers** in the following schedule.
Use $R$ for the column launch retaining $y$ and $L_0$ for the row
launch retaining $x$. Split $R$ at the last operation changing $x$.

* Open the $y$ tape from its source rank. A unary read loads the coordinate
  and log. Compute the entire column's cumulative distribution (CDF),
  with interval powers and starts, on this tape. It uses the read-only
  geometry, logs and $y$, independently of the rank and coin targets.
* The rank step prepares the proposal coin, uses endpoint comparisons to
  XOR the chosen rank and overflow onto signal wires, and clears comparison
  history **before** changing the coin. Now open a separate $x$ tape,
  reading just its coordinate and log. It depends only on $x$ and
  read-only inputs.
* The correction step subtracts the selected interval start, erases the
  low proposal bits by conditional Hadamards, applies the comparison
  correction and signs. It preserves both ranks. Its local arithmetic
  and selected start are erased from unchanged inputs. Close the $y$ tape.

Apply $L_0^\dagger$ while keeping the $x$ tape. For each of $t$ rounds
perform the left phase, $L_0$, then open the $y$ tape again. Apply
inverse correction, close $x$, and undo the rank step. Keep the $y$ tape
through the right phase, repeat the rank step, open $x$, apply the
correction, close $y$ and apply $L_0^\dagger$. Close $x$ after the loop
and swap the output rank into place. Each expensive tape is opened
$t+1$ times, instead of $2t+1$.

The left phase is $I-2\Pi_L$, the right phase $2\Pi_R-I$. For each
$\Pi$, test every **non-source signal** wire for zero. Charge the opposite
sign by a $Z$ on the slot enable. Neither phase tests the cached data.
The left steps preserve $x$ and the right phase preserves $y$. This
proves the cancellations on arbitrary signal states, including dirty
coin registers, by commuting a tape computation through gates preserving
its controls. The tapes can be entangled with the labels. No copy of
a label remains when it is changed.

Each launch has its own private invalid-source bit. A third flag is
proposal overflow and a fourth is comparison rejection. A raw invalid
source toggles its private bit. Its arithmetic uses fixed-width defaults.
The row launch prepares a rank over $[0,K)$, so it can visit padded columns.
An invalid column source cannot match because of its private flag.
Consequently the active signal block has no cross terms with invalid
sources even if the zero tests include all raw source ranks. Empty
geometry has degree zero. The slot enable controls all signal updates,
signs, reflections and final swap. Comparison Hadamards can be
unconditional in cancelling pairs around a disabled rejection write.

## 2. Coarser gaps and grouped comparison coins

Let $b\ge\max(16,r+6)$, $u=2^{-b}$, $L=r+5$, $D=2^L$.
Use [signed logs](gap-logs.md) $a_i,c_j$ of the squared residues,
each accurate to $u$ and with zero for the star. Set $g=|x_i-y_j|$
on finite pairs and $g=1$ at the star. Compute
$$
 h=\lfloor\log_2 g\rfloor,\quad v=\lfloor8g/2^h\rfloor,\quad
 \sigma=\lfloor64\log_2(v/8)\rfloor,\qquad G=2^{h+\sigma/64}.
$$
Only three mantissa bits enter the table, giving
$G\le g<(9/8)2^{1/64}G$. Use
$$
 z=\lfloor32a_i\rfloor+\lfloor32c_j\rfloor-64h-\sigma-14,\quad
 w=\max(0,L+\lfloor z/32\rfloor),\quad W_{ij}=2^w .
$$
An inactive row contributes zero. Before clipping to at least one,
$W_{ij}/D\le(1+3u)(9/8)^2 2^{-13/32}|A_{ij}|^2
<(31/32)|A_{ij}|^2$. Raising the constant to the 32nd power certifies
the strict inequality. Clipping adds at most $K/D\le1/32$ to each
column's total. All active CDFs fit $L$ bits.

Compare the uniform $L$-bit coin to the right endpoints. Neighboring
differences select one half-open interval or a miss beyond the total.
Overflow sets its flag, leaves rank zero on clean input and disables
offset removal. For a hit the residual coin is uniform on $[0,2^w)$,
so Hadamards on its low $w$ bits erase it exactly. Implement rank and
flag writes by XOR, start subtraction modulo $D$, and low-bit controls
from the unchanged output rank and overflow. The same gates form a
unitary extension on dirty targets. Undo the actual gates in reverse.

Take
$$
 t=\left\lceil\frac{4\sqrt K}{3}-\frac12\right\rceil,\quad
 s=\sin\frac{\pi}{4t+2},\quad C=s\sqrt K\,2^{3/4},\qquad
 \Delta=\frac{3/2-a_i-c_j-L+w+2h+\sigma/32}{2}.
$$
Here $1/3<C<1$ by $s\ge1/(2t+1)$, $2t+1<(8/3)\sqrt K+2$ and
$(22/28)2^{3/4}<4/3$. The two log floors and the power floor lose
less than $2/32+1$. Including $14/32$ gives $\Delta>0$, while
$w<L$ and the residue bounds give $\Delta<3d+4$. The identity is
$$
 \sqrt{\frac{W_{ij}}{KD}}\, C\frac{G}{g}2^{-\Delta}
 = s\,\frac{2^{(a_i+c_j)/2}}{g}.
$$
The last three factors on the left are implemented as one joint
acceptance **amplitude**. Prepare independent uniform coins, XOR failure
of their joint tests into rejection, erase predicates before touching the
coins, then Hadamard all the coins again. Their zero-state overlap
equals the accepting fraction. Apply the sign for $i\le j$ on finite
pairs, always positive at the star.

Use $N=b+1+\operatorname{bitlength}(3d+4)$ binary digits of $\Delta$,
$B=\lceil N/4\rceil$ groups with high zero padding, and
$R_b=b+\operatorname{bitlength}(2B+8)$ bits on each of $B+2$ coins.
Set $M=2^{R_b}$. Test $G/g$ as in the [original correction](uniform-particle.md#2-a-product-of-comparisons).
For $C$ use the same squared sine routine at
$F=R_b+\operatorname{bitlength}(K)+8$ bits, multiplying by
$K\sqrt8$ with $\sqrt8$ rounded down by integer square root. The
absolute error on $C^2$ is at most $5K2^{-F}$. Taking the square root,
flooring and clipping to $M-1$ costs less than $2/M$ in probability.

For each group, a public 16-entry table contains the product of up to
four enabled binary factors. Compute the constituent words by the old
integer-root method at $R_b+5$ bits, multiply exactly and floor once
to $R_b$ bits. A zero group gives threshold $M$ exactly, requiring
$R_b+1$ comparison bits. The probability error per group is at most
$8/(32M)+1/M<2/M$. The joint error is at most $2(B+2)/M\le u$.

## 3. Precision and amplification

With exact row uniforms, write $B_0=L_0^\dagger R$ on active ranks.
The comparison contribution to $\|B_0-sA\|$ is at most $u$ by
$\sum W_{ij}/(KD)\le1$ and the Frobenius bound. For the logs use
$2^u-1\le u$ and $s\sqrt K\le1$. Thus $\delta=\|B_0-sA\|\le2u$.
Since $2t+1<(8/3)\sqrt K+2$, $b\ge r+6$ ensures $2u<s$.
The singular values lie below $3/4$. In each singular plane, the
signed reflection pair advances the angle by twice its initial value.
At the desired scale $(2t+1)\arcsin s=\pi/2$, yielding positive phase.
The [polar argument](uniform-particle.md#3-error-of-the-amplified-walk)
bounds clean distance including leakage by $4(2t+1)\delta$.

The public rank tree has at most $r$ kicks per launch. With the
[nearest-angle rule](open-cell-cost.md#5-wedge-price-and-precision)
each costs less than $u$ with the ideal shared gradient. Including
both wedges the coefficient multiplying $u$ is
$$
 K\big[(2t+1)(8+r)+3f\big].
$$
This fits the original precision schedule. For $K\ge3$ the ratio
$(2t+1)/(2t_{\rm old}+1)$ is below
$56/51+14/(17\sqrt K)<1.58$, while $(12+3r)/(8+r)\ge1.8$.
At $K=1,2$ the round counts agree. Global gradient error is still
charged once on preparation and reversal by the surrounding grid.
This last argument assumes that shared gradient, as in the comparison.

## 4. Resource accounting

The counter records forward AND and CNOT allowances for retained
Boolean tapes. Fresh intermediates permit using one exact clean AND
per nonlinear bit. In time order use $H,T,CX_b,T^\dagger,CX_a,T,
CX_b,T^\dagger,H,S^\dagger$ on a clean target for controls $a,b$.
The result is exactly $|ab\rangle$. Measuring it in the $X$ basis
gives a uniformly random outcome $m$ with phase $(-1)^{mab}$.
A conditional CZ on the restored controls cancels this phase.
Erasure proceeds in reverse dependency order, undoing any target XORs
first. Hence one AND including erasure uses four $T$ and at most four
two-qubit gates. The coherent alternative uses eight $T$ and six CNOTs.
This argument applies to superpositions with arbitrary references.
No signal register is measured.

* A $w$-bit sum, difference or comparison uses $w$ ANDs and at most
  $9w+1$ forward CNOTs by the [carry identity](adjacent-launch-cost.md#1-arithmetic-templates).
  A decoder with $w$ input bits takes $2^w-1$ ANDs and as many CNOTs.
  Reading $w$ quantum bits by rank adds $Kw$ private ANDs and $Kw$
  CNOTs for parity. Both tapes read $d+b+\operatorname{bitlength}(4d+4)$
  bits. Separate $L+\operatorname{bitlength}(L)$ reads fetch the start
  and power per launch.
* For the CDF scan obtain $i\le j$ by suffix XORs of the unary source.
  Complementing both coordinates under this predicate turns a single
  subtraction into the unsigned gap. Mask it to one at the star. Per
  row the leading-one scan uses $d$ ANDs, another $3d$ read the next
  three bits. The exponent and eight-entry code table use CNOTs after
  decoding. Clip with one AND per power bit. Use row validity as root
  of the power decoder. Prefix addition and coin comparisons use
  $L+1$ bits. Recompute the selected gap and code once per correction
  from the two cached words. The signed sum for $w$ uses two per-row
  additions after folding the constant into the source once.
* The grouped tests include the full $d$-by-$R_b$ product via partial
  rows and ripple addition. Shift the gap threshold by $h$ with a
  barrel shifter. Allow four additions for $\Delta$. Reserve ten
  $f$-bit comparisons and 32 Boolean operations for source validity,
  star and overflow logic, live masks, sign and private writes. Each
  zero reflection uses a chain starting with the live enable and
  testing $r+L+4+(B+2)R_b$ signal bits. One slot comparison and the
  output Fredkins are included. Charge one exact CCX, seven $T$ and
  eight CNOTs per Fredkin.
* In the uniform tree, prefixes below the boundary get a controlled
  Hadamard. At the boundary the split is empty on the right, balanced,
  or partial. Exactly $\operatorname{popcount}(K)-1$ levels are partial,
  one for each set bit of $K$ above its lowest set bit. Allow one
  controlled Hadamard per level and a kick at each partial split under
  disjoint controls. Also allow $2L$ controlled Hadamards per proposal.
  With $U=SHTHS^\dagger$, $UZU^\dagger=H$ exactly. Conjugating CZ thus
  costs two $T$ and one two-qubit gate, listed separately from CCX.
* Form the enabled public addend by CNOTs. For the gradient addition
  and the offset subtraction, propagate $c_{i+1}=c_i\oplus
  ((a_i\oplus c_i)\land(b_i\oplus c_i))$ into fresh bits omitting the
  high carry. Descend from the most significant bit, updating $b_i$
  by $a_i\oplus c_i$ and then erasing $c_i$ from the unchanged lower
  bits. This takes $w-1$ temporary ANDs and at most $12w$ CNOTs for
  width $w$ before AND decomposition. Use the inverse unitary for
  subtraction, implementing the inverse carry schedule with clean ANDs
  and the same cleanup rule. The usual Y-basis sign controls and
  complement fanout on the gradient addend and incoming carry are included.

For an upper allocation, reserve one wire per forward AND and CNOT,
all particle signals separately, and $16(N+d+R_b+f+1)$ more for word
padding, constants and carry work. Reuse tapes serially per slot. Fixed
constants can share control wires or be folded into the gates. The
[tests](../../../tests/test_qft_walk_tradeoff.py) check small star
overlaps and signed amplification, high-precision gap products, the tape
schedule on a toy superposition, carry restoration, measured phases,
controlled Hadamards and the archived clocks. They do not constitute
a gate-by-gate compilation of this walk.
