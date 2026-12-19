# Particle walks from dyadic weights and comparison coins

19 December 2026. The [finite counter and integer evaluator](../../../experiments/uniform_particle.py)
replace all computed probability rotations of the
[adjacent-box walk](adjacent-boxes.md). For $K=141,d=15$ at
$10^{-6}/(8\cdot298242)$ clean error per crossing the new proposal
takes $b=60$ bits. The standard estimate is **86,119,656 gates per
particle**. The previous estimate at its rounded $b=64$ and eight
slots per tick was 3,358,269,660.5 gates per particle. These prices
exclude mass formation, physical geometry, the two wedges and shared
phase-gradient preparation. The new count is a construction estimate.
The complete walk has yet to be emitted.

The idea is to sample the **column** of squared entries with a
power-of-two approximation. This gives a cheap proposal and leaves
the **row** launch uniform over the $K$ column ranks. A remaining
positive factor is a product of acceptance probabilities on independent
fair coins. Their joint success probability occurs as an amplitude
in the overlap of the two launches. There is no need for a rotation to
its square root. The price is $O(\sqrt K)$ amplification rounds, each
with $K$ row visits per particle, and substantial coin registers.
This option targets small finite capacities.

## 1. One interval per active row

Use the [strict interlacing interface](exterior-resources.md#1-interface-and-bounds)
with at most $K$ modes. The star is the last active column if present.
Write $g=|x_i-y_j|$ and $A_{ij}=\pm\alpha_i\beta_j/g$. At the star
use $g=1,\beta_j=1$ and positive sign. Supply read-only signed
[$\log_2$ squared residues](gap-logs.md)
$a_i,c_j$ with $b$ fractional bits and
$e=\operatorname{bitlength}(4d+4)$ integer bits including sign.
Each log has absolute error at most $u=2^{-b}$. Set $c_*=0$.
Use the public parameters
$$
 r=\lceil\log_2 K\rceil,\quad f=\operatorname{bitlength}(K),\quad
 b\ge\max(16,r+6),\quad L=r+5,\quad D=2^L.
$$

In the column launch select the source $j$ and scan all $K$ row slots.
For each active row put
$$
 h=\lfloor\log_2 g\rfloor,\qquad v=\lfloor 32g/2^h\rfloor,\qquad
 \sigma=\lfloor64\log_2(v/32)\rfloor,\qquad G=2^{h+\sigma/64}.
$$
Here $32\le v\le63$, so $\sigma$ comes from a public 32-entry table
using the bit length of $v^{64}$. In particular
$G\le g<(33/32)2^{1/64}G$. Compute the following integers
$$
 z=\lfloor32a_i\rfloor+\lfloor32c_j\rfloor-64h-\sigma-6,
 \qquad w=\max(0,L+\lfloor z/32\rfloor),\qquad W_{ij}=2^w .
$$
Inactive rows have weight zero. For each column the sum is **strictly**
less than $D$. Indeed before the maximum with one the normalized
weight is at most
$$
 2^{a_i+c_j}G^{-2}2^{-6/32}
 \le |A_{ij}|^2 (1+3u)(33/32)^2 2^{-5/32}
 < (31/32)|A_{ij}|^2 .
$$
The last comparison at $b=16$ follows by raising to the 32nd power.
The maximum adds at most $K/D\le1/32$ in total. Thus $w<L$ and all
prefixes and starts fit $L$ bits on active inputs.

Use the $L$ Hadamard coin bits as an integer $z_0$ uniform from zero
to $D-1$. Keep the prefix tape from the scan. Compare $z_0$ to every
right endpoint. Differences of successive predicates select the
unique row of the half-open interval or an overflow. XOR the row
rank and overflow bit into clean signal wires and reverse these
comparisons before changing the coin. Look up the selected start,
$w$ and row fields from the rank. On nonoverflow, subtract the
start in place. Each conditional coin state is now uniform on
$[0,2^w)$, so Hadamards on its low $w$ bits erase it exactly.
The signal amplitude is $\sqrt{W_{ij}/D}$. Overflow is a private
failure and may retain its coin. Rank and overflow remain unchanged
until all controlled operations and arithmetic reversals finish.

## 2. A product of comparisons

Let
$$
 t=\left\lceil\frac{17\sqrt K-7}{14}\right\rceil,\qquad
 s=\sin\frac{\pi}{4t+2},\qquad C=s\sqrt K\,2^{5/8}.
$$
Then $1/3<C<1$, since $2t+1<(17/7)\sqrt K+2$,
$s\ge 1/(2t+1)$ and $(22/28)2^{5/8}<17/14$. The remaining exponent is
$$
 \Delta=\frac{5/4-a_i-c_j-L+w+2h+\sigma/32}{2}.
$$
The two input floors lose less than $2/32$ and the outer floor less
than one, hence $w>L+a_i+c_j-2\log_2 G-5/4$. This gives $\Delta>0$.
Also $\Delta<3d+4$ by the squared-residue bounds. It is exact on
$b+1$ fractional bits. The required acceptance is
$$
 P=C(G/g)2^{-\Delta},\qquad
 \sqrt{\frac{W_{ij}}{KD}}\,P
   =s\,\frac{2^{(a_i+c_j)/2}}{g}.
$$

Prepare independent uniform comparison coins. A test of a threshold
$H$ on an $R$-bit coin has probability $H/2^R$. Use one test for
$C$, one for $G/g$, and one for every binary digit of $\Delta$.
A set digit of weight $2^j$ requests $2^{-2^j}$, an unset one
passes automatically. Form their conjunction and XOR rejection
onto its signal bit. Undo Boolean work and Hadamard the uniform
coins again. The amplitude on **all coins zero and rejection
clear** is the success fraction, since each successful string has
the same amplitude in the initial and final uniform states. Apply
the gap sign by a phase on the selected pair. It may also act on
private failure components.

Here are explicit constant-generation and rounding rules. Let
$N=b+1+\operatorname{bitlength}(3d+4)$ count exponent digits,
$R=b+\operatorname{bitlength}(2N+8)$ and $M=2^R$.

* For $G/g$ accept coins $z_1$ satisfying
  $gz_1<2^h\lfloor M2^{\sigma/64}\rfloor$. Compute each public
  word by six integer square roots. Since $2^h\le g$,
  numerator truncation and coin rounding together cost at most
  $2/M$ in probability.
* For an integer exponent digit $j\ge0$ use a direct right shift of
  $M$. For $j<0$ start with $1/2$ and take $-j$ square roots
  truncated to $R+4$ fractional bits. The square root is Lipschitz
  with constant $1/\sqrt2$ on $[1/2,1]$. The error before the
  last truncation is below $4/(16M)$. The final probability
  error fits $2/M$.
* Put $F=R+\operatorname{bitlength}(K)+8$. Compute $s^2$ by the
  [public rational sine routine](../../../experiments/exterior_compiler.py)
  with one descriptor and $F$ fractional bits. Compute $2^{5/4}$
  by two integer square roots to $F$ fractional bits. These
  factors each have error at most $2^{-F}$, so multiplying with
  $K$ gives error at most $5K2^{-F}$ in $C^2$. After the square
  root use the floor at $R$ fractional bits, clipped to $M-1$.
  Since $C>1/3$ the total probability error is at most $2/M$.

The product error is at most $2(N+2)/M\le u$. The shared coin
dimension in bits per particle is $Q=(N+2)R$, in addition to the
$L$ proposal bits, ranks and separate flags. The comparison coins
are part of the reflected signal. Counting only a small arithmetic
workspace and leaving these out of reflections would change the
walk.

## 3. Error of the amplified walk

Use the row launch that retains row $i$, prepares a uniform rank on
$[0,K)$ and leaves all coins and rejection clear. Both launches
keep invalid raw sources and mark them with separate private bits.
Preserve the source in each launch. Every cross block with invalid
labels is zero. A valid row launch may visit inactive column ranks,
which cannot match a valid column source. On empty geometry use
degree zero. All signal writes, signs, proposal Hadamards, rotations,
reflections and output swaps are enabled by the live particle bit.
The unconditional comparison Hadamards occur in cancelling pairs
when disabled. The arithmetic extends to unused inputs by fixed
widths and default outputs, with all Boolean tapes reversed from
unchanged controls. Reverse the entire circuit for an inverse
launch, including on nonzero signal inputs.

First take the public row uniform to be exact. Write $B$ for the
active launch overlap. The comparison errors have Frobenius norm
at most $u$ since $\sum_{ij} W_{ij}/(KD)\le1$. The two rounded
logs change $2^{(a_i+c_j)/2}$ by relative error at most $2u$.
The Frobenius contribution is at most $2us\sqrt K\le2u$. Thus
$\delta=\|B-sA\|\le3u<s$. This approach estimates the actual
overlap directly. The state distance between two different
threshold implementations need not be linear in their threshold
difference.

Write $B=U\Sigma V^\dagger$. Its singular values $\lambda$ are
within $\delta$ of $s$, and all are positive and below $3/4$.
The [two-reflection calculation](exterior-resources.md#4-coherent-one-particle-walk)
applies in each singular plane, starting at angle $\arcsin\lambda$.
After $t$ rounds and inverse row launch, distance from the clean
polar map $UV^\dagger$ is at most $2(2t+1)\delta$ including
leakage. This follows by bounding the angle change from
$(2t+1)\arcsin s=\pi/2$. The planes are orthogonal. Also
$\|sUV^\dagger-sA\|\le2\delta$ and $1/s\le2t+1$. Total clean
error is at most $12(2t+1)u$.

The actual public uniform uses the [public digit tree](open-cell-cost.md#5-wedge-price-and-precision)
with at most $r$ kicks, each of error at most $3u$ with the ideal
gradient. There are $2t+1$ row launches or inverses. For both
wedges reserve $3Kfu$. A sufficient total coefficient is
$$
 E=K[(2t+1)(12+3r)+3f],\qquad
 b=\max(16,r+6,\lceil\log_2(2E/\xi)\rceil).
$$
Thus the arithmetic cost in clean error is at most $\xi/2$.
Charge the shared phase gradient separately or allocate $\xi/2$
across $K(b+1)[(2t+1)r+2f]$ synthesis slots. These bounds allow
arbitrary reference systems and superposition of immutable geometry.

## 4. Price audit

The counter uses the [standard arithmetic templates](adjacent-launch-cost.md#1-arithmetic-templates).
In a forward Boolean tape let $c=15$ be the Toffoli price.
The phase-cancellation option takes $c=9$ **only** inside a compute,
read-only use and physical adjoint. In particular, a relative-phase
predicate may control a rank XOR, an offset subtraction, a
conditional Hadamard or a rejection XOR. The operation must leave
the predicate inputs fixed until its adjoint. Erase threshold
predicates before subtracting the offset. Erase the selected-row
tape before reversing the prefix construction. Undo every
comparison-coin predicate before applying the final Hadamards.
Thus all relative phases cancel on arbitrary basis inputs of
the signal. In-place subtraction, signal updates, reflections and
kickback arithmetic keep their exact prices.

For readability write $A(z)=(c+9)z+1$ for an adder or comparison,
$V(z)=(c+3)z$ for a multiplexer and $U(z)=(c+1)2^z$ for a
unary decoder. Each decoder splits a live branch into its AND with
the next bit and the parent XOR that AND. A root costs one $X$.
The following prices describe the implementation in the
[counter](../../../experiments/uniform_particle.py). Forward
tapes are doubled for their physical adjoints.

* For $j_0=\max(1,\lceil\log_2 d\rceil)$ and
  $l=\operatorname{bitlength}(L)$, fetch a $(d+b+e)$-bit source
  and an $(L+l+b+e+d+j_0+6+1)$-bit selected row by direct
  controlled XORs from the $K$ slots. Each fetch costs $U(r)$
  plus $cK$ times the word width. At the star the source mass log
  slot is zero. The log table returns zero on its inactive suffix.
  Append a public zero at the last possible star rank. The priced
  star interface assumes this padding convention.
  Keep separate star detection and mask the gap to
  one. Mask the sign to positive as well.
* Per row form both differences and select the gap with
  $2A(d)+2V(d)$. Scan for the top set bit using a suffix OR and
  a neighboring difference, then XOR its public exponent and
  conditionally copy the next five bits. Allow
  $d(c+8+j_0+5c)$ gates, then $U(5)+32\cdot6$ to obtain
  $\sigma$. Shift both logs by wiring. Fold the offset $32L-6$
  into the source once. Two additions per row suffice at
  $6+\operatorname{bitlength}(L+8d+12)$ bits, since
  $64h+\sigma$ is a concatenation. Clip negatives by masking
  the low $l$ bits of the integer result to zero. Decode the
  power with $U(l)$, mask inactive weights, and accumulate on
  $L+1$ bits. There is one comparison on $f$ bits for each
  live test.
* The CDF writes require one comparison per right endpoint,
  one XOR of neighbor predicates, a live AND and at most $r$
  CNOTs. Use a final private overflow write. The selected
  start is masked and subtracted by the inverse
  [modular adder](direct-clifford-cost.md#one-shared-phase-gradient)
  at $34L$ gates. Conditional Hadamards cost at most 13 each by
  conjugating controlled $Z$ with $R_y(\pi/4)$ and its adjoint.
  The low-bit mask uses a comparison and an AND per bit.
* Use four additions at $N+2$ bits for $\Delta$. Select the
  public $\sigma$ word with $U(6)+64(R+1)$ gates and shift it
  by $h$ with $j_0$ multiplexers on $R+d+1$ bits. The variable
  coin product uses $d$ partial rows at $cR+A(R)$ each. One
  comparison tests it. Each of the $N+1$ remaining coins uses
  a public threshold and a comparison, with an OR to skip unset
  digits. Accumulate the conjunction on fresh bits. Use $2Q$
  Hadamards overall.
* For source validity, star detection, sign, overflow and
  controls, allow ten $f$-bit comparisons and 32 Boolean operations
  in each direction, plus 160 gates for exact signal writes. The
  public uniform fits two prefix comparisons, word XORs,
  controls and their reversal per level plus a kickback. Finally
  apply $2t$ signed zero reflections on $r+L+4+Q$ bits with
  the [previous linear charge](adjacent-launch-cost.md#4-signal-controls-and-erasure),
  a conditional rank swap and a live test.

At the displayed parameters the prices for one particle are

| Component | Standard gates |
| --- | ---: |
| Public rotations | 944,240 |
| Proposal | 45,908,160 |
| Rank reads | 24,027,776 |
| Comparison correction | 10,599,674 |
| Controls | 412,612 |
| Reflections and output | 4,227,194 |
| Total | 86,119,656 |

With the phase-cancellation convention the total is 59,985,552.
The [tests](../../../tests/test_uniform_particle.py) check the
integer envelopes, offset erasure, singular-plane result on 255
small inputs, a complete 141-mode staircase using the signed log
table, and selected overlaps against exact rational gap products
through $b=80$. They check the word model and cost identities.
They do not constitute literal gate verification of the full walk.
