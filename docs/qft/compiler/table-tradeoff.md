# Updating signed residues and streaming star logs

At $n=10,000$ the [new estimator](../../../experiments/qft_table_tradeoff.py)
charges **$3.77\times10^{11}$ Toffoli-class gates for signed tables and
state preparation combined**. The [previous layout](../../../data/qft_comparison/published.csv)
charged $1.73\times10^{13}$ for the signed tables alone. Most of the
saving comes from keeping an integer log sum for each endpoint as the strip
shortens. A one-round amplitude amplification circuit removes the binary
tree of computed rotations.

These are analytical estimates on the all-to-all logical gate model.
The arithmetic has an integer reference and the control costs use the
construction allowances below. No complete trace is claimed. The old
layouts, operator-error allocation $10^{-3}$ and all non-table components
are fixed. The modified partial total now includes signed rank preparation.
The sign of a vertical strip, recording and recovering the box, changing
the working list, global boundaries, routing and other costs outside the
[original subtotal](../../../data/qft_comparison/README.md) remain outside
this comparison. The space columns include fresh table registers, the
signed sampler and their work. They exclude the user of the star table
and other parts of the transform.

| $n$ | Old table wires | Stream wires | Retain wires | Stream signed incl. preparation | Stream star | Retain star | Stream partial / RRZ | Retain partial / RRZ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 383,670 | 41,715 | 166,394 | 7.48e7 | 4.44e8 | 2.49e8 | 14.168 | 12.482 |
| 1,000 | 3,813,734 | 111,443 | 3,102,448 | 4.77e9 | 8.32e10 | 4.33e10 | 6.025 | 5.241 |
| 10,000 | 43,277,954 | 346,941 | 47,073,927 | 3.77e11 | 2.00e13 | 1.01e13 | 2.276 | 1.914 |
| 100,000 | 599,184,666 | 1,131,444 | 731,134,305 | 3.52e13 | 6.21e15 | 3.11e15 | 1.328 | 1.097 |
| 1,000,000 | 11,007,455,594 | 3,932,098 | 11,581,784,749 | 4.03e15 | 2.74e18 | 1.37e18 | 1.380 | 1.166 |

Both schedules also report $T$ and two-qubit gates for the replacement
components. At 10,000 the streamed calculation budgets $8.26\times10^{13}$
$T$ and $8.48\times10^{14}$ two-qubit gates. Large public constant tables
trade expensive coherent arithmetic for many CNOTs. Run from the root.

~~~sh
uv run python -m experiments.qft_table_tradeoff
uv run python -m pytest -q tests/test_qft_table_tradeoff.py
~~~

## 1. Keep vanished intervals in the working list

Use the [signed last-box rule](../induction/local-circuits.md#elementary-signed-run-conversion).
After transposition if necessary, the initial intervals have left endpoint
$y_i+1$ and right endpoint $x_i$, in increasing order. Reserve
$k=\min(h,K)$ slots on a run of public length $h$. The initial live
flags stay available throughout the run. Ignore original padding.
A deletion decrements one $x_i$. When $x_i=y_i$ keep the pair and
give it zero sampling weight. This avoids reordering any surviving slot.

Fix **one** integer function $F(g)$ for the entire run, the
[public binary log](fast-log-masses.md#3-precision-and-public-constants)
at $f$ fractional bits, extended by $F(0)=0$. Store the integers
$$
 Z_i=\sum_j F(|x_i-y_j|)-\sum_j F(|x_i-x_j|)\pmod{2^{f+e}},
 \qquad e=\operatorname{bitlength}(4d+4).
$$
Each vanished pair cancels in every surviving row. Even the log for a
vanished row remains in the arithmetic. At exhaustion **all** $Z_i$
are exactly zero, including any rounding and modular wraparound.

Suppose the selected old endpoint is $a=x_i$. For every $j\ne i$ subtract
$D(x_j)$ from both $Z_j$ and $Z_i$. For every $j$ add $D(y_j)$ to $Z_i$.
Here
$$
 D(s)=F(|a-1-s|)-F(|a-s|).
$$
This is the change in the defining sum, including the self term which
stays zero. For $a>s$ read $F(q-1)-F(q)$ at $q=a-s$. Otherwise read the
negative of this same table at $q=s+1-a$. No ratio gets rounded and
there is no accumulation of approximation error over deletions. The
initial sum and difference table both use the full $F$, independent of
the odd-only option in section 3.

A coherent rank decoder selects $a$ and swaps the chosen log out to a
temporary register. Scan both endpoint arrays with the rank and original
flags fixed. Disable the self update on the $x$ scan, enable the own $y$
term and include all originally occupied rows. Swap the chosen log back
and erase the address tape **before** changing $x_i$. Use the unchanged
[boundary procedure](shared-table-cost.md#3-two-boundary-conversions-per-region)
for the box, phase, and predecessor. The original row identifies the
fixed slot. On ideal completion erase the exhausted endpoint copies
against the retained left endpoints, then clear the original description
from the output word. In reverse the old list and rank are recovered
before subtracting each update. Only $O(k)$ public table reads per
deletion follow the $O(k^2)$ initialization.

For short runs also price rebuilding from scratch at the
[shrinking public capacities](packed-table-cost.md#4-error-and-reproduction).
Here only $x$ logs are requested. Omit $y,y$ pairs and use each mixed
gap once. Select the cheaper method for a whole run using public $h$,
with both directions at both boundaries in the histogram. A single
possible endpoint needs no rank preparation.

## 2. Signed rank preparation with one amplification round

At descending public slot $m$ enable the launch only if $m$ boxes
remain. Let $p_i$ be the exact squared residue divided by $m$. Put
$B=b+5$, $\eta=2^{-B}$, and $f=B+\lceil\log_2(2k)\rceil+3$.
On live rows read $z_i$ by subtracting public $F(m)$ from $Z_i$,
adding a half output unit and dropping $f-B$ bits. In a fresh rebuild
put this public offset directly into the initial sum. The $2k$ terms
including $F(m)$ contribute at most $\eta/4$ absolute log error,
and rounding adds at most $\eta/2$. To check the signed width, the
factors to the left of $x_i$ in the residue product are at least one.
Those to the right telescope from below by replacing $y_j$ for $j>i+1$
with $x_{j-1}$ and using $y_{i+1}-x_i\ge1$. Thus the residue is at
least $2^{-d}$, and $2^{-2d}\le p_i\le1$. The high bits decode
$|z_i-\log_2 p_i|\le\eta$ even after intermediate modular wraps.

Use the [comparison coin launch](uniform-particle.md) with a different
proposal and correction. Set
$$
 L=\lceil\log_2 k\rceil+3,\qquad
 w_i=\max(0,L+\lfloor z_i-1/2\rfloor),\qquad
 W_i=2^{w_i},\qquad \Delta_i=(2+w_i-L-z_i)/2 .
$$
Dead rows have $W_i=0$. The total width divided by $2^L$ is bounded
by $2^{\eta-1/2}+1/8<1$, and each live $\Delta_i>1/4$.
Map $L$ fair bits to half-open intervals using a prefix scan. Record
the rank or overflow, subtract the selected start and erase the low
$w_i$ uniform bits with controlled Hadamards. Overflow has its own
failure flag. Independent fair coins implement an acceptance amplitude
$2^{-\Delta_i}$ via comparisons and a final Hadamard on each coin.
The resulting good amplitude would be
$$
 \sqrt{W_i/2^L}\,2^{-\Delta_i}=2^{z_i/2}/2.
$$
Good means all coins zero with overflow and rejection clear.

There are $N=B+1+\operatorname{bitlength}(3d+4)$ exponent digits.
For each digit of weight $2^j$ compare an independent
$R=B+\operatorname{bitlength}(2N)$ bit coin against the
[public power word](../../../experiments/uniform_particle.py) for
$2^{-2^j}$, passing unconditionally for an unset digit.
The product error is at most $2N2^{-R}\le\eta$. Since the proposal
widths sum to less than $2^L$, this also bounds its Euclidean contribution.
The log error adds at most $\eta$, so the good vector $g$ obeys
$\|g-v/2\|\le2\eta$ for the desired unit vector $v_i=\sqrt{p_i}$.

Let $A$ be this launch, $P$ the good projection. Apply
$A(2|0\rangle\langle0|-I)A^\dagger(I-2P)A$ to zero. With $r=\|g\|^2$
the good output is $(3-4r)g$ and the bad part gets multiplier $1-4r$.
The distance to the clean target is bounded by
$$
 2\|g-v/2\|+|1-4r|\le4\eta+8\eta(1+2\eta)<2^{-b}.
$$
This fits inside the previous $4\cdot2^{-b}$ signed allowance with no
computed angles. Include the sign of the zero reflection on the
enabled branch. Disable the rank writes, overflow, rejection, proposal
Hadamards and reflections when idle. The fair comparison Hadamards
cancel in pairs. Uncompute the threshold tape before the offset changes
and the rejection predicates before the final coin Hadamards. The
launch and its inverse are exact reversible circuits on the entire
signal space. The local error is a direct sum over unchanged strips,
and telescoping on ideal cuts gives the same bound on inverse uses.

## 3. Public reads, arithmetic and measurement

Use [sign alignment and the joint gap bound](gap-logs.md) for star
tables and the [separate rank bounds](stream-masses.md) for signed
rebuilds. The published star precision is unchanged. A direct read
of bound $U$ and width $w$ uses the grouped Gray walks with group
length at most six. Try all high splits. With $h$ high bits and
$m=2^{\operatorname{bitlength}(U)-h}$ low indicators, decode with
$m+2^h-2$ ANDs. If $h>0$ select each output by one fresh AND and
one XOR for every bit of the $\lceil(U+1)/m\rceil$ rows. Undo all
XORs and Gray walks before erasing their controls. Count both CNOT
directions. Missing addresses and masked differences return zero.

For independent pair sums also try writing $g=2^s(2j+1)$ and reading
only the odd table at $j\le\lfloor(U-1)/2\rfloor$. Scan prefix ORs on
$a$ gap bits, XOR their successive differences to obtain the first
one, copy its binary position and right shift by this amount. Drop
the odd low bit. Add or subtract $s$ on the high $e$ bits. A zero
input leaves $s=j=0$ and $\log_2 1=0$. This needs at most
$a+a\,\operatorname{bitlength}(a)+e$ extra ANDs and preserves the
two-unit logarithm error. In fact this implementation is bit-exact.
Scaling a gap by a power of two scales both arguments to the
integer series for its fractional log by that same power. The numerator
and denominator in every floored ratio then have the same common factor.
Only the extracted integer exponent changes. Choose by AND count,
breaking ties by CNOTs.

For a fresh AND with controls $a,b$ and zero target use, in time order,
$$
 H,\ T,\ \mathrm{CX}_b,\ T^\dagger,\ \mathrm{CX}_a,\
 T,\ \mathrm{CX}_b,\ T^\dagger,\ H,\ S^\dagger .
$$
The target becomes $ab$ with phase one. When the two controls are
restored, measure the target in the $X$ basis and apply CZ to the
controls on outcome one. Both corrected branches induce
$I/\sqrt2$ on the data, even with arbitrary references. Each temporary
AND costs four $T$, three CNOTs and at most one CZ. Ordinary CCX uses
seven $T$ and six CNOTs. A controlled Hadamard uses two $T$ and a CZ
by conjugating with $R_y(\pm\pi/4)$. Like RRZ, only CCX and temporary
ANDs enter the Toffoli-class column here, with Fredkins decomposed
into one CCX and two CNOTs. Measurement and classical feedforward
latency are outside the model.

* **Retain** keeps every pair tape and out-of-place addition through
  read-only use. The carry AND targets in the
  [fresh arithmetic](../../../experiments/normalized_masses.py) start
  at zero. Undo subsequent XORs before measured erasure. Keep ordinary
  CCX on the alignment switches.
* **Stream** reuses one pair's work and a carry bank. For an in-place
  addition compute $c' = c\oplus((x\oplus c)(y\oplus c))$ in a fresh
  carry with five CNOTs and one AND per bit. Restore $x,y$ immediately.
  Descend, undoing those five CNOTs around measured carry erasure,
  then XOR $x,c$ into $y$. A sign-controlled subtraction complements
  the addend conditionally with a matching initial carry. The whole
  table inverse recomputes each pair and subtracts. On the incremental
  path the terminal cancellation replaces this second pass.

## 4. Control charges and scope

The incremental scans use two $d$-bit subtractions for $a-s$ and
$1-(a-s)$, a select, mask and four predicate bits per site. The carry
of the first subtraction determines the sign for unequal endpoints.
Equal live endpoints are excluded from that scan by the self mask.
Use the full $2n+1$ bound and complement the word twice for signed
addition. Each $x$ site updates two sums, each $y$ site one. Per slot
allow two rank comparisons, a liveness comparison, a word addition
and ten scalar gates per record in each direction. Gather and restore
the endpoint by masked XORs and route the selected log by Fredkins.
All widths and scans are public. Out-of-promise inputs use modular
arithmetic and padded constant arrays, with interrupted Boolean tapes
reversed from unchanged controls. No arithmetic promise is required
for reversibility.

For the sampler let $t=\operatorname{bitlength}(L)$,
$r=\operatorname{bitlength}(k)$, $u=B+e$, $H=N+L+4$.
The forward bit charges in the estimator use at most one CCX, twelve
CNOTs and six fresh bits per unit, enough for a fresh ripple,
conditional XOR, mask or unary split.

* Each row has $r+1$ units for live control, $H$ for the signed
  addition of $L-1/2$, $t$ for clipping, $2^t$ for decoding and $L$
  for masking. Prefixes and comparisons take $2(L+1)+1$. The rank
  match, enable and copies of the log, power and start take
  $r+2+u+t+L$. Add explicit XORs for rank and overflow.
* Allow $L(t+2)$ for the offset bit controls and $2H+N(R+2)+16$
  for $\Delta$, comparisons, digit skipping and conjunction.
  Double the tapes for reversal and charge the in-place offset
  subtraction separately at $2L$ CCX and $12L$ CNOTs. Each launch
  has at most $2L$ controlled Hadamards. The two reflections use
  conjunctions and their reversals over all $NR+r+L+2$ signal bits
  and an enable. Charge all three launches.
* Reserve a separate pool for the signal and incremental sums that
  can have leakage. Across sequential calls add the maximum of this
  pool to the maximum exact scratch. In particular a measured AND
  always starts on a clean target. Temporary measurements therefore
  implement exact logical operations even when the input rank,
  running sums or coins are off the ideal path. The sampler scratch
  is uncomputed before any field on which it depends is changed.

The [tests](../../../tests/test_qft_table_tradeoff.py) check the AND
branches, log rounding, exact integer invariants through exhaustion,
amplification including leakage, the two schedules and a fixed-layout
reprice. Resource allowances for large control circuits still need an
independent audit and trace-level verification.
