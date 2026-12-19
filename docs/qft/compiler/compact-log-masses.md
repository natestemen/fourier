# Compact reversible convolution for residue tables

18 December 2026. The [compact implementation](../../../experiments/compact_log_masses.py)
changes the reversible schedule of the [core and tail calculation](fast-log-masses.md).
It retains one displaced bit per butterfly, two arrays of coefficients,
routing information and a single row of product scratch. The input
promises, accuracy, normalized exponent and two moment fields are
unchanged. This is a choice for one table, with additional workspace
needed by its callers.

At $n=1{,}250{,}000$, $K=1581$, $d=22$ and $b=80$ the standard
gate minimum within this compact family is at $R=16{,}384$. The
calculated fresh space falls from 10,510,940,962 bits for the
full-history convolution to **172,809,119 bits**. Computing and
erasing this table costs at most **552,933,368,582 Clifford+$T$
gates**, versus 293,243,697,538 with full histories. For comparison,
a [normalized all-pairs table](normalized-masses.md) in this example
uses 47,741,666,429 fresh bits and 1,646,399,760,656 gates.

## 1. Signed twiddles and one-bit butterfly history

All operations in a width-$w$ word are modulo $2^w$. For two input
words $a,b$ first add $b$ into $a$, in place. Call the result $u$.
Supply one fresh bit at the low end of $b$ and remove the top bit.
The new word has value $2b\bmod 2^w$. Keep the removed bit on its
original wire. Complement every bit of the new word and add $u$ with
a carry-in of one, obtaining
$$
 \widetilde{2b}+u+1 = u-2b = a-b \pmod {2^w}.
$$
Here the tilde denotes bitwise complement. Reset the carry-in, which
the adder preserves. The other output is $u=a+b$. The map to just
the two output words has a two-element kernel. Keeping the displaced
bit permits a physical inverse, even though division by two is not
available in this ring.

The [modular adder](direct-clifford-cost.md#one-shared-phase-gradient)
uses $A(w)=(0,4w,2w)$ gates in $(X,\mathrm{CNOT},\mathrm{CCX})$
order. Its input carry is restored, so a single carry bit suffices
for every addition. A butterfly uses $2A(w)+(w+2,0,0)$ gates.
At each transform stage, multiplying by a public power of $Y$
modulo $Y^l+1$ permutes the word positions and supplies a known
sign at each one. For a negative sign interchange the two output
wire views. This exchanges $a+b$ and $a-b$ without a gate.

Use these butterflies for the forward charge transform at the
[exact charge width](fast-log-masses.md#2-a-single-integer-convolution)
$C$ and the inverse at the modular width $W$. The signed charges
fit at all forward stages. Multiplication by the fixed kernel and
the unnormalized inverse are exact modulo $2^W$. The scaling bits
are discarded only by wiring the higher bits to the answer.
Folding $Y$ times the high half into the low half takes one adder
per low coefficient. For the wrapped entry use the inverse adder.
Retain the high half, which is part of the allocated coefficient
array. The fold itself loses no additional bits.

## 2. Recursive layout and constant products

At a level with $U$ coefficients across all calls, the local
polynomial length is $ml$ with splits as in the
[integer convolution](fast-log-masses.md#2-a-single-integer-convolution).
Padding each call to $2m$ rows of length $l$ uses $U$ additional
charge words. Allocate the first charge words directly as the
destination of the signed routing step. The number of butterflies
in **each** direction is $U\log_2(2m)$. The next level has $2U$
coefficients. Let $V$ be the final number of leaf coefficients,
$l_0\le4$ their local polynomial length and $J$ the sum of those
butterfly counts in one direction.

The leaves see one signed charge stream and one known kernel.
For each leaf output allocate a fresh $W$-bit accumulator. Each
of its $l_0$ input charges is split into windows of at most four
bits. Only the highest window is signed. The public multiplier for
an input window includes its shift, the kernel coefficient and the
wrap sign of the negacyclic product. For a $z$-bit window generate
its $2^z$ unary flags, select the corresponding modular constant,
add it in place, then reverse the selection and decoder. The
window remains unchanged. Thus one $W$-bit selection register
and 16 unary wires suffice for all leaf computations. The charge
per output, per input and per window is bounded by
$$
  2\left[(1,2^z-1,2^z-1)+(W,W2^{z-1},0)\right]+A(W).
$$
Each selected bit can use a complemented truth table if strictly
more than half the entries are one. This accounts for the optional
$X$ and at most $2^{z-1}$ CNOTs per bit.

On the way back up the tree the inverse transforms reuse the leaf
accumulators. A parent takes the low halves of its child products
as inputs. Displaced bits and unused high halves survive through
the table's read-only use. Counting the initial charges as part
of the transform, the allocated wires total
$$
  V(C+W)+2J+1+W+16.
$$
This counts every padded charge slot and every leaf accumulator.
Only the displaced bits need additional storage as a wire changes
its role. The routing ceiling conservatively keeps its own charge
allowances as well.

## 3. Reuse scratch across rows and scans

Keep $N$ original finite slots and $T$ compacted tail slots. Let
$u=b+4d+1$ be the mass width and $w=u+\operatorname{bitlength}(K)$
the first prefix width. The second prefix uses $w+d$ bits. For
each original slot form its fractional exponential and product
over the $T$ tails, then its quotient. Copy the mass to a fresh
word, and immediately undo this row. For each packed tail compute
the full product over $N$ slots, copy the mass and undo. Use the
stored tail-sort switches to bring the latter answers back, then
select the correct mass per slot. The copies remain available
during all subsequent prefix calculations.

For each list, use the preceding copied prefix pair and one mass
to compute the next pair, copy it out and reverse the local work.
The only persistent output copies required are
$$
  M=(N+T)u+N(2w+d)
$$
bits, plus two initial zero prefix pairs. After the last use of
the table, run the physical adjoint. This includes recomputation
of the row results and prefixes in reverse order. If $E,P,Q$
are the full-history **two-direction** charges for exponentials,
gap products and final quotient-plus-prefix work, if $B$ is its
two-direction routing charge, and $F$ is the **one-direction**
compact convolution price, the final cost is
$$
 2F+B+2(E+P+Q)+(0,2M,0).
$$
The explicit wire formulas in the calculator use the same fresh
widths as the [normalized templates](normalized-masses.md#literal-circuits-and-space).
For the exponential, one gap update, a quotient including its
initial mantissas, and a prefix update, write these widths as
$e_0,p_0,q_0,w_0$. Reuse the maximum of
$e_0+Tp_0+q_0$, $Np_0+q_0$ and $w_0$.
All argument words survive each transfer. On the outer table
the [phase-cancelled CCX](direct-clifford-cost.md#one-shared-phase-gradient)
is valid because the controlled intervening use preserves the table
and the full retained work, and cleanup uses the literal adjoint.
In this mode the same example costs at most 376,782,411,674 gates.

## 4. Accounting check

At the displayed $n,K,d,b$, $N=3161$, $T=154$, $C=16$, $W=124$,
$V=524288$, $J=2031616$ and $l_0=4$. The wire ceiling is summed
conservatively even where operations could reuse other registers.

| Component | Gates with exact CCX, both directions | Fresh wires |
| --- | ---: | ---: |
| Compact convolution | 159,401,377,792 | 77,463,693 |
| Routing, packing and selection | 3,457,925,744 | 77,873,176 |
| Streamed row and prefix arithmetic | 390,070,529,572 | 15,703,749 |
| Persistent copies and zero starting prefixes | 3,535,474 | 1,768,501 |

The [gate tests](../../../tests/test_compact_log_masses.py) exhaust
both twiddle signs through five bits. The complete convolution
emitter is checked on lengths 4 through 64 against independent
schoolbook products modulo powers of two, including the scale,
negative constants, exact CCX count, $X$ and CNOT ceilings, allocated
wire count and restoration of every input and scratch wire.
The [large word test](../../../tests/test_fast_log_masses.py)
checks the mathematical transform and all final residues at the full
sample width. Row reuse, routing and the full-scale circuit price
remain analytical.

~~~sh
python -m pytest -q tests/test_compact_log_masses.py tests/test_fast_log_masses.py
~~~
