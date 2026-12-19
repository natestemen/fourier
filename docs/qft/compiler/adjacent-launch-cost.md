# Pricing the reversible part of the adjacent-box launch

[The counter](../../../experiments/adjacent_launch_cost.py) gives a
constructive Clifford+$T$ upper bound for the Boolean work and reads
in the [adjacent-box walks](adjacent-boxes.md). It counts $X$, CNOT
and $Z$ at one gate each, and an exact CCX at 15 gates, including
seven $T$ or $T^\dagger$. Wire relabeling and fresh zero wires are free.

An instance takes two sorted coordinate lists, their finite lengths, a
star bit, the two padded prefix fields per list, and a count of live
particles. A prefix after the last live site repeats the terminal sum.
The surrounding circuit supplies these inputs. The counter excludes
initial mass and prefix formation, the CORDIC and controlled rotations,
the phase gradient, and the wedge circuits. Those costs must be added
before comparing QFTs. All reads below include their literal adjoints.
There is no assumption of unit-cost quantum memory.

Write $p$ for the padded number of particles, $K$ for the mode capacity,
$d$ for the coordinate width and $b$ for the angle precision. Use the
[launch schedule](adjacent-boxes.md#4-a-common-precision-budget) and
its $t,r,g,f,B,P,W$ with $B=b+2d$, $P=B+2d+f+1$ and $W=P+d+7$.
Each cell has $2t+1$ launches or inverses of **each** side. Inverses
cost the same as forward launches. Price $g$ public controlled angle
applications and $r$ computed probability rotations per particle per
launch, plus one computed flag rotation on the column side only.
The two inputs to each computed rotation have width $2b+6$.

## 1. Arithmetic templates

The following bounds are for forward evaluation retaining history.
The counter doubles them for erasure after the controlled use. Inputs
are immutable. Arithmetic outputs, including carries and intermediate
shifts, use fresh wires. A public constant can be formed for at most
one $X$ per bit. Use separate zero wires for padding.

* $A(w)=24w+1$ computes a sum or difference, including final carry
  or borrow. With incoming carry $c$ and input bits $a,y$, let $z=y$
  for addition and $z=1-y$ for subtraction. Form $a\oplus c,z\oplus c$
  in at most five gates. Their AND XOR $c$ is the outgoing carry,
  costing at most 16 gates. The sum bit takes at most three more gates
  from $a\oplus c$ and $y$, including an optional complement. A
  comparison takes just the borrow of a subtraction.
* $V(w)=18w$ selects one of two words. Copy the second word and
  XOR in the first XOR second under the select bit. The difference
  is formed on fresh wires, so the two CCX controls are distinct.
* $M(a,b)=b(15a+A(a))$ multiplies two distinct words. For multiplier
  bit $i$, AND it with each of the $a$ multiplicand bits. Add the row
  to a running $a$-bit accumulator. Emit the low sum bit as product
  bit $i$ and use the other $a$ bits, including the carry, as the next
  accumulator. This is long multiplication with the already emitted
  bits removed. Copy one operand before a square.
* To shorten two $h$-bit arguments to $c$ bits let $e=(h-c)_+$,
  $s=\lceil\log_2(e+1)\rceil$. From the most significant of the
  top $e$ denominator bits downward form the first-one flag as
  `bit AND NOT seen`, updating `seen` by XOR. XOR each flag into its
  public shift amount's one bits. Two $s$-stage barrel shifters give
  an upper bound $e(20+s)+2sV(h)$. If $e=0$ use zero padding.
  This implements the common truncation even at a zero denominator.

## 2. Reads, including a strict predecessor

The dense read in [shared_lookup_cost.py](../../../experiments/shared_lookup_cost.py)
chooses the cheaper of a unary decoder and an odd-even merge of sorted
queries with fixed source keys. In addition to the read and inverse,
charge $2av$ CNOTs for a private copy of $a$ rows of $v$ bits. This
allows a sort to move every record through the entire controlled use
while other reads still see the original table. Every launch reads the
source coordinate from $2^r$ rows. Only a column launch also needs the
final target coordinate. Rank level $j$, starting at zero, reads
$2P+d$ bits from $2^j$ rows indexed by the already generated prefix.
For prefix $i$ the split rank is $(2i+1)2^{r-j-1}$. Pivots beyond $K$
take the terminal prefix. Raw rank addresses always fit these tables.

The partner window needs the rank and both prefixes at three endpoints.
The column launch also needs the same three endpoints on the source
list. Thus one pair of launches incurs three calls to
`boundary_cost(K,d,P,3*p)`. Each call uses $w=f+2P+d$ payload bits.
The stop can equal $2^d$, so it has $d+1$ bits. Compute the live flags
for all $K$ rows using their public indexes and the finite length.
The two possible circuits are as follows.

1. For each query form $c_i=[i\text{ live}][x_i<\mathrm{stop}]$.
   These bits are a prefix of ones. With $c_K=0$, the XOR of
   $c_i,c_{i+1}$ selects the unique last smaller coordinate when it
   exists. XOR its one-based rank and two inclusive prefixes into an
   initially zero word. No smaller coordinate gives zero in all fields.
2. Pad both lists to powers of two. Sort the requests by a bitonic
   network, then odd-even merge them with the table. Compare
   `(inactive, coordinate, is_table)` lexicographically, with queries
   **before** table rows on a tie. Use zero key coordinates in the
   table's inactive suffix. Each query payload starts at zero. In
   increasing merged order, XOR the preceding payload into the current
   one only if the latter is a query. Thus duplicates propagate the
   same answer and equality to a table coordinate excludes that row.
   Inactive records cannot affect active answers. Route payloads back
   through both networks using their retained decisions. The initial
   query sort can omit forward payload swaps since those words were
   all zero.

The merge price charges each comparator on $l$ bits at
$2l+5(l-1)+15l$ gates using complemented inputs and restored XORs in
the carry computation. Each controlled swap takes 17 gates per bit.
The bitonic sort on $q$ requests costs $q\log_2 q(1+\log_2 q)/4$
comparators. For power-of-two lengths $a\le c$, the odd-even merge
takes $c+(a+c)\log_2(a)/2-(a-1)$ comparators by splitting both
lists into odd and even subsequences until the smaller length is one.
Each propagation costs at most $2+15w$ gates. The counter includes
key preparation, padding and the inverse, then takes the cheaper of
the two public templates.

## 3. Weighted sums and flag

For an interval in a single half-box use prefix differences
$\Delta S,\Delta U$ and face $F$. Compute
$$
 D=\sigma(2\Delta U+\Delta S-2F\Delta S),
 \qquad H=R\Delta S.
$$
There is one $M(P,d+1)$, a shift by the descriptor's level using
$\lceil\log_2 d\rceil$ stages, and three additions or subtractions
plus a select for the signed distance. Evaluate both $100H-64D$
and $57H-21D$ and select the applicable half. The two formulas need
three and six additions or subtractions using binary shifts. Compute
modulo $2^W$ after the prefix differences. The true nonnegative
weighted value fits $W$ bits, so wraparound on intermediate words is
harmless. The two complete halves give a full window total.

One new pivot needs **one** half evaluation. Compare the split rank to
the low, middle and high ranks. Select the low or middle prefix as
anchor, evaluate the partial half, and conditionally add the complete
first half. Clip to zero or the full window outside its endpoints.
This allows arbitrary temporary values on out-of-window pivots. For
a star source choose the unweighted first prefix instead, including
for the full total. Subtract the retained lower cumulative endpoint
from the pivot and upper endpoint. Shorten the two arguments, apply
the rotation, then select both new endpoints using the written bit.
A zero parent gives two zeros and the identity rotation. Misses and
the deterministic star destination disable all rank rotations.

On the column side form $Q_x,Q_y$ on $d+7$ bits using the same two
affine formulas with $H=R$ and $D=|2x+1-2F|$ or its $y$ counterpart.
A comparison with $R$ supplies both the piece and the assigned-pair
test, since the pieces agree at equality. Copy the absolute gap for
its square. Form $G W_X W_Y$ and
$2^{b+4+2B}Q_xQ_y(x-y)^2$ with two products each besides the
square. The power-of-two factor is wiring. On the star choose
$G,2^{b+4}$ instead. Shorten both from $b+4+2W+1$ bits. A valid
but unassigned pair writes rejection by XOR with the flag rotation
disabled. A negative assigned gap phases only the accepted component.

## 4. Signal, controls and erasure

For each of the $g$ descriptor levels, complete prefixes use the
balanced public angle and at most one prefix uses a different
boundary angle. Two comparisons to public thresholds, at most
$2(b+1)$ CNOTs to form the word and 32 gates for the controls
suffice per level. The controlled rotation itself is priced separately.

Decode the level into a one-hot $R$ using at most $18g$ gates per
indicator. Prefix XORs and a mask clear the source's low bits in
another $18d$ gates. The tag direction, reversed for the other
launch, selects the face from the aligned lower end and that end
plus $R$. At the coarsest level the high coordinate bit supplies
the direction. Form $F-R,F+R$ and add $\lfloor R/2\rfloor$ to each
box start. Five additions and two boundary comparisons fit seven
$A(d+2)$ operations. The face and six endpoint selections fit seven
$V(d+2)$ operations. Mask exterior faces before using any result.

The counter allows twelve comparisons on $\max(f,g)$ bits, including
public constants. They cover finite and star source tests, equalities
for the top and star tags, a nonempty partner, and two target
membership tests. Each equality uses two comparisons. A further
64 elementary Boolean operations at 18 gates each suffice. For
example, combine the top test and orientation in four, domain and
finite-tag tests in six, source and star validity in eight, the two
matched cases and their union in eight, and assignment, acceptance,
sign and rejection in twelve. Enable each of the descriptor, rank,
flag, star assignment, private failure, rejection and sign operations
with a live-particle bit. Complemented inputs are available for at
most two extra $X$ gates per binary AND.

Keep both ranks, the descriptor, two side-private miss bits and a
rejection bit as signal. A row launch with a matched star descriptor
XORs the finite column count into the target rank. A private miss
preserves the source and descriptor. The counter reserves $15r+2+34$
gates for the controlled star write, failure and rejection XORs, and
a phase via compute, $Z$, uncompute. Generate the star-rank write
**after** erasing the rank-level work, since it can change earlier
prefix controls. All other rank work erases from the last level
back to the first using unchanged earlier bits. The last flag's
arithmetic is erased before any rank changes. This order works for
arbitrary signal inputs. A launch inverse reverses its entire circuit.

Each particle gets $2t$ signed zero reflections on its own $r+g+3$
non-source signal bits. Invert those bits, AND them onto the live
control, phase, and reverse. A phase on the live control supplies
the other reflection sign. The price is at most $32(r+g+3)+8$ per
reflection. Include the live-index comparison, its erasure, and a
final live-controlled rank swap at $17r$ gates. Inactive particles
skip all signal operations.

## 5. Checks

The [tests](../../../tests/test_adjacent_launch_cost.py) execute
small literal predecessor tapes on packed inputs, check for aliased
gate wires, compare their counts with both bounds, and reverse every
gate including scratch. They check the one-anchor calculation against
the rational window routine, and the grid's per-launch multiplicities.
The other arithmetic prices above are constructive bounds. A wire-level
compilation of the complete transform remains open.
