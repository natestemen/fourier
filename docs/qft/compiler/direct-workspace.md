# Logical qubits for direct induction

The [workspace counter](../../../experiments/direct_workspace.py) gives two
layouts for the [direct QFT](direct-clifford-cost.md). Both include the
input, output and all work registers. Use the `angle_bits` and
`weight_bits` from `direct_widths(n, epsilon)` with the same generator
policy as the [gate counter](../../../experiments/qft_resources.py).

* `retained` counts simultaneous reservations in this specific schedule.
  It omits a small allowance for controls and local arithmetic.
* `total` includes that allowance wherever it is needed. When a different
  kernel dominates the peak, the two numbers coincide.

The interval describes the specified layout. Changing the encoding or
recomputing intermediate results can give much smaller circuits. These
are logical widths, with no hardware mapping, error correction or
factory qubits. The full circuit has yet to be emitted.

## Lifetimes

Write $s=\operatorname{bitlength}(n)+2$, $p=$ `angle_bits` and
$b=$ `weight_bits`. Reserve $5ns$ qubits across the transform, for
two tableau row words, their two column caches and the endpoint partition.
Initially the right row slots hold the one-line permutation. Deletion
converts them in place to tags. At size $m$ the ideal amplified output
has cleared tag $m$, so swap the added row into that slot. The right
column becomes the new length of this row. For $n=1$ omit both caches
and all other work, leaving $3s=9$ wires for this padded encoding.

Conversion, induction and final column erasure share the same scratch.
Prepare the $p+2$ gradient qubits after conversion and reverse their
preparation before column erasure. Level scratch is reused across all
levels. This is a fixed unitary schedule with no reset. The ideal stage
boundaries return reused wires to zero. With finite precision the
[telescoping error argument](direct-clifford-cost.md#precision) applies
each stage estimate to its ideal input. Any earlier leakage evolves under
the entire subsequent physical unitary, including gates on reused wires.

The last level attains the largest record and corner capacities. Use
$R=\operatorname{pow2}(2n)$, $h=\log_2R$ and $S=Rh(h+1)/4$ comparator
decisions per sort. Also set

$$
t=\operatorname{bitlength}(\lceil\sqrt{2n}\rceil),\qquad
K=2^t,\qquad u=b+1+t.
$$

Reserve both sorted lists, each with $R$ records of row, column, content
and one flag. Together with their saved decisions these take
$2[R(3s+1)+S]$ qubits. Uncompute record arithmetic before sorting.
Keep the decisions until the end of amplification, then undo both sorts
and erase the records while the previous shape is still available.

## Weight and angle storage

The [factor emitter](../../../experiments/direct_workspace.py) computes
$\lfloor Na/d\rfloor$ for one bounded factor. It keeps all of its
intermediates until reversal. The [arithmetic primitives](../../../experiments/normalized_masses.py)
allocate $2w+1$ wires for addition, $3w+1$ for subtraction, $w$ for
multiplexing and $M(v,w)=1+vw+(v+1)(w-1)$ for a $v$ by $w$ product.
The factor tape takes

$$
F=2(3s+1)+(s-1)+3+s+2s+M(b+1,s)
  +2+(s+1)+(b+1+s)[4(s+2)+1].
$$

The first terms pay for two content differences, a denominator test,
three conjunctions, a constant one and two multiplexers. Disabled factors
use $1/1$. After the product, extend the divisor with two high zeros and
start the remainder at zero on $s+1$ bits. For each product bit, shift it
into the remainder by choosing the wire order. Trial subtraction and a
multiplexer occupy $4(s+2)+1$ more wires. The no-borrow outputs already
give the quotient bits. Since the divisor is positive and $a\le d$, only
the low $b+1$ bits are needed.

The initial weight aliases the corresponding activity flag above $b$
fractional zeros. Each leaf uses $K-1$ sequential updates. Extend the
resulting leaf words by $t$ high zeros and form the tree of sums.
Each internal node takes $2u+1$ wires for the sum and $2u$ for separate
copies of the left and parent masses. Let $A$ be the fresh wire count
of one [chosen CORDIC](../../../experiments/direct_kernels.py) on two
$u$-bit arguments. It includes its output angle.

| Reserved throughout induction at this level | Keep histories | Stream outputs |
| --- | ---: | ---: |
| Weight inputs and results | $Kb+K(K-1)F$ | $Kb+K(b+1)$ |
| Mass padding, sums and copies | $Kt+(K-1)(4u+1)$ | Same |
| Branch angles | $(K-1)A$ | $(K-1)(p+1)$ |

With `streamed=True`, compute one leaf, XOR its final value into the
reserved buffer and reverse the whole leaf computation. Do the same for
each angle. After amplification, repeat the angle operations in reverse
order to clear their buffers, undo the mass tree, then clear the leaves.
This doubles the work for those histories and adds two copies of each
word. It leaves the number of kickbacks unchanged. In this layout a
single scratch region is reused for the largest of one leaf $(K-1)F$,
one angle $A$ and the column work below. The other banks in the table
are allocated from the start, even before their first write.

## Column scratch and cleanup

Reserve $s+t+1$ wires for the added row, ordinal and attenuation flag.
A single generator runs at a time. For lookup, its angle storage is
exactly `lookup(n-1,p+1).space`, including the output. Otherwise copy
the $s$-bit distance, square with $M(s,s)$ fresh wires and use the
unit-numerator CORDIC tape at width $2s$. In both cases the kickback
needs another $p+3$ wires for the masked addend and carry. Its inverse
uses the same wires. Branch and tag rotations reuse this region.

Allow $L=64s+32$ further local qubits. The [gate schedule](direct-overhead.md)
needs only one record, predicate or coordinate calculation at a time.
The following conservative budgets fit within $L$ for $s\ge4$.

* On a generator's canonical pair, two sums and one difference take
  $7s+3$ wires. Four public equality chains, a comparison, a spare
  public operand and the enable, sign and target flags fit another
  $8s+16$. Undo these before changing the pair. The two outer passes
  reuse this space.
* One scan hit uses an equality of at most $s$ bits and two conjunctions.
  The Boolean equality builder uses at most $3s$ temporaries. The
  widest reflection has a zero test on $3s+t+1$ bits, a tag zero test,
  a comparison and two conjunctions. These and the fixed controls for
  public words and gradient preparation fit $10s+16$ wires. For public
  angle masks, one constant zero and one constant one can control
  successive Toffolis, with a separate enable. No public word register
  of width $p+1$ is needed.
* One-line deletion and endpoint changes can reuse a comparison,
  one temporary output word, a constant operand and an adder or
  subtractor, within $10s+16$. The corner records also fit this
  allowance per comparison or arithmetic step. A sort comparison
  uses an in-place carry chain, one carry input and its saved
  decision. The decisions are counted separately.

Erase the column caches one tableau at a time. Each needs one array of
$R$ records containing row, label, rank and a flag, plus both strings of
sort decisions. Write each rank directly with a multiplexer and immediately
undo the adjacent-row equality and candidate increment. Including their
constant operands these need less than $L$ local bits. After XOR into the
column cache reverse the second sort, the rank scan and the first sort.

In all, add to $5ns$ the maximum of $L$ for conversion, the induction
reservation and $R(3s+1)+2S+L$ for final cleanup. The induction reservation
adds the gradient, corner storage, the three table rows and the peak
scratch including $L$ in the column. The `retained` figure drops $L$
from that column before taking the scratch maximum. Tests compare the
[actual factor tape and a tiny simultaneous allocation](../../../tests/test_direct_workspace.py)
to the formulas for both lookup and computed axial rotations. They also
simulate streaming a leaf and an angle on the same scratch and check
clean reversal of the copied outputs.
