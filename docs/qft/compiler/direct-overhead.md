# Logical gate counts outside direct QFT rotations

[The counter](../../../experiments/direct_overhead.py) prices the fixed-degree,
one-line input schedule in [Direct Clifford+T cost](direct-clifford-cost.md).
It returns logical CNOT and exact Toffoli counts before any Toffoli
decomposition. A pair $(x,y)$ costs $x+6y$ CNOTs under the repository's
standard unitary lowering. We omit one-qubit gates throughout this page.

The `counted` subtotal covers the generator controls, branch scans and
predicates, weights, tag predicates, reflections and bitonic sorts.
The [trace checks](../../../tests/test_direct_overhead.py)
compare the counts with small emitted circuits. They replace the variable
generator rotation by a test angle of $\pi$ to check conditional exchange,
the singleton sign and scratch cleanup. The [weight tests](../../../tests/test_direct_workspace.py)
check the factor kernel separately. The remaining `bookkeeping` subtotal
is an allowance for a specified sequence of word operations. We have
not emitted a complete QFT at each degree.

Neither subtotal includes angle evaluation, axial table reads, gradient
preparation or kickbacks. Add [the rotation counts](../../../experiments/direct_kernels.py)
once. Public angle constants require only $X$ for materialization and
clearing, so the overhead is independent of angle precision at fixed
weight width and generator policy.

## Widths and primitives

Use the notation of the [earlier gate ceilings](direct-clifford-cost.md#gate-ceilings).
The coordinate and tag width is $s=\operatorname{bitlength}(n)+2$,
the weight precision is $b$ and the common mass width is
$u=b+1+\log_2 K_n$. At level $m$, $K$ is the padded corner capacity,
$t=\log_2 K$ is the ordinal width, $D$ is the padded tag capacity and
$R$ is the bitonic record count. There are $r=\lceil\sqrt m\rceil$
amplification rounds and $c=2r+1$ columns, counting either orientation.
For $n=1$ the conversion and initialization use only one-qubit gates.

| Forward primitive | CNOT | Toffoli |
| --- | ---: | ---: |
| Fresh $w$-bit sum with carry | $8w$ | $w$ |
| Fresh $w$-bit difference with no-borrow bit | $9w$ | $w$ |
| Fresh $w$-bit select | $3w$ | $w$ |
| $p$-by-$s$ product, partial rows kept | $5p(s-1)$ | $ps+p(s-1)$ |
| Copy unsigned comparison, restore both inputs | $4w+1$ | $2w$ |
| Test $w$ bits against a public pattern, retain AND chain | $0$ | $w-1$ |
| Controlled exchange of one bit pair | $2$ | $1$ |

The first four prices come from
[`normalized_masses`](../../../experiments/normalized_masses.py). The
product starts with a single row of partial products. Each later row
uses $p$ further majority steps while overwriting disposable partial
sums. For comparisons, complement the subtrahend, choose the initial
carry for a weak or strict inequality, run the majority half of
[`_add_mod`](../../../experiments/direct_clifford_cost.py), copy its high
carry and reverse the whole preparatory circuit. Public equalities
use $X$ to implement negative controls with clean AND wires. Each exact
inverse has the same pair cost as its forward circuit.

## Counted kernels

### Young generator

Each column uses $m-1$ positions. A position makes three passes over
the original, canonical and final coordinates. Each pass computes
$[1\le i\le j]$ by a zero test, comparison and AND. It forms
$d=(c_{j+1}+r_j)-(c_j+r_{j+1})$ by two sums and one subtraction.
Three public equalities and two ANDs detect $d\notin\{-1,0,1\}$.
One more AND joins this with the tag test. The last AND in the first
and third passes selects negative distance on this enabled sector.
In the middle pass it selects the enabled singleton $d=-1$ for its
one-qubit sign instead. Reverse each pass after use.

Two CNOTs write and erase the orientation bit. Two exchanges of both
coordinates cost $4s$ controlled bit swaps. Charge one CNOT for
the controlled $Z$ on the orientation bit via $H$, CNOT, $H$.
The middle pass sees positive distance on the enabled nonsingleton
sector. An axial table consumes its low address bits directly. The
arithmetic route copies $s$ bits and multiplies the two distinct
$s$-bit words, then reverses both operations around angle evaluation.
The table and arithmetic routes use the same signed controls.

### Branching, public angles and reflections

Use the literal [start and finish scans](../../../experiments/direct_clifford_cost.py).
Their Boolean builder materializes complements on fresh wires. The
initial and final enable checks together use $(8s+2,4(s-1))$.
Summed over $K$ slots, the first match computations and inverses cost
$(3Kt,2K(t+1))$ because the ordinal constants have $Kt/2$ ones in
total. Attachment takes $3sK$ Toffolis. The second matches and inverses
cost $(6sK,2K(s+1))$ and ordinal erasure adds $Kt/2$ CNOTs.

For every column, each of the $K-1$ branch nodes tests $t-1$ ordinal
bits plus the enable. Each of the $D-1$ public tag nodes tests the
other $s-1$ tag bits. Include all required low zeros in each pattern
and reverse the test after use. The single attenuation uses a constant
enable. The rotation ledger already counts all $K-1+D$ kickbacks.

Per round the source tests a zero word of width $3s+t+1$ for the added
row, blank pair, ordinal and flag. Join that result with tag positivity
and a tag comparison using two ANDs. The target tests a zero word of
width $s+1$ for tag and flag. Reverse both tests after their phases.
The iterate sign adds only one-qubit gates.

### Weights and mass tree

For each of $K(K-1)$ ordered updates,
[`emit_factor`](../../../experiments/direct_workspace.py) subtracts
twice at width $s$, tests the denominator with $s-1$ Boolean ORs
(two CNOTs and one Toffoli each), joins the three activity flags with
three ANDs and substitutes $1/1$ by two selects. Multiply the current
$b+1$ bits by the $s$-bit numerator. Each of $b+1+s$ shifts takes one
subtraction and one select of width $s+2$. The no-borrow bit supplies
the quotient bit directly. The initial weight has $b$ low zeros and
the activity bit as its high bit. Retain all histories until reversal.

Each of the $K-1$ internal nodes needs a fresh sum and its inverse,
plus $4u$ CNOTs to supply and clear distinct copies of the left and
parent operands. All this work occurs once per level. The optional
`stream_extra` adds another forward and inverse traversal of every
factor and $2K(b+1)$ CNOTs per level for copying and erasing the leaf
words. The caller accounts for streaming the angle words separately.

### Sorts

Each bitonic sort of $R=2^h$ records uses $Rh(h+1)/4$ comparisons
and retains one decision bit per comparator. The
[`emit_sort` circuit](../../../experiments/direct_overhead.py)
compares unsigned keys by the carry out of $a+\bar b$ and reuses one
clean carry wire. It swaps all $3s+1$ bits of the two records under
the saved decision. Unsorting reverses each swap before erasing its
decision with the same comparison. Thus each network comparator costs
twice a comparison and twice $3s+1$ controlled swaps. The largest key
bit is the inactive flag so padding sorts last.

At each stage, sort two corner lists by row with $s+1$ key bits. At
the end, for each tableau sort by row and label with $2s+1$ key bits,
then by label with $s+1$ key bits. Each price includes unsorting.
The [tests](../../../tests/test_direct_overhead.py) check
each decision, payload movement and the full inverse at capacities
2, 4 and 8 for both key widths.

## Bookkeeping allowance

The remaining allowances use explicit word operations with reusable
local scratch. All sorting and unsorting costs are already included
in the counted subtotal.

* For each of $\binom n2$ deletion pairs, compare and subtract a bit,
  copy the new word, reverse, swap the words and clean via the inverse
  function with comparison and addition. This totals four comparisons,
  two differences, two sums and $5s$ CNOTs.
* Each padded row in the two corner lists needs two neighbor
  comparisons to form activity flags, one sum for the addable
  column, a copy for the removable column
  and two differences to compute contents. Rows are public. Copy and
  immediately reverse each sum or difference, then reverse the entire
  list preparation after unsorting.
* After each stage, swap the added row into the right row register.
  At each of $m$ shape positions, test equality with the public row,
  add the result into the shape by the in-place ripple adder at
  $(4s,2s)$, conditionally copy the new length using $s$ Toffolis
  and reverse the equality.
* Finally, for each tableau, copy the rows with public labels and
  sort by row and label with $2s+1$ key bits. Scan ranks, sort by
  label with $s+1$ key bits and XOR ranks into the original columns.
  Reverse both sorts, the scan and the row copies. Each forward rank
  uses adjacent row equality, increment and selection of the increment
  or one. Compare rows by XORing into one word, testing for zero and
  restoring the word, for $(2s,s-1)$. Immediately undo the equality
  and increment after the select writes the rank. Charging the full
  update and transfers even on padded records bounds the scan.
