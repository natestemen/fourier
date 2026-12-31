# A three-logarithm circuit bound for the full Young QFT

**Proposed refinement of the working manuscript.** For $n\ge1$ and
$0<\epsilon\le1/2$ use
$D=2+\lceil\log_2(n+1)\rceil+\lceil\log_2(1/\epsilon)\rceil$.
In the [manuscript's model](../hexagon/main.tex), the following
substitutions give the analytic bounds

| Construction | Clifford+$T$ gates | Peak live qubits |
| --- | ---: | ---: |
| [Public version 1](https://hexagonmath.org/2612.10654v1) | $O(n^{3/2}D^7)$ | $O(nD^6)$ |
| [Working manuscript](../hexagon/bounds.tex) | $O(n^{3/2}D^5)$ | $O(nD^5)$ |
| This proposal | $O(n^{3/2}D^3)$ | $O(nD+D^2)$ |

At fixed or inverse-polynomial error the proposed qubit count is
$O(n\log n)$, matching the order needed just for the input. The
gate count still has power $3/2$. The argument relies on the same
ideal signed-grid identities, uniform short-interval algorithm and
contraction proof as the working manuscript. The new estimates have
not been formalized or externally reviewed. The reference programs
test components. The [finite Toffoli counts](../../../data/qft_phase/README.md)
use a different implementation and cost model.

The input is a permutation in one-line notation. The output is
$\sum_{\lambda,P,Q}\sqrt{d_\lambda/n!}\,\rho_\lambda(g)_{P,Q}
|\lambda,P,Q\rangle$ in the real Young orthogonal convention.
The clean isometry error is at most $\epsilon/2$ on the promised
subspace, including an arbitrary reference. This gives diamond error
at most $\epsilon$ after discarding work. Gates may join arbitrary
wires. There is no indexed-memory oracle, measurement, postselection
or free classical work inside the circuit.

## What changes the gate count

The weight builder and the particle walk previously **each** cost
$O(KD^5)$ at capacity $K$. Reducing only one would leave the same
exponent on the logarithm. A third bottleneck is routing the mutable
records through the superposed schedule.

| Operation | Replacement | Gate bound |
| --- | --- | ---: |
| All squared residues | [Compress the dyadic tree and pack binomial translations](compressed-masses.md) | $O(KD^3)$ |
| One launch of all particles | [Prefix selection and one-round uniform preparation](prefix-launch.md) | $O(KD^2)$ |
| All particle reflections | $O(D)$ launches and membership tests | $O(KD^3)$ |
| Signed permutations and their inverses | Reversible rank splitting | $O(KD^3)$ |
| One strip deletion | One table and one binary sum tree | $O(KD^3)$ |
| Route $e$ events on $s$ records, at most $k$ per event | Batched interval expansion at each bisection | $O((s+ek)D^3)$ |

The [literature notes](../recent-transforms.md) explain which
techniques transfer to this problem and which changes might affect
the power of $n$.

## Sorting and routing

Use [Goodrich, Theorem 6](https://arxiv.org/pdf/1403.2777#page=8),
with a fixed linear-size $1/15$-halver, for $O(s\log(2s))$
comparators. Pad to a power of two. Here is one way to make the
generation cost explicit. For half-size $h$ a power of two, take
$q=h$ or $2h$ square and form the degree-eight graph on
$\mathbb Z_{\sqrt q}^2$ of
[Hoory, Linial and Wigderson, Theorem 8.2](https://www.ias.edu/sites/default/files/math/csdm/05-06/shoory_expander_graphs_and_their_applications.pdf#page=69).
Lazify the walk and take a fixed power with nonconstant operator
norm $\lambda<1/15$. Map the $q$ vertices to $h$ equal fibers.
For every directed walk of this length compare its starting fiber
on the left with its ending fiber on the right, sending larger
elements right. This takes $O(h)$ comparisons, each generated in
$\operatorname{polylog}(2h)$ time, albeit with large constants.

To verify the halver, suppose $u>k/15$ of the top $k\le h$ items
finish left. These $u$ positions have no edge to the $h-k+u$
right positions finishing outside the top $k$, since left values
only decrease and right values only increase. For their lifted
fractions $a=u/h$, $c=(h-k+u)/h$, center the two indicators and
use the walk norm to obtain $ac\le\lambda^2(1-a)(1-c)$.
But $a>k/(15h)$, $c>1/15$ and $1-c\le k/h$. This is a
contradiction. The bottom items follow by symmetry. Tiny sizes can
use fixed exact sorts. Use original positions for stable ties and
include the parity of any fixed permutations in signed sorts.

On $a$-bit records a comparison costs $O(a)$ reversible gates.
Compute its bit, uncompute the comparison scratch, swap records
conditionally and retain just the bit to undo the sort. A constant
number of sorts and linear scans with $a=O(D)$ and $\log(2s)=O(D)$
therefore costs $O(sD^2)$ gates and $O(sD)$ live qubits. Prefix
sums, segment markers and propagated fields use one extra word per
record. Product or division scratch of $O(D^2)$ bits can be used
one record at a time, copying the answer and reversing before moving
on. For example, expand a list of nonempty intervals by sorting
their exclusive prefix ranks before equal output-slot indices.
Propagate the latest start and its base address and add the offset.
Mask positions beyond the total. This takes a constant number of
such passes even with empty intervals or repeated requests.

Use the [paper's time bisection](../hexagon/bounds.tex) in groups of
$m$ events, the largest power of two at most $s/k$, padding $s\ge k$.
A node covering $a$ events expands at most $ak$ requests, deduplicates
and joins to its available bank of at most $2ak$ records. The head
of the bank serves both children in order. Keep names and switch
decisions separate from mutable payloads. Reverse the gathering
after the children using only unchanged controls. At leaves move
the operands to clean slots and back. The per-depth cost in each
group is $O(mkD^2)$ and there are $O(D)$ depths. The group count
is $\lceil e/m\rceil$. On a live path bank lengths sum to at most
$3s$, hence the claimed gates and $O(sD+D^2)$ routing scratch.
The event descriptions themselves occupy $O(eD)$ qubits.
The band pair enumeration, incident tables, column walks and
deletion slots of the manuscript use a constant number of expansions,
sorts and scans over $O_M(b)$ records per region at width $b$.
Here $M=2^{70}$ is the fixed subdivision in the manuscript.
These estimates concern asymptotics only.

## Local unitaries and working space

**Uniform digits and signs.** Give position $i$ the rank $r_i$ of
its value among the first $i$ positions, zero based. Generate all
digits independently by the [uniform sampler](prefix-launch.md)
with error at most $\sqrt{12}\,2^{-p}$ each. Its extra proposal and
comparison wires are part of the signal. When a digit is prepared
outside a walk, the error estimate compares with the ideal zeroed
coins. Reuse these wires on the ideal trajectory, running the actual
unitary extension on arbitrary contents. Disabled positions use the
fixed rank $i-1$. Add the block offset to local ranks to treat
several variable blocks as one global permutation. The sign is
$(-1)^{\sum_i(i-1-r_i)}$ using the global ranks.

Decode from the last position down, with the value range split
in half. If $r_i$ is below the remaining left count, record left
and decrement the count. Otherwise record right and subtract that
count from the rank. The scan is reversible given these bits, and
the remaining left count finishes at zero. Use a stable sort on
the branch bits to group the new ranks. The group lengths are
public. Recurse on the two ranges, route the values back using
the same bits and erase every branch bit by testing the returned
value against the split. At each split compute switch controls from
copies of the branch bits, move the payloads and immediately uncompute
the switches. Recompute for the return. So there are $O(s)$ branch
bits per depth and one live sort, giving $O(sD)$ space for decoding.
The literal adjoint encodes ranks. Each of $O(\log(2s))$ levels
costs $O(sD^2)$ gates. Preparing the digits adds $O(sD^2)$ gates
and $O(D^2)$ reusable arithmetic space. These bounds also cover
shuffle removal and the two changes of antisymmetric basis by the
[manuscript's factorizations](../hexagon/circuits.tex).

**Mass workspace.** For $K\ge D$ use the compressed tree with
$O(KD^2+D^3)$ live bits. Its $O(KD)$ scalar records and comparator
bits take $O(KD^2)$ space. The vector sorts need $O(K)$ records
of $O(D^2)$ bits plus one bit per comparator. Run each translation
or exponential as a clean subroutine with $O(D^3)$ temporary bits
and save only its output. A stack push or pop scans $O(D)$ slots
and saves at most a constant number of changed vectors and the
old pointer. A scan can XOR the addressed vector to a fresh word
with one equality control at a time, then undo each control from
the pointer. Reverse the read before changing the stack or retain
the single copied word until reversal. Thus the stack itself uses
$O(D^3)$ bits and all its updates use $O(KD^2)$ history.

For $K<D$, switch **publicly** to the
[normalized direct product](normalized-masses.md). Its
$O(K^2D^2)$ gates are within $O(KD^3)$. Compute one site's
numerator and denominator at a time, retaining $O(K)$ intermediate
mantissas and exponents. Compute each gap when needed from the
two site records, even if a finite emitter caches a full table.
Each update copies its result and reverses
its arithmetic with $O(D^2)$ reusable bits. Copy the final quotient,
reverse that site's computation and proceed to the next site.
The total live space is $O(KD+D^2)$. Either builder supplies the
same relative accuracy, using its own known common dyadic scale
in the acceptance formula.

**Walk and deletions.** Use the new prefix launch including every
private overflow, coin and failure wire in the signal zero tests.
It realizes the original signed overlap $sA$ in the ideal comparison,
with $t=4J=O(D)$ outer rounds. Each launch, its adjoint and the
membership phase clean the shared read workspace on arbitrary
signal states. Thus one can reflect on each particle's range
separately even on entangled inputs. On $v$ occupied particles
the walk error is at most $18v(8t+2)2^{-p}$. The signed wedge
then gives the original minors, including the star and vacuum.

A strip deletion uses the square residue formula in the manuscript.
Use the same mass builder, a tree with $O(K)$ normalized two-way
rotations, the original phase, and erasure while the strip is
unchanged. For these rotations and the Young generators use the
[CORDIC angle circuit](exterior-angle-compiler.md) with $O(D^2)$
Boolean gates and scratch. Apply its $O(D)$ public binary increments
one at a time by the manuscript's phase-canceling controlled words
of length $O(D^2)$ from
[Kuperberg, Theorem 1.1](https://arxiv.org/abs/2306.13158).
The angle tape is then reversed. Thus each rotation costs $O(D^3)$
gates and $O(D^2)$ scratch. Forced signs and empty branches remain
exact. Other geometry operations are sorts, scans and arithmetic on
$O(K)$ records. Special small Fourier bases can alternatively use
the one-column grid, with boundedly many cells since $M$ is fixed.

## Linear space for the permutation controls

Saving every array of the manuscript's pointer doubling would use
an extra logarithm of space. Instead contract the cycles of $st$,
with the same input and output pair involutions, dummy priority and
orbit minimum rule as in [the recursion](../hexagon/recursion.tex).

At a capacity $a$, finalize all singleton cycles. For every other
live vertex $i$ with successor $j$, choose the highest differing bit
of the two current addresses and pair that bit index with its value
at $i$. This is a proper coloring of the undirected cycles because
successive vertices choosing the same bit must have opposite values.
Process the $O(\log(2a))$ colors in order. Mark each vertex of the
current color if neither neighbor is marked. In the read-only
source copy for the neighbor joins set all current-color marks to
zero. By proper coloring this preserves both tests and lets us
erase the reads after changing those marks. Unused addresses have
no effect.

The marked set is independent and maximal. A marked vertex covers
at most three vertices, so at most $\lfloor 2a/3\rfloor$ survive.
For each survivor bypass its successor if marked and take the minimum
of their ranks. Stable compaction, prefix numbers and a join give
the next permutation on the survivors. After recursion, return each
minimum to its survivor and any bypassed successor. A two-cycle
becomes one loop. The resulting minimum on every original orbit is
exactly the one used by doubling.

Run the whole downward and upward computation once, retaining one
level's links, ranks and marks at each geometrically shrinking
capacity. Copy the answers, then reverse the whole computation.
There is no recursive recomputation multiplier. The cost at width
$b$ is $O(bD^2\log(2b))$ gates and $O(bD+D^2)$ live bits.
The [optional compact evaluator](../../../experiments/qft_recursive_plan.py)
is compared with the original switch and child choices on every
permutation through seven letters and larger odd and even cases.

## Substitution into the full recurrence

Use the same public calls, widths and weights as in the
[contraction proof](../hexagon/bounds.tex). Write $Z=N^{3/10}b^{1/5}$
in a stable exchange. Excluding children, the new bounds are

| Call | Gate cost |
| --- | ---: |
| Fourier $F(b)$ | $O_M(b^{3/2}D^3)$ |
| Exchange $B_N(b)$ | $O_M(bZD^3)$ |
| Gather or permutation bisection | $O(bD^3)$ |

Indeed there are $O_M(b)$ events with $K=O(\sqrt b)$ in a Fourier
region and $K=O(Z)$ in an ordinary exchange. Each takes
$O(KD^3)$ including routing. The virtual rectangles have
$O_M(L_v b/Z)$ cells of capacity $O(\sqrt N)$, where
$L_v\sqrt N=Z^2$ as in the manuscript. Their cost is $O_M(bZD^3)$.
Below the direct cutoff $b\le Z$ the $O(b^2)$ adjacent switches
fit. The per-rank overhead of extraction, including all uniform
digits and conversions, is $O_M(bD^3)$. The number of ranks is
$O(1+\log b)=O(\sqrt b)$, absorbed by both $\sqrt b$ and $Z$
above the cutoff. This uses the width of the **current** call.
No factor of $D$ is charged for a new round of recursive children.

Thus each local cost is at most a common constant times the old
weight times $D^3$. The sum of child weights is still at most
$39/40$ of its parent, starting at $4n^{3/2}$, so the full claim
follows. The argument retains the working manuscript's fixed
subdivision. The old tolerance per public slot, with $R$ an upper
bound on slots in that call, is
$$
 2^{-\lceil\log_2(1/\epsilon)\rceil-15-
      \lceil(3/2)\log_2 n\rceil-\lceil\log_2 R\rceil}.
$$
Take $R=O_M((b+1)^2)$ counting masks, inverses and all variants.
Within a slot, divide its tolerance among the walk, permutation
digits and rotations using the displayed polynomial error bounds.
In particular the sampler precisions, mass accuracy and angular
word lengths in bits need only be $O(D)$. The comparator-based
sampler can leave tiny leakage, so the proof telescopes on the
ideal prefix, with the actual suffix a unitary on **all** wires.
Inverses are tested on the ideal image. With at most
$16000n^{3/2}$ calls this gives total clean error less than
$\epsilon/2$ as before. A single polynomial-time generator enumerates
the public networks, fixed integer maps and synthesis words in
$n^{3/2}\operatorname{poly}(D)$ time, including wire addresses.

Finally each local cell has $K=O(\sqrt n)$, even in the virtual
sweeps. When $K\ge D$, both $KD^2$ and $D^3$ are $O(nD)$.
Only one cell's work or one arithmetic scratch allocation is
needed at a time. Waiting parents retain $O_M(bD)$ bits of real
data, saved indices, controls and schedules, plus at most
$O_M(Z^2D)$ for compact virtual data in an exchange. Below the
direct cutoff even all $O(b^2)$ control decisions fit this latter
allowance. Release temporary arrays between ranks, joins and
siblings. Since $N\le2n$, these persistent sizes are bounded by
$O_M((2n)^{3/5}b^{2/5}D)$ per level. Each strict width decrease
has ratio at most $0.51$ with a bounded number of calls at the
same width. Summing the geometric series and adding the shared
scratch gives $O(nD+D^2)$ live qubits.

**Alternative with simpler sorting.** Batcher's networks add one
factor of $D$ to the comparator counts and their retained switch
histories. The same accounting therefore also gives
$O(n^{3/2}D^4)$ gates and $O(nD^2)$ qubits with that choice.
This avoids the large expander constants. Neither gate bound
predicts the smaller finite circuit at a particular size.

## Reproduce the component checks

~~~sh
uv run --no-sync pytest -q tests/test_compressed_masses.py tests/test_prefix_launch.py \
  tests/test_qft_recursive_plan.py tests/test_normalized_masses.py tests/test_exterior_angles.py
~~~

The tests include the two mass geometries through the amplified
walk. They do not synthesize all recursive calls, measure the hidden
constants or certify the asymptotic inequalities by enumeration.
