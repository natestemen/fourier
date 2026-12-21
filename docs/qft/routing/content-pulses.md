# A short exchange schedule for direct tableau extraction

The [sorting reset](tableau-reset.md) has about $\sqrt N$ rounds
on a square. Their durations need not be equal. In a model
with **simultaneous exchange Hamiltonians**, all the readout and
cleanup fit in polylogarithmic integrated time. The associated
program has quasilinear length. The conversion to a quasilinear
elementary-gate circuit is open.

The [two-phase version](cut-phase-pair.md) removes the
selector walk from every crossing, with quasilinear
arithmetic for all the angles combined.

## 1. Resource convention and result

For a signed word of length $N$ let $D$ be the position action and
$$
             C_Y=\sum_{i<j,\ i,j\in Y}D((ij)),\qquad
             K(X,A)=C_{X\cup A}-C_X \quad (X\cap A=\varnothing).
$$
One pulse is evolution by $K(X,A)$ with either sign, possibly
switched by a quantum bit. All nonzero pair coefficients have
absolute value one. The pairs are those between $X$ and $A$
and those inside $A$. A branch may run pulses simultaneously
when the underlying generators commute and their pairs are
disjoint. Their **sites may overlap**. The relevant condition
will be that the whole earlier support is inside the later $X$.
Then commutation follows from centrality in that larger subgroup.

Equivalently all pulses can use ordinary swaps of position
records. Lift a signed word once to the superposition of distinct
occurrence labels with the prescribed permutation parities via
the [signed orbit](../growth/hook-recursion.md#1-the-signed-word-transform).
Sorting and erasing the uniform within-name ranks in reverse
removes this encoding at the end. The lift intertwines every
transposition, including those exchanging nonadjacent slots.
This costs $\widetilde O(N)$ gates once in each direction.
The swaps act on $O(\log N)$-qubit records. This convention
allows simultaneous couplings of one site to many other sites.

**Claim.** On all equal-frequency words of either sign mixture,
one standard tableau with arbitrary copies can be extracted at
clean error $\epsilon$ with

* $\widetilde O(N)$ pulse descriptions and ordinary gates for
  reversible scheduling, local controls, relabelings and cleanup,
* $\operatorname{polylog}((N+2)/\epsilon)$ integrated exchange
  time at maximum individual pair strength one.

The second charge excludes time spent on ordinary gates. Pulse
selection, time multiplexing and collective evolution are part
of the **assumed** programmable exchange resource. In particular
a coherent list of pulse instructions is interpreted as a
controlled unitary on the word. We do not assume that a quantum
array of instructions executes itself in the gate model.
The ordinary-gate count includes producing and erasing the list.
Order, membership and timing can be controlled by the saved
tableau. Use the same public upper bounds on time and instruction
slots in every branch.

By the [equal-frequency tree](uniform-words.md) these bounds
give $\widetilde O(n)$ ordinary gates and descriptions and
polylogarithmic exchange time for the unrestricted full Young
QFT in this model. Nodes at a depth use disjoint registers and
the four passes, nine calls and depth cost at most logarithmic
additional factors. In fact if literal swaps on distinct labels
are available one can start directly on the regular module at
size $n$ and use the [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
The signed-word route limits the initial alphabet to
$O(\sqrt n)$ names before any optional lift.

## 2. A single commuting readout

In the initial order, $J_j=K([j-1],\{j\})$ have the integer
eigenvalues $c_j(T)$, the contents of the cells of tableau
$T$ in label order. This is the ordinary Young generator rule,
or follows inductively from $J_1=0$ and
$J_{j+1}=s_j J_j s_j+s_j$. Use one Fourier register of length
$M>2N$, a power of two, for each $j$. Prepare uniform $b_j$,
apply
$$
             \exp\left(\frac{2\pi i}{M}\sum_j b_j J_j\right),
$$
and invert the cyclic Fourier registers with the sign giving
positive $c_j$. The pulses of one bit weight use disjoint
pairs, because each pair is assigned to its larger endpoint.
The geometric sum of durations over all bits is below $2\pi$.
The total number of pulses is $O(N\log N)$.

The signed residues give the actual contents. Along any diagonal
of the diagram cells occur northwest to southeast. The occurrence
rank $l$ of content $c$ therefore gives coordinates
$(l+\max(0,-c),l+\max(0,c))$. Sorted scans convert either way
and uncompute the residues. This yields the copy of the tableau
with the entire original carrier still present. This part alone
would not yield a one-sided intertwiner.

## 3. A cut test takes inverse-gap time

Use the disjoint chunks and notation $A,B,s,t,X,\Delta$ of the
[block exchange](tableau-reset.md#1-a-positive-block-overlap-with-no-multiplicity-alignment).
The tests in the original wire order are
$$
       K(X,A)=c(A),\qquad K(X,B)=c(B).
$$
Here $c$ sums the contents on the indicated cells of the
**planned** order. On the active interval with its boundaries
fixed, any mismatch in either test is an integer $e$ with
$$
           s+t\le\Delta\le |e|\le 2N^2 .
$$
For the second test this follows in the permuted order. Both
projectors preserve this entire interval sector, including
during the sign walk. Also $C_X$ commutes with both larger
sets. The test is required only on this sector.

Choose a power of two $M>4N^2$ of order $N^2$, set $g=s+t$,
and use
$$
     L=\min(M,2^{\lceil\log_2(8M/g)\rceil}).
$$
On a uniform register $b=0,\ldots,L-1$, apply
$\exp(2\pi i b(K-c)/M)$ and undo the uniform preparation.
The subtraction is a local arithmetic phase on the program
register. The zero amplitude on eigenvalue difference $e$ is
$$
                 \frac1L\sum_{b=0}^{L-1} e^{2\pi i b e/M}.
$$
It is one at zero. Otherwise it vanishes for $L=M$ and has
modulus at most $M/(2L|e|)\le1/16$ in the other case by the
sine formula. Repeat coherently on fresh registers, phase
according to the all-zero event, then reverse. With
$O(\log(1/\eta))$ repetitions this gives either test reflection
to clean error $\eta$, including references. Its active
exchange time is $O(\log(1/\eta)/g)$ because the pulse lengths
for the binary digits sum to $2\pi(L-1)/M$.

Use the [majority sign walk](tableau-reset.md#2-a-reflection-removes-the-small-leakage)
with these two tests. Each controlled step uses a constant
number of controlled reflections and one selector flip.
Pair coefficients remain at most one by running the two
branches of a controlled selection in successive slots.
All pulse controls on a single correction take only a
polylogarithmic number of ordinary gates. With polynomial
division of the target tolerance a crossing thus takes time
at most $B/\max(s,t)$ for a common polylogarithmic $B$.
The norm of an individual generator is at most $N^2$.
Synthesizing phase angles or rounding times to inverse-polynomial
fractions of the error budget suffices. A hybrid on ideal inputs
includes the approximation to each reflection and to the
walk sign. On ideal overlap sectors there is no division by
a small transition amplitude.

## 4. Scheduling a whole rectangle

Write the left chunks in spatial order, of lengths $s_i$, and
the right chunks of lengths $t_j$. Put
$$
                      w(l)=2^{-\lfloor\log_2 l\rfloor}.
$$
The [dyadic chunks](tableau-reset.md#cutting-one-exchange-into-chunks)
on a list of length $b$ obey
$$
                \sum_{\text{chunks }U} w(|U|)=O(\log(2b)).       \tag{1}
$$
At a bisection depth of maximum length $L\ge2$ the rejected
parents number $O(L)$ by the near-corner row argument there.
Each produces two children of length $\Omega(L)$, up to
absolute constants including the last depth. Thus the leaves
from any one depth contribute $O(1)$. Add the root if unsplit.

Start the crossing of $i,j$ at
$$
            B\left(\sum_{i'>i}w(s_{i'})+
                         \sum_{j'<j}w(t_{j'})\right)
$$
and reserve duration $B\min(w(s_i),w(t_j))$. This accommodates
§3 and finishes before either successor $(i-1,j)$ or $(i,j+1)$.
Consequently the rectangle completes within $O(B\log(2b))$.
This is a dyadic schedule with $O(\log N)$-bit start offsets
in units of $B$. There is no critical-path optimization cost
hidden in computing the offsets.

For clarity about simultaneous execution, write $Y_{ij}$ for the
fixed earlier prefix followed by the first $i$ left chunks and
the first $j$ right chunks, in the set sense. The two tests
for $i,j$ start from $X=Y_{i-1,j-1}$ and use the additional
left or right chunk respectively. If $i<i'$ and $j<j'$,
then $Y_{ij}\subseteq Y_{i'-1,j'-1}$. These are exactly the
possibly concurrent pairs in one rectangle, up to reversing
the roles. Thus the entire first support is inside the later
base, as required in §1. Each test also commutes with all
earlier-set operators on those simultaneous wires. No claim of
commutation is made for consecutive operations on the same chunk.

Run independent rectangles at a pair of merge depths concurrently.
Their base prefixes include all earlier rectangles. As before,
their pulse pairs are disjoint even though their supports can
overlap. At each depth pair one may arrange the physical word
once in the known order on entry and once on exit. Then every
$X$ is a union of at most two intervals, and the additional
chunk is one interval. Alternatively store the shared permutation
of the wires and postpone it to the end. Both schedules have
$\widetilde O(N)$ ordinary gates. The number of depth pairs is
$O(\log^2(2N))$, completing the time and description bounds.
The resulting program acts on the original representation, with
no assumed basis for any repeated copy.

## 5. What an elementary-gate compiler would have to share

The assumed time convention matters even at the short times
used here. Suppose the positive prefix contains all $p$ positive
names with $p$ occurrences each and the equal negative counts
are in a fixed suffix. Put $|X|=p^2-p$ and $|A|=p$ in that
prefix. Consider just
$$
                     U=\exp(i\pi K(X,A)/p).
$$
Even a constant-error circuit on this whole histogram has to
touch all but one of the $X$ records. Indeed let $u$ be the
uniform positive word. For $x,y\in X$ take $F$ diagonal,
the difference of the indicators that the names at $x,y$
belong to the first $\lfloor p/2\rfloor$ names. Then
$\|F\|\le1$ and $\|Fu\|^2$ is the chance that exactly one
of two draws without replacement is in that set, bounded below
by a positive constant for $p\ge2$.

Write $k$ for the number of pairs in $K$. Then $Ku=ku$
and $KFu=(k-p)Fu$. To see the second identity, the indicators
at each site acting on $u$ transform by the ordinary point
permutation. For the difference at $x,y$ the two sums over
all $A$ neighbors cancel and each old point loses $p$ terms.
Hence $\|[U,F]u\|=2\|Fu\|$. A circuit omitting both records
commutes with $F$, contrary to this bound even with clean
error $1/10$. This tests the standalone full-space pulse.
It does not impose that cost on a promised input, an entire
ordered product or an extractor with other dynamics.

There are therefore two concrete compilation tasks. The first
is a joint integer-content readout on the word. The second
is the ordered rectangular sequence of short differences in
§4. Charging a linear-size circuit for each of the
$\widetilde O(\sqrt N)$ rounds would lose the desired exponent.
A proof for these particular programs could use the exact
input sectors in §3 and charge the whole sequence together.

The [small checks](../../../tests/test_content_pulses.py) and
[dense reference](../../../experiments/content_pulses.py) verify
Fourier readout directly from physical signed transpositions,
both selectors of the majority walk, finite-time test amplitudes,
the dyadic schedule with simultaneous supports, the clean
action on opaque copies and the standalone point-module test.
The readout followed by ideal scalar corrections gives the full
two-index matrix through $S_5$ on distinct names. A separate
[recursive test](../../../tests/test_uniform_words.py) uses a
six-slot word with three names, each used twice, for every
calibration and merge through $S_3$. It discards numerically
zero copy directions to limit the size of the dense test.
These checks do not synthesize the exchange resource in
bounded-arity gates.
