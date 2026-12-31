# What the subgroup tower actually buys

The largest reusable saving I find in the old tower is in the **whole
word of coset digits**. The stable, cyclic and reversed choices below
all admit reversible conversion to and from one-line form in
$\widetilde O(n)$ total gates. This removes an explicit quadratic
preprocessing allowance. It also leaves a sharp barrier. In the
sequential Beals construction the optimal total length of the
adjacent-generator walks is $\binom{n+1}{3}$, even allowing the
representatives to be chosen freely. Both statements concern this
note's cost model. Neither changes the exponent for the full QFT.

Let $m$ count active letters, $N=|S_n|=n!$, and
$L=\lceil\log_2 N\rceil=\Theta(n\log n)$. A polynomial in $L$
qualifies as efficient in much of this literature. Our target is
$n\,\operatorname{polylog}(n/\epsilon)$ elementary bounded-arity
gates, with coherent access and uncomputation charged. The output
contains the shape and **both** standard tableaux in the real Young
orthogonal convention of the [manuscript](../hexagon/main.tex).

## 1. Three classical ideas to retain separately

* [Diaconis and Rockmore (1990)](https://doi.org/10.1090/S0894-0347-1990-1030655-4)
  decompose a sum over a group into sums over cosets. With
  $H=S_{m-1}$ and left representatives $t_i(m)=i$, factor
  $g=t_i h$ and compute the transforms of $f_i(h)=f(t_i h)$.
  An adapted basis lets all larger representations sharing a
  smaller one use the same smaller transform. The explicit
  comparison of the transposition representatives and the cycles
  below is in [Clausen and Baum, p. 841, footnote 2](https://doi.org/10.1090/S0025-5718-1993-1192969-X).
* [Clausen and Baum (1993), §§2–3, especially pp. 841–843 and Theorem 3.1](https://doi.org/10.1090/S0025-5718-1993-1192969-X)
  combine adapted representations with cycles
  $t_i=(i,i+1,\ldots,m)=s_i\cdots s_{m-1}$, $s_i=(i,i+1)$.
  They pay for sparse adjacent factors and combine blocks bottom
  up in a fixed order. The theorem bounds classical arithmetic by
  $O(n^3 n!)$. A whole layer still handles $n!$ scalar coefficients.
  The treatment on p. 841 explicitly allows reuse of a computed
  smaller block for free. Quantumly the analog is a normalized
  isometry into the direct sum of successor spaces.
* [Maslen and Rockmore, separation of variables, 1995 preprint, Theorem 5.2, PDF pp. 19–20](https://archive.mpim-bonn.mpg.de/id/eprint/2077/1/preprint_1995_10.pdf#page=19)
  isolate the reason for sparsity. Each $s_i$ lies in $S_{i+1}$
  and commutes with $S_{i-1}$. At most two paths connect any
  prescribed shapes two levels apart. Their general recurrence
  here gives at most $(n+1)n(n-1)n!/3$ in their arithmetic model.
  [Maslen (1998), abstract on p. 1121](https://doi.org/10.1090/S0025-5718-98-00964-8)
  goes further by reorganizing the sums over paths in a Horner
  scheme, bounding multiplications and additions **each** by
  $3 n(n-1)n!/4$. This is a reason to seek an order of summation
  that shares partial results. Dividing this arithmetic count by
  $n!$ gives no circuit bound. One would need a norm-preserving
  update, an efficient coherent addressing scheme and a way to
  erase the unused degrees of freedom.

## 2. What changes in the quantum tower

[Beals, STOC 1997, pp. 48–53](https://doi.org/10.1145/258533.258548)
established polynomial quantum time. I could check the
[author's abstract](https://www.researchwithrutgers.org/en/publications/quantum-computation-of-fourier-transforms-over-symmetric-groups/)
but could not retrieve the full proceedings text. For the circuit
and counts I use the explicit primary treatments below, distinguishing
the different versions of the construction.

For fixed $\lambda\vdash m-1$ write
$$
 E_\lambda |P\rangle =
 \sum_{\mu\searrow\lambda}
 \sqrt{\frac{d_\mu}{m d_\lambda}}\ |P\to\mu\rangle,\qquad
 A_i=R(t_i)E_\lambda,\qquad R=\bigoplus_{\mu\searrow\lambda}\rho_\mu.
$$
Here $d_\lambda$ is the representation dimension. The induction
step sends $|i,P\rangle$ to $A_i|P\rangle$, controlled by the old
shape. The other tableau keeps its prefix and acquires the same
successor shape. Two distinct properties make this possible.
The dimension sum $\sum_\mu d_\mu=m d_\lambda$ normalizes the
successor amplitudes. The **orthogonal ranges**
$A_i^\dagger A_j=\delta_{ij}I$ let us erase the coset digit.

For the second identity, the matrix
$E_\lambda^\dagger R(g)E_\lambda$ equals $\rho_\lambda(g)$ on $H$
and vanishes outside $H$. This follows by applying Fourier
inversion on $S_m$ to one matrix coefficient of $\lambda$
extended by zero from $H$, with the same adapted bases throughout.
Apply it at $g=t_i^{-1}t_j$. See [Bruinsma, Posta, Stokvis,
Grinko and Ozols, §4, Lemma 4.1 and Theorem 4.2](https://arxiv.org/pdf/2608.28573#page=18)
for the general multiplicity-free argument.

The sequential implementation maintains an accumulator with a
special digit $\star$. At stage $i$, undo $R(t_i)$ there, undo
$E_\lambda$ on its range, swap the newly exposed input subspace
with digit $i$, then reapply the extension and $R(t_i)$. The
earlier contributions are orthogonal to the subspace receiving
the new contribution. This is how the classical sum becomes
a reversible operation. Performing all extensions and rotations
conditionally on the original digits leaves a correlated copy
of the digit to be erased.

### What the published bounds charge

[Moore, Rockmore and Russell, arXiv version, Theorem 1 and Lemmas 1–2, pp. 2, 5, 7–8](https://arxiv.org/pdf/quant-ph/0304064#page=7)
give a generic polynomial in $IDM\log |G|$ under their uniformity
conditions. For the point stabilizer chain $I=n$ is the largest
index, $D=O(n^2)$ is the sum of worst representative word lengths
over the levels, and $M=2$ is the maximum relevant **two-step**
restriction multiplicity. Single-step branching is multiplicity
free. The generic theorem in this preprint states a polynomial,
without an explicit fourth power of $n$.

| Implementation | Accounting at level $m$ | Full gate bound |
|---|---|---|
| Beals with a coarse tower-wide word budget | $m$ accumulator stages, each charged up to $O(m^2)$ generator work by the adapted diameter for $S_m$ | $\widetilde O(n^4)$ |
| Beals with efficient representatives and explicit rotations | $m$ stages, each with $\widetilde O(m)$ extension, comparison and generator work | $\widetilde O(n^3)$ |
| Rajakumar, Rathore and Zhou | $\Theta(\sqrt m)$ amplification rounds, each with $\widetilde O(m)$ controlled growth and movement | $\widetilde O(n^{5/2})$ |

The first line describes the loose accounting attributed to the
general construction by [Bruinsma, Grinko and Ozols (BGO), §1.1 and Theorem 1.1](https://arxiv.org/pdf/2608.28569#page=3)
and [Rajakumar, Rathore and Zhou (RRZ), §1.1, Table 1](https://arxiv.org/pdf/2612.17325#page=3).
The diameter counts enough generators for *every* level of
a group element. A single representative can require far less.
In particular the stable cycles already have length at most
$m-1$. The table separates this budget from the explicit
gate implementation.

For the second line see [BGO, Theorem 4.4, eqs. (26)–(29), Figure 6 and Lemma 4.5](https://arxiv.org/pdf/2608.28569#page=12).
BGO choose $t_i=(1,\ldots,m)^i$. Neighboring rotations combine
to $R(t_{i+1}^{-1}t_i)$, one inverse long cycle of $m-1$
adjacent actions. Appendix A.2, Lemma A.2 prices an individual
adjacent action at polylogarithmic size. The $m-1$ factors in
the combined rotation, together with successor preparation and
shape testing, give the near-linear cost per loop. [Their §6,
eq. (71)](https://arxiv.org/pdf/2608.28569#page=26) also charges
$\widetilde O(m)$ for extracting a digit. Their theorem states
$\widetilde O(n^{3/2})$ qubits. RRZ §1.1 flags the possibility
of a tighter bound from BGO Lemma 4.5.

For the third line see [RRZ, pp. 4–5 and §4](https://arxiv.org/pdf/2612.17325#page=4).
They use the stable cycles, which admit a single sweep of
controlled adjacent actions. Projecting the retained digit
onto its uniform state gives exactly the induction transform
scaled by $1/\sqrt m$. RRZ slightly attenuate this common
amplitude to choose an integer number of amplification rounds,
then recover the unitary by oblivious amplification. Both the choice of representatives and the way the
digit is erased matter. The shortest word **between successive
representatives** and the shortest controlled word **from the
identity** are different objectives.

## 3. A sharp walk bound and the suffix reversal choice

Here are two derivations for the tower. They concern circuits
that explicitly realize every relative group element in the
sequential loop as a word of adjacent generators. No lower
bound on arbitrary implementations of the unitary is implied.

For **any** left transversal and **any** processing order
$\tau_1,\ldots,\tau_m$, let $\ell$ be adjacent word length.
Then
$$
 \sum_{i=1}^{m-1}\ell(\tau_{i+1}^{-1}\tau_i)
             \ \ge\ \binom m2 .                                      \tag{1}
$$
To see it, store the successive permutations as decks with
entries $\tau_i(1),\ldots,\tau_i(m)$. Right multiplication by
an adjacent generator swaps neighboring deck positions. The
distance for each transition is exactly the indicated length,
by taking the inverse word if necessary. Every value must
appear in position $m$. A value beginning in position $a$ must
move right at least $m-a$ times, and each adjacent swap moves
just one value right.

Equality is possible. Let $r_i$ reverse the suffix $[i,m]$
and fix the earlier positions. Then $r_i(m)=i$, $r_m=1$,
and $r_{i+1}^{-1}r_i=(i,\ldots,m)$, of length $m-i$.
The last representative is the identity, as needed to omit
the final rotation. The BGO cyclic choice uses $(m-1)^2$
adjacent generators between stages. Reversal saves a factor
tending to two on these rotations. Over the full tower the
counts are $\binom{n+1}3$ versus $n(n-1)(2n-1)/6$.
All the shape comparisons and extension operations remain.
Furthermore $\ell(r_1)=\binom m2$, so feeding these representatives
to a controlled move from the identity would be expensive.
For RRZ's task every transversal contains some $t$ with
$t(m)=1$, requiring at least $m-1$ adjacent swaps in that
branch. The stable cycles attain this worst-case length.

As an independent small check, breadth-first search on pairs
(deck, set of values already seen last), beginning from the
identity and allowing all adjacent swaps, gives shortest
covering lengths $1,3,6,10,15,21$ for $m=2,\ldots,7$.
The argument in (1) allows any starting deck by renaming its
values.

### The exact tradeoff between moving and walking

Require that the last representative be identity and that
every representative be at adjacent distance at most $L_0$
from identity. For every integer $m-1\le L_0\le\binom m2$,
the **minimum** total transition length in (1) is
$$
                 m(m-1)-L_0 .                                    \tag{2}
$$
Every pair of values must appear in both orders since each
must be last at some stage. A pair initially in increasing
order has to cross twice to end at identity. Each inversion
in the first representative saves at most one crossing, proving
the lower bound.

For attainment build the representatives backwards, starting
with $t_m=1$. At step $i$, the deck for $t_{i+1}$ starts with
$1,\ldots,i$. Move $i$ right to the end, creating $m-i$
new inversions. If the resulting number of inversions exceeds
$L_0$, undo just the excess by adjacent inverted pairs among
the older suffix values. This is always possible because
$m-i\le L_0$ and a nonsorted suffix contains an adjacent
inversion. Thus the inversion count after a step is the smaller
of $L_0$ and its previous value plus $m-i$. At the end it is
$L_0$. There were $\binom m2$ creations and $\binom m2-L_0$
removals. Reversing this route gives equality. This counts
generator lengths only. It does not provide an efficient
uniform selector circuit for every intermediate cap.

At $L_0=m-1$ the cyclic BGO and stable RRZ representatives
both attain the minimum. Indeed for the stable choice
$t_{i+1}^{-1}t_i=(i,m)$, of length $2(m-i)-1$. The two
families share the count $(m-1)^2$ despite their different
transition schedules. A representative family with linear
distance from identity cannot asymptotically realize the
factor-of-two saving of unrestricted suffix reversals.
I also checked (2) for every allowed cap through $m=7$ by
the same breadth-first search, adding a value to the visited
set only when the current inversion count is at most $L_0$.
Intermediate decks between representatives need no cap.

### What if we charge for an entire interval operation?

Suppose moving an arbitrary interval of length $q\le b$ by
a permutation internal to it has tariff $q^\alpha$, with
$2\le b\le m$ and $1\le\alpha\le2$. This is a hypothetical
cost model for comparing routes. The maximum sum of positive
displacements within such an interval is $\lfloor q^2/4\rfloor$.
Indeed if exactly $a$ values move right, compare the $a$ largest
possible destinations with the $a$ smallest sources, obtaining
$a(q-a)$. The same covering argument forces total tariff
$\Omega(m^2/b^{2-\alpha})$ at this level.

The walk can attain this up to logarithms. From the identity
deck, expose all values in the right half recursively, swap the
two blocks preserving their internal orders, then expose the
other half recursively. Start each recursive call with its
block flush against the right endpoint. Reverse the whole route
to end at identity. At a node of size $q>b$, exchange the two
halves by splitting them into chunks of size at most
$\lfloor b/2\rfloor$, crossing each pair of opposite chunks
once. This costs $O(q^2 b^{\alpha-2})$. Summing the geometric
series over these nodes and paying for the remaining small
nodes gives $O(m^2 b^{\alpha-2}+m\log(2b))$ for fixed $\alpha$
(the second term is only needed at $\alpha=1$). Even a linear
tariff and unrestricted intervals leave $\Omega(n^2)$ across
the levels. This is a statement about the route and tariff,
with no charge yet for the accumulator's other operations.

There is also a cost to justifying cheap large intervals
through the maximum multiplicity parameter of the generic
theorem. For $m\ge b(b+1)/2$ the maximum restriction
multiplicity from $S_m$ to $S_{m-b}$ is exactly $b!$.
At most $b!$ orders are possible. Use a staircase of $b$ rows,
put any surplus in the first row, and remove one end box
from each row. They can return in any order. This does not
rule out structured large-interval circuits, but the generic
small-multiplicity guarantee by itself is insufficient there.

## 4. Quasilinear reversible extraction and restoration of all digits

RRZ eqs. (1.3)–(1.4) allow $\widetilde O(n^2)$ preprocessing
from other encodings, which suffices at their exponent.
The following construction reduces it to $\widetilde O(n)$
on one-line permutations, with the same bound on work qubits,
for all three transversals. It is useful if a new algorithm
wants to skip directly to a register of tower digits.

Start with a deck of actual values in increasing order. At
time $m=n,\ldots,2$ find the card $g(m)$, record its
one-based position $i_m$, and let $A\,g(m)\,B$ denote the
current deck. Delete the card and arrange the surviving deck
as follows.

| $t_i$ | New deck | Effect on the pieces |
|---|---|---|
| $(i,\ldots,m)$ | $AB$ | Keep both |
| $(1,\ldots,m)^i$ | $BA$ | Exchange the two |
| reversal of $[i,m]$ | $A\,\operatorname{rev}(B)$ | Reverse the second |

Indeed the surviving list is exactly the old list read
at positions $t_i(1),\ldots,t_i(m-1)$. This proves
$g=t_{i_n}^{(n)}\cdots t_{i_2}^{(2)}$ in the indicated
convention. Include the trivial $m=1$ deletion for uniformity.

**Forward algorithm.** Tag each card by its deletion time
using a sort. Simulate a time interval of $q$ deletions on a
list of at most $2q+1$ records. A record is either a card to
delete in the interval or a gap with a weight and an orientation.
To simulate the first half of the times, merge each consecutive
run of records that will survive this half into one weighted gap,
recording its boundaries. The resulting list has at most twice
the number of deletions in the half plus one records. Recursively
obtain its digits and surviving gaps. Expand each returned gap
according to its orientation, reversing its child records and
toggling their orientations when necessary. Run the same
compression, recursion and expansion on the second half.
A leaf only needs the sum of weights before the requested card
plus one, and one of the three displayed updates.

No operation can cut inside a compressed gap. Its interior can
only be transported or reversed as a whole. This proves the
recursive invariant even for nested reversals. At the root all
cards have weight one. Use padded lists of public capacity and
sort by tags or record indices. For expansion, join the returned
gap rank, first output position and orientation to all its
children by a sorted scan. Each child obtains its new index
by a forward or reverse offset. A second sort gives the output
list. These operations and the compression by prefix counts cost
$\widetilde O(q)$ bounded-arity gates per node with ordinary
reversible sorting and arithmetic. Summing over the binary tree
costs $\widetilde O(n)$.

**Inverse algorithm.** Given the digits, compose the factors
on a balanced tree. A single factor on $[n]$ is a permutation
by translations and reversals on a constant number of integer
intervals. To form $f\circ h$, refine the image intervals of
$h$ by the domain breakpoints of $f$. Pulling these splits
back through $h$ cuts at most one interval per breakpoint.
The new pieces are again translations or reversals. A block
of $q$ consecutive factors therefore needs $O(q)$ pieces,
including its fixed outside interval. Merging the two partitions
and sorting the resulting pieces by their source endpoints
costs $\widetilde O(q)$ gates. Expand the root into the one-line
answer by a sorted scan over the $n$ source addresses.

Both computations are reversible with history retained,
copied output and reversed work. To replace the one-line
register by digits, XOR the forward result into a blank
register and XOR the inverse result into the original. No
data-dependent memory call is free. As a small check I
simulated the weighted-gap recursion and compared its output
by direct permutation multiplication on every $g\in S_n$
for $1\le n\le7$, all 5,913 inputs for each convention.

## 5. Consequence for restarting from the tower

Keep the orthogonal identity $A_i^\dagger A_j=\delta_{ij}I$,
the inexpensive whole-word conversion and the distinction between
a controlled move and a walk between representatives. A promising
test for any proposed bulk erasure is to group the range
projectors $A_i A_i^\dagger$ **before** constructing the
individual words. For a subset $J$, their sum is exactly
the hidden predicate $[g(m)\in J]$ on the corresponding
Fourier sectors. This follows by partitioning the permutation
basis into the same cosets as in §2. A single predicate is
already approachable by the [point lookup](../reductions/point-hook.md).
The demanding step is a joint phase for many image tests,
such as the [fixed alternating-mask reduction](../reductions/mask-phase.md).
Even perfect erasure at one level still leaves the repeated
linear moves. A useful new circuit has to affect several
levels in the same operation.
