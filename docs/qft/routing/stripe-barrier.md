# Why fusing whole rows still costs three halves

15 December 2026. Research argument for two **restricted** architectures
in the [band grid](band-grid.md) and [panel routing](band-routing.md).
The [single-layer example](mixing-grid.md) already rules out making
the individual cells cheap by sharing the corner table. Here a circuit
may fuse **arbitrarily many causally successive cells**, including a
whole row or a whole column.

**Claim.** On a family with $n=\Theta(r^2)$, both problems require
$\Omega(r^3)=\Omega(n^{3/2})$ bounded-arity gates under the following
interface. Partition a fixed legal ordering of the $r\times r$ crossings
into consecutive batches. Inside a batch, no two cells write the same
middle vertex position on the frontier. Each batch must implement its
ideal signed-frontier map on the **whole legal sector**, at clean
isometry error less than one. Incoming and outgoing labels use arbitrary
injective computational-basis encodings. The circuit can jointly
synthesize the entire batch, with unrestricted connectivity and clean
ancillas.

With zero-based coordinates from the northwest, the written position
is $r-i+j$ in both problems. This permits a whole stripe, a simultaneous
wavefront, and a bent staircase that never writes a position twice.
Two writes to the same position require two cells $(i,j),(i+k,j+k)$
with $k>0$. In a consecutive batch of a linear extension, all cells
between them must also be present. Equivalently these batches contain
no $2\times2$ square.

This leaves open unrestricted circuits, a different basis or persistent
quantum work across batches, and the specific lower-dimensional
subspaces selected by irrep seeding. The last distinction matters.
The construction uses the full space of signed chains with fixed
outer endpoints. It need not lie in one specified copy of a band
irrep. No conclusion about an unrestricted lower bound above
$\Omega(n\log n)$ follows.

With arbitrary ordered positive run lengths, the
[thin-tile extension](thin-tiles.md) also covers batches
containing many interfering squares, provided their thickness
is bounded. The proof below uses equal run lengths.

## 1. A high-entropy family of frontiers

Take large fixed even integers $B,C$ and let $r$ tend to infinity
through multiples of $B$. Put $L=Cr$, $m=L/2$, $D=2B$ and
$$
 \lambda_i=r+1+D(L-i)\quad (1\le i\le L).
$$
Use $r$ vertical (V) runs and $r$ horizontal (H) runs of length $m$.
There are two versions.

* **Panel.** A growing chain goes from $\lambda$ to
  $\lambda+(r^L)$, initially in order $V^r H^r$. Stably exchange
  the two groups via the [mixed exchange](../induction/two-dimensional.md).
  The ambient size is $|\lambda|+2rm$.
* **Grid.** The open frontier goes from $\lambda$ back to
  $\lambda$. V steps remove vertical strips, H steps add horizontal
  strips. There is one pending bit per unprocessed cell. Each step
  has strip size $m$ minus the pending hits incident to its run.
  Start with all V before all H. This is the last rectangle of a
  size $|\lambda|+rm$ grid with no still-pending outside hits on its runs,
  and arbitrary fixed straight exterior paths to $\lambda$.
  Use the [opposite-character window](../induction/exterior-lemma.md).
  Each crossing consumes its pending bit. The count of remaining
  hits is part of the current label, never a saved input history.

In both cases every legal frontier has at most $R=L+r$ physical
rows. Each H step can introduce at most one new row. In the panel
the final endpoint bounds every shape. In the grid the shape area
is at most $|\lambda|+rm$. In particular every shape has area
$O_B(L^2)$, so the sum of successive row gaps in the middle half of
the first $L$ rows is $O_B(L)$, even if the first row is very long.

Consider a **classical diagnostic ensemble**. Choose a uniform legal
chain and pending bits at the initial frontier. At every crossing
sample the next label by squared absolute matrix elements. Each
transition is doubly stochastic by the unitary cell or exchange
identity. The ensemble is therefore uniform on legal labels at every
cut, with the same cardinality $N$. For now this is just a counting
device. We use it to bound coherent circuits only in §4.

### Comparison with independent increments

Pad to $R$ rows. For every step and physical row draw independent
increments of the following laws. Read V with the appropriate direction.

* V uses a fair bit.
* H uses $\Pr(j)=(2/3)3^{-j}$ for $j\ge0$.
* In the grid draw each still pending bit independently with
  probability $1/4$ of a hit.

Let $U$ be the number of unprocessed cells, or zero for panels,
and $Z$ the number of pending hits. A valid record uniquely encodes
a frontier. For the grid, the total H increment is $rm-Z$.
The probability of each valid record is exactly
$$
 2^{-rR}(2/3)^{rR}3^{-(rm-Z)}(3/4)^U3^{-Z}
       = 3^{-rR-rm}(3/4)^U .
$$
The panel has the same expression with $U=Z=0$.
Thus conditioning on legality gives the uniform ensemble.

For every fixed $\eta>0$, choosing $B$, then $C$, large enough gives
$$
             \Pr(\text{legal at a given cut})\ge e^{-\eta rL}
             \tag{1}
$$
for all sufficiently large $r$, uniformly in the cut. Here are the
counting details. Lower-bound $N$ on the initial frontier with no
hits. Group each sign into blocks of $B$ steps. In each block require
each of the $L$ rows to get a total of $B/2$ increments and each
step to get $m$. The per-row choices before imposing step totals are
$$
       a_V=\binom B{B/2}, \qquad a_H=\binom{3B/2-1}{B/2}.
$$
Within the block the gap between successive rows stays at least
$D-B/2$. Each H step adds at most $B/2$ in a row, so the horizontal
strip test holds. All rows stay positive and the prescribed
endpoints are reached.

Balanced step totals maximize the number of assignments. To see it,
fix every column except two in the array of row increments. For H,
the choices at row $i$ with residual $s_i$ have generating polynomial
$1+x+\cdots+x^{s_i}$ for the first of the two columns. For V the
options are $1$, $1+x$ or $x$. The product has symmetric unimodal
coefficients, since convolution with a uniform interval preserves
symmetric unimodality (decompose each sequence into nonnegative
centered intervals). Smoothing two unequal totals toward their
average cannot decrease the coefficient. Repeating gives the claim.
There are at most $(Bm+1)^B$ total vectors, hence
$$
 N\ge \left(\frac{(a_V a_H)^L}{(Bm+1)^{2B}}\right)^{r/B}.
$$
By Stirling, $B^{-1}\log(a_V a_H)=\tfrac32\log3-O(\log B/B)$.
Multiplying by the common probability above loses at most
$O(r^2)+O(r\log(Br))$ additionally in the log. This proves (1).

## 2. What makes a cell spread its amplitude

Use disjoint consecutive groups of rows in the middle half of
$[1,L]$. The patterns below concern just the two incident steps,
in top-to-bottom row order.

| Problem | V increments | H increments |
|---|---|---|
| Panel | $(0,1,0,0,0)$ | $(0,0,0,1,0)$ |
| Grid | $(1,0,1)$ | $(1,0,0)$ |

In the panel, blank rows isolate two singleton ribbon components.
Their low endpoints $y_-<y_+$ are consecutive in the component list,
one selected and the other unselected. The intervening row node
$x=y_-+1$ is adjacent to both. In the grid write the valley as
$R'=\kappa+V$, $S'=\kappa+H$ and let the three lengths of $\kappa$
be $a\ge b\ge c$ starting at one-based row $i$. Since $R'$ is a
partition, $b\ge c+1$. The local nodes in decreasing order satisfy
$$
 x_i=a+2-i>y_i=a+1-i>x_{i+1}=b-i>y_{i+1}=b-1-i>
 x_{i+2}=y_{i+2}=c-1-i.
$$
The middle two column nodes and their intervening row survive
cancellation, one column occupied and one empty. This remains true
with a star elsewhere.

Call a cell **good** if its increments have at least $\alpha L$
patterns, for a sufficiently small absolute $\alpha>0$.
By the row-gap sum, at least $\alpha L/2$ of them have both
distances at most a fixed $G=O_B(1/\alpha)$, taking $G$ large
enough. Indeed each distance is at most the sum of row gaps in
its group plus a fixed constant. The groups are disjoint.

Write $A$ for the free orthogonal matrix and $P$ for the occupied
input columns. For each of these distinct row nodes the
[adjacent residue inequality](mixing-grid.md) gives
$$
 d_0\le p_x=\sum_{y\in P}|A_{xy}|^2\le 1-d_0,
       \qquad d_0=(1+G)^{-2}.
$$
For any output $Q$, Hadamard bounds its probability by
$\prod_{x\in Q}p_x$. The complementary minor identity for an
orthogonal matrix also bounds it by $\prod_{x\notin Q}(1-p_x)$.
One of these products uses at least half the good rows. Every
output of a good cell therefore has probability at most
$$
             (1-d_0)^{\alpha L/4}=e^{-c_1 L},\qquad c_1>0.      \tag{2}
$$
This complementary-minor step prevents an output from avoiding
the estimate by omitting the well-mixed rows.

## 3. Almost all crossings are good on average

At a fixed cut under the independent comparison law, each pattern
has a fixed positive probability. Disjoint groups are independent.
A binomial lower-tail bound therefore makes a given cell bad with
probability at most $e^{-c_0 L}$ for some absolute $c_0>0$.
Distinct cells along one available anti-diagonal use disjoint pairs
of steps, so **before conditioning** these bad events are independent.
The conditioning uses only (1), once for the entire anti-diagonal.

Take $\eta<c_0/1024$. The chance under the uniform legal law that
at least $r/512$ cells on one anti-diagonal are bad is at most
$$
      e^{\eta rL}2^r e^{-c_0 rL/512}=o(1).
$$
Exposing the anti-diagonals in order gives fewer than $r^2/128$
bad cells in expectation for large $r$. This sum holds for every
legal schedule. Two orders differ by interchanging incomparable
neighbors. Such swaps act on separate middle positions and use
preserved adjacent shapes, with different incident runs and hits.
Moving one past the other preserves both local input marginals.
Equivalently their stochastic transitions commute and leave each
other's pattern predicates unchanged.

## 4. Where coherent interference enters

Fix a batch of $s$ crossings with distinct middle positions and
condition on its starting basis label. Every shape newly written
by a crossing survives to the outgoing frontier. All hits consumed
were fixed at entry. Hence each output has **at most one internal
history**. Its quantum probability is the product of the local
probabilities. The diagnostic process in §1 now gives the exact
output law for that basis input, regardless of the physical circuit
used inside the batch.

Call a batch regular if its expected number of bad cells under the
uniform starting ensemble is at most $s/16$. By §3 the regular
batches cover at least $7r^2/8$ cells. For each regular batch
there is an input basis state with probability at most $1/8$ of
seeing more than $s/2$ bad cells, by averaging and Markov's inequality.
All other histories on that input have probability at most
$e^{-c_1 Ls/2}$ by (2). The ideal probability on any $d$ output
basis strings is therefore at most
$$
             1/8+d e^{-c_1 Ls/2}.
$$
An $a$-qubit-gate circuit using $g$ gates from a computational-basis
input supports at most $2^{ag}$ strings. Clean vector error below
one requires overlap greater than $1/2$, so that support must
capture more than $1/4$ of the target probability. Thus
$ag\log 2\ge c_1 Ls/2-\log 8$. Summing over regular batches
proves the claim. The argument needs no accuracy assumption on
individual crossings **inside** a batch.

The quantifier on the full signed sector is essential. The hard
input can differ by batch. The argument cannot multiply gate costs
inside an arbitrary final-only QFT implementation.

## 5. Allowing a small fraction of hidden vertices

The obstruction even tolerates limited interference. In a consecutive
batch of size $s$, mark every write except the last at each position.
Let $h$ be their count. The marked cells form an order ideal within
the batch. If $(i,j)$ is marked, the batch also includes $(i+1,j+1)$
by order convexity. For any earlier comparable $(a,b)$ in the batch,
$(a+1,b+1)$ lies between $(a,b)$ and $(i+1,j+1)$ and is in the
batch. Thus $(a,b)$ is marked too. Reorder the batch as a prefix
$W$ of marked cells followed by a suffix $V$ of $s'=s-h$ cells
with distinct write positions. Commuting incomparable cells does
not affect the ideal unitary.

Suppose $h\le\zeta s$ for a sufficiently small fixed $\zeta$ in
every batch. Use §4's regularity test on just the suffixes.
Regular suffixes cover at least $(7/8-\zeta)r^2$ cells. Split the
matrix of a regular suffix into $V=G+E$ according to whether its
unique history has at least half good cells or fewer. This split
is entrywise. Then
$$
 \max_{ij}|G_{ij}|\le e^{-c_1 Ls'/4},\qquad
 \|E\|_F^2\le N/8.
$$
The second estimate averages the exceptional probabilities over
all starting basis labels, as in §4. By unitarity
$\|EW\|_F=\|E\|_F$, so some basis column of $EW$ has norm at
most $1/\sqrt 8$. Each prefix crossing has at most $2^{R+1}$
possible outputs at fixed inputs, by selecting a vertical strip
among at most $R$ rows. A column of $W$ therefore has Euclidean
norm one and 1-norm at most $2^{h(R+1)/2}$. This gives
$$
 \max_{ij}|(GW)_{ij}|\le 2^{h(R+1)/2} e^{-c_1 Ls'/4}.
$$
For instance take $\zeta\le\min(1/4,c_1/(32\log 2))$, using
$R+1\le 2L$ for large $r$. The last display is exponentially
small in $Ls$. On the selected column a circuit of clean error
less than one needs overlap greater than $1/2$. At most
$1/\sqrt8$ can come from $EW$. The same support argument therefore
gives $\Omega(Ls)$ gates per regular batch. This allows a fixed
positive fraction of repeated positions, possibly with a very
small constant. It does not cover an unrestricted tiling by squares.

## 6. First point of failure of the unique-history argument

The [dense diagnostic](../../../experiments/fused_frontier.py) compares
squaring the fused matrix with multiplying the squared local
matrices. With one-box runs, initial shape $(2,1)$, and a
$2\times2$ rectangle, the middle position is written twice.
Two histories can meet. For the panel ending at $(4,3)$ the
largest entrywise probability difference is about $0.04938$.
For the grid ending at $(2,1)$ it is about $0.01852$. This is
interference already in the smallest square. It does not by itself
give a faster implementation.

[Tests](../../../tests/test_fused_frontier.py) check both stripe directions,
the first hidden vertex, equality of the local distributions for
three schedules and the two patterns with surrounding rows. Run

    .venv/bin/python -m experiments.fused_frontier
    .venv/bin/python -m pytest -q tests/test_fused_frontier.py tests/test_mixing_grid.py
