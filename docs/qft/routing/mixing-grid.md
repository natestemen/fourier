# A balanced signed grid with exponentially spread columns

The [large-list example](grid-obstruction.md) counts records.
Here the probability distribution itself forces a linear gate count
per independently implemented cell. The result also applies when
all currently available corners are processed by one circuit.

**Claim.** There are opposite-sign grids of size $n=\Theta(m^2)$
with an $m\times m$ square of ordinary star-capable cells of degree
$m$. At each of those cells there is a legal computational-basis
input on which every output probability is at most
$(15/16)^{m-3}$. A circuit assembled from separately correct
cell layers on the unrestricted signed frontier therefore costs
$\Omega(m^3)=\Omega(n^{3/2})$ bounded-arity gates, including at
fixed clean error $\delta<1$ per layer.

This is a restriction on the interfaces. Each layer must handle
every legal compressed frontier with these run lengths, with a
computational-basis encoding of the labels and initially clean
scratch. The result allows arbitrary connectivity, encoding choices
and joint synthesis of the disjoint cells of a layer. It leaves open
circuits that carry a different basis across layers, fuse dependent
cells, or work only on a particular seeded representation subspace.
It gives no unrestricted lower bound for the full QFT.

## One entry of the interlacing matrix

For any strictly interlacing lists $X,Y$ and ordinary adjacent
opposite-type sites $x\in X,y\in Y$ of integer gap $g$, the
[residue formula](../compiler/exterior-mass-compiler.md) gives
$$
 |A_{xy}|^2 =
 \prod_{x'\ne x}\frac{|x'-y|}{|x'-x|}
 \prod_{y'\ne y}\frac{|y'-x|}{|y'-y|}
 \ \ge\ \frac{1}{(g+1)^2}.
$$
Indeed, move outwards from the pair on either side. At distance
$a$ from the nearer endpoint the successive factors alternate
between $a/(a+g)$ and $(a+g)/a$, beginning with the former if
that side is nonempty. Each factor below one after the first is
compensated by its nearer predecessor. The first is at least
$1/(g+1)$. Both square interlacing and the extra star column obey
this argument.

## A single legal history

Choose $m\ge4$. Let $\Gamma$ have $m$ equal rows of length $10m$
and $2m$ further rows of lengths $5m-2,5m-4,\ldots,m$.
The vertical run lengths are $\Gamma'$ followed by $2m$ copies
of $m$, and the horizontal ones are $\Gamma$ followed by the
same suffix. Both lists are nonincreasing. Each sums to
$$
 n=|\Gamma|+2m^2=18m^2-2m.
$$
Use the Ferrers table $[i\le\Gamma_j]$ on the initial runs,
zero cross bands, and the following table on the final $2m$ runs
on both axes, where $J$ is the $m\times m$ all-ones matrix.
$$
 \begin{pmatrix}0&J\\J&0\end{pmatrix}
$$
These are the desired margins. Use the restricted Ferrers shape
on northwest prefixes, with the prefix lengths clamped across
the cross bands as in [the earlier construction](grid-obstruction.md).

Within the last $2m\times2m$ square let $s$ count the hits in the
prefix of this square. Assign shape $\Lambda_s$, starting from
$\Lambda_0=\Gamma$. Number the tail rows $1,\ldots,2m$ from the top
of the tail. Add boxes one at a time in the repeating order
$$
 1,3,\ldots,2m-1,\quad 2,4,\ldots,2m .
$$
Over $2m^2$ additions each tail row grows by $m$. At every prefix
the tail lengths differ from their initial lengths by either the
number of completed cycles or one more. Consecutive differences
are therefore between one and three. The top plateau remains
separated. Every segment of at most $m$ additions uses distinct
rows. It also uses distinct columns, since its added boxes are
at the ends of different strictly decreasing tail rows in the
final shape of that segment. Each grid edge adds at most $m$
boxes and is a legal strip of either sign. The four local shapes
at each cell have the correct lengths, since the cross difference
of the prefix counts equals the table entry. After tie cancellation
the [window formula](../induction/exterior-lemma.md) is a Cauchy minor,
possibly with one constant column. It is nonzero by the Cauchy
determinant formula, taking one pole to infinity for a star.

## Every column under test is spread out

Throughout the southeast $m\times m$ square the unprocessed hit
at each cell is zero on the chosen history. The incident runs
have both received all $m$ of their hits. In the notation of
the [signed-grid construction](band-grid.md), at each such
cell
$$
 \kappa=\Lambda_{s-m},\qquad R=S=\Lambda_s,\qquad
 T=\Lambda_{s+m}
$$
for an $s$ divisible by $m$. The input selects the $m$ removable
tail contents added in the last half-cycle, alternately occupied
in increasing content order. No star is selected. The **map**
includes the star, since another legal input can have a pending hit.

Write $y_1<\cdots<y_{2m}$ for the tail removable contents.
Consecutive gaps lie between two and four. There are $2m+1$
removable sites including the upper plateau and $2m+2$ addable
sites including the new bottom row. There are no forced sites.
For $1\le i<2m$, the addable site $x_i=y_i+1$ lies between
$y_i$ and $y_{i+1}$ with gaps one and at most three. One of
those two input columns is unoccupied and has squared entry at
least $1/16$ by the preceding inequality. Orthogonality therefore
gives squared norm at most $15/16$ for row $x_i$ restricted to
the occupied columns $P$.

At most three rows escape this estimate. For any output subset
$Q$ of size $m$, Hadamard's inequality now gives
$$
 \Pr(Q)=|\det A[Q,P]|^2\le (15/16)^{m-3}.
$$
Cofactor or basis signs do not change it. This estimate concerns
all outgoing labels on the given input, independently of the
probability of following the specified history.

## Gate count and its scope

Fix any public topological schedule of layers of available grid
corners. At the entrance to each layer use the legal frontier
specified by the history, including its pending bits. This is
a separate input witness for each layer. The layer preserves
the neighboring vertices and changes distinct middle vertices.
Its output probabilities factor on this input. If $r$ tested
cells occur in the layer then the maximum probability of any
complete output label is at most $(15/16)^{r(m-3)}$.

With at most $a$ qubits per gate, the support of a basis input
after $G$ gates is at most $2^{aG}$. A normalized vector on that
support has squared overlap at most
$2^{aG}(15/16)^{r(m-3)}$ with the ideal output. Clean vector
error $\delta<1$ requires overlap at least $1-\delta^2/2$.
Hence every layer with $r>0$ obeys
$$
 aG\ge r(m-3)\log_2(16/15)+2\log_2(1-\delta^2/2).
$$
There are at most $m^2$ layers with a tested cell, and the sum
of their $r$'s is $m^2$. Summing gives the claim. In particular
sharing a lookup or an arithmetic circuit across one antidiagonal
does not remove the exponent in this architecture.

This argument requires the layerwise accuracy promise. The legal
history by itself gives no lower bound on the probability of its
trajectory in the final Fourier transform. Destructive interference
and correlated seed restrictions are both compatible with this
calculation. Nor can one multiply these one-step probability bounds
down a dependent stripe unless the conditional later columns are
also controlled.

The [exact checks](../../../tests/test_mixing_grid.py) verify the margins,
frontiers, strict interlacing, residue inequalities, and small
degree-$m$ output probabilities.
