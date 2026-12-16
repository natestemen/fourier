# A gate lower bound for thin coherent tiles

15 December 2026. This extends the [stripe argument](stripe-barrier.md)
to batches in which amplitudes from different histories really can
interfere. The conclusion is about a modular interface. No lower
bound for general QFT circuits is inferred.

**Claim.** Let $t=dr$ and let $r$ tend to infinity through multiples
of a fixed even integer chosen below. Assume $d^2\log t=o(t)$.
There are positive run lengths on a $t\times t$ mixed rectangle
of ambient size $n=\Theta(t^2)$ for which every implementation of
the following kind costs
$$
              \Omega(t^3/d^2)=\Omega(n^{3/2}/d^2)
$$
bounded-arity gates. This holds separately for open growth grids
and for panel exchanges.

* Split any linear extension of the cell order into consecutive
  batches, none containing a contiguous $(d+1)\times(d+1)$ square.
  The schedule and grouping may depend on the hard run lengths.
* Each batch must implement its signed frontier unitary on all
  legal input labels for those lengths and endpoints, with clean
  isometry error less than one. Use injective computational basis
  encodings. No restriction is placed on how it acts internally.

For fixed $d$ this rules out a power saving from tiles with either
side bounded by $d$, even if that side changes from tile to tile.
It also rules out saving a fixed power with $d=t^{o(1)}$. This
requires **arbitrary ordered positive run lengths**. The example
intersperses long runs with one-box runs. An algorithm guaranteed
only on prescribed carrier seeds, sorted margins or just the
globally reachable inputs need not solve it. The equal-length
[stripe obstruction](stripe-barrier.md) has a different scope.

## 1. A well-mixed subgrid with positive spacers

Use the construction of [§§1–3 of the stripe proof](stripe-barrier.md)
with $L=Ct$, $m=L/2$, $D=2B$, $R=L+t$ and
$\lambda_i=t+1+D(L-i)$ for $1\le i\le L$.
On each axis the runs at zero-based indices $0,d,\dots,(r-1)d$
have length $m$, and all others have length one. Call the $r^2$
crossings of two long runs marked. The grid goes from $\lambda$
back to $\lambda$. The panel goes from $\lambda$ to
$\lambda+(r^L)+2(t-r)e_1$, with $e_1$ adding to row one.
There are at most $R$ physical rows, and the middle-half row-gap
bound used in the stripe proof is unchanged.

We need the following uniform estimate. For any fixed $\xi>0$
choose $B,C$ sufficiently large. Write $p_i$ for the fraction of
legal input labels at the cut just before a marked cell $i$ that
fail its pattern test in the stripe proof. Then for every schedule
$$
       \sum_{i\ {\rm marked}} p_i\le \xi r^2.                  \tag{1}
$$
At every other input of that cell, each outgoing amplitude has
modulus at most $\exp(-c_1 L/2)$ for a fixed $c_1>0$ by the
two minor estimates there.

Here are the changes needed for (1). On the $R$ rows keep the
fair bits for long V and the geometric law for long H. Give each
one-box step probability $1/2$ of being empty and $1/(2R)$ of
using each of the $R$ rows. The probability of each increment
vector is a fixed constant times $\rho^{\text{number of boxes}}$
on its support. The rates $\rho$ are $1,1/3,1/R$, respectively.
Give a pending hit independently the odds $\rho_i\rho_j$ of its
two incident steps. A hit lowers both required sizes by one.
Thus all legal records at a given cut have the same probability.

As before, the number of legal labels is constant across cuts.
At the initial frontier choose no hits and the balanced blocks of
$B$ long steps per sign. On the panel put all intervening one-box
increments in the first row. In the grid remove and restore them
in the last row. These changes only increase the relevant row
gap from its value without spacers, and the last row stays
positive. This gives at least
$$
 \left(\frac{(a_V a_H)^L}{(Bm+1)^{2B}}\right)^{r/B}
$$
labels, with $a_V,a_H$ as in the stripe proof. Multiplying by
the common record probability at any cut proves
$$
 -\log\Pr(\text{legal}) \ \le\
 O\left(\frac{\log B}{B}rL+rt+r\log(Bm+1)+t\log(2R)
                    +r^2+t^2/R\right).
$$
Here $rt$ pays for extra rows on the long steps, $t\log(2R)$ for
the one-box choices and the last two terms for the no-hit factors
on marked and other cells. First choose $B$, then $C$, then large
$t$. This cost is at most $\eta rL$ for any prescribed $\eta>0$,
since $d\log t=o(t)$.

Only $2r-1$ anti-diagonals contain marked cells. Within any one,
before conditioning, the bad events for these cells are independent
with probability at most $e^{-c_0 L}$ each, for the same absolute
$c_0$ as before. The conditional chance of at least $\xi r/4$
bad cells is at most $2^r\exp((\eta-c_0\xi/4)rL)$. Choosing
$\eta<c_0\xi/8$ gives (1) in the anti-diagonal order. Commuting
incomparable adjacent crossings preserves each marked input
marginal, hence proves (1) in all orders.

## 2. How many histories can meet?

Take a batch with $s$ marked cells and $u$ other cells. At fixed
input and output labels the number of histories is at most
$$
                  (R+1)^{2ds+u}.                            \tag{2}
$$
To see this, describe a history by its written vertices. At an
unmarked crossing, once the preceding vertices are known, the new
shape differs by at most one box from one of the exterior neighbors.
There are at most $R+1$ choices, including an empty increment.

A cell $(i,j)$ writes the southeast vertex $(i+1,j+1)$. At a
marked cell follow successive writes at the same frontier position
to the last such write in the batch, at cell $(i+k,j+k)$. All
intervening cells of the square occur in the batch by order
convexity. Thus $0\le k<d$, and the last shape is part of the
fixed output. A monotone lattice path between the two southeast
vertices crosses $k$ subsequent rows and $k$ subsequent columns.
All are one-box runs. Each edge adds or removes at most one box,
even when a pending hit uses that box. The full history supplies
such a path, so the original written shape has at most
$(R+1)^{2k}$ possible values given the last one. These bounds can
be multiplied in processing order. All consumed bits are fixed
at entry. Summing the logarithm of (2) over all batches gives
$$
       O((dr^2+t^2)\log(R+1))=o(Lr^2).
                                                               \tag{3}
$$
This is the place where the thickness restriction matters.

## 3. Removing histories with many bad cells coherently

Counting paths alone would leave the possibility that rare,
badly mixed histories add constructively. We use a Fourier filter
on the bad-input count. This is a proof device with no physical
gate cost.

In a batch with $s>0$ marked cells, multiply the inputs failing
each marked pattern test by $z=e^{i\theta}$ just before that cell.
Write the resulting unitary as $U(z)=\sum_{j=0}^s z^j U_j$.
Coefficient $U_j$ sums histories with exactly $j$ failures.
Let $N$ be the legal dimension and use normalized Frobenius norm
$\|A\|_*=\|A\|_F/\sqrt N$. A changed cell differs from its
original unitary in this norm by $|1-z|\sqrt{p_i}$. Telescoping
between unitary prefixes and suffixes and applying Cauchy–Schwarz
gives
$$
 \|U(z)-U(1)\|_* \le |1-z|s\sqrt{\bar p},\qquad
 \bar p=s^{-1}\sum_{i\ {\rm marked\ in\ batch}}p_i .
$$
Let $M=\lfloor s/4\rfloor+1$, $D(z)=\sum_{h=0}^{M-1}z^h$ and
average $U(z)$ with the nonnegative weight
$K(z)=|D(z)|^4/\int |D|^4$ under normalized circle measure.
The average $V$ retains only $j\le2(M-1)\le s/2$ and each
coefficient multiplier has modulus at most one. The triangular
coefficients of $D^2$ have sum of squares $(2M^3+M)/3$ and
their first differences, including both ends, have sum of squares
$2M$. Therefore
$$
 \int |1-z|^2 K(z)=\frac{2M}{(2M^3+M)/3}\le 3/M^2,\qquad
 \|V-U(1)\|_* \le 4\sqrt{3\bar p}.                          \tag{4}
$$
This comparison uses only the uniform marginal counts. It never
interprets squared individual history amplitudes as the quantum
output probabilities of a fused square.

Every surviving path has at least $s/2$ well-mixed marked cells.
By (2),
$$
       \max_{a,b}|V_{ab}|
          \le (R+1)^{2ds+u}\exp(-c_1 Ls/4).                 \tag{5}
$$

## 4. Cost

Use $\xi=2^{-16}$ in (1). Batches with $\bar p>2^{-12}$
cover at most $r^2/16$ marked cells. By (3), those with
$(2ds+u)\log(R+1)>c_1 Ls/8$ cover $o(r^2)$ more.
For each remaining batch with $s>0$, (4) gives a basis column
on which the true unitary and $V$ differ in Euclidean norm by
less than $1/8$. On that column (5) bounds every entry of $V$
by $\exp(-c_1 Ls/8)$.

A circuit with clean error below one has overlap greater than
$1/2$ in modulus with the true column, hence greater than $3/8$
with the filtered column. With $g$ gates of arity at most $a$,
its support from a basis input has size at most $2^{ag}$. By
Cauchy–Schwarz the latter overlap is at most
$2^{ag/2}\exp(-c_1 Ls/8)$. This forces $\Omega(Ls)$ gates.
Summing gives $\Omega(Lr^2)$ as claimed.

The [small diagnostics](../../../tests/test_fused_frontier.py) check the
filter coefficients, compare polynomial filtering with integration
at roots of unity, and exhibit interference with positive one-box
spacers in both problems. They are checks on the ingredients.
The asymptotic argument and its interface assumptions above carry
the lower bound.
