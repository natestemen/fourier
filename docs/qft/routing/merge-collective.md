# Parallel rotations on sources with coherent collision repair

Consider the [signed flow](merge-flow.md) on all partial matchings
of $k$ marked sources and targets after the parity twist. The
ordinary spectator has size $p\ge k$. Write $s=\sqrt{k/p}$ for
the endpoint, and use the same variable along the path from zero.
The old flow variable is $t=s/\sqrt k$.

**Proposed improvement.** Put $L=2+\lceil\log_2((k+2)/\epsilon)\rceil$.
For $s\le (CL)^{-C}$ with a sufficiently large absolute $C$, the
compressed gate cost is
$$
  \boxed{\widetilde O\!\left(k(1+\sqrt{k}\,s+k s^4)\right)
             =\widetilde O(k+k^2/\sqrt p+k^4/p^2).}            \tag{1}
$$
Physical orbit conversion adds $\widetilde O(p+k)$. In particular
this gives quasilinear physical cost for **$p\ge k^{4/3}$**, improving
the [previous threshold](merge-local-flow.md) of $k^{5/3}$.
If $p\ge k^{4/3}$ and the small-$s$ condition fails then
$k\le(CL)^{6C}$, so the polynomial algorithm of the signed flow
suffices within logarithms. Cases here with $p<2k$ have bounded $k$.
The powers of logarithms can be large.

This handles all hole counts, all marked types and both carriers
with the same signs as the signed flow. In particular it moves
many disjoint edges at once. Two obstacles remain at $p=k$.
The leakage correction alone has scale $\sqrt k$ there, and
the small-parameter expansion of the remaining evolution loses
its guarantee. The rotations and the collision repair themselves
work for all $s\le1$.

## 1. Three collective generators

Let $A$ add any one legal edge with coefficient one. Let $N$ count
unmatched sources, called holes. Write $M$ for the sum over ways to
move a used target to an unused target, keeping its source fixed.
Define the skew generators
$$
  Y=(A-A^\dagger)/\sqrt k,\qquad Z=i(A+A^\dagger)/\sqrt k,\qquad
  X=\frac{i}{k}\left(D+\frac12\binom N2\right),\quad
  D=(k-N)I+M .                                                  \tag{2}
$$
Here and below $\binom N2=N(N-I)/2$. The first term in $D$ means
the occupied count. Each has a clean evolution for real time $a$
at cost
$$
                   \widetilde O(k(1+\sqrt k\,|a|)) .           \tag{3}
$$
Only bounded times are needed.

**Free rotations.** Store a blank $*$ or one target per source.
Allow duplicate targets temporarily. Write $P$ for the projector
onto valid partial injections and
$|u\rangle=k^{-1/2}\sum_j|j\rangle$ for the uniform target.
Lift $A/\sqrt k$ to $\sum_i |u\rangle\langle *|_i$ and $D/k$
to $\sum_i |u\rangle\langle u|_i$. Use the same diagonal function
of $N$ in the lift of $X$. Compression by $P$ gives exactly (2),
including the diagonal of $D/k$. The lifted unitaries are parallel
two-state rotations or phases per source, with a commuting global
count phase for $X$. A coherent time costs a scan and local
arithmetic, $\widetilde O(k)$ gates. No constraint checking is
required during such a rotation.

**Failure of the free rotation.** Even two blank sources can
create a duplicate target. Projecting at the end loses amplitude
and permits paths that left the legal space and came back. The
repair below cancels only transitions across its boundary.

For a lifted skew generator $K$ put $R=(I-P)KP$. Subtract
$R-R^\dagger$ from $K$. The resulting skew operator is a direct
sum across $P$, exactly implementing the projected evolution there.
Any illegal neighbor of a legal state has **one** repeated target
of multiplicity two. On an input with $r=k-h$ occupied sources
the counts for $R$ are

| Generator | Forward choices | Reverse choices | Entry magnitude |
|---|---:|---:|---:|
| $Y,Z$ | $hr$ | $2$ | $1/\sqrt k$ |
| $X$ | $r(r-1)$ | $2(h+1)$ | $1/k$ |

For the first line fill a blank by copying an occupied target.
In reverse blank either member of the pair. For the second line
copy a target onto a different occupied source. In reverse restore
one member to any unused target. Within each nonzero block the
operator norm is exactly the entry magnitude times the geometric
mean of the degrees. The row and column sum bound gives the
upper bound and the uniform vector attains it. The different
input ranks have orthogonal outputs for each generator.
In particular the maximum boundary norm is $\Theta(\sqrt k)$.

The same geometric mean is an achievable block normalization.
Prepare uniform choices on each side using sorted occurrence
lists and scans. A legal input and its illegal neighbor identify
both choices uniquely. Retain both words as the common record,
erase the choices, and separate invalid proposals by flags.
The overlap gives the required block including its common sign
or phase. Pad to a single $O(\sqrt k)$ scale for all ranks.
Simulate the correction in the interaction picture of the free
rotation, with the positive and negative directions included.
The [time-ordered series](../marks/mark-continuation.md#4-an-ordinary-copy-frame-on-any-skew-diagram)
takes $\widetilde O(1+\sqrt k\,|a|)$ such queries. Time derivatives
are polynomially bounded since $\|K\|=O(k)$. This proves (3).
The norm calculation is specific to this lift. It does not bound
the cost of the projected evolution by other methods.

## 2. The first correction is another collective commutator

Write $\mathcal G(s)=U'(s)U(s)^\dagger$ for the generator of the
desired rank polar in the new variable. At small $s$ its expansion
starts with
$$
                \mathcal G(s)=Y+s^2[X,Z]+O_k(s^3).             \tag{4}
$$
The coefficient identity holds before any approximation of the
spectral filter. Here $O_k$ denotes only a fixed-$k$ expansion.
The uniform cost argument in §3 will use a finite remainder.

Use $P_0=(A+A^\dagger)/\sqrt k$ and the [matching Hamiltonian](merge-flow.md#5-a-physical-filter).
If $S$ denotes the sum of endpoint moves on both sides and
exchanges of two occupied edges, set $R_2=(S-N(N+I)/2)/k$.
Then
$$
 \begin{aligned}
 H&=N+sP_0+s^2 R_2+O_k(s^3),\\
 B/\sqrt k&=Y+s^2Y_2+O_k(s^4),\qquad
 Y_2=(NA-A^\dagger N)/(2k^{3/2}).
 \end{aligned}
$$
The factor $1/\sqrt k$ on $B$ converts the time parameter.
Let $J=\operatorname{ad}_H$, with $\operatorname{ad}_H(W)=[H,W]$.
Since $[N,Y]=-P_0$, $[N,P_0]=-Y$ and $R_2$ preserves rank,
$$
 (J^2-I)B/\sqrt k=s^2\big(-2[R_2,P_0]+[P_0,[P_0,Y]]\big)
                                      +O_k(s^3).
$$
The linear term vanishes since $[P_0,Y]$ preserves rank.
Both displayed commutators change rank by one, so
$(J^2-I)^2 B/\sqrt k=O_k(s^3)$. In the filter
$f(J^2)$ with $f(z)=1/\sqrt z$ on the contributing gaps,
only $f(1)=1$ and $f'(1)=-1/2$ matter through degree two.
For fixed $k$ one can choose $f$ smooth and zero near zero,
then apply Taylor's formula at one with bounded divided remainder
on the spectrum. This is legitimate by the selection rule of the
signed flow. The quadratic coefficient is therefore
$$
              Y_2+[R_2,P_0]-\tfrac12[P_0,[P_0,Y]].
$$

To simplify it, let $C_s$ be the marked source transposition sum
and $M_s$ the sum of moves of one source to a blank. Compare an
edge deletion followed by addition with the reverse order.
Disjoint terms cancel and
$$
 [A,A^\dagger]=kI-N-N^2+M_s+M,\qquad
 kR_2-[A,A^\dagger]=C_s-D .
$$
Here $C_s$ consists of occupied exchanges, $M_s$, and the
$\binom N2$ swaps of two blanks. Since $C_s$ commutes with $P_0$,
$[P_0,Y]=-2[A,A^\dagger]/k$ and
$Y_2=-[\binom N2/(2k),P_0]$, the coefficient equals
$[X,Z]$, proving (4).

## 3. Implementing the correction without a large subtraction

Use the following product of five repaired collective rotations.
$$
 V(s)=e^{sY}e^{s^2 X}e^{s Z/3}e^{-s^2 X}e^{-s Z/3}.
$$
The last four factors have leading correction $s^3[X,Z]/3$,
hence $V'V^\dagger=Y+s^2[X,Z]+O_k(s^3)$. Put $U=V W$.
Then $W(0)=I$ and
$$
           W'=\mathcal R W,\qquad
 \mathcal R=V^\dagger\mathcal G V-V^\dagger V'.                  \tag{5}
$$
A direct difference of two normalized blocks here would still
pay for both large terms. Instead form the conjugations in (5)
**symbolically by degree** and only encode degrees three and above.
This avoids implementing any of the five rotations inside
the residual simulation.

Use the [Gaussian representation](merge-flow.md#6-gate-cost-and-precision)
of the gap filter. Integrate the conjugation of $B/\sqrt k$ by
$H$ for times $|\tau|\le C_0 L$, using a symmetric truncation
of the Gaussian and a cutoff of order $\sqrt L$ in the other
integral. Here $C_0$ and the cutoff constants may be increased
for any prescribed inverse-polynomial local tolerance
$\delta=(\epsilon/(k+2))^{c_0}$. The resulting continuous filter
has scalar error $O(\delta)$ on gaps of magnitude at least $1/2$
and the same precision for the derivative with respect to squared
gap at one. Differentiating near one only adds polynomial factors
to the Gaussian tail estimates, integrating the full Gaussian first
for the tail of the other variable. The $O((k+1)^3)$ distinct
eigenvalues make the operator error at most a polynomial times
$\delta$. The truncated filter is even, analytic in squared gap
near one. Thus the proof of (4) bounds the errors in all three
discarded degrees by a polynomial times $\delta$ as well.

Apply the [local expansion](merge-local-flow.md#2-counting-one-nested-commutator)
to the integrated conjugation and to each of the at most five
additional conjugations in $V^\dagger\mathcal G V$. For the second
term of (5), differentiate one rotation at a time. Conjugate
its generator, multiplied by the derivative of its scalar time,
by the later factors in the product. Thus every summand is built
from one initial operator and a fixed number of conjugations.

Here is the power count in the variable $s$. A term of $B/\sqrt k$
of degree $j$ starts with normalization at most $k s^j$ after
including its power of $s$. This follows from the assignment
count in the local expansion with $t=s/\sqrt k$. The same
initial bound holds up to constants for $Y,Z$ and $2sX$ since
the target move has three vertices and one edge on each boundary,
and the diagonal terms have at most two blank tests.
Write the occupied count as $kI-N$. A commutator insertion from
$e^{\pm sY}$ or $e^{\pm s Z/3}$ uses one normalized edge, and
increases the assignment exponent by at most $1/2$, canceled
by $1/\sqrt k$. For $e^{\pm s^2 X}$ a move or diagonal pair
costs at most one more power of $k$, canceled by $1/k$.
The conjugations by $N$ in the Gaussian calculation give phases
according to the net edge change, with no extra power. This
proves the same bound $k s^j$ per pattern up to scalar factors
and time integrals. The identity piece in $X$ commutes with
everything and cancels in the sum of derivatives.

Take $J_*=\lceil C_1 L\rceil$. Truncate the two binomial series
at $J_*$ as in the [finite remainder argument](merge-local-flow.md#3-why-the-truncated-expansion-is-both-accurate-and-cheap).
Expand the conjugations from innermost to outermost, retaining
at most $J_*$ commutators in each. When bounding any Duhamel
remainder, the unexpanded outside conjugations have norm one
on operators. The remainder already uses $J_*+1$ attachments
in its own conjugation. Including every earlier series, the
total degree to bound is $O(J_*^2)$. At degree $j$ there are
$O(j+1)$ fields of $O(\log(J_*+2))$ bits even after adding
the choice of conjugation. Time simplex volumes cost at most
$(1+C_0 L)^j$ and the Gaussian quadrature normalization is
polynomial in $L$. Hence the same count gives the majorant
$$
                    k (C_2 L)^{C_2}
                    \left((C_2 L)^{C_2}s\right)^j .            \tag{6}
$$
For small enough $s$ as stated in (1) the ratio is at most
$1/4$. All remainders and all full terms above degree $J_*$
are negligible at the chosen precision, increasing $C_1$ if
necessary. The retained degrees start at **three**, so their
total block scale is $\widetilde O(k s^3)$.

As in the [assignment circuit](merge-local-flow.md#4-coherent-implementation)
use padded descriptions and two-sided assignment proposals,
with an order and sampled times for each conjugation. It
suffices to compute the net edge change and the unit phases
on the abstract pattern. Approximate the normalized integrals
with a polynomial grid, since the phase frequencies are at
most polynomial in $J_*$. Use a common normalization majorant
at the endpoint $s$ throughout the evolution. Derivatives of
the resulting polynomial in the running variable are bounded
by a polynomial in $k,L$ using (6) with the derivative weights.
Take the skew part and simulate (5) by the time-ordered series.
Its cost is $\widetilde O(k(1+k s^4))$. At the end apply $V$
once using (3). The sum gives (1), with local tolerances divided
by polynomial bounds on the number of operations.

## 4. Check before simulating the residual

The [small matrix check](../../../tests/test_merge_collective.py)
uses [actual polar matrices](../../../experiments/merge_collective.py).
Here are operator errors at $k=4$ with just the indicated pulses,
before implementing (5).

| $s$ | $p$ | One pulse $e^{sY}$ | Five pulses $V$ |
|---:|---:|---:|---:|
| 0.05 | 1600 | 0.00005663 | 0.000001843 |
| 0.10 | 400 | 0.0004512 | 0.00002950 |
| 0.20 | 100 | 0.003552 | 0.0004726 |
| 0.50 | 16 | 0.05002 | 0.01839 |
| 1 | 4 | 0.3963 | 0.3626 |

The change in the small-$s$ leading power is visible. At balance
even these tiny examples need a further correction. For a
different collective construction that works at $p=k$ on any
fixed number of initial holes, see [reverse deletion](merge-fixed.md).
