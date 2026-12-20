# How many sites must a Hecke pattern see?

The [uniform Hecke flow](hecke-uniform.md) implements
$W(t)=F_n(0)^T F_n(t)$ for $|t|\le c/n$ by simulating a sum of
low-order patterns on position subsets. Can a different fit of
those pattern coefficients follow the same path much farther?
There is a restriction even on the **uniform permutation state**
$u=(n!)^{-1/2}\sum_g |g\rangle$.

Use the left logarithmic evolution equation $W'=G W$ with
$G=W'W^T$. A pattern of order $r$ is an arbitrary matrix on
relative permutations of $r$ entries, inserted on **every**
$r$-set of positions and summed, as in
[the marked calculation](hecke-packets.md#1-pattern-operators-and-marked-pairs).
Its matrix may depend freely on $n,t$. Let $A$ be any linear
combination of patterns of orders at most $R$. No bound on
coefficients, circuit cost or number of terms is needed. For
$0<|t|\le1$, $n|t|\ge 5$,
$$
       \|(A-tG(t))u\|\le 1/32
              \quad\Longrightarrow\quad
                \boxed{R=\Omega(\sqrt{n|t|})}.               \tag{1}
$$
The scaling $tG$ is the speed in logarithmic time. In particular
at $|t|=n^{-1+\alpha}$ for fixed $0<\alpha\le1$ a polylogarithmic
arity fit fails at constant error. Fitting each scale anew, even
by a nonanalytic procedure, does not avoid (1).

## 1. Measure a prefix fluctuation of the exact velocity

Let $P_d$ project onto invariance under right permutations of the
first $d$ positions, $1\le d\le n$, with $P_1=I$. This is the
ordinary prefix of shape $(d)$. Write
$$
 v(t)=W(t)^T u,\qquad v_g(t)=\frac{e^{t\,\operatorname{inv}(g)}}
                                      {\sqrt{Z_n(t)}} .
$$
The second equality is the trivial row of the [Hecke matrix](hecke-barrier.md#1-basis-trace-and-conventions),
with $Z_n$ the sum of the squared numerators. Thus
$v'=(\operatorname{inv}-\mathbb E_t\operatorname{inv})v$
where the expectation uses the squared entries. Also
$W v'=-G u$.

The projector $Q_d(t)=W(t)^T P_d W(t)$ is the joint positive
line condition for all the first $d-1$ Hecke generators,
with eigenvalues $e^t$ in the uncentered convention. Indeed
the Young prefix label $(d)$ is the same coordinate projector
for both Fourier matrices. The positive line in each permutation
fiber has weights $e^{t\,\operatorname{inv}_{[d]}}$, by the
adjacent two-entry relation, and there is just one such line
by connectivity. There are $n!/d!$ fibers, one for each fixed
suffix with the remaining values available for the prefix.
This also gives the rank of $P_d$, so there are no further
positive vectors.

Fixing this suffix fixes all contributions to the inversion
count except the internal inversions of the prefix. Consequently
$Q_d v'$ replaces the centered score by its conditional mean,
and
$$
 \|(I-P_d)G u\|^2=\|(I-Q_d)v'\|^2
          =\operatorname{Var}_{t,d}(\operatorname{inv})
          =\tfrac14(\log Z_d(t))'' .
$$
The last variance uses just a length-$d$ permutation. Insert
the largest value in each possible position to get
$Z_d/Z_{d-1}=\sum_{i=0}^{d-1}e^{2ti}
=e^{(d-1)t}\sinh(dt)/\sinh(t)$. The successive differences
therefore have the exact law
$$
 \|(P_{d-1}-P_d)tG(t)u\|^2
 =\frac14\big(g(|t|)-g(d|t|)\big),\qquad
 g(x)=\left(\frac{x}{\sinh x}\right)^2,\quad d\ge2 .           \tag{2}
$$
At $d=1$ use zero on both sides. Each squared norm is at most
$1/4$. The individual increments avoid a loss growing with $n$
when testing an approximate generator.

## 2. A polynomial test for arbitrary pattern sums

In word coordinates $\sqrt{n!}(A u)(w)$ is a sum of functions
$f_r$ of relative ranks on $r$-subsets of positions. These are
the local matrix row sums. For a fixed $k$-subset of the first
$d$ positions and an $(r-k)$-subset of the suffix, average
over the permutations of the first $k$ arguments of $f_r$.
Call the resulting function $f_{r,k}$. Then
$\sqrt{n!}(P_d A u)(w)$ is the sum over the same subsets,
using $f_{r,k}$. To see this, fix the suffix subset first.
An ordered sample of $k$ prefix entries under the group average
is uniform without replacement. The number of prefix choices
already in the sum cancels the divisor $\binom dk$. Only the
average over their order remains.

Square and average over a uniform permutation. For a pair of
subset terms of sizes $r,s$, classify their union by its size
$v$, the number $j$ of its positions in the prefix, and the
ranks belonging to each term within the union. The relative
value permutation on this union is uniform. The expected
product, with conjugation on the first term, is a constant
for this class. Its number of placements is
$$
                  \binom dj\binom{n-d}{v-j}.
$$
Thus $\|P_d A u\|^2$ is the restriction of a single real
polynomial of degree at most $2R$ to $d=0,\ldots,n$. Here
$P_0=I$ and the binomial polynomials take value zero when
there are too few places. In particular the sampled values
$$
                p(d)=\|(P_{d-1}-P_d)Au\|^2,\quad 1\le d\le n,
$$
are a polynomial of degree at most $2R$ by taking the first
difference of squared norms of the nested projections.
In fact for $R\ge1$ the two bounds improve to $2R-1$ and
$2R-2$ respectively. On disjoint subsets the relative orders
are independent. Their means are unchanged by prefix averaging,
so their total contribution is constant. All intersecting
terms use at most $2R-1$ sites.

## 3. Resolving the first few prefix sizes

Assume the approximation in (1). Then $p(1)=0$ and
$0\le p(d)\le (1/2+1/32)^2<1$ at all the integer samples.
Take $d_*=\lceil4/|t|\rceil\le n$. The decreasing function $g$
has $g(1)>0.7$ and $g(4)<0.03$. By (2) and the vector error,
$p(d_*)>1/8$. Hence $\sup_{[1,n]}|p'|\ge |t|/32$.

For completeness, the polynomial derivative estimate needed
here follows from interpolation. On $[-1,1]$ interpolate degree
$m$ at the $m+1$ points $x_j=\cos(j\pi/m)$. The derivatives
of the cardinal polynomials at 1 have signs $(-1)^j$ by the
product formula. Their absolute sum is the derivative there of
the interpolant of $(-1)^j$, namely $\cos(m\arccos x)$, hence
$m^2$. This bounds the endpoint derivative by $m^2$ times
the supremum. At an interior point use it as an endpoint of
the longer of the two subintervals. After rescaling,
$$
       \|p'\|_\infty\le \frac{4m^2}{n-1}\|p\|_\infty
                  \quad\text{on }[1,n].
$$
The degree-zero case already fails. If $m^2>(n-1)/4$ the
conclusion holds directly. Otherwise comparing a maximizer
with the nearest sample gives $\|p\|_\infty\le2$. Using
$m\le2R$ proves (1).

In particular a simulation certificate based on small integrated
generator error cannot traverse $[\tau,2\tau]\subseteq[5/n,1]$
with $R=o(\sqrt{n\tau})$. Its integrated norm error there
is at least $(\log 2)/32$. This statement concerns that error
certificate. Cancellations in the final propagator, explicitly
position-dependent coefficients, changes of coordinates and
other paths are outside the argument.

The [finite checks](../../../tests/test_hecke_arity.py) compare
(2) with differentiated Fourier matrices, verify the order
averaging, and check the polynomial test on arbitrary complex
local coefficients.
