# Simultaneously transporting the two extreme prefix chains

Let $W=F_n(0)^T F_n(t)$ in the [real Hecke convention](hecke-barrier.md).
The [three-letter obstruction](hecke-sign.md) tests the tangent
on the trivial input against a sign component. Here is an explicit
change of coordinates $B_n(t)$ that removes this test at **every
real parameter**. The cost on the entire permutation space is
$n\,\operatorname{polylog}((n+2)/\epsilon)$ bounded-arity gates
and qubits for clean operator error $\epsilon$, using a clipped
binary parameter as below.

Let $Q_d^\pm(t)$ be the two projectors onto the trivial and
sign characters on the first $d$ positions, in the permutation
realization at $t$. Write $P_d^\pm=Q_d^\pm(0)$, $P_1^\pm=I$.
The ideal circuit satisfies
$$
 \begin{aligned}
 B_n(t) Q_d^\pm(t) B_n(t)^T &= P_d^\pm
                                  &&(2\le d\le n),\\
 (B_n(t)-W) Q_{n-1}^\pm(t)&=0     &&(n\ge2).                 \tag{1}
 \end{aligned}
$$
The second line covers the full last-letter frames, including
their phases. In particular, $R=W B_n(t)^T$ commutes with every
$P_d^\pm$ and fixes the ranges of both $P_{n-1}^\pm$ pointwise.
Its generator annihilates both the uniform and alternating
vectors. The [prefix](hecke-arity.md) and [last-letter](hecke-rank.md)
velocity tests on those vectors now give zero. A
[finite motion test](hecke-motion.md) still applies.

## 1. A unitary on one digit

Use the insertion rank $x_j=1+\#\{i<j:g(i)<g(j)\}$, so
$\operatorname{inv}(g)=\sum_j(j-x_j)$. Fixing all digits after
$d$ fixes the entire suffix of positions and conversely, by
removing the last available rank in descending position order.
Consequently the character projector factors as the product
of one-vector projectors for $2\le j\le d$, tensored with
the identity on later digits. Each vector is proportional to
$$
                     \sigma^{j-x} e^{\sigma t(j-x)},
                 \qquad 1\le x\le j,\quad \sigma=\pm1 ,
$$
by the adjacent-swap ratios. The two vectors need not be
orthogonal on an individual odd digit. Digit two identifies
the sign orthogonally for the whole chain.

Let $H_j(t)$ have first row $a_x=e^{-t(x-1)}/\sqrt{Z}$
with $Z=\sum_{x=1}^j e^{-2t(x-1)}$. Put $p_y=\sum_{x\le y}a_x^2$.
Row $y\ge2$ is the weighted Helmert contrast
$$
 H_{y,x}=
 \begin{cases}
   -a_x a_y/\sqrt{p_{y-1}p_y} & x<y,\\
   \sqrt{p_{y-1}/p_y} & x=y,\\
   0 & x>y .
 \end{cases}                                                 \tag{2}
$$
Each row has norm one and is orthogonal to the weight vector
on its prefix. This proves orthogonality of the whole matrix.
Write $S_j(x)=(-1)^{j-x}$ for a diagonal sign. Use
$H_j(t)$ in the positive branch and $H_j(-t)S_j$ in the
negative branch. Both send the respective character vector
to the first label.

## 2. Simultaneous circuit and agreement on the last digit

In rank coordinates define $L_n(t)$ as follows.

1. Apply $H_2(t)$ on digit two. Its two rows are precisely the
   two normalized characters, with the positive one first.
2. In order $j=3,\ldots,n$ apply the indicated matrix from §1
   controlled by digit two, only if digits $3,\ldots,j-1$ now
   all have label one. After the first contrast leave every
   later digit unchanged.

For $n\le1$ do nothing. Use
$B_n(t)=L_n(0)^T L_n(t)$, with conversions to and from ranks
understood. The range of $Q_d^\sigma(t)$ under $L_n(t)$ is
given by digit two of the specified sign and labels one on
digits 3 through $d$. Later gates preserve this range
bijectively. This proves the first part of (1).

On the positive $(n-1)$-prefix the entire input is described
by an arbitrary superposition over the last rank $x=g(n)$.
The real Fourier rows in this fiber frame are exactly $H_n(t)$
by the [last-letter calculation](hecke-rank.md#1-the-deformed-last-letter-frame).
The two applications of $L_n$ therefore give exactly $W$
on this subspace. For the negative prefix use
$W(t)=S W(-t)S$ with $S=\prod_j S_j$, by [transposition](hecke-rank.md#4-from-a-window-to-a-vector-bound).
The last digit sees $S_n H_n(0)^T H_n(-t) S_n$ as required.
For $n=2$ both claims follow directly from $H_2(t)=F_2(t)$
up to a common row permutation. This proves (1).

For a useful description of what remains, put
$E=I-P_3^+-P_3^-$ for $n\ge3$. It has rank $2n!/3$.
On this range $B_n(t)^T$ acts just by $W_3(t)^T$ on the
relative ranks of the first three positions. Indeed the
third digit always yields a contrast after the first two
gates of $L_n(0)$, so no later gate is used in either pass.
Equation (1) at $n=3$ covers the whole three-letter space.
This argument is about $B^T$ on the **ordinary** range.
In the other direction $B$ acts this way on the corresponding
deformed range.

## 3. Polylogarithmic cost of an entire Helmert matrix

A serial pass of $j$ plane rotations per digit would be too
expensive. Instead pad the address to a power of two and
split its interval into dyadic halves down to singletons.
Apart from row one and the diagonal at $y\ge2$, partition
the entries by the first split separating $x<y$. At each depth
we have disjoint rectangles, with $x$ in the left half and $y$
in the right half of a common interval, clipped to $[1,j]$.
Each rectangle is a rank-one matrix
$$
             -b_{\rm right} a_{\rm left}^T,\qquad
             b_y=a_y/\sqrt{p_{y-1}p_y}.
$$
The product of norms is at most one by compression of (2).
The squared masses on intervals have simple formulas
$$
 M(l,h)=\sum_{x=l}^h a_x^2,\qquad
 \sum_{y=l}^h b_y^2
      =\frac1{p_{l-1}}-\frac1{p_h}
      =\frac{M(l,h)}{p_{l-1}p_h}\quad(l\ge2).                \tag{3}
$$
Prepare the normalized left and right vectors by binary splits
of these masses. For each depth the common interval address
stays untouched. Test the left vector by inverse preparation,
map its blank address to the right vector by preparation, and
attenuate by the norm product with a negative sign. Flag the
wrong input half, failed projection and empty rectangles as
failure. This gives a unit-normalized corner for the whole
depth, including all interval addresses in superposition.
Row one is a single vector test and the remaining diagonal a
single controlled attenuation.

There are $h=2+\lceil\log_2 j\rceil$ such corners. A uniform
selector and its inverse give $H_j/h$ in the blank corner
on valid addresses. All leakage goes into flagged subspaces.
Attenuate further to $\sin(\pi/(4m+2))$ with $m=2h$.
The usual two-reflection amplitude rotation now reaches
angle $\pi/2$ in $m$ iterations since (2) is orthogonal.
Use the valid-address blank projection on both ports and
include the known global sign on controlled calls. This
construction uses $O(\log(2j))$ calls to polylogarithmic
circuits, with the same cost for the transpose.

For numerical stability evaluate $\log M$ using the geometric
sum with its larger endpoint factored out. For $s=|t|>0$
the log of the remaining sum of length $l$ is
$\log(1-e^{-2sl})-\log(1-e^{-2s})$. Use the limit $\log l$
at zero and the series for $(1-e^{-u})/u$ on $0<u\le1$.
For larger $u$ the argument of the logarithm is bounded below
by $1-e^{-1}$. Equation (3) uses sums and differences of logs,
including for the norm product. Only exponentiate final
probabilities or amplitudes, clipping log values at zero
and dropping terms below the absolute error budget.
The [logarithmic arithmetic](hecke-hooks.md#5-finite-precision-and-coherent-cost)
applies with $O(\log((n+2)/\epsilon))$ bits up to a constant
for guard precision. Binary conditional probabilities have
square roots with error at most the square root of their
absolute error, so a squared tolerance suffices. Angles can
also be computed by bisection on a quadrant with the same
precision allowance.

One may clip $|t|$ at $T=C\log((n+2)/\epsilon)$. In (2)
every nonzero absolute entry is $e^{k|t|}$ times
$1+O(e^{-2|t|})$ for $|t|\ge1$ on either ray, by factoring
each geometric sum at its largest term. Here $k$ is an integer
and $k\le0$ by orthogonality. The entry error from clipping
is $O(e^{-T})$. The log derivative of each nonzero absolute
entry is $O(j)$ by the weighted-average formula for derivatives
of log sums of exponentials. Rounding the clipped parameter
to an inverse-polynomial share of $\epsilon$ thus suffices,
including the dimension factor from entry to operator norm.
A read-only binary control of this precision is allowed.

Use the [quasilinear insertion-rank conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
in both directions. The controls in §2 use one running chain
of prefix tests, reversed from the final labels before changing
them. Each pass has $O(n)$ gates on digits, each of polylogarithmic
cost. Assign an inverse-polynomial share of $\epsilon$ to each
rotation and preparation. Telescoping on ideal inputs includes
the work flags in the final error. This gives the claimed clean
bound. The [checks](../../../tests/test_hecke_digits.py) compare
the disjoint rectangles, all the prefix projectors, the final
frames and the residual sector against dense Fourier matrices.
