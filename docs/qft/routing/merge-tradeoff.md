# Larger first rows with fewer input holes

The [physical sweep](merge-sweep.md) extends to the following
tradeoff at $p=k$. Let $w,b$ be public upper bounds on the
post-twist marked target first row and the initial hole count.
Assume, with $L=2+\lceil\log((k+2)/\epsilon)\rceil$ and fixed $c$,
$$
                        w(b+1)\le k L^c .                       \tag{1}
$$
Then the proposed gate cost is $\widetilde O(k)$ on this input
subspace, with all carriers and unrestricted output. For example
one may take $w=k^{2/3}$ and $b=k^{1/3}$ up to rounding and
logarithms. The only shape requirement is the width bound on the
specified axis. It need never be computed.

If $w\le\sqrt k$ use the original sweep. If $w>c_0 k$ for the
sufficiently small constant $c_0$ below, then $b=O(L^c)$ and
the [subset circuit](merge-subsets.md) suffices. For the rest
put $B=\lceil k/w\rceil\le 1+\sqrt k$, so $b\le B L^c$.
Use $B$ batches of at most $w$ sources. The important distinction
from the original proof is that **a bound on input holes need
not be invariant during a sweep**.

## 1. A propagation estimate for two generators

Let $N$ count holes. Use either $Y$ or the determinant generator
$\mathcal A(s)$ of [the product formula](merge-product.md#1-differentiating-the-triangular-factors)
for $0\le s\le1$. For either orientation of time, on the entire
promised target sector the block raising the hole count from
$j$ to $j+m$ has norm at most
$$
                       C(j+1) q^{m-1},\qquad q<1/4 .           \tag{2}
$$
For $Y$ use $m=1$ with geometric mean count
$(j+1)\sqrt{(k-j)/k}$. For the product formula each of the $m$
consecutive single-deletion factors has positive entries in
the compact basis. Its additional multiplier is at most an
absolute constant by (5), (9)–(12) there. In particular
$c_x\le w$, and $c_x\ge-k$ is harmless. The norm of an
entrywise bounded perturbation of a nonnegative matrix is at
most the maximal multiplier times the original norm, by the
triangle inequality on vectors of absolute values. The remaining
scalar is bounded by $1/(m k^{m-1})$. After the first step use
$j+u+1\le w$ at every subsequent nonzero step. Taking $c_0$
small gives (2). Finite small sizes can use direct synthesis.

For an ideal state $\psi(t)$ let $\chi=e^{a(t)N}\psi$.
The derivative of $\|\chi\|^2$ has the weight term
$2a'\langle\chi,N\chi\rangle$. By skew symmetry the other
terms pair opposite transitions with factor $2\sinh(am)$.
Apply (2) and twice the product bound $2xy\le x^2+y^2$
to their two rank norms. For $0<a\le1/2$ the sum is at most
$C' a\langle\chi,(N+1)\chi\rangle$, since
$\sum_{m\ge1}m e^{m/2} q^{m-1}$ converges. Choose
$a(t)=\frac12 e^{-C't}$. Integration gives, starting at
$N\le b$ and for any bounded total time $T$,
$$
          \|[N>H]\psi(t)\|\le C_T
                        \exp\{ b/2-a(T)H\},\qquad t\le T.       \tag{3}
$$
This also holds for concatenations, reversals and rank
projections, which can only decrease the weighted norm at their
insertion. Thus thresholds of order $b+L$ with increasingly
large constant factors suffice through any fixed number of
bounded-time stages. All estimates are uniform in the initial
unit vector and include superpositions. Applying a generator
once to such a state costs at most a polynomial factor in
the tail estimate, allowing a constant enlargement of the
threshold by (2).

## 2. A sweep for few initial holes

For $Y$ a circuit accurate on **all** inputs with $N\le H$
is enough at each call, for prescribed $H=O(b+L)$ with the
width promise. Here is the modification to
[the sweep proof](merge-sweep.md#1-erasing-one-endpoint).

On a local cap $D$ all intermediate words of length $a$ have
$N\le B(D+a)$, even if the only invariant global bound is $w$.
In (2) of that proof use $h\le B(D+a+1)$ in $wh/k$ and in
$h^2/k$. These are polylogarithmic for $a,D=\mathrm{poly}(L)$
since $Bw\le2k$ and $B^2=O(k)$. In a summed transfer
$R_I^\dagger R_i/k$ the first factor is bounded by
$\sqrt{k+2wB(D+a+1)}$, the second by
$\sqrt{w+2w(D+a+1)}$. The sum of squared norm bounds over $B$
choices stays polylogarithmic. This covers the reverse orientation
too by projecting the output to the enlarged cap. The singleton
pair estimate uses the first bound twice. Hence all of (5)–(7)
of the sweep proof hold with a sufficiently large logarithmic
exponent. Its whole-space Taylor remainder never needed the
width or hole caps.

For the initial random partition the local mean is now at most
$w H/k$. Use $D=C(L+wH/k)$ rounded up. The implementation keeps
only $B D_*$ free targets, where $D_*$ is the local simulation
cap of the sweep. On the controlled inputs in that proof every
other batch has hole count at most $D_*$ throughout a local
factor, so the global storage cap removes no additional transition
of the locally compressed evolution. Its query scale is at most
$2\sqrt{wB D_*^2/k}$. The cost of a sweep is
$\widetilde O(B(w+B D_*))=\widetilde O(k)$. Define the circuit
to bypass inputs exceeding the storage bound. The argument
comparing the compressed and exact factors uses only top-boundary
tails of the local count as before.

Here cleaning requires a little care. For one short segment
let $A$ be its signed average block, with normalization
$\Lambda$ padded to a fixed constant at least seven. Both
$\Lambda A$ and $\Lambda A^\dagger$ approximate the corresponding
ideal evolutions on counts through an enlarged threshold $H_2$.
Indeed the adjoint uses the same weights, the reversed sweep and
negative time. For an input through $H_1$ the ideal output has
negligible component above $H_2$ by (3), for
$H_2=C(H_1+L)$. Thus $A^\dagger A$ on the input is close to
$\Lambda^{-2}I$. Choose $\Lambda^{-1}=\sin(\pi/(4m+2))$
with a fixed integer $m$ giving $\Lambda\ge7$. Ordinary
oblivious amplitude amplification with $m$ iterations has
success block $A$ times a fixed polynomial in $A^\dagger A$,
equal to $\Lambda A$ at this singular value. Telescoping
powers of the contraction on the input proves the clean claim
with squared error tolerance. No gap on high counts is required.

Choose $H_1=C_T(H+L)$ for the entire bounded-time call and
use the chain of short segments. Compare on ideal intermediate
states by (3) with this **same** $H_1$ at every segment.
This avoids compounding a threshold increase at every call.
Both directions of the resulting evolution are accurate on the
specified low counts.

## 3. Localizing the residual, including the adjoint

Write $P_H=[N\le H]$. The ideal residual generator is
$$
       G(s)=e^{sY}(\mathcal A(s)-Y)e^{-sY},\qquad
                   U(s)=V(s)e^{sY},\quad V'=V G .
$$
For the forward application of $U(1)$ first apply $e^Y$.
During the residual evolution from $s=1$ down to $s=0$ the
ideal state is
$V(s)^\dagger V(1)e^Y\psi=e^{sY}U(s)^\dagger U(1)\psi$.
Here $U(s)^\dagger U(1)$ evolves by the original generator
in reverse parameter order from 1 to $s$. Thus (3) applies
uniformly with total time at most two. It also applies after
the inner $e^{-sY}$, and with polynomial losses after a single
generator and the other bounded evolution. Consequently one
may replace $G(s)$ by
$$
 P_{H_0}e^{sY}P_{H_1}(\mathcal A(s)-Y)P_{H_1}e^{-sY}P_{H_0}     \tag{4}
$$
on the ideal trajectory with negligible error. To see the
leftmost cutoff explicitly, use (2) to bound the weighted norm
of one generator by $\mathrm{poly}(k)$ at any weight exponent
at most $1/2$. Then continue the weighted estimate of §1
through the last evolution. Take $H_0=C(b+L)$ and
$H_1=C(H_0+L)$ with sufficiently large constants. Duhamel
bounds the final error by the integrated norm of this difference
on the ideal state.

For the block scale of the middle of (4) adapt
[the physical product reduction](merge-product.md#3-a-small-physical-block-for-the-target-moves)
as follows.

* Only $j\le H_1$ is needed in a monotone deletion product.
  Use scale $H_1+1$ for a direct step. Its degree-two and
  higher scales sum to $O((H_1+1)^2/k)$ up to constants.
  The same estimate holds for the small rank and strip
  multipliers in the one-deletion residual. If a cutoff is
  larger than $w$, use $w$ instead on the target promise.
* For the target move $X$ through any $H'=O(b+L)$, use
  $1+(H'+u)w/k$ in place of $1+w^2/k$ in the order-$u$
  factorial moment (6), since along that proof the hole
  count increases by at most $u$. Choose $u=C'(1+H'w/k+L)$.
  The divided moment is at most
  $[e((1+H'w/k)/u+w/k)]^u$, exponentially small for large
  $C'$ and sufficiently small $c_0$. Thus $X$ still has
  polylogarithmic scale. It preserves $N$.
* The interpolation for $[X,Y]$ uses pulses
  $e^{-tY} X e^{tY}$ only on the sandwich $P_{H_1}$.
  Cut $X$ on both sides to counts through $C(H_1+L)$
  by (3). The error is negligible even with the crude
  polynomial norm outside this band. Use §2 on the resulting
  bounded-time calls. Other Fourier conjugations use $X$
  itself and do not spread hole counts.

Use fresh blank-work projections for the two outer evolutions
in (4). Their domain cutoffs lie within the guarantee of §2.
The entire compressed generator and its adjoint have small
operator error on the target sector, including on inputs of
large hole count because the outer projections are explicit.
With ideal arithmetic and the finite truncations the clean
blocks commute with target relabeling. In particular a
compressed simulation can be analyzed on that invariant
sector and ordinary synthesis errors telescoped at the end.
Take the skew part, use the time-ordered simulation of the
product reduction and allocate inverse polynomial tolerances.
This gives the proposed cost under (1). The ideal restriction of the
final circuit is a clean isometry on the specified columns.
No output truncation is part of the target.

The unresolved regime includes $b,w$ both proportional to $k$.
The cap controlling the scan, the factorial moment of $X$ and
the normalization of the residual all use (1). The tradeoff is
a sufficient condition for this circuit, with no lower bound
on a more general construction.

## 4. One circuit for the entire tradeoff

There is no need for a common rectangular promise $b,w$.
A single circuit works on the span of all labels with
$$
                   (h+1)\beta_1\le k L^c .                     \tag{5}
$$
Read the dyadic bin $2^i\le h+1<2^{i+1}$ reversibly and
control the algorithm by this bin, with
$b_i=\min(k,2^{i+1}-1)$ and $w_i=\min(k,\lfloor kL^c/2^i\rfloor)$.
This loses only a factor two in (1). Empty promises can be skipped.

Erase the bin by finding the first successful image test in
**increasing** bin order, stopping coherently at success.
For bin $i$ invert its circuit, test blank work and input hole
count in that bin, and go forward again. On an ideal output
from bin $j$ all tests through $j$ have adequate width since
$w_i\ge w_j$ for $i\le j$. The successful test at $j$ accepts
by isometry. All earlier tests reject because $U$ has orthogonal
columns. More precisely, an earlier clean block on its input
bin intertwines the target action, so its adjoint on this output
does not pick up any input type above $w_i$. Its restriction
to types through $w_i$ differs from the ideal bin isometry
by the chosen error. This suffices to bound the wrong test
amplitude. The same argument works for the subset circuit
whose input promise includes all types. For finite precision
use the equivariant ideal clean blocks with the stated tolerances,
then telescope synthesis errors. Compute the first success into
fresh bits, use it to erase the original bin and reverse the
test computation. The number of tests is logarithmic. This
allows superpositions including both very broad low-hole sectors
and the whole narrow-width family. Since the two marked widths
differ by at most $h$ and each is at least $h$, one can replace
$\beta_1$ by the smaller of the two at constant-factor cost.

## 5. A concrete large correction that survives the sweep

Let $k=4d^2$ for integers $d\ge3$, and use
$$
 \alpha=\beta=(2d^2,d^{2d}),\qquad
 \nu=(d^2,d^{2d}),\qquad \lambda=(d^2-2,d^{2d}).
$$
The marked and internal types have Durfee size $d$.
Take the input channel $\nu$ with $j=d^2$ holes.
The target move $X$ in the product reduction has eigenvalue
$j(2d^2-j)/k=k/16$ by summing the strip contents. Even more
directly, the two-edge entry of the determinant generator obeys
$$
       \big|(\mathcal A(s)-Y)_{\lambda\nu}\big|=\Theta(k)
                    \qquad(1/2\le s\le1).                      \tag{6}
$$
Indeed both strip factors telescope along the first row, so
$B(\nu,\lambda)=\binom{j+2}{2}\sqrt{f^\lambda/f^\nu}$.
The dimension ratio is bounded below by a constant by applying
the removable first-row hook ratio twice. Each ratio is at
least the overhang divided by the current diagram size.
The normalized falling factors and the two content denominators
in (1) of the product reduction are bounded above and below by
constants. So is $F_j/F_{j+2}$ by (5) there, since $p\ge k$,
all positive contents are at most $k/2$ and the strip logs
sum to $O(1)$. This leaves a factor of order $k^2/k$.
The single-edge operator $Y$ has no entry at this distance.

Unitary conjugation preserves the norm. Thus the integrated
norm of the residual in this interaction picture is at least
order $k$, even allowing the leading one-edge evolution for
free. The same example with any fixed $m$ in place of two
and $\lambda_1=d^2-m$ has $B=\Theta_m(k^m)$ and an order-$k$
entry. Subtracting **any fixed band of transitions** in this
frame leaves a generator of order at least $k$. This obstructs
a small-normalization simulation of the remainder. It gives no
general lower bound on circuits.

The [checks](../../../tests/test_merge_tradeoff.py) evaluate
these growing entries by the product formula, and compare a
projected interaction-picture evolution with the target on
small input counts. A route beyond this example would have
to combine growing deletion lengths, or otherwise change the
generator before estimating its cost.

### The surviving coefficients form a logarithm

For every fixed $m\ge1$ the signed limit in this example is
$$
 \frac{\mathcal A_{\lambda\nu}(s)}{k}\ \longrightarrow\
 \frac{(-1)^m s^{3m-3}}{m}
 \left[\frac{1}{8\sqrt{1+s^2/4}(1-s^2/4)}\right]^m .             \tag{7}
$$
For the dimension ratio, the first-row hook formula gives
$f^\lambda/f^\nu\to 3^{-m}$ since the first row has length
$k/4$, the full size is $3k/4$ and the lower rows have width
and height $O(\sqrt k)$. Equivalently telescope the first-row
factors off the overhang, whose remaining $d$ ratios each
differ from one by $O_m(1/k)$. The two $C$ factors in (5) of
the product reduction have ratio tending to one. The product
over the one-axis old strip is
$\prod_{y=k/4}^{k/2-1}(1+m/(p+j-y))\to(1-s^2/4)^{-m}$ by
cancellation of consecutive integers. Both old strips together
supply that same factor after the square root. The remaining
normalized weights give $(3/4)^{m/2}(1+s^2/4)^{-m/2}$.
Combining with $\binom{j+m}m$ proves (7).

For example, at $s=1$ the bracket is $1/(3\sqrt5)$, and the
two-edge coefficient approaches $k/90$.

| $k$ | Two edges | Three edges | Four edges |
|---:|---:|---:|---:|
| 64 | 0.674 | −0.064 | 0.0067 |
| 256 | 2.809 | −0.277 | 0.0308 |
| 1024 | 11.341 | −1.126 | 0.1257 |
| 4096 | 45.473 | −4.518 | 0.5049 |

The table uses the [short Gram ratio](../../../experiments/merge_tradeoff.py).
The same logarithm has an [operator version](merge-logarithm.md)
that works beyond the one-row removals in this example.
