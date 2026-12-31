# A product connection for the determinant

Use the [signed determinant](merge-determinant.md) after parity
twist. The parameter is $s=\sqrt{k/p}$, with $s=0$ giving
identity and $s=1$ giving **exact balance**. A channel $\nu$
has $j=k-|\nu|$ holes. Write $\alpha,\beta$ for the marked
source and target types and $w$ for a public bound on $\beta_1$.
Every compatible hole count is at most $w$ and
$\alpha_1\le\nu_1+j\le 2w$.

* With compact channel names supplied, the proposed gate cost is
  $\widetilde O(\sqrt{k}(1+\sqrt{w(1+w^2/k)}))$ for $w\le c k$
  with a sufficiently small absolute $c$. It is quasilinear
  through $w=O(k^{2/3})$ and $\widetilde O(k^{3/4})$ on staircases.
* On **physical permutations**, suppose $w\le\sqrt k\,L^C$,
  with $L=2+\lceil\log((k+2)/\epsilon)\rceil$ and $C$ fixed.
  The full determinant reduces to polylogarithmically many
  evolutions of $Y=(A-A^\dagger)/\sqrt k$, plus
  $\widetilde O(k)$ gates. Here $A$ adds one legal edge with
  unit weight. The evolutions need bounded real times, including
  controls in superposition, on the same target-type promise.
  No Fourier labels, source restriction or height bound are needed.
  The [source sweep](merge-sweep.md) implements these evolutions
  in $\widetilde O(k)$ gates, giving the same physical bound.

## 1. Differentiating the triangular factors

Use $B(\nu,\lambda),F_h$ of the
[triangular formulas](merge-determinant.md#2-the-triangular-change-of-basis-has-a-product-formula).
When $\lambda\subsetneq\nu$ put $h=k-|\lambda|$, $m=h-j$,
$z=p+h$. The generator in $U'=U\,\mathcal A$ in variable $s$ is
$$
 \mathcal A_{\lambda\nu}
 =(-1)^m (m-1)!\frac{s^{3m-3}}{k^{m-1}}\,B(\nu,\lambda)
 \sqrt{\frac{(k-j)_m(p-j)_m}{k^m p^m}}\frac{F_j(\nu)}{F_h(\lambda)}
 \prod_{x\in\nu/\lambda}
 \frac{1}{(1+(h-c_x)/p)(1+(j+1-c_x)/p)} .                    \tag{1}
$$
Complete by skew symmetry with zero on unrelated channels.
Here $(v)_m$ is falling and $c_x$ denotes content. There is
no determinant left to evaluate.

Work first in $p$. Write $D_j=\frac12\sum_{0\le i<j}1/(p-i)$.
The incidence matrix has $\partial_p Z=D Z-Z D$. For $Z=UT$,
the [triangular derivative](merge-flow.md#4-differentiating-without-evaluating-a-single-polar)
gives, on the strict degree-lowering part,
$$
 U^\dagger\partial_p U=-\tfrac12(\partial_p T+TD)T^{-1}.
$$
The formulas for $T,T^{-1}$ extend to real $p\ge k$ by analyticity
in $1/\sqrt p$ including at zero. For $\lambda\subseteq\mu\subseteq\nu$
the log derivative of $T_{\lambda\mu}$ plus $D_{k-|\mu|}$ equals
$$
 -\partial_p\log F_h+D_h-\sum_{x\in\mu/\lambda}\frac1{z-c_x}.
$$
The first two terms cancel off the diagonal. Factor out
$B(\nu,\lambda)\sqrt{(k-j)_m(p-j)_m} F_j/F_h$.
Set $R=\nu/\lambda$, $X_x=z-c_x$, $I=\mu/\lambda$.
The two strip splitting factors give
$\prod_{x\in I,y\notin I}(1+1/(X_x-X_y))$.
Non-diagram intermediate sets vanish by the forced neighbor in
a row. The identity needed after clearing denominators is
$$
 \sum_{I\subseteq R}
 \prod_{x\in I,y\notin I}\left(1+\frac1{X_x-X_y}\right)
 \prod_{x\in I}(X_x-m+1)\prod_{y\notin I}(-X_y-t)
 =(-1)^m\prod_{i=0}^{m-1}(t+i).                               \tag{2}
$$
Indeed shift $X_x$ by one in the Vandermonde exactly for
$x\in I$. After summing, the column of monomial degree $d$
becomes $(X-m+1)(X+1)^d-(X+t)X^d$, with leading coefficient
$d-m+1-t$ at degree $d$. This proves (2). Divide by
$\prod_x (X_x+t)(X_x-m+1)$ and differentiate at zero.
The result for $U^\dagger\partial_p U$ is
$(-1)^{m+1}(m-1)!/(2\prod_x X_x(X_x-m+1))$
times the common multiplier. Multiplication by $-2p/s$ proves (1).

## 2. Compact proposal weights

Let $E$ delete one edge at weight $1/\sqrt k$ so $Y=E^\dagger-E$.
Its compact entries for $m=1$ are
$\sqrt{(k-j)/k}\,B(\nu,\lambda)$ preserving both carriers.
Each deletion set has $m!$ orders in physical coordinates, so
$$
 (E^m)_{\lambda\nu}
       =m!\sqrt{(k-j)_m/k^m}\,B(\nu,\lambda) .                  \tag{3}
$$
Thus (1) uses $m$ single steps and a scalar
$(-1)^m s^{3m-3}/(m k^{m-1})$ besides the remaining normalized
weights. Each path sees the same product of content factors.

For one step the squared target factor in $B$ is
$P_\beta(\nu,\lambda)=\prod_{y\in\beta/\nu}(1+1/(c_y-c_x))$
with $x=\nu/\lambda$. For fixed $\nu$ of size $n=k-j>0$,
sum over all removable $x$. With $q_x=f^{\nu-x}/f^\nu$,
$$
 \sum_x q_x P_\beta(\nu,\nu-x)
 =1+\frac{c_\beta-c_\nu-\binom j2}{n}
 \le 1+\frac{jw}{n}.                                           \tag{4}
$$
Here $c_\beta$ denotes total content. An invalid strip gives
zero by a box directly below the removal. Expand
$\prod_{y\in\beta/\nu}(1+1/(c_y-X))$ in partial fractions.
The coefficients of $1/(c_y-X)$ are
$r_y=\prod_{z'\ne y}(1+1/(c_{z'}-c_y))$. A nonzero one requires
$y$ addable to $\nu$. The ordinary down kernel
$X-n\sum q_x/(X-c_x)$ is the product of addable linear factors
divided by removable ones, by the hook formula and residues.
Evaluate at each such $c_y$, then use $\sum r_y=j$ and
$\sum r_y c_y=c_\beta-c_\nu-\binom j2$ by expansion at infinity.
Conversely with $\lambda$ fixed the sum of the opposing
$P_\alpha$ over additions is at most $j+1$ by the same partial
fraction identity on $\alpha/\lambda$.

This gives a block of $E$ on compact names at scale
$S=O(\sqrt{w(1+w^2/k)})$ by two preparations with squared
weights $q_xP_\beta$ and $P_\alpha$ and disjoint failure flags.
A valid pair identifies the removed corner. Use corner lists
of length $O(\sqrt k)$. Strip products telescope over consecutive
content intervals, with $O(\sqrt k)$ endpoints by the distinct
part bound. Compute all weights by
[dyadic log sums](../induction/chain-oracle.md) on these
endpoints and the hook kernel, testing coincidences exactly.
Preparation via partial sums, comparison and updating the labels
take $\widetilde O(\sqrt k)$ gates.

For $w\le c k$ the normalized factors remaining in (1)
after extracting (3) and the scalar above are bounded by
$C_0^m$ for an absolute $C_0$. Indeed
$$
 \frac{F_j^2}{F_h^2}=
 \frac{C_{p+j,k-j}(\nu)}{C_{p+h,k-h}(\lambda)}
 \frac{\prod_{x\in\nu/\lambda}(p+h-c_x)^2}
      {(p-j)_m(p+h)_m}
 \prod_{\gamma\in(\alpha,\beta)}\prod_{y\in\gamma/\nu}
              \left(1+\frac m{p+j-c_y}\right).                 \tag{5}
$$
Each $\log C$ is bounded by a constant by telescoping over
boxes, and the strip logs total $O(mw/k)$. The two $C$ factors
can be evaluated together by shifting the product over rows
by $m$ on each run of constant row length, leaving $O(m)$ end
terms per run and the $m$ deleted cells. The strip factors
telescope similarly. To avoid retaining path history simply
use consecutive single-step ratios $F_{j+u}/F_{j+u+1}$.
All remaining factors are rank controls or functions of each
removed content separately. Apply these before erasing the
common record of each step.

Degree $m$ therefore has block scale at most
$C_0 S(C_0 S/k)^{m-1}$ after increasing $C_0$.
Choose $c$ small enough for ratio at most $1/2$.
Cut at $O(L)$ steps and simulate (1) with a
[time-ordered series](merge-flow.md#6-gate-cost-and-precision)
in reverse parameter order because $U'=U\mathcal A$.
The integrated block scale is $\widetilde O(1+S)$, proving
the compact bound. First derivatives are bounded by
$\mathrm{poly}(k,L)$ times the respective majorants by the
normalized denominators in (1) and (5), permitting a polynomial
time grid.

## 3. A small physical block for the target moves

Now $w\le\sqrt k\,L^C$. We may also assume $w\le k/8$, since
otherwise $k$ is polylogarithmic and the polynomial
[signed flow](merge-flow.md) suffices. On the physical
partial-matching space let $N$ count holes, and let $M$ sum
all ways to move a target of an occupied edge to an unused
target. Its scalar on channels is
$$
     M_\nu=c_\beta-c_\nu-\binom j2 .
$$
Indeed subtract the occupied and hole transposition sums from
the full target transposition sum. Set $X=M/k$. A direct
proposal costs order $w$ in scale. We need only polylogarithmic
normalization.

Store a blank or one target per source, temporarily allowing
repetitions. Let $P$ impose distinct targets. Let $Q$ sum
the local projectors onto the uniform vector of the $k$
nonblank target names. Then $P Q P=((k-N)I+M)/k$ on valid
words. The compressions of **all** binomial moments have a
simple bound. For $1\le b\le n=k-j$,
$$
 \left.P\binom Qb P\right|_{\nu,\beta}
 =\frac{(n)_b}{k^b}
  \sum_{\substack{\lambda\subseteq\nu,\ |\lambda|=n-b\\
                   \beta/\lambda\text{ horizontal}}}
        \frac{f^\lambda}{f^\nu}P_\beta(\nu,\lambda)
 \ \le\ \frac{(1+w^2/k)^b}{b!}.                                \tag{6}
$$
Here the labels describe the permutation of occupied slots
and the marked target action at fixed occupied sources. The
operator is scalar in these labels. To prove it, order the
$n$ occupied target slots followed by $j$ uniformly ordered
missing targets. For a chosen subset of $b$ occupied slots,
compression of the corresponding product of projectors is
$(j+b)_b/k^b$ times symmetrization on that subset and all
old holes. This follows entry by entry since the latter
averages over $(j+b)_b$ injections. Averaging subsets commutes
with the occupied symmetric group. Its scalar follows by
normalized restriction trace. At remaining type $\lambda$
there are $f^\lambda$ vectors in the symmetric deleted strip
and the squared overlap of the two strips with the single
combined strip is $P_\beta(\nu,\lambda)/\binom{j+b}b$ by the
[strip calculation](merge-fixed.md#5-local-circuit-for-each-node).
Multiplying by $\binom nb$ proves the equality.

For the bound, the sum is $1/b!$ times the sum over removal
paths of the products of the one-step weights in (4).
The extra pair factors within the deleted strip sum to $b!$
over all orders by the
[horizontal strip law](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size).
At each stage with $n'$ occupied slots and $j'$ holes,
$n'/k$ times (4) is at most $1+w^2/k$ since $j'\le w$.
Larger $b$ moments vanish if $b>n$.

Choose $b=O(1+w^2/k+L)$ sufficiently large. The moment bound
and $Q\le k$ make the discarded compression of $Q$ on $Q\ge b$
smaller than any prescribed inverse polynomial in $k/\epsilon$.
Rotate the local uniform vector to one name, count it, encode
the truncated count divided by $b$ by a controlled rotation,
undo and test validity. Subtract $(k-N)/k$. This gives $X$
at polylogarithmic scale in $\widetilde O(k)$ gates. Both
validity and the cutoff commute with the marked actions.
In particular $e^{itX}$ for polylogarithmic $|t|$ is available
at the same cost by Hamiltonian simulation.

## 4. Recovering a small commutator without paying for $E$

Assume the advertised controlled $Y$ evolutions. We can encode
$[X,Y]$ with polylogarithmic normalization on the promise.
Differentiate $f(t)=e^{-tY}Xe^{tY}$ at zero. A naive two-point
difference would have inverse-precision normalization. Instead
use polynomial interpolation on a small fixed interval.

For every $a\ge1$, the whole-space bound
$$
           \|\operatorname{ad}_Y^a(X)\|\le k(C_1 a)^{C_1 a}
                                                                    \tag{7}
$$
follows directly from the
[local counting argument](merge-local-flow.md#2-counting-one-nested-commutator).
Start with a target move on three vertices with one edge at
each boundary, giving exponent two before division by $k$.
For every new edge the commutator must touch the existing
pattern. Its exponent increases by at most $1/2$, canceled by
$1/\sqrt k$. There are $(C_1 a)^{C_1 a}$ padded patterns
including order and equality fields. This gives (7).
The same bound holds for $f^{(a)}(t)$ at **all real** $t$
by unitary conjugation.

Take $a=\lceil C_2 L\rceil$ and
$\rho=(C_3 a)^{-C_3}$ sufficiently small. Taylor through
degree $a-1$ approximates $f$ on $[-\rho,\rho]$ to any
prescribed inverse polynomial error by (7), and has the
correct derivative at zero. Interpolate on the $a$ roots of
the rescaled Chebyshev polynomial. The absolute sum of weights
for the derivative at zero is $O(a^2/\rho)$, since each
Chebyshev coefficient by discrete cosine summation has
weight sum at most two and the degree-$q$ derivative at zero
has magnitude at most $q/\rho$. Apply these weights to the
conjugated blocks of §3. The truncation and interpolation
losses are polylogarithmic. This gives $[X,Y]$ at cost
$\widetilde O(k)$. Selecting transitions $j\to j+1$ by
rank labels and negating gives $[X,E]$ without a large block
of $E$. Rank selection can equivalently average conjugations
by the phases $i^N$ and their powers, since the ideal
commutator changes rank by one.

On a one-box deletion the multiplier in $[X,E]$ is exactly
$$
 d=X_\lambda-X_\nu=(c_x-j)/k,\qquad -1\le d\le 1/8.            \tag{8}
$$
For either $E$ or $[X,E]$, further multiplication of entries
by functions of $d$ is possible through the conjugations
$B\mapsto e^{itX} B e^{-itX}$. In particular we need
$$
      R_u(d)=\frac1{1+s^2((1-u)/k-d)},\qquad 0\le u<w .        \tag{9}
$$
Here $u$ counts previous deletions in a product. Put
$v=d+1/2$. On (8), $|v|\le5/8$ and
$v=\arcsin(\sin(3v/2))/(3/2)$. The series in powers of the
sine has nonnegative coefficients with sum $\pi/3$.
The geometric expansion for (9) in $v$ has ratio coefficient
$s^2/(1+s^2(1/2+(1-u)/k))\le8/11$.
Consequently the sum of absolute weights after substitution
is bounded by an absolute constant, since $(8/11)(\pi/3)<1$.
Each sine has a two-frequency expansion of weight one.
Truncate both series at $O(L)$ for inverse polynomial error,
using $|\sin(3v/2)|\le\sin(15/16)<1$. The Fourier coefficients
can be obtained by polynomial multiplication in
$\mathrm{poly}(L)$ gates with guard bits, with time arguments
$O(L^2)$. This gives a bounded-cost entrywise multiplier
on the indicated blocks. Scalar errors can be made polynomially
smaller to bound operator errors because there are only $O(k)$
distinct integer-spaced values of $k d$. Projection to any
one difference is an average of unitary conjugations on a
sufficiently large cyclic grid, hence contractive.

## 5. Factoring the physical generator

For one deletion from a current channel $\nu$ with $j$ holes
put $h=j+1$ in the following expressions, independently of
any larger deletion product. Define
$$
 \begin{aligned}
 H_j(\nu)={}&
 -\tfrac12\log(1+h/p)\\
 &+\tfrac12\sum_{y\in\nu}
   \left(\log\left(1+\frac1{p+j-c_y}\right)
        -\log\left(1+\frac1{p+h-c_y}\right)\right)\\
 &+\tfrac12\sum_{\gamma\in(\alpha,\beta)}
   \sum_{y\in\gamma/\nu}\log\left(1+\frac1{p+j-c_y}\right),\\
 g(d)={}&\left(1+\frac{s^2}{k} R_0(d)\right)^{1/2}.
 \end{aligned}                                                   \tag{10}
$$
At step $u$ of an $m$-edge product, with $u$ starting at zero,
use $j$ equal to the **current** hole count. Multiply the
one-step entries of $E$ by the product
$$
                 e^{H_j(\nu)}\,g(d)\,R_u(d)\,W_{m,u}(d).       \tag{11}
$$
To derive this, use (5) on consecutive one-step ratios. In $C$ write
$C_{z,n}(\nu)=\prod_{y\in\nu}(1+1/(z-c_y))$. The single
deleted box contributes $g(d)$. The numerator $p+h-c_x$
from (5) has the current $h$, whereas (1) has the **final**
hole count in its first denominator. Hence the correction is
$$
 W_{m,u}(d)=
 \frac{1+s^2(1/k-d)}{1+s^2((m-u)/k-d)} .                       \tag{12}
$$
The second denominator of (1) uses the initial hole count,
which gives (9). Both (11) and (12) use ordinary one-step
records. The correction (12) is one when $m=1$. Its denominator
inverse is obtained by exactly the same expansion as (9).
Multiplying (11) over the path now gives exactly the
remaining normalized weight in (1) after (3).

Here is the hidden-label implementation of (10). The scalar
$H_j$ has a block at scale $O((j+1)/k)$.
On either marked axis use occupied slots first and put the
$j$ holes last, preparing uniform orderings of the occupied
edges (common to both sides) and of the two sets of holes
(independent). Slot permutations act by right multiplication
on these ordered label lists. The sums of functions of the
Jucys–Murphy elements $J_i=\sum_{l<i}(l,i)$ for $1\le i\le k-j$
act by sums over boxes of $\nu$. The sums for the last $j$
positions act by sums over the strip $\gamma/\nu$. This is
the ordinary JM eigenvalue rule, since the latter sums are
differences of central functions for the two prefixes.
They commute with the slot symmetries so the ordering
preparations can be inverted after the block. Only the
**sum** needs to preserve the encoding.

The three log terms have respective scales $O(h/k)$,
$O(1/k^2)$ per occupied box, and $O(1/k)$ per strip box.
To realize the latter two with these scales, use uniform
choices of the relevant slot and the same sine expansion as
§4 on $J_i/k$. Its spectrum in the promised representations
is in $[-1,1/4]$, using $\gamma_1\le2w$. The larger upper
endpoint still satisfies $\sin(9/8)<1$. A controlled swap
sum gives $J_i/k$ with unit scale, so each Fourier evolution
costs $\widetilde O(k)$ by Hamiltonian simulation with sorted
routing. The strip log uses the Taylor series in the small
reciprocal. The occupied log difference is exactly
$\log(1+1/((p+j-c_y)(p+j+2-c_y)))$, with bounded series
weight $O(k^{-2})$. The same construction gives
$g(d)-1$ at scale $O(1/k)$ by binomial expansion.
Thus $e^{H_j}$ has constant scale and $e^{H_j}-1$ has
scale $O((j+1)/k)$ by the exponential series. All truncations
use polynomially small errors in $k/\epsilon$. The finite
number of small $k$ can use direct synthesis.

For $m\ge2$ encode $E$ at scale $w$ by selecting one occupied
edge forward and one missing pair backward with the geometric
mean normalization. Omit transitions that would leave the
range $0\le j\le w$. These are zero on the promise by
equivariance and horizontal containment. Cap the rank controls
in (10) similarly on other sectors. The powers in (3) with (11) cost
at most $(C_4 w)^m/(m k^{m-1})$ in scale. The sum starting at
two is $O(w^2/k)$ after requiring $C_4 w/k\le1/2$ and taking
$O(L)$ degrees. As above the excluded sizes have
$k=\mathrm{poly}(L)$ and can use polynomial simulation.
Each step uses fresh block work.

For $m=1$ subtract the free deletion before encoding. The
remaining multiplier is
$$
 e^{H_j}g(d)R_0(d)-1
   =(e^{H_j}g(d)-1) R_0(d)+s^2(d-1/k)R_0(d).
$$
The first term takes scale $O(w(w+1)/k)$ with the direct
deletion block. For the second use the small commutator
block (8) and $E/k$, then apply (9). This gives the entire
residual $\mathcal A-Y$, including the opposite transitions
by skew symmetry, at polylogarithmic normalization.

## 6. Clean simulation

Write $U=V e^{sY}$, so
$V'=V e^{sY}(\mathcal A-Y)e^{-sY}$. Simulate the residual in
reverse parameter order, using the controlled evolutions of
$Y$ and their adjoints. The integrated scale is polylogarithmic.
The exact generator in (1) is smooth with polynomial first
derivative on the promise, by (5) and the geometric degree
bound. Use a polynomial grid and telescope the errors of the
sampled blocks. All block operations on a grid value use
$\widetilde O(k)$ gates plus polylogarithmically many uses of
the assumed evolutions. The final $e^{sY}$ is applied first
to the input. Conversion to and from physical permutations
uses the [signed orbit encoding](merge-flow.md#6-gate-cost-and-precision).

For clarity about promises, all ideal clean blocks above,
including the count cutoff, rank selection, and JM sums,
intertwine the marked actions. The promised sector and its
orthogonal complement reduce each such block. Fourier
conjugations can first use the exactly truncated Hermitian
block of §3, with bounded simulation scale everywhere.
Replacing its evolution by the ideal $X$ on the promise
costs at most the compression error times the evolution time.
Time-ordered simulation and its amplitude amplification can
likewise be analyzed on the invariant clean sector. A promised
clean evolution inside a block encoding can always be used
as its top block on fresh work with blank-work projection.
A unitary extension outside its promise can be arbitrary if
not exactly invariant. Indeed the opposite off-diagonal
block has norm at most the same leakage by unitarity, and
one may compare with a block-diagonal unitary by polar
completion on the complement. Use these ideal extensions
throughout the analysis and telescope the implemented errors
over all calls and adjoints. In particular the count cutoff
does not amount to a measurement or a representation label.
This proves the stated reduction, subject to the cited primitives.

The [reference](../../../experiments/merge_product.py) and
[tests](../../../tests/test_merge_product.py) check (1) against
compact incidence QR, (2) as a rational identity at selected
values, the physical moments (6), differentiation by pulses,
and the complete step product (11) at two interior times and
at exact balance. They check finite matrices and do not compile
the asymptotic simulation.
