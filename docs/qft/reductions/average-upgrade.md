# When a mean-square Fourier guarantee suffices

15 December 2026. Two estimates have different promises.

* A decoder with small mean-square error over **one** Young index,
  uniformly on the other index at every shape, gives an operator-norm
  QFT with two calls and quasilinear overhead. The remaining index
  may have an arbitrary reference.
* The [equal-sign spin exchange](../routing/square-batch.md) of two runs on
  $b$ cells has a $\widetilde O_\eta(b^{1+\eta}K)$ proposal at
  normalized Frobenius error over the legal subset coordinates,
  where $K$ bounds the free chain lengths. This works also on the
  central weight sectors. For antichains $K=1$.

The second construction smoothly cuts off rare high flip rates
and simulates the resulting Hamiltonian with operator precision.
Only the comparison with the true evolution needs the state promise.
Section 6 explains the remaining gap to an unrestricted QFT.

## 1. A two-call upgrade without dimension loss

Let $V$ be a clean-input isometry approximating $F_n^\dagger$.
Put $E=V-F_n^\dagger$ including all output work, padding the ideal
with zeros. Write $E_\lambda$ for the domain restriction to shape
$\lambda$, and define
$$
      \delta^2=\max_\lambda\left\|
       \frac1{d_\lambda}\operatorname{Tr}_2
                   (E_\lambda^\dagger E_\lambda)\right\|.
                                                               \tag{1}
$$
For any fixed first-index vector, possibly entangled with
a reference, average the squared errors over a uniform second
index. Take the worst first index and shape after this average.
Errors may connect distinct shapes.

Use the [Bell factorization](../spin/blade-correction.md#1-a-random-factorization-without-a-fourier-call)
$$
 J|\lambda,P,Q\rangle=d_\lambda^{-1/2}\sum_i
             |\lambda,P,i\rangle|\lambda,Q,i\rangle .
$$
It costs $\widetilde O(n)$ under the project's
[paired tableau preparation](../growth/sparse-tableau.md). Orthogonality
of the unchanged factor gives
$$
 J^\dagger(E^\dagger E\otimes I)J
   =\bigoplus_\lambda
      \left(\frac1{d_\lambda}\operatorname{Tr}_2
             (E_\lambda^\dagger E_\lambda)\right)\otimes I .
$$
The other contraction exchanges the two outer indices. The norm
of a single replacement on the split state is **exactly**
$\delta$. Both replacements cost at most $2\delta$ by telescoping,
since the untouched tensor factor in either term is an isometry.
On hidden permutation columns,
$$
 (F_n^\dagger\otimes F_n^\dagger)J|\widehat g\rangle
       =\frac1{\sqrt{n!}}\sum_y |gy,y\rangle .
$$
Compute $xy^{-1}$ in place of $x$ and erase the uniform $y$.
This gives the worst-case inverse with clean work and the same
adjoint bound. Apart from the two decoder calls only the Bell
state, reversible sorting and uniform permutation preparation
are needed. No index is actually measured.

**Why averaging both indices is weaker.** On a single shape of
dimension $d$, precede the exact inverse with the reflection
negating $|P_0\rangle\otimes\mathbb C^d$. The squared normalized
Frobenius error on that shape is $4/d$, and (1) is four. For
$P=P_0$, $Q\ne P_0$, exactly one factor is negated on the entire
Bell split, giving vector error two. Replacing $P_0$ by a unit
vector with flat entries makes every individual basis-column
error small as well. A longer open chain of Bell contractions
leaves the two outer indices exposed.

More generally a local replacement at an ideal stage with marginal
$\rho\preceq L I/D$ in dimension $D$ costs at most $\sqrt L$ times
its normalized Frobenius error, by $\operatorname{tr}(\rho E^\dagger E)$.
The intermediate marginal needs its own proof for each such call.

### When a shape-wise Frobenius test does work

Write $A_\lambda=\operatorname{Tr}_2(E_\lambda^\dagger E_\lambda)/d_\lambda$
and $e_\lambda^2=\|E_\lambda\|_{\rm F}^2/d_\lambda^2$.
If $A_\lambda$ commutes with the first-index action of a subgroup
$K\le S_n$, then
$$
          \|A_\lambda\|\le
            \min(d_\lambda,[S_n:K])\,e_\lambda^2 .
$$
Indeed the top eigenspace is $K$-invariant. Its translates by
coset representatives span a nonzero $S_n$-invariant subspace,
hence the entire carrier. Thus the multiplicity of the largest
eigenvalue is at least $d_\lambda/[S_n:K]$. Positivity gives
the estimate. Full first-index covariance therefore removes
the loss completely. Invariance under the stabilizer of a
specified $r$-set costs at most $\binom nr$ in the squared norm.
This test concerns the error Gram matrix. Covariance of an ideal
target alone gives no constraint on that matrix.

## 2. Equal-sign exchange with a mixed input

Use the [two-run coordinates](../routing/square-batch.md#1-a-single-spin-rotation-exchanges-both-runs).
For two horizontal runs remove forced pairs in double columns.
The $u$ free cells have distinct increasing integer contents $x_i$.
Each consecutive chain is a row segment. The ones in a legal string
$z$ form a prefix in each chain. The direct sum over first-run
lengths has exactly these strings as an orthonormal basis. Write
$D=\prod_C(|C|+1)$, with $|C|\le K$. The exchange including the
original $b$ cells is
$$
 U=i^{-b}e^{i\pi H/2},\qquad
 H=\sum_i X_i f_i(z),\qquad
 f_i(z)=\prod_{j\ne i}\sqrt{1-\frac{(-1)^{z_j}}{x_i-x_j}} .
                                                               \tag{2}
$$
Each Hermitian term preserves legal strings since an illegal flip
has zero amplitude. For negative runs use transposed coordinates
and the signs of the same reference. The endpoint basis changes
preserve the normalized Frobenius estimate.

For any input with marginal $\rho\preceq L I_{\rm legal}/D$, at
vector error $\epsilon$ including work and references, our cost
for each fixed $\eta>0$ is
$$
         \widetilde O_\eta\left(b^{1+\eta}K(1+\log L)\right).
                                                               \tag{3}
$$
Tildes hide powers of $\log(2N/\epsilon)$ for ambient coordinate
cap $N$. At $L=1$ the result is normalized Frobenius error.
The guarantee holds on coherent controls if their respective
conditional marginals obey the bound.

For the maximally mixed first-run length sector of dimension $D_k$,
take $L=D/D_k$. A central weight sector needs $L\le b+1$.
Indeed the coefficients of $\prod_C(1+t+\cdots+t^{|C|})$ are
symmetric and unimodal. Express each symmetric unimodal sequence
as a positive sum of centered interval indicators and convolve
two such indicators to prove this by induction. The central
coefficient is at least the average. Forced pairs shift the
weight by one per pair. For antichains $D_k=\binom bk$, so all
$|k-b/2|=O(\sqrt{b\log b})$ have polynomial $L$ by the binomial
ratios.

## 3. Large flips have small trace

Choose an integer $l=C\lceil\log(2bL/\epsilon)\rceil$, put
$m=Kl$, and set a public cutoff $B=C'm$ with large absolute
constants. Under the uniform legal distribution the prefix
lengths are independent and uniform in their chains. Then
$$
          \Pr[f_i(z)>B]\le e^{-\Omega(l)} .                    \tag{4}
$$
To see this, include as near every chain meeting
$|x_j-x_i|\le m$. These cells are within distance $m+K$.
The two-sided telescoping product of $\sqrt{1+1/d}$ bounds
their contribution to $f_i$ by $1+m+K$. For each remaining
chain use $\log(1-v)\le-v$ and write
$$
 Y_C=-\tfrac12\sum_{j\in C}\frac{(-1)^{z_j}}{x_i-x_j}.
$$
At nearest distance $d_C$, $|Y_C|\le |C|/(2d_C)$. The mean
unweighted spin sum of a whole chain vanishes. Subtracting the
reciprocal distance at the near end therefore gives
$|\mathbb E Y_C|\le |C|K/(2d_C^2)$. On each distant chain the
distances differ by at most a factor two since $K\le m$. Summing
over distinct integer sites gives
$$
 \sum_C |\mathbb E Y_C|=O(K/m),\qquad
 \sum_C |C|^2/d_C^2=O(K/m).
$$
Hoeffding's inequality bounds any fixed positive upward deviation
by $e^{-\Omega(m/K)}$, proving (4).

Fix an even constant $p$ as in §5. For $f_i=e^v>0$ put
$$
             \bar f_i=e^v\chi(v-\log B).
$$
Take $\chi=1$ below zero, $\chi=0$ above one, and on $[0,1]$
use one minus the normalized integral from zero to its argument
of $t^p(1-t)^p$. Then $\chi$ is $C^p$ with bounded derivatives
depending only on $p$. Preserve exact zeros separately.
The resulting $\bar H$ is Hermitian and preserves legal strings.
On every string $f_i\le b+1$ by the two-sided product. Thus (4)
and the triangle inequality give
$$
       D^{-1/2}\|(H-\bar H)|_{\rm legal}\|_{\rm F}
                   \le O(b^2)e^{-\Omega(l)}.
$$
Use the Duhamel formula for the two exponentials. The right
unitary preserves the uniform state on the legal subspace and
the left unitary preserves norm. For an allowed marginal the
vector error is at most $\sqrt L$ times the resulting normalized
Frobenius bound. With $C$ large this is below $\epsilon/2$.
This comparison needs no classical trajectory of the coherent
spins.

## 4. Finite differences replace the Pauli expansion

Let $T_j$ flip argument bit $j$, $\Delta_j=T_j-I$ and
$\Delta_J=\prod_{j\in J}\Delta_j$ for distinct indices in a set $J$.
With $w(i,j)=1/(1+|i-j|)$ using **sorted rank**, one has
$$
       \|\Delta_J\bar f_i\|_\infty
          \le C_p B\prod_{j\in J} w(i,j),\qquad |J|\le p.      \tag{5}
$$
Distance-one factors have a zero flag and otherwise contribute
$\sqrt2$ each. Separate their Boolean product, which costs only
constant factors in (5) since they are immediate rank neighbors.
For all other bits $v$ is affine in the bits, with each slope
$O(w(i,j))$ by the logarithm formula and integer gaps. The scalar
function $e^v\chi(v-\log B)$ and its derivatives through order
$p$ are bounded by $C_p B$. Integrate the mixed derivative over
the unit cube on the selected bits. The estimate holds on all
strings with arbitrary spectator bits frozen.

For a sequence $i_0,\ldots,i_q$ of pivots form the left-nested
action $C_q=[\bar H_{i_q},C_{q-1}]$ starting at
$C_0=\bar H_{i_0}$. Write $I_q$ for the set of encountered
pivots and put $w(j,I)=\sum_{i\in I}w(j,i)$. The operator has
the form $X_{A_q}g_q(z)$ where $A_q$ is the set of odd-occurrence
pivots. For $J$ disjoint from $I_q$ and $|J|+q\le p$,
$$
 \|\Delta_J g_q\|_\infty
 \le C_p B^{q+1}
       \prod_{a=1}^q w(i_a,I_{a-1})
       \prod_{j\in J} w(j,I_q).                               \tag{6}
$$
Indeed, on appending $i$ the new scalar is
$$
      ((T_{A_q}-I)\bar f_i)\,g_q
             -((T_i-I)g_q)\,\bar f_i .
$$
For a new pivot, telescope the first difference over $A_q$
and use (5). Apply the induction hypothesis to the second,
adding the new differentiation index $i$. Both gain
$w(i,I_q)$. For a repeated pivot bound the two differences
by twice the respective norms, since $w(i,I_q)\ge1$.
In both cases apply the ordinary discrete product rule on $J$.
Each external bit differentiates just one factor in each term,
and the shifts of arguments preserve sup norms. This proves (6)
without assuming that repeated differentiation gains extra
inverse distances.

### Selecting the commutators

On a child list of size $s$ choose the initial pivot uniformly.
For each additional pivot choose an earlier occurrence uniformly
and a rank offset from a symmetric dyadic distribution giving mass
at least $c/((1+|r|)\log(2s))$ to each permitted offset $r$.
For example use one scale for zero and a uniform choice of a
power-of-two band, sign and within-band offset for the others.
Reject offsets outside the child list. The marginal proposal for
the new pivot dominates $c_p w(i,I)/\log(2s)$, even when earlier
pivots repeat. Compute this marginal by summing probabilities
over the constant list of earlier occurrences. Keep the sampled
witness and divide by the **marginal** proposal, so that summing
the witnesses counts each pivot tuple once.

As in [the corrected product scheme](../routing/square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost),
each pivot group has $O_p(1)$ stage choices. Reject forbidden
orders and select the bounded coefficients. By (6) the combined
normalization for degree $p$ is at most
$$
                     C_p s B^{p+1}\log^p(2b).                  \tag{7}
$$
For each selected tuple compute the scalar $g_p(z)$ directly
from its at most $2^p$ signed products, evaluating clipped
coefficients on shifted bit strings. Rotate a success flag by
the signed scalar divided by the normalization and proposal
probability, erase the arithmetic against the unchanged active
bits, then flip $A_p$. Reverse the proposal on the invariant
indices. The active-bit dependence of the scalar never enters
the proposal. This is a block encoding of the desired sum,
including if each term is inside its own selected conjugation.
Every selected evaluation is a constant number of scans of
the child, at cost $\widetilde O_p(s)$. The inverse proposal
is at most polynomial in $b$ for fixed $p$, so cancellation in
the signed products needs only logarithmically many guard bits.

## 5. Simulation cost and cleanup

Retain the external logarithmic fields and zero flags for each
child **before clipping**. As in the
[log-potential calculation](../routing/square-batch.md#2-a-bound-on-interacting-pauli-terms),
refresh them from the parent list in $\widetilde O(s)$ gates
by signed sums of logarithms of differences at the spectator
sites and their unit shifts. Each child changes only active
bits, so the spectator calculation reverses cleanly. At a leaf
perform the clipped one-bit rotation. The product of nonzero
factors and its reciprocal are polynomially bounded by the
two-sided harmonic estimate. Test zeros exactly. The clipping
cutoff, fixed-degree polynomial and all controlled rotations
need only logarithmic guard precision.

For detail, take $0<2\sigma<\eta$ and even constant $p$ with
$(p+1)\sigma>1$. Use time steps
$h=c_p b^{-\sigma}/(B\log(2b))$ for total time $\pi/2$.
At each node split the pivots into $\lceil b^\sigma\rceil$
consecutive groups and use the order-$p$ symmetric Suzuki product
$S(t)$ of child evolutions. The Taylor expansion with integral
remainder in [§3 of the spin proof](../routing/square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost)
is an identity for arbitrary Hermitian group sums. For
$G(t)=iS'(t)S(t)^\dagger$ it writes $G(t)-\bar H$ as ordered
$p$-fold commutators conjugated by stage prefixes with
coefficients bounded by $C_p h^p$. Thus (7) gives a block
encoding of $S^\dagger(\bar H-G)S$ at normalization
$\Lambda=C_p s B^{p+1}\log^p(2b)h^p$. Then
$h\Lambda=O(1)$ since $s\le b$. Select each prefix in one
masked pass over the child schedule, applying its inverse
around the selected block.

The [same truncated Dyson circuit and cubic amplification](../routing/square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost)
now implement $S(t)^\dagger e^{-it\bar H}$ with polylogarithmically
many calls per step. They only require $h\Lambda=O(1)$, bounded
real-time derivatives up to polynomial factors and clean child
evolutions with their adjoints on the full bit space. All hold
here. The clipped formula applies also to illegal strings.
Time rounding and control synthesis take inverse-polynomial
shares of the vector tolerance, using squared tolerances for
the final compressed-to-clean conversion. The ideal-register
hybrid includes all adjoint calls with fresh clean work.

The group tree has constant depth depending on $\sigma$.
Summing the refresh cost over a level and allowing a
polylogarithmic number of parent passes gives
$\widetilde O_\sigma(b^{1+\sigma})$ gates per outer step.
There are $O_p(B b^\sigma\log(2b))$ steps. This gives (3).
One may take $L\le D$, since the latter already permits every
density. If $B>b+1$ it can be lowered to $b+1$ with no clipping
on any input, keeping the log-precision bounds polynomial.

## 6. A full trajectory with the required marginal

Fix skew endpoints at distance $b$ and allow $s$ horizontal
strips with **all lengths variable**, including zero. Use the
orthonormal chain coordinates, retaining the successive shapes.
The chain lengths are determined by these shapes. Assume each
row of the skew diagram has at most $K$ cells. The direct sum
of the signed run spaces carries a unitary that permutes the
$s$ runs by stable exchanges. Equivalently this is the alphabet
permutation on the horizontal strip multiplicity basis. If the
input on this chain space is maximally mixed, any prescribed
permutation of its alphabet has clean vector error $\epsilon$
at cost
$$
                  \widetilde O_\eta(s K b^{1+\eta}+s^2).        \tag{8}
$$
The same bound holds for polynomially dominated input densities.
Transposition gives the vertical statement with column bounds.
For $K=O(1)$, $s\le b^{1/2-\alpha}$ and $0<\eta<\alpha$ this
is below $b^{3/2}$ on the entire trajectory.

Indeed condition on all chain endpoints except the intermediate
vertex of a pair of neighboring strips. The remaining choices
are exactly **all** legal strings of §2, each once, since the
two individual lengths are free. The exact exchange is a unitary
on this space. Thus each ideal prefix globally preserves the
uniform density. Each replacement has the required mean-square
bound by averaging these conditional estimates. For a marginal
dominated by $L$ times the uniform density, use the trace bound
of §1 on the full chain space instead of claiming domination
conditional on a rare endpoint. Use a factor $\sqrt L$ in the
local accuracy budget. Orthogonal external control values allow
the same argument branchwise.

Use $O(s)$ layers of odd-even adjacent sorting with controls
computed from the requested permutation. In one disjoint layer
the pair lengths sum to at most $b$. Route pairs of size in
$(t/2,t]$ into $O(b/t)$ slots of capacity $t$ for each dyadic
$t$, and charge $O(s)$ empty or flagged records. Store chain
increments by their actual cell coordinates, sorted within a
strip. The two endpoints needed locally are represented by the
union of the pair of increments, together with their first-strip
membership. The unaltered total pair size, the inversion
control and the original pair addresses reverse each routing.
This yields the indicated bound with gate synthesis, including
on superpositions of histograms and lengths.

**The missing link.** An arbitrary first tableau together with
a mixed second tableau in (1) does not give a uniform state on
each multiplicity space after the [saved-index and reseeding
operations](../routing/band-grid.md#1-why-complete-rows-are-useful).
They select particular carrier indices and condition the lengths
on saved shapes. The free-length argument for (8) needs a new
marginal estimate in that setting. Furthermore, (2) is a stable
run exchange. An open growth rectangle also has a matching input
and two incoming skew chains. No reduction of that growth operation
to (8) has been established here.

The [small calculations](../../../experiments/average_upgrade.py) and
[tests](../../../tests/test_average_upgrade.py) check the partial trace
identity with coherent leakage, its exposed-index counterexample,
the selected commutator recurrence including repeated pivots,
preservation of legal chains, the normalized Duhamel bound and
the braid relation for three free-length runs.
They do not compile the full corrected simulation.
