# Physical determinant evolution with one marked width gap

Use the [signed replacement](merge-flow.md) after twisting parity,
$k$ marks, $s=\sqrt{k/p}\in[0,1]$. Put $L=2+\log((k+2)/\epsilon)$
and $0<\delta\le1/2$, with $\delta^{-1}=O(L^C)$ for fixed $C$.

**Proposed bound.** At $p=k$, for every fixed $\eta>0$ the clean
physical gate cost is
$$
          O_{\eta,C}\big(k(k/\epsilon)^\eta\big)
    \qquad\text{on}\qquad
          \min(\alpha_1,\beta_1)\le (1-\delta)k .               \tag{1}
$$
All compatible ranks, heights, carriers and superpositions are
allowed. No shape names are provided. This includes the
[wide example](merge-tradeoff.md#5-a-concrete-large-correction-that-survives-the-sweep)
where every fixed deletion length can cost order $k$ in
normalization. The matching circuit works also up to any smaller
$s$, with physical orbit conversion costing $\widetilde O(p+k)$.
We call (1) fast as in the [collision echo](merge-echo.md).
It is weaker than quasilinear. The [auxiliary target](merge-auxiliary.md)
gives a quasilinear proposal under a smaller box promise and
[order accounting](merge-auxiliary.md#7-keeping-track-of-the-order)
sharpens (1) to $\widetilde O(k\exp(O(\sqrt{\log k})))$.
Both marked rows approaching full
length faster than the stated relative gap remain outside the proof.

## 1. A comparison for every deletion length

Write $E$ for physical erasure divided by $\sqrt k$, and $D=D_s$
for the positive single-erasure matrix of the
[product connection](merge-product.md) in the compact Pieri
basis. Thus $-D$ is the single-erasure part of $\mathcal A$
in $U'=U\mathcal A$. A channel $\nu$ has $j=k-|\nu|$ holes.
For $\lambda\subset\nu$ with $m=|\nu|-|\lambda|$, put
$R=\nu/\lambda$, $t_x=p+j+1-c_x$ for $x\in R$. The set $R$
is horizontal. Let $\mathcal A_m$ denote just the $m$-erasure
part, excluding its negative adjoint. Then entrywise
$$
       |\mathcal A_m|\ \le\
         \frac{(s^3/k)^{m-1}}m D^m .                            \tag{2}
$$
This bound needs **no** width assumption.

In the $E^m$ entry the orders of deletion have relative weights
$$
   \Pr(x_0,\ldots,x_{m-1})=
     \frac1{m!}\prod_{u<v}\left(1+\frac1{t_{x_v}-t_{x_u}}\right).
$$
Multiply the single-step strip factors on both axes. Each
earlier deletion becomes an old hole on both axes and hence
contributes one full cross factor. Dimension ratios and initial
holes are independent of order. The [strip law](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
normalizes the result and gives zero for invalid orders.
In the product connection (1) the $F$ factors also telescope.
Consequently (2) is precisely
$$
   \mathbb E\prod_{u=0}^{m-1}\frac1{(t_{x_u}+u)^2}
        \ \ge\ \prod_{x\in R}\frac1{t_x(t_x+m-1)} .             \tag{3}
$$

Condition on the first deletion $x$, of probability $w_x/m$
where $w_x=\prod_{y\ne x}(1+1/(t_y-t_x))$. The remaining law
is unchanged with each remaining $t_y$ incremented by one.
Apply induction starting with equality at $m=1$. After division
by the desired right side, the lower bound is
$$
 \frac{\prod_y t_y/(t_y+1)}m
 \sum_x w_x\left(1+\frac m{t_x}+\frac{m-1}{t_x^2}\right)\ge1.
$$
Here $\sum w_x=m$ and
$1+\sum w_x/t_x=\prod(1+1/t_y)$ by partial fractions of
$\prod_y(1+1/(t_y-z))$ at $z=0$. The last term is nonnegative.
A single ordering need not obey the bound. The limit at $s=0$
follows by continuity.

## 2. A sharper norm from two resolvents

Fix the marked shapes, designating the narrower one $\beta$
**only for this estimate**. Write $n=k-j$, $T=p+j+1$, and
$$
 B_\gamma(\nu;T)=\prod_{y\in\gamma/\nu}\frac{T-c_y}{T-1-c_y},
 \qquad
 P_\gamma(x)=\prod_{y\in\gamma/\nu}\left(1+\frac1{c_y-c_x}\right).
$$
Use $q_x=f^{\nu-x}/f^\nu$. For $\lambda=\nu-x$ the amplitude
of $D$ is
$$
 \sqrt{\frac nk q_x P_\beta(x)P_\alpha(x)}
 \frac{p}{T-c_x}
 \sqrt{\frac{B_\alpha(\nu;T)B_\beta(\nu;T)}{1+(j+1)/p}}
 \sqrt{1+\frac1{T-c_x}}\ e^{b_j(\nu)},                         \tag{4}
$$
where $b_j$ is the occupied log difference in
[formula (10)](merge-product.md#5-factoring-the-physical-generator),
including its factor $1/2$. Each marked shape has width at
most $\nu_1+j\le(1-\delta)k+j$. Thus all $p+j-c_y$ exceed
$\delta k$, and $0\le b_j\le O(1/(\delta^2 k))$. Write
$\widehat D$ for (4) with $b_j$ set to zero.

Factor the scaled entry $s^3D/k$ into the geometric mean of
two proposal weights, times
$e^{b_j}\sqrt{1+1/(T-c_x)}/\sqrt{1+(j+1)/p}$.
The forward and backward weights are
$$
  \frac{n q_x P_\beta(x) B_\beta(\nu;T)}{p(T-c_x)},\qquad
  \frac{P_\alpha(x) B_\alpha(\nu;T)}{T-c_x}.
$$
For fixed $\lambda$ the backward sum is at most
$B_\alpha(\lambda;T)-1$. Indeed replace $B_\alpha(\nu;T)$
by the larger $B_\alpha(\lambda;T)$. The remaining sum over
first additions to $\lambda$ is at most
$1-B_\alpha(\lambda;T)^{-1}$ by partial fractions. Since
the $j+1$ contents are distinct and $\alpha_1\le k$,
$B_\alpha(\lambda;T)-1\le(j+1)/(p+j+1-\alpha_1)\le1$.

For the forward sum use
$$
 F(z)=z-n\sum_x\frac{q_x}{z-c_x},\qquad
 G(z)=\prod_{y\in\beta/\nu}\left(1-\frac1{z-c_y}\right).
$$
The poles of $G$ with nonzero residue are addable to $\nu$,
where $F$ vanishes by the [down kernel](merge-product.md#2-compact-proposal-weights).
At removable contents $G(c_x)=P_\beta(x)$. Comparing residues
and polynomial parts gives
$$
 n\sum_x\frac{q_xP_\beta(x)}{T-c_x}=T-j-F(T)G(T).
$$
Invalid removals give zero or can be omitted. As
$G(T)=1/B_\beta(\nu;T)$, the forward sum is bounded by
$$
 \frac{(p+1)B_\beta(\nu;T)-F(T)}p
 \le (1+1/p)\frac{j}{p+j+1-\beta_1}
       -\frac jp+\frac{n}{p(T-\nu_1+1)}
 \le 1-\delta+O(1/(\delta k)).
$$
Use $j\le\beta_1$ in the final inequality. Cauchy–Schwarz
on the two proposals now gives on all ranks
$$
  \|s^3 \widehat D/k\|\le\|s^3 D/k\|\le1-\delta/3 .             \tag{5}
$$
Take $k$ sufficiently large compared with a fixed polynomial
in $1/\delta$. Nonnegativity gives norm monotonicity.
For the excluded $k=\mathrm{poly}(L)$ use the
[polynomial circuit](merge-shift.md). The unscaled norms
$\|D/k\|,\|\widehat D/k\|$ are at most $\mathrm{poly}(L)$ by (4)
and $\|E\|\le k+1$. The narrower axis affects no circuit.

## 3. Computing both hidden strip phases with empty sources

Let $L_\gamma=1-B_\gamma(\nu;T)^{-1}$ on each channel. Take
$\gamma$ the target axis. Append $k$ blank sources. In the
enlarged legal space let $G_0$ insert only on these new sources
at amplitude $1/\sqrt k$. Let $G_f$ do the same, weighting
each insertion of content $c_x$ by
$$
        f(d)=\frac1{1+s^2(d+2/k)},\qquad d=(j-1-c_x)/k .
$$
This is the **creation** gap of the target move operator in
the [echo calculation](merge-echo.md#3-weighted-erasure-on-legal-words).
Use a smooth cutoff retaining the function wherever the
denominator exceeds $\delta$ and bounding it elsewhere by
$O(1/\delta)$. This preserves all amplitudes from the initial
blank subspace on (1). The cutoff matters on intermediate
states if the target is the wider axis.

On the subspace with all extra sources blank,
$$
              s^2 [G_0^\dagger,G_f]= kL_\gamma .                \tag{6}
$$
The commutator preserves the number of occupied extra sources,
and its second term vanishes there. For one fixed new source
inserting a uniform unused target has squared norm $j/k$. In
ordered target slots this promotes the first uniformly ordered
hole to the last occupied position. The squared weight for
intermediate type $\nu+x$ is
$$
      r_x/j,\qquad
      r_x=\prod_{y\in\gamma/\nu,\ y\ne x}(1-1/(c_x-c_y))
$$
by the first-box strip law. The compressed intermediate prefix
projector commutes with target permutations and old occupied
slot permutations. Their fixed-mask decomposition has
multiplicity one by Pieri, so the squared weight gives the
entire compression. The $k$ inserted sources are orthogonal.
Partial fractions give
$$
 s^2\sum_x r_x f((j-1-c_x)/k)
      =k\sum_x\frac{r_x}{T-c_x}
      =k\left(1-\prod_{x\in\gamma/\nu}(1-1/(T-c_x))\right).
$$
This includes $j=0$ by the empty sum. Use $i$ times the
Hermitian part of the commutator on the enlarged space, a
real linear combination of brackets of skew quadratures.
The [mixed bracket bounds](merge-echo.md#4-bounds-under-further-composition)
hold on the **whole enlarged legal space** with the cutoff.
Thus (6) is fast. Undo the blank slots and exchange the axes
by sorting for the other phase.

For subsequent mixed bounds use a different description.
$\log B_\gamma$ is the difference of the sum over $\gamma$
and that over $\nu$ of $\log(1+1/(p+j-c))$. Each is a
normalized extensive sum with summand $k\log(1+1/(p+j-c))$,
a smooth function of $c/k,N/k$ with the same cutoff. The
marked sum is a scalar function of $N/k$ at fixed marked
types. The occupied sum uses the earlier occupied stars of
the echo calculation. These give all mixed bounds with
weighted erasure on the original space. Since $1\le B_\gamma
\le2$, passage to $L_\gamma$ uses a smooth function on a
fixed interval.

Apply the [scalar phase construction](merge-echo.md#5-scalar-phases-at-extensive-scale)
jointly to $L_\alpha,L_\beta,N/k$ for the extensive phase of
the first square root after $p/(T-c_x)$ in (4). The remaining
content multiplier
$$
 \frac{\sqrt{1+s^2/(k a)}}a,\qquad
 a=1+s^2(1/k-d),\qquad d=(c_x-j)/k
$$
uses weighted erasure. All sums preserve both marked actions
on the original space. The ordered product rule therefore
gives fast evolution of both quadratures of $\widehat D$.
All cutoffs leave inverse polylogarithmic margins, including
for fixed derivatives in $s$. No enlarged-space bracket
estimate is needed across a change of axis.

## 4. Recovering the logarithm from Hermitian evolutions

Put $M=\lceil C_1 L/\delta\rceil$ with a sufficiently large
constant. By (2) and (5) both the connection and the
[logarithm construction](merge-logarithm.md) using $\widehat D$
may be truncated after $M$ terms with arbitrarily small
inverse polynomial error. The latter has erasure part
$$
 H=\sum_{m=1}^M\frac{(-1)^m s^{3m-3}}{m k^{m-1}}\widehat D^m .
$$
We need $H-H^\dagger$. Choose a positive inverse polylogarithm
$\xi$ such that $W=(s^3+\xi)\widehat D/k$ satisfies
$\|W\|\le1-\delta/4$ by (5). This avoids division by zero.
Define
$$
 R_\theta=(e^{i\theta}W+e^{-i\theta}W^\dagger)/2.
$$
Let $T_m^{\rm Ch}$ denote the Chebyshev polynomial of the first
kind. Its leading coefficient is $2^{m-1}$ for $m\ge1$. Thus
for $\theta$ uniform on the $2M+1$ equally spaced angles
$$
     W^m=2\,\mathbb E_\theta e^{-im\theta}T_m^{\rm Ch}(R_\theta).
                                                                    \tag{7}
$$
Only the word of all forward factors has frequency $m$.
No commutation between $W$ and $W^\dagger$ is assumed.
The coefficient of $W^m$ in $H/k$ is bounded by $1/(m\xi)$
since it is
$(-1)^m(s^3/(s^3+\xi))^{m-1}/(m(s^3+\xi))$.

Each $ikR_\theta$ is fast by §3. For the extensive phase of
$T_m^{\rm Ch}(R_\theta)$ use scalar phases on the interval
with margin $\delta/4$. These functions have the required
derivative bounds uniformly for $m\le M$. For example use
$\cos(m\arccos x)$ on complex disks of radius
$c\delta/(M+1)$ about the spectral interval, where the
function is bounded by an absolute constant, then use Cauchy
estimates and a smooth cutoff. In (7) subtraction of the
adjoint just takes the imaginary coefficients times $2i$.
The normalized product and function rules give all fixed
mixed bracket bounds, including fixed parameter derivatives.
The same estimates hold on an inverse polylogarithmic
extension of the $s$ interval by continuity with
polylogarithmic derivative bounds. Thus the parameter-dependent
splitting in the echo note gives fast evolution
$P'=P(H-H^\dagger)$ through any requested endpoint.
The extra step count to keep sampling excursions in the
extended interval is polylogarithmic. Endpoints and times may
be coherent controls using a common grid length.

## 5. Restoring the residual

Here are details for extending the [telescoping block argument](merge-logarithm.md#3-subtracting-before-normalization)
past half-width. For step $u=0,\ldots,m-1$ with current count
$l$ and content $x$, put $a=1+(l+1-x)/p$,
$a_-=a-u/p$, $a_+=a+(m-u-1)/p$. The exact step $D_{m,u}$
is (4) times $a^2/(a_-a_+)$. For $m\le M$ assume
$M/k\ll\delta$ as above. These denominators exceed $\delta/2$
on relevant transitions. The step is defined also for $l<u$
by the same smooth formulas. This avoids inserting artificial
cutoffs on rank. The following blocks cost $\widetilde O(k)$
per query.

* $D_{m,u}/k$ and $\widehat D/k$ have polylogarithmic scales.
  Use the occupied-edge and reverse missing-pair proposals,
  the distinguished-edge JM function and the ordered-slot
  sums of [the physical generator](merge-product.md#5-factoring-the-physical-generator).
  For normalized star operators use the smooth Fourier
  expansions of the echo note with denominator cutoffs.
  These are blocks with polylogarithmic scales since each
  star divided by $k$ is a sum of controlled swaps of total
  weight at most one. In particular $\log B_\gamma$ is
  available as a block. Exponentiate the scalar function
  of this Hermitian block on $[0,\log 2]$ by a smooth
  Fourier series and bounded-block simulation, keeping
  polylogarithmic scale even with small $\delta$.
* $D_{m,u}-\widehat D$ has polylogarithmic scale. Use
  $a/(a_-a_+)-1/a=u/(p a_-a_+)-(m-u-1)/(p a a_+)$
  before composing with the proposals. Also implement
  $e^{b_l}-1$ explicitly at scale $\mathrm{poly}(L)/k$
  by Taylor expansion since the occupied log difference is
  $\log(1+1/((p+l-c)(p+l+2-c)))$ per box before halving.
  These small factors cancel the $O(k)$ scale of $E$.
* Both scaled steps $s^3 D_{m,u}/k,s^3\widehat D/k$
  have norm at most $1-\delta/4$ on the promise by (5)
  and the difference bound, for $k$ above a polynomial in
  $L$. Obtain blocks at scale one. For clarity, Hermitian
  dilate a step as off-diagonal blocks $B,B^\dagger$.
  Simulate its smooth scalar arcsine up to the stated
  spectral margin, extending smoothly beyond it. Fourier
  series and bounded-block simulation use only polylogarithmic
  queries to the initial block. Taking the difference of the
  two opposite unitary phases divided by $2i$ realizes the
  sine at scale one. Select the appropriate off-diagonal block.
  This works since the ideal steps reduce the marked sectors.
  To ensure equivariance off the promise, use the same smooth
  functions on the ordered JM slots and average the initial
  orderings. They commute with marked relabeling.

Telescope the difference of the length-$m$ products with one
unscaled difference and $m-1$ scaled steps, with coefficient
$(-1)^m/m$. The total block scale over $m\le M$ and the
adjoints is polylogarithmic. Denote the resulting skew residual
by $Q$. Use $U=VP$, so $V'=V P Q P^\dagger$ up to truncation.
The ordered series for this small residual uses polylogarithmically
many controlled calls to $P$ and the residual block, as in the
[logarithm reduction](merge-logarithm.md). A polynomial time
grid suffices since the truncated products and $P$ have
polynomially bounded first derivatives by the norm estimates.
All local errors can be made polynomially smaller before
composing calls. This proves (1) subject to the physical
matching model and the preceding circuit estimates.

The [checks](../../../tests/test_merge_vacuum.py) compare the
blank compression with physical carrier matrices, the echo
with direct legal moves, and the noncommuting reconstruction
with the compact determinant derivative.
The [integrated comparison](../../../experiments/merge_vacuum.py)
uses the physical blank compression and angular sums, with
the residual computed independently in compact coordinates.
At $k=3$ the operator error against direct degree polar is
$0.0620$ before restoring the residual and below $10^{-11}$
afterward. This is a dense integration test of the identities,
without gate synthesis or an asymptotic size test.
