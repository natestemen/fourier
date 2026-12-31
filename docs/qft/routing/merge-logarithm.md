# Grouping every large deletion length into a matrix logarithm

At $p=k$ the [wide-tail example](merge-tradeoff.md#5-a-concrete-large-correction-that-survives-the-sweep)
has an order-$k$ entry at **each fixed positive deletion length**.
Both marked widths in that example equal $k/2$. Here is a
reduction covering the example and every pair with
$\max(\alpha_1,\beta_1)\le k/2$. The rank and the Durfee size
are unrestricted. All labels are after the parity twist.

Write $s=\sqrt{k/p}$ and use the [product connection](merge-product.md)
$\partial_s U=U\,\mathcal A(s)$. Let $D_s$ be positive in
the compact Pieri basis, with $-D_s$ the one-deletion part of
$\mathcal A$. This weighted deletion acts on physical matching
registers by the construction below. Set
$$
       Z_s=\frac{s^3}{k}D_s,\qquad
       \mathcal L(s)=\frac{k}{s^3}
           \big(\log(I+Z_s^\dagger)-\log(I+Z_s)\big).           \tag{1}
$$
Use the continuous limit at zero. The logarithms terminate by
nilpotence. The sign gives $D_s^\dagger-D_s$ at first order.

**Reduction.** The residual $\mathcal A-\mathcal L$ has an
approximate block of constant normalization at cost
$\widetilde O(k)$ per query. Thus a quasilinear circuit for
controlled evolution $P'=P\mathcal L$, $P(0)=I$, through any
$s\in[0,1]$ on these types would give a quasilinear signed
replacement. Indeed write $U=VP$. Then
$V'=V P(\mathcal A-\mathcal L)P^\dagger$. This residual is
simulated in reverse parameter order by the time-ordered
series with polylogarithmically many calls. $P(1)$ is applied
first. The open operation involves only one weighted edge
operator, though it is generally nonnormal and varies with $s$.

## 1. Uniform tails before any circuit choices

Write $E=A^\dagger/\sqrt k$ for ordinary deletion. Its block
from $j$ to $j+1$ holes has physical normalization
$(j+1)\sqrt{(k-j)/k}$ by choosing an occupied edge and, in
reverse, a pair of holes. The compact entries are nonnegative.
Let $m\ge1$ and $h=j+m\le w=\lfloor k/2\rfloor$.
Use equations (1), (3) and (5) of the product connection.
Relative to $E^m$ the absolute multiplier of the $m$-deletion
part of $\mathcal A$ is
$$
 \frac{(s^3/k)^{m-1}}m
 \sqrt{\frac{C_{p+j,k-j}(\nu)}{C_{p+h,k-h}(\lambda)}}
 \sqrt{\frac{p^m}{(p+h)_m}}
 \prod_{\gamma\in(\alpha,\beta)}\prod_{y\in\gamma/\nu}
                    \left(1+\frac{m}{p+j-c_y}\right)^{1/2}
 \prod_{x\in\nu/\lambda}\frac{p}{p+j+1-c_x}.                   \tag{2}
$$
Here $c_x$ is content and $(p+h)_m$ is falling. The $C$ ratio
is bounded by a constant since all row lengths are at most
$k/2$. The next square root is at most one.

Each old strip has $j$ distinct integer contents at most $w-1$.
On the two axes together the old strip product is at most
$$
 \prod_{v=0}^{j-1}\left(1+\frac m{p+j-w+1+v}\right)
 =\prod_{u=0}^{m-1}\left(1+\frac j{p+j-w+1+u}\right)
 \le (3/2)^m .
$$
The contents of the deleted strip are also distinct, giving
an upper bound $\prod_{u=0}^{m-1}p/(p+j+2-w+u)$ on the last
product. Pair this with the step scales in $E^m$. For every $u$,
$$
 \frac{j+u+1}{k}\frac{p}{p+j+2-w+u}\le\frac12 .
$$
Indeed $j+u+1\le w$ and one can take the larger of the
endpoint values at $p=k$ and $p=\infty$. Entrywise domination
by the nonnegative compact matrix gives a norm bound
$C k(3/4)^m/m$ for each rank block, hence for their direct sum.
This argument does not pay for the number of channels.

## 2. A physical block for one step

Use step $u$, $0\le u<m$, out of a starting rank with $j$
holes. Write $l=j+u$ for the current number of holes. For
one deletion of content $x$ let
$$
 f=1+(l+1-x)/p,\quad
 f_-=f-u/p,\quad f_+=f+(m-u-1)/p,\quad
 a_l=\min(1,1+(l+1-w)/k).
$$
Keep only $0\le u\le l<w$. Denote the corresponding step in
the product formula by $D_{m,u}$. Its multiplier on $E$ is
$$
 e^{H_l}\sqrt{1+1/(pf)}\,\frac{f}{f_- f_+}.                    \tag{3}
$$
Here $H_l$ is the rank and content scalar (10) of
[the physical generator](merge-product.md#5-factoring-the-physical-generator).
The one-step $D_s$ uses the same formula with $f_-=f_+=f$.
All step products below are ordered on the input from $u=0$
up to $m-1$. In products of $D_s$ one can impose the same
intermediate count constraints since prior steps each increase
the count by one.

For $m\le M=O(L)$ with $L=2+\lceil\log((k+2)/\epsilon)\rceil$,
both kinds of step have a physical block at scale $\rho k$
for an absolute $\rho<1$, say $0.9$, at large enough $k/M$.
The real content $x$ is at most $w-1$, so $f\ge a_l\ge1/2$.
The last two factors in (3) have absolute product at most
$(1+O(M/k))/a_l$. The old strip bound with one step gives
$e^{H_l}\le (3/2)e^{O(1/k)}$ since the occupied log difference
costs $O(1/k^2)$ per box. Finally $(l+1)/(k a_l)\le1/2$.
The product of scales before allowing synthesis slack is thus
at most $k(3/4+O(M/k))$. Use a fixed few percent slack at each
of the two scalar operations. Rank control can pad each step
to the same bound. Small $k/M$ means $k=\mathrm{poly}(L)$,
where the [polynomial circuit](merge-shift.md) suffices directly.

Here are implementation details for achieving the slack without
hidden labels.

* Use the [ordered occupied and hole slots](merge-product.md#5-factoring-the-physical-generator)
  to compute the **block** for $H_l$ by summing functions of
  JM elements. Use the same logarithm expansions with
  reciprocals on normalized JM spectra in $[-1,1/2]$.
  For example $v=J_i/k+1/4$ lies in $[-3/4,3/4]$ and
  $v=\arcsin(\sin(2v))/2$. The absolute series weight is
  $\pi/4$, and the geometric reciprocal expansion about
  $J_i/k=-1/4$ has ratio coefficient at most $4/5$. The
  sine magnitude is at most $\sin(3/2)<1$. This gives
  constant absolute weight and logarithmic degrees up to
  log factors for each normalized reciprocal. Products,
  logarithms and the exponential then have constant block
  scales by their series, as $k$ is large and the summed
  logs have bounded scale.
* For $x$, use the [distinguished edge](merge-shift.md#adding-an-edge)
  in reverse. Keep the erased source distinguished and apply
  the JM function on the side of the targets before erasing
  the distinction. The difference of occupied content sums
  is exactly $x$. In particular one can multiply $E$ by
  functions of $x$ using the same two proposals as above.
  The relevant spectra lie in $[-1,1/2]$ after scaling:
  at fixed source mask the occupied target type is a
  subshape of the marked target type by restriction.
  The distinguished permutation has this type before
  acting by the JM function. Thus the same expansions
  work for $1/f,1/f_-,1/f_+$ and the square root in (3).
* These first blocks have bounded but possibly larger constant
  scales. Bring them to the stated scales, with fixed slack,
  by uniform singular value amplification. Specifically use
  an odd bounded polynomial approximating linear rescaling
  up to the known maximum with fixed distance to saturation,
  with logarithmic degree in the inverse error. This is the
  [uniform amplification primitive of Gilyén et al., Theorem 30](https://arxiv.org/pdf/1806.01838#page=29).
  Apply it to the scalar blocks before composing with the
  edge proposals. In the distinguished space the bounded
  spectral interval is invariant under the JM function.
  On the original input $e^{H_l}$ preserves both types.
  Thus only those intervals need accuracy.

It follows also that $\|D_s\|\le\rho k$ on the promise, so the
terms of (1) have norm tail bounded by a geometric series times
$k$. Both logarithms and (2) may now be cut at $M=C L$.

## 3. Subtracting before normalization

At a single step the only difference from $D_s$ in (3) is
$$
 \frac{f}{f_-f_+}-\frac1f
   = \frac{u}{p f_- f_+}
       -\frac{m-u-1}{p f f_+}.                                 \tag{4}
$$
This representation has scale $O(m/k)$ by the same bounded
reciprocals. Thus the physical block for the step difference
costs $O(m)$ in normalization including the scale of $E$.
One must implement (4) explicitly to obtain this saving.

Compare the ordered product of $m$ steps to $D_s^m$ by telescoping.
For each position use one difference block, exact weighted
steps on one side and one-deletion steps on the other. The
$(-1)^m(s^3/k)^{m-1}/m$ coefficient is common. The $m$ terms
of this difference together have block scale at most
$$
                      C m\,\rho^{m-1} .
$$
These scales are summable independently of $k$. Add the negative
adjoint and use a signed combination over $m$ to obtain the claimed
residual. Each query costs $\widetilde O(k)$ gates, with the
intermediate ranks and step numbers as coherent controls. Use
inverse polynomial local errors and compare with the ideal
equivariant blocks before telescoping errors in the simulation.
First derivatives grow at most polynomially by the same estimates
on the rational functions and geometric tails, so a polynomial
time grid suffices.

This isolates the effect of arbitrarily many simultaneous
deletions at widths up to $k/2$. A direct simulation of (1)
still has a normalization of order $k$ in the wide-tail example.
The logarithm in (1) involves both raising and lowering.
Exponentiating a single triangular logarithm by a matrix power
would miss the ordering of these two actions. The physical
implementation of the propagator $P$ at strictly quasilinear
cost remains open in general. The [blank-source construction](merge-vacuum.md)
gives a proposed exponent arbitrarily close to one on a wider
promise by absorbing another small term into the residual.

The [compact checks](../../../tests/test_merge_logarithm.py)
compare the telescoped correction to the derivative of direct
incidence QR. The [reference code](../../../experiments/merge_logarithm.py)
uses the terminating log polynomial, so there is no branch choice.
