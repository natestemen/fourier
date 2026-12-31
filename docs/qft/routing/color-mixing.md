# Two old plateaus can make orthogonal inputs nearly parallel

The [many-destination rotation](color-spherical.md) works with a
scalar normalizer on each incoming unitary type. With a second
old plateau, normalizing each of two orthogonal directions
separately can give outputs of overlap **tending to one**.
This happens at separated endpoints in the same harmonic
representations that have a [quasilinear reset](color-harmonic.md).

The obstruction is to that extension of the scalar rule. It
does not rule out a rotation acting jointly on the copies, a
different basis, or a quasilinear Fourier transform.

## 1. Inputs and the wrong operation

Take $p\ge2$, $q=p+1$, $t=u$, and
$$
       \theta=((2u)^{p-1},u,0).
$$
For even $u$ these are on the rounded lattice of spacing $u/2$.
The tensor representation is
$\det^u\otimes\mathcal H_u$ with any fixed slot copy. Work in
[the harmonic realization](color-harmonic.md#1-a-single-phase-convention-in-two-realizations)
after removing the determinant. Set
$$
   v=H_{\mathbf0},\quad P_i=E_{qi}E_{iq},\qquad
   w=\left(P_p-\frac{1}{p-1}\sum_{i<p}P_i\right)v .
$$
The vectors are orthogonal by permutation symmetry on the first
$p$ coordinates. Both have zero weight and are invariant under
the first $U(p-1)$, since the sum over that block is invariant.
They belong to the input of (15). Indeed the physical determinant
projection has full range on the separate determinant lines by
[the nonsingular pair factors](color-tiles.md#2-the-product-formula-including-singular-overlaps),
and earlier rotations at identity preserve this range in the
reachable span. The argument below also shows $w\ne0$.

Put
$$
 X=\sum_{\mathbf r}(-1)^{|\mathbf r|}\sqrt{w_{\mathbf r}}\,
                   |\mathbf r\rangle C_{\mathbf r}
$$
with the original [moments (14)](color-flag.md#an-explicit-final-gate-for-a-band-of-height-one).
The correct answer on the incoming space is $X(X^\dagger X)^{-1/2}$,
with the domain restriction taken first. Compare this to returning
the directions of $Xv$ and $Xw$ separately. The main estimate is
$$
 \frac{\|Xw/u^2-Xv\|^2}{\|Xv\|^2}=O(p/u)
                 \qquad(2\le p\le u).                          \tag{1}
$$
Consequently the normalized overlap tends to one even for
growing $p=o(u)$. The triangle inequality gives worst-input
norm error at least $1/\sqrt2-o(1)$ for any isometry trying to
return those two normalized columns with their assigned phases.
Indeed the correct outputs are distance $\sqrt2$ apart.

## 2. The exchange identity

Write $e_{\mathbf r}=C_{\mathbf r}v$ here **without** unit
normalization, and $R=|\mathbf r|$. The ladder calculation in
[the spin law](color-spherical.md#2-the-ladder-and-its-normalization)
gives $\|e_{\mathbf r}\|^2=m_R/(D_{p,R}\mathbf r!)$.
Commuting an exchange through the transfer gives
$$
 C_{\mathbf r}P_i v=(r_i+1)
        \left(E_{qi}e_{\mathbf r+\mathbf e_i}+R e_{\mathbf r}\right).
                                                               \tag{2}
$$
For verification put $Z=\sum_j x_j E_{jq}$. The adjoint series
for $e^Z E_{qi}e^{-Z}$ ends after two commutators, giving
$E_{qi}+\sum_j x_j E_{ji}-x_i E_{qq}-x_i Z$.
Apply this to $\partial_{x_i}e^Z v$ and take the coefficient
of $x^{\mathbf r}$. On the generating vector $e^Z v$, $E_{ji}$
acts by $x_i\partial_{x_j}$, and $E_{qq}$ acts by negative total
degree. Differentiating these expressions gives precisely (2).
The signs in $X$ are common within a fixed count.

For the part of (2) with a lowering operator use
$\|E_{qi}\|\le u+1$ from the two-mode spin bound, and
$$
 (r_i+1)\frac{\|e_{\mathbf r+\mathbf e_i}\|}{\|e_{\mathbf r}\|}
 =\sqrt{\frac{(r_i+1)(u-R)(u+p+R)}{p+R}}
 \le\sqrt{3u(u-R)} .
$$
At $R=u$ take that part to be zero. In the difference defining
$w$ the other part of (2) has scalar
$R(r_p-(R-r_p)/(p-1))$. Its distance from $u^2$ is at most
$2u(u-R)+2u(R-r_p)$. After dividing by $u^2$, squaring
and using $0\le r_p\le R\le u$, (1) will follow from
$$
             \mathbb E[(u-R)+(R-r_p)]=O(p)                     \tag{3}
$$
under the normalized count masses of $Xv$.

## 3. Concentration at the final destination

At fixed $R$ these masses are proportional to
$w_{\mathbf r}/\mathbf r!$. By [the suffix formula (17)](color-flag.md#what-breaks-for-many-fresh-letters)
the maximum is at $r_p=R$. Every suffix factor is increasing
in its count. The last one's successive ratios are
$(2u+2-j)/(u-j)\ge2$ at $0\le j<R$. For $b=R-r_p$ the
relative mass of any one allocation is at most $2^{-b}$.
There are $\binom{p-2+b}b$ such allocations. The normalizing
sum relative to the maximum is between one and $2^{p-1}$.
Moreover $\mathbb E[(3/2)^b\mid R]\le4^{p-1}$, by the same
binomial sum at $3/4$. Jensen gives $\mathbb E b=O(p)$.

For the maximum at each total, write $a_i=q-i+\theta_i-\theta_q$.
Its unnormalized mass equals
$$
 L_R=\frac{m_R}{D_{p,R}\,u^{\underline R}}
              \prod_{i<p}\frac{a_i}{a_i-R}.
$$
Indeed at this count the first $p-1$ moments are negative
powers of the tilted cosines, and $a_p=u+1$. For $R<u$,
$$
      L_{R+1}/L_R\ \ge\ (u+p+R)/(p+R)\ \ge\ 3/2 .
$$
The mass at any total is at most $2^{p-1} L_R$, and the
grand total at least $L_u$. Thus
$\mathbb E[(5/4)^{u-R}]\le 6\cdot 2^{p-1}$. This proves (3)
and hence (1).

## 4. Small values

With two destinations the normalized inner product is already
large at modest $t$. The comparison concerns vectors in the raw
transfer, without the matrix inverse root.

| $t$ | $2$ | $4$ | $8$ | $16$ | $32$ |
|---|---:|---:|---:|---:|---:|
| Overlap | 0.562392 | 0.812100 | 0.963955 | 0.996659 | 0.999681 |

The [reference](../../../experiments/color_harmonic.py) evaluates
(2) in oscillator occupations. The [tests](../../../tests/test_color_harmonic.py)
also apply the original generators repeatedly on both inputs and
compare the whole two-column Gram for small $p,u$. This family
gives a specific test for an extension of the normalized rotation.
A candidate must keep the two final vectors orthogonal even in
the large-$t$ limit.
