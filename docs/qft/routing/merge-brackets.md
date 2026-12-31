# Deterministic order doubling for extensive brackets

Here is a way to reduce the cost of high splitting order in the
[auxiliary-target approach](merge-auxiliary.md#7-keeping-track-of-the-order).
It applies also when the [mean-field construction](merge-reservoir.md)
is unavailable. For the signed determinant itself the latter has
the stronger width-gap bound.

**Order lemma.** Let $V(t)$ be a real product formula for $e^{t^d H}$
through degree $b\ge3$, with $d=1$ or $2$. There is a single product of
$O(b^2)$ scaled copies $V(ut)^{\pm1}$ matching the target through
degree $2b+1$. All scales are real in $[0,2]$. The scaling constants
are universal for $b,d$. Consequently order $R$ costs
$$
                \exp(O((\log R)^2))                              \tag{1}
$$
in both number of stages and sum of absolute coefficients, starting
from order three. The implicit constants here are **very large**.

The argument is formal through a finite degree. It uses no convergence
of a logarithm at extensive time. For related work with randomized
corrections see [Cho, Berry and Hsieh](https://arxiv.org/abs/2210.11281).
Here the approximation itself is a deterministic unitary whenever
the constituent exponentials are unitary.

## 1. Put the error at a chosen position

Write $V_u=V(ut)$, $L_x=e^{x t^d H}$. Work modulo $t^{2b+2}$ and put
$$
         V_u=L_{u^d}(I+D(u)),\qquad
         D(u)=\sum_{j=b+1}^{2b+1}u^j t^j D_j.
$$
Any two defects multiply to zero in this quotient, even with arbitrary
nonnegative-degree factors in between. For a positive integer $q$
start with $V_{1/q}^{q^d}$. Its right defect is
$$
           \sum_{r=0}^{q^d-1}\mathrm{Ad}(L_{-r/q^d})D(1/q).
$$
A correction must cancel the moments in $u$ as well as the positions
of the defects along the target evolution. To do this, choose a scale
$u$, a position $\xi$, and a small real increment $z$. Set
$$
  \Delta=(u+z)^d-u^d,\qquad \eta=\operatorname{sign}(\Delta),
  \quad v=|\Delta|^{1/d},\quad m=\min\{u^d,(u+z)^d\},\quad c=\xi^{1/d}.
$$
Append to the **right** the following product with zero target time
$$
              V_c^{-1} V_u^{-1} V_v^{-\eta} V_{u+z} V_c .     \tag{2}
$$
Its value minus identity is
$$
 \mathrm{Ad}(L_{-\xi})
      \left[D(u+z)-D(u)-\eta\,\mathrm{Ad}(L_{-m})D(v)\right].
$$
Indeed a forward copy contributes at the time to its right. An
inverse copy contributes with a minus sign at the time to its
right less its own positive duration. The two exterior copies
cancel their defects. For the middle copy the two possible positions,
measured from $\xi$, are $u^d$ for $\Delta\ge0$ and $(u+z)^d$ for
$\Delta<0$. The correction vanishes at $z=0$. The middle copy keeps
the target time exact while its defect is at least quadratic in $z$.

## 2. The scalar equations

Put $h=\lfloor b/d\rfloor$. Take one product (2) for each pair of nodes
$$
   u_i=\frac{b+i}{2b}\quad(0\le i\le b),\qquad
   \xi_s=\frac{s}{h}\quad(0\le s\le h)
$$
with an independent increment $z_{is}$. Their order is immaterial
through degree $2b+1$. For $b+1\le j\le 2b+1$, $0\le\ell\le h$, set
$$
 \begin{split}
 F_{j\ell}(z)={}&q^{-j}\sum_{r=0}^{q^d-1}(r/q^d)^\ell\\
  &+\sum_{i,s}\Big(
     ((u_i+z_{is})^j-u_i^j)\xi_s^\ell
        -\eta_{is} v_{is}^{j}(\xi_s+m_{is})^\ell
             \Big).
 \end{split}                                                    \tag{3}
$$
Use $0^0=1$. Expanding the conjugations shows that
$t^{j+d\ell}\operatorname{ad}_H^\ell D_j$ has multiplier
$(-1)^\ell F_{j\ell}/\ell!$. Solving $F=0$ suffices. The extra
equations with $j+d\ell>2b+1$ give a rectangular grid with
a factored Jacobian.

Here is a uniform existence bound. The derivative at zero is
$$
 A_{j,\ell;i,s}=j u_i^{j-1}\xi_s^\ell,\qquad
                  \|A^{-1}\|_\infty\le 2^{10b}.
$$
In fact the rows of the inverse of the power matrix
$(u_i^a)_{a,i=0}^b$ are the coefficient lists of the Lagrange
polynomials. Each row has absolute sum at most
$2^b(2b)^b/(i!(b-i)!)\le(8e)^b$.
The residual column factor $u_i^b$ costs at most $2^b$ on inversion
and $1/j$ costs at most one. The second power matrix costs at most
$(4e)^h$ by the same argument. Multiply the two bounds.

On $\|z\|_\infty\le \rho\le1/16$ one has
$$
                 \|F'(z)-A\|_\infty\le 2^{12b}\rho .
$$
For the first term in each summand use
$j(j-1)(17/16)^{j-2}\rho$ for the change of its derivative.
For the last term use
$$
        3\cdot 2^\ell\left((j/d)(3\rho)^{j/d-1}
                            +\ell(3\rho)^{j/d}\right).
$$
This follows from $|\Delta|\le 3\rho$, $\xi_s+m\le2$ and the
one-sided derivative bounds $|\Delta'|,|m'|\le3$. The whole
term is continuously differentiable across the sign change
since $j/d\ge2$. Summing at most $(b+1)^2$ entries gives the claim.

Take $\rho=2^{-24b}$ and $q=2^{60}$. The map $z\mapsto z-A^{-1}F(z)$
has Lipschitz constant at most $2^{-2b}$ on the ball, and its
displacement at zero is at most
$2^{10b} q^{d-b-1}\le 2^{-30b}$. Hence it maps the ball into
itself and has a fixed point. All scales in (2) are then at most two.
Iteration uses polynomial work in $b$ and the requested bit precision.
The power sums can be computed by telescoping successive differences
of powers. The matrices and sums have polynomial bit growth for
fixed-precision evaluation with polynomial guard bits by the displayed
bounds. If the sign of $\Delta$ is unresolved to $2^{-2P}$ accuracy,
omit a middle pulse of scale $O(2^{-P})$ for $P$-bit accuracy.
In applications, round the primitive times to the required gate error
using their norm bounds and telescoping. For the translation trick
evaluate the shifted sampling points by arithmetic.

## 3. Cost and a limitation of the recursion

The number of copies in one lift is at most
$q^d+5(b+1)(h+1)$. The sum of their scales is at most twice this.
Iteration with $b\mapsto 2b+1$ gives (1), since the sum of the
logarithms of the orders is $O((\log R)^2)$. For sums start with
an order-four splitting by the usual triple composition of a
symmetric second-order sweep. For $H=[A,B]$ start with
$G(t/\sqrt2)G(-t/\sqrt2)$ where
$G(t)=e^{tA}e^{tB}e^{-tA}e^{-tB}$. Its cubic terms cancel.
For a time-dependent right equation the translation generator
is simply one of the letters, with net shift controlled exactly
by the target time.

One can trade longer pulses for fewer calls. Start instead with
just $V_{1/q}$ and replace the first term of (3) by
$q^{-j}\mathbf1_{\ell=0}$. The contraction estimate only improves.
The resulting product targets $e^{(t/q)^d H}$. Replace $t$ by $qt$
throughout. This gives **$1+5(b+1)(h+1)$ calls**, each with scale
at most $2q$, and the same asymptotic bound (1) on absolute time.
The large excursion still matters when choosing the segment size.

There is a barrier to making (1) polynomial by reducing the copy
count in a universal doubling step. Suppose the step must work for
**every formal unitary curve** of order $b$, using only forward
and inverse scaled copies. Test it on the scalar curves
$\exp(i(t^d+\sum_{j=b+1}^{2b+1} a_j t^j))$ with arbitrary real
$a_j$. Aggregate signs at each distinct nonzero scale $u$ into a
weight $m_u$. Necessarily
$$
       \sum_u m_u u^d=1,\qquad
       \sum_u m_u u^j=0\quad (b+1\le j\le2b+1).
$$
If at most $b+1$ distinct scales have nonzero weight, a Vandermonde
system forces every $m_u u^{b+1}=0$. Thus even one doubling needs
at least $b+2$ calls. Repeated universal doubling with each call
charged separately incurs $\exp(\Omega((\log R)^2))$ calls at
the bottom. This argument allows negative scales. It leaves open
methods that exploit the inner word, share its pulses, use other
primitives, or avoid repeated doubling. It gives no lower bound
for the physical determinant or the Fourier transform.

## 4. Consequences for the extensive bracket method

Retain the hypotheses and estimates of the
[order analysis](merge-auxiliary.md#7-keeping-track-of-the-order),
with $L=2+\log((k+2)/\epsilon)$. For the width gap at $p=k$, take
$R=\lceil\log(k+2)\rceil+4$. Then $k\le e^a$ for every order
$a\ge R$. Use (1) through $R+2$ instead of the triple compositions
in that analysis. Its coefficient and stage budget can be taken as
$$
                    D=L^C\exp(C(\log R)^2).
$$
Indeed a length-$a$ contribution costs at most $D^{O(a)}$
by the same conjugation expansion, now absorbing $k$ in $e^a$.
The final integral remainder can still afford a fixed polynomial
in $k$ at degree $J=\lceil C_0 L\rceil$, with $C_0$ large enough.
Choosing segment parameter $|t|\le D^{-C'}$ pays for the total
absolute time, keeps every translated sample in the extension
interval and retains the exponentially small tail. Interpolation
nodes stay polynomial in $L$. The finite number of nested levels
then costs
$$
        \widetilde O\left(k\exp(O((\log\log(k+16))^2))\right).   \tag{4}
$$
This uses the extensive bracket estimate alone. The
[reservoir circuit](merge-reservoir.md) gives quasilinear cost on
this sector by a different mechanism.

For a square box on one axis, the same substitution gives
quasilinear cost from the auxiliary-target argument for every
fixed $c>0$ with
$$
   w\le k\exp\left(-\frac{\log(k+2)}
                              {\exp(c\sqrt{\log\log(k+16)})}\right).
$$
Indeed take $R=\lceil64\exp(c\sqrt{\log\log(k+16)})\rceil+2$.
Then $k(\sqrt{w/k})^{R/16}\le1$ and (1) is polynomial in $L$.
If $\sqrt{w/k}>L^{-A}$ for a fixed required $A$, the box bound
implies $\log(k+2)\le 2A\log L\exp(c\sqrt{\log\log(k+16)})$.
Consequently $(\log\log(k+16))^2=O_{A,c}(\log L)$ and (4) already
suffices. Otherwise the increasing-order argument for the frozen
generator and its derivatives applies as written. The remaining
singular case where both marked first rows approach $k$ without
the width gap is outside these estimates.

## 5. Small checks

The [moment solver](../../../experiments/merge_brackets.py)
emits the pulse list with compressed repeats. Its
[tests](../../../tests/test_merge_brackets.py) recover all moments
from the emitted offsets, including the proof value $q=2^{60}$.
Independent matrix series on two disjoint source batches at $k=2$
check the sum from degree four to nine at $q=8$ and the commutator
from degree three to seven at $q=32$. These use respectively
$8+125=133$ and $32^2+40=1064$ copies before removing zero pulses.
The smaller $q$ values are empirical examples only.
