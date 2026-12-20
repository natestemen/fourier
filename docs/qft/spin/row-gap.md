# The spectral gap of the joint row graph

The [joint row inverse](row-inverse.md) reflects about the kernel
of a block row $L$. Both states being exchanged transform by the
same determinant character under the combined residual color and
address action. Can one use a larger gap on this symmetry sector?

For step $h\ge2$, the answer is negative for the gap on this
whole sector. Write $\lambda_{\min}$ for the smallest eigenvalue
on the **output** sector of the block row. With the normalizations
of the [graph reflection](row-inverse.md#4-average-the-output-address-and-reflect-about-a-graph),
$$
        \boxed{\displaystyle
           \frac1{104h}\ \le\ \lambda_{\min}(LL^\dagger)
                                      \ \le\ \frac4h .}
$$
The smallest nonzero singular value is therefore
$\Theta(h^{-1/2})$. Its ratio to the block normalization
$\sqrt{6h+1}$ in the circuit is $\Theta(1/h)$. Even allowing
arbitrary separate scalar rescalings of the even and odd rows,
the ratio of largest to smallest nonzero singular value on this
sector is at least $\sqrt{(h+1)/4}$.

There is also an obstruction **on the actual input**. Uniformly
over unit inputs, the squared norm of the part of the input with
nonzero squared singular values at most $C_*/h$ is
$\Theta(h^{-1/2})$ for an absolute constant $C_*$. Thus the
[controlled walk filter](row-inverse.md#encoding-the-graph-and-detecting-its-kernel)
needs $\Omega(h)$ queries for clean transfer error $o(h^{-1/4})$.
Section 6 specifies the query model.
Section 7 gives the precision tradeoff, including a faster filter
at constant error on the promised inputs.

## 1. Operators and the symmetry sector

Use the [single-step spaces](row-inverse.md#1-the-domain-of-a-single-step)
with $w\ge h+1$, $b=w+h$, $s=b-1$. In the promised shifted sector,
$\mathcal T$ is the space with count $b$ of color zero, and
$\mathcal W\subset\mathcal T$ is the nonzero subspace carrying
$\det^{w-1}$ on the remaining $h$ colors. Use the output space
$$
   \mathcal Y=\mathbb C^2\otimes\mathbb C^h\otimes
                          \mathcal T\otimes\mathbb C^h .
$$
The first factor records even or odd. For $g\in U(h)$ the action is
$I\otimes g\otimes V(g)\otimes\bar g$, where $V$ acts on the
residual colors. Denote its $\det^{w-1}$ subspace by $\mathcal Y_0$.
The output address map
$$
      Ju=\frac1{\sqrt h}\sum_j |\mathrm{odd},j\rangle
                                     \otimes u\otimes |j\rangle
$$
is the $J_*$ of the graph. In particular $J\mathcal W\subseteq
\mathcal Y_0$ and $J^\dagger\mathcal Y_0\subseteq\mathcal W$.

Suppress identity factors on the last address. The
[unscaled Gram matrix](row-inverse.md#3-a-shifted-jm-square-gives-the-gap)
is $H=bI-X$, with
$$
    X=X_0-\sigma_x\otimes Q_{00},\qquad
    X_0=\sigma_z\otimes A+\sigma_x\otimes B,\qquad
    A_{ij}=E_{ji},\quad B_{ij}=Q_{ji}.
$$
These operators preserve $\mathcal Y_0$. We have $X^2=bI+X_0^2$
and $H\succeq I/2$. Consider any positive scalars $a,c$ and put
$D=\operatorname{diag}(a,c)$ on the even and odd factors.
The output Gram takes the form
$$
              K=D H D+\rho JJ^\dagger ,\qquad \rho\ge0.        \tag{1}
$$
The graph uses $a=1/\sqrt h$, $c=1/\sqrt s$, $\rho=1$.
The same bounds below allow a rescaled address branch. All the
block rows intertwine the indicated actions, so their adjoints
send $\mathcal Y_0$ to the corresponding determinant input sector.

## 2. Every positive shifted branch survives the address average

Set
$$
  x_i=b-2i,\qquad d_i=x_i(x_i+1),\qquad
  \mu_i=\sqrt{b+d_i},\qquad 1\le i\le h .
$$
The shifted branching calculation gives
$\operatorname{spec}(X_0^2)\subseteq\{d_i\}$. To see which signs
of $X$ survive, compress onto $J\mathcal W$. In this section use
$J_0=J|_{\mathcal W}$ and write $I_{\mathcal W}$ for the identity
on its domain.

We recall the [residual trace calculation](row-incidence.md#2-a-partial-trace-that-is-scalar-on-every-input)
and its [product evaluation](row-incidence.md#3-the-rational-success-formula).
There the residual width is our $w-1$, the residual size is $r=h$
and $s_0=s$. With $Z=\sigma_z$, $Y=\sigma_x$, write
$$
   X_0^{2k}=I U_k+ZY V_k,\qquad
   X_0^{2k+1}=Z A_k+Y B_k .
$$
The trace here is over the $h$-state first address alone.
On compression to the residual determinant, $\operatorname{tr}V_k=0$,
$\operatorname{tr}A_k=f_k I_{\mathcal W}$, and
$\operatorname{tr}U_{k+1}=s f_k I_{\mathcal W}$, with
$$
     F(t)=\sum_{k\ge0} f_k t^{-k-1}
       =\frac12\left(\prod_{i=1}^h
              \left(1+\frac{2x_i}{t-d_i}\right)-1\right).
$$
The identities hold after splitting by positions of color zero
and thus with arbitrary spectator entanglement. The two correlated
addresses of $J_0$ implement the normalized trace $1/h$ times
this trace on the odd diagonal. In $X X_0^{2k}$ the extra term
with $Q_{00}$ has zero compressed trace since it involves
$\operatorname{tr}V_k$ and $Q_{00}$ preserves $\mathcal W$.
The odd diagonal of $X_0^{2k+1}$ is $-A_k$. Consequently
$$
 \begin{aligned}
 J_0^\dagger(tI-X_0^2)^{-1}J_0
   &=\frac{h+sF(t)}{ht}\, I_{\mathcal W},\\
 J_0^\dagger X(tI-X_0^2)^{-1}J_0
   &=-\frac{F(t)}h\,I_{\mathcal W}.
 \end{aligned}                                                 \tag{2}
$$
The power series prove these identities for large $t$, hence as
rational functions.

The residue of $F$ at $d_i$ is
$$
      c_i=x_i\prod_{j\ne i}
          \frac{d_i-x_j(x_j-1)}{d_i-x_j(x_j+1)}>0 .
$$
Indeed $x_i\ge1$. For $j<i$ both differences are strictly negative
since $x_j\ge x_i+2$, and for $j>i$ both are positive.
Let $P_i$ project onto $X_0^2=d_i$. The projector of $X$ at
$+\mu_i$ is $P_i^+=(I+X/\mu_i)P_i/2$. Taking residues in (2) gives
$$
         J_0^\dagger P_i^+ J_0
           =\frac{c_i}{2h}
              \left(\frac{s}{d_i}-\frac1{\mu_i}\right)
                                                I_{\mathcal W}. \tag{3}
$$
This is positive definite since
$0<d_i\le s(s-1)<s^2$ and $\mu_i>\sqrt{d_i}$.
Thus $P_i^+J_0$ is injective for **each** $i$. Its range lies
in $\mathcal Y_0$ and even in the span generated from $J_0$ by
polynomials in the unscaled $X$.

## 3. Two branches suffice for the upper bound

The orthogonal sum of the images of $P_1^+J_0$ and $P_2^+J_0$
has dimension $2\dim\mathcal W$. Since $J^\dagger$ maps this
sum into $\mathcal W$, it contains a nonzero vector $y$ with
$J^\dagger y=0$. The choice $z=D^{-1}y$ stays in $\mathcal Y_0$
and satisfies $J^\dagger z=c^{-1}J^\dagger y=0$. Hence
$$
 \frac{\langle z,Kz\rangle}{\|z\|^2}
   =\frac{\langle y,Hy\rangle}{\|D^{-1}y\|^2}
   \le (b-\mu_2)\max(a^2,c^2)
   \le 4\max(a^2,c^2).                                        \tag{4}
$$
The last step uses $\mu_2\ge x_2=b-4$. Substituting the graph
scales gives the stated upper bound. The lower bound is the
[full-space estimate](row-inverse.md#3-a-shifted-jm-square-gives-the-gap).

For comparison take a unit vector of $\mathcal W$ and insert it
by $J$, or by its even counterpart. On this determinant $A$
acts as $(w-1)I$. The even and odd diagonal expectations of
$D H D$ are respectively $(h+1)a^2$ and $(b+w-1)c^2$. Therefore
$\lambda_{\max}(K)\ge(h+1)\max(a^2,c^2)$. Together with (4)
this gives the condition number claim, uniformly in $\rho$.
The graph scales attain order $\sqrt h$ by the known upper norm
and lower gap bounds.

## 4. A scalar resolvent on the actual address input

Now take the graph scales in (1), so $K=LL^\dagger$. Put
$\ell=w-1=s-h$. Write $J_e$ for the even version of $J$ restricted
to $\mathcal W$, and $P=J_eJ_e^\dagger+J_0J_0^\dagger$.
On $\mathcal Y_0$ one has the useful identity
$$
                       A=(\ell-h)I+hP .                        \tag{5}
$$
To check it, suppress the even or odd bit and write a vector as
coefficients $v_{ij}$ in $\mathcal T$ for the two addresses.
Differentiating the determinant character under the action
$g\otimes V(g)\otimes\bar g$ and extending to matrix units gives
$$
 E_{ab} v_{ij}=\ell\delta_{ab}v_{ij}
                         -\delta_{ia}v_{bj}+\delta_{jb}v_{ia}.
$$
Thus $\sum_k E_{ki}v_{kj}=(\ell-h)v_{ij}+\delta_{ij}\sum_k v_{kk}$.
The trace vector $\sum_k v_{kk}$ lies in $\mathcal W$, proving (5).

For scalar $t$ near zero define
$$
 \begin{aligned}
 z&=b-\tfrac12(h+s)t, &\delta&=\tfrac12(h-s)t,\\
 \tau&=z^2-b-\delta^2-2\delta(\ell-h)
             =sb-Ct+hs t^2, & C&=4\ell h+2h^2+\ell+2h,\\
 r(t)&=\frac{h+sF(\tau)}{h\tau}, &
 B_*&=C-h(s+\ell)=2\ell h+h^2+\ell+2h .
 \end{aligned}
$$
The desired identity is
$$
 2J_0^\dagger(K-tI)^{-1}J_0
    =\left(1+\frac{t(B_*-hs t)r(t)}
                 {2+t(B_*+2\ell h-hs t)r(t)}\right)
                                               I_{\mathcal W}. \tag{6}
$$

First omit the address update $JJ^\dagger$. Factoring $D$ from
both sides of $DHD-tI$ leaves $zI-X-\delta Z$.
Using $\{X,Z\}=2A$ and (5) gives
$$
     z^2 I-(X+\delta Z)^2=\tau I-X_0^2-2\delta hP .
$$
The compression of $(\tau I-X_0^2)^{-1}$ onto $P$ is $r(t)P$.
Indeed the two diagonal blocks are equal by the expansion of
$X_0^{2k}$ in §2, and the off-diagonal terms vanish by
$\operatorname{tr}V_k=0$. Hence
$$
 (\tau I-X_0^2-2\delta hP)^{-1}J_0
    =\frac{(\tau I-X_0^2)^{-1}J_0}{1-2\delta h r(t)} .
$$
Multiply on the left by $zI+X+\delta Z$, compress by $J_0^\dagger$
and restore the two factors of $D^{-1}$, each acting by $\sqrt s$
on the odd address. By (2) the result is
$$
 J_0^\dagger(DHD-tI)^{-1}J_0
       =\frac{n(t)}{d(t)}I_{\mathcal W},\qquad
 n=s\big((z-\delta)r-F(\tau)/h\big),\quad d=1-2\delta h r .
$$
On $\mathcal Y_0$, $JJ^\dagger=J_0J_0^\dagger$. Restoring this
update changes the scalar $n/d$ into $n/(n+d)$ by the resolvent
identity. Finally $z-\delta=b-ht$ and
$sF(\tau)/h=\tau r-1$ give $n-d=t(B_*-hs t)r$, proving (6).

## 5. The mass of the small singular values

For a unit $u\in\mathcal W$, the
[graph identity](row-inverse.md#4-average-the-output-address-and-reflect-about-a-graph)
gives two orthogonal unit vectors
$$
   x_+=\tfrac1{\sqrt2}(Mu,u)\in\ker L,\qquad
   x_-=\tfrac1{\sqrt2}(Mu,-u)\perp\ker L .
$$
Since $Lx_-=\sqrt2 J_0u$, (6) is exactly the generating function
for the inverse moments of the positive squared singular value
$\lambda$ sampled from the spectral measure of $L^\dagger L$
on $x_-$. Indeed, by singular decomposition,
$$
      \mathbb E_{x_-}\frac{\lambda}{\lambda-t}
         =2\langle J_0u,(K-tI)^{-1}J_0u\rangle .
$$
All constants below are uniform over $w\ge h+1$ and $u$.

We first estimate $r_0=r(0)$ and $r'_0=r'(0)$. At $\tau_0=sb$,
$$
   1+2F(\tau_0)
        =\prod_{i=1}^h\frac{2i}{2i-1}
                       \frac{s+x_i}{s+x_i+1}
        =\Theta(\sqrt h).
$$
The logarithm of the first product is
$\tfrac12\sum_{i=1}^h 1/i+O(1)$, and the second product is
bounded below by a constant since $s\ge2h$.
Differentiating the product gives
$$
 -F'(\tau_0)
    =\left(F(\tau_0)+\tfrac12\right)
       \sum_i\frac{2x_i}
        {(\tau_0-d_i)(\tau_0-x_i(x_i-1))}
    =\Theta(\sqrt h/s).
$$
The summands are $O(1/(s i^2))$ using
$\tau_0-d_i=(2i-1)(s+x_i+1)$ and
$\tau_0-x_i(x_i-1)=2i(s+x_i)$. The first term is
$\Omega(1/s)$. Since $C,B_*=\Theta(hs)$,
$$
 r_0=\Theta(1/(s\sqrt h)),\qquad
 r'_0=\frac{C}{\tau_0}\left(r_0-\frac{s}{h}F'(\tau_0)\right)
                                    =\Theta(\sqrt h/s).
$$
The coefficients of $t$ and $t^2$ in (6) now give
$$
 \begin{aligned}
 \mathbb E_{x_-}\lambda^{-1}
    &=B_* r_0/2=\Theta(\sqrt h),\\
 \mathbb E_{x_-}\lambda^{-2}
    &=\frac{B_*r'_0-hs r_0}{2}
               -\frac{B_*(B_*+2\ell h)r_0^2}{4}
                                      =\Theta(h^{3/2}).
 \end{aligned}                                                  \tag{7}
$$
In the second line the leading term has order $h^{3/2}$ while
the subtractions are $O(\sqrt h)$ and $O(h)$, respectively.

Put $Y_*=1/\lambda\le104h$. For sufficiently small fixed
$\alpha>0$, (7) implies
$$
   (104h)^2\Pr(Y_*\ge\alpha h)
     \ \ge\ \mathbb E Y_*^2-\alpha h\,\mathbb E Y_*
     \ =\ \Omega(h^{3/2}).
$$
The first moment gives the matching upper bound by Markov's
inequality. Taking $C_*=1/\alpha$, we conclude
$$
       \Pr_{x_-}\big(1/(104h)\le\lambda\le C_*/h\big)
                                           =\Theta(h^{-1/2}).  \tag{8}
$$
The actual clean input $(Mu,0)=(x_++x_-)/\sqrt2$ has half
this probability on the same interval.

## 6. Consequence for filtering the implemented walk

Consider circuits with arbitrary work-only unitaries between
controlled queries to the [two-reflection walk](row-inverse.md#encoding-the-graph-and-detecting-its-kernel)
or its inverse. Count each individual walk application in a power.
The work starts and must end blank. On an eigenphase $\phi$, the
resulting work vector $v(\phi)$ after $T$ queries obeys
$$
                     \|v(\phi)-v(0)\|\le T|\phi|
$$
by replacing one query at a time. This model includes the
coherent time filter and its reversal.

The desired transfer maps $(x_++x_-)/\sqrt2$ to
$(x_+-x_-)/\sqrt2$. Error $\epsilon$ thus requires
$\|v(0)-|0\rangle\|\le\sqrt2\epsilon$ on the kernel component.
For $\lambda$ in (8), the walk phases
$\pm2\arcsin\sqrt{\lambda/(6h+1)}$ have magnitude $O(1/h)$.
For $T$ smaller than a sufficiently small constant times $h$
and $\epsilon=o(h^{-1/4})$, the work vector there stays at distance
at least one from the required $-|0\rangle$. The orthogonal
eigenphase components from (8) then contribute
$\Omega(h^{-1/4})$ vector error, a contradiction. Hence $T=\Omega(h)$.

This last conclusion uses the implemented normalization
$\sqrt{6h+1}$ and the specified filtering model. It does not
preclude a cheaper implementation of the column, a different
preconditioner, or a circuit acting directly on the data between
walk queries. The claim is local to one transfer and gives no
general gate lower bound for the full raising product or QFT.

The same lower bound holds if a controlled query may also apply
either individual reflection. In each singular plane choose the
input line as $(1,0)$ and the pulled-back output line as
$(\sin(\phi/2),\cos(\phi/2))$, for the positive phase magnitude
$\phi$. At zero the input line has exactly the kernel action of
both reflections. Changing the phase magnitude from zero to
$\phi$ changes each query by $O(\phi)$ in operator norm. A
hybrid on each plane therefore gives the same conclusion, now
with the two-dimensional plane included in the output norm.
This also works for the lower bound in §7.

## 7. Precision versus query count for one transfer

There is a faster version of the same filter at coarse precision.
For all sufficiently small $\epsilon>0$ and large $h$, the query
count in §6 obeys
$$
  \Omega\!\left(\min\{h,\sqrt h/\epsilon^2\}\right)
     \ \le\ T_{\rm opt}\ \le\
  O\!\left(\min\left\{\frac{\sqrt h}{\epsilon^2},
        h\left(1+\log_+\frac{1}{\epsilon h^{1/4}}\right)\right\}\right),
$$
where $\log_+ x=\max(0,\log x)$. The bounds are for the clean
transfer on its promised inputs. A uniform reflection over a
whole symmetry sector need not enjoy the coarse-precision saving.

### Spectral mass over a range of scales

For $1/h\le y\le y_0$ with a sufficiently small absolute $y_0$,
the product for $F$ gives
$$
           1+2F(sb+Cy+hs y^2)=\Theta(y^{-1/2}).
$$
Indeed its $i$th factor is $1+u_i$ for
$$
     u_i=\frac{2x_i}{(2i-1)(s+x_i+1)+Cy+hs y^2}.
$$
The indices $i<hy$ contribute $O(1)$ to the logarithm, since
$u_i=O(1/(hy))$. For $i\ge hy$, omitting $Cy+hs y^2$ changes
$u_i$ by $O(hy/i^2)$, since the remaining denominator is at
least $is$. Also $2x_i/(s+x_i+1)=1-O(i/s)$. Consequently
$$
           \log(1+u_i)=\frac1{2i}
                +O\!\left(\frac1s+\frac{1+hy}{i^2}\right).
$$
Summing gives $\tfrac12\log(1/y)+O(1)$ as claimed.
Taking $y_0$ small makes $F=\Theta(y^{-1/2})$, and therefore
$r(-y)=\Theta(1/(sh\sqrt y))$ since $s\ge 2h$.
Equation (6) at $t=-y$ gives
$$
  D_*(y):=\mathbb E_{x_-}\frac{y}{\lambda+y}
    =\frac{y(B_*+hs y)r(-y)}
              {2-y(B_*+2\ell h+hs y)r(-y)}
    =\Theta(\sqrt y).                                          \tag{9}
$$
Here the denominator is $2-O(\sqrt y)$. The upper bound
$D_*(y)=O(\sqrt y)$ also holds for $0<y<1/h$ by (7).

Choose a sufficiently large absolute constant $R$ and restrict
to $1/h\le y\le y_0/R$. On $\lambda>Ry$,
$y/(\lambda+y)\le (2/R)\,Ry/(\lambda+Ry)$. Thus
$$
  D_*(y)-\tfrac2R D_*(Ry)
       \ \le\ \Pr_{x_-}(\lambda\le Ry)
       \ \le\ 2D_*(Ry).
$$
By (9) the probability is $\Theta(\sqrt y)$, since the subtracted
term is $O(\sqrt{y/R})$.

### Matching filters up to logarithms

For the lower bound take $y=\max(1/h,A_*\epsilon^4)$ for a large
absolute $A_*$. Taking $\epsilon$ sufficiently small and $h$
large ensures $y\le y_0/R$. On $\lambda\le Ry$ the phase size is
$O(\sqrt{y/h})$. By the same hybrid as in §6, fewer than a small
constant times $\sqrt{h/y}$ queries leave vector error at least
a constant times $y^{1/4}$, greater than $\epsilon$ by choosing
$A_*$ large enough.

For the upper bound use a single uniform time register of length
$N$, give sign $+1$ on zero and $-1$ elsewhere after unpreparing
the time superposition, and undo the filter. The kernel sign
is exact. On nonzero squared singular value $\lambda$ the
[geometric sum bound](row-inverse.md#encoding-the-graph-and-detecting-its-kernel)
bounds the squared error by
$$
     4\min\{1,y/\lambda\}\le 8y/(\lambda+y),\qquad
                                   y=(6h+1)/N^2 .
$$
Averaging gives squared error $O(\sqrt y)$, so rounding
$N$ up to a power of two of order $\sqrt h/\epsilon^2$ suffices.
Alternatively, with $N$ a sufficiently large constant times $h$,
one register gives error $O(h^{-1/4})$ and has zero-register
amplitude at most $1/4$ at each nonzero phase by the full gap.
Use independent registers and give positive sign only on all
zeros. Each additional register reduces the vector error by a
factor of at least four. This proves the second upper bound.
Under the usual small error budget per step in a long product,
the saving at coarse precision alone does not lower its height
exponent.

The [numerical checks](../../../tests/test_row_circuit.py)
compare the scalar resolvent against a direct matrix solve on
small shifted sectors. They also extract the first two moments
from the [product formula](../../../experiments/row_circuit.py)
by contour integration and check (9) over several width scales.
