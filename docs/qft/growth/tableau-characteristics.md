# Uniform tableaux of any subshape of a rectangle

15 December 2026. Write $f^\lambda$ for the number of standard Young
tableaux of $\lambda$. For any public $p,r$, the clean controlled map
$$
 |\Lambda\rangle|0\rangle\ \longmapsto\
 |\Lambda\rangle\frac1{\sqrt{f^\Lambda}}
                \sum_{T\in{\rm SYT}(\Lambda)}|T\rangle
                 \qquad(\Lambda\subseteq(r^p))                 \tag{1}
$$
has a bounded-arity construction of cost $\widetilde O(pr)$ at vector
error $\epsilon$, uniformly on superpositions with an arbitrary reference.
The tilde includes fixed powers of $\log(2pr/\epsilon)$. Copying the
basis records gives the positive paired state $\Phi_\Lambda$. This
includes **every subshape** of a $D$-square in $\widetilde O(D^2)$
gates, including very thin subshapes. The cost is in the area of the
supplied box. For sparse diagrams with large minimum bounding box it
can exceed the number of boxes in $\Lambda$ by a polynomial factor.
The [local-rate refinement](sparse-tableau.md) uses the
characteristic estimate below to replace the area by a public
cap on the number of boxes for straight diagrams.

The circuit reuses the common-tape hook walks, parallel iteration and
conditional tape erasure of the [rectangle sampler](square-sampler.md).
The new step is an exit-probability bound for a **deterministic arbitrary
endpoint**. The proof uses a continuous-time deletion process and its
complex characteristic curves. Neither process is simulated by the
circuit. The argument also permits a fully specified prefix inside a
rectangle with a free complementary suffix, as described in §5.

## 1. The probability bound needed by the circuit

Transpose so $p\le r$. Fix the input shape $\Lambda$ of size $N\le pr$.
Empty shapes are trivial. Write $\lambda_m$ for the prefix of size $m$
of a uniform standard tableau of $\Lambda$. At a removable corner of
content $x$ (column minus row) set
$$
 q_\lambda(x)=f^{\lambda-\square}/f^\lambda,\qquad
 q_*(\lambda)=\max_x q_\lambda(x).
$$
Set missing rates to zero. Deletion with these probabilities gives the
prefix process, since each fixed prefix has the same number of completions.
In particular, conditional on $\lambda_M$, everything at earlier sizes
has the law for a uniform tableau of that shape.

Let $L$ be a sufficiently large integer multiple of
$\lceil\log(2(pr+2)/\epsilon)\rceil$. With probability at least
$1-\operatorname{poly}(pr,L)e^{-L}$, simultaneously for $1\le m\le N$,
$$
 \boxed{\displaystyle
 q_*(\lambda_m)\le H\left(\frac r{\sqrt{Nm}}+
                             \frac1{\sqrt{N-m+1}}\right),
          \qquad H=\operatorname{poly}(L).}                    \tag{2}
$$
In particular, when $N$ is small inside the supplied rectangle, the
first term costs $O(r)$ on summation over $m$. Replacing $N$ under
that square root by $pr$ without a density hypothesis would give a
stronger estimate than the one proved here.

## 2. Continuous deletion and concentration along a characteristic

Start from any diagram $\nu$ of size $M\ge1$ and width and height at
most $d\le M$. Run the deletion chain in continuous time with rate
$r_x=mq_\lambda(x)$ at a removable content of a current size-$m$
shape. The total rate is $m$. The empty state is absorbing. Write
$R_s$ for the following rational function of the shape at time $s$,
with $a_i=\lambda_i-i$ and any fixed padding height $h\ge\ell(\nu)$,
$$
 R(z)=(z+h)\prod_{i=1}^h\frac{z-a_i-1}{z-a_i}
      = z-\sum_x\frac{r_x}{z-x}.                              \tag{3}
$$
This is [the hook residue formula](square-sampler.md#2-bounding-the-maximum-exit-rate-on-the-true-process)
in unshifted content coordinates. For example, the residue at $a_i$
is $-(a_i+h)\prod_{j\ne i}(a_i-a_j-1)/(a_i-a_j)$, which equals
$-m f^{\lambda-\square}/f^\lambda$ by the Vandermonde dimension
formula when deletion is legal and vanishes otherwise. The constant
term at infinity is zero. For $y=\operatorname{Im}z>0$,
$$
 \operatorname{Im}R(z)=y\left(1+\sum_x r_x/|z-x|^2\right)\ge y .
$$
A deletion moves $a_i=x$ to $x-1$ and multiplies $R(z)$ by
$(1-1/(z-x)^2)^{-1}$, exactly.

Take $Y=C L^3$ for a sufficiently large absolute $C$. In this section
we may assume $Y\le M$, since our eventual bound on $mq_*$ includes
a term of order $Y^2$. For a deterministic starting point in the upper
half-plane evolve continuously by
$$
                 \dot z_s=-R_s(z_s).
$$
Stop at time $\log 2$ or when $y_s=\operatorname{Im}z_s$ first reaches
$Y/2$. The process has finitely many jumps and $z_s$ is continuous.
Write $\log R$ in the branch of argument in $(0,\pi)$. At a deletion
its increment is
$$
 b_x(z)=-\log(1-1/(z-x)^2)
        =1/(z-x)^2+O(|z-x|^{-4}),\quad |b_x|\le2/|z-x|^2 .
$$
The Taylor branch agrees with the increment because both values of
$R$ lie in the upper half-plane and the factor has small argument.
Between jumps $(d/ds)\log R_s(z_s)=-R'_s(z_s)$. The conditional drift
of $\log R_s(z_s)$ is consequently
$$
 -R'_s(z_s)+\sum_x r_x b_x(z_s)
        =-1+O\left(\sum_x r_x/|z_s-x|^4\right).
$$
The same sum bounds the conditional variance rate up to a constant.
Its integrated bound is deterministic, since $\dot y_s=-\operatorname{Im}R_s(z_s)$,
$$
 \int\sum_x\frac{r_x}{|z_s-x|^4}\,ds
 \le\int\frac{\operatorname{Im}R_s(z_s)}{y_s^3}\,ds
 \le 2/Y^2.                                                   \tag{4}
$$

Here is a direct maximal inequality. For each signed real or imaginary
part $b$ of the increment, let $Z$ be the sum of those jumps less
their integrated conditional rate. The process
$$
 \exp\left(Y Z_s-\int_0^s\sum_x r_x
               (e^{Y b_x^{\rm part}}-1-Y b_x^{\rm part})\,du\right)
$$
has initial value one and zero conditional drift, as follows by
expanding over the next jump in a time interval $du$. For fixed $M$
the number of jumps and the rates are bounded, so one can also stop
it at any first passage before the given caps. The integral in the
exponent is bounded by an absolute constant by (4) and
$Y|b_x|\le8/Y$. Stopping at $Z_s=cL/Y$ thus costs probability
$O(e^{-cL})$. Combining the four signs and the drift error gives
$$
    |\log R_s(z_s)-\log R_0(z_0)+s|\le C_1 L/Y                 \tag{5}
$$
throughout the stopped trajectory, except with probability $O(e^{-L})$.

### Choosing an endpoint after seeing the shape

We need (5) for curves ending at $x+\mathrm iY$ where the maximizing
$x$ may be random. Applying a martingale inequality directly to a
curve chosen backwards would not justify this. Use a deterministic
mesh of starting points in $|\operatorname{Re}z|\le10M$,
$Y\le\operatorname{Im}z\le10M$ with spacing at most $(M+2)^{-10}$
and union bound (5). Every desired endpoint $|x|\le d$ at any time
$t\le\log2$ has a backwards solution with imaginary part at least
$Y$. It stays in that box by $|R_s(z)|\le |z|+M/Y$ and integration
backwards for time at most $\log2$.

For two forward curves, (3) and Cauchy–Schwarz give
$$
 |R_s(z)-R_s(w)|\le |z-w|
 \sqrt{\frac{\operatorname{Im}R_s(z)}{\operatorname{Im}z}
             \frac{\operatorname{Im}R_s(w)}{\operatorname{Im}w}} .
$$
Applying the arithmetic-geometric mean inequality and integrating
bounds the separation at $s$ by its initial value times
$\sqrt{y_0\widetilde y_0/(y_s\widetilde y_s)}$. This factor is at
most $20M/Y$ up to either stop. In particular the nearest mesh curve
cannot stop at height $Y/2$ before the desired endpoint. Also
$|(\log R_s)'(z)|\le1/\operatorname{Im}z$ by (3). The mesh error
is therefore absorbed into (5), enlarging $C_1$. The conclusion holds
for all such endpoints with failure $\operatorname{poly}(M)e^{-L}$.

## 3. From concentration to an exit bound

At time $0<t\le\log2$ maximize
$A=\operatorname{Im}R_t(x+\mathrm iY)$ over integers $|x|\le d$.
The real part is controlled by the same maximum,
$$
             |R_t(x+\mathrm iY)|\le d+Y+C_2 A\log(2M).          \tag{6}
$$
Indeed partition the integer support into consecutive intervals of
length $\lceil Y\rceil$. Each carries at most $C_3 YA$ in rates by
testing the imaginary part at an integer in the interval. Summing
the absolute Cauchy terms in (3) costs a harmonic sum in the
distance to the interval containing $x$.

If $A\le 4(d+Y)$ the required bound already holds. Otherwise choose
the maximizing terminal point and use (5) at both ends of its curve.
The relative error $O(L/Y)$ times the modulus in (6) is at most
$A/20$, by the choice of $Y$. Throughout $0\le s\le t$ we obtain
$$
 \tfrac{19}{20}e^{t-s} A
    \le\operatorname{Im}R_s(z_s)\le\tfrac{21}{20}e^{t-s} A .
$$
Consequently $y_0$ lies between $Y+\tfrac{19}{20}(e^t-1)A$ and
$Y+\tfrac{21}{20}(e^t-1)A$. Since $e^t\le2$ and $Y<A/4$,
$$
       A/2\le \operatorname{Im}R_0(z_0)-y_0\le M/y_0,
                 \qquad y_0\ge \tfrac{19}{20}tA.
$$
Thus $A=O(d+Y+\sqrt{M/t})$. At any pole the contribution of its
own rate to the imaginary part is $r_x/Y$. We have proved
$$
                \max_x r_x(t)\le C_4Y(d+Y+\sqrt{M/t}).         \tag{7}
$$
For $Y>M$ this is automatic from $\sum r_x\le M$.

The size at time $t$ is $\operatorname{Bin}(M,e^{-t})$, by the
total rates $m$ of the pure death chain. Holding times are independent
of the choices of deletions conditional on their sizes. If
$M/2\le m<M$, take $t=\log(M/m)$. The event of size $m$ is a mode
and has probability at least $1/(M+1)$. Conditioning (7) on this
event gives the fixed-size estimate, with a polynomial loss in failure
probability,
$$
     m q_*(\lambda_m)\le C_4Y(d+Y+M/\sqrt{M-m}).               \tag{8}
$$
This holds for every supplied start $\nu$ of size $M$.

## 4. Localization at earlier sizes

We include the prefix estimate since the width of a fixed final
shape alone would give an unnecessary $1/m$ term in (8). For
$1\le k\le\Lambda_1$ we claim
$$
 \Pr(\lambda_k=(k))=\frac{f^{\Lambda/(k)}}{f^\Lambda}
                 \le \frac{(4er^2/N)^k}{k!}.                  \tag{9}
$$
Let $b_i=\Lambda_i+p-i$. For a given initial shape $\mu$ the
number of standard continuations divided by $(N-|\mu|)!$ equals
$\det[1/(b_i-(\mu_j+p-j))!]_{i,j=1}^p$ with negative factorial
reciprocals zero. Indeed these are paths of particles moving one
unit right at a time. The signed sum over permutations of the starts
cancels every path with a collision by exchanging the two histories
up to their first meeting. The surviving paths preserve the order
and describe legal tableaux.

Multiply rows by $b_i!$ and take the ratio for $\mu=(k)$ and
$\mu=\varnothing$. Only the first column changes from the falling
factorial of degree $p-1$ to $P(b_i)=b_i^{\underline{p-1+k}}$.
All remaining columns are monic of degrees $p-2,\ldots,0$. Thus
$N^{\underline k} f^{\Lambda/(k)}/f^\Lambda$ equals the leading
coefficient of the degree-at-most-$(p-1)$ interpolant of $P$ on
these $p$ sites. By repeated Rolle's theorem this is
$P^{(p-1)}(\xi)/(p-1)!$ for a point in their span, including the
direct evaluation convention for $p=1$. The derivative formula
bounds its magnitude by $\binom{p-1+k}{k}(2r)^k$, since the
sites and all roots are in $[0,2r]$. Use
$\binom{p-1+k}{k}\le(2r)^k/k!$ and
$N^{\underline k}\ge(N/e)^k$ to obtain (9). The same argument
applies after transposition, since both side lengths are at most $r$.

When a size-$M$ shape contains the initial row of length $k$, its
conditional chance to have begun with this row is at least
$1/\binom M k$. Recording the positions of these $k$ boxes and the
standardized remaining tableau is injective. Therefore
$$
   \Pr((\lambda_M)_1\ge k)
        \le \binom M k(4er^2/N)^k/k!
        \le (4e^3 M r^2/(Nk^2))^k .
$$
A row longer than the endpoint or size has probability zero. With
the transposed estimate the width and height of every $\lambda_M$
are $O(r\sqrt{M/N}+L)$ outside the stated exceptional probability.

For $m>N/2$ apply (8) to $M=N$, treating $m=N$ by $q_*\le1$.
For $m\le N/2$ restart at $M=2m$, conditional on $\lambda_M$.
Use its localized size bound for $d$ in (8). In this regime
$1/\sqrt m\le r/\sqrt{Nm}$ since $N\le r^2$. A union bound over
the fixed sizes proves (2), for instance with $H=C_5(1+Y)^2$.
No conditioning on a whole trajectory being typical is involved.

## 5. Circuit, padding and suffixes

In [§§3–5 of the rectangle sampler](square-sampler.md#3-coupling-the-random-tapes-of-two-different-shapes)
the common-tape estimate, prefix joins, and conditional laws for
erasing the tapes all apply to arbitrary starting shapes. The only
use of the terminal distribution there is the high-probability bound
on $q_*$ along the true sequential path. Replace the public batch
length at size $m_0$ by
$$
 B=\max\left(1,\left\lfloor
     \frac{ \min\{p,\sqrt{N m_0}/r,\sqrt{N-m_0+1}\} }
          {32(C_0+1)H}\right\rfloor\right),                  \tag{10}
$$
where $C_0$ is the common-tape constant in that proof. When $B>1$,
$m\ge m_0/2$ throughout the batch, since $\sqrt N\le r$. The second
denominator in (2) only increases. Thus $2C_0 B q_*\le1/2$ on good
true prefixes. With the same independent slot tapes and repaired
prefixes the expected disagreement contracts at least by a factor
two per iteration plus the sum of the exceptional probabilities.
A single-slot batch is evaluated directly. All row and column
queries, including speculative ones, use the same $p$ starting
rows and $O(B)$ offset records. Each padded batch costs
$\widetilde O(p)$, including inverse conditional preparation.

For clarity, the number of batches is $O(Hr)$. Over any batch,
$N-m+1$ increases by at most its starting value and $m$ decreases.
Consequently a constant multiple of
$$
 H\sum_{m=1}^N\left(\frac1p+\frac r{\sqrt{Nm}}+
                                     \frac1{\sqrt{N-m+1}}\right)
$$
pays at least one per batch, including the floor in (10). This sum
is $O(H(N/p+r+\sqrt N))=O(Hr)$. Coherent inputs keep the original
shape, compute $N$ once and use a padded number of rounds of capacity
$p$. Store a new shape per batch, compact output segments once and
erase the stored starts by prefix counts from the resulting tableau.
Compute the schedule with integer comparisons and integer square
roots, taking $H$ and the constant in (10) as integral upper bounds.
The true conditional erasure, truncation error and finite-precision
hybrid of the rectangle sampler then give (1). Different $\Lambda$
have orthogonal retained labels, so the clean norm estimate is a
maximum over branches. Public area caps and variable rectangles
can use the same dyadic bins as in that sampler.

For a fixed prefix shape $\mu\subseteq(r^p)$ in a **rectangular**
outer diagram, rotate the complement by $180^\circ$ to a straight
shape $\mu^c$. Reverse the order of its labels as well as rotating
the cells. This is a bijection on tableaux, hence gives the positive
uniform suffix and paired suffix by (1). The two products
$\Phi_\mu\otimes\Phi_{\mu^c}$ cover all equal-tableau pairs of the
rectangle conditioned on this cut. An arbitrary prescribed valid
prefix tableau can also simply be retained. For a nonrectangular
outer endpoint an arbitrary skew complement need not be a rotated
straight shape, and this argument does not give a general skew
sampler.

[Small exact checks](../../../tests/test_tableau_characteristics.py) use the
[reference](../../../experiments/tableau_characteristics.py) to verify the
residue update, infinitesimal drift, fixed-size laws, one-row divided
differences, and cut bijection independently. They check finite
identities. The concentration and circuit bounds above are analytic.
