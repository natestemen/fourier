# A last-letter test for position-dependent Hecke patterns

The [prefix test](hecke-arity.md) treats patterns used uniformly
across position subsets. Here the matrix may be **different on
each subset**. With the local normalization used in
[shared-partition simulation](shared-partition.md), the arity
lower bound becomes linear in the scaled time at sufficiently
small error.

Use $W(t)=F_n(0)^T F_n(t)$ in the
[real Young frame](hecke-barrier.md#1-basis-trace-and-conventions),
$G(t)=W'(t)W(t)^T$, and $u=(n!)^{-1/2}\sum_g|g\rangle$.
For $0<t\le1$ put $m=nt$. Let $A$ be a scalar plus a sum over
nonempty position sets $E\subset[n]$ of sizes $r\le R$.
On $E$, in increasing position order, use an arbitrary complex
matrix $C_E$ on the $r!$ relative orders, preserving the sorted
list of values there and fixing all outside positions. The
matrix may depend on $E,n,t$ but cannot read the absolute values.
Write $\eta=\|(A-tG(t))u\|$.

* For $m\ge16$ and $\eta\le e^{-18}$, even with unrestricted
  matrix norms, $R=\Omega(\sqrt m)$.
* Suppose $\|C_E\|\le\gamma/\binom{n-1}{r-1}$, with $\gamma\ge1$.
  For any integer $k\ge1$ with $m\ge16k$ and $\eta\le e^{-18k}$,
  $$
       \boxed{\gamma R^{3/2}(2R/m)^k
                         \ \ge\ \tfrac12\sqrt m\,e^{-16k}.}       \tag{1}
  $$
  Thus for $k=\lceil\log(\gamma m)\rceil$ and $m\ge16k$, error
  $e^{-18}(\gamma m)^{-18}$ suffices to force $R=\Omega(m)$.
  Indeed for $R\le m$ take $k$th roots using
  $(2\gamma m)^{1/k}\le2e$. Any fixed positive multiple of
  $\log(\gamma m)$ rounded up works as well, with the corresponding
  error, size condition and constant in $\Omega(m)$.

The constants are conservative. For negative $t$ the same results
hold on the alternating vector with $m=n|t|$, hence the operator
norm implications hold for either sign. These tests concern
approximating the velocity in logarithmic time. They leave open
other coordinates, operators that read absolute values, and direct
circuits for the propagator or the QFT.

## 1. The deformed last-letter frame

Let $e_{x,t}$ be the positive unit vector on the fiber $g(n)=x$
with amplitudes proportional to $e^{t\,\operatorname{inv}(g)}$.
These vectors span the common $e^t$ eigenspace of the first
$n-2$ right Hecke generators. Adjacent prefix swaps fix all
amplitude ratios in each fiber. The Fourier coordinates there
are the trivial row and the $n-1$ rows of shape $(n-1,1)$ with
right tableau having $n$ in its second row. Indeed these $n$
coordinates meet the eigenconditions and exhaust the dimension.

Write
$$
 w=e^{-t},\qquad z=w^2,\qquad a=\sqrt{(1-z)/(1-z^n)},\qquad
 a_x=a w^{x-1},\qquad P_j=\sum_{x\le j}a_x^2 .
$$
The trivial vector $v(t)=W(t)^T u$ has coordinates $a_x$ in
this frame since the last letter contributes $n-x$ inversions.
The left generator $T_i$ acts by $e^t$ away from $i,i+1$ and
on that pair by
$$
        \begin{pmatrix}2\sinh t&1\\1&0\end{pmatrix}.
$$
Indeed when one of these values is last, interchanging them
preserves the relative prefix order, and the left descent occurs
when $i$ is last. Otherwise their swap stays in the same fiber
and obeys the positive eigenline relation.

For a left tableau with second-row entry $j$, $2\le j\le n$,
the corresponding Fourier row in the fiber frame is
$$
 u_{j,t}(x)=
 \begin{cases}
    -a_j a_x/\sqrt{P_{j-1}P_j},&x<j,\\
    \sqrt{P_{j-1}/P_j},&x=j,\\
    0,&x>j .
 \end{cases}                                                      \tag{2}
$$
In fact imposing the positive eigenconditions for $T_1,\ldots,T_{j-1}$
requires proportionality to $a_x$ on the first $j$ entries.
This space of dimension $n-j+1$ contains the trivial row and all
the rows with second entry greater than $j$. Taking the orthogonal
difference with the preceding space gives (2) up to sign.
For $j=n$ the identity permutation has positive Fourier coefficient.
For $j<n$ the off-diagonal Young coefficient between rows $j,j+1$
of $T_j$ is positive. Comparing the coordinate $x=j+1$ in $T_j u_{j,t}$
therefore fixes the signs by downward induction. At $t=0$ we obtain
$$
 u_{j,0}(x)=\frac{j\mathbf1_{x=j}-\mathbf1_{x\le j}}{\sqrt{j(j-1)}} .
$$

The derivatives of the fiber vectors are orthogonal to the whole
frame by disjoint support and real normalization. The projection
of $v'$ onto row $j$ is consequently
$$
 \begin{aligned}
 b_j&=\sum_x u_{j,t}(x)a_x'
     =-a_j\sqrt{P_{j-1}/P_j}
                \left(j-\frac{\sum_{x<j}x a_x^2}{P_{j-1}}\right)
     =-a w^{j-1}D_j,\\
 D_j&=\frac{j-C+Cz^j}{\sqrt{(1-z^{j-1})(1-z^j)}},
        \qquad C=\frac1{1-z}.
 \end{aligned}
$$
Here the conditional mean is $C-(j-1)z^{j-1}/(1-z^{j-1})$
by a finite geometric sum. In particular $0<D_j\le j$, also for
the extension of this formula to any integer $j\ge2$.

Since $Wv'=-G u$, $W$ carries the deformed Fourier rows to their
ordinary versions, and $v'$ has zero trivial component, we get
the exact real function
$$
 \begin{aligned}
 f(x)&=-\sqrt n\langle e_{x,0},tG(t)u\rangle
              =\sqrt n\,t\sum_{j=2}^n b_j u_{j,0}(x),\\
 f(x)/B&=-w^{x-1}\alpha_x D_x+
             \sum_{j=x+1}^n w^{j-1}\beta_j D_j/j,\qquad B=\sqrt n\, t a,\\
 \alpha_j&=\sqrt{1-1/j},\qquad \beta_j=1/\alpha_j .
 \end{aligned}                                                    \tag{3}
$$
Omit the first term for $x=1$. For $m\ge1$, concavity of
$1-e^{-2t}$ gives $\sqrt{t/2}\le a\le2\sqrt t$. As
$\sum_{h\ge1}w^h\le1/t$ and $tx e^{-t(x-1)}\le1$, (3) implies
$$
            |f(x)|\le B w^{x-1}(x+2/t)\le6\sqrt m.               \tag{4}
$$

## 2. Relative ranks give hypergeometric averages

Set $f_A(x)=-\sqrt n\langle e_{x,0},Au\rangle$. This is the
negative conditional mean of the sum of local row sums for a
uniform permutation with last value $x$. When $n\notin E$ the
relative order on $E$ is uniform for every $x$, giving a constant.
When $n\in E$ the contribution is
$$
    \sum_{h=0}^{r-1} c_h H^{n,r}_h(x),\qquad
    H^{n,r}_h(x)=\frac{\binom{x-1}h\binom{n-x}{r-1-h}}{\binom{n-1}{r-1}}.
                                                                    \tag{5}
$$
Indeed the last value has rank $h+1$ with this probability, and
the remaining ranks are then uniformly ordered. Thus $c_h$ is
minus the average row sum at that rank. With $u_r$ and $u_{r,h}$
the unit uniform vectors on all local permutations and those
with last rank $h+1$, respectively,
$$
      c_h=-\sqrt r\langle u_{r,h},C_E u_r\rangle,\qquad
      |c_h|\le\sqrt r\,\|C_E\|.
$$
Each term (5) is polynomial in $x$ of degree at most $r-1$.

Let $\Delta_d$ denote forward difference with step $d$.
Writing $H^{n,r}c$ for (5), we have for $r\ge2$
$$
       \Delta_1(H^{n,r}c)
             =\frac{r-1}{n-1}H^{n-1,r-1}(\Delta_1 c).
$$
In a sample of $r-1$ from $n-1$ points the newly counted point
is present with probability $(r-1)/(n-1)$. Conditional on its
presence the remaining sample is uniform. Iterating and summing
the $d$ unit differences for each step of size $d$ yields
$$
 |\Delta_d^k(H^{n,r}c)(x)|\le
   (2d)^k\frac{(r-1)_{\underline k}}{(n-1)_{\underline k}}
       \max_h |c_h|
   \le (2rd/n)^k \max_h|c_h|
$$
where the difference vanishes for $k\ge r$ and all indices must
lie in the domain. Thus for $d=\lfloor1/t\rfloor$ the normalized
model has
$$
             |\Delta_d^k f_A(x)|\le
                    \gamma R^{3/2}(2R/m)^k,\qquad k\ge1.          \tag{6}
$$
Only $\binom{n-1}{r-1}$ terms per size are incident on $n$.

## 3. Large differences of the exact function

Keep $d=\lfloor1/t\rfloor$, so $1/2\le td\le1$ and
$C\le1+1/(2t)\le2d$. For $m\ge16k$ put $x_0=14kd$. We prove
$$
 (-1)^k \Delta_d^k f(x)\ \le\ -\sqrt m\, e^{-16k}
       \qquad (x_0\le x<x_0+d).                                  \tag{7}
$$
All samples lie in $[1,n]$ since $(15k+1)d\le n$. The sign
across this entire window will let us tolerate vector error.

Let $q=w^d\le e^{-1/2}$ and apply the functional
$$
    \mathcal L_x b =
        \frac{(-1)^k\Delta_d^k b(x)}{w^{x-1}(1-q)^k}
$$
to functions of $y$. For $h\ge0$, set
$\nu_h=x+h-kd q/(1-q)\ge12kd+h$. Then
$$
 \begin{aligned}
    \mathcal L_x[w^{y+h-1}(y+h)]&=w^h\nu_h,\\
    0\le\mathcal L_x[w^{y+h-1}(y+h)^{-r}]&\le w^h\nu_h^{-r}
                       \qquad (r=0,1,\ldots).
 \end{aligned}                                                     \tag{8}
$$
The linear and constant cases follow by the binomial theorem.
For $r\ge1$ integrate $e^{-s(y+h)}s^{r-1}/(r-1)!$ over $s\ge0$.
The multiplier after differencing the exponential is bounded by
$$
       \left(\frac{1-q e^{-sd}}{1-q}\right)^k
                \le \exp\big(kd q s/(1-q)\big),
$$
which proves (8).

Extend the tail of (3) to infinity. This adds a constant independent
of $y$ and hence irrelevant to the difference. Replace $D_j$ by
$j-C$ throughout the extended formula for $f/B$. For the first
term, the contribution under $\mathcal L_x$ is $-\nu_0$ with
absolute error at most $C+1+C/\nu_0\le4d$. Indeed
$\alpha_y=1-\sum_{r\ge1}a_r^* y^{-r}$ with $a_r^*\ge0$ and
$\sum a_r^*=1$ by the binomial series. Apply (8) term by term.
For the tail with $j=y+h$, the binomial series of $\beta_j$
has nonnegative coefficients, giving a bound
$$
      w^h(1-1/\nu_h)^{-1/2}(1+C/\nu_h)\le2w^h
$$
for each $h\ge1$ after differencing. The total is at most $4d$.
All series here converge absolutely at the finitely many samples.

To bound the replacement error, for $j\ge14kd$ the reciprocal
square root in $D_j$ lies between $1$ and $1+2z^{j-1}$.
Consequently $|D_j-(j-C)|\le3j w^{2(j-1)}$. The pointwise
error in the extended expression for $f/B$ is at most
$(3y+2/t)w^{3(y-1)}$, using $\sum_{h\ge1} w^{3h}\le1/(3t)$.
After applying $\mathcal L_x$ the error is bounded by
$$
  [3(x+kd)+2/t] w^{2(x-1)}
        \left(\frac{1+q^3}{1-q}\right)^k
      \le 52kd\,e^{2-14k}4^k \le d .
$$
Putting the estimates together,
$\mathcal L_x(f/B)\le-12kd+9d\le-3kd$.
Now $Bd\ge\sqrt m/(2\sqrt2)$, $w^{x-1}\ge e^{-15k}$,
and $1-q\ge e^{-1}$. This proves (7).

## 4. From a window to a vector bound

Write $\bar f(x)=d^{-1}\sum_{h=0}^{d-1} f(x+h)$ on
$1\le x\le n-d+1$, and similarly for $f_A$. Orthogonality gives
$\sum_x |f(x)-f_A(x)|^2\le n\eta^2$, so
$$
   \max_x|\bar f(x)-\bar f_A(x)|\le \sqrt{n/d}\,\eta
                                       \le \sqrt{2m}\,\eta .
$$
For $\eta\le e^{-18k}$, (7) implies
$$
    |\Delta_d^k\operatorname{Re}\bar f_A(x_0)|
          \ge\sqrt m\,(e^{-16k}-2^k\sqrt2\,\eta)
          \ge\tfrac12\sqrt m\,e^{-16k}.                            \tag{9}
$$
The upper bound (6) also holds after averaging, proving (1).

Without a norm budget take $k=1$. The real polynomial
$p=\operatorname{Re}\bar f_A/\sqrt m$ is bounded by $7$ at all
integer samples by (4). Its degree is at most $R$ and
$\|p'\|_\infty\ge e^{-16}/(2d)$ by (9). The
[polynomial derivative estimate](hecke-arity.md#3-resolving-the-first-few-prefix-sizes)
on $[1,n-d+1]$ gives
$\|p'\|_\infty\le4R^2\|p\|_\infty/(n-d)$.
If $R^2>(n-d)/4$ we are done. Otherwise comparing a maximum
with its nearest integer gives $\|p\|_\infty\le14$. Hence
$R^2=\Omega((n-d)/d)=\Omega(m)$.

Finally let $S|g\rangle=(-1)^{\operatorname{inv}(g)}|g\rangle$.
Transposing both tableaux negates axial distances. At $-t$ this
negates the Young diagonal and preserves the off-diagonal.
Rephasing each tableau by the parity of its row reading word
changes the sign of each legal adjacent swap, so the generators
become the negatives of the originals. The trace weights match
under transposition and $t\mapsto-t$ by the hook formula, since
the sum of hook lengths minus one per box counts all pairs in
one row or one column. Thus $F_n(-t)=Y F_n(t)S$ for a fixed
signed coordinate permutation $Y$. Specializing at zero gives
$W(-t)=S W(t) S$, hence $(-t)G(-t)=S\,tG(t)S$.
Conjugating a local term by $S$ only rephases by local parity,
because a permutation of the selected entries has the same
sign on the entire word. This proves the assertion for $Su$.

The [finite checks](../../../tests/test_hecke_rank.py) compare the
frame and the projected velocity with dense Fourier matrices,
test conditional averaging on subset-dependent matrices, and
check high differences on the full smoothing window.
