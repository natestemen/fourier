# A normalized spin rotation with many destinations

The [final count transfer (15)](color-flag.md#an-explicit-final-gate-for-a-band-of-height-one)
has a direct solution when the old rows form **one plateau**.
Both the number of destinations $p$ and the number of fresh letters
$t$ can grow. In compact representation coordinates it costs
$\widetilde O(p)$ bounded-arity gates, suppressing powers of
$\log((p+t+d+2)/\epsilon)$ for clean error $\epsilon$.
The compact coordinates retain the entire symmetric-group index
and specify the phase of the output vectors.
The [harmonic construction](color-harmonic.md) converts the
physical word index in quasilinear cost and separately solves
the signed column-reading seed for these endpoints.

The key is to prepare the **total** number transferred first.
Given that total, each successive suffix of the count vector has
a closed cumulative distribution. Individual destinations can have
different probabilities even within this one plateau. The formulas
below use the original angle order in (15).

## 1. Input and output conventions

Let $q=p+1$, $p,t,d\ge1$ and
$\theta=((w+d)^p,w)$ with $w\ge0$. The tail has $m=qt$ tensor
slots. Use the $U(q)\times S_m$ decomposition of the slots.
An incoming vector $v$ transforms by $\det^t$ on the first $p$
coordinates and has $t$ copies of letter $q$. The only possible
$U(q)$ labels are
$$
       \lambda=(t+u,t^{p-1},t-u),\qquad 0\le u\le\min(t,d).
                                                               \tag{1}
$$
Indeed interlacing with $(t^p)$ gives the indicated shape with
$0\le u\le t$ and multiplicity one. The
[two-rectangle projection](color-tiles.md#2-the-product-formula-including-singular-overlaps)
has eigenvalue $\binom du/\binom{d+p+u}u$, so $u>d$ is absent
even when the column ranges overlap. The old internal rotations
act trivially on this line. Write $z$ for the arbitrary slot
index in $[\lambda]$ and $v_{u,z}$ for the unit input. The
identification of an initial skew path with this line is a
separate input operation.

For a count vector $\mathbf r\in\mathbb N^p$ set
$R=\sum_i r_i$, $\mathbf r!=\prod_i r_i!$, and write
$$
 C_{\mathbf r}=\prod_{i=1}^p\frac{E_{iq}^{r_i}}{r_i!},\qquad
 D_{p,R}=\binom{p+R-1}{R},\qquad
 m_R=\binom uR\prod_{j=0}^{R-1}(u+p+j).
$$
Here $E_{iq}$ sums replacements of one letter $q$ by $i$.
For $R\le u$ use the phase convention
$$
 |e_{u,\mathbf r,z}\rangle
   =\sqrt{\frac{\mathbf r!D_{p,R}}{m_R}}\,C_{\mathbf r}v_{u,z}.
                                                               \tag{2}
$$
These vectors are orthonormal. In a compact register they are
represented by $(u,\mathbf r,z)$. The $U(p)$ label is
$(t+R,t^{p-1})$, and after removing the determinant the vector
is the symmetric-power occupancy state $\mathbf r$. Equivalently
the successive $U(j)$ labels, $1\le j\le p$, are
$(t+\sum_{i\le j}r_i,t^{j-1})$. Formula (2) fixes the relative
phases between different $R$ as well.

In these coordinates the answer to (15) is
$$
  v_{u,z}\longmapsto
   \sum_{R=0}^u(-1)^R\sqrt{P_R}
     \sum_{|\mathbf r|=R}\sqrt{Q(\mathbf r\mid R)}\,
       |\mathbf r\rangle |e_{u,\mathbf r,z}\rangle ,
                                                               \tag{3}
$$
where
$$
 \boxed{\displaystyle
 P_R=\frac{\binom{d-R}{u-R}\binom{u+p+R-1}{R}}
                 {\binom{d+u+p}{u}},\qquad
 Q(\mathbf r\mid R)=
       \frac{d^{\underline R}}{D_{p,R}}\frac{w_{\mathbf r}}{\mathbf r!}.}
                                                               \tag{4}
$$
Here $d^{\underline R}=d!/(d-R)!$ and $w_{\mathbf r}$ is exactly
the beta moment in (14) of the flag construction. For $p=1$ the
inner distribution is deterministic and the outer amplitudes are
the [two-coordinate rotation (9)](color-flag.md#one-step-that-can-be-normalized-explicitly).
For $p=3,d=3,R=1$ the conditional probabilities are
$(1/5,3/10,1/2)$ in coordinate order.

## 2. The ladder and its normalization

For a fixed $R$, the map from the symmetric power of $\mathbb C^p$
given on a normalized occupancy basis by
$|\mathbf r\rangle\mapsto\sqrt{\mathbf r!}\, C_{\mathbf r}v_{u,z}$
intertwines $U(p)$ after twisting its domain by $\det^t$.
Indeed the $E_{iq}$ commute and transform as the defining vector,
and the normalized symmetric tensor with that occupancy has
$R!/\mathbf r!$ equally weighted words. Multiplying their
operator images and dividing by $\sqrt{R!}$ gives this map.
Its Gram is scalar by irreducibility. All transfers commute with
slot permutations, so the same scalar applies to every $z$.
Different totals have different $q$ occupancies.

For the scalar compute the trace
$b_R=\sum_{|\mathbf r|=R}\mathbf r!\,\|C_{\mathbf r}v_{u,z}\|^2$.
On its image the operator $S=\sum_{i\le p}E_{qi}E_{iq}$ acts by
$$
                  (u-R)(u+p+R).
$$
In detail, put $\mathcal C_l=\sum_{i,j\le l}E_{ij}E_{ji}$.
Its eigenvalue on a highest weight $\mu$ is
$\sum_i\mu_i(\mu_i+l+1-2i)$, by commuting the raising operators
to the right on a highest vector. The operator is central by
the matrix-unit relations. In the difference
$$
  \mathcal C_q-\mathcal C_p
     = E_{qq}^2+2S+\sum_{i\le p}(E_{ii}-E_{qq}),
$$
insert (1), the $U(p)$ weight $(t+R,t^{p-1})$, and
$E_{qq}=t-R$. This gives the stated eigenvalue.
Now $E_{iq}C_{\mathbf r}=(r_i+1)C_{\mathbf r+\mathbf e_i}$
gives
$$
       (R+1)b_{R+1}=(u-R)(u+p+R)b_R,\qquad b_0=1.
$$
Consequently $b_R=m_R$, the scalar Gram is $m_R/D_{p,R}$,
and all higher transfers vanish. This proves (2).

For the angular weight in (14), take independent
$x_i\sim{\rm Beta}(d+p+1-i,1)$ and
$|X_i|^2=(1-x_i)/\prod_{j\le i}x_j$. The generating sum of
the moments at fixed $R$ satisfies
$$
 \sum_{|\mathbf r|=R}\frac{w_{\mathbf r}}{\mathbf r!}
   =\frac{1}{R!}\mathbb E\left(\sum_i|X_i|^2\right)^R
   =\frac{1}{R!}\mathbb E\left(\frac{1}{\prod_i x_i}-1\right)^R
   =\frac{D_{p,R}}{d^{\underline R}}.                            \tag{5}
$$
The second equality telescopes. The product has law
$\operatorname{Beta}(d+1,p)$ by multiplying the ordinary moments
$\prod_{j=1}^p(d+j)/(d+j+s)$ for integers $s\ge0$, which
determine the law on $[0,1]$. The final integral is finite for
$R\le d$. This averaging occurs **only at fixed total** and
leaves the individual weights intact.

Combining (2) and (5), the unnormalized mass at $R$ is
$m_R/d^{\underline R}$. Multiplying by $\binom du$ gives
the numerator of $P_R$. Its sum is the coefficient of $z^u$ in
$$
   (1+z)^d\sum_{R\ge0}\binom{u+p+R-1}R
                \left(\frac z{1+z}\right)^R=(1+z)^{d+u+p}.
$$
This gives the full scalar normalizer and (3), including the
alternating phase. In particular an exponentially small
zero-transfer probability does not require amplification.

## 3. Splitting a total without scanning all allocations

Suppose $L$ coordinates remain with sum $S$. Let $s$ be the
sum remaining after the next coordinate, so its count is $S-s$.
The cumulative probability at $0\le j\le S$ is
$$
 \boxed{\displaystyle
 \Pr(s\le j\mid L,S)=
 \frac{\binom{L+j-1}j\binom{d+L-S-1}{L-1}}
      {\binom{L+S-1}S\binom{d+L-j-1}{L-1}}.}                    \tag{6}
$$
It is zero below zero and one above $S$. For $L=1$ it puts
all mass at $s=0$.

To prove (6), the suffix still has the moment parameters
$d+L,\ldots,d+1$. Earlier factors depend on this suffix only
through $S$. Write $Z_L(S)=D_{L,S}/d^{\underline S}$ from (5)
and $Z_0(s)=\mathbf1_{s=0}$. The beta integral at the first
coordinate divided by $(S-s)!$ gives
$$
  \Pr(s\mid L,S)
    =\frac{(d+L)(d+L-S-1)!}{Z_L(S)}
                   \frac{Z_{L-1}(s)}{(d+L-s)!}.
$$
The second factor depends only on $s$. The partial sum to $j$
is therefore a ratio of the normalizations at $j$ and $S$.
Simplifying gives (6).

Starting from $S=R,L=p$, use binary interval splitting with
(6) to prepare nonnegative square-root amplitudes for $s$.
Write $S-s$ to the next count and continue with $s,L-1$.
Keep only the counts by reversing the suffix arithmetic, and
apply the sign from the total. The output copy of the counts
in (3) uses ordinary reversible copying of basis labels.
There is no need to evaluate every count vector or the raw
normalization matrix.

## 4. Precision and quasilinear compact cost

For the radial preparation the ratio of consecutive masses is
$$
 \frac{P_{R+1}}{P_R}=\frac{u-R}{d-R}\,\frac{u+p+R}{R+1},
 \qquad 0\le R<u .
$$
Both factors are nonincreasing. For $u>0$ an upper mode is
$r_*=\max(0,\min(u,1+\lfloor(u(u+p)-d)/(d+p-1)\rfloor))$.
The case $u=0$ is deterministic. A uniform circuit may also
take $r_*=0$ in that case. Here are details of a preparation
with only polylogarithmic dependence on $t$.

1. Compute $P_*=P_{r_*}$ within a factor of two and choose
   an integer $B$ with $2/P_*\le B\le9/P_*$. At distance $B$
   on either side the probability is at most $P_*/2$, by
   monotonicity on each side and total mass one. Log concavity
   gives at most $2^{-j}P_*$ at distance $jB$ or more. Extend
   the distribution by zeros off its support.
2. Take $J=\lceil\log_2((t+1)/\zeta^2)\rceil$ for
   $0<\zeta<1/2$. The omitted mass outside radius $JB$ is
   at most $\zeta^2$. Prepare a uniform superposition over
   $D$ consecutive positions centered within one position of
   the mode, where $D$ is the least power of two at least
   $2JB+1$. This gives $D P_* \le 38J$.
3. Choose a common $a=\lceil 6\sqrt J\rceil$ and
   $s_0=\sin(\pi/(4a+2))$. Rotate a flag to success amplitude
   $s_0\sqrt{D P_R}$ on each proposal. This is at most one.
   The success probability is $s_0^2$ times the retained mass.
   Apply $a$ ordinary amplitude amplification iterations using
   the prepared state and the flag. With full mass this reaches
   the positive success vector exactly. The omitted mass changes
   the initial angle by $O(s_0\zeta^2)$, hence the final angle
   by $O(\zeta^2)$. The missing tails change the state by
   $O(\zeta)$ in norm. The proposal position can be converted
   reversibly into $R$ and its work cleared on success.

For coherent labels use public caps for loop lengths, $t$ in the
error budget, and bit widths. All controlled constants can be
uncomputed. The needed binomial ratios use a constant number
of log factorials per evaluation. To absolute error $2^{-b}$
in a log factorial of argument at most $N$, direct summation
works for $O(b+1)$ terms. For larger arguments use Stirling's
expansion with $O(b+1)$ terms, choosing the direct-sum cutoff
as a sufficiently large multiple of $b+1$. The remainder is
bounded by the first omitted term, exponentially small by
$|B_{2j}|\le 4(2j)!/(2\pi)^{2j}$ for the Bernoulli numbers.
Range reduction and elementary power series give reversible
arithmetic polynomial in $b+\log(N+2)$. Allow integer bits for
the uncombined logs. Ratios in $[0,1]$ can be clipped to that
range, truncating an exponentially small exponential to zero.

For (6), clamp a computed midpoint CDF to its two stored
endpoint CDFs before splitting the resulting nonnegative
interval mass. If pointwise absolute error is $\eta$, each
clamped value still has error at most $\eta$ by monotonicity.
Thus the total variation error at a split into an entire suffix
label is at most $(t+1)\eta$. The square-root amplitudes have
norm error at most $\sqrt{2(t+1)\eta}$. Use dyadic endpoint
values and arbitrary rotations on zero-mass branches. The
amplification stage needs only inverse-polynomial absolute
accuracy as $D=O((t+1)J)$ and $a=O(\sqrt J)$. Taking
$\zeta=O(\epsilon)$ and sufficiently small inverse-polynomial
arithmetic and rotation errors in $(p+t+d+2)/\epsilon$ suffices
by telescoping over the uses and the $p$ suffixes. All estimates
are uniform on the controls, including reference systems.
This gives $\widetilde O(p)$ gates and work qubits in compact
coordinates and the corresponding adjoint on the image.

## 5. Scope and checks

The compact gate starts with the channel and slot index already
available and uses the output convention (2). Its bound excludes
conversions to or from arbitrary physical words, the formation
of the initial projected basis, and the angular decoder. If there
are several old plateaus, the incoming state need not transform
by a single determinant on all destinations. Then the scalar
Gram argument of §2 no longer follows from irreducibility.
This result alone gives no unrestricted QFT exponent.

The [reference probabilities](../../../experiments/color_spherical.py)
use rational arithmetic. The [tests](../../../tests/test_color_spherical.py)
compare every count to the independent moment formula in small
examples, check log concavity and the radial tails, and construct
the determinant sectors directly in word space. Slot transpositions
separate the channels there. The tests compare the compact output
with a complex triangular shear on all slot copies, including an
overlap with $d<t$.
