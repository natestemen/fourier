# A collective exterior walk for one row

The [joint inverse circuit](row-inverse.md) includes even raises
into the target color. It escapes the restriction below and
achieves a clean full row at polynomial cost.

Consider a full row of the [ordered raising product](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product).
Use $d+1$ active colors $0,1,\ldots,d$ and a determinant input of
width $w\ge d+1$, with arbitrary multiplicity, spin and reference.
In row $a$ of the $p$ by $q$ problem, $d=p-a$ and $w=q-a+1$.
Inactive colors may be present. Work in the explicit color tensor
with a total of $m$ sites.

The **row algebra** allows the simultaneous use of
$$
 F_j=Q_{0j},\quad R_j=F_j^\dagger=Q_{j0}\quad(1\le j\le d),
 \qquad H=E_{00},\qquad E_{ij}\quad(1\le i,j\le d)
$$
and arbitrary work matrices. All carrier blocks of allowed operations
belong to their unital algebra. This includes collective Hamiltonians
coupled to auxiliary fermions, all ordinary rotations of colors
$1,\ldots,d$ and arbitrary count tests. The ordinary $E_{0j},E_{j0}$
and diagonal odd $Q_{jj}$ are outside the list. Thus the result is
complementary to the [two-color bound](pair-filter.md).

For $1\le K\le d$ let the desired isometry apply the first $K$
normalized raisings in the row. Here are the conclusions.

* A joint walk using $\widetilde O(m\sqrt{dK})$ gates for its
  transfer stages and $\widetilde O(md)$ overall achieves the
  optimal coherent overlap in the row algebra. That overlap is
  $\exp(-\Theta(K^2/d))$, uniformly in $w$. For the full row the
  maximum probability of even reaching the final count is exactly
  $p_d=(w)_d/(2w)_d$, where $(x)_j=x(x+1)\cdots(x+j-1)$.
* Adding a reflection about the input determinant permits a clean
  prefix of length $O(\sqrt{d/\log(2/\epsilon)})$ with a constant
  number of those reflections. For the full row a matching
  $\Theta(1/\sqrt{p_d})$ reflection count is necessary and sufficient
  at fixed small error. This remains exponential in $d$.
* The bounds are for these specified operations. Additional color
  generators could mix the sectors used below. No height-independent
  full converter or unrestricted QFT cost follows from the walk.

## 1. The exact ladders

From the [colored tensor brackets](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates)
the $F_j$ anticommute, $F_j^2=0$ and
$$
 \{R_i,F_j\}=\delta_{ij}H+E_{ij},\qquad
 [E_{ij},F_l]=-\delta_{il}F_j,\qquad [H,F_j]=F_j .
$$
Use the larger base $\mathcal B$ with $H=w$ and
$E_{ij}=w\delta_{ij}$ on its vectors. The full determinant
$\mathcal D$ on all $d+1$ colors is contained in $\mathcal B$.
Let
$$
 Y=\sum_{j=1}^d R_j F_j,\qquad A=2w-d,\qquad
 \lambda_k=k(A+k).
$$
$Y$ preserves $\mathcal B$ because it commutes with $H,E_{ij}$.
Write $F_S$ in increasing matrix order for the product on a subset
$S$ of size $k$. For $v\in\mathcal B$,
$$
                 Y F_S v=F_S(Y-\lambda_k)v .                 \tag{1}
$$
Indeed $Y F_j=F_jY-HF_j-\sum_i E_{ij}F_i$.
For $j\notin S$, on $F_Sv$ the last sum is
$(w-d+k)F_j F_Sv$. Terms $i\in S$ vanish since $F_i F_S=0$,
and for $i\notin S$ commuting $E_{ij}$ through leaves the scalar
$w\delta_{ij}$ after the $-F_j$ term. Together with $HF_j$
this subtracts $2w-d+2k+1=\lambda_{k+1}-\lambda_k$ at the next step.

Set $M_k=\sum_{|S|=k} F_S^\dagger F_S$. Summing (1) after
multiplication by $F_S^\dagger$ on the left gives
$(k+1)M_{k+1}=M_k(Y-\lambda_k)$ on the base. Thus
$$
 M_k|_{\mathcal B}=\frac1{k!}\prod_{j=0}^{k-1}(Y-\lambda_j),
 \qquad M_{d+1}=0.                                             \tag{2}
$$
The base splits into eigenspaces $\mathcal B_r$ of $Y$ with
eigenvalues $\lambda_r$, $0\le r\le d$. Every $F_S$ with
$|S|>r$ kills $\mathcal B_r$.

These are genuine sectors under the allowed operations. To see this,
order any word as $R$'s, then $F$'s, then even generators, by the
brackets. The even generators on the right are scalar on
$\mathcal B$. The remaining word has at most $r$ raises on
$\mathcal B_r$, so counts above $w+r$ cannot be attained.
For its compression back to $\mathcal B$ the two subsets must
coincide by color weights. Up to sign, the compression of
$F_S^\dagger F_S$ equals $M_k/\binom dk$ on the base because
permutations of the $d$ colors act there by determinant phases.
Thus every compressed word is a polynomial in $Y$ on $\mathcal B$.
Taking inner products of any two such words on different
$\mathcal B_r$ proves that their generated spaces are orthogonal.
Write $P_r$ for the projector onto the whole generated space.
It commutes with the row algebra, which is closed under adjoints.

## 2. Sector weights on the determinant

For any unit $v\in\mathcal D$ the [prefix normalization](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product)
and permutation symmetry give
$\langle v,M_k v\rangle=\binom dk(w)_k$. Consequently the sector
weights $p_r=\|P_r v\|^2$ obey
$$
 \sum_{r\ge k} p_r\binom rk(A+r)_k=\binom dk(w)_k,\qquad
 \boxed{\displaystyle
 p_r=\binom dr\frac{(A+2r)(w)_r(w-d+r+1)_{d-r}}{(A+r)_{d+1}}.}  \tag{3}
$$
For a derivation, interpolate the eigenvalue indicator of $r$ in
the Newton basis $\prod_{j<k}(Y-\lambda_j)$. Its coefficient is zero
for $k<r$ and otherwise
$1/\prod_{j\le k,j\ne r}(\lambda_r-\lambda_j)$ by taking the leading
coefficient of the degree-$k$ interpolant on the first $k+1$ nodes.
Using (2) gives
$$
 p_r=\binom dr\frac{(A+2r)(w)_r}{(A+r)_{r+1}}
     \sum_{l=0}^{d-r}(-1)^l\binom{d-r}l\frac{(w+r)_l}{(A+2r+1)_l}.
$$
The sum is $(A+r+1-w)_{d-r}/(A+2r+1)_{d-r}$ by expanding
$(1-t)^{d-r}$ under normalized density proportional to
$t^{w+r-1}(1-t)^{A+r-w}$ on $[0,1]$ and integrating by parts.
This proves (3). It also gives
$\Pi_{\mathcal D}P_r\Pi_{\mathcal D}=p_r\Pi_{\mathcal D}$ by
polarization.

In the desired output for $K$ raises, the weights are
$$
 q_{K,r}=p_r L_{K,r},\qquad
 L_{K,r}=\prod_{j<K}\frac{\lambda_r-\lambda_j}{(d-j)(w+j)}.      \tag{4}
$$
Here $L_{K,r}=0$ for $r<K$, and $q_{0,r}=p_r$.
Indeed the norm of a single subset on a unit $\mathcal B_r$ is
obtained from (2) by dividing its squared norm sum by $\binom dK$.
In particular $q_{d,d}=1$ and $p_d=(w)_d/(2w)_d$.

## 3. A clean transfer within each accessible sector

Let $c_j^\dagger$ be exterior creation in a register of $d$ bits,
inserting $j$ with the sign from earlier occupied positions. Define
$$
 W_k(v)=\sum_{|S|=k}F_S v\otimes|S\rangle,\qquad
 B=\sum_j F_j\otimes c_j^\dagger .
$$
Counting insertions and using (1) gives
$$
 BW_k(v)=(k+1)W_{k+1}(v),\qquad
 B^\dagger W_{k+1}(v)=W_k((Y-\lambda_k)v).
$$
For the second identity each predecessor $S$ receives
$\sum_{j\notin S} R_j F_j F_Sv=Y F_Sv$.
Thus over each $\mathcal B_r$ the normalized columns of $W_k$,
$0\le k\le r$, form an exact ladder. The coupling to $k+1$ is
$\sqrt{(k+1)(\lambda_r-\lambda_k)}$.

**Implementing one link.** There is a unitary with clean block
between levels $k$ and $k+1$ agreeing on these ladders with
$$
       \frac{B}{\sqrt{(d-k)(k+1)(2w+k)}}.
$$
From $S$ choose $j\notin S$ uniformly, set bit $j$ with its
exterior sign and keep $j$. On the carrier apply the signed
two-color involution $(F_j+R_j)/\sqrt{H+E_{jj}}$ on positive
total count, and identity on count zero. Keep the branch in
which $H$ increases, then invert the target-side uniform choice
of a marked bit $j$ from the resulting subset. The pair count
is $2w+k$ on each contributing predecessor. The block outside
the ladder can use its actual pair count. The raising test uses
count registers, erased on the successful branch by the known
increment. Both choices are ordinary uniform rank preparations
and reversible scans. The [two-color implementation](triangular-gauge.md#what-is-still-missing-in-the-circuit)
uses the same circuit with $j$ in superposition, testing equality
against $j$ at each site. One link or its inverse has cost
$\widetilde O(m)$ without indexed memory. The net pair involution
is in the specified algebra by spectral calculus on the total
count. Its temporary sorting and color operations are uncomputed.

The squared singular value on sector $r\ge k$ is exactly
$$
         s_{r,k}^2=\frac{\lambda_r-\lambda_k}
                           {(d-k)(2w+k)}
                   =\frac{\lambda_r-\lambda_k}
                           {\lambda_d-\lambda_k}.             \tag{5}
$$
The adjoint identity holds as well on the target ladder. Indeed
for each reverse step the selected $j$ is present and its pair
count is again $2w+k$. The signs on insertion and removal agree.

**Reading and erasing the sector.** At the input use the first
link. For an input singular vector, the product of reflections
about the input clean subspace and the pulled-back target clean
subspace rotates its singular plane by $2\arccos s_{r,0}$ up to
sign. This follows by writing the unit pulled-back target vector
as its projection of length $s_{r,0}$ and an orthogonal remainder.
For zero or unit overlap this is a scalar phase. Apply coherent
phase estimation to the reflection product and recover the squared
cosine of the half-phase. Successive candidate values in (5) differ
by at least $1/(3d)$ since $A\ge w$ and $2w+k\le3w$. Thus a
power-of-two Fourier register of size $O(d)$ with a large enough
constant, repeated $O(\log(1/\eta))$ times with median rounding,
suffices for vector error $O(\eta)$ after copying out $r$ and
reversing the estimators. In detail, the geometric sum gives
probability at most $1/(4u^2)$ at circular bin distance $u>0$.
The constant can make a rounding error require $u\ge16$, giving
a fixed bias on both eigenphases. Median failure can be made below
$\eta^2$ and copying then reversing costs at most twice its square
root in norm. The same argument on the last link's **adjoint**
reads $r$ at level $K$ for erasure, including $r=K$.

**Transfer.** For $r\ge K$ and $0\le k<K$, attenuate the block
to amplitude $\sin(\pi/(4t_k+2))\le s_{K,k}$ with a flag
controlled by $r$. Take
$t_k+1=O(\sqrt{(d-k)/(K-k)})$ since $A\ge w$. The ordinary
two-reflection amplitude amplification rotation with $t_k$ rounds
maps the normalized $k$-th column to the $(k+1)$-st with positive
amplitude one. Only input and target clean-flag reflections occur.
Leave the sectors $r<K$ untouched at level zero. The total link
cost is $O(\sum_{k<K}\sqrt{(d-k)/(K-k)})=O(\sqrt{dK})$ calls.
Erase $r$ at the reached level using either the initial read or the
last-link adjoint read. The exterior weight distinguishes these
two cases.

To obtain a fixed subset, on each level-$K$ label $S$ apply a
color permutation taking $S$ in order to $[K]$ and its complement
in order to the other colors. Remove its determinant-to-the-$w$
phase, undo the uniform $K$-subset preparation, and include
$(-1)^{\binom K2}$ to use increasing **application** order. This
works because the base is scalar under those color permutations.
The permutation is a reversible sort and merge of the color
dictionary with all sites. Uniform subset preparation uses one
pass with conditional probability equal to remaining marks over
remaining positions. Keep a success flag for $r\ge K$, or erase
it from $H$ since success and failure counts differ. The other
work is clean. The total gate cost is $\widetilde O(md)$ including
both sector reads. Divide a clean error budget among the two reads
and the unitary operations by a hybrid on the ideal ladder. The
angle arguments in (5) have polynomial-size rational data and
the smallest used positive amplitude is inverse polynomial, so
polylogarithmic precision in $m$ and inverse error suffices.

## 4. Optimality and the scale of useful batches

For each $r\ge K$ this circuit maps $P_r v$ to its normalized
desired sector with its original norm. Lower sectors cannot reach
the target count. Consequently the exact maximum probability
of reaching count $w+K$ and the exact maximum overlap with the
normalized target are respectively
$$
               \sum_{r\ge K}p_r,\qquad
      f_K=\sum_r\sqrt{p_r q_{K,r}} .                          \tag{6}
$$
The second optimum follows from Cauchy–Schwarz on each invariant
sector. These bounds also hold with a reference. In particular
the full-row probability is between $2^{-d}$ and $(2/3)^d$.

Here is a uniform estimate $f_K=\exp(-\Theta(K^2/d))$. Write
$T_j=(d-j)(w+j)$. Under $q_j$, the random variable $\lambda_r$
has mean $\mu_j=w(d+j)$ and variance $wT_j$. Indeed (4) tilts
$q_j$ by $(\lambda_r-\lambda_j)/T_j$ to get $q_{j+1}$. Normalization
gives $\mu_j=\lambda_j+T_j$, and the mean increment $w$ gives
the variance. At $j=d$ this follows directly from the point mass.
By concavity of the logarithm and $\log(1+x)\le x$,
$$
 -2\log f_K\le \mathbb E_{q_K}\log L_{K,r}
       \le\sum_{j<K}\frac{w(K-j)}{T_j}\le K^2/d.
$$
For the upper estimate use the difference of means with
$\lambda_r$ centered at $(\mu_0+\mu_K)/2$. Cauchy–Schwarz
applied to $(\sqrt{q_K}-\sqrt p)(\sqrt{q_K}+\sqrt p)$ gives
$$
                 2(1-f_K)\ge\frac{K^2}{4d+K^2},
$$
since $T_K\le dw$. This suffices for $K$ up to any fixed
multiple of $\sqrt d$.

For larger $K$, (3)–(4) give
$$
 \frac{q_{j,r+1}}{q_{j,r}}=
 \frac{d-r}{r+1-j}\frac{A+2r+2}{A+2r}
 \frac{w+r}{w-d+r+1}\frac{A+r+j}{A+r+d+1}
 \quad(j\le r<d).
$$
The logarithmic derivative in real $r$ is at most $-1/d$.
The positive derivative from $\log(A+r+j)$ is canceled by
$-\log(r+1-j)$ and the middle two ratios decrease.
From a mode $m_j$ each one-sided tail at distance $u\ge1$ has
mass at most $\exp(-u(u-1)/(2d))$, by comparing each summand
to the one $u$ positions closer to the mode and summing.
Thus $\mathbb E_{q_j}|r-m_j|=O(\sqrt d)$ and
$|\mu_j-\lambda_{m_j}|=O(w\sqrt d)$ by the $3w$ Lipschitz
bound on $\lambda$. For $K$ larger than a sufficiently large
multiple of $\sqrt d$, the modes of $p$ and $q_K$ are separated
by $\Omega(K)$. Split (6) at their midpoint and use
Cauchy–Schwarz and these tails on each side to get
$f_K\le\exp(-\Omega(K^2/d))$.

## 5. Adding a determinant reflection

Now also allow controlled reflection about $\mathcal D$ at
separately charged cost. For the full row, $P_d$ commutes with
all original gates and $\|P_d\Pi_{\mathcal D}\|=\sqrt{p_d}$
by (3). Each extra reflection can increase the $P_d$ norm by at
most $2\sqrt{p_d}$. Starting on $\mathcal D$ and reaching the
top count with constant probability thus takes
$\Omega(1/\sqrt{p_d})$ such calls as $d$ grows. Conversely the
walk on the top sector has the same positive overlap
$\sqrt{p_d}$ on every determinant input with its target. Reflect
about the initial clean determinant space and the success count
after the walk, using the same amplitude adjustment as in §3.
This gives exact ideal transfer in $O(1/\sqrt{p_d})$ calls.
For $K\gg\sqrt d$ the upper half of the mode split in §4
likewise has exponentially small input weight and nearly unit
target weight. Replacing $P_d$ by its projector gives
$\exp(\Omega(K^2/d))$ calls for small constant clean error.

For a shorter prefix, choose
$K\le c\sqrt{d/\log(2/\epsilon)}$ with an absolute constant $c$
and $0<\epsilon<1/2$, restricting to $K\le d/2$. Read $r$ as
in §3 and clip the desired amplitude tilt:
$$
               a_r=\min(1,\sqrt{L_{K,r}}/C)
$$
for an absolute constant $C>1$. Use this as a success amplitude
in a new flag and perform the walk. This is a useful clean
block with a constant number of determinant reflections. Indeed
outside $q_K$ mass at most $\epsilon^2/100$, the tail bound
above gives
$\lambda_r\le\mu_K+O(w\sqrt{d\log(2/\epsilon)})$.
On those sectors in the support, the same logarithm bound as in
§4 yields
$$
 \log L_{K,r}\le K^2/d+O(K\sqrt{\log(2/\epsilon)/d}).
$$
Choose $C$ large enough that no clipping occurs there. Thus
$C$ times the clean block differs from the desired isometry by
at most $\epsilon/10$ in operator norm by orthogonality and
(4). Its success probability $\sum_r p_r a_r^2$ is input
independent and at least $(1-\epsilon^2/100)/C^2$.
It can be precomputed from the rational weights. Amplitude
adjustment and amplification with the initial determinant
reflection make the normalized clipped isometry clean with
$O(1)$ calls. The normalization costs at most another
$\epsilon/10$ in error. Products in (4) can be evaluated by
$O(d)$ fixed-point operations on log magnitudes, first checking
$r<K$ to avoid zero or negative factors. Near zero, discarding
an amplitude below a small error share is enough. All this fits
$\widetilde O(md)$ other gates. This does not supply a fresh
determinant input after a partial row.

The [reference](../../../experiments/row_walk.py) and
[checks](../../../tests/test_row_walk.py) test the spectral law,
ladders, transfers and amplitude tilts. The circuit analysis uses
explicit colors. It excludes the separate cost of changing from
tableaux to colors and back.
