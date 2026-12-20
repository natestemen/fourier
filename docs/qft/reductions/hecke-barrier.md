# Local transport and an interpolation obstruction for the Hecke QFT

The [local logarithm construction](hecke-packets.md) extends
the quasilinear relative circuit to $|t|\le Cn^{-1-\delta}$ for
any fixed $C,\delta>0$. The [uniform generator](hecke-uniform.md)
extends it further to $|t|\le c/n$. The parameter-query obstruction below
still applies under its original bounded-sensitivity assumption.

15 December 2026. Let $F(t)$ be the orthogonal type-A Hecke Fourier
matrix with generator eigenvalues $e^t,-e^{-t}$. At $t=0$ it is the
ordinary Young QFT on $S_n$. There are two different conclusions.

* For a public $|t|\le c/n^{3/2}$, where $c>0$ is an absolute
  constant, the **relative** unitary $F(0)^T F(t)$ has a candidate
  clean $\widetilde O(n(1+n^2|t|))$ circuit to arbitrary accuracy.
  In particular it is quasilinear for $n^2|t|$ polylogarithmic.
  Its construction calls neither Fourier transform. It uses a
  convergent sum of small products of permutations and signed
  permutation operations. Section 4 gives the basic construction
  at scale $1/n^2$ and §5 extends its range.
* The family changes by operator distance $2-O(1/n)$ between zero
  and some $t=\Theta(n^{-2})$. Any fixed circuit template that must
  approximate the whole family on a fixed neighbourhood, with only
  bounded-sensitivity access to $t$, needs $\Omega(n^2)$ parameter
  calls at constant error. Uniform matrix polynomial approximation
  on a two-sided interval also requires degree $\Omega(n^2)$.

The second statement permits a high-sensitivity relative circuit
which knows the scaled parameter $n^2t$. Neither statement bounds the
gate cost of $F(0)$ in isolation. The [quantum Schur–Weyl crystal
limit](https://arxiv.org/abs/1205.3928) motivates looking for
transport from a simple extreme deformation. The interval in the
first statement does not reach that regime.

## 1. Basis, trace and conventions

Write $z=\sinh t$, $Q=e^{2t}$. In the standard Hecke basis $T_g$
take $T_i^2=I+2zT_i$ and ordinary braid relations. Thus $T_i$ is
$Q^{-1/2}$ times the generator with eigenvalues $Q,-1$.
Use $T_g=T_{i_1}\cdots T_{i_\ell}$ for a reduced product
$g=s_{i_1}\cdots s_{i_\ell}$, $s_i=(i\,\,i+1)$, with the right
factor acting first on input letters. Use the coefficient-of-identity
trace $\tau$ and $T_g^*=T_{g^{-1}}$. For example, right multiplication
by $T_i$ sends $|g\rangle$ to
$$
       |gs_i\rangle+2z\,\mathbf 1_{g(i)>g(i+1)}|g\rangle .
$$
The left formula uses $s_i g$ and the comparison on $g^{-1}$.
These rules follow by adding or removing the corresponding simple
reflection in a reduced word. They make the generators real symmetric
on the orthonormal basis of permutations. Applying products to
the identity therefore gives $\tau(T_g^*T_h)=\delta_{gh}$, and
$\tau$ is tracial by checking products of two basis elements.

In the real orthogonal Young frame let $d=c_{i+1}-c_i$ be the
axial distance of the two consecutive entries, with content equal
to column minus row. On a tableau the diagonal and nonnegative
swapped coefficients of $\rho_t(T_i)$ are
$$
 a(d)=z+z\coth(td),\qquad
 b(d)=\sqrt{1-\sinh^2(t)/\sinh^2(td)} .
$$
Use continuous values at zero. The swapped term vanishes at
$|d|=1$. These conventions can also be checked directly.
The quadratic relation follows from $a(d)+a(-d)=2z$ and
$b(d)^2=1+a(d)a(-d)$. Expanding the braid relation on the three
letters reduces to these identities and
$a(u)a(v)=a(u+v)(a(u)+a(v)-2z)$, the hyperbolic addition formula.
The first and third contents cannot coincide since two distinct
intervening boxes would be required. At a boundary the forbidden
steps have zero coefficient. The elements defined by $Y_1=I$ and
$Y_{i+1}=T_iY_iT_i$ act diagonally by $Q^{c_{i+1}}$ at the latter
index, directly from the two-by-two rule. For $t\ne0$ the joint
eigenvalues distinguish all tableaux. Adjacent legal swaps connect
the tableaux of each shape, so spectral projections and the swaps
generate every matrix unit. The sum of the squares of the dimensions
is $n!$. At $t=0$ these are the usual real Young matrices.

Write $\tau=\sum_{\lambda}\beta_\lambda(t)\operatorname{Tr}\rho_t^\lambda$.
In particular the positive square roots of the **trace weights**
enter the Fourier transform
$$
         F(t)_{\lambda,P,R\,;\,g}
                 =\sqrt{\beta_\lambda(t)}\,\rho_t^\lambda(T_g)_{P,R}.
                                                               \tag{1}
$$
Trace orthogonality makes (1) real orthogonal. At $t=0$ the weight
is $d_\lambda/n!$. Equivalently the weight is the
[generic degree](https://arxiv.org/pdf/2609.13570#page=13)
divided by the $Q$-factorial,
$Q^{\sum_i(i-1)\lambda_i}/\prod_{\square\in\lambda}[h_\square]_Q$,
where $[h]_Q=(Q^h-1)/(Q-1)$.

For a direct normalization check take a parent $\mu$, its addable
contents $a$ and removable contents $b$, $X_a=Q^a$, $Y_b=Q^b$.
The ratios $r_a=\beta_{\mu+\square_a}/\beta_\mu$ sum to one by
restriction. For every removable $b$ they obey
$\sum_a r_a a_{\rm diag}(a-b)=0$, with $a_{\rm diag}=a(\cdot)$
as above. Indeed multiply a parent tableau projector ending at
$b$ by the last generator and take the trace. Every parent basis
term acquires an inversion involving the new letter, giving zero
trace. Since $a_{\rm diag}(a-b)=2zX_a/(X_a-Y_b)$, partial fractions
give
$$
 r_a=\frac{1}{X_a}\frac{\prod_b(X_a-Y_b)}
                           {\prod_{v\ne a}(X_a-X_v)} .
$$
The rational function with those poles and zeros takes value $-1$
at zero, since $\sum a=\sum b$ by cancellation along the boundary.
This fixes the normalization and uniqueness. The displayed hook
weights give the same ratios by telescoping the hooks of the changed
row and column. This also verifies continuity at $t=0$ independently
of the choice of reduced words.

## 2. The derivative on the actual permutation register

For either side, denote its undeformed action by $s_i$ on the
permutation Hilbert space. Let $D_i$ be diagonal with value
$\operatorname{sgn}(g(i+1)-g(i))$ for the right action and
$\operatorname{sgn}(g^{-1}(i+1)-g^{-1}(i))$ for the left one.
Center each generator by subtracting $zI$ and divide by $\cosh t$.
The regular and Young matrices, the latter pulled back by $F(0)$,
are involutions
$$
 r_i(t)=\operatorname{sech}(t)s_i-\tanh(t)D_i,\qquad
 b_i(t)=s_i+O(nt^2),\qquad W(t)r_i(t)=b_i(t)W(t),
 \qquad W(t)=F(0)^T F(t).                                    \tag{2}
$$
The right generator acts on the second tableau since each generator
matrix is symmetric. The left generator acts on the first. For
$|nt|\le1/2$ the centered Young diagonal $\tanh(t)/\tanh(dt)$
differs from $1/d$ by $O(|d|t^2)$, using
$1-x^2/3\le\tanh(x)/x\le1$. At $|d|=1$ the block is constant.
For $|d|\ge2$ the off-diagonal follows by a bounded derivative of
$\sqrt{1-x^2}$ on the range of these diagonals.

Define the real skew-symmetric operator
$$
     A|g\rangle=-\tfrac12\sum_{a<b}\operatorname{sgn}(g(b)-g(a))
                                             |g(a\,b)\rangle . \tag{3}
$$
Then $[A,s_i]=D_i$ on **both** sides. For right multiplication
conjugation relabels all pairs except the pair of adjacent positions,
whose orientation is reversed. Thus $A-s_i A s_i$ has just that
signed swap and multiplying on the right by $s_i$ gives $D_i$.
For left multiplication conjugation instead reverses the comparison
only for the pair of positions holding the values $i,i+1$. The
resulting interchange is precisely left multiplication by $s_i$,
with the inverse-permutation ascent sign after right multiplication
of the matrix difference by that generator. Also
$\|[A,D_i]\|\le2n-3$ since only the pairs involving one of the two
specified positions or values can change the comparison. Each row
and column has at most that many entries of magnitude one.

Set $V=e^{tA}$. Integrating the commutator twice gives
$Vs_iV^T=s_i+tD_i+O(nt^2)$ and $V D_i V^T=D_i+O(n|t|)$.
It follows that $V r_i(t)V^T=s_i+O(nt^2)$. Hence $W V^T$ commutes
with every undeformed generator up to $O(nt^2)$ in operator norm.
Every pair of permutations on the left and right is a word of
length at most $n(n-1)$. Let $\mathcal P$ be the uniform conjugation
average over both sides. Telescoping gives
$\|WV^T-\mathcal P(WV^T)\|=O(n^3t^2)$.
This average is real scalar on each ordinary Fourier block, since
the two-sided action is multiplicity free there. A real scalar
within $\delta<1$ of the unitary on every unit vector in its block
has absolute value within $\delta$ of one. Its sign stays positive
by continuity from zero as long as the uniform estimate is below
one. Consequently
$$
                 \|W(t)-e^{tA}\|=O(n^3t^2)                    \tag{4}
$$
for sufficiently small $n^3t^2$. In particular $W'(0)=A$.

## 3. The uniform interpolation barrier

Certainly $\|A\|\le n(n-1)/4$. For a lower estimate use the unit
vector $v_g=\exp(i\sum_j jg(j)/n^2)/\sqrt{n!}$. Then
$$
 |\langle v,Av\rangle|
 =\tfrac12\sum_{a<b}\mathbb E_g
       \sin\big((b-a)|g(b)-g(a)|/n^2\big)
 \ge \frac{\sin(1)(n+1)(n^2-1)}{36n}.
$$
The arguments are in $[0,1]$, the mean absolute difference is
$(n+1)/3$, and $\sum_{a<b}(b-a)=n(n^2-1)/6$.
Take $t_n=\pi/\|A\|$. Equation (4) then gives
$\|F(t_n)-F(0)\|\ge2-O(1/n)$. Even if a global phase is free,
the distance is at least $\sqrt2-O(1/n)$. One eigenvalue of
$e^{t_n A}$ is $-1$ while another is within $O(1/n)$ of one by
$\|A\|_F^2/n!=n(n-1)/8$ and normality.

Suppose an algorithm must approximate (1) throughout a fixed
neighbourhood of zero with clean operator error at most $1/4$.
Interleaved parameter-independent unitaries are unrestricted. Every
query, including a controlled direct sum of choices, has operator
change at most $C|t|$ between zero and $t$, for fixed $C$.
The difference of the two overall circuits is at most the number
of calls times $C|t_n|$ by telescoping. Thus $\Omega(n^2)$ calls
are necessary. This includes either centered generator of (2) as
a parameter query at these values, even with coherent index choice.
For a matrix polynomial of degree $d$ approximating the fixed-phase
family on $[-a,a]$ for fixed $a>0$, take a fixed real unit-vector
matrix element witnessing the endpoint difference at $0,t_n$.
Its sup norm is at most $5/4$. Bernstein's polynomial inequality
bounds its derivative on $[-a/2,a/2]$ by $O(d/a)$, giving
$d=\Omega(n^2)$. The interior point matters for this latter argument.

There is no such query lower bound here if gates can be computed
from a classical $t$, if a binary expansion of $t$ is given as data,
or if calls use rapidly varying functions such as $n^2t$. The
theorem concerns approximating a family. A circuit required to
work at only a single point is outside its scope.

## 4. A local relative circuit to high precision

Equation (4) alone would cost inverse powers of the desired precision
when using its leading approximation. One can instead solve the
two-sided intertwining problem by a **convergent operator expansion**
at $|t|\le c/n^2$ with sufficiently small fixed $c$. We work with a
classically specified parameter to the required bit precision. The
circuit depends on the scaled value, so §3 does not preclude it.

### 4.1. Pulling back the Young corrections without the QFT

Let $J_j=\sum_{a<j}(a\,j)$ in the appropriate ordinary regular
action and $D=J_{i+1}-J_i$. This $D$ is a JM difference, distinct
from the sign $D_i$ in §2. The spectral values of $D$ are exactly
the axial distances. Write $x=tD$, $f(x)=\sinh(x)/x$ with $f(0)=1$.
For scalar variables use
$$
 G(x,t)=\sqrt{f(x+t)f(x-t)},\qquad
 K(x,t)=\frac{G(x,t)}{\cosh(t) f(x)},\qquad
 H(x,t)=\frac{f(t)\cosh(x)-G(x,t)}{\cosh(t) f(x)} .
$$
The root has positive value at the origin. A direct comparison
of the two coefficients of a Young generator gives
$$
         B_i=b_i(t)-s_i=s_i(K(tD,t)-I)+D^{-1} H(tD,t).
                                                               \tag{5}
$$
Indeed the ratio of the new to old swapped coefficients has square
$f((d+1)t)f((d-1)t)/(\cosh^2(t) f(dt)^2)$. At $d=\pm1$ both
swaps vanish and the diagonal formula alone applies. The diagonal
correction in (5) never needs a quantum matrix inversion. Since
$H$ is even in $x$ and $H(0,t)=0$, it is divisible by $x^2$.

Put $v=2nt$ and $M=D/(2n)$. A linear combination of at most $2n$
signed transpositions, with cancelling or zero filler slots,
block encodes $M$ at scale one. Both functions
$$
       K(vM,v/(2n))-I,\qquad H(vM,v/(2n))/(2nM)
$$
have power series in $v$ starting at order two, with polynomial
coefficients in $M$ of degree at most the order. Treat $M$ first
as a scalar variable $u$. On $|v|\le1/8$, $|u|\le2$ the functions
are analytic with a uniform bound, by the power series for $f$ and
the root about one. The apparent pole at $u=0$ is removable.
For instance $|f(z)-1|<1/10$ at $|z|\le1/2$, and the denominator
stays away from zero on this polydisk. Cauchy's formula bounds the
coefficient of $v^j u^\ell$ by $C8^j2^{-\ell}$ with absolute $C$.
Consequently a truncated linear combination for $B_i$ has total
coefficient norm $O(n^2 t^2)$ for $|v|\le1/16$. It reaches error
$\delta$ with degree $O(\log(2/\delta))$. Polynomial arithmetic
on the two variables with series division and square root about
one computes the coefficients to that accuracy in polylogarithmic
work. Equivalently form exact rational truncated Taylor coefficients
and round at the end. The factorial denominators and products of
at most the truncation order have polynomial bit lengths in the
order and $\log n$.

The other correction is
$R_i=r_i(t)-s_i=(\operatorname{sech}(t)-1)s_i-\tanh(t)D_i$,
an explicit combination of norm $O(|t|)$. Each selected swap or
comparison, on either side and for an index in superposition,
uses a scan or a sorting network on the $n$ entries. This costs
$\widetilde O(n)$ gates per term in a **product**. A controlled
linear combination selects the powers with padded slots and
fresh flags for their factors. Neither the number of pairs nor
the size of the alphabet acts as an uncharged indexed memory.

### 4.2. A fixed point with a small linear part

Take a uniform pair of ordinary permutations $g$ acting on both
sides. Fix a word of length $N=n(n-1)$ for this action by padding
the two insertion decompositions with identities. Let $p_l$ be
the ordinary action of the prefix of length $l-1$, and $s_{i_l}$
the letter at site $l$ including its side. Set identity contributions
to zero. Define the linear map
$$
 \mathcal T(X)=\mathbb E_g\sum_{l=1}^N
        p_l\, (B_{i_l}X-X R_{i_l})s_{i_l}\, p_l^T .
$$
From (2), $W-s_i W s_i=(B_iW-WR_i)s_i$. The conjugations
therefore telescope to $W-\mathcal P(W)=\mathcal T(W)$.
The average $\mathcal P(X)$ is symmetric for any real $X$,
being real block scalar in the real orthogonal Fourier basis.
For $D_*=W-I$ orthogonality now gives
$$
 \boxed{\displaystyle
   D_*=\mathcal T(I+D_*)-\tfrac12\mathcal P(D_*^T D_*) .}       \tag{6}
$$
This identity removes the unknown trace weights from the circuit.

A call to $\mathcal T$ applied to a product has a linear-combination
normalization at most $\alpha=O(n^2(|t|+n^2t^2))$. Choose $c$
so small that one can pad it to $1/32$, including a constant margin
for truncation and arithmetic. The norm of $\mathcal P$ is one.
The exact continuous $D_*(t)$ stays below $1/4$ in norm since
$y\le\alpha(1+y)+y^2/2$ fails at $y=1/4$ and $D_*(0)=0$.
In this ball (6) has at most one solution by contraction.

Expand (6) by unary nodes for $\mathcal T$ and binary nodes for
$-\mathcal P(X^T Y)/2$. A terminal unary node applies $\mathcal T$
to $I$. Give a tree degree equal to its number of unary nodes.
A tree of degree $j$ has at most $j-1$ binary nodes. Its product
uses every child just once, including transposed children in reverse
factor order. The total absolute weights at degree $j$ are bounded
by the coefficients of the nonnegative series
$$
              h(z)=\alpha z(1+h(z))+\tfrac12 h(z)^2 .
$$
Iterating from zero at $z=2$ stays below $1/8$ for $\alpha=1/32$.
Thus the series converges in norm, gives the small solution by
uniqueness, and the tail beyond degree $J$ is at most $2^{-J}/8$.
In particular there is no exponential enumeration of gates in $J$.

### 4.3. Coherent selection and cleanup

The following steps implement the expansion on a public schedule.

1. Compute the scalar coefficients $h_j$ up to $J$ by convolution,
   with $h_1=\alpha$. Sample the tree coherently using the conditional
   weights $\alpha h_{j-1}$ and $h_l h_{j-l}/2$ for each allowed
   split, using the special terminal rule for $j=1$. These rationals
   have polynomial bit length. Padded preorder traversal needs
   $O(J)$ nodes and polynomially many elementary operations in $J$
   for addressing. The identity term in $W$ has its own weight one.
2. For each unary node draw a uniform site $l$, a uniform pair $g$,
   and the linear-combination choices from §4.1. Multiply the site
   average's coefficients by $N$ in setting the normalization.
   A binary node only needs a uniform pair and its minus sign.
   Choose a prefix using the insertion form
   $g=t_n(i_n)\cdots t_2(i_2)$ with $t_j(i)=(i,\ldots,j)$.
   The digits $i_j$ are independent uniforms. At level $j$ the
   padded adjacent word has generator $s_h$ at slots
   $i_j\le h\le j-1$ and identities elsewhere. A prefix consists
   of complete higher levels, a partial cycle and identity lower
   levels. Reset the latter digits in a working copy, decode the
   complete levels by the [near-linear permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding),
   and compose the one partial cycle. Left and right actions use
   $g_1\sigma g_2^{-1}$ so both words have the same product convention.
   This computes each whole prefix in $\widetilde O(n)$ gates,
   without stepping through its quadratically many possible letters.
3. Retain the controls and apply the selected product to the data,
   using its reversed adjoint for transposed subtrees. All matrices
   are real. Use separate flags for factor compressions. Each
   permutation or inverse permutation and each comparison costs
   $\widetilde O(n)$ by sorting and uncomputing. Undo the control
   preparation and compress all work to zero. Padding by cancelling
   unitaries gives the overall normalization two, since
   $1+h(1)<2$. The resulting block is $W/2$ up to the selected
   approximation error. One standard oblivious amplification gives
   the compressed map $3B-4BB^\dagger B$ for initial block $B$.
   At $B=W/2$ this is exactly $W$.

Use $J=O(\log(2/\epsilon))$ with a large enough constant for a
squared error budget. Approximate each generator correction to
$\delta=O(\epsilon^2/\operatorname{poly}(n,J))$. For example,
a uniform error $\xi$ in the norm of the linear map $\mathcal T$
changes the small fixed point by at most $2\xi$, by subtracting
the equations in the $1/4$ ball. The truncated maps can be kept
inside the same coefficient bound. The amplification polynomial
is Lipschitz on contractions, and compressed error $\eta$ relative
to an isometry implies clean error at most $\sqrt{2\eta}$ including
leakage. Reversible control arithmetic, conditional rotations and
gate synthesis use inverse-polynomial shares of the final error
and telescope over the actual circuit. Only the selected, padded
product and the polynomial-size tree traversal are executed.
This gives $\widetilde O(n)$ gates, including controls and cleanup.
The same argument works with a sufficiently precise binary $t$
as a preserved register. These are high-sensitivity parameter
operations in the model of §3.

## 5. A wider interval by removing the first derivative

Put $V=e^{tA}$ and solve instead for $U=WV^T$. It intertwines
$Vr_i(t)V^T$ with $b_i(t)$, and starts at identity. Apply (6)
to $U-I$ with $R_i$ replaced by $\widehat R_i=V r_i(t)V^T-s_i$.
The required improvement is in **linear-combination normalization**.
Small operator errors alone would not guarantee it.

First sharpen the bound for the Young correction (5).
At fixed $x$, $K(x,0)=1$ and $K$ is even in $t$. Also $H(0,t)=0$
and $H$ is even in $x$. Thus the analytic functions
$$
       K_2(x,t)=(K(x,t)-1)/t^2,\qquad H_2(x,t)=H(x,t)/x^2
$$
extend across the apparent poles. They have uniform bounds on
the same polydisk as in §4.1, or on a smaller disk with a fixed
margin. Hence
$$
      B_i=t^2 s_i K_2(tD,t)+t^2D H_2(tD,t)
$$
has normalization $O(nt^2)$ by the Cauchy estimate and the
$2n$ normalization of the JM difference. Use the truncation of
these divided series, so that the small prefactor is explicit.

For the regular correction let $C_i=[A,D_i]$ and $V_u=e^{utA}$.
Twice integrating the commutator in §2 gives the **exact** identity
$$
\begin{aligned}
 \widehat R_i
   &= (\operatorname{sech} t-1)s_i
       +(t\operatorname{sech}t-\tanh t)D_i\\
   &\quad+\int_0^1
         \left(t^2(1-u)\operatorname{sech} t-t\tanh t\right)
                     V_u C_i V_u^T\,du .
\end{aligned}                                                \tag{7}
$$
In (3) use pairs of positions for a right query. For a left
query use the equivalent sum over pairs of values $a<b$, with
sign $\operatorname{sgn}(g^{-1}(b)-g^{-1}(a))$ and left swap
$(a\,b)g$. The two descriptions agree term for term under the
corresponding relabeling of the unordered pair. In either
description a commutator term vanishes unless a pair touches
one of two specified indices. Thus $C_i$ uses at most $2n-3$
terms of normalization one, counting the two signed products of
coefficient $1/2$ for each touching pair. Select one by arithmetic
on the pair rank. This proves $O(nt^2)$ normalization also for
(7), treating the $V_u$ as unitaries.

To implement the integral, sample a uniform dyadic grid point
coherently and include its coefficient divided by a public
$O(t^2)$ bound in a controlled flag. The integrand is Lipschitz
with constant $O(t^2 n (1+|t|n^2))$ by differentiation and
$\|A\|=O(n^2)$. A grid of size polynomial in $n$ and inverse
error suffices in operator norm, so the uniform point uses only
logarithmically many qubits. There is no sequential loop through
that grid. Coefficients can be evaluated as convergent power
series after factoring $t^2$, with a zero-parameter identity
branch.

For a controlled $V_u$ use the signed permutations of (3) with
normalization $\Lambda=n(n-1)/4$. Split time into
$M=\max(1,\lceil2|t|\Lambda\rceil)$ segments. In one segment
the exponential series has total absolute weight at most
$e^{1/2}<2$, uniformly for $0\le u\le1$. Truncate at logarithmic
order, pad the weight to two and amplify once as in §4.3.
Prepare a uniform pair for each matrix factor, apply its sign
and swap by scans, and reverse the preparations. The resulting
cost including synthesized rotations and uncomputation is
$\widetilde O(nM)$. For a varying parameter use a public upper
bound for $|t|$ in $M$. Use a separate controlled implementation
of the inverse in (7). Each segment's ideal action is a clean
unitary. One may allocate a squared tolerance at each amplification
and telescope the resulting clean errors on ideal prefixes.

With both defect bounds, the normalization of the new linear map
is $O(n^3 t^2)$. For sufficiently small $c$ it fits the same
$1/32$ budget for $|t|\le c n^{-3/2}$. The continuity,
contraction, tree sampling and clean error arguments apply with
unchanged constants. Every unary node uses at most two controlled
exponentials in its selected product. They never call the tree
solver. Multiplying the resulting $U$ by $V$ gives $W$ at total
cost $\widetilde O(n(1+n^2|t|))$. The normalized word defects
again multiply the error by at most a polynomial in $n$ before
solving the contraction. In particular the construction uses
only logarithmically many digits of inverse accuracy.

## 6. Checks and remaining gap

The [dense reference](../../../experiments/hecke_barrier.py) constructs the
Hecke matrices from reduced products and trace weights. The
[tests](../../../tests/test_hecke_barrier.py) check both regular orientations,
the undeformed QFT and derivative, the phase witness, the independent
JM expression for (5), explicit finite tree sums in (6), the
double commutator formula (7) and the final multiplication by $V$.
They verify small matrix identities. They do not compile the
high-precision coherent selector.

The local statement is an operation on every permutation, but it
only changes between **nearby Fourier frames**. In (6) the
normalization used for the convergent series grows with the length
of the permutation word and with the deformation. Restarting away
from zero would also require a replacement for the ordinary
permutation twirl and the short prefix decoder. Neither a quasilinear
path to the crystal limit nor a quasilinear absolute QFT follows.
