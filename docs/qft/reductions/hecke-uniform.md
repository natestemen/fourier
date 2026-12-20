# Hecke transport to a constant times inverse degree

The [fixed-order argument](hecke-packets.md) reaches
$|t|\le C n^{-1-\delta}$ for each fixed $\delta>0$.
Here we take order proportional to $\log((n+2)/\epsilon)$. The proposed
bound for the entire relative transform on permutation registers is
$$
 \boxed{\quad W_n(t)=F_n(0)^T F_n(t),\qquad
        |t|\le c/n,\qquad
        n\,\operatorname{polylog}((n+2)/\epsilon)
        \ \text{bounded-arity gates}.\quad}                    \tag{1}
$$
The constant $c>0$ is absolute and sufficiently small. The
simulation input is the [shared partition construction](shared-partition.md)
for a time-dependent generator of polylogarithmic arity. The
error convention is clean operator error including references.
The parameter can also be an unchanged binary control. There
is still a gap between (1) and the large-deformation limit.
This result alone supplies no absolute Young transform.

Two changes make the order uniform. Work with the derivative
$W'W^T$, whose action on a transported comparison has a power
series with an integration divisor. In a commutator with a
Young correction, use only the adjacent transpositions needed
to change the order of the selected sites.

## 1. Formal equations at zero

Use the [pattern and marked sums](hecke-packets.md#1-pattern-operators-and-marked-pairs)
$\Phi_{r,n}$ and $\Psi_{r,n,i}$. A pattern sum inserts one
matrix on the relative ranks at each $r$-subset of positions.
A marked sum uses only subsets containing $i,i+1$ and may
depend on their local ranks $j,j+1$. The left convention
works on inverse words with marked **values**. A pattern sum
on positions has a value description obtained by conjugating
the small matrix by local word inversion.

For either side use centered generators $r_i(t),b_i(t)$ and
the ordinary adjacent swap $s_i$ as in
[the relative circuit](hecke-barrier.md#2-the-derivative-on-the-actual-permutation-register).
Let $P_i$ range over $s_i$ and the diagonal ascent sign.
Write
$$
 \begin{aligned}
   r_i(t)&=\sum_P \rho_P(t)P_i,\quad
          (\rho_s,\rho_D)=(\operatorname{sech}t,-\tanh t),\\
   b_i(t)&=s_i+\sum_{a\ge2} t^a B_{a,i},\\
   G(t)&=W'(t)W(t)^T=\sum_{k\ge1}t^{k-1}G_k,\qquad
   M_i^P(t)=W(t)P_iW(t)^T=\sum_{d\ge0}t^d M^P_{d,i}.
 \end{aligned}
$$
These are formal series for now. Denote $[t^a]\rho_P$ by
$\rho_{P,a}$ and set $B_{1,i}=0$. Differentiating
$W r_i W^T=b_i$ and $M_i^P$ gives
$$
 \begin{aligned}
 N_{k,i}:=[G_k,s_i]
 &=k B_{k,i}
   -\sum_{a=1}^k\sum_P a\rho_{P,a} M^P_{k-a,i}
   -\sum_{a=2}^{k-1}[G_{k-a},B_{a,i}],\\
 M^P_{0,i}&=P_i,\qquad
 d M^P_{d,i}=\sum_{l=1}^d [G_l,M^P_{d-l,i}]\quad(d>0).
 \end{aligned}                                                \tag{2}
$$
First obtain the two lists $N_{k,i}$, then $G_k$, then $M^P_{k,i}$.
The skew-symmetric $G_k$ is determined by its commutators on
both sides because the joint commutant is real block scalar.

The same triangular proof as for
[the logarithm](hecke-packets.md#2-exactly-k1-sites-suffice-at-order-k)
shows that $G_k$ has pattern coefficients $C_{k,r}$ of orders
$2\le r\le k+1$. The marked coefficients for $B_a,N_k,M_d$
have orders at most $a+1,k+1,d+2$ respectively. Indeed $B_a$
has the stated bound by the [JM formula](hecke-packets.md#2-exactly-k1-sites-suffice-at-order-k).
In a commutator disjoint terms cancel, so adding $G_l$ to
a marked sum increases the order by at most $l$. Finally the
marked coefficient of $N_k$ at order $r$ and mark $j$ is exactly
$[C_{k,r},s_j]$ in the corresponding convention. Triangular
subtraction across sizes proves this on both sides and eliminates
all higher orders. These are identities of local matrices even
with repeated occurrences of a position in a product.

## 2. Normalizations for local selectors

Fix $n\ge2$ and let the truncation order $K$ be arbitrary.
Terms on more than $n$ sites are unnecessary since the union
of supports never has fewer sites than either input.
For each local coefficient use a linear combination of products
of contractions, with the same upper bound on the absolute
weights for all admissible mark ranks and either side. A
superscript denoting the side is suppressed. Inverse-word
conventions on local matrices cost just two local permutations.

Use raw upper bounds $c_{k,r},u_{k,r},m_{d,r},b_{a,r}$ for
$C_{k,r}$ and the respective marked coefficients of $N_k,M_d,B_a$.
For $B_a$ require the terms to be actual permutations of local
positions, allowing signed scalar weights. For $M_d$ take a
common bound for both initial marks $P$. Use the following
weighted sums for analysis, at the ambient $n$.
$$
 \begin{aligned}
  c_k&=n^{-k-1}\sum_r\binom nr c_{k,r},&
  u_k&=n^{1-k}\sum_r\binom{n-2}{r-2}u_{k,r},\\
  m_d&=n^{-d}\sum_r\binom{n-2}{r-2}m_{d,r},&
  b_a&=n^{1-a}\sum_r\binom{n-2}{r-2}b_{a,r}.
 \end{aligned}                                                \tag{3}
$$
For instance a selector of $G_k$ on $n$ positions has total
normalization at most $n^{k+1}c_k$.
The bounds on $N_k,M_d,B_a$ are $n^{k-1}u_k,n^d m_d,n^{a-1} b_a$.

**Initial terms.** We can take $m_0=1$, $b_a\le C_0^a$ for
an absolute constant $C_0$. For the latter, expand
$$
 B_i(t)=t^2 s_i K_2(tD,t)+t^2 D H_2(tD,t),\qquad
 D=s_i+\sum_{j<i}((j\,\,i+1)-(j\,\,i)).
$$
The [analytic scalar bounds](hecke-barrier.md#5-a-wider-interval-by-removing-the-first-derivative)
give powers of $D$ up to $a-1$ with sum of absolute coefficients
at most $C^a$ at degree $a$. To generate an order-$r$ marked
coefficient use those powers in $r$ positions, rejecting any
word missing one of the $r-2$ other positions. This gives
$b_{a,r}\le C^a (2r)^{a-1}$. Now
$\binom{n-2}{r-2}\le n^{r-2}/(r-2)!$,
$r^{r-2}/(r-2)!\le C^r$ and
$(r/n)^{a+1-r}\le1$. Thus (3) has the desired exponential
bound after increasing the constant.

**Recovering $C_{k,r}$.** On the small group $S_r$ average over
both ordinary actions. The average of $C_{k,r}$ is zero by
skew-symmetry, since the two-sided commutant is symmetric.
Telescope its difference from its conjugate by the two
permutations, using adjacent letters in $r(r-1)$ padded slots.
Each term is a conjugate of $[C_{k,r},s_j]s_j$ by a prefix.
Use a uniform pair and one uniform slot. The available marked
coefficients of $N_k$ therefore give
$$
         c_{k,r}=r(r-1)u_{k,r},\qquad c_k=(1-1/n)u_k .        \tag{4}
$$
This uses only one occurrence of the marked coefficient per
selected term. At no stage is an $r!\times r!$ matrix tabulated.

## 3. Two different commutator estimates

Consider a pattern of order $r$ and a marked term of order $s$.
In the union of size $v=r+s-j$ let $j\ge1$ be the intersection
size. To produce a particular marked coefficient on this union
one chooses the marked $s$-set $S$ containing the two marks and
then the $j$ elements of it that belong to the pattern support
$A$. All $v-s$ outside sites must be in $A$. There are
$$
                  \binom{v-2}{s-2}\binom{s}{j}                 \tag{5}
$$
choices. When summing (5) over union sets in $[n]$ containing
the two fixed marks, we can instead choose $S$ first and then
any $r$-set $A$. The count is
$\binom{n-2}{s-2}\binom nr$ times the probability of the given
intersection size $j$. The mean intersection size is exactly
$rs/n$, since each element of $S$ belongs to a uniform $A$
with probability $r/n$.

**A transported comparison.** In a term $[G_l,M_{d-l}]$
use both product orders and retain just $j\ge1$. The
probability of this event is at most $rs/n$. The input
normalizations in (3) contribute $n^{l+1}n^{d-l}$,
and the output divisor is $n^d$. Thus
$$
        d m_d\le 2\sum_{l=1}^d
                    (l+1)(d-l+2) u_l m_{d-l}.                \tag{6}
$$
The integration divisor $d$ will be essential here.

**A Young correction.** In $[G_l,B_a]$ both product orders
would introduce growth with $l$ without an integration divisor.
Instead fix $S$ and one permutation $\pi$ on it in the
selector of $B_a$. In the left convention use local inverse
words throughout. Write $P_\pi$ for the action of $\pi$ on
the positions of the chosen convention. Reindex the second
sum in the commutator to obtain
$$
 \sum_A [(C_{l,r})_A,P_\pi]
     =\sum_A\left((C_{l,r})_A-
          P_\pi(C_{l,r})_{\pi^{-1}A}P_\pi^{-1}\right)P_\pi .
                                                               \tag{7}
$$
Here the family of $A$ in (5) is closed under $\pi$. The two
local matrices inside the parentheses are on the **same**
support. They differ by conjugation by the permutation $p$ of
its local ranks induced by $\pi:\pi^{-1}A\to A$. All but $j$
entries of these lists retain their mutual order. The inversion
count of $p$ is therefore at most $jr$. By telescoping the
local difference along its adjacent word, each selected term
uses only a single $[C_{l,r},s_q]$ on that pattern. Thus (5)
now costs $jr\,u_{l,r} b_{a,s}$ per choice, bypassing the
$r(r-1)$ factor in (4).

In the count over the ambient set, the average of $jr u_{l,r}$
is $sr^2 u_{l,r}/n\le (2s/n)c_{l,r}$. The powers in (3)
supply $n^{l+1}n^{a-1}/n^{l+a-1}=n$. Hence the contribution
of this commutator to $u_{l+a}$ is at most
$2(a+1)c_l b_a$ using $s\le a+1$. The multiplier is independent
of $l$, which prevents factorial growth.

## 4. An exponential majorant with polynomial time selection

Equations (2), (6), (7) and analyticity of the two $\rho_P$
give the bounds
$$
 \begin{aligned}
 u_k&\le C^k+\sum_{a=1}^k C^a m_{k-a}
                    +\sum_{a=2}^{k-1} C^a u_{k-a},\\
 d m_d&\le 2\sum_{l=1}^d (l+1)(d-l+2)u_l m_{d-l}.
 \end{aligned}                                                \tag{8}
$$
These are estimates on selector normalizations, including
the losses from rejection and from both product orders in (6).
Put $p_k=(k+1)u_k$ for $k\ge1$ and $q_d=(d+2)m_d$ for $d\ge0$.
The first inequality remains valid for $p,q$ with a larger $C$
since $(k+1)/(k-a+1)\le a+1$. The second gives
$q_d\le6\sum_{l=1}^d p_l q_{d-l}$. For $S(z)=Cz/(1-Cz)$
their coefficients are majorized by the formal series
$$
           P=S(1+Q+P),\qquad Q=2+6 P Q .
$$
Both have a positive radius of convergence. For instance solve
$Q=2/(1-6P)$ and use the implicit function theorem at $P=z=0$.
Hence $u_k,c_k,m_k\le C_1^k$ for **all** $k\ge1$ with absolute
$C_1$. We used the exact binomial counts in (3) to avoid any
condition on the size of $k$ relative to $n$.

Here is more detail on generating the actual normalized blocks.

1. Work with **raw** positive rational bounds. For a marked
   order $s$ use the word bound in §2 for $B_a$ and one for
   $M_0$ at $s=2$. For each coefficient in (2) sum the raw
   contributions at the indicated order. In the first
   commutator use (5) times $jr u_{l,r} b_{a,s}$.
   In the second use (5) times $2c_{l,r}m_{d-l,s}/d$.
   Use (4) for the unmarked coefficients. This dynamic
   calculation has polynomially many entries and choices in
   $K$, including the order of each overlap.
2. At a sum choose the branch with probability proportional to
   its bound. At (5) choose the two subsets uniformly, with
   reversible binomial counts. At (7) choose the word of $B_a$
   first, compute $p$ on the selected lists, and take a uniform
   adjacent slot among $jr$ choices. Reject padding. Apply the
   prefix conjugation and the indicated permutations together
   with the one marked child. At (6) keep both product orders
   by a sign-controlled choice. A recursive product calls each
   child once. In particular a word of $B_a$ in (7) is selected
   as an actual permutation, including its sign outside the
   commutator, before the support reindexing. Moving between
   local position and local value descriptions uses the
   inversion on sorted ranks, without an ambient sort.
3. On every branch there are $O(K)$ coefficient nodes. Each
   $N_k$ node spends at least one unit of total degree before
   passing to a smaller coefficient. Each nonterminal $M_d$
   makes one such $N_l$ child via (4) and another $M_{d-l}$.
   The tree is generated first in padded registers, including
   product orders, and traversed using a public polynomial
   number of slots. This avoids physically emitting all possible
   subtrees. The elementary leaves are signed permutations,
   comparison signs or zero blocks. Values within a support
   can be converted to their relative ranks by a reversible
   sort, applied to the desired local word, and restored, since
   the multiset is preserved.
4. Exact rational arithmetic for the tables needs polynomial
   bit lengths. The elementary coefficients through degree $K$
   have polynomial bit lengths by the
   [scalar series construction](hecke-barrier.md#41-pulling-back-the-young-corrections-without-the-qft).
   A common denominator for each expanded term is the product
   of the polynomially many elementary denominators and integers
   through $K+2$, raised to a sufficiently large $O(K)$ power.
   Subset multiplicities are integers. This bounds the exact
   reduced denominators too, and (3), (8) bound the numerator
   bit lengths by a polynomial in $K,\log n$. Use reduction to
   lowest terms during the classical tabulation. All local
   selection and amplitude synthesis therefore take polynomial
   time in $K,\log(n/\xi)$ at precision $\xi$.

## 5. Convergence and circuit cost

The coefficients $G_k$ are now bounded by $n^{k+1} C_1^k$ in
operator norm. Thus their series converges absolutely for
$|t|<1/(C_1 n)$ and gives the actual $G(t)$ throughout this
real interval. Indeed [the matrix formulas](hecke-barrier.md#1-basis-trace-and-conventions)
are real analytic for real $t$ including zero. The formal
series agrees locally with the Taylor series, so uniqueness of
analytic continuation on a real interval gives equality.

Take $T=c/n$ with $q=C_1 c\le1/4$, truncate the generator to
$A(t)=\sum_{k=1}^K t^{k-1}G_k$, and let $V(t)$ solve
$V'=A V$ with $V(0)=I$. Both true and truncated generators
are skew-symmetric. Therefore Duhamel's formula gives, for
$|t|\le T$,
$$
 \|W_n(t)-V(t)\|\le
     \int_0^{|t|}\sum_{k>K} n^{k+1} C_1^k u^{k-1}\,du
       \le n\sum_{k>K} q^k/k .
$$
Choosing $K=\lceil\log_2(4(n+2)/\epsilon)\rceil$ makes this
less than $\epsilon/2$. No residual Fourier correction is needed.

Rescale the evolution to time $z\in[0,1]$, with generator
$t A(zt)$. Its terms on each $r$-set have a selector whose
normalization after binomial scaling satisfies
$$
 \binom{n-1}{r-1}\sum_{k=r-1}^K T^k c_{k,r}
        \le r \sum_{k=r-1}^K c^k c_k
        \le r \sum_{k=r-1}^K q^k .                           \tag{9}
$$
The first inequality uses
$\binom{n-1}{r-1}=(r/n)\binom nr$ and (3). The bound is
absolute, uniformly over arities. Site words have $O(\log n)$
bits. Each local matrix is skew-symmetric on distinct values,
extended by zero on ties. The permutation subspace is reducing.
Use the selector of §4 and a flag for the signed polynomial
factor $(t/T)^k z^{k-1}$. The coefficients in (9) are known
before touching the data, so the normalized blocks are efficient
on co-located records with their names. Derivatives in rescaled
time have an additional factor at most $K$ in the bound (9).
In particular arithmetic and rotations can be computed to any
inverse-polynomial share of the final tolerance using polynomial
work in the logarithms. A controlled parameter uses the same
public truncation order and all of the same normalizations.

The [time-dependent shared partition estimate](shared-partition.md)
applies with arity $\min(n,K+1)$ and absolute budget. Use
clean tolerance $\epsilon/2$ in that simulation. This proves
(1), including the same qubit bound and the adjoint on the ideal
image. At $n=1$ the transform is the identity. The argument makes
no assumption about the initial permutation state. The small
parameter $n|t|$ is needed to sum the generator coefficients
in (9). Extending the path beyond this window would need
additional control of those contributions.

## 6. Exact Taylor radius of the generator

For $n\ge2$ the Taylor radius at zero of the matrix $G(t)$
is exactly $\pi/n$. To see the lower bound, continue
[the Fourier matrix formulas](hecke-barrier.md#1-basis-trace-and-conventions)
to complex $t$ in $|t|<\pi/n$. Every $[h]_Q$ in a hook
denominator is nonvanishing there, with $Q=e^{2t}$. Indeed
$1\le h\le n$ and the first possible nonremovable zero is
at distance $\pi/h$. The axial distances obey $1\le|d|\le n-1$.
For $|d|>1$ the squared off-diagonal coefficient
$$
    \frac{\sinh((d-1)t)\sinh((d+1)t)}{\sinh(dt)^2}
$$
is also nonvanishing on the disk after filling the removable
singularity at zero. For $|d|=1$ the coefficient vanishes
identically. All square roots therefore have holomorphic
branches with the prescribed real values. Consequently $W$
and $G=W'W^T$ are holomorphic throughout this disk, using
ordinary transpose in the analytic continuation.

If $G$ were holomorphic on a larger disk, then the linear
equation $W'=GW$ with $W(0)=I$ would give a holomorphic
continuation of $W$ there. But the trivial-row, identity-column
entry of $F_n(0)W$ is
$$
                   \left(\prod_{h=1}^n[h]_Q\right)^{-1/2}.
$$
Its square has a simple pole at $t=\pi\mathrm i/n$ since only
the factor with $h=n$ vanishes there. This proves the upper
bound. Thus the achieved window has the right scale for a
Taylor expansion of this generator about zero. For continuation
along the real axis, the [three-letter test](hecke-sign.md)
also limits pointwise fits in the same mean-field normalization,
including simultaneous input and output generators. Without
normalization, the [prefix](hecke-arity.md) and
[last-letter](hecke-rank.md) tests still constrain operators
on relative ranks. On the input side, [short intervals](hecke-tail.md)
miss part of the terminal generator even at fixed positive $t$.

The [tests](../../../tests/test_hecke_uniform.py) check the
reindexing of the marked commutator, the finite coefficient
recurrence and the small propagator against dense real matrices.
They do not constitute an end-to-end circuit verification.
