# Quantum scattering with two growing horizontal strips

Let $A=(r^p)$, $H_j=(r+j,r^{p-1})$, $m=2pr+k$, $L=p+r$ and
$c=r-p$. Consider the [two-axis scattering cell](merge-fusion.md)
with the following margins and incoming corners
$$
              \begin{array}{cc|c}
                   a & b & H_k\\
                   b & d & A\\ \hline
                   H_k & A & T
              \end{array}.
$$
The two determinant restrictions force $b=D(d)=(r-d_p,\ldots,r-d_1)$
for $d\subseteq A$. By duality in $U(p)$, the other condition is
that $a/d$ is a horizontal $k$-strip. All these couplings have
multiplicity one, as do the [outgoing ones](../marks/strip-gram.md#1-channels-and-the-loss-on-one-fixed-path).

**Bound.** For $g=C_*\log(m/\epsilon)$ with $C_*$ sufficiently large,
the physical connection $J$ in compact corner coordinates has a clean
circuit of operator error at most $\epsilon$ and cost
$$
                  \widetilde O\big(\operatorname{poly}(k+1)\,p(L+k)\big).
                                                               \tag{1}
$$
In particular the bound is quasilinear in $m$ when $p=O(r)$ and
$k=\operatorname{polylog}(m+2)$. The four external carrier indices
pass through unchanged. The construction uses the
[ordinary crossed circuit](../marks/strip-gram.md) once and supplies
the missing scattering phases on both ends. The phase identities
below hold at every $g>0$. The approximation of the remaining real
matrix by a permutation uses large $g$.

The ordinary crossed circuit sums over all strip histories. For
the phase alone, **one predecessor per level suffices**, provided
it is chosen using the quantum connection. There is no need for a
lower bound on the probability of any complete history.

## 1. Assembly and conventions

Use the unitary fork changes $L^t_{u,v}$ of the
[six-factor identity](merge-six.md) and put
$$
 C(d)=(L^A_{b,d})^2,\qquad
 S_k(a,d)=(L^{H_k}_{a,b})^2,\qquad
 Z(T)=(L^T_{H_k,A})^2 .
$$
The subscript $k$ of $Z$ is implicit in $|T|$. Both axes use the
same real restriction embeddings. Each line occurs twice, so signs
on ordinary and real Hecke lines cancel separately. By
[flip equivariance](merge-marked.md#2-three-facts-about-changing-a-fork)
either order of a multiplicity-one fork gives the same square.
In particular the choice of ordinary orientations in the strip
circuit is compatible with these scalars.

Write $X$ for the ordinary crossed map, $X_q$ for the real Hecke
one at $q=e^{-\pi g}$ and $N(t)=\sum_i(i-1)t_i$. Exactly,
$$
       XJ=\operatorname{diag}(Z)\,X_q\,
                  \operatorname{diag}(S_k C)^\dagger .
$$
By the [two-diagram rule](merge-diagrams.md#1-the-result) and
the six-factor estimate, the following operation approximates
$XJ$ with operator error at most $24e_m$, where
$e_m=8\binom{m+1}{2}q$ and $24e_m<1$,
$$
 \boxed{\displaystyle
   |a,b,b,d\rangle\longmapsto
      (-1)^{N(T)+N(a)+N(d)}\frac{Z(T)}{S_k(a,d)\,C(d)}|T\rangle ,
   \qquad T=(r+a_1,\ldots,r+a_p,b).}                         \tag{2}
$$
Pad $a,d$ to $p$ rows. The sign contributions of the four margins
and the two copies of $b$ are even. Follow (2) by $X^\dagger$.

We use the [three-group identity](merge-marked.md#2-three-facts-about-changing-a-fork)
in the following form. For three children $B,U,x$ with $x$ a
singleton and fixed total $t$, set $V$ equal to the sum of
transpositions between $B,U$ and $W=J_U$ equal to the sum between
$U,x$. Write $J_B$ for the analogous sum with $B$. Up to independent
scalar shifts in $V,W$, the ordinary change $F_g$ is the connection
$\Phi_g(V,W)$ of
$$
    i f'=g\left(\frac Vz+\frac W{z-1}\right) f
$$
from zero to one with endpoint references removed, expressed from
left- to right-coupled bases. For a left path through $u$ and a
right path through $v$, both using only multiplicity-one edges,
$$
   (F_g)_{vu}\, L^u_{B,U}\,E_u(\operatorname{ct}(t/u))
    = L^t_{B,v}\,E_U(\operatorname{ct}(v/U))\,(F_q^{\rm real})_{vu}.
                                                               \tag{3}
$$
This entrywise identity allows multiplicities elsewhere in the
change of basis. Here $\operatorname{ct}$ denotes column minus row,
and the scalar functions are
$$
 \begin{split}
 h(y)&=\Im\log\Gamma(1+igy),\qquad
 H(y)=h(y-1)+h(y+1)-2h(y),\\
 E_U(y)&=\exp\left(\tfrac i2[h(y)+\sum_{v\in U}H(y-v)]\right),\\
 C(d)&=\exp\left(i\sum_{v\in D(d)}[h(r-v)-h(p+v)]\right).
 \end{split}
$$
The sums use contents with multiplicity. The last equality is
the [determinant formula](merge-marked.md#2-three-facts-about-changing-a-fork).
For a nonzero entry in (3), the square of its phase cancels the
unknown real sign of the Hecke entry.

## 2. Incoming phase by rank-one transport

Choose any order of the boxes of $a/d$ preserving diagrams. At
step $j$ let $\nu$ be the previous shape, $y$ the next content,
$x_j=r+j-1$ and $P_j=p+j-1$. Use the full lists
$$
            Y_i=\nu_i-i+1,\qquad B_i=d_i-i,\qquad 1\le i\le p.
$$
Starting at $S_0(d,d)=C(d)$ use
$$
 \begin{split}
 \omega_j(y)&=h(P_j)+\sum_{i=1}^p[h(y-Y_i)-h(y-B_i)],\\
 S_j(\nu+\square_y,d)
   &=S_{j-1}(\nu,d)
       \left(\frac{E_{H_{j-1}}(x_j)}{E_\nu(y)} e^{i\omega_j(y)}\right)^2 .
 \end{split}                                                    \tag{4}
$$

To prove this, take children $b,\nu,x$ at total $H_j$. In the right
basis $W$ is diagonal on the possible additions to $\nu$ with
contents $Y_i$ for $i=1$ or $\nu_i<d_{i-1}$. Indeed $Q_b^*\otimes
Q_{H_j}=Q_d\otimes\mathrm{Sym}^j$ in $U(p)$, where $Q_\mu$ is
the irreducible of highest weight $\mu$. Pieri gives precisely the
additional horizontal strip constraint. The sum $J_b+J_\nu$ has
possible eigenvalues $x_j,c$ from removing a box of $H_j$.
The first picks the unique left path through $H_{j-1}$, with unit
vector $u$. The second can be absent. The central transposition
sum is scalar at the total and on each child. Thus we can take
$$
       V=cI-J_b-J_\nu=-P_j uu^\mathsf T,\qquad V+W=cI-J_b.
$$
Adding to $b$ in row $p+1-i$ gives eigenvalue $B_i$ of $V+W$,
with $i=p$ or $d_i>\nu_{i+1}$. Indeed this replaces $d_i$ by
$d_i-1$ in the dual Pieri rule for $\nu$. If $d_p=0$, adding
to the first row of $b$ is still allowed, since the resulting
dual weight with final entry $-1$ can be translated by a common
determinant before applying Pieri.

Exactly the omitted pairs $Y_{i+1}=B_i$ cancel in (4). In the
remaining lists $Y',B'$ the entries strictly interlace, since
$Y_i>B_i\ge Y_{i+1}$ before cancellation. Hence all components of
$u$ on the remaining coordinates are nonzero by the rank-one
determinant lemma. The
[rank-one connection calculation](merge-marked.md#3-the-incoming-correction-by-one-rank-one-connection)
uses only this spectral data. Explicitly, its forward amplitude from
$u$ to the $y$ coordinate is, up to a real sign,
$$
 |u_y|\,\Gamma(1+igP_j)
       \frac{\prod_{v\in Y'}\Gamma(1+ig(y-v))}
            {\prod_{v\in B'}\Gamma(1+ig(y-v))}.
$$
This follows from the same scalar series recurrence there with
$P_j$ in place of $p$, since the determinant quotient uses the
spectra of $W$ and $W-P_j uu^\mathsf T$. It is nonzero and has
phase $e^{i\omega_j(y)}$ up to sign. Applying (3) and the flip
identity proves (4). Only the phase is evaluated even if the
magnitude is tiny.

**Order check.** Telescoping along the rows gives
$$
  h(y)+\sum_{v\in\nu}H(y-v)
   =h(y+p)+\sum_i[h(y-Y_i)-h(y-Y_i+1)].
$$
In the angle of (4), the part from $E_\nu^{-2}$ together with
$2(\omega_j-h(P_j))$ therefore starts at
$$
         -h(y+p)+\sum_i[h(y-B_i-1)-h(y-B_i)]
$$
when $\nu=d$. Every previously added content $v$ contributes the
additional $h(y-v-1)-h(y-v+1)$, an even function of $y-v$. Thus
each unordered pair contributes once, independently of history.
The remaining terms depend only on $j$. This also gives a way to
evaluate the incoming square in $\widetilde O(L+k)$ gates for
polylogarithmic $g$. Form integer histograms of strip contents and
$B_i$ over $O(L+k)$ sites. Differences use ordinary convolutions
with one histogram reversed. For pairs of strip boxes subtract
the diagonal and divide the ordered sum by two. The $x_j$ terms
for $H_{j-1}$ use the row telescope with $p-1$ equal lower rows,
which telescope again. To evaluate $C(d)$ use a histogram of
$D(d)$ by adding each row's interval with two endpoint updates
and a prefix sum. Sorting the updates avoids random access, and
integer convolutions with polynomial-size entries reduce to
quasilinear bit multiplication by packing with logarithmic guards.

## 3. Outgoing phase from a short row of the connection

Fix $T$ at level $j=|T|-2pr>0$. Put
$\gamma_i=T_i-r$, $\lambda_i=r-T_{2p+1-i}$, padding with zeros.
For each $\gamma_i>\lambda_i$ include the roots
$$
      \gamma_i+p-i+\tfrac12,\qquad -\lambda_i-p+i-\tfrac12
$$
for rows $i,2p+1-i$, respectively. Call the list $\mathcal R$.
For a true root $z$, write $u_z=z+c-1/2$ for its removed content,
$U_z=T-\square_{u_z}$. Use the [ordinary backward probabilities](../marks/strip-gram.md#2-exact-probabilities-for-all-predecessors)
$$
 w_z^2=\frac{(z-1/2)(z+L-1/2)}{j(L+j-1)}
                         \prod_{v\in\mathcal R\setminus\{z\}}
                                      \frac{z+v}{z-v} .           \tag{5}
$$
Keep the dummy negative root when $\lambda_1=r$ and $\gamma_1>r$
in this product, then drop that coordinate with weight zero.
There are $s\le2j$ true coordinates, one for every possible left
path for the children $A,H_{j-1},x$. All left paths have
multiplicity one. Pick their signs so that the right line through
$H_j$ is the unit vector $w$ of positive square roots in (5).
Swapping the first two children when importing (5) changes only
the left path signs. Put
$$
    D=\operatorname{diag}(z),\qquad a_0=(L-1)/2,\qquad b_0=L/2.
$$

**Recover both residues.** The two centered singleton sums are
$E=J_{H_{j-1}}-(r-1-p)I/2$ and $F=J_A-cI/2$. By the Young content
rule,
$$
 D=E+F,\qquad F^2=b_0^2 I,\qquad
 E^2=a_0^2 I+j(2a_0+j)ww^\mathsf T .
$$
Indeed $E$ has eigenvalue $a_0+j$ on $w$ and only $a_0,-a_0$
off that line. Substituting $F=D-E$ gives $DE+ED=D^2+E^2-F^2$.
No sum $z+v$ vanishes. The strip inequalities separate the
positive intervals $[\lambda_i+p-i+1/2,\gamma_i+p-i+1/2]$ from
one another and every retained interval has positive width.
Consequently the full ordinary matrix is determined entrywise,
$$
 \boxed{\displaystyle
  E_{zv}=\frac{\mathbf 1_{z=v}(z^2+a_0^2-b_0^2)
                          +j(2a_0+j)w_z w_v}{z+v}.}             \tag{6}
$$
Centrality as in §2 lets us use $V=-D$, $W=E$. Thus the required
row in (3) is precisely
$$
                   f=w^\mathsf T\Phi_g(-D,E).
$$

**Take a single step.** Choose any $z$ with $f_z\ne0$. Then
$$
 \boxed{\displaystyle
       Z(T)=Z(U_z)\left(
        \frac{E_{U_z}(u_z)}{E_{H_{j-1}}(x_j)}
                    \frac{f_z}{|f_z|}\right)^2 .}              \tag{7}
$$
In fact (3) on the selected entry uses $L^{U_z}_{A,H_{j-1}}$
on the left and $L^T_{A,H_j}$ on the right. Both squares are
unchanged by reversing their two children. This proves (7) for
every nonzero choice in the row. A different real sign convention
for any path multiplies the corresponding entry by a sign and
leaves (7) unchanged.

Recurse on $U_z$ alone, down to a rectangular pair $T_0$. For
completeness put $\delta$ equal to the bottom $p$ rows of $T_0$,
$n=L-1$ and $Y=\{\delta_i+p-i:1\le i\le p\}$. Use
$$
 Z(T_0)= C(D(\delta))^2
          \exp\left(i\sum_{y\in Y}(A_y+D_{n-y})\right) ,
$$
where $A_y,D_{n-y}$ denote the [Hahn angles](merge-hahn.md#1-a-one-particle-scattering-identity)
at parameters $(2n,n,n)$. This is the [rectangular starting scalar](merge-marked.md#4-two-outgoing-copies-from-at-most-four-channels),
including its [finite-coupling equality](merge-marked.md#6-what-is-left-at-finite-coupling).
No choice of a square root of a fork phase is needed.

The exact row has norm one by unitarity. With componentwise
absolute error at most $\delta_*\le1/(4\sqrt{s})$, a largest
computed entry has true magnitude at least $1/(2\sqrt{s})$.
Consequently the squared phase error at that step is
$O(\sqrt{s}\,\delta_*)$. Ties in rounded magnitudes can be
broken by any deterministic rule, since every eligible branch
satisfies the same exact equation. The errors **add** down the
selected path. At no stage is the product of all chosen amplitudes
used as a denominator or as a postselection probability.

## 4. Cost and checks

Scan at most $2p$ rows per level to construct the spectra and
predecessors. Products in (5) have $O(j\log(m+2))$-bit integer
numerators and denominators and can be formed exactly. Square
roots to absolute precision suffice. All denominators in (6)
have magnitude at least one. The matrix norms of the two residues
are $O(L+k)$. Edge and determinant angles can use direct sums
over $O(m)$ boxes with fixed-precision log gamma evaluations, or
the telescopes of §2. The rectangular starting sum uses the
[Hahn phase tables](merge-marked.md#5-cost-and-checks) on $O(L)$
sites with sorted lookup.

Here is an explicit extension of the [logistic integration bound](merge-marked.md)
to dimension $s$. In clock $\tau=\log(z/(1-z))$ the generator is
$g[(1-z)V-zW]$ with limits $gV,-gW$. Put $M=1+g(L+k)$.
After reference removal, the integrated tails beyond
$|\tau|=O(\log(M/\delta_*))$ cost $O(\delta_*)$. The reference
exponentials are diagonal for $V$ and degree at most two in $W$
by interpolation on $a_0+j,a_0,-a_0$, separated by at least one.
This costs polynomially many arithmetic operations in $s$ with
logarithmic guard bits for polynomial conditioning.

Use steps of length $\alpha/M$ for sufficiently small constant
$\alpha$. In units of one step the coefficients are analytic and
bounded in operator norm in complex disks of radius two. The
local fundamental solution has a constant norm bound there by
the integral equation. Taylor truncation therefore needs degree
logarithmic in the step count and inverse error. Coefficients
follow by convolution from $z'=z(1-z)$ in the original clock and
the linear equation, with at most polynomial work in $s$ and the
degree per step. Compute each initial logistic value independently.
In scaled units the local recurrences propagate rounding errors
by at most a polynomial in $s$ and the degree per coefficient
level, so polylogarithmic guard bits suffice over one step.
Exact steps on the real clock are unitary. Taking the local
matrix error at most a sufficiently small constant times
$\delta_*$ divided by the step count keeps accumulated error
$O(\delta_*)$. Perturbations of the residues are controlled by
the same integrated norm bound on the finite interval and the
endpoint references. This gives
$\widetilde O(\operatorname{poly}(j+1)M)$ gates per level.

All these computations can use fixed public caps and reversible
arithmetic on coherent labels. For instance, take $\delta_*$
a sufficiently small constant times $\epsilon/(k+1)^{3/2}$ and
divide the remaining scalar arithmetic budget over the sums and
products. Apply the resulting diagonal phases and reverse the
work, including the branching decisions. The signed permutation
and its inverse use row scans. The uniform phase bounds are
operator bounds because the label map is a permutation. Together
with $24e_m$ and the clean error of the ordinary $X^\dagger$
circuit this proves (1), after allocating a constant fraction
of the error to each stage.

The [reference calculation](../../../experiments/merge_strip_quantum.py)
and [tests](../../../tests/test_merge_strip_quantum.py) compare
(4) with a numerical rank-one ODE, check (7) for every initial
choice on examples with up to six true roots, and integrate the
full radial cell in the ordinary Young representation. The table
reports operator norms after removing the proposed phases from
the latter calculation. It uses the signed permutation $P$ of (2).

| $p$ | $r$ | $k$ | $g$ | Channels | $\|\Im X_q\|$ | $\|X_q-P\|$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 2 | 0.35 | 10 | $6.96\cdot10^{-9}$ | 0.7718 |
| 2 | 1 | 3 | 0.31 | 4 | $2.87\cdot10^{-10}$ | 0.5556 |
| 2 | 1 | 3 | 2.4 | 4 | $2.40\cdot10^{-9}$ | $7.52\cdot10^{-4}$ |
| 2 | 1 | 3 | 4 | 4 | $4.02\cdot10^{-9}$ | $4.93\cdot10^{-6}$ |

The imaginary part vanishes in exact arithmetic. These are
small numerical checks of the formulas. The cost estimate uses
the compact labels as input. It excludes conversion of unrestricted
permutations to these labels. General added diagrams can have
higher-dimensional LR spaces where a single row entry no longer
determines the desired matrix, and the unrestricted QFT exponent
remains open.
