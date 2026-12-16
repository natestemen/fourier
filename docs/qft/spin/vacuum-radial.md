# The vacuum double cosets and sharp prediction from one orbit

15 December 2026. The [vacuum sign](blade-weak.md) is radial for
two different subgroups. This gives a clean quasilinear circuit on
the double-coset space, including explicit Young vectors on both
sides. It also gives a sharp limitation on trying to compute just
this sign from a smaller covariant subset probe. In that model,
even allowing systematic errors and the optimal final measurement,
the best **signed correlation** at second-row cutoff $t$ is
$$
      \frac{\binom{2k}t}{\binom{2k}k}+O(k^{-c})
$$
uniformly in $t$, for some absolute $c>0$. At
$t=k-u\sqrt k+o(\sqrt k)$ this tends to $e^{-u^2}$.
Measuring the [truncated subset probe](blade-joint.md#preparing-the-truncated-starting-vector)
in the word basis attains this limit. Thus a fixed positive correlation
requires $t\ge k-O(\sqrt k)$. For signed correlation $(\log k)^{-A}$
with fixed $A>0$, the largest possible saving $k-t$ is
$(1+o(1))\sqrt{Ak\log\log k}$. Neither result settles the unrestricted
gate cost. In particular, the double-coset circuit acts on a small
promised subspace of the desired oracle.

## 1. Two spherical vectors and one rotation

Write $G=S_{2k}$, $E=\{1,3,\ldots,2k-1\}$, $K=S_E\times S_{E^c}$
and $H=S_2\wr S_k$ preserving the public pairs $(2a,2a+1)$.
Use $z=h^{-1}E$, $l(z)$ the number of full pairs, and
$f(h)=f(z)=(-1)^{l(z)}$. Let $\pi$ act on the $L=\binom{2k}k$
balanced words by permuting sites. In the positive
[binary word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
$W$, the slice is the multiplicity-free sum of
$$
 \lambda_r=(k+r,k-r),\qquad
 d_r=\binom{2k}{k-r}-\binom{2k}{k-r-1},\qquad 0\le r\le k.
$$
Empty rows are suppressed. Write $P_r$ for the slice projector.
All diagonal entries of $P_r$ are $d_r/L$ by transitivity. Thus
$u_r=WP_r|E\rangle/\sqrt{d_r/L}$ is a unit $K$-fixed vector.
It spans the fixed line by reciprocity.

The $H$-orbits in the slice consist of words with $l$ full pairs,
$l$ empty pairs and $k-2l$ split pairs. Denote their uniform unit
vectors by $w_l$ and their sizes by
$$
            N_l=2^{k-2l}\frac{k!}{l!^2(k-2l)!}.
$$
In particular $w_0=\phi^{\otimes k}$ with
$\phi=(|01\rangle+|10\rangle)/\sqrt2$.
Appending $\phi$ to a spin-$j$ path at weight zero gives only
the following two continuations, written as Young row numbers.
$$
  11:\quad +\sqrt{\frac{j+1}{2j+1}},\qquad
  22:\quad -\sqrt{\frac{j}{2j+1}}.                           \tag{1}
$$
For clarity, at intermediate weight $m$ the one-qubit coefficients
for row 1 and row 2 respectively, with denominator $\sqrt{2j+1}$,
are $(\sqrt{j+m+1},-\sqrt{j-m})$ on bit 0 and
$(\sqrt{j-m+1},\sqrt{j+m})$ on bit 1. These are the orthonormal
spin-addition pairs with the symmetric highest-weight continuation
positive and the new lower-spin highest-weight vector positive on
the appended 1. They give the positive Young gauge. Indeed exchanging
the last two bits on paths 12 and 21 has diagonal entries
$-1/(2j+1),1/(2j+1)$ and positive off-diagonal
$\sqrt{1-(2j+1)^{-2}}$ for starting spin $j$ when both paths exist.
The single-path row and column cases give $+1$ and $-1$, respectively.
The sorted input $0^k1^k$ has positive row-reading amplitude in each
block. Multiplying the one-bit coefficients at $m=0$ then
$m=\pm 1/2$ gives (1) with mixed paths cancelling.

The squared endpoint masses of $Ww_0$ are
$$
  p_{k,r}=\frac{(2r+1)k!}{(k-r)!!(k+r+1)!!}
  \quad(r\equiv k\pmod 2),                                \tag{2}
$$
and zero otherwise. This follows by substituting in the two-branch
recurrence from (1), starting at $p_{0,0}=1$. All paths to $r$
have sign $(-1)^{(k-r)/2}$. Denote the normalized **positive**
domino vector there by $v_r$. It is $H$-fixed because the projection
commutes with the subgroup. These lines exhaust the fixed space by
the count of $H$-orbits. The reverse probability for predecessor
$r-1$ at step $i$ and current spin $r$ is
$$
    \frac{p_{i-1,r-1}}{p_{i,r}}\frac{r}{2r-1}
       =\frac{r(i+r+1)}{i(2r+1)},                            \tag{3}
$$
understood as zero at $r=0$. The other predecessor is $r+1$.

Define $B_{rl}=\langle v_r|W|w_l\rangle$ using the allowed parity.
This real orthogonal matrix has the generating identity
$$
 \sum_l \sqrt{N_l}B_{rl}\left(\frac{x^2-1}{2}\right)^l
                     \left(\frac{x}{\sqrt2}\right)^{k-2l}
   =(-1)^{(k-r)/2}\sqrt{p_{k,r}}\,\mathcal P_r(x),             \tag{4}
$$
where $\mathcal P_r$ is the Legendre polynomial. Indeed rotate all
qubits by the real matrix with rows $(c,s),(-s,c)$ for
$c=\cos(\theta/2),s=\sin(\theta/2)$, $x=\cos\theta$.
Each pair has amplitudes
$(\sin\theta,x,x,-\sin\theta)/\sqrt2$. Project onto total
weight zero. In spin $r$ this multiplies the original vector
by the weight-zero diagonal entry of the rotation, namely
$\sum_a(-1)^a\binom ra^2 c^{2r-2a}s^{2a}=\mathcal P_r(x)$
by expanding the normalized weight-zero vector of the symmetric
power on $2r$ qubits. This proves (4).

For $x=1/\sqrt2$ the unnormalized balanced amplitudes are precisely
$2^{-k}f(z)$. With the project's real Young convention we obtain
$$
 F_{2k}\frac{1}{\sqrt{|G|}}\sum_h f(h)|h\rangle
  =\sum_{r\equiv k\ (2)} c_r |\lambda_r,u_r,v_r\rangle,
 \qquad
 c_r=\frac{2^k}{\sqrt L}(-1)^{(k-r)/2}\sqrt{p_{k,r}}\,
                 \mathcal P_r(1/\sqrt2).                    \tag{5}
$$
To check both the factor and the orientation, for any unit word
vector $w$ the function $\sqrt L\langle E|\pi(h)|w\rangle$
has uniform mean square one. Schur orthogonality gives Young
components $u_r\otimes (WP_rw)$ on normalizing by $\sqrt{|G|}$.
Taking $w=w_l$ gives exactly the double-coset transform $B$ with
the two carriers above.

## 2. Clean circuit and its scope

The compressed map $|l\rangle\mapsto\sum_r B_{rl}|r\rangle$
has cost $\widetilde O(k)$ including logarithms in inverse error.

* Expand $w_l$ by choosing the pair type at each step with probabilities
  equal to its remaining count divided by the number of remaining
  pairs. Give the split type an independent uniform orientation.
  The written bits determine the choices, the counters end at zero,
  and $l$ can be erased by counting full pairs.
* Apply $W$, then invert the controlled preparation of $v_r$ by (3).
  The predecessor is encoded by the written row pair and the spin
  update is reversible with this pair. The final backward spin is zero.
* To include both Young carriers, prepare $u_r$ using the
  [positive horizontal-strip construction](blade-joint.md#preparing-the-truncated-starting-vector)
  at fixed shape, then $W^\dagger$, the public site permutation from
  the sorted subset to $E$, and $W$. Shape is retained. Inverses
  remove either carrier on its promised line.

The samplers use $O(k)$ rational rotations on logarithmic-bit public
or coherently updated integers. Reversible arithmetic followed by
rotation synthesis to $O(\epsilon/k)$ angle error per step suffices
by telescoping. Counts determine exact zero and unit endpoints.
Any reversible extensions off the promise suffice. Allocate the same
total $O(\epsilon)$ error to the constant number of word transforms.

Consequently $B\operatorname{diag}((-1)^l)B^T$ is available on the
radial Young space, and (5) can be prepared by applying this to the
trivial block. The promised dimension is $\lfloor k/2\rfloor+1$.
The desired multiplication operator commutes with $K$ on the left
and $H$ on the right. This still leaves all their nontrivial
isotypic components. In fact the **average squared projection**
of a hidden Fourier column on the radial space is
$(\lfloor k/2\rfloor+1)/|G|$, by taking the trace. A circuit whose
only change from identity is on this space has negligible average
effect. A full signed observable needs a way to act on typical
columns, even under the [average-error relaxation](blade-correction.md).

## 3. One orbit probe and the sharp cutoff

Consider a pure unit probe $w_z'$ for every balanced word, with
$w_{gz}'=R(g)w_z'$ for a unitary representation $R$. It suffices
that a choice of overall phases gives this equality. This is one
action by $h^{-1}$ on a $K$-fixed initial vector. Multiplicities,
ancillas, and the final two-outcome measurement are unrestricted.
The measurement only receives the probe. Assume the occupied shapes
have second row at most $t$. For example a simultaneous action on
$t$ points with a $K$-fixed start satisfies this by branching.
An algorithm that reuses the hidden register or has no such
equivariant gauge need not satisfy this model.

Let $\beta_{k,t}$ be the largest uniform signed correlation
$\mathbb E[f(z)\,\mathrm{report}]$, so success is $(1+\beta_{k,t})/2$.
For $k\ge2$ and $0\le t<k$ one has
$$
 \beta_{k,t}\le
  \sqrt{\frac{k(1+1/[(2k-1)(2k-3)])}{(k-t)(k-t+1)}}.          \tag{6}
$$
More sharply, for an absolute $c>0$, uniformly in $0\le t\le k$,
$$
         q-O(1/k)\le\beta_{k,t}\le q+O(k^{-c}),\qquad
         q=\binom{2k}t/L.                                  \tag{7}
$$
Thus if $(k-t)/\sqrt k\to u\in[0,\infty]$, the limit is $e^{-u^2}$. For example,
to reach limiting error at most $10^{-5}$ the largest possible
constant $u$ is $\sqrt{-\log(1-2\cdot 10^{-5})}\simeq0.004472$.

**Reduction to a trace norm.** Set $T|z\rangle=w'_z$ and let $D$ be
the diagonal matrix of signs on the slice. The intertwining property
and multiplicity-free decomposition imply
$$
 \rho=T^\dagger T/L=\sum_{r\ge k-t}\alpha_r P_r/d_r,\qquad
 \alpha_r\ge0,\quad \sum_r\alpha_r=1.
$$
Conversely every such mixture is feasible by $T=\sqrt{L\rho}$.
All columns have norm one. For this probe the optimal correlation is
$$
 \|TDT^\dagger/L\|_1=\|SDS\|_1,\qquad S=\sqrt\rho,              \tag{8}
$$
by measuring the sign of the Hermitian difference and using the
polar decomposition. Here $\|\cdot\|_1$ is trace norm and
$\|\cdot\|_2$ below is Hilbert–Schmidt norm.

Let $A$ be the Johnson adjacency, exchanging an occupied and an
empty site. Define
$$
 X=(A+kI)/k,\qquad Y=DXD,\qquad x_r=r(r+1)/k,\qquad
 \tau_r(C)=\operatorname{Tr}(P_r C)/d_r .
$$
The transposition sum on words is $A+k(k-1)I$, so summing Young
contents gives $XP_r=x_r P_r$. Write
$P_r(z,z')=(d_r/L)\varphi_r(d)$ at distance $d=|z\setminus z'|$,
using permutation invariance. Counting steps toward and away from
a fixed word gives $\varphi_r(0)=1$ and
$$
 (k-d)^2\varphi_r(d+1)
  =(a_r-2d(k-d))\varphi_r(d)-d^2\varphi_r(d-1),
 \qquad a_r=r(r+1)-k .                                      \tag{9}
$$
In particular $\varphi_r(1)=a_r/k^2$. The
[transposition computation](blade-weak.md#4-high-two-row-support-even-for-weak-prediction)
gives mean sign product $-1/[(2k-1)(2k-3)]$ on adjacent words.
It follows that
$$
 \tau_r(Y)=1-\frac{a_r}{k(2k-1)(2k-3)}\le C_k,
 \qquad C_k=1+\frac{1}{(2k-1)(2k-3)} .                       \tag{10}
$$
Put $s=(k-t)(k-t+1)/k$ and $P=1_{X\ge s}$. Since $S=SP$,
Cauchy–Schwarz bounds (8) by
$\|PDS\|_2=\sqrt{\operatorname{Tr}\rho 1_{Y\ge s}}\le\sqrt{C_k/s}$
for $s>0$. This proves (6) and handles $u=\infty$.

## 4. Sign correlations and attainment

Let $C_f(d)$ be the average sign product on words at distance $d$.
Equivalently hold the words fixed and average the public pairing
over a uniform matching. The $2d$ changed sites and $2(k-d)$
unchanged sites are each balanced. For $2j$ crossing edges between
these groups, the sign exponent modulo two equals $j$ plus the sum
of starting bits on the crossing endpoints. Indeed the $d-j$
internal changed edges each contribute one plus both starting bits,
and the total changed occupancy is $d$. For a balanced group of size
$2a$ the sum of signs over choices of $2j$ endpoints is
$(-1)^j\binom aj$, by extracting a coefficient of $(1-x^2)^a$.
Pairing the endpoints gives
$$
 C_f(d)=\sum_{j=0}^{\min(d,k-d)}
 \frac{(-1)^j\binom dj\binom{k-d}j(2j)!
              (2d-2j-1)!!(2k-2d-2j-1)!!}{(2k-1)!!}.        \tag{11}
$$
Here $(-1)!!=1$. The endpoint values $C_f(0)=C_f(k)=1$ follow
from complement invariance. We need two bounds.
$$
 \max_{0<d<k}|C_f(d)|=O(1/k),\qquad
 |C_f(d)|\le 2\cdot 4^d d!/k^d\quad (d\le k/4).              \tag{12}
$$
For the first take $1\le d\le k/2$ by symmetry. The probability
of no crossings is at most $1/(2k-1)$, since the ratio at successive
$d$ is $(2d+1)/(2k-2d-1)$ up to the midpoint. Given
$1\le j<k-d$, the mean sign on the unchanged endpoints has
magnitude $\binom{k-d}j/\binom{2(k-d)}{2j}\le 1/(2(k-d)-1)$
by taking successive ratios. The changed endpoints are independent
given $j$. The remaining exception $j=k-d=d$ has probability
$k!/(2k-1)!!=O(\sqrt k\,2^{-k})$. For the second bound cancel
the large double factorials in (11). Each of the $d+j$ denominator
factors is at least $k$. Use $\binom{k-d}j\le k^j/j!$,
$(2j)!/j!\le4^j j!$ and $(2d-2j-1)!!\le2^{d-j}(d-j)!$,
then sum the geometric bound.

For attainment use $P|z\rangle/\sqrt q$ where
$q=\operatorname{Tr}(P)/L=\binom{2k}t/L$. This is the
[truncated probe](blade-joint.md#preparing-the-truncated-starting-vector)
with quasilinear work outside its hidden simultaneous subset action.
Measure the word and report its sign. Its correlation is
$\operatorname{Tr}(PDPD)/\operatorname{Tr}P$. The transition
probability $|P(z,z')|^2/q$ depends only on distance, and the
probability of distance zero is $q$. By (12) all other distances
together contribute at least $-O(1/k)$, proving the lower bound.

## 5. Three estimates for the upper bound

**Uniform high-spin tail.** For every $r$ and $0\le b\le k+1$,
$$
        \tau_r(1_{Y\ge b})\le 4\cdot 2^{-b/24}.               \tag{13}
$$
Let $b_{m,d}$ be the row sum of $X^m$ at distance $d$. Then
$\tau_r(Y^m)=\sum_d b_{m,d} C_f(d)\varphi_r(d)$ because
$Y^m=DX^mD$. By positivity of the projector $|\varphi_r(d)|\le1$.
The shell transition weights to $d-1,d,d+1$ are
$d^2/k,1+2d(k-d)/k,(k-d)^2/k$. For $1\le m\le k/4$ a shell
path ending at $d$ has weight at most $k^d(3m)^{m-d}$, by
pairing every downward step with an upward one. Apply (12),
$d!\le m^d$ and the at most $3^m$ paths to get
$\tau_r(Y^m)\le2(12m)^m$. Markov with $m=\lfloor b/24\rfloor$
proves (13), using the trivial bound when $m=0$.

**Conditional law at moderate spins.** Put $p_r'=d_r/L$.
For every $0\le G\le 1$ monotone on the spectrum,
$$
 \tau_r(G(Y))=\sum_j p_j' G(x_j)
                   +O\left(k^{-1/2}+\frac{1}{k\sqrt{p_r'}}\right). \tag{14}
$$
Indeed, if $G(X)$ has entries $g_d$ at distance $d$, then
$$
 \tau_r(G(Y))=\sum_d \binom kd^2\varphi_r(d)g_d C_f(d).
$$
The $d=0$ term gives the main term. The intermediate terms cost
$O(1/(k\sqrt{p_r'}))$ by (12) and Cauchy–Schwarz, since the
weighted squared sums of $\varphi_r$ and $g$ equal $1/p_r'$
and $\operatorname{Tr}(G(X)^2)/L\le1$, respectively.
The complement acts on spin $j$ at weight zero as $(-1)^{k-j}$.
For instance the bit flip is the rotation at $\theta=\pi$ in §1
times a diagonal sign giving $(-1)^k$ on the balanced space, and
$\mathcal P_j(-1)=(-1)^j$. Hence
$g_k=\sum_j(-1)^{k-j}p_j'G(x_j)=O(k^{-1/2})$.
To see the bound, $p_j'$ is unimodal by taking successive ratios,
and $\max_j p_j'=O(k^{-1/2})$ from
$$
 p_j'=\frac{2j+1}{k+j+1}
             \prod_{i=0}^{j-1}\frac{k-i}{k+i+1}
       \le \frac{2j+1}{k}\exp(-j^2/(2k)).
$$
Partial alternating sums are bounded by twice this maximum, so
summation by parts applies to any such $G$.

**A small commutator in normalized trace.** One has
$$
              \|[X,Y]\|_2^2/L=O(1/k).                        \tag{15}
$$
Expand the left side as twice the normalized trace of
$X^2Y^2-XYXY$. Each step of $X$ removes a selected site and then
inserts an empty site, possibly the just removed site, with
coefficient $1/k$. This includes the $k$ diagonal choices. A $Y$
step also multiplies by the sign ratio between the words before
and after. Average closed histories over a uniform starting word.

There are boundedly many equality patterns of the eight site
occurrences. Every site occurs an even number of times on a closed
history. At most four distinct sites occur. Histories on fewer
than four sites, or with any two distinct touched sites public
mates, have only $O(k^3)$ labelings, so cost $O(1/k)$ after the
$k^{-4}$ normalization. Otherwise each site occurs twice, with
its mate untouched. Condition on the starting bits at these sites,
which determine feasibility. The sign is $(-1)$ to the sum of the
starting mate bits at sites with odd $Y$ incidence. For a nonempty
such list the conditional expectation is $O(1/k)$ since a bounded
sample without replacement from the remaining nearly balanced
population differs from independent fair bits by $O(1/k)$ in
total variation. In all remaining histories $X$ and $Y$ touch
disjoint sets without mates across them. Grouping the steps by
type preserves feasibility, signs and the retained patterns in
both directions. Their contributions cancel, proving (15).

## 6. Optimality for arbitrary shape weights

Let $b=(\log k)/8$ with natural logarithm, $Q=1_{X\le b}$ and
$S_0=QS$. Irrespective of how much weight the probe puts on large
spins, (13) yields
$$
 \|SDS-S_0DS_0\|_1
      \le 2\|(I-Q)DS\|_2\le 4\cdot2^{-b/48}.                \tag{16}
$$
Indeed expand the difference using $(I-Q)S=S(I-Q)$ and use
Cauchy–Schwarz on each term. This already suffices if $s>b$.
If $k-t<k^{3/8}$ then $q=1-O(k^{-1/4})$ by the product for $q$,
so the trivial upper bound suffices. In the remaining case all
occupied spins of $S_0$ have
$$
 k^{3/8}\le r\le\sqrt{kb},\qquad p_r'\ge c_0 k^{-3/4}
$$
for an absolute $c_0>0$. This follows from the product in §5 by
taking logarithms, which gives $-r^2/k+O(r^3/k^2)$ for the log of
the product in this range. Thus
$\|S_0\|_{\rm op}\le c_0^{-1/2} k^{3/8}/\sqrt L$.

Take a nondecreasing ramp $0\le R\le1$ equal to zero up to
$s-\delta$ and one from $s$ on, linear in between, with
$\delta=k^{-1/32}$. Since $S_0=S_0R(X)$ we have
$$
 S_0DS_0=S_0R(X)R(Y)DS_0
        =S_0R(Y)R(X)DS_0+O_1(k^{-1/16}),
$$
where $O_1$ is measured in trace norm. Indeed
$\|[R(X),R(Y)]\|_2\le\delta^{-2}\|[X,Y]\|_2$ by applying
the scalar Lipschitz inequality entrywise first in the $X$ basis
and then in the $Y$ basis. Multiply this by $\|S_0\|_{\rm op}$
and $\|DS_0\|_2\le1$ and use (15). The trace norm of the reordered
product is at most
$$
 \|S_0R(Y)\|_2\|R(X)DS_0\|_2
   =\operatorname{Tr} S_0^2 R(Y)^2
   \le \sum_j p_j' R(x_j)^2+O(k^{-1/2})
   \le q+O(\delta+k^{-1/2}).
$$
The first inequality after the equality is (14), averaging over the
retained weights. The last one uses $p_j'\le x_{j+1}-x_j$
and the total mass of the interval $[s-\delta,s)$, whose right
endpoint is a spectral point. With (16) this proves (7), for
example with $c=(\log 2)/384$.

Finally $q=\prod_{i=0}^{k-t-1}(k-i)/(k+i+1)$ tends to $e^{-u^2}$
for finite $u$ by logarithmic expansion and to zero for infinite
$u$ by the exponential bound in §5. At
$k-t=O(\sqrt{k\log\log k})$ we have
$q=(1+o(1))\exp(-(k-t)^2/k)$, so the additive error in (7) is
negligible relative to any fixed inverse power of $\log k$.

## 7. Any rapidly changing response also needs a large second row

Here is a separate obstruction to the
[adjacent-variation reduction](vacuum-response.md#1-what-is-needed).
For an arbitrary Hermitian contraction $M$ on the probe define the
signed response $a(z)=\langle w'_z|M|w'_z\rangle$. Write $J=A/k^2$
for the Johnson random walk and $\langle\cdot,\cdot\rangle_\mu$ for
the uniform inner product on balanced words. For $t<k$ we claim
$$
 \langle a,(I-J)a\rangle_\mu
       =\tfrac12\mathbb E_{z\sim z'}|a(z)-a(z')|^2
       \le C\frac{k}{(k-t)^2},                              \tag{17}
$$
where the edge is uniform. If $a(z)=A_0(l(z))$ is radial and
$\sqrt{k}\le W_0=o(k)$ is integral, then for $t<k-4W_0$
$$
 \frac{\sum_{|l-k/4|\le W_0}|A_0(l+1)-A_0(l)|^2}{2W_0+1}
            \le C'\frac{k}{(k-4W_0-t)^2}.                  \tag{18}
$$
In particular inverse-polylogarithmic variation in the window of
that reduction still requires $t\ge k-\widetilde O(\sqrt k)$ in
this model. An arbitrary response can be averaged over $H$ by
averaging $M$ over the representation, giving the same bound on
its radial average. No hidden diagonality is inferred here.

**Spectral products.** For a function $f$ let $M_f$ denote diagonal
multiplication in the slice. For $\|f\|_\mu=1$ the quantities
$\tau_r(M_f^* P_i M_f)$ give a probability law on $i$. For any
set of outcomes the probability is an invariant quadratic form
in $f$, since the projectors commute with permutations. Hence
it is a mixture over the spins $j$ of $f$ with weights
$\|P_j f\|_\mu^2$, by multiplicity one. It suffices to study a
pure spin $j$. Write $\alpha=(x_r-1)/k$, $\gamma=(x_j-1)/k$
for the two eigenvalues of $J$. Under the output law the random
variable $U=(x_i-1)/k$ has
$$
 \mathbb E U=\alpha\gamma,\qquad
 \operatorname{Var} U=a_0+b_0\alpha\gamma+
 \frac{(\alpha^2-b_0\alpha-a_0)(\gamma^2-b_0\gamma-a_0)}{c_0}
                  -\alpha^2\gamma^2,                     \tag{19}
$$
where $a_0=1/k^2$, $b_0=2(k-1)/k^2$, $c_0=1-a_0-b_0$.
Indeed the two-step walk has shell probabilities $a_0,b_0,c_0$
at distances zero, one and two. A uniform shell walk at distance
$d$ has eigenvalue $\varphi_j(d)$ on spin $j$ by taking its
trace against $P_j$. Sandwiched by $M_f^*,M_f$ and traced under
$\tau_r$ it gives $\varphi_r(d)\varphi_j(d)$ by the entries
of $P_r$. Applying this to one and two steps gives (19).

As a polynomial in $\gamma$ the variance vanishes at $1$.
Its derivative on $[-1,1]$ is $O(a_0+b_0|\alpha|)$, by expanding
(19), using $c_0\ge1/4$ and $|\alpha|\le1$. Thus
$\operatorname{Var}(x_i)\le C(1+x_r)(1-\gamma)$.
For $x_r\ge2$ the gap $x_r-\mathbb E x_i=(x_r-1)(1-\gamma)$
gives by Chebyshev
$$
   (1-\gamma)\Pr[x_i\ge x_r]\le C/x_r.
$$
This also holds trivially at $\gamma=1$. By the mixture property,
for $f=(I-J)^{1/2}g$ with $\|g\|_\mu=1$,
$$
        \tau_r(M_f^*1_{X\ge x_r}M_f)\le C/x_r.              \tag{20}
$$

**Duality and the two triangles.** Take $g$ real. As in (8),
$\langle a,f\rangle_\mu=\operatorname{Tr}(S M_f S V)$ for a
Hermitian contraction $V$ obtained by the polar isometry from
$M$. In a common eigenbasis of $S,X$ with eigenvalues $s_i',x_i'$
split the trace into $x_j'\ge x_i'$ and $x_j'<x_i'$. In the
first half bound the sum in absolute value by Cauchy–Schwarz on
$s_i'|(M_f)_{ij}|$ and $s_j'|V_{ji}|$. The sum of squares of
the second factors is at most one. The sum for the first factors
is at most $C/s$ by (20), averaging with weights $\alpha_r$,
when $s=(k-t)(k-t+1)/k\ge 2$. The other half has the same
bound by transposing, since $M_f$ and $V$ are Hermitian.
Taking the supremum over $g$ yields
$\|(I-J)^{1/2}a\|_\mu\le 2\sqrt{C/s}$, proving (17).
For $s<2$ use the trivial bound on the Dirichlet form.

**Moving the window.** Freeze a balanced suffix of $4W_0$ public
pairs with exactly $d$ full pairs, for any $0\le d\le 2W_0$.
The remaining $k'=k-4W_0$ pairs form another covariant probe
with the same cutoff by ordinary branching. Its response is
$A_0(l+d)$. For a uniform word on the smaller slice the mass of
each $l$ within $\sqrt{k'}$ of $k'/4$ is
$\Omega(1/\sqrt{k'})$ by the formula for $N_l$ and Stirling's
bounds. From such an $l$ the probability of increasing the count
is $(k'-2l)(k'-2l-1)/k'^2=\Omega(1)$, by exchanging the selected
and empty sites of two different split pairs. Hence (17) bounds
the sum of squared differences on each shifted interval by
$O(\sqrt{k'}\, k'/(k'-t)^2)$. Choose $O(W_0/\sqrt{k'})$
shifts including both endpoints to cover the entire interval
of (18), then divide by its length. This proves the claim.

## 8. Independent finite-size checks

The [exact recurrence](../../../experiments/vacuum_radial.py) uses (9) and
(11) to evaluate conditional moments without a dense slice. At
$k=100000$, $r=316$, the first six moments differ from $m!$ by
less than $3.4\cdot10^{-5}$ in relative error. The
[tests](../../../tests/test_vacuum_radial.py) also check (4), the two Young
carriers in (5) against the full permutation QFT, the matching
count, conditional moments, the product formula (19) and finite-probe bounds using small
dense matrices. The proof of (7) uses the commutator estimate and
the trace-norm argument in addition to the conditional law.
