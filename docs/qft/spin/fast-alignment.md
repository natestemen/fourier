# Faster square copy alignment by prescribing the intermediate frames

Take a square $R=(p^p)$ with $p$ even and $m=p^2$. Assume the
unitary mixed basis change $B_R$ of [gauge recovery](swap-gauge.md)
and its inverse at cost $C_{B_R}$, in any copy gauge. The **full
physical Clifford swap**, including the insertion use, costs
$$
  \boxed{\displaystyle
  \widetilde O\!\left(p^{2/3}(C_{B_R}+m)\right).}
$$
The same [traced suffix selectors](corner-blades.md) as before
suffice. The improvement from $p^{5/6}$ to $p^{2/3}$ is entirely
in how we combine them. We give a matching query exponent for
a restricted interface in §5.

This is conditional. Even with a quasilinear $B_R$ the displayed
bound is $\widetilde O(m^{4/3})$ for the swap. It gives neither a
fast $B_R$ nor a full QFT bound.

## 1. Which real rotations are available

Use the [square corner frame](square-frame.md) $B$ with rows
$b_i^T$, $0\le i<p$, and Gram $G=BB^T$. Its hidden Clifford axes
are $\Xi(v)$ in the unknown copy convention. Set
$$
 g=\min(p,\lceil 4p^{1/3}\rceil),\qquad
 J_j=\{i:i\equiv j\pmod g\},\qquad
 Q_j=(B_{J_j}B_{J_j}^T)^{-1/2}B_{J_j} .
$$
Write $H_j$ for the row space of $Q_j$. The
[orthogonal selector](corner-blades.md#3-a-coherent-orthogonal-selector-on-a-sparse-group)
implements any ordered product of the $\Xi$ axes on these rows
with $O(1)$ basis changes and $\widetilde O(m)$ other gates. If
$g=p$, every group is a singleton.

Use $p$ public scratch axes $C$, in the same Clifford system as
the public target $W$ and additional temporary axes $D$, all
commuting with $\Xi$. As in the
[band construction](corner-swap.md#4-from-overlapping-groups-to-an-exact-transfer),
work on the real span of
$$
 \widehat\Xi(v)=\mathrm i\Xi(v)\Pi_\Xi,\qquad
 \widehat C_i=\Pi_\Xi C_i
$$
and similarly for $W,D$. These hatted axes anticommute across
the different families. Every even product of public hatted axes
is the literal public product.

One group call will mean **any** proper orthogonal transformation
on $H_j\oplus C$, fixing every orthogonal direction. To implement
it, move the $Q_j$ rows to temporary $D$ axes by simultaneous quarter
turns. For row $q$ paired with axis $D_l$, the turn is
$\exp(\mathrm i\pi\Xi(q)D_l/4)$, since
$\mathrm i\Xi(q)D_l=\widehat\Xi(q)\widehat D_l$. The pairs
commute, so compute their signs by a Walsh sandwich with the
group selector, phase them and uncompute. Conjugate a public
rotation on the corresponding signed $D$ axes and $C$ by this
transfer, undoing the transfer afterwards. Extra $D$ axes can be
left idle for even padding. The public rotation takes $O(p^2)$
adjacent plane rotations in $D,C$ order. Hence one group call
still costs $O(1)$ basis changes and $\widetilde O(m)$ other
gates. No application of $\Pi_\Xi$ is needed.

## 2. Bound every partial sum of the global dual expansion

The ordering of the groups matters. Visit the residues in order
$0,1,\ldots,g-1$. Write $E_k$ for the diagonal mask of the first
$k$ groups and set
$$
  M_k=B^T E_k B^{-T},\qquad M_0=0,\qquad M_g=I .
$$
For $v=\sum_i t_i b_i$, the vector $M_k v$ keeps precisely the
selected terms with their original coefficients $t=B^{-T}v$.
These partial sums need not be contractions. We claim
$$
  L=\max_{0\le k\le g}\|M_k\|_2
      =O\!\left(\sqrt{\lceil p/g\rceil}\log(2p)\right).        \tag{1}
$$

Indeed, $G_{ij}=-w_{ij}$ for $i\ne j$ with $w_{ij}=O(|i-j|^{-2})$.
The [pointwise coefficient estimate](corner-swap.md#2-band-probabilities-and-the-cost-of-dual-directions)
gives $\max_i |t_i|^2=O(\log(2p))\|v\|^2$. For a mask $A$,
with $v_A=\sum_{i\in A}t_i b_i$,
$$
  \|v_A\|^2 \le \|v_A\|^2+\|v_{A^c}\|^2
   \le \|v\|^2+2\max_i|t_i|^2\sum_{i\in A,j\notin A}w_{ij}.
$$
At distance $d$ at most $d$ unordered pairs cross a given cut,
so the weight across one cut is $O(\log(2p))$. Every prefix
of the residue order consists of a prefix of each successive
length-$g$ interval, hence has at most $2\lceil p/g\rceil$ cuts.
Counting a pair at every cut it crosses only increases the bound.
This proves (1).

## 3. Make each prefix the hidden part of an orthonormal frame

Use **column** vectors in hidden and public $C$ order. Choose a
positive integer $t=O(L)$ such that
$$
 \theta=\pi/(4t+2),\qquad a=\sin\theta\le 1/(2L) .
$$
For example take $t=\lceil\pi/(4\arcsin(1/(2L)))-1/2\rceil$.
A certified upper bound on $L$ within a constant factor works
as well. Prescribe the image of the initial public frame after
$k$ steps to be
$$
  X_k=\begin{pmatrix} R_k\\ S_k\end{pmatrix},\qquad
  R_k=a M_k,\qquad S_k=(I-R_k^T R_k)^{1/2}.                 \tag{2}
$$
Thus $X_k^T X_k=I$ and $S_k\succeq (\sqrt 3/2)I$. The final
hidden component is exactly $aI$.

The change $R_{j+1}-R_j$ has range in $H_j$. Consequently the
two frames $X_j,X_{j+1}$ agree outside $H_j\oplus C$. Their
restrictions to this active subspace,
$$
 F=\begin{pmatrix}Q_j R_j\\ S_j\end{pmatrix},\qquad
 F'=\begin{pmatrix}Q_j R_{j+1}\\ S_{j+1}\end{pmatrix},
$$
have a common Gram $N=F^T F=F'^T F'\succeq 3I/4$.

Here is an explicit well-conditioned proper rotation taking $F$
to $F'$. Write $F N^{-1/2}=\binom{T}{U}$ and
$P=U(I-T^T T)^{-1/2}$. Since $U^T U=I-T^T T$ and $U$ is a
product of two positive definite matrices, $P$ is proper
orthogonal. Set
$$
  Z(F)=\begin{pmatrix} I&0\\0&P\end{pmatrix}
       \begin{pmatrix}
       (I-TT^T)^{1/2}&T\\
       -T^T&(I-T^T T)^{1/2}
       \end{pmatrix}.
$$
The second factor is orthogonal by singular value decomposition,
and proper by continuously scaling $T$ to zero. Its two square
roots are bounded away from singularity since
$\|T\|\le 1/\sqrt3$. The last $p$ columns of $Z(F)$ are
$F N^{-1/2}$. Thus $Z(F') Z(F)^T$ maps $F$ to $F'$, exactly
the required group call. Extending by identity completes one
step of (2) without saving the previous public frame. All steps
reuse the same $p$ public directions.

## 4. Exact transfer, cost and precision

Let $V$ denote the implemented sweep, $X=X_g$ and
$C_0=\binom{0}{I}$ the initial frame. A sign flip of all $C$ axes
acts by $D_0=I-2C_0 C_0^T$ and is public since $p$ is even.
Conjugating by $V$ gives $D_X=I-2XX^T$. In each matched hidden
and public plane $D_X D_0$ sends $(\sin z,\cos z)^T$ to
$(\sin(z+2\theta),\cos(z+2\theta))^T$. Therefore
$$
       J=(D_X D_0)^t V,\qquad J C_0=\binom{I}{0} .
$$
This equality is on the real axes. The lift fixes every hatted
$W$ axis. Conjugating the public pairs $-\mathrm i C_i W(e_i)$
by that lift consequently gives $\Xi(e_i) W(e_i)$ in matching
Cartesian coordinates. Exchanging these pairs of axes also
exchanges the two moment bases by linearity. Apply the
[Clifford swap sign](spin-phase.md#exact-clifford-swap)
on the public pairs inside this conjugation. The result is
the exact copy swap of [gauge recovery](swap-gauge.md#2-a-small-swap-handles-the-gauge)
with the scratch restored even on entangled input. A common
phase of the lift cancels. Conjugating the exposed spin swap as
in that reduction now implements the desired physical swap on
every sector.

There are $(2t+1)g=O(\sqrt{pg}\log(2p))$ group calls per transfer.
Each costs $O(1)$ basis changes and $\widetilde O(p^2)$ other
gates. The rotations and inverses use public parameters and
no random access assumption. Only $O(p)$ extra axes beyond the
group selector are needed.

For precision, the [frame bound](square-frame.md#1-a-positive-diagonal-scaling)
gives $\|B^{-1}\|_2\le\sqrt{4p-2}$. All square roots and solves
in (2) and the active completion have constant conditioning.
The partial sums, their norms and a safe power-of-two upper
bound on $L$ can be computed classically to the required accuracy
in polynomial time. For example bound the largest singular
value by its approximation plus a certified additive $1/4$
error, using $L\ge1$. Round the resulting upper bound up by a
constant factor before choosing $t$. For the public Givens
eliminations one can use backward-stable QR, or compute to extra
polynomially many bits classically, skipping tiny pivots with
their norm charged as error. A small real rotation error $\delta$
costs $O(p\delta)$ in its spin lift up to common sign, by resolving
the relative rotation into $O(p)$ planes. The same compiled lift
is inverted in each conjugation. Use inverse-polynomial shares
of the target error for selectors, basis changes, rotations and
their inverses and telescope over the ideal intermediate states.
The tildes hide powers of $\log(2p/\epsilon)$.

## 5. A matching query exponent for localized corner access

The following restriction matters. Allow arbitrary public work,
the uniform copy axis $\Xi(u_1)$ and the total copy parity for
free. In one query allow an arbitrary unitary in the algebra of
these free operations and $\Xi(b_i)$ for $i\in J$ with
$$
  \rho_J=\prod_{i<j\in J}(1-A_{ij})\ge c>0,
  \qquad A_{ij}=\frac{w_{ij}}{1+w_{ij}} .
$$
Here $c$ is any fixed constant. The choice of $J$ may be
coherently controlled on a public label that is unchanged in the
query. The sparse group calls fit this model for some absolute
$c$. Even for constant clean error below $1/2$, the copy swap
requires $\Omega(p^{2/3})$ such queries.

Both bounds below treat the copy as a black box. Free work is
on the other registers, with only the listed exceptions. A
converter exposing known copy coordinates may allow arbitrary
operations on them and bypass both bounds.

**A nearly invariant observable.** For $p\ge4$ take
$K=\mathrm i\Xi(u_2)\Xi(u_3)$ in the moment basis of
[the odd-degree calculation](swap-degrees.md#2-corner-orthogonal-polynomials-and-alternating-cycles).
This commutes with the free operations. Uniformly in $i$,
$$
  |b_i\cdot u_l|=O(1/p),\qquad l=1,2,3 .                     \tag{3}
$$
Indeed $f_1=1/p$. The first two steps of the three-term recurrence
there for $f_l/\sqrt{2l-1}$ have diagonal entries and corner
arguments $O(p^2)$ and divisors $(p^2-r^2)/2$ for $r=1,2$.
This proves (3) with absolute constants.

Write $s=-\log\rho_J$ and $r=|J|$. Since
$w_{ij}\ge 1/(4(i-j)^2-1)$, we have
$A_{ij}\ge 1/(4(i-j)^2)$. Summing along the $r-1$ successive
gaps of $J$ and applying convexity gives
$s\ge(r-1)^3/(4p^2)$ for $r\ge2$. Also a run of $d$ consecutive
selected indices costs at least $(d-1)/4$ in $s$. Thus every
selected $i$ has some missing index to its right within
$1+4s$ steps, allowing indices beyond $p-1$. In the
[positive scaling](square-frame.md#1-a-positive-diagonal-scaling)
the infinite off-diagonal row sum is at most one, and the
scaling $h_i$ increases. The missing index removes scaled weight
at least $1/(4(1+4s)^2)$. By Gershgorin,
$$
  \lambda_{\min}(G_{JJ})\ge \frac1{4(1+4s)^2}.
$$

Let $P_J$ project onto $\operatorname{span}\{b_i:i\in J\}$.
For $l=1,2,3$,
$$
  \|P_J u_l\|\le \frac{\|B_J u_l\|}{\sqrt{\lambda_{\min}(G_{JJ})}}
     =O((1+s)^{7/6}p^{-2/3}) .
$$
For empty $J$ the projections vanish. After adding $u_1$ to
this span the same order holds for $l=2,3$. Indeed the new
direction is proportional to $(I-P_J)u_1$, and its unnormalized
overlap is at most $\|P_J u_l\|$. If $\|P_J u_1\|>1/2$ use
the trivial bound one instead.

Remove these enlarged projections from $u_2,u_3$ in $K$.
The new product commutes with the entire query algebra since
each remaining direction is orthogonal to every allowed axis
and the product is even. Its distance from $K$ is
$O((1+s)^{7/6}p^{-2/3})$ by the Clifford norm identity.
Consequently a query with $\rho_J\ge c$ has commutator norm
$O_c(p^{-2/3})$ with $K$, also for a coherent direct sum.

The desired swap takes $K$ to its public counterpart, at
operator distance two from $K$ by independent signs. Clean error
$\epsilon$ reduces this difference by at most $2\epsilon$ on
initialized work. Telescoping the commutator over the circuit
proves the lower bound.

**Dense traced blocks.** The same lower bound survives allowing
all $J$ for the [traced wedge](corner-blades.md#2-a-traced-suffix-is-exactly-a-wedge)
in its canonical unitary dilation. Explicitly its block is
$\alpha U$ with $U$ a unitary in the corner algebra and
$\alpha=\rho_J\sqrt{\det G_{JJ}}\le e^{-s}$ by Hadamard's
inequality. For the query
$$
  \begin{pmatrix}
    \alpha U&\sqrt{1-\alpha^2}I\\
    \sqrt{1-\alpha^2}I&-\alpha U^\dagger
  \end{pmatrix}
$$
the commutator bound gains the factor $\alpha$, and
$e^{-s}(1+s)^{7/6}$ is bounded. This argument does **not** cover
coherent access to the actual off-diagonal tableau and spin
outputs of an uncompressed suffix, general calls to $B_R$, or
a different implementation of the physical swap.

## 6. An obstruction even with uncompressed short products

Here is a separate bound for an interface retaining the *entire*
output of a spin operation. Write
$d_i=B_R(I\otimes\gamma_i)B_R^\dagger$. Allow arbitrary public
work, operations in the shifted action algebra, $\Xi(u_1)$ and
copy parity for free. In a query choose at most $r$ labels
$S\subseteq[m]$ and use **any** unitary in the algebra generated
by $d_i$ for $i\in S$ and public work. The label set may be
chosen coherently by an unchanged public control. Between queries
one may rearrange the carrier or use the output on other paths
without projecting it. The two copy directions in $K$ are still
hidden. In particular the free operations exclude arbitrary
unitaries on the copy qubits in an exposed physical encoding.

For any such query $U$,
$$
  \|[K,U]\|=O\!\left(\sqrt r/p+r/p^{3/2}\right).             \tag{4}
$$
Consequently implementing the copy swap with $r\le p$ costs
$\Omega(\sqrt p)$ queries even at constant clean error below
$1/2$. This covers coherent use of all the outcomes of a product
on a suffix of distinct original corners. At the shorter length
$r=O(p^{2/3})$ used by the sparse selectors, (4) gives
$\Omega(p^{2/3})$ queries. It leaves longer products, other uses
of $B_R$ and structured gauges open.

**Two-label estimates.** Fix $l=2$ or $3$, $X=\Xi(u_l)$ and
$B_i^{(l)}=\{d_i,X\}/2$, abbreviated $B_i$ in this section.
The terminal $B_m$ is the scalar $f_l(a_x)$ on each block with
last corner $x$. Permutation covariance gives the other $B_i$.
By (3) and the same recurrence,
$$
 \|B_i\|=O(1/p),\qquad
 |f_l(a_x)-f_l(a_y)|=O(|x-y|/p^2)
$$
where $x,y$ index the corners of contents $2x,2y$ and
$a_x=x(2x+1)$. In fact $p f_l(a_x)$ is a polynomial of degree at
most two in $a_x/p^2$ with bounded coefficients and the scaled
arguments differ by $O(|x-y|/p)$.

For $i\ne j$ transport $i,j$ to $m,m-1$. On the two orders of a
legal pair of terminal cells, $B_{m-1}=T_{m-1} B_m T_{m-1}$.
The diagonal blocks are scalar and the off-diagonal norm is
$$
 |f_l(a_x)-f_l(a_y)|\sqrt{A_{xy}(1-A_{xy})}=O(1/p^2)
$$
by the [two-order rule](corner-blades.md#2-a-traced-suffix-is-exactly-a-wedge)
and $A_{xy}=O(|x-y|^{-2})$. For a single order $B_{m-1}$ is
scalar there. Since both $d_m$ and $B_m$ preserve the terminal
blocks, we obtain
$$
  \|[d_i,B_j]\|=O(p^{-2}),\qquad \|[B_i,B_j]\|=O(p^{-3}).
$$

**Counting intersections.** The operator
$Y=\sum_{i\in S} d_i B_i$ is Hermitian as each $B_i$ commutes
with $d_i$. For distinct labels
$$
 \{d_i B_i,d_j B_j\}
   = d_i d_j [B_i,B_j]+d_i[B_i,d_j]B_j+d_j[B_j,d_i]B_i .
$$
Thus $\|Y\|^2=\|Y^2\|=O(r/p^2+r^2/p^3)$.

By [pure degree](swap-degrees.md#1-spectator-monomials-have-a-single-hidden-degree)
$X$ expands in $d$-blades of the single odd degree $h=2l-1$
with coefficients commuting with all $d_i$. On a blade $d_I$
the map $X\mapsto d_i B_i=(X+d_i X d_i)/2$ keeps just the terms
containing $i$. Thus $Y$ weights a term of intersection size
$k=|I\cap S|$ by $k$.

Let $X_0$ keep only terms with $k=0$. Then
$\|X-X_0\|=O(\|Y\|)$ with an absolute constant. To see this,
average over independent sign reversals of the axes in $S$ with
mean sign $z\in[0,1]$. This is a contraction in operator norm
since each sign reversal is conjugation by the product of the
other $m-1$ axes. It multiplies each term of $Y$ by $z^k$.
Integrating over $0<z<1$ with weight $1/z$ recovers $X-X_0$.
To bound the norm without a singular integral, use exact
interpolation at $h$ distinct fixed positive nodes on the
polynomial obtained after division by $z$. Its degree is at
most $h-1\le4$, so the sum of absolute quadrature weights
including $1/z$ is an absolute constant.

Each $X_0$ anticommutes with every $d_i$ for $i\in S$.
Replacing both factors in $K$ by the corresponding $X_0$ gives
an operator commuting with the whole query algebra. The norm of
each $X_0$ is at most one by the sign average at zero. The
distance to $K$ is therefore $O(\sqrt r/p+r/p^{3/2})$ by the
bound on $Y$. This proves (4), also in a coherent direct sum.
The same commutator telescoping as in §5 finishes the argument.

The [reference](../../../experiments/fast_alignment.py) and
[tests](../../../tests/test_fast_alignment.py) check the
prefix frames, proper local rotations, final amplification and
low-mode projections. A side-four spin lift checks the complete
copy exchange in a random gauge with the scratch restored. The
tests also check the two-order commutators and the recovery of
intersecting blades at degrees three and five.
