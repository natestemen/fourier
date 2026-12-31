# A quasilinear character transform and a reduction to two involutions

The central part of the problem admits a separate circuit. Let
$z_\mu=\prod_j j^{m_j}m_j!$ for $\mu=(1^{m_1}2^{m_2}\cdots)$.

**Character transform.** On the whole weight-$n$ subspace the map
$$
  |m_1,\ldots,m_n\rangle
    \longmapsto \sum_{\lambda\vdash n}
               \frac{\chi^\lambda(\mu)}{\sqrt{z_\mu}}|\lambda\rangle
                                                               \tag{1}
$$
has a clean circuit of size $n\,\mathrm{polylog}(n/\epsilon)$ to
operator error $\epsilon$, for $0<\epsilon<1/2$. The same bound holds
for its inverse. The argument below uses the
[quantum Hermite transform, Theorem 19](https://arxiv.org/pdf/2510.04929#page=21)
and the current representation of the
[Murnaghan–Nakayama rule, Eq. 1.6](https://arxiv.org/pdf/2610.05752#page=5).
The three shears, finite reflected shifts and joint tail estimate
are the proposed circuit argument.

**Full transform.** Equation (1) suffices on class functions. For
arbitrary inputs, §6 replaces both hypotheses of the
[word reduction](color-quasilinear.md) by two specific involutions.
One exchanges just the left indices in the *permutation basis* on
equal irreps. The other acts by one fixed matching on a *single*
public tableau shape. Both gate costs are open. If the word reset
is available, only the second is needed. Thus the tableau-to-word
embedding can also be dropped independently.

## 1. The continuous circuit

Use fermionic modes $c_r$ at integer sites, sea $\Omega$ filled for
$r\le0$, and the charge-zero sector. Take the occupation pattern
$\{\lambda_i+1-i:i\ge1\}$ as the basis ket of $\lambda$. Write
$$
 a_j^\dagger=j^{-1/2}\sum_{r\in\mathbb Z} c_{r+j}^\dagger c_r,
 \qquad a_j=(a_j^\dagger)^\dagger,\qquad j\ge1 .
$$
Each sum is finite on each occupation basis vector. These are canonical
bosons. For example, commuting the bilinears in a large interval cancels
all interior terms. At unequal shifts, the remaining off-diagonal terms
annihilate the filled and empty ends. At equal shifts the difference of
the end counts gives $[a_j,a_j^\dagger]=j/j=1$. Also $a_j\Omega=0$.
The occupation products $\prod_j(a_j^\dagger)^{m_j}/\sqrt{m_j!}$
on $\Omega$ give an orthonormal basis by the commutators and dimension
counting at each total weight. Each hop of length $j$ adds a rim hook
with sign equal to the parity of the number of particles crossed.
Consequently these products have exactly the coordinates (1).

Call this system $A$ and introduce ordinary number registers $B$
for the first $n$ oscillator modes. Write
$X=(a^\dagger+a)/\sqrt2$, $P=i(a^\dagger-a)/\sqrt2$ in either
system. Start with $A$ in $\Omega$ and the input in $B$. Apply, in
time order,
$$
 U=e^{-i\sum_{j\le n} X_{Bj} P_{Aj}},\qquad
 V=e^{ i\sum_{j\le n} P_{Bj} X_{Aj}},\qquad U .                    \tag{2}
$$
In joint position coordinates the three operations add $B$ to $A$,
subtract the new $A$ from $B$, then add the new $B$ to $A$. They
send $(x_A,x_B)$ to $(x_B,-x_A)$ with unit Jacobian and no phase.
Thus $B$ exits in the even vacuum, and $A$ contains (1). This argument
covers arbitrary amplitudes and references. Intermediate states can
have total weight much larger than $n$.

## 2. Reflecting the ends of a finite chain

Choose a power of two $M$ of order $n\log(2n/\epsilon)$ with a
sufficiently large constant, $M\ge8n$. Use sites $1\le b<M$ with
$r=b-M/2$. Let $S_{bk}=\sqrt{2/M}\sin(\pi bk/M)$. The matrices
$$
 T_j=S\,\mathrm{diag}_k(2\cos(\pi jk/M))S^\mathsf T
$$
have entries
$$
 (T_j)_{bc}=[|b-c|=j]-[b+c=j]-[b+c=2M-j].                        \tag{3}
$$
This follows by odd extension to the $2M$-cycle with zero at $0,M$.
For $d\Gamma(T)=\sum_{b,c}T_{bc}c_{b-M/2}^\dagger c_{c-M/2}$ use
$$
 \widetilde X_{Aj}=\frac{d\Gamma(T_j)+[2\mid j]I}{\sqrt{2j}} .
                                                                    \tag{4}
$$
The reflected diagonal at $b=j/2$ acts by minus one on a filled
left end. The scalar in (4) cancels it. The right diagonal acts by
zero on the empty end. Omitting this correction introduces a spurious
displacement of the control oscillator.

For $P_{Aj}$ group the $j$ by $j=2^u l$ with $l$ odd. Use
$D_u|b\rangle=e^{i\pi b/2^{u+1}}|b\rangle$ on the one-particle
space, conjugating (4) by its fermionic lift and multiplying by
$(-1)^{(l-1)/2}$. The upper hop $c_{r+j}^\dagger c_r$ thereby
acquires $i$ and the reverse hop $-i$. Each of the $O(\log n)$
groups has a single common diagonalizing basis. Apply the groups
serially. The **ideal** groups commute, which will suffice to bound
the error of this ordering for the finite circuit.

In a group the $B$ quadratures are positions or momenta. In their
diagonal basis with values $x_j$, the phase is a signed sum over
$j$ of
$$
 \frac{x_j}{\sqrt{2j}}
       \left([2\mid j]+\sum_{k=1}^{M-1}2\cos(\pi jk/M)\,n_k\right),   \tag{5}
$$
where $n_k$ are the fermionic occupations in the sine basis.
All coefficients of the $n_k$ are obtained at once by an ordinary
length-$2M$ real Fourier calculation with reversible arithmetic.
Alternatively transform the occupation string once and dot with
the controls. The fermionic sine transform uses the same odd
extension on one-particle modes, a radix-two Fourier network and
the inverse odd encoding, correcting the common factor of $i$ or
$-i$ on each mode. The complementary modes start and finish empty.
Lift every butterfly to its number-preserving two-mode gate, including
the determinant on double occupancy. A public permutation of modes
can be done by an ordinary wire permutation and the inversion parity
on occupied wires, evaluated by merge counting. Thus even a whole
routing permutation at each Fourier layer costs
$\widetilde O(M)$ gates. Equivalently use adjacent fermionic
butterflies after such permutations. This implements a group's
diagonalization, phase and inverse in $\widetilde O(M)$ gates,
provided the controls have polylogarithmic bit length.

## 3. The uniform bound on the occupied region

We prove that the finite ends cause exponentially small error in
$M/n$. A total energy cutoff on the *intermediate* state would give
a much larger chain. Work throughout with the ideal states in (2),
including any partial shear with coefficients in $[0,1]$ on
individual modes. The initial weighted excitation number
$$
            E=\sum_{j=1}^n j(N_{Aj}+N_{Bj})
$$
equals $n$. In the Heisenberg picture every current quadrature at
mode $j$ is a linear combination of the four initial quadratures at
that same $j$ with absolutely bounded coefficients. This holds even
midway through a group, since the ideal operations for disjoint
sets of $j$ commute.

**Moment estimate.** Let $x_j$ be the commuting $B$ quadratures
controlling the current shear. For real $|v_j|\le C\sqrt j/n$
and $Y=\sum_j v_j x_j$, on any ideal state $\Psi$ at a shear
boundary or along a shear,
$$
       \|Y^k\Psi\|\le C_1^k\sqrt{k!},\qquad
       \|e^{\pm Y}\Psi\|\le C_2 .                                \tag{6}
$$
Pull the linear form back to the initial state. Its annihilator
coefficients $w$ have $\sum |w_j|^2/j=O(1/n)$ and
$\sum |w_j|^2=O(1)$, with both systems included. On $E\le h$,
Cauchy–Schwarz bounds the annihilation norm by $O(\sqrt{h/n})$.
The creation norm squared differs by $\sum |w_j|^2$. Each application
raises the maximum energy by at most $n$. Multiplying these bounds
gives (6), with the second estimate following by summing the series.
In particular rescaling $C$ by any fixed factor is harmless.

**Single-particle propagation.** At fixed control $x$, a partial
ideal shear is a fermionic evolution with one-particle symbol
$$
  f_x(t)=\sum_{j\le n}\sqrt{2/j}\,\eta_j x_j
             \,\mathrm{trig}(jt),\qquad |\eta_j|\le1,
$$
where the trigonometric function is cosine or sine, with sign
absorbed in $\eta_j$. The conjugated annihilators are a convolution
by the Fourier coefficients $K_q(x)$ of $e^{\pm i f_x(t)}$.
One justification on the infinite sea is to commute the current
with $c_r$ on finite excitation vectors, obtaining the bounded
one-particle shift on the mode index. For fixed $x$ these vectors
are analytic for the linear combination of currents on each charge
sector by the same creation and annihilation estimate, using the
translated sea as vacuum in each sector. The commutator series for
the fields therefore gives the stated convolution, extended by the
canonical anticommutation bound $\|c(v)\|\le\|v\|_2$. The same
argument applies to the creators.

Translate the Fourier contour by $\pm i/n$ in the decaying direction.
The imaginary part of $f_x$ there is a real linear form with
coefficients bounded by $\sqrt{2/j}\sinh(j/n)=O(\sqrt j/n)$.
For $\Phi$ the state at the **start** of this whole shear, (6)
and the integral triangle inequality give
$$
              \|K_q(x)\Phi\|\le C_2 e^{-|q|/n}.                   \tag{7}
$$
This is a joint state norm in the control representation. It requires
no pointwise cutoff on $x$ and no independence of the oscillators.

**Propagation of defects.** At $r>0$ use $d_r=c_r$ to detect
particles and at $r\le0$ use $d_r=c_r^\dagger$ to detect holes.
At the start there are no defects. For an output site $|r|\ge2$
split the convolution at $|q|\ge |r|/2$. The large shifts cost at
most $O(n)e^{-|r|/(2n)}$ in norm by (7), since fields commute
with the control. For smaller shifts the source site is on the
same side of zero. Bound the contribution by the sum of
$\|d_{r-q}\Phi\|$ there, using $|K_q(x)|\le1$ on real controls.
Inducting over the three shears gives at **every** ideal time
$$
              \|d_r\Psi\|\le \mathrm{poly}(n)e^{-c |r|/n}          \tag{8}
$$
for an absolute $c>0$. In this induction a geometric tail at the
previous step costs $O(n)$ times the exponential at half the
distance, and small $r$ are absorbed in the constant. The whole
partial shear, including all earlier groups within it, is one
convolution. There are only three inductions even though the
finite circuit has logarithmically many groups.

## 4. Error from the finite generators and number registers

Extend the finite fermionic operator to the infinite space by acting
only on the indicated interval. For a current in the difference
between the ideal and finite generators, every omitted off-diagonal
hop has both ends on the same side, at distance at least $M/2-n$
from the origin. This also holds for the extra reflected terms in
(3). Each hop needs a particle on the positive side or a hole on
the filled side. For a diagonal reflection use (4) to obtain a
defect projector. The phase conjugation for $P$ leaves that
cancellation intact. With a control $x_j$ the corresponding norm
is bounded by
$$
       \|x_j d_r\Psi\|\le\|x_j^2\Psi\|^{1/2}\|d_r\Psi\|^{1/2}.
$$
Indeed the defect projector commutes with the quadrature. The first
factor is polynomial by the initial energy bound and the linear
Heisenberg formulas. Summing (8) over all omitted sites and shifts
therefore gives an error in generator action of at most
$\mathrm{poly}(n)e^{-c' M/n}$. This argument sums a convergent
tail even outside the interval. The current sum agrees with its
oscillator action on these states by testing against finite occupation
bras, for which the adjoint sum is finite.

Here is a finite implementation of the $B$ part with a separate
generator estimate. Let $Q$ denote $X_{Bj}$ or $P_{Bj}$. For any
ideal time and integer $k\ge1$,
$$
            \|(N_{Bj}+1)^k\Psi\|\le [C_3(n+k)]^k .                \tag{9}
$$
Indeed its pullback is a product of $k$ bounded-coefficient
quadratics on the two oscillators at mode $j$. At step $s$ the
local excitation number is at most $n+2s$, and each quadratic
costs $O(n+2s+1)$ in norm there.

Use $k=\lceil C_4\log(2n/\epsilon)\rceil$ and
$D=\lceil C_5(n+k)\rceil$ with sufficiently large constants.
On occupations up to $D$, implement a bounded $\widetilde Q$ by
the [Hermite circuit of Jain, Iyer, Somma, Bao and Jordan](https://arxiv.org/pdf/2510.04929#page=21)
to degree $2D+2$ and precision $\delta$, clipped position values
at $L=C_6\sqrt{D+1}$, and the inverse Hermite circuit. For momentum
conjugate by $e^{i\pi N/2}$. Use the actual unitary including work,
extend it beyond the finite number register by a bounded direct
sum, and compare on ideal states with work zero.

Use the positive-leading-coefficient Hermite convention. In the
[paper's Eq. 1](https://arxiv.org/pdf/2510.04929#page=4) the
physicists' polynomials have an extra factor $(-1)^m$ in the
wavefunctions. Apply this parity phase to the input number before
the stated transform and include it in the adjoint. In the resulting
convention the sampled Hermite columns $h_m$ satisfy the pointwise
recurrence
$$
 x h_m=\sqrt{m/2}\,h_{m-1}+\sqrt{(m+1)/2}\,h_{m+1}.
$$
Their norms through $2D+2$ are at most two. Iterating the recurrence
$D+1$ times bounds
$\|(x-\mathrm{clip}_L x)h_m\|\le L^{-D}\|x^{D+1}h_m\|
\le 2L(C_7\sqrt{D+1}/L)^{D+1}$ for $m\le D$.
Taking $C_6$ large and comparing the two sides of the recurrence
with the implemented columns gives error
$O(\sqrt{D+1})(\delta+2^{-D})$ per column. An extra
$\sqrt{D+1}$ suffices in operator norm on this interval.
On the complementary tail (9) bounds both the clipped operator
and the true quadrature by $O(\sqrt{D+1})2^{-k}$ in state norm,
using $\|Qv\|\le\sqrt2\|(N+1)^{1/2}v\|$ and $C_5$ large.
Choose $\delta=(\epsilon/(2n))^{C_8}$ and enlarge $C_4,C_5$
as needed for the low-degree hypothesis of the Hermite theorem.
The grid and all arithmetic then require only
$O(\mathrm{polylog}(n/\epsilon))$ bits per mode.

To combine the estimates, first replace the fermion generators,
keeping the ideal controls. Then price the replacement of each
control on the same ideal state, multiplying its error by at most
$O(M)$, the norm bound from (4). This is a decomposition of the
**generator difference**. For each unit-time group compare its
two evolutions by integrating that difference on the ideal
trajectory, with the finite unitary on the left of the integrand.
The ideal states on the first $2n$ oscillators are finite-degree
polynomials times nonsingular Gaussians after invertible linear
changes of position coordinates. They are strongly differentiable
within each shear and remain in the generator domains. The other
modes stay in vacuum. Equations (8) and (9) justify the series
comparison and the finite generators are bounded. Summing over groups bounds the
total error by
$$
  \mathrm{poly}(n)e^{-c'M/n}
  +\mathrm{poly}(n,M,D)(\delta+2^{-D}+2^{-k}).
$$
The constants can be chosen to make this at most $\epsilon/2$.
In particular a polynomial grid size in $1/\delta$ never multiplies
the error, due to clipping.

## 5. Gate count

Each group uses at most $n$ Hermite circuits and their inverses,
the fermionic transform and the reversible arithmetic in §2.
On the clipped grid all intermediate magnitudes for (5) and its
Fourier evaluation are polynomial in $n,M,D$. Each arithmetic
butterfly amplifies absolute errors by at most a constant and
there are $O(\log M)$ levels. Thus $O(\log(n/\epsilon))$ bits
with sufficiently large constants suffice for an additional
$\epsilon/2$ total error, including all phase synthesis. Temporary
arithmetic is uncomputed. At the end the ideal occupied sites are
inside the interval up to the known filled tail. Sort occupied
positions and subtract the reference sea ranks to recover $\lambda$.
The inverse conversion is also a sorted scan. The finite circuit
therefore achieves (1) in $\widetilde O(n)$ bounded-arity gates
including cleanup. All estimates used the norm on a general
normalized input and extend to reference systems.

## 6. A different pair of targets for the full transform

Let $G=S_n$, $D=|G|$, and
$b_{\lambda,P,Q}=\sqrt{d_\lambda/D}\sum_g\rho_\lambda(g)_{P,Q}|g\rangle$
in the real Young convention. Use two public gates.

* **Exchange on two permutations.** Require a clean unitary $W$ on
  the equal-irrep subspace only, with
  $$
       b_{\lambda,P,Q}\otimes b_{\lambda,R,T}
         \longmapsto b_{\lambda,R,Q}\otimes b_{\lambda,P,T}.    \tag{10}
  $$
  No shape or Fourier labels are supplied.
* **Matching on one ordinary tableau.** Take
  $s=2^{\lceil\log_2 n\rceil}$ and $L=\log_2 s$. Use the
  [dyadic shape](color-quasilinear.md#1-the-two-operations)
  $\Gamma_i=s/2^{\lfloor\log_2 i\rfloor}$ for $1\le i\le s$,
  with $N=sL+1$ cells. Take $n\ge3$, so $2s\le N$.
  On labels $2x+b$ numbered from zero, $0\le x<s$ and $b=0,1$,
  let $C$ cyclically rotate the $L$ address bits, sending bit
  position $i$ to $i+1\bmod L$. Require only
  $$
     \rho_\Gamma(H),\qquad
     H=\prod_{x=0}^{s-1}(2x,\ 2C(x)+1),                           \tag{11}
  $$
  fixing all remaining labels. This is an unconditional gate in
  the ordinary Young basis.

**Exposing the shape using (10).** Reversible multiplication with
one uniform permutation supplies the isometry
$|g\rangle\mapsto D^{-1/2}\sum_h |gh^{-1},h\rangle$.
It sends $b_{\lambda,P,Q}$ to
$d_\lambda^{-1/2}\sum_R b_{\lambda,P,R}\otimes b_{\lambda,R,Q}$.
Applying (10) factors this as
$$
     \frac1{\sqrt D}\sum_g\chi^\lambda(g)|g\rangle
          \ \otimes\ b_{\lambda,P,Q}.                              \tag{12}
$$
The first factor is a class function. Compress each uniform class
superposition to its cycle multiplicities, then apply (1) to
obtain exactly $|\lambda\rangle$. In fact the compressed coefficient
at $\mu$ is $\chi^\lambda(\mu)/\sqrt{z_\mu}$.

Class compression is quasilinear. Compute cycles by doubling
successors and minima in sorted joins over $O(\log n)$ rounds.
Cut each cycle before its minimum and compute distances to that
minimum by list ranking. Store cycles in order of length, then
minimum, and start each at its minimum. This encoding is reversible.
Conversely a uniform class state at fixed $\mu$ is prepared by
cutting a uniform permutation into ordered blocks of the given
lengths and treating each block as a cycle. Canonicalizing these
cycles leaves one rotation per block and one ordering of the
equal-length blocks for each length. For each canonical list
the extra registers are a uniform product, with $z_\mu$ choices.
Unprepare them by independent uniform digits and segmented
permutation preparations. All joins, rotations, ordering and
their inverses use sorting, including the case of superposed $\mu$.
The adjoint of this preparation is the desired compression on class
states. Applying it to a general permutation would exceed the promise.

This also gives a separate **two-index result on class functions**.
For a class-function input, compression followed by (1) computes
the coefficient of each normalized character. By orthogonality its
ordinary Young Fourier image at that shape is this coefficient times
$d_\lambda^{-1/2}\sum_P|\lambda,P,P\rangle$. Thus appending the
[uniform tableau and its basis copy](../growth/sparse-tableau.md)
gives the actual two-index Fourier output at quasilinear cost
under that preparation bound. This restricted circuit needs
neither (10) nor (11).

**Controlled Young actions from (11).** Pad $P$ to $\Gamma$ by a
row-ordered suffix, possible since $i\lambda_i\le n$. A fixed
adjacent layer $A=\prod_x(2x,2x+1)$ makes $A H$ rotate the
addresses on even labels by $C$ and on odd labels by $C^{-1}$.
On the even labels the switches of bit zero exchange $4i$ with
$4i+2$, each using three adjacent actions. Their settings can
be coherent, and all are local with box-coordinate registers.
Conjugating by powers of $A H$ implements switches of any bit.
In the [Beneš schedule](../induction/routing.md#4-reversible-routing-controls-in-near-linear-size)
$0,\ldots,L-1,L-2,\ldots,0$ successive powers telescope, giving
$2(L-1)$ uses of (11) per controlled permutation on the even
labels. The odd labels are restored.

One must also place the $n$ actual labels on those even wires.
This can be done **using the same gate**. Place the first $s$
labels on the even wires by the stable perfect shuffle
$J(x)=2x$ and $J(s+x)=2x+1$ for $0\le x<s$.
In the joint $(L+1)$-bit address this is cyclic rotation by one.
On $(x,b)$ it first rotates $x$ by $C$, then swaps the low
bit of the result with $b$. The latter swap exchanges $4i+1$
and $4i+2$ and is adjacent. Rotation by $C$ in **both** lanes
can be done by the preceding even-label network twice, with
the adjacent layer $A$ interchanging lanes for the second call.
Apply $J$, run the even network for the supplied permutation on
the first $n$ addresses extended by identity, and undo $J$.
Only the net action must preserve the padded suffix. Young
restriction now allows removing the suffix by a sorted scan.
The total cost per controlled action is $O(\log n)$ calls to
(11) and $\widetilde O(n)$ other gates. No controlled version
of the large fixed gate is needed.

**Calibration without an embedding.** With a shape retained, a
uniform permutation and a controlled inverse action implement
$$
    D_\lambda|P\rangle
       =D^{-1/2}\sum_g \rho_\lambda(g^{-1})|P\rangle\,|g\rangle
       =d_\lambda^{-1/2}\sum_T |T\rangle\,b_{\lambda,P,T}.          \tag{13}
$$
Apply this to one reference $P_0(\lambda)$ beside (12) after
its first factor has become the shape label. Use (10) between
the original permutation and the permutation in (13). The
calibration is now exactly $D_\lambda|P\rangle$. Its adjoint
returns $P$ and leaves $b_{\lambda,P_0,Q}$ as spectator.
This is the [one-sided condition](../reductions/one-sided.md#1-the-precise-one-sided-condition),
so the [four-use cleanup](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
gives the full transform, with the signed-orbit seed and its
positive phase. In total one can use eight exchanges (10),
$O(\log n)$ matching gates (11), and $\widetilde O(n)$ other gates.
The clean hybrid argument prices all calls at error
$\epsilon/\mathrm{poly}(n)$.

If the [word tree](color-quasilinear.md#2-how-to-avoid-reading-either-child-tableau)
is available instead of (10), it already outputs the shape.
Apply the same tree to the permutation in (13). This gives its
common physical carrier $E_\lambda|P\rangle$ times the passive
state $d_\lambda^{-1/2}\sum_T |T\rangle Z_\lambda|T\rangle$.
Swapping the physical carriers and reversing the calibration
has exactly the previous effect. This alternative needs no
character transform.

### What is still missing in the exchange

There is a simple formula for the extension of (10) by zero
on unequal shapes. For $L_x|g\rangle=|xg\rangle$ it is
$$
   \sum_{x,y\in G} f(xy)\,L_x\otimes L_y,\qquad
   f(z)=\frac1{D^2}\sum_{\lambda}d_\lambda^2\chi^\lambda(z).        \tag{14}
$$
Expanding the trace of $\rho_\lambda(x)\rho_\lambda(y)$ and
applying matrix-element orthogonality twice proves the formula.
It is a partial isometry, extendible by the identity on the
complement. In contrast the directly averaged operator
$D^{-1}\sum_x L_x\otimes L_{x^{-1}}$ has multiplier $1/d_\lambda$
times the exchange on a common irrep. Thus a uniform group average
alone loses the normalization in (10). No quasilinear synthesis
of (14) or (11) is proved here.

There is a bound on any attempt to fix this loss by a single
linear combination of local products. Suppose
$\sum_t w_t A_t\otimes B_t$ implements (10) to operator error
$\eta$ on its promise, where each $A_t,B_t$ is a contraction on
one permutation register. Compress each to a fixed $\lambda$
and a fixed right index on that register. This still gives
contractions, now on $d=d_\lambda$ dimensions, and the target
compression is the ordinary swap $S_d$. Taking the trace against
$S_d$ gives
$$
  (1-\eta)d^2
    \le \left|\sum_t w_t\operatorname{tr}(A'_t B'_t)\right|
    \le d\sum_t |w_t| .
$$
Here primes denote the compressions. Some shape satisfies
$d\ge\sqrt{n!/2^{n-1}}$ by summing dimension squares and bounding
the partition count by the composition count. A one-step linear
combination therefore requires factorial-scale weight even with
arbitrary single-register gates. This is a normalization bound in
that model, with no lower bound for interacting circuits.

## 7. Finite checks

The [tests](../../../tests/test_word_roof.py) check every entry
of (1) against ordinary Young traces through $n=8$, the reflected
sine identities, the phase masks and matching routing. They use
(14) directly on two $S_4$ permutation registers and contract the
shape extraction, calibration and four-use cleanup against the
complete Fourier matrix.

The [finite simulator](../../../experiments/word_roof.py) also
runs all three shears for $n=2$ using 16 levels per control
oscillator and dense exterior powers of the sine transform. It
uses exact diagonalization of finite oscillator quadratures in
place of the Hermite grid. In operator norm over the two input
partitions, including leakage into **all** finite output states,
the errors at $M=6,8,10$ are $0.5941,0.3520,0.1937$. At $M=10$
omitting the scalar in (4) raises the error to $0.9308$. The
dense small examples test conventions and boundary effects.
They do not set practical constants in the asymptotic estimate.
