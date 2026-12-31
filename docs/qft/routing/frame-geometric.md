# The Young transform as finite-speed scattering on permutation words

The two Hamiltonians below act directly on permutations. Their
coefficients depend only on time and the sites. They involve no
tableaux, auxiliary multiplicity labels, branching probabilities
or recursively invoked transforms.

* **Assignment pulse.** Couple the cost of a permutation in a rank-one
  assignment problem to the sum of all transpositions.
* **Change of site spacing.** Evolve under value transpositions with
  explicit coefficients as equally spaced sites spread apart.

A fast circuit for their **product** suffices for the full Young QFT.
The proof identifies the scattering matrix at every positive coupling
with a Hecke Fourier matrix up to computable phases and a change of
basis. The large-coupling error is exponentially small in the coupling.
No adiabatic gap estimate is needed. The unresolved task is to
synthesize this evolution with few gates. The logarithmic durations
below do **not** bound gate complexity.

The geometric motivation comes from [Brochier, Gordon and White on
Gaudin algebras and RSK](https://arxiv.org/abs/2012.10177) and the
[Stokes approach to quantum groups](https://arxiv.org/abs/2202.10298).
Identifying a permutation of eigenlines would leave coherent phases
and the cost of following eigenlines open. Here we derive the needed
finite-speed identity directly in the regular representation.

## 1. A two-pulse target

Use sites $0,\ldots,n-1$, $R_{ij}$ swapping positions, $L_{ij}$ swapping
values, and $g>0$. Set
$$
 D|w\rangle=\left(\sum_i i\,w(i)\right)|w\rangle,\qquad
 B=\sum_{i<j}R_{ij}=\sum_{i<j}L_{ij}.
$$
Let $S$ map the incoming amplitude $v$ to the outgoing amplitude $z$ in
$$
 i t\,\partial_t\psi=(t D+g B)\psi,\qquad
 \psi(t)=
 \begin{cases}
 e^{-itD}v+o(1)& t\to+\infty,\\
 t^{-igB}z+o(1)& t\downarrow0 .
 \end{cases}                                                     \tag{1}
$$
Here and below the scalar imaginary unit is distinguished from a site
index by context. With clock $\log t$, (1) runs **backwards**. Equal
assignment costs are allowed. Every individual swap changes the cost.

For $A=L$ or $R$, let $K_A(u)$ start at the identity at $u=0$ and solve
$$
 i\partial_u K_A(u)=g\sum_{i<j} v_{ij}(u) A_{ij}K_A(u),\qquad
 v_{ij}(u)=j-1+\frac{j-i}{e^{(j-i)u}-1}-\frac1{e^u-1}.             \tag{2}
$$
The continuous value at zero is $(i+j-1)/2$. Let
$J_A=\sum_{i<j}(j-1)A_{ij}$ and
$K_A=\lim_{u\to\infty}e^{iguJ_A}K_A(u)$. This limit exists by
integrability of the coefficient tails. The $J_A$ have integer
spectrum by the commuting Jucys–Murphy rule.

Write $F=F_n(0)$ and $F_n(t)$ in the
[real Hecke convention](../reductions/hecke-barrier.md#1-basis-trace-and-conventions).
For a tableau $P$ with successive contents $c_i$, define
$$
\begin{aligned}
 h(d)&=\Im\log\Gamma(1+igd),\qquad h(0)=0,\\
 H(d)&=h(d-1)+h(d+1)-2h(d),\\
 d_g(P)&=\exp\left[\frac i2\left(\sum_i h(c_i)
                 +\sum_{i<j} H(c_j-c_i)\right)\right].
\end{aligned}                                                    \tag{3}
$$
Use the continuous logarithm along the vertical line, so $h$ is odd.

**Scattering identity.** With $\Delta_g$ multiplying $(P,Q)$ by
$d_g(P)d_g(Q)$,
$$
                     K_L K_R S=F^\dagger\Delta_g F_n(-\pi g).     \tag{4}
$$
Only $V=K_L S$ needs a circuit. By (4) and the
[crystal estimate](../reductions/hecke-crystal.md), with
$q=e^{-\pi g}\le1/2$, $V$ is within $8\binom{n+1}2 q$ in operator
norm of a map
$$
 |w(P,Q)\rangle\ \longmapsto\
 F^\dagger \big(d_g(P)|P\rangle\otimes M_\lambda|Q\rangle\big)     \tag{5}
$$
for some shape-wise unitaries $M_\lambda$. The right sweep commutes
with the entire left action, and the crystal sign depends only on
shape. Both are absorbed in $M_\lambda$. Section 6 explains how the
remaining phase is handled even before RSK is available.

More concretely, for clean error $\delta$ choose
$g=\Theta(\log(n/\delta))$ sufficiently large. Both pulses can use
finite intervals of length $O(\log(n/\delta))$ in their respective
clocks. The claim is conditional on synthesizing their product,
including all work and errors. The assignment phase alone is easy by
reversible integer arithmetic. Straight simulation of the whole
product encounters $\|B\|=\binom n2$ and a generator in (2) whose
norm approaches $\Theta(gn^3)$.

## 2. Why one can move the sites

Replace $D$ by $D(x,y)$ with entries $\sum_i x_i y_{w(i)}$ for strictly
increasing real lists $x,y$, and write $S(x,y)$ for (1). Consider
the matrix one-form
$$
 \Omega=d(tD(x,y))+gB\,d\log t+
 g\sum_{i<j}\big(R_{ij}\,d\log(x_j-x_i)
                  +L_{ij}\,d\log(y_j-y_i)\big).
$$
The equation $i\,d\psi=\Omega\psi$ is flat. The form is closed.
Within either transposition family use the commuting disjoint pairs,
$[R_{ij},R_{ik}+R_{jk}]=0$ and the cyclic three-term identity for
the wedges of logarithmic differences. Left and right commute.
For the mixed terms take a single off-diagonal edge $w\leftrightarrow w'$.
The sum of the logarithmic differentials on that edge is precisely
$d\log|\Phi|$, where
$\Phi=t(D_w-D_{w'})=\pm t(x_j-x_i)(y_b-y_a)$. Its wedge with
$d\Phi$ vanishes. This proves the remaining commutators cancel.

At $t\downarrow0$ a change of sites thus acts by the two homogeneous
Knizhnik–Zamolodchikov evolutions from the last sum in $\Omega$.
They commute with $B$. At $t\to\infty$ the same change acts trivially
in the frame $e^{-itD(x,y)}$. Indeed each edge of the interaction
generator is $g e^{i\Phi}d\Phi/\Phi$ up to the evolution factor $-i$.
On any fixed compact smooth path of ordered sites its primitive is
$O(1/t)$ by integration by parts, and its integrated absolute norm
is bounded. Integrating against the unitary evolution preserves the
vanishing bound. Thus changing sites multiplies $S(x,y)$ on the
**output** by the homogeneous transports alone.

For uniform sites the low cutoff error is at most $t_-\|D\|$ by
Duhamel. At high time conjugate by $e^{itD}$. Each swap term has
phase $e^{it\omega}$ with $|\omega|\ge1$. Its tail primitive with
measure $dt/t$ has norm at most $2/t$, since for each swap it is
a weighted permutation. Integrating against the evolving unitary
costs at most
$2g\binom n2(1+g\binom n2)/t_+$ in total. This also proves existence
of the limits for any fixed ordered sites by using the minimum pair
gap product. Choose $t_+$ a multiple of $2\pi$ and $g\log t_-$ a
multiple of $2\pi$ so both reference phases are identity. In (2)
the omitted tail after $u\ge1$ costs $O(gn^2e^{-u})$, since
$d/(e^{du}-1)\le 1/(e^u-1)$ for integer $d\ge1$. Choose $gu$ a
multiple of $2\pi$ to erase the reference phase. These choices give
the clock lengths in §1.

Equation (2) is exactly the logarithmic derivative of site differences
for $x_i(u)=(e^{iu}-1)/(e^u-1)$ with integer site $i$. Take $M\to\infty$
along $g\log M\in2\pi\mathbb Z$. Use $u=n\log M$ on positions and
$u=\log M$ on values. Replacing the endpoint sites by
$x_i=M^{ni},\, y_a=M^a$ changes the homogeneous transports only by
central phases tending to one. Translations preserve differences,
and each rescaling has log equal to an integer multiple of $\log M$
plus $o(1)$. Consequently
$$
              \lim_M S((M^{ni})_i,(M^a)_a)=K_LK_RS .            \tag{6}
$$
The very large sites in this argument are a proof device. Pulse (1)
uses only uniform sites.

**Freedom to design the circuit.** For any fixed strictly increasing
position profile $x$, the change from $S$ to $S(x,(a)_a)$ multiplies
the output by a right convolution. It commutes with $K_L$ and can be
absorbed into (5). The entire position profile is therefore free in
the limiting identity. Finite cutoff bounds must of course use its
actual minimum spacing and range.

With this $x$ fixed, let $z_a=t y_a$ be the moving value sites.
The full instantaneous generator along an arbitrary ordered real
path is simply
$$
 \operatorname{diag}_w\left(\sum_i x_i \dot z_{w(i)}\right)
       +g\sum_{a<b}\frac{\dot z_b-\dot z_a}{z_b-z_a}\,L_{ab}.    \tag{6a}
$$
This follows from $B=\sum_{a<b}L_{ab}$. Flatness allows any path
with the same endpoints. For example perform the two finite sweeps
at uniform $x$, holding $t=t_-$ during (2). This adds at most
$t_-\sum_i |x_i|\int\max_a|\dot y_a|\,du$ to the error. With the
specified site profile the integral is bounded by $O(e^{nu})$
at final clock $u$. Taking $t_-$ sufficiently small, still with
periodic reference phase, makes this error arbitrarily small.
This particular combined realization can lengthen the radial clock.
An advantage of (6a) is that any two groups moving by rigid translations
have no internal swaps during their motion. Their interaction is a
rectangular matrix of reciprocal site differences. It gives a precise
way to search for a factorization by moving whole blocks at once.

## 3. Resolving the separated collisions

For these proof sites let $E_r$ project onto $w(i)=a$, where
$r=ni+a$. Then $D=\sum_r M^r E_r$. Define $B_r$ by keeping edges
of $B$ with both exchanged positions at most $i$ and, when the larger
position is $i$, both exchanged values at most $a$. Equivalently keep
edges on which all $E_s$ for $s>r$ agree. Put $B_{-1}=0$.
In the local time $\tau=M^r t$ the collision at $r$ has equation
$$
           i\tau\,\partial_\tau\psi=(\tau E_r+g B_r)\psi .        \tag{7}
$$
Its high reference is $e^{-i\tau E_r}\tau^{-igB_{r-1}}$,
its low reference $\tau^{-igB_r}$. Indeed deleting the off-block
terms of $B_r$ across $E_r$ gives $B_{r-1}$.

Here is a justification of the factorization into (7). Work in
the interaction frame of the entire diagonal $D$. Cut the time
axis into windows $M^{-1/2}\le \tau\le M^{1/2}$ in order of increasing
$r$. On each window an edge with larger differing digit has frequency
at least $M/2$ in $\tau$, hence primitive $O(M^{-1/2})$ for
$d\tau/\tau$. Dropping all such edges costs
$O_{n,g}((1+\log M)/\sqrt M)$ by integration by parts against both
propagators. For retained edges the lower digits change the phase by
$O(\tau/M)$, giving integrated error $O_{n,g}(M^{-1/2})$.
The outermost tails follow from the same high and low estimates.
Each local high reference follows by removing the commuting
$B_{r-1}$ evolution as well, whose derivative costs $O_{n,g}(1/\tau)$
in the primitive estimate. Consecutive local clocks differ by $M$.
The matching factor is identity since each $B_r$ has integer spectrum,
as checked next. All these limits are at fixed $n,g$.

To see the channels explicitly, freeze the suffix beyond $i$ and
the set of labels in the first $i+1$ positions. The part of $B_r$
strictly before $i$ is the central transposition sum on that prefix
of length $i$. It commutes with the remaining terms and $E_r$.
Use ordinary Fourier coordinates on the length-$i$ prefix, standardized
after deleting the last value $k=w(i)$. For $k>a$ nothing changes.
For $k\le a$ let $m$ be the number of available labels at most $a$.
The remaining sum exchanges $k$ with each other low label $\ell$.
In the standardized prefix that exchange is the left action of
$$
       \operatorname{std}_{\ell}\,(k\,\ell)\,
                     \operatorname{std}_{k}^{-1},
$$
where standardization omits the subscripted label. It fixes every
high rank. Fix the recording path and the suffix of the insertion
path above rank $m-1$. What remains is exactly the final
Jucys–Murphy element in induction from $S_{m-1}$ to $S_m$.
This proves integer spectrum since the omitted prefix center
contributes a fixed integer on this block.

More explicitly, the change from the $B_{r-1}$ frame to the $B_r$
frame is one more step of the ordinary
[induction scan](../reductions/hecke-crystal.md#1-exact-local-growth-rule).
In the low-rank subproblem just described, the scan through the
first $m-1$ ranks has already diagonalized the compressed last
Jucys–Murphy element for a last label below $a$. The last label
equal to $a$ is the new star. This argument starts with the empty
scan and ends at the full ordinary transform, including the new
recording step after each position. If $a$ is absent, the step is
identity. For a singleton unequal-cell transition $E_r=0$ and both
frames coincide. On the equal-cell block of old shape $\mu$,
in the new frame, after removing the common center,
$$
 B_r=\operatorname{diag}(x),\qquad E_r=rr^{\mathsf T},\qquad
 r_x=\sqrt{f^{\mu+x}/((|\mu|+1)f^\mu)} .                         \tag{8}
$$
Here $x$ ranges over addable contents $X$, $p$ over removable
contents $Y$, and the vector $r$ is local notation. The old frame
in these coordinates consists of $r$ and
$u_{p,x}=r_x/((x-p)s_p)$ with
$s_p=\sqrt{f^\mu/(|\mu|f^{\mu-p})}$. These are the columns of
the ordinary scan block. The compressed eigenvalues are respectively
$0,p$, using $\sum_x x r_x^2=0$ and
$\operatorname{diag}(x)u_p=p u_p+r/s_p$.

## 4. An exact rank-one scattering calculation

Put
$$
 \theta_\mu(z)=\sum_{y\in X}h(z-y)-\sum_{p\in Y}h(z-p).
$$
Let $A_\mu(t)$ denote the real local scan block at Hecke parameter
$t$ with star first. The incoming-to-outgoing matrix of (7) in the
frames of (8) is
$$
 T_{x,*}=e^{i\theta_\mu(x)} A_\mu(-\pi g)_{x,*},\qquad
 T_{x,p}=e^{i(\theta_\mu(x)-\theta_{\mu-p}(p))}
                                   A_\mu(-\pi g)_{x,p}.          \tag{9}
$$

For a derivation run (7) in reverse, from low to high time. Start
in the solution $\psi\sim\tau^{-igx}e_x$ and put $f=r^{\mathsf T}\psi$.
With $a_p=1-ig(x-p)$, $b_y=1-ig(x-y)$ for $y\ne x$, and
$m=|Y|$, the power series gives
$$
       f=r_x\tau^{-igx}\,{}_mF_m(a;b;-i\tau).
$$
Indeed the successive coefficient ratio after removing $\tau^{-igx}$
is $-i\sum_y r_y^2/(k-ig(x-y))$ at step $k\ge1$. Use the partial
fractions $\sum_y r_y^2/(z-y)=\prod_p(z-p)/\prod_y(z-y)$,
which follow from the hook ratios. For $y\ne x$ the component
$\psi_y$ is obtained by multiplying the prefactor by
$-i\tau r_y/b_y$ and replacing $b_y$ by $b_y+1$ in the series.

Apply the [equal-order hypergeometric expansion, DLMF 16.11.7](https://dlmf.nist.gov/16.11.E7)
on the negative imaginary axis. All power exponents are distinct
modulo integers. With $G=\prod_{y\ne x}\Gamma(b_y)/\prod_p\Gamma(a_p)$,
the outgoing star coefficient in this reverse experiment is
$C_{*,x}=r_x G e^{\pi g x/2}$. This uses
$\sum X=\sum Y$ and $\sum a-\sum b=igx$. The power terms in
$\psi_y$ give the other coefficients
$$
 \frac{C_{p,x}}{C_{*,x}}=
 \frac{i s_p e^{-\pi g(x-p/2)}}{g}
 \frac{\Gamma(1-ig(x-p))\prod_{p'\ne p}\Gamma(ig(p'-p))}
      {\prod_{y\ne x}\Gamma(ig(y-p))}.                           \tag{10}
$$
For example the shifted denominator contributes
$1/(b_y-a_p)=1/(ig(y-p))$, which produces the $u_{p,y}$
component. The missing $x$ component follows from $f$.
For the empty shape (9) is the identity directly.

Taking the adjoint gives $T$. To check the real factors, the
star modulus squared is
$$
 e^{\pi gx}
 \frac{\prod_{p}\sinh(\pi g(x-p))}
      {\prod_{y\ne x}\sinh(\pi g(x-y))}.
$$
This is the deformed trace ratio $r_x^{(q)}(\mu)$ at $q=e^{-\pi g}$,
by the hook formula. In (10) complete the denominator product over
$X$ using $i\Gamma(1-iz)\Gamma(iz)=\pi/\sinh(\pi z)$. The residual
ratio $\prod_{p'\ne p}\Gamma(ig(p'-p))/\prod_y\Gamma(ig(y-p))$
has phase $e^{i\theta_\mu(p)}$ by interlacing and
$\Gamma(1+iz)=iz\Gamma(iz)$. Its squared modulus is
$$
 \frac{g^2 e^{\pi gp}}{\pi^2 s_p^2}\,
 \frac{\sinh^2(\pi g)}{r_p^{(q)}(\mu-p)}.
$$
This follows from the ordinary product ratio
$-\prod_y(p-y)/\prod_{p'\ne p}(p-p')=1/s_p^2$
and its hyperbolic counterpart, obtained by adding $p$ to $\mu-p$ in the star formula.
Using the corner change on adding $p$ gives
$\theta_\mu(p)=\theta_{\mu-p}(p)$.
These substitutions yield the signed ratio
$e^{-\pi g(x-p)}\sinh(\pi g)/\sinh(\pi g(x-p))$
divided by $\sqrt{r_p^{(q)}(\mu-p)}$, as in (9).

## 5. Why the phases telescope

Give a growth edge $\mu\to\mu+x$ phase
$e^{i\theta_\mu(x)/2}$. Adding content $p$ changes the signed
corner measure by $\delta_{p-1}-2\delta_p+\delta_{p+1}$. Thus the
change in $\theta_\mu(z)$ is $H(z-p)$. In particular $H(0)=0$,
as used in §4.

At an equal-cell collision the two outgoing edges coincide.
Their product divided by the two incoming edge phases is the
phase in (9). A star has no incoming edges. At an unequal-cell
transition the ratio is one because $H(y-p)+H(p-y)=0$. Hence
all internal edges cancel, including those connecting successive
insertions. The outer paths are exactly $P,Q$, with product
$d_g(P)d_g(Q)$ by (3). Removing these phases leaves the real
Hecke growth rule. The last coordinate frame is the ordinary
Fourier frame by §3, proving (4) via (6).

## 6. Extracting an ordinary Young carrier

There are two details in using (5).

**Recovering RSK.** Conjugate ordinary left multiplication by (5).
The result is the hidden insertion action with a diagonal change
of basis $d_g(P)$. Use the
[rectangle carrier construction](../reductions/hecke-carrier.md).
An input $I\mid P$ is sent under the block exchange to a sum over
$PS$ with coefficients
$$
             c_S\,d_g(I\mid P)\,\overline{d_g(PS)} .
$$
The ratio $d_g(PS)/d_g(P'S)$ for any same-shape replacement $P'$
is independent of $S$, since these are products of edge phases.
In the padded version include the unchanged high labels at the
end of $P$. Thus the display replacement followed by the inverse
exchange works up to a scalar depending only on the original
word. Copy and uncompute the resulting injective classical map
and its inverse to remove this scalar. The rest of the rectangle
proof and its $O(\log n)$ rounds are unchanged.

**Removing the known phase.** Apply $V^\dagger$ to an ordinary
Fourier column and compute RSK by the preceding procedure. Correct
the insertion phase by $d_g(P)$. The result is a
[one-sided Young transform](../reductions/one-sided.md), sufficient
in four uses for the full clean transform. A logarithmic number of
calls to $V$ and its adjoint at sizes $n,2n$ and
$\delta=\Theta(\epsilon/\log(2n))$ suffices by telescoping.

For completeness (3) can be evaluated reversibly in
$\widetilde O(n)$ gates, hiding logarithms of $n/\delta$.
Use a binary tree in **time order** to assign every pair to
the unique split separating its earlier and later endpoints.
For each split, use dyadic bins on the integer content axis.
At width $b$ charge the pairs of bins with center separation at
least $3b$ whose parents were closer than $6b$. At unit width
also charge the remaining near pairs exactly. Each occupied bin
needs only a bounded number of partners per scale. Sort the
records by split and bin, duplicating each record for that
bounded list of neighbors. Empty gaps cost nothing.

For separated pairs approximate $H$ on their difference interval
by a degree-$O(\log(n/\delta))$ polynomial in the normalized
difference from the center. To see the uniform bound, on the
complex disk of radius $3b/2$ about a real center of magnitude
at least $3b$, each of the shifted arguments $z,z\pm1$ stays in
a half-plane with real part bounded away from zero. The analytic
extensions from $\log\Gamma(1\pm igz)$ have polynomial bounds
there by Stirling's estimate away from the negative real axis.
The interval has radius $b$, so a fixed Bernstein ellipse fits
in the disk. Chebyshev interpolation therefore attains error
$O(\delta/n^2)$. The coefficients are computable at logarithmic
bit precision by shifting the real-part argument of log gamma
right by $O(\log(n/\delta))$ unit steps, summing the recurrence
logarithms on the continuous branch and using
[Stirling with remainder](https://dlmf.nist.gov/5.11.ii).
A sufficiently large constant in the shift and logarithmically
many terms give the stated accuracy. Expansion into normalized
monomials costs only logarithmically many guard bits. Use the
binomial formula and segmented sums of powers about the two
centers. The resulting number of operations per record at each
of the two logarithmic scales is polylogarithmic, with no
coherent memory oracle. Apply the phase and reverse the arithmetic.

## 7. What is still missing

Equation (4) permits all collisions to overlap in one clock.
The separated proof orders them one at a time and would recover
the original long scan if used as an algorithm. A useful target
is a direct circuit for the **regularized product** (1)–(2),
allowing arbitrary right factors as in (5). In particular there
is no requirement to expose intermediate times, individual
transposition exponentials, a basis of Bethe eigenvectors or
the separated hierarchy. Fast-forwarding $B$ by first invoking
the Young QFT would be circular here.

The [numerical reference](../../../experiments/frame_geometric.py)
integrates the two pulses in permutation coordinates. The
[checks](../../../tests/test_frame_geometric.py) compare them to
(4) through $S_4$, compare isolated rank-one collisions with (9)
for shapes through size eight and verify (3) against edge products.
These are finite checks of an analytic reduction. No faster
unrestricted circuit follows yet.
