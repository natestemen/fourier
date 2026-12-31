# Shared currents and collisions for many distinguished points

Take $m$ ordinary points first and $k$ marked points last, $n=m+k$,
with $k\ge1$. Work on permutations invariant under conjugation by
the ordinary $S_m$. This is the many-point version of the
[open-cycle transform](word-mark.md).

Here are three results at the quasilinear target.

* All left and right marked Jucys–Murphy operators have explicit
  matrices on the lengths of the open paths, their successor
  permutation, and **one shared set** of ordinary cycle oscillators.
* All the operators are exact compressions of a common commuting
  family whose weighted evolutions on the input image cost
  $\widetilde O(n)$ gates. The circuit handles all marks and their
  pair interactions at once. A bound on simultaneous collisions
  in Fourier coordinates is important here. For separately weighted
  marks the first formula leaves a triangular correction, which
  §7 absorbs into the larger family by two phase tags.
* A simultaneous change to eigenvector coordinates in one sector
  suffices for the unrestricted transform. The ordinary labels come
  first, as in the one-point calculation. It is enough to start
  the ordinary points in the **trivial** type.

There is a gap between the second and third results. Evolution under
a compression need not equal compression of an evolution. Section 5
exhibits a constant error at time $1/m$ already with a single mark.

## 1. Open paths and the exact marked operators

Start at each mark $i$, follow $\ell_i$ ordinary points, then hit
mark $\pi(i)$. Write $a_r$ for the multiplicity of unmarked cycles
of length $r$. The normalized orbit basis has coordinates
$$
   (\ell,\pi,a),\qquad \ell_i\ge0,\qquad
   \sum_i\ell_i+\sum_{r=1}^m r a_r=m,\qquad \pi\in S_k .          \tag{1}
$$
The orbit has size $m!/\prod_r r^{a_r}a_r!$. Place a uniform
permutation of the ordinary points along the paths in mark order,
then along the closed cycles. Unprepare only the rotations and
equal-length orders of closed cycles as in
[cycle compression](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform).
The inverse uses list ranking after cutting all cycles at the marks
and the remaining cycles at their minima. These conversions take
$\widetilde O(n)$ gates.

Let $b_r$ annihilate one closed cycle with coefficient $\sqrt{a_r}$.
Let $S_i$ raise $\ell_i$ by one and $S_i^\dagger$ lower it, with
zero at the origin. Write $R_{ij}$ for replacing $\pi$ by
$\pi(ij)$ and keeping all other coordinates, and $P_{ij}$ for
exchanging the length registers alone. For $i\ne j$ define
$$
 T_{ij}|\ell,\pi,a\rangle
   =\sum_{q=1}^{\ell_j}
        |\dots,\ell_j-q\text{ at }i,\dots,\ell_i+q\text{ at }j,\dots,
                     \pi(ij),a\rangle .
$$
Each summand is its own inverse on the indicated domain. Then the
right action of $J_{m+i}=\sum_{c<m+i}(c,m+i)$ is exactly
$$
 X_i^R=\sum_{r=1}^m \sqrt r
       \left(S_i^r b_r+(S_i^\dagger)^r b_r^\dagger\right)
        +\sum_{j\ne i} T_{ij}+\sum_{j<i} P_{ij}R_{ij}.             \tag{2}
$$
Indeed right multiplication swaps the arrows leaving the two
points. At an ordinary point on a closed $r$-cycle it joins the
cycle to path $i$. There are $r a_r$ choices and one reverse cut,
giving $\sqrt{r a_r}$ between normalized orbits. A point on path
$i$ cuts off an initial segment to become a closed cycle, with
the adjoint coefficient. At the $q$th ordinary point on path $j$
the operation exchanges the remaining tails, giving $T_{ij}$.
A marked partner exchanges both entire paths, contributing
$P_{ij}R_{ij}$. This also proves the formula
when some path lengths are zero.

Inversion $I$ sends $\pi$ to $\pi^{-1}$, with the old $\ell_i$
at the new position $\pi(i)$ and $a$ unchanged. The left operators
are $X_i^L=I X_i^R I$. All $2k$ operators commute by their group
origin. For one mark, (2) is just a half-line shift coupled to the
ordinary cycle modes.

## 2. A simultaneous evolution on a larger space

Choose a power of two $4n\le D<8n$. Enlarge the length registers
to $\mathbb Z_D$ and let the ordinary oscillator occupations be
unbounded. Denote the inclusion of (1) by $V$. In cyclic Fourier
coordinates $h_i$ a cyclic increment has eigenvalue
$z_i=\exp(2\pi i h_i/D)$. Use the notation
$$
 W_i=\sum_{r=1}^m\sqrt r\,(z_i^r b_r+\bar z_i^r b_r^\dagger),
 \qquad
 B_{ij}=D[h_i=h_j] R_{ij}.
$$
For real weights $u_i$ on the right and $v_i$ on the left define
$$
 \begin{aligned}
 H(u,v)&=\sum_i (u_i+v_{\pi(i)})W_i\\
       &\quad+\sum_{i<j}\big(u_j+v_{\max(\pi(i),\pi(j))}\big)B_{ij}.
 \end{aligned}                                                   \tag{3}
$$
The coefficient of $B_{ij}$ is invariant under its exchange. The
whole first line commutes with the second, since equal angles
mean identical $W_i$ and $W_j$. On each equal-angle group the
second line is a left and a right weighted sum of ordinary
Jucys–Murphy operators in the induced orders of values and slots.

The exact compression identity is
$$
 \begin{aligned}
 \sum_i (u_i X_i^R+v_i X_i^L)
     &=V^\dagger H(u,v)V + C(u) + I C(v) I,\\
 C(u)&=\sum_{i<j}(u_i-u_j)T_{ij}.
 \end{aligned}                                                   \tag{4}
$$
For the current this follows by discarding length wraparound on
return to (1). For the contact term, the Fourier matrix of
$D[h_i=h_j]$ has entry one between all pairs of length assignments
with the same sum modulo $D$ and zero otherwise. At fixed weight
the sum cannot wrap. All redistributions of the pair with exchanged
successors occur exactly once in
$T_{ij}+T_{ji}+P_{ij}R_{ij}$, distinguished by whether the new length
at $i$ is smaller than, greater than or equal to the old one at
$j$. The discrepancy for $i<j$ is exactly the weight on $T_{ij}$
in (4). Inversion permutes the angular registers just as it
permutes length registers. The two angular registers agree at
contact, giving the displayed left formula. In particular (4)
has **zero correction** for equal weights on each side.

## 3. The collision estimate

A direct implementation of (3) that pays quadratically for a
single large collision would exceed the target. The following
estimate is uniform on the entire input image $V$, including
entangled registers. Let $r_b$ count the marks at angle $b$.

**Claim.** With squared norm loss at most $\eta^2$ one can impose
$$
           \sum_b r_b^2 \le C k\log^3(2n/\eta).                  \tag{5}
$$
No independence of the $h_i$ is assumed.

For fixed $q$ disjoint groups of $s\ge2$ indices consider the
event that all angles agree within each group. For one group the
projector in length coordinates has entries $D^{1-s}$ at equal
group total modulo $D$, zero elsewhere. Compress to nonnegative
lengths of total at most $m$. There is no modular ambiguity.
For group totals $d_1,\dots,d_q$ the norm of this compressed
projector is
$$
          \prod_{j=1}^q D^{1-s}\binom{d_j+s-1}{s-1}.
$$
This is a product of constant-entry blocks. It bounds the event
probability, and also applies when the remaining coordinates are
arbitrary spectators. Since $\sum d_j\le m$, the binomial bound
and arithmetic-geometric mean give
$$
 \left(\frac{e(m+q(s-1))}{D q(s-1)}\right)^{q(s-1)}
          \le \left(\frac{C_0}{qs}\right)^{q(s-1)} .
$$
There are at most $k^{qs}/((s!)^q q!)$ unordered group choices.
Thus the probability of at least $q$ angle buckets with at least
$s$ entries each is bounded by
$$
                       \left(\frac{C_1 k}{qs^2}\right)^{qs},     \tag{6}
$$
absorbing $s^{1/s}$ into a constant. Put $L=\log(2n/\eta)$.
Whenever $qs^2>C_2 k L^2$, the base can be made at most $1/2$
and $qs\ge \sqrt{C_2 k}\,L$. Summing over all $q$ and dyadic $s$
bounds the failure probability by $\eta^2$ for sufficiently large
$C_2$. On the remaining angles a dyadic group of occupancies
$[s,2s)$ contributes at most $4 C_2 k L^2$ to the sum of squares.
Singletons add at most $k$. This proves (5).

## 4. Gate count of the larger evolution

For $t,u_i,v_i$ of polynomial magnitude with polylogarithmic bit
precision, the map $e^{-itH(u,v)}V$ has a clean circuit of size
$\widetilde O(n)$ to accuracy $\epsilon$, including coherent controls.
The output uses the enlarged registers. Here are the details.

**Contacts.** Sort the angles and work on each bucket of $r$ marks
in order of their original indices. Keep its sorted value set.
Its assignment of values to slots is a permutation of size $r$.
Under (3) an exchange at positions $i,j$ contributes $D u_j$
for $i<j$. The very same exchange between values $a,b$ contributes
$D v_{\max(a,b)}$. Thus a Young transform on this permutation,
the corresponding weighted content phases on its two indices,
and the inverse implement the entire bucket evolution. The ordered
slot and value sets are untouched by the evolution. Reassemble
and uncompute the groupings.

Use a public capacity from (5), bypassing the contact operation on
overflow. Angular labels never change in (3), so the error is at
most $2\eta$ in norm, regardless of phase sizes. For $r$ rounded
up to a dyadic size $p$ reserve $O(kL^3/p^2)$ buckets of capacity
$p$, omitting empty scales. Pack and unpack by sorting, as in
[variable little groups](wreath.md#one-bucket-at-a-time).
Even an $\widetilde O(p^2)$ bound per bucket fits in
$\widetilde O(n)$ gates after summing scales. The existing
[Young circuit](../hexagon/main.tex) suffices, with no faster
unrestricted transform assumed.

**Currents.** Accumulate the $u_i+v_{\pi(i)}$ by angle with sorted
joins. A reversible classical FFT computes all
$A_r=\sqrt r\sum_i(u_i+v_{\pi(i)})z_i^r$ at once. The first line
of (3) is $\sum_r(A_r b_r+\bar A_r b_r^\dagger)$.
For each oscillator, write this as $a X+b P$ with real coefficients
$a=\sqrt2\,\mathrm{Re}(A_r)$ and $b=-\sqrt2\,\mathrm{Im}(A_r)$.
The symmetric product
$$
 e^{-it aX/2}e^{-it bP}e^{-it aX/2}
                  = e^{-it(aX+bP)}
$$
is exact because the commutator is scalar and the two extra phases
cancel. Uncompute the FFT and histogram before doing contacts.

For completeness the controls here can be larger than in the
[character circuit](word-roof.md#4-error-from-the-finite-generators-and-number-registers).
Along any partial product, each oscillator's annihilator is
translated by a scalar of magnitude at most
$B=O(1+|t|\sqrt m\sum_i(|u_i|+|v_i|))$. On an input of number
at most $m$, this gives
$$
 \|(N_r+1)^p\Psi\|\le [C(m+p+B^2)]^p
$$
by pulling back each number operator to a quadratic plus linear
and constant terms. Each factor raises the local number by at most
two. Take $p$ a sufficiently large multiple of $\log(2n/\epsilon)$
and cutoff $C'(m+p+B^2)$. Use the clipped Hermite quadratures,
parity correction and generator comparison of the character circuit
at this cutoff. Their costs depend polylogarithmically on the
cutoff and inverse error. Each pulse costs at most a polynomial
factor in the generator error, so inverse-polynomial shares of
$\epsilon$ suffice, also for the computed coefficients by the same
moment bound. This compares the finite-register circuit to the
infinite displacement in state norm by the natural embedding.
One Fourier transform per length register, one ordinary FFT and
$O(n)$ Hermite circuits complete the count.

## 5. What the projection loses

Let $k=1$, $u_1=1$, $v_1=0$, $\ell_1=0$, and put one photon
in oscillator $m\ge2$, leaving the others empty. This is a valid
input with one closed cycle of length $m$. At $t=1/m$, on **every**
angle the evolved oscillators are displaced by magnitudes
$\sqrt r/m$. The probability that oscillator $m$ still has one
photon and some lower oscillator is nonempty is
$$
            e^{-1/m}(1-1/m)^2
                    \left(1-e^{-(m-1)/(2m)}\right).
$$
Indeed a displacement of magnitude $d$ has vacuum overlap
$e^{-d^2/2}$ and first-excited diagonal entry
$e^{-d^2/2}(1-d^2)$, by commuting the creation and annihilation
exponentials. The displayed event is outside (1), whatever the
length register. Its probability tends to $1-e^{-1/2}$.
Consequently a single call to the larger evolution and a projection
cannot implement the desired evolution with small error, even when
the contact correction vanishes. The single-mark circuit bypasses
this issue by changing basis directly.

## 6. A sufficient simultaneous diagonalization in the trivial sector

This reduction uses ordinary points **before** marks, allowing the
eigenvalue labels from (2) themselves to give standard tableaux.
It complements the [opposite order with no closed cycles](word-mark.md#6-a-sufficient-many-point-case-with-no-closed-cycles).

Take $m=4k$ and restrict further to invariance under **independent**
left and right ordinary permutations. This sector is specified by
the trivial ordinary type $(m)$. There is an explicit physical
basis of partial matchings between marked inputs and outputs.
In (1) record exactly the arrows $i\to\pi(i)$ with $\ell_i=0$.
The remaining $s$ slots and values admit a uniform bijection.
Choose the $s$ positive lengths and the total leftover size $d$
by a uniform $s$-subset of $[m]$, taking its successive gaps
from zero and the final slack to $m$. Prepare the ordinary
closed state $\sum_{a:\sum r a_r=d}(\prod_r r^{a_r}a_r!)^{-1/2}|a\rangle$
by the inverse character transform at shape $(d)$, with the
empty case allowed. For each fixed total size its squared norm
is one. The resulting coefficients on (1) are proportional to
the square roots of the orbit sizes. The partial matching determines
the double orbit because ordinary inputs and outputs may be renamed
independently. These preparations and their inverses therefore give
a quasilinear conversion. Every operator in (2) preserves this
sector by ordinary permutation symmetry.

A target for this sector is a clean simultaneous **basis change**
of the $X_i^R,X_i^L$. In Young coordinates the output consists
of $\lambda\supseteq(m)$ and two paths of shape $\lambda/(m)$,
starting at the unique ordinary tableau. The eigenvalues are the
successive contents, which determine the paths from their known
start. Require that adjacent right and left transpositions of
marks act in the resulting coordinates by the real Young generator
rule with positive off-diagonal entries. These extra sign conventions
matter. A circuit that merely appends the eigenvalues and leaves the
original eigenvectors as work does not meet the target.

Here is why the target suffices. Prepare an arbitrary permutation
$g$ on the marks and a uniform permutation on the ordinary points.
This is the complete matching $g$ in the preceding basis. For
$\alpha\vdash k$, input the inverse Fourier vector
$b_{\alpha,P,Q}$ on the marks. Focus on the output flag
$\lambda_1=m$. The skew diagram $\lambda/(m)$ is a straight
shape translated down one row, so both marked actions there are
ordinary Young actions with the contents shifted by $-1$.
By Schur's lemma only $\lambda=(m,\alpha)$ can survive on that
flag, with outputs $P,Q$ shifted down. Equivalently, the adjacent
sign convention forces a common phase for all $P,Q$ in this
block because adjacent incomparable swaps connect all linear
extensions. Write this phase as $\omega_\alpha$.

The exact success probability is
$$
 p_\alpha=\frac{m!\,k!\,d_{(m,\alpha)}}{(m+k)!\,d_\alpha}
        =\prod_{j=1}^{\alpha_1}
          \frac{m-j+1}{m-j+1+\alpha'_j}
        \ge e^{-k/(m-k+1)}>1/2 .                                \tag{7}
$$
For the first equality average the ordinary action over $S_m$,
projecting onto the unique ordinary table followed by the two
paths. On the flag the remaining matrix is $\rho_\alpha(g)$.
The ratio of large and small Fourier normalizations, including
the factor $\sqrt{m!}$ of the ordinary uniform sum, gives
$\sqrt{p_\alpha}$. Only the added first row contributes extra
hook factors. Bounding $\log(1+y)\le y$ proves the inequality.

On the flag attenuate the successful amplitude by
$1/(2\sqrt{p_\alpha})$ using an extra bit. The product can be
computed by a reversible scan of the column lengths with logarithmic
precision guard bits. The new successful block is exactly half
the desired transform times $\omega_\alpha$ in ideal arithmetic.
Use one ordinary amplitude-amplification step, with reflections
about the clean input and successful output. The flat singular
value $1/2=\sin(\pi/6)$ gives the same positive orientation on
every label. To remove $\omega_\alpha$, prepare a second register
at this same shape and the row and column tableaux. Apply the
adjoint of the amplified map, then undo the
[positive signed-orbit preparation](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
This contributes $\bar\omega_\alpha$ and clears the register.
All these steps use a constant number of calls and
$\widetilde O(k)$ extra gates.

Consequently this sector's basis change at quasilinear cost would
give the unrestricted two-index transform. The evolution in §4
handles the shared currents and angular contacts on enlarged
registers. The nonnegative length constraints during evolution and
the coherent eigenvector conversion remain unresolved.

## 7. Absorbing the oriented correction with phase tags

In fact **all** the weighted operators in (4) admit a common
commuting dilation with quasilinear evolution. It is important
to specify the meaning of dilation. There is a weight-independent
isometry $J$ with clean quasilinear cost and a family of mutually
commuting self-adjoint operators $\widehat X_i^{R,L}$ such that
$$
             J^\dagger\widehat X_i^R J=X_i^R,\qquad
             J^\dagger\widehat X_i^L J=X_i^L.                    \tag{8}
$$
A weighted sum in the larger space can be evolved on $J$'s image
with the same asymptotic gate budget as (3), including coherent
weights. The image need not be invariant. In particular (8) is
a first-moment identity, with no assertion of matching spectral
projections or higher moments.

To prove this, separate the oscillator part of (3) into its
position and momentum parts on distinct branches of a selector.
Each part separately commutes for all choices of $u,v$, being
diagonal in a common quadrature and the angular labels. Their
compressions sum to the required currents. For contacts first
handle right weights alone. Write
$$
 B^\uparrow(u)=\sum_{i<j} u_j B_{ij},\qquad
 B^\downarrow(u)=\sum_{i<j}u_i B_{ij}.
$$
Each family commutes for all $u$, using the two opposite orders of
slots in a bucket. Both have the circuit of §4 using only contacts.
For a fixed input and an output differing by an exchange of successors
$i<j$ and any redistribution of their lengths put
$$
             d=\ell'_i-\ell_j=\ell_i-\ell'_j .
$$
The target coefficient is $u_i$ if $d<0$ and $u_j$ otherwise.
Equivalently it is
$$
 \frac{u_i+u_j}{2}+
        \frac{u_j-u_i}{2}\left(\operatorname{sgn}(d)+[d=0]\right).
                                                                    \tag{9}
$$
The first term is the average of the two contacts. The other two
use their difference, with conjugations **before** transforming
lengths into angles. Each conjugated term goes on its own branch.

**Equality.** Give each successor value $a$ an independent uniform
tag $c_a\in\mathbb Z_D$. Conjugate each contact by the diagonal
$$
     |\ell,\pi,a_{\rm closed}\rangle\longmapsto
          \exp\left(\frac{2\pi i}{D}\sum_t c_{\pi(t)}\ell_t\right)
                            |\ell,\pi,a_{\rm closed}\rangle .
$$
The output phase divided by the input phase is
$\exp(2\pi i(c_{\pi(j)}-c_{\pi(i)})d/D)$. Averaging the conjugations
therefore inserts exactly the equality test.

**Orientation.** Now give each value an independent fair bit $p_a$.
For angles $\theta,\phi$ use the diagonal
$$
       Z_{\theta,\phi}(p)=
           \exp\left(i\sum_t p_{\pi(t)}(\theta\ell_t+\phi t)\right).
$$
The phase ratio is $\exp(i(p_{\pi(j)}-p_{\pi(i)})
(\theta d+\phi(i-j)))$. Its expectation is
$(1+\cos(\theta d+\phi(i-j)))/2$. Subtract the conjugation with
$-\phi$ from the one with $\phi$. The resulting expected multiplier
is exactly
$$
                     \sin(\theta d)\sin(\phi(j-i)).
$$
Both signs can be recovered by the same discrete sine expansion,
valid for integers $|a|<D/2$,
$$
 \operatorname{sgn}(a)=
   \sum_{\substack{1\le h<D/2\\ h\ {\rm odd}}}
        \frac4D\cot(\pi h/D)\sin(2\pi h a/D).                    \tag{10}
$$
Indeed extend the sign by zero at $D/2$ on the cycle. Its sine
coefficients follow by summing a finite geometric progression
over $1,\ldots,D/2-1$. Since $j>i$, using (10) twice produces
$\operatorname{sgn}(d)$, including zero. This proves (9). Left
terms follow by inversion on the length and successor basis.

**One enlarged family.** Make each signed summand above a block
in a direct sum. Include the orientation frequencies and the random
tags in the block labels. For coefficients $a_b$ and branch
probabilities $p_b>0$, the common isometry prepares
$\sum_b\sqrt{p_b}|b\rangle$ and embeds the lengths and oscillators
as in §2. In block $b$ use the indicated conjugated generator times
$a_b/p_b$. Thus compression sums the generators with their
specified coefficients. The tags are retained, so there is no
sampling error. Inversion and the diagonal conjugations depend
only on the block and are part of the implemented evolution.
Within each block the family is commuting by construction. The
two contact orders, the two signs of $\phi$ and the two choices
of side must stay in separate blocks for this argument.

Use constant probabilities for the finitely many kinds of terms.
For each frequency select a dyadic interval in $[1,D/2)$ uniformly,
then a uniform index in that interval. Use coefficient zero at
even indices. Since the coefficient in (10) is $O(1/h)$, the
additional factor in any generator is at most $O(\log^2 D)$.
Ordinary fixed-point trigonometric arithmetic works here since
the smallest positive argument is $\pi/D$. All tags, gathers,
inversions and phases use $\widetilde O(n)$ gates. The phase
conjugations and inversion preserve the nonnegative total length
bound before the angular transform. Hence (5) holds separately
on every branch, also with the other labels as references.
This proves the gate claim in (8). The obstacle in §5 remains
applicable to the strategy of replacing a constrained generator
by one evolution of a larger system.

## Checks

The [dense reference](../../../experiments/mark_current.py) follows
ordinary arrows directly. The [tests](../../../tests/test_mark_current.py)
compare each side of (2) with permutation multiplication, check
joint commutation, and contract (3) over the full cyclic Fourier
grid for several sizes up to six total points, including three
marks and unequal weights. They also evaluate both sine sums and
the tag averages, and check the shifted two-index blocks and
probabilities (7). The enumerations are correctness checks, separate
from the gate constructions.
