# Erase the meeting point in a sparse sweep budget

The [one-mark matrix](word-mark.md#1-the-open-cycle) $M$ alone,
in either direction, has a proposed clean circuit of size
$\widetilde O(\sqrt n)$ on the sorted particle and hole lists.
This removes **all** of the $\sqrt n$ search overhead in the earlier
erasure. The ordinary character circuit and orbit conversions still
cost $\widetilde O(n)$. The result concerns one distinguished point.
In particular it does not yet give a simultaneous circuit for
$n$ points.

The idea is to recover the meeting point $x$ a few bits at a time.
At each step a compressed Laplacian knows $x$ to a useful *relative*
scale. We undo both ends of the sweep in large blocks until that
scale is one. The expensive operation to avoid is calling a smaller
copy of the entire decoder inside amplitude amplification.

## 1. A local version of the columns

Choose a length $M_0$ equal to a power of two at least $4n$ and
at most $8n$. Use sites $[-M_0/2,M_0/2)$ with the usual filled
negative sea. Let $E$ be the sum of all negative sites plus $n$.
Write $e_t$ for a site vector and use the exterior basis in
increasing site order. Start with a set $S$ of weight
$\sum_{t\in S}t=E$, with $x\in S$, $x-1\notin S$.
We fix the particle count at $M_0/2$ throughout the input and
output of the transform.

For a window $J=[a,b)$ containing $x-1,x$, put $m=b-a$, $L=x-a$,
$R=b-x$. Write $u,v$ for the normalized uniform vectors on $[a,x)$
and $[x,b)$ respectively. Use the following real orthogonal matrix
$U_J(x)$ on sites, leaving all sites outside $J$ unchanged.
$$
 e_x\mapsto u,\qquad e_{x-1}\mapsto v,\qquad
 e_t\mapsto
 \sqrt{\frac{d}{d+1}}\left(e_t-\frac1d\sum_{s\in I_t}e_s\right)
 \quad(t\in J\setminus\{x-1,x\}).
 \tag{1}
$$
Here $I_t=[t+1,x)$ for $t<x-1$ and $I_t=[x,t)$ for $t>x$,
with $d=|I_t|$. These are the usual normalized contrasts on the
two halves. Write $\psi_J(S,x)=\Gamma(U_J(x))|S\rangle$, using the
exterior lift. In particular the mode $u$ is occupied and $v$ is
empty.

For the full interval these are exactly the columns of $M$,
including signs. To see this directly, in the [inward sweeps](word-mark.md#2-two-inward-sweeps)
use the physical site bits on both sides. Order the incoming memory
first and the outgoing memory last, with memory $1-h$ on the left
and $h$ on the right. In the one-particle basis, ordered by wire,
the two gates at distance $s$ become
$$
 \begin{pmatrix}q&-p\\p&q\end{pmatrix},
 \qquad
 \begin{pmatrix}q&p\\p&-q\end{pmatrix},
 \qquad q=1/\sqrt s,\quad p=\sqrt{1-1/s}.
$$
Both fix the vacuum and have their determinant on double occupancy.
From outside to inside the memory input expands to the uniform
vector and each site to its contrast, with a minus on each left
contrast. At the last left site the input bit is zero. At the
last right site it is one and produces the occupied final memory
with sign minus, canceling the common minus of the sweeps. The
left memory started occupied. Moving its output vector from first
to last among the left factors cancels the signs of the left
contrasts. The right sequence may be taken in decreasing site
order since reversing a wedge of fixed size at both ends gives
canceling signs, after removing the last gate and its fixed bit.
The extra filled and empty tails never start a move.

## 2. A spectral label that survives trimming the interval

Let $P$ be the computational projection onto total site sum $<E$
and $c(w)$ fermion annihilation in mode $w$. With
$g=\sum_{t\in J}e_t$ set
$$
       X_J=P\,c(g)^\dagger c(g)\,P .
       \tag{2}
$$
This is a compressed simplicial down Laplacian. The
[Duval–Reiner degree formula and shifted complexes](https://doi.org/10.1090/S0002-9947-02-03082-9)
motivate looking at it. We give a direct proof here because we
need the eigenvectors and the effect of keeping arbitrary outside
occupations.

**Finite-window identity.** The columns $\psi_J(S,x)$ form an
orthonormal basis for the *interior* spectrum of $X_J$.
Their eigenvalues are $x-a$. The remaining eigenvalues belong
to $\{0,m\}$. These assertions hold separately at fixed outside
occupation and fixed particle number, for any integer $E$.

Indeed $\psi_J(S,x)$ lies in $P$. On the right each particle is
replaced by a vector supported at or below its old position.
On the left, wedge the occupied contrasts with $u$. For each
occupied $t<x-1$ subtract a suitable multiple of $u$ from its
contrast, so the resulting vector is supported on $[a,t]$.
The remaining factor $u$ is supported strictly below $x$.
Thus the site sum falls by at least one. Replacing $u$ by $v$
instead gives a vector in $1-P$, by the reversed argument. Each
left contrast is already supported at or above its old position.
Subtracting multiples of $v$ from right contrasts leaves support
at or above their old positions, and $v$ starts at $x$.
Since $g=\sqrt L\,u+\sqrt R\,v$, the two terms after applying
$c(g)^\dagger c(g)$ are $L$ times the original vector and a
multiple of the vector with that replacement. This gives (2)'s
eigenvalue. At the same $x$ orthogonality follows from (1).

For completeness fix the outside set and local particle count.
Let $d_i$ count sets in $P$ containing site $i\in J$. Swapping
$x-1$ for $x$ shows that $d_{x-1}-d_x$ is precisely the number
of allowed columns at $x$. The unrestricted
$A=c(g)^\dagger c(g)$ has $A^2=mA$. Hence
$$
 \operatorname{tr} X_J(mI-X_J)
 =\|(1-P)A P\|_F^2
 =\sum_{a\le i<j<b}(d_i-d_j)
 =\sum_{a<x<b} (x-a)(b-x)(d_{x-1}-d_x).
$$
The middle equality counts single upward exchanges crossing
the cutoff, each of squared amplitude one. The known columns
saturate this trace and $0\le X_J\le mI$. This proves the identity.
In the full interval the input corners lie in its central half
and the columns span the entire desired output by the unitarity
of $M$.

## 3. Extending the window in a single block

Suppose $T$ consists of $d\le 2m$ new sites just left of $J$.
Order $T$ first, then $J$, using fermionic permutations if
needed. Other outside sites are spectators. On the new sites
and one auxiliary last mode $*$ use a matrix $V(l)$ for any
positive real $l$. It sends $*$ to
$$
      \frac{\sum_{t\in T}e_t+\sqrt l\,e_*}{\sqrt{l+d}} ,
$$
and each $e_t$ to
$$
 \sqrt{\frac{l+j}{l+j+1}}\left(e_t-
 \frac{\sum_{t<s<a}e_s+\sqrt l\,e_*}{l+j}\right),
 \qquad j=a-1-t .
 \tag{3}
$$
This is orthogonal, by taking the inner products or by the chain
below. For $l=L$ and $*=u$ it implements (1)'s change from $J$ to
$T\cup J$. The contrasts already in the old window stay fixed.

Write $V_{ij}(l)=\langle i_*|\Gamma(V(l))|j_*\rangle$ for the
blocks on the external sites, with the auxiliary occupation indicated.
Since $u$ is occupied, the action on a column is exactly
$$
 \left[V_{11}(L)\otimes I+
       V_{01}(L)\otimes c(g)/\sqrt L\right]\psi_J(S,x)
     =\psi_{T\cup J}(S,x).
 \tag{4}
$$
Here the tensor factors are ordinary in the displayed block order,
so $c(g)$ in the second factor is the annihilator **local to $J$**.
The even product in (2) is unchanged by this convention.
Indeed one may write the old local vector with $u$ wedged first.
The second term removes it. Crucially $c(u)$ on this vector is
$c(g)/\sqrt L$ because $v$ is empty. Thus the annihilation operation
itself needs **no access to the unknown cutoff $x$**.

For a right extension, order $T$ from farthest to nearest and place
it first by a fermionic permutation, undoing this ordering afterward.
Use (3) reflected with $*=v$ and $l=R$. The action is
$$
        V_{00}(R)\otimes I+V_{10}(R)\otimes c(g)^\dagger/\sqrt R .
 \tag{5}
$$
Now $v$ is empty and $u$ is occupied, giving the creation identity.
In (4) and (5) the signs are fixed by keeping $*$ last among the
extended modes and the old special mode first within $J$.

## 4. Smooth control at fixed relative resolution

Equations (4) and (5) only need matrix functions of $z=X_J/m$
which are smooth away from $0,1$. In using these expressions
the spectral control always acts **on the right**, before the
other operators. In particular the new sites can affect the
total energy test in $P$. No commutation with it is assumed.

Take a smooth cutoff $w(z)$ equal to one on $[1/8,7/8]$ and zero
outside $(1/16,15/16)$. Multiply both terms by $w$. For example,
the first term of (4) means
$$
 \sum_{\xi\in\operatorname{spec}(X_J/m)}
       \left(w(\xi)V_{11}(m\xi)\otimes I\right)\Pi_\xi ,
 \qquad \Pi_\xi=[X_J/m=\xi].
 \tag{6}
$$
Set products with zero cutoff to zero. In the second term use
$w(\xi)V_{01}(m\xi)/\sqrt{\xi}$ tensored with $c(g)/\sqrt m$.
The right extension uses $1-\xi$ in the analogous places.
Call the resulting operator $B$. By §2 and (4)–(5), it is the
extension isometry times $w$ on the entire interior spectrum and
zero at the endpoints. Images at different $x$ and on different
sets $S$ stay orthogonal, by §2 on the enlarged interval. Thus
$B^\dagger B=w(X_J/m)^2$. **Both** directions on the central
band are singular-value-one maps. No test for the edge of the
band is required.

### Interpolating the exterior lifts

We detail the cost because an interpolation estimate proportional
to the particle count would spoil the bound. For $1/16\le z\le15/16$
the one-particle $V(mz)$ has an analytic continuation to a complex
disk of constant radius about $z$. In this disk its derivative in
the trace norm satisfies
$$
                \|\partial_z V(mz)\|_1=O(\log(2m)).
 \tag{7}
$$
Indeed the diagonals have derivatives $O(1/m)$ except for the
one distinguished entry of size $O(1)$. The distinguished row
and column have entries with derivatives $O(1/\sqrt m)$.
The rest is a strict triangular matrix of ones times a diagonal
of derivatives of size $O(1/m)$. Split this triangle at the most
significant differing bit. Each level consists of rank-one squares
with sum of side lengths $O(m)$, hence has trace norm $O(m)$
before multiplication by the diagonal.

In a complex disk of radius $c/\log(2m)$ the change of $V$ from
the real center has trace norm $O(1)$. For an orthogonal $V_0$
and perturbation $D$,
$$
 \|\Gamma(V_0+D)\|=\prod_i \max(1,\sigma_i(V_0+D))
 \le\prod_i(1+\sigma_i(D))\le e^{\|D\|_1}.
$$
The singular-value bound follows by approximating $D$ by its
largest $i-1$ singular terms. The exterior matrix is analytic
since its entries are minors. Cauchy estimates now give bounds
$C(C\log(2m))^k k!$ for every $k$th derivative on the real band,
also for the indicated subblocks.

For precision $\delta$, all needed functions of $z$ therefore
have Chebyshev interpolants with degree
$\mathrm{polylog}(2m/\delta)$ to operator error $\delta$.
Here are details specifying the cutoff and the estimate. Use
$h(t)=\exp(-1/t)$ on $t>0$ and zero elsewhere and form the step
$s(t)=h(t)/(h(t)+h(1-t))$. Rescale and multiply steps to obtain
$w$. For the branch rotations below use sine and cosine of
$\pi s/2$. On fixed compact intervals these functions have
derivatives bounded by $C^{k+1}(k!)^2$. For $h$ this follows
from Cauchy's estimate on a disk of radius $t/2$, optimizing
$t^{-k}e^{-c/t}$, and for the reciprocal the denominator is
bounded below. More explicitly, the Taylor coefficients in
absolute value divided by $k!$ once more have a geometric bound
under products and analytic composition, by the power-series
majorant and $\prod_i k_i!\le(\sum_i k_i)!$. For composition
with an analytic inner function, use the number of compositions
of $k$ and $j!\le k!$ for outer derivative order $j\le k$.
Consequently after $z=(1+\cos\theta)/2$, the matrix derivatives
of order $k$ have norms bounded by
$C(C\log(2m))^k(k!)^2$. Integrating by parts $k$ times gives
Fourier coefficients of norm $O(\exp(-c\sqrt{j/\log(2m)}))$
at frequency $j$, by taking $k$ of order
$\sqrt{j/\log(2m)}$. Aliasing on an equispaced cosine grid
costs at most twice the tail in operator norm.

Use grid *samples* of these functions in the cosine interpolation
formula. Each Chebyshev coefficient is a sum of sample matrices
with explicit scalar weights of absolute sum at most two.
In (6) use the resulting terms in the order
$$
         (\text{sample matrix}\otimes\text{fixed local operator})
                           \ T_j(2X_J/m-I).
 \tag{8}
$$
A uniform interpolation error of $\delta$ costs at most
$\sqrt{m+1}\,\delta$ here, by orthogonality of the input spectral
spaces and Cauchy–Schwarz. We can thus use inverse-polynomially
smaller $\delta$ with only polylogarithmic cost. This avoids
assuming that matrix-valued functions on the left commute with
the spectral projectors. There are only polylogarithmically many
indices and samples. Evaluating step functions near an endpoint
can return zero for $h$ whenever $1/t$ is above the requested
logarithmic precision threshold.

## 5. Sparse gate implementation

Use the [rank sweep](word-mark.md#3-a-sparse-implementation-of-a-whole-sweep)
on sorted lists. The following calls all cost
$\widetilde O(\sqrt n)$, with no site-addressed memory oracle.

* For (3) bring the last mode to the front with its fermionic
  permutation sign. Sweep away from that end with the two-mode
  matrices
  $$
        \begin{pmatrix}q&p\\p&-q\end{pmatrix},
        \quad q=1/\sqrt{l+j+1},\quad p=\sqrt{1-q^2},
  $$
  in decreasing $j$ from $d-1$ to zero. The second output feeds
  the next gate. The memory column telescopes to the stated
  weighted uniform vector, and each site's remaining amplitude
  propagates with the minus in (3). Use the exterior determinant
  on double occupancy. The telescoping squared masses of
  [equations (6)–(7)](word-mark.md#3-a-sparse-implementation-of-a-whole-sweep)
  only require that the distance parameter decrease by one.
  Thus they work for positive fractional $l$ too. At grid
  samples one may round $l$ to a positive dyadic of polynomial
  bit precision in $\log(2n/\epsilon)$ using (7). Skip samples
  with zero cutoff. The blocks $V_{ij}$ just fix input and
  successful output occupations of the extra mode.
* With $l=1$ and $m-1$ other sites the same chain sends one
  site to the normalized uniform vector of $J$. By conjugation
  this implements the mode occupation test and the annihilation
  or creation block for $c(g)/\sqrt m$ or its adjoint. A
  single-site fermionic operation includes the prefix parity
  within $J$. All permutations across the outside blocks use
  their occupation counts. Interval reversals use the parity of
  the number of occupied pairs.
* To obtain a Hermitian unitary block for $2X_J/m-I$, let $Q$
  be the normalized uniform mode occupation projector, so
  $X_J/m=PQP$. Compute the cutoff predicate $P$ in a bit,
  apply $2Q-I$ on success and $-I$ otherwise, then undo the
  predicate computation. This Hermitian involution compresses
  to $2PQP-I$ on a zero bit. Alternating with reflection in
  that zero bit $j$ times gives the Chebyshev block in (8),
  by the two-dimensional rotation on each eigenvector and its
  orthogonal residual. The predicate itself uses the site sum
  from the short lists.

For clarity about list capacities, each chain splits at the
sea edge and has just one passing memory. On a segment entirely
on one side, particle number or hole number including memory
is conserved. Complementing both wires on a filled segment and
dividing by the vacuum phase merely changes the fixed signs in
the rank formula. A whole chain changes the number of rare sites
by at most a constant. The same holds for its inverse. Reorder
intervals as lists in their own coordinate convention, so even a
reversal moves no macroscopic filled block across the sea in the
encoding. Empty-site padding, compaction and splitting cost one
sort per segment. In particular the exterior lifts and their
adjoints are sparse circuits on superpositions, even when $x$
is unknown.

Combine (8) by linear combination of unitary blocks with a public
polylogarithmic normalization $A_0$. For example use a uniform
selector on degree, sample and term, attenuating each term by
its explicit scalar relative to a common bound. The normalized
mode operations and exterior subblocks have norm at most one.
Scalar factors including $1/\sqrt z$ are bounded on the support.
Keep orthogonal failure flags throughout each product. The
resulting successful block differs from $B/A_0$ by the stated
interpolation and arithmetic errors. Use the
[scaled-isometry rotation](word-mark.md#3-a-sparse-implementation-of-a-whole-sweep)
with $O(A_0)$ calls and clean-ancilla reflections. The ideal
singular value $1/A_0$ is first attenuated to
$\sin(\pi/(4q+2))$ for a common $q=O(A_0)$. On central inputs
the resulting circuit realizes the extension, and on central
outputs its adjoint removes the block.

One error detail matters here. For a success block within
$\eta$ of the ideal scaled block, on a unit vector of a central
singular pair the actual forward and adjoint successful images
each differ by at most $\eta$ from the prescribed scaled pair.
The two reflections of amplitude amplification therefore follow
the ideal rotation up to $O(q\eta)$ vector error. For instance,
use the span of the actual prepared vector and the desired
successful vector. Their overlap is the prescribed sine up to
$\eta$, and reflecting either vector about the other success
subspace gives the ideal two-term combination up to $2\eta$
by the forward or adjoint estimate. The coefficients of the
ideal rotation in this pair stay bounded when the attenuated
sine is at most $1/2$. More explicitly, let $a=U|{\rm in}\rangle$
for the actual attenuated preparation, $b=|{\rm out}\rangle$
the desired clean vector, and $s$ the attenuated sine. Write
$D$ for the clean input projection and $F$ for the successful
output projection. Then
$$
 \|Fa-sb\|\le\eta,\qquad
 \|UDU^\dagger b-sa\|\le\eta.
$$
The other two projected vectors are exactly $Fb=b$ and
$UDU^\dagger a=a$. In the exact rotation the intermediate
vectors have coefficient norms at most $(1-s)^{-1/2}$ in the
pair $a,b$ by its ideal Gram matrix. Substituting these same
coefficients into the actual recursion adds $O(\eta)$ per
reflection, with earlier errors transported by unitaries.
This argument only needs the two block estimates on the ideal
pair and applies with spectators.

List widths need cover only the polylogarithmically many chains
of a *single* linear-combination call and its adjoint for those
estimates. Allow independent particle and hole counts during the
creation and annihilation blocks, including temporary charge
$\pm1$. On valid endpoint columns both lists have length
$O(\sqrt n)$ since the total site sum is below $E$ at fixed charge.
Choose additional polylogarithmic padding for the chains. One
can implement the sparse calls arbitrarily on overflow, reversibly
flagging invalid inputs. For the successful block and its adjoint
each contributing product acts on bounded lists by the preceding
count. Failed branches need no promise in the reflection argument.
Elementary synthesis errors can equivalently be charged by a
hybrid on the whole unitary gate sequence.

## 6. Reading the point with overlapping windows

Start in a full-interval column $\psi_J(S,x)$ with
$z=(x-a)/m\in[1/4,3/4]$. When $m\ge8$, consider three half-size
windows whose left endpoints are
$$
             a+m/8,\qquad a+m/4,\qquad a+3m/8.
$$
Their central halves in parent coordinates are
$[1/4,1/2]$, $[3/8,5/8]$, $[1/2,3/4]$.
Use a coherent three-way branch with amplitudes
$$
       \cos\theta_0,\quad
       \sin\theta_0\cos\theta_1,\quad
       \sin\theta_0\sin\theta_1,
$$
where $\theta_0,\theta_1$ increase smoothly from zero to
$\pi/2$ on $[3/8,1/2]$ and $[1/2,5/8]$ respectively, using the
step in §4. This is a function of $X_J/m$ implemented by
the scalar case of (8) and the same amplification. Its three
squared amplitudes sum to one for every spectral value.
In every nonzero branch $x$ is central in the child.

Apply the adjoints of §5's extensions to trim the two outer
blocks. In the corresponding forward extensions from child to
parent each intermediate distance from $x$ to either endpoint
is at least $m/8$ and the intermediate length is at most $m$.
Thus both extensions have cutoff one on the required columns.
The result is exactly the child column with the original
occupation of $S$ on all outside sites in the ideal description.
The energy predicate at each step always uses the **full**
set of sites.

After $O(\log n)$ steps a window of length four remains.
Pack these sites, including their actual occupations, by
a sorted join. On this constant space undo (1) and write $x$
using the finite-window eigenbasis with the outside energy
as a parameter. There are only constantly many relevant
local subset sums after subtracting $a$ times the local
particle count. Now the entire set is $S$. All branch
amplitudes depend only on $x$ and the ancestor choices,
so reverse the branch preparations from the bottom up by
ordinary rotations controlled by this explicit $x$.

The constructed direction takes $M|\lambda,x\rangle$ to
$|\lambda,x\rangle$. Reverse for the erasure direction. Each
level has one branch preparation and two extensions, with
polylogarithmic normalization **within** each. No earlier
level is queried by any later amplification. Taking the
interpolation and synthesis errors inverse-polynomially small
in $n/\epsilon$ suffices by the estimates above and telescoping
over levels on the ideal columns, also for arbitrary superpositions.
The resulting total bound is $\widetilde O(\sqrt n)$ elementary
gates.

**Length-sensitive version.** A public promise of Durfee size
at most $k$ on the input side of either direction reduces the
bound to $\widetilde O(k+1)$ on correspondingly padded lists.
The full columns are supported on diagrams whose Durfee size
differs from that of $S$ by at most one, since a strip has at
most one cell of content zero. The same holds for each local
column. Its two memory sweeps are restricted to the window
and (3) of the
[strip description](word-mark.md#2-two-inward-sweeps) applies
with the moving bits zero at the two outer boundaries. Summing
the occupation change over nonnegative sites gives $-h_0$.
Thus even for a
promise on the $\nu$ side the ideal columns encountered have
Durfee size at most $k+2$. Use that bound in the padding
argument of §5.

The circuit still pays for the sparse occupation lists at every
mark, and a many-mark generalization must also account for the
permutation of the marks and two skew paths.

## 7. Checks

The [finite reference](../../../experiments/mark_erase.py)
and [tests](../../../tests/test_mark_erase.py) compare exterior
columns with the original sweeps, check the entire interior
spectrum at small arbitrary cutoffs, and test both block
extensions with superpositions over the allowed occupations.
These checks use dense matrices and do not benchmark the
asymptotic implementation.
