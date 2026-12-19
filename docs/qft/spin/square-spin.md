# A second Clifford action and a collective transfer for square inputs

**Conditional circuit reduction, 19 December 2026.** The
[mixed-spin construction](mixed-spin.md) used two homogeneous basis
changes. For square padding the first one can be replaced by a
Clifford selector on a shifted diagram. The selector also gives
a way to transfer the relevant factor of the hidden copy register
into accessible qubits, independent of the copy basis in the second map.
The [rectangular extension](rectangle-spin.md) handles a nonzero
last content and the additional orientation sign.

Let $p$ be even, $m=p^2$, $R=(p^p)$ and
$\beta=(2p-1,2p-3,\ldots,1)$. Take $k=2p$, $N=k(k+1)/2$,
with $\delta=(k,k-1,\ldots,1)$ shifted and $\Delta$ ordinary.
Use the [redundant shifted convention](mixed-spin.md#2-a-prefix-compatible-shifted-convention)
$V_\sigma$ and basic spins $A$. Two circuit hypotheses suffice.

1. Supply the **staircase map only**, the unitary
   $B_\Delta:A_N\otimes V_\delta\to[\Delta]\otimes\mathbb C^{2^k}$
   from the earlier construction and its inverse. Allow any
   intertwining copy gauge.
2. Supply fixed exchanges of two terminal blocks on the shifted
   tableau and spin of $V_\beta$. The cost required is quasilinear
   in the exchanged length, including for short suffixes. A fixed
   projective phase is harmless when paired with the adjoint.

At quasilinear cost for these hypotheses, the construction gives a
quasilinear **one-sided** converter
$[R]\otimes\overline A_m\to V_\beta\otimes{\rm work}$ with its
inverse on the image. It also gives controlled ordinary Young action
on inputs padded to $R$. Together they suffice for the
[balanced-sector QFT](spin-window.md) with its other preparation
hypotheses. Neither large circuit hypothesis is implemented here.
A long row can still force quadratic square padding. In particular
the construction does not bound the cost of an unrestricted QFT
by a quasilinear function.

## 1. A Clifford algebra on the shifted diagram

Write $T_i$ for the shifted generators on $V_\beta$. For each even
$x=0,2,\ldots,2p-2$ let $P_x$ test whether label $m$ ends on shifted
content $x$. Put $q_x=x(x+1)/2$. Take real unit vectors $b_x$ in
$\mathbb R^p$ with
$$
 b_x\cdot b_y=-\frac{q_x+q_y}{(q_x-q_y)^2-q_x-q_y}\quad(x\ne y).
$$
The [frame construction](square-frame.md) proves positive definiteness
and gives a sparse implementation with an exact comparison frame.
On a fresh spin $W$ of dimension $w=2^{p/2}$ use $p$ Hermitian
Majoranas $\Gamma_a$ and write $G_x=\Gamma(b_x)$. Define
$$
 D_m=\sum_x P_x\otimes G_x,\qquad
 D_i=(T(g)\otimes I)D_m(T(g)^\dagger\otimes I),\quad g(m)=i.
$$
The second definition is unambiguous since $P_x$ commutes with
the first $m-1$ letters and lift phases cancel. The $D_i$ are
covariant Hermitian involutions. They anticommute in pairs.

Indeed removing a terminal box leaves no new removable corner.
All pairs of distinct original corners occur in both orders. On
the two orders of $x,y$, write $t=T_{m-1}$, $D=D_m$. The two
diagonal blocks of $t$ have squared norm
$a^2=(q_x+q_y)/(q_x-q_y)^2$ and square to $a^2I$. Its off-diagonal
blocks are $\sqrt{1-a^2}$ times the same unitary. All these blocks
commute with $G_x,G_y$ since the latter act on a separate spin.
The off-diagonal block of $tDt$ is a common operator times
$G_x-G_y$ by $t^2=I$. Its anticommutator with $D$ vanishes there
since $G_x^2=G_y^2$. On the diagonal the anticommutator is
$2(a^2+(1-a^2)b_x\cdot b_y)I=0$. Covariance gives every pair.

In what follows a **selector** applies the ordered product of
$D_i$ for an arbitrary coherent binary mask. The terminal exchange
assumption gives this operation in $\widetilde O(m)$ gates by
[the sparse routing argument](square-frame.md#4-shifted-terminal-routing).
The circuit uses no assumption of unit-time memory access.

## 2. The remaining ordinary representation has to be square

For any even number of axes $d_i$ let
$\Pi_d=\mathrm i^{m/2}\prod_i d_i$ and
$S_i(d)=\mathrm i\Pi_d(d_i-d_{i+1})/\sqrt2$.
These lifts act by adjacent exchanges of axes. Factor the abstract
Clifford algebra of the $D_i$ as a full matrix algebra on a spin
$B$ with an idle factor. Covariance implies
$$
 T_i\otimes I_W = S_i(D) Z_i .
$$
The $Z_i$ commute with every $D_j$. They satisfy the ordinary
symmetric group relations because the two projective signs cancel.
This factorization is used in the proof only.

Let $L_1=0$ and $L_{r+1}=T_r-T_rL_rT_r$ be the shifted
Jucys–Murphy operators, extended by identity on $W$. Expanding
the recurrence, using the sign change of $\Pi_D$ under a swap, gives
$$
 L_m=\frac{\mathrm i\Pi_D}{\sqrt2}
          \sum_{j<m}(D_j-D_m)Z((j\,m)).
$$
On the other hand, in the shifted tableau basis $L_m$ acts by
$\sqrt{q_x}\gamma_m$ at terminal content $x$. It commutes with
$D_m$. The commutator of the display with $D_m$ is
$-\mathrm i\sqrt2\Pi_D\sum_{j<m}Z((j\,m))$. Thus the last
ordinary Jucys–Murphy operator vanishes on $Z$. Every removable
corner of every constituent has content zero. There can only be
one corner and the rectangle must be square. Consequently
$$
 V_\beta\otimes W \simeq B\otimes[R]\otimes L
$$
where $L$ is a trivial multiplicity. In fact $\dim L=w$ by the
[shifted and ordinary dimensions](mixed-spin.md#1-the-two-maps).
Cancel $w$ copies on both sides to get the abstract projective
equivalence $V_\beta\simeq A_m\otimes[R]$. Thus for the square
the construction also recovers the homogeneous character identity.
Cancellation here only compares multiplicities. It gives no
algorithm for stripping off the spectator.

## 3. A collective Hamiltonian on an unknown copy space

Take the **conjugate** basic spin on register $A$, with axes
$\bar\gamma_i$. On $A\otimes V_\beta\otimes W$ set
$$
 Z_i^{\rm pair}=\bar\gamma_i\otimes D_i,\qquad
 H=\sum_{i=1}^m Z_i^{\rm pair}.
$$
These pair observables commute, and $H$ commutes with the ordinary
action $\overline S\otimes T\otimes I_W$. In the factorization of
§2 the joint all-positive subspace is the spin Bell pair on $A,B$
times $[R]\otimes L$. In particular it is inside the ordinary
$R$ isotype. Denote the latter by $[R]\otimes K\otimes W$, with
$K$ the copy space before adjoining $W$. No choice of basis of
$K$ is provided to the circuit.

**Multiplicity by energy.** The eigenspace at $m-2r$ transforms
as $\bigwedge^r\mathbb C^m\otimes[R]\otimes L$. To see this, apply
all ordered $r$-fold products of the $D_i$ to the spin Bell pair.
Over all masks they give a Hilbert–Schmidt orthogonal operator
basis. For even $r$ the negative joint labels are the mask itself.
For odd $r$ they are its complement. Use the complementary mask
for odd $r$, which gives the exterior representation in degree $m-r$.
This degree is sign times degree $r$, and $[R]$ is self-transpose,
so the stated isomorphism holds. Equivalently one may label the
joint eigenvectors by the negative set from the outset and include
the sign twist on the square carrier.

The multiplicity of $[R]$ in
$\bigwedge^r\mathbb C^m\otimes[R]$ is the number of self-transpose
subdiagrams of size $r$ in $R$. Indeed the exterior power is
induced from sign times trivial on $S_r\times S_{m-r}$.
The rectangle restricts without multiplicity to pairs
$(\mu,\mu^c)$, where the second diagram is the rotated complement.
This follows by duality against the determinant power in the
$GL_p$ tensor product rule. Twisting the first factor transposes
$\mu$ and the second forces the same $\mu$. Self-transpose diagrams
in the square correspond to subsets of the odd diagonal hook lengths
$1,3,\ldots,2p-1$. Hence the multiplicity polynomial is
$$
 \sum_{r=0}^m z^r\,{\rm mult}_R(H=m-2r)
          =(\dim L)\prod_{\ell=1}^p(1+z^{2\ell-1}).            \tag{1}
$$
In particular $\dim K=w\dim L$.

**The other set of axes.** Write $E$ for the $R$ projector in
$A\otimes V_\beta$. All $m$ summands of $H$ have the same
compression there, since conjugation by the group permutes them
and the terminal term commutes with $S_{m-1}$ on an irreducible
restriction of $[R]$. More explicitly
$$
 E(I\otimes P_x)E=p_x I,\qquad
 E(\bar\gamma_m\otimes P_x)E=I_R\otimes M_x,\qquad
 \|M_x\|\le p_x,\qquad p_x=\frac{g^{\beta-\square_x}}{g^\beta}.
                                                               \tag{2}
$$
Here and below a compression acts on the indicated range.
The first two operators are scalar on the carrier by this same
restriction. To see the first is scalar on the copies too, average
$P_x$ under the shifted action. The average is scalar even with the
redundant axes. Indeed any operator commuting with all $T_i$
commutes with the $L_j^2$ and is block diagonal in the shifted
tableau label. Its spin blocks have the same trace, since each
legal adjacent swap has an invertible off-diagonal block and the
linear extensions are connected by such swaps. Its trace pairing
with $P_x$ therefore equals its pairing with $p_x I$ by counting
shifted paths. This proves the scalar average by orthogonal
projection onto the commutant. On the square compression the
average changes nothing, since it is already scalar on the
carrier. The norm estimate
follows by compressing the two order inequalities against
$I\otimes P_x$.

Put $N_x=M_x/p_x$. Restricted to this isotype,
$$
                    H=m\sum_x p_x N_x\otimes G_x .             \tag{3}
$$
On any vector of eigenvalue $m$ each Hermitian contraction
$N_x\otimes G_x$ attains expectation one. Suppress the carrier
and write this vector as a matrix $F:W^*\to K$. Then
$N_xF=F G_x^T$. For any two such vectors $F,F'$,
$F^\dagger F'$ commutes with all $G_x^T$, hence is scalar because
the $b_x$ span and $W$ is irreducible. An orthonormal basis at the
top gives $\dim L$ isometries $\sqrt w F$ with orthogonal ranges.
By (1) they fill $K$. Thus on $K$ the $N_x$ are exactly
$\Gamma(b_x)^T\otimes I_L$ in some common basis. We never have
to learn that basis.

There is also a direct check on a terminal projection. For $v$ on
the isotype, the overlap of $(\bar\gamma_m\otimes P_x)v$ with
$(I\otimes P_x)(I_R\otimes N_x)v$ is $p_x\|v\|^2$ by (2) and
$N_x^2=I$. Each squared norm is the same number. The two vectors
therefore agree exactly. This specifies what the last spin axis
does on each branch, without access to a copy label.

Diagonalize the public real symmetric matrix
$$
                    M=m\sum_x p_x b_x b_x^T.
$$
In orthonormal directions $u_\ell$ with positive eigenvalues
$h_\ell$, put $W_\ell=\Gamma(u_\ell)$ and let $K_\ell$ be the
corresponding transposed axes in $K$. We have
$$
 H=\sum_\ell h_\ell K_\ell W_\ell,\qquad
                  h_\ell=2\ell-1 \quad\text{in increasing order}.       \tag{4}
$$
Indeed the $p$ commuting products have every sign pattern with
multiplicity $\dim L$ on the copies, by the Bell basis. Flipping
one sign from the maximum $m$ gives $m-2h_\ell$, so each $h_\ell$
is a positive integer. Now (1) gives
$\prod_\ell(1+z^{h_\ell})=\prod_\ell(1+z^{2\ell-1})$.
The least positive power and its coefficient recover the least
factor and its multiplicity. Cancel and repeat. This proves (4)
without a conditioning assumption on the hidden copy basis.

## 4. Transfer all the copy axes at once

On the full physical space set
$$
 P=e^{\mathrm i\pi H/2}=\prod_{i=1}^m Z_i^{\rm pair},\qquad
 U=e^{\mathrm i\pi P/4}e^{\mathrm i\pi H/4}.
$$
Here $4\mid m$. To implement $U$, compute all simultaneous eigenvalue
bits of the commuting pair operators by a Walsh sandwich. One selector
for $D_i$ and the explicit conjugate Clifford monomial on $A$ apply
the controlled product. From the bits one obtains $H$ modulo eight
and $P$ by a reversible count. Phase them and undo the sandwich.
Thus **two** selector calls including the adjoint implement $U$.
In particular the protocol never pays once per hidden direction.

On the $R$ isotype put $Z_\ell'=K_\ell W_\ell$. Then
$P=\prod_\ell Z_\ell'$ since $\sum h_\ell=m$.
$W_\ell$ anticommutes with all $Z_j'$ except $Z_\ell'$.
It also anticommutes with $P$, as $p$ is even. Equation (4) gives
$$
 e^{\mathrm i\pi H/4}W_\ell e^{-\mathrm i\pi H/4}
   = \mathrm i^{m-h_\ell}P K_\ell,\qquad
 U W_\ell U^\dagger=(-1)^{\ell-1}K_\ell .                     \tag{5}
$$
The second rotation removes the parity string. Without it the first
rotation does not transport a local operator to the other factor.

In fact $U$ is also a swap of the large spin algebras on the
**whole** space. Apply the same calculation to the $m$ original
pairs with every frequency one. It gives
$U\bar\gamma_i U^\dagger=D_i$ and $U D_i U^\dagger=\bar\gamma_i$.
Thus up to a single constant phase $U$ is the spin swap with a
fixed axis conjugation on each side. It acts only on $A,B$.
The special feature of the square is that the same operation
exchanges the much smaller copy algebras when restricted to its
isotype. Consequently a direct implementation of this **one fixed
unitary**, with no mask register, also suffices for §5. It can be
used for the last spin insertion with public sign corrections.

Conversely a full-space circuit for this fixed $U$ gives any
coherent ordered selector with two calls. Conjugate the explicit
product $\prod_{i\in J}\bar\gamma_i$ on an auxiliary spin by $U$.
The result is $I_A\otimes\prod_{i\in J}D_i$ on each mask $J$, so
the auxiliary spin returns exactly. Use the same product order on
both sides, including the phases of the explicit monomial. Each
controlled explicit axis has logarithmic cost in partial-parity
coordinates. Thus searching for the fixed swap and for the joint
selector are equivalent up to constant calls and quasilinear work.
This converse requires both swap directions on the full space.

The spectator $W$ is fresh. Prepare it and one other copy $W'$
in the unique joint eigenstate
$$
 (-1)^{\ell-1} W_\ell W'_\ell=+1
                      \qquad (1\le\ell\le p).
$$
For an explicit preparation start with the ordinary Bell pair, which
matches **conjugate** axes on the first half to ordinary axes on the
second. Conjugating the first half by a known Clifford monomial
undoes the conjugation signs of the Jordan–Wigner axes. Conjugation
by a second monomial in the orthonormal $u_\ell$ directions supplies
the alternating signs. Any sign pattern on an even number of axes is
available since the mask map $L\mapsto L+|L|\mathbf1$ over binary
vectors is its own inverse. The orthogonal change of axes needs
$O(p^2)$ adjacent plane rotations and at most one reflection.

Apply $U$ once and swap $W$ with $W'$. By (5) every incoming stabilizer becomes
$K_\ell W_\ell$. Thus the resulting state has $H=m$ exactly, with
no projection onto a rare spin state. The previous copy information
has moved into $W'$. The representation on the square carrier
has been preserved even if the original copies were entangled with
a reference. All operations here commute with the group action and
are reversible. Only the $p/2$ qubits of $K$ involved in (4) were
replaced. The factor $L$ is untouched.

## 5. Obtaining the square converter

Start from an arbitrary ordinary $[R]$ vector. Complete its tableau
to $\Delta$ by a deterministic row-order suffix, fix the spectator
of $B_\Delta$, and apply $B_\Delta^\dagger$. This is an intertwining
isometry on the first $m$ letters. Restricted to those letters,
the basic lift on $N$ axes is the $m$-axis lift times the parity
of the tail. Normalize it to the conjugate basic lift on $A$.
For $4\mid m$, conjugating by the product of the odd axes maps
$S_i$ to $\overline S_i$, because the parity matrix is real and
the even Jordan–Wigner axes are imaginary. A further conjugation
by spin parity flips the lift sign if the tail parity is negative.
The tail is retained, so the operation works coherently.

In the shifted factor the prefix tableau and first $m$ spin axes
use exactly the shifted convention of $V_\sigma$. All tails are
multiplicities. Only $\sigma=\beta$ is possible. Indeed, if
$[R]$ occurs in $\overline A_m\otimes V_\sigma$, tensor reciprocity
puts a spin constituent of $V_\sigma$ in $A_m\otimes[R]$.
Section 2 identifies this last representation with $V_\beta$.
Two different shifted shapes have disjoint joint spectra for the
$L_j^2$, since the content sequence recovers the entire shifted
path. Thus the physical registers are in the exact
isotype used in §3, with no need to resolve or prepare its copies.

Apply §4 and use the same $U$ a second time with the supplied
spin $Y$ in place of $A$. First apply spin parity on $Y$.
This changes its input lift $\overline S_i$ to $-\overline S_i$,
which equals $S_i(\bar\gamma)$ since $4\mid m$. Under $U$ this
becomes $S_i(D)$, exactly the lift required on $B$. Before this
second transfer $A,B$ are in the invariant spin Bell state.
After it $A,Y$ are idle, stabilized by every
$\bar\gamma_i^A\bar\gamma_i^Y$. This is a known Bell state with
conjugation signs that can be removed as in §4.
The active output is precisely $V_\beta\otimes W$ transforming by
$T\otimes I$, with the other fields serving as copies. The Bell pair
can be erased. Copy work persists until the physical inverse, as
allowed by [one-sided extraction](../reductions/one-sided.md).

This uses one inverse staircase converter and **two calls to the
same fixed unitary** $U$, or **four** selectors in total. Padding
an input of side at most $p$ to $R$ and using this one-sided map
in [the original three steps](mixed-spin.md#3-a-hook-coupling-without-a-separate-terminal-exchange)
costs one additional forward staircase converter. The second spin
and shifted prefix use their usual deterministic pads. Since
$\beta\subseteq\delta$, all added suffixes exist. The result is
a one-sided exterior coupling with a clean inverse on its image.

## 6. Action, uniformity and remaining hypotheses

To act on the square by a controlled permutation, append a fixed
auxiliary spin and use the one-sided converter. Act on $V_\beta$
by the corresponding projective word and undo the converter.
On its input variables the effect is the ordinary action times
the conjugate basic word. Undo the latter physically. In particular
the projective signs must agree before cancellation.

One can make the phase convention explicit. Run the
[terminal switch network](spin-window.md#1-fixed-terminal-exchanges-give-arbitrary-permutations)
on the shifted coordinates. The lengths here can be made powers
of two by choosing $p$ a power of two. Each data-dependent gate
is a local shifted generator. The fixed half turns appear in
conjugating pairs or in a gather followed by its inverse. Choose
a reference word for each fixed turn and implement its matching
basic lift on the extra spin, using its adjoint for the reversed
turn. Any common phase discrepancy of a fixed physical turn
cancels across its two calls. On the basic spin one can implement
a fixed permutation up to a scalar by an orthogonal axis permutation,
using a sorting network of plane rotations with axis sign corrections.
Equivalently use a fermionic permutation on paired modes with
individual axis exchanges implemented by Majorana differences
and the parity involution. With a binary tree storing occupation
parities, one Majorana and an arbitrary axis exchange each cost
$O(\log m)$ gates. A fixed length-$b$ permutation needs at most
$b-1$ arbitrary exchanges, and the scalar cancels as above.
The controlled adjacent lifts use the actual specified generators.
For a layer of shifted switches on the last $b$ labels, retain
the total occupation parity of the shifted spin. Each selected
shifted generator flips it since that generator is odd. A fixed
exchange changes it by its public permutation parity. Compute the
parity before the last $b$ axes from the total and a scan of
the suffix qubits, taking the whole boundary qubit if needed.
It is invariant through the layer. Inside the suffix store the
occupations in reversible partial-parity coordinates, in which
reading a prefix and flipping a single occupation each involve
logarithmically many bits. Convert back before any fixed exchange.
Recompute the unchanged exterior parity to clear it, and clear
the global parity against the resulting spin at the end. This
costs $\widetilde O(b)$ per switch layer.

Running the basic word in reverse after the inverse converter
therefore cancels even relative phases between switch settings.
Restriction back to the original prefix removes the ordinary pad.

The public data include the matrix $M$ of §3. For
$a=x+1\in\{1,3,\ldots,2p-1\}$ the shifted hook ratio gives
$$
 m p_x=a\prod_{b\ne a}
     \frac{(a-1-b)(a+b)}{(a-b)(a-1+b)}
$$
over the other odd lengths. The Gram bound in the frame note
and unit spacing or better of all spectral gaps permit
inverse-polynomial absolute shares of the target error in preparing
the public directions. For instance compute the rank-one projectors
as $\prod_{j\ne\ell}(M-h_j I)/(h_\ell-h_j)$ and normalize a column
of norm at least $1/\sqrt p$. Polynomially many classical bits
suffice even with intermediate product growth. This is a polynomial
time classical uniformity argument. Only $O(p^2)$ rotation parameters
enter the extra quantum circuit. Allocate an inverse-polynomial
share of the clean error to each elementary synthesis, each
exchange and each use of a converter. Compare adjoints only on
ideal images and telescope. The public unitaries used on the
square isotype need no error guarantee on its orthogonal complement
beyond being physically unitary there.

At side $p=\widetilde O(\sqrt n)$ these reductions have quasilinear
overhead. The missing operations are the full staircase change of
basis and the dense shifted terminal exchanges. Even supplying both
would leave the [exceptional total shapes](spin-window.md#7-one-remaining-coupling-on-exceptional-staircase-channels)
for the unrestricted problem. The smallest unresolved circuit target
within this particular transfer is implementing the **joint**
$D$ selector or the two uses of its collective spectral transform
without a length-sensitive exchange oracle.

## 7. Reproduction

The [reference](../../../experiments/square_spin.py) and
[tests](../../../tests/test_square_spin.py) check the complete physical
$2\times2$ case, including the shifted generators, square residual,
copy replacement on the full isotype, and spin insertion on every
generator. The integrated check uses the six-letter exception
$k=3$ from [the mixed-spin note](mixed-spin.md#1-the-two-maps).
It constructs only $B_\Delta$ by dense averaging, with two different
copy gauges. It then tests the entire exterior coupling on all 32
input dimensions through $B_\Delta^\dagger$, both transfers and
$B_\Delta$, including erasure of the idle Bell pair.
Separate tests use the abstract copy registers through
$p=8$ and the public moment spectrum through $p=64$. They do not
materialize the large converters.

~~~sh
python -m pytest -q tests/test_square_spin.py tests/test_square_frame.py
~~~
