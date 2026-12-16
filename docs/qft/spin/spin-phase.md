# Majorana masks inside an ordinary staircase Young module

For the follow-up work, see the [two homogeneous basis changes](mixed-spin.md),
the [separated terminal exchange circuit](terminal-exchange.md),
the [balanced-sector reduction](spin-window.md) and the
[regular realization avoiding staircase padding](spin-padding.md).

15 December 2026. Write $D_{I,J}|\widehat g\rangle=
(-1)^{|I\cap gJ|}|\widehat g\rangle$ in the
[Young Fourier basis](../reductions/mask-phase.md). This note gives a direct
commutator for the phase and an explicit Clifford algebra in a
single ordinary irreducible Young module with a small spectator.
It also gives a circuit for a large product of these operators
using only **fixed exchanges of two terminal blocks** and
quasilinear extra work. The main remaining issues are the cost
of these exchanges and access to the permutation in the Fourier
register. The commutator by itself requires an action controlled
by that hidden permutation. [Section 7](#7-swapping-out-the-implicit-spin-by-two-mask-calls)
gives a second route via a complementary projective embedding,
with an exact two-call transfer of the implicit spin.

Take $k\ge2$, $\Delta=(k,k-1,\ldots,1)$ and $N=k(k+1)/2$.
Use a real Young basis for $[\Delta]$, and denote its action
tensored with the identity on a spectator by $R$. There are
Hermitian unitaries $C_i$ on this register with
$$
  C_i C_j+C_j C_i=2\delta_{ij}I,\qquad
          R(g)C_iR(g)^\dagger=C_{g(i)} .                       \tag{1}
$$
One can use just $\lfloor k/2\rfloor$ spectator qubits algebraically.
The sparse circuit in §§4–5 uses $\widetilde O(k)$ spectator qubits
instead. It requires no shifted-tableau conversion, spin
Clebsch–Gordan coefficients or choice of projective phases.

## 1. A necessary and sufficient shape and an explicit realization

Let $\gamma_a$ be any $k$ Hermitian Clifford generators, with
$\gamma(v)=\sum_a v_a\gamma_a$ for a real vector $v$. One choice
uses the Jordan–Wigner operators $Z_1\cdots Z_{j-1}X_j$ and
$Z_1\cdots Z_{j-1}Y_j$ and, for odd $k$, the product of all $Z_j$.
Let $x_i=k+1-2i$ be the contents of the $k$ corners of $\Delta$.
Use real unit vectors $v_i$ with Gram matrix
$$
 G_{ii}=1,\qquad
 G_{ij}=-\frac1{(x_i-x_j)^2-1}
       =-\frac1{4(i-j)^2-1}\quad(i\ne j).                      \tag{2}
$$
This is positive definite. The off-diagonal absolute row sum
is at most $2\sum_{d=1}^{k-1}1/(4d^2-1)=1-1/(2k-1)$ by
telescoping, so $\lambda_{\min}(G)\ge1/(2k-1)$.

On a tableau ending in row $i$ let $C_N$ act as $\gamma(v_i)$
on the spectator only. It commutes with $S_{N-1}$ since the
penultimate shape determines $i$. Define $C_j=R(w)C_NR(w)^\dagger$
using any $w(N)=j$. This is well-defined and gives covariance.
By covariance it suffices to check anticommutation of the last
two operators. Deleting one corner of $\Delta$ exposes no new
corners. The last two cells must therefore be distinct original
corners and both orders are legal. For one possible ordering let
$X=\gamma(v_i)$, $Y=\gamma(v_j)$, $a=1/(x_i-x_j)$,
$b=\sqrt{1-a^2}$. On the two orders we have
$$
 C_N=\begin{pmatrix}X&0\\0&Y\end{pmatrix},\qquad
 C_{N-1}=\begin{pmatrix}a&b\\b&-a\end{pmatrix}
                   C_N\begin{pmatrix}a&b\\b&-a\end{pmatrix}.
$$
The off-diagonal anticommutator vanishes by $X^2=Y^2=I$.
Each diagonal entry is $2a^2I+b^2(XY+YX)=0$ by (2).

Conversely let $R=[\lambda]\otimes I$ be any one ordinary
shape with arbitrary multiplicity and suppose (1) holds.
Multiplicity-free restriction to $S_{N-1}$ forces $C_N$ to
act on the spectator controlled by the last corner, by Schur's
lemma. If the diagram permits the final two boxes in the same
row or column, then on that block $s_{N-1}=\pm I$ and hence
$C_{N-1}=C_N$, impossible. A row drop by two or more permits
a final horizontal domino. Two equal positive rows permit a
vertical domino at the end of their plateau. Thus the shape
must be a staircase. The above two-order calculation forces
the corner operators to satisfy the Gram anticommutators (2).
Orthonormalizing by $G^{-1/2}$ gives $k$ Clifford generators
on the spectator. At least $2^{\lfloor k/2\rfloor}$ spectator
dimensions are necessary, because the commuting involutions
$\mathrm i\gamma_{2j-1}\gamma_{2j}$ have their eigenvalues
independently flipped by the odd generators. This also proves
optimality of the algebraic spectator size.

The representation-theoretic context is the homogeneous
product of the basic spin and spin staircase characters
in [Bessenrodt and Kleshchev, Theorem 4.2](https://msp.org/pjm/2001/198-2/pjm-v198-n2-p03-p.pdf#page=9).
The calculation above directly constructs the covariant
generators in unshifted ordinary Young coordinates. In particular
the homogeneity statement alone is unnecessary to use (1).

## 2. The phase commutator and the scope of the factorization

For $S$ a set of positions define $C_S$ to be the product of
the corresponding $C_i$ in increasing order. Covariance and the
Clifford relations give
$$
 A_J(g):=R(g)C_JR(g)^\dagger=\pm C_{gJ},\qquad
 C_I A_J(g) C_I^\dagger A_J(g)^\dagger
         =(-1)^{|I||J|+|I\cap gJ|} I .                       \tag{3}
$$
The first sign is the reordering sign and cancels completely.
Thus a known mask parity and a commutator suffice. For $n\le N$
use $g\oplus1$ and $I,J\subseteq[n]$. The triangular size may
be the next one after $n$, with $N=n+O(\sqrt n)$. The ancilla
can start in **any** state and is restored, even on entangled
inputs. A coherent circuit for
$$
    |\widehat g\rangle|v\rangle\ \longmapsto\
             |\widehat g\rangle A_E(g)|v\rangle
$$
therefore suffices along with $C_E$ to implement the exact
[fixed parity gate](../reductions/mask-phase.md). An implementation for
classically supplied $g$ is insufficient. In particular (3)
does not justify replacing a hidden control by a Young action
of a known permutation.

There is also a pairwise matrix identity with known operators
that has no control on $g$. Define $M_g=R(g)$ and $s=
(-1)^{|I||J|}$. Moving the rightmost $M_g$ in (3) gives
$$
 (-1)^{|I\cap gJ|} M_g
    =s C_I M_g C_J M_g^\dagger C_I^\dagger M_g C_J^\dagger .
                                                               \tag{4}
$$
This polynomial is cubic in the matrix entries. It does not
give a linear quantum operation on a single vectorized copy
of $M_g$.

## 3. Endpoint transport and a shortcut for the whole volume

A single $C_j$ costs $\widetilde O(N)$ by an adjacent cycle
from $N$ and its inverse. For $C_N$ the linear combination
$\gamma(v_i)$ can be applied by rotating a fixed Majorana into
that vector, using plane rotations in Clifford space, applying
the fixed Majorana, and undoing the rotations. A naive table
over $k$ rows and $k$ coordinates fits this one-operator bound.
Section 4 removes the cost of such a dense table per call.

For even $k$ with the minimal spectator, the whole volume
$\Omega=C_{[N]}$ has an independent quasilinear implementation
up to a global phase. It anticommutes with every adjacent Young
generator by covariance. Let $J$ transpose the staircase tableau
and insert the sign of its reading permutation. It too
anticommutes with every generator by the Young orthogonal rule.
Schur's lemma gives $\Omega=J\otimes Z$ for some spectator $Z$.
The relation $\Omega C_N\Omega^\dagger=(-1)^{N-1}C_N$ forces
$$
       Z\gamma(v_i)Z^\dagger=(-1)^{N-1}\gamma(v_{k+1-i}).
$$
The indicated linear map is an orthogonal involution by (2).
It can be realized with $O(k^2)$ plane rotations and possibly
one Clifford generator. Conjugation by a single generator fixes
one direction and reverses its orthogonal complement, of determinant
$-1$ for even $k$. Each plane rotation of generator coordinates
is implemented by the exponential of half its angle times their
product. Jordan–Wigner strings admit a logarithmic size parity
encoding by storing the Fenwick partial parities of occupations,
or one can use **adjacent** Givens elimination with $O(k^2)$
constant-range rotations. In the latter case one possible
unpaired generator costs $O(k)$ gates. The irreducible spectator
commutant is scalar, so the lift agrees up to phase. This shortcut
is only claimed in that minimal representation. It does not by
itself handle an alternating mask.

There is a simple obstruction to a word made just of adjacent
Young generators, $C_N$ and the whole volume. Their adjoint
actions on the $N$ Clifford axes are respectively neighboring
swaps, a sign reversal on all axes except the last, and a
common sign. Modulo common sign the only place to toggle a
sign is the terminal site. To realize $C_E$ every axis in
either $E$ or its complement must visit that site. The sum
of distances of the required axes from the end is $\Omega(N^2)$.
Each adjacent swap moves at most one axis one unit to the right.
This proves a quadratic length bound in this **word model**.
The argument is stable under constant error below $1/2$ since
distinct signed Clifford generators differ in norm by at least
$\sqrt 2$. It does not apply to arbitrary circuits on the
tableau data or to the compiled exchanges below.

## 4. A sparse approximate frame with an exact comparison frame

The $C_N$ in (2) involves $k$ possible directions. Repeating
a dense mode selection at all $N$ leaves would cost a factor
of order $k$. We give a sparse factor of a nearby Gram matrix
using only $\widetilde O(k)$ real coordinates. Each row uses
$\operatorname{polylog}(2N/\epsilon)$ nonzeros. Arbitrary
permutations of the coordinate modes will be charged explicitly.

Write $w_{ij}=1/(4(i-j)^2-1)$ for $i<j$. The matrix $G$ is
the weighted graph Laplacian plus the positive diagonal slack
$1-\sum_{j\ne i}w_{ij}$. Pad the index line to a power of two
and keep only the actual vertices. Treat distance one as
individual edges. Partition all other pairs at the coarsest
dyadic scale where their equal-width boxes have index separation
at least two. The separation is then two or three because
the parents are adjacent. A vertex participates in a constant
number of such box pairs per level.

For one left-right box pair of width $w$, let $D$ be the
distance from the leftmost site of the left box to the
rightmost site of the right box, including any padding.
Write $j-i=D-u-v$ with $0\le u,v<w$. Expand
$$
 w_{ij}=\frac12\sum_{l\ge0}
 (2u+2v)^l\big((2D-1)^{-l-1}-(2D+1)^{-l-1}\big).             \tag{5}
$$
Every term is nonnegative. The larger series ratio is at most
$2/3$ since $D\ge3w-1$. Truncating at $l=O(\log(k/\eta))$
therefore underestimates every weight by at most $\eta$.
Expanding the powers gives only polynomially many in
$\log(k/\eta)$ nonnegative rank-one products per box pair.

For one such product, discard zero rows and columns and
normalize it as $W p_i q_j$, where $p,q$ are probability
vectors. Factor its Laplacian as follows. Include one shared
column with entries $\sqrt W\,p_i$ on the left and
$-\sqrt W\,q_j$ on the right. For the left side use extra
private coordinates given by the rows of
$$
       \sqrt W\,\operatorname{diag}(\sqrt p)\,H_p ,
$$
where $H_p$ has orthonormal columns spanning $\sqrt p^\perp$.
Construct it on the binary interval tree. At a node with
nonempty children of masses $a,b$, take the normalized
$\sqrt p$ vectors restricted to the two children, multiply
them respectively by $\sqrt{b/(a+b)}$ and $-\sqrt{a/(a+b)}$
and add. These vectors are orthonormal by nesting and
orthogonality to the local normalized $\sqrt p$ vector.
There are exactly $|\operatorname{supp}p|-1$ such vectors
and any row meets at most one per depth. Use separate private
coordinates for $q$ on the right. The shared column and private
columns give diagonal blocks $W\operatorname{diag}(p)$ and
$W\operatorname{diag}(q)$ and off-diagonal block $-Wpq^T$,
as required. Distance-one edges use the usual two signed
entries. Finally add private slack coordinates to set every
row norm to one, using the **truncated** weights.

The resulting row matrix $\widetilde V$ satisfies
$\|\widetilde V\widetilde V^T-G\|\le k\eta$. The number of
columns and the total number of nonzeros are both
$\widetilde O(k)$ by the per-level participation count.
For the error argument only, write $\widetilde G=
\widetilde V\widetilde V^T$ and compare with the exact frame
$V=G^{1/2}\widetilde G^{-1/2}\widetilde V$. Since the last
two factors form an isometry on rows, the matrix square-root
difference gives
$$
       \|V-\widetilde V\|\le O(k^{3/2}\eta).
$$
Indeed for $P=G^{1/2}$ and $Q=\widetilde G^{1/2}$ the equation
$P(P-Q)+(P-Q)Q=G-\widetilde G$ has inverse bounded by
$1/(\lambda_{\min}(P)+\lambda_{\min}(Q))$ using the integral
of $e^{-tP}(G-\widetilde G)e^{-tQ}$ on $t\ge0$. Both Gram
matrices have the same lower bound from diagonal dominance.
Thus each terminal gate differs from an exact (1) realization
by $O(k^{3/2}\eta)$, since $\|\gamma(v)\|=\|v\|$.
Choose $\eta$ an inverse-polynomial share of $\epsilon$ for
at most $N$ leaves and the desired number of calls. The exact
comparison frame is never loaded or rotated by the circuit.

All sparse data are public constants. In (5) the truncated
coefficients and the powers are rationals of polynomial bit
length in $\log(k/\eta)$. The power sums on each side can
be computed exactly with common denominators. The diagonal
slack is at least $1/(2k-1)$, so summing the incident product
masses to sufficient fixed precision suffices for the final
square root. Computing the rotations for the nonzero entries
and storing the row lists requires only polynomially many bits
in that logarithm per entry. One may compute a nonzero vector
to small absolute norm error and normalize the rounded vector
before obtaining its plane angles. These are instance-independent
constants for the given size and tolerance.

## 5. A reduction to fixed terminal exchanges

For $b\le N$ let $P_N(b)$ charge one known permutation of the
last $b$ labels that brings their first $\lfloor b/2\rfloor$
labels to the end in order, and its inverse, in the ordinary
staircase Young basis. The permutation acts on the suffix without
reading the other labels. This is a group action on tableaux,
not a physical relabeling of the boxes. For any coherent mask $S$
the circuit for $C_S$ has candidate cost
$$
 \boxed{\displaystyle
       \widetilde O(N)+
       O\left(\sum_{\text{internal nodes }v} P_N(b_v)\right),}  \tag{6}
$$
where the tree bisects the terminal length starting at $N$.
A call error budget of order $\epsilon/N$ suffices.

For an interval of terminal length $b$, evaluate the subset
in its last half recursively. Conjugate the recursive operation
on the first half by the stated permutation, so that the
recursive call also acts on terminal labels. This order of
operation gives the increasing product from left to right
as a matrix. No reordering sign is introduced inside either
half. Both child calls use their specified mask bits, and
a zero bit acts as identity at a leaf. There is no accumulated
external control on a permutation. The total interval lengths
at each level are $N$.

Here are the wiring details that keep the cost outside the
permutations quasilinear.

* Use one spectator qubit per mode of $\widetilde V$, taking
  the first Jordan–Wigner Majorana of each qubit. This redundant
  representation is intentional. A qubit permutation including
  the inversion phase for pairs of occupied modes conjugates
  these Majoranas by the same permutation with no signs.
  To implement a data-dependent permutation, sort the target
  addresses, reversibly compute the inversion parity restricted
  to occupied modes by a merge count, apply its phase, undo
  that count, and route the qubits. All of this and the inverse
  cost $\widetilde O(a)$ on $a$ mode records by sorting networks.
  The occupied-mode inversion count can for example sum over
  dyadic splits of the **original** positions. Within each split
  sort occupied records by target address and count right-half
  records before each left-half record by prefix sums.
* For a node of length $b$ the set of the last $b$ **cells**
  is unchanged by every operation wholly inside that node.
  Of these cells at most $b$ are original corners. Only their
  frame rows can be used by any descendant leaf. Keep an
  immutable sorted coordinate list of the node's cells, and
  the sparse lists for these possible corners. There are
  $\widetilde O(b)$ records. At the root the lists are attached
  by a single sorted join with the public table. The children
  receive their rows by joins to the parent list, just after
  bringing the relevant interval to the end. No leaf needs
  a fresh full-table lookup.
* Within a parent packet, take the union of a child's requested
  modes, remove duplicates, and route those modes to the front
  of the packet by the fermionic permutation just described.
  Pass their new ranks to the child and use a public padded
  prefix large enough for its sparse lists. The leading modes
  have Jordan–Wigner strings supported only in that prefix.
  A leaf therefore needs only polylogarithmically many gates.
  After a child call, undo the permutation and all classical
  ranks using the unchanged child **cell set**, recomputed by
  sorting its possibly changed order. The second child can
  request overlapping modes, since all previous routing has
  already been reversed. These operations cost
  $\widetilde O(b)$ per parent including both children. On
  superpositions of different suffix sets, every routing is
  a controlled choice with a deterministic inverse.
* Ancillas and inactive slots are fixed by public caps.
  Every operation uses the sparse frame, including its
  rounded rotations, with no comparison-frame assumption
  about the actual sparse support. The sparse implementation
  is exactly the recursive product for that approximate frame
  up to synthesis errors. Compare to the dense exact frame
  only after undoing the routing. A gate hybrid bounds all
  errors including adjoints and leakage.

The current [banded routing proposal](../routing/band-routing.md)
would put (6) at $\widetilde O_\eta(N^{3/2+\eta})$ for every
fixed $\eta>0$. A quasilinear terminal exchange would give
a quasilinear mask. Equation (6) does not by itself implement
an action of hidden $g$ in (3). Also, an arbitrary
$S_n$ tableau cannot simply be padded into a linear-area
staircase. The single row $(n)$ would already require
$k\ge n$, hence $N\ge n(n+1)/2$. Both issues matter for
any proposed unrestricted reduction.

The [small tests](../../../tests/test_spin_phase.py) compare (1)–(4)
to explicit Young actions, check the staircase obstruction,
verify the sparse Gram construction and exercise the packet
permutation signs. They are algebraic checks. There is no
end-to-end gate compilation in this note.

## 6. Can the staircase absorb a signed subset directly?

There is an attractive alternative to the hidden control in (3).
Embed $[\lambda]$, $\lambda\vdash n$, in the first $n$ letters of
the ordinary staircase using a maximally entangled state of all
multiplicities against a reference. Write $J_\lambda$ for this
isometry. It appends the uniform equal-tableau pair of the skew
suffix $\Delta/\lambda$, and a Bell pair on the spectator. The
second copies remain untouched. For any subset of the first
$n$ letters form the map
$$
       K_\lambda|P,S\rangle = C_S J_\lambda|P\rangle .          \tag{7}
$$
This is an **unnormalized linear map** on the direct sum of all
exterior powers. By (1) it intertwines the input Young action
times the signed subset action with the staircase acting on the
first register. If it were a fast isometry it would directly
couple a Young input with a hook via the
[exterior construction](../reductions/phase-branches.md). The following
calculation distinguishes two very different regimes.

* For a rectangular input that fits, under the even-size
  conventions below, (7) is exactly isometric. A controlled
  $C_S$ alone still leaves the input label $S$, so this algebra
  does not give a circuit for (7).
* Even on balanced inputs, the singular values of (7) can have
  exponential spread for a linear-area staircase. This precludes
  a constant-gap polar correction of this full exterior map in
  general. For a specific infinite family the obstruction persists
  at exactly half filling, even for either individual balanced hook.

### The Gram spectrum

For clarity take $k$ a multiple of four and $n<N$ even. We use
the standard complex Clifford decomposition for the first $n$
axes. Their algebra is the full matrix algebra on a factor $A$
of dimension $d=2^{n/2}$, so the physical module splits as
$A\otimes B$. The restriction of the group action factors as
$S(g)\otimes T(g)$ for projective actions of opposite cocycle.
Here $S$ implements the permutation of the Clifford generators.
One can take a lift of a simple transposition to be
$\mathrm i\,\Pi\gamma((e_i-e_{i+1})/\sqrt2)$, with $\Pi$ the
Hermitian parity involution of the $n$ generators. Indeed the
$\mathrm i\Pi\gamma(e_i)$ are themselves Clifford generators.
Restricting their Clifford action to the hyperplane of zero
coordinate sum gives the two associated basic spin modules,
each once. This is the usual [Clifford realization of the spin
symmetric group](https://arxiv.org/pdf/1207.0525#page=11).
The other factor commutes with the whole Clifford algebra by (1).
Use linear representations of the double cover for tensor-product
notation below.

Write $m_\beta$ for the multiplicity of a spin irrep $\beta$ in
$B$, and $d_\beta$ for its dimension. Distinguish the two
associates when present. Write $m_\lambda$ for the multiplicity
of the ordinary $[\lambda]$ in $A\otimes B$. Under the basis
change identifying $|S\rangle$ with the Hilbert–Schmidt unit
$C_S/\sqrt d$ on $A$, the Gram spectrum of (7) is
$$
  K_\lambda^\dagger K_\lambda\ \simeq\
  I_d\ \otimes\
       \frac{d\,d_\lambda}{m_\lambda}
           \sum_{\beta}\frac{m_\beta}{d_\beta}\,P_\beta ,
                                                               \tag{8}
$$
where $P_\beta$ is the full isotypic projector in
$[\lambda]\otimes A^*$. Missing spin types have $m_\beta=0$.

For a direct derivation take an orthonormal family of isometric
intertwiners $I_l:[\lambda]\to A\otimes[\beta]$ at each $\beta$.
Changing the multiplicity basis of the Bell state can be
compensated by a conjugate change on its untouched reference.
In the matrix-unit basis $\sqrt d\,|a\rangle\langle b|$ of
Clifford masks, a column of (7) is therefore
$$
  \sqrt{d/m_\lambda}\,|a\rangle
       \sum_{\beta,r,l,u}(I_l)_{b u,P}
                          |\beta,r,u\rangle|\beta,r,l\rangle ,
$$
where $r$ runs over the $m_\beta$ copies. Bending the $b$ index
turns $\sqrt{d_\beta/d_\lambda}(I_l)_{b u,P}$ into the entries
of a coisometry from $[\lambda]\otimes A^*$ to $[\beta]$.
Indeed the pairwise row Grams are scalar by Schur's lemma,
and their traces before scaling are $d_\lambda\delta_{ll'}$.
Tensor duality gives the whole multiplicity. Taking inner
products proves (8). The normalized trace of (8) is one since
each original column has norm one.

For a rectangle, [Bessenrodt, Theorem 3.2](https://www.iazd.uni-hannover.de/fileadmin/iazd/Bessenrodt/Publikationen/mixkron.pdf#page=5)
gives just one strict shape in $[\lambda]\otimes A^*$, up to
associates. This includes a single row or column directly by
the definition of the basic spin module. The two associates
occur equally in $B$ whenever present. In fact an unused
generator $C_j$, $j>n$, commutes with the first $n$ group action
and anticommutes with the first $n$ Clifford axes. Thus
$\Pi C_j$ commutes with the first $n$ Clifford axes and
intertwines $T$ with its sign twist. It follows that (8) is
scalar, and hence the identity. In particular the images of
different masks are exactly orthogonal even for superpositions
of the input tableau.

### A quantitative obstruction on other balanced shapes

Put $\delta_k=(k,k-1,\ldots,1)$ as a **strict** partition.
For strict $\beta$ with $n-\ell(\beta)$ even the dependence
of $m_\beta/d_\beta$ on the shape, up to a positive constant
common at size $n$, is
$$
        \prod_i\prod_{j=0}^{\beta_i-1}
                      \left(N-\frac{j(j+1)}2\right).           \tag{9}
$$
For $\beta_1>k$ interpret the product as zero.

To verify this, first split off all $N$ Clifford axes. The
remaining projective module is a multiple of the spin staircase
$\delta_k$, by [Bessenrodt and Kleshchev, Theorem 4.2](https://msp.org/pjm/2001/198-2/pjm-v198-n2-p03-p.pdf#page=9).
Indeed every remaining summand times a basic spin has only the
ordinary staircase as output. Restricting the full Clifford
lift to the first $n$ letters gives the same lift there times
the parity of the tail on each simple transposition. This
follows by factoring $\Pi_N=\Pi_n\Pi_{\rm tail}$. The tail
therefore adds only multiplicity and a possible sign twist,
irrelevant on the stated even spin types.

Let $g^\sigma$ count shifted standard tableaux of a strict
partition. The [spin branching rule, Theorem 2.15](https://arxiv.org/pdf/1608.04502#page=16)
gives $d_\beta=2^{(n-\ell(\beta))/2}g^\beta$ and restricted
multiplicity proportional to
$2^{(N-k-n+\ell(\beta))/2}g^{\delta_k/\beta}$.
Indeed along a path, diagonal deletions preserve parity and
give one branch per existing associate. Nondiagonal deletions
toggle parity. The transition from a single type to a pair
doubles the path count and the reverse carries both paths.
The two stated endpoints have even parity.

The rotated complement in the shifted staircase is understood
as reflection in its anti-diagonal, which reverses the cell
order and gives the strict shape with parts
$\{1,\ldots,k\}\setminus\{\beta_i\}$. For example the number
of occupied cells on each shifted diagonal $j-i=l$ is the
number of parts greater than $l$, and reflection leaves $l$
unchanged. Thus the complementary counts determine those
parts. The shifted dimension product is
$$
 g^\sigma=\frac{|\sigma|!}{\prod_i\sigma_i!}
                 \prod_{i<j}\frac{\sigma_i-\sigma_j}
                                      {\sigma_i+\sigma_j}.
$$
One can check the formula by branching down. At part $b$
the proposed ratio times $|\sigma|$ is
$b\prod_{c\ne b}(b-c-1)(b+c)/((b-c)(b+c-1))$, zero for a
blocked move. The sum is $|\sigma|$ by expanding
$\prod_c (z-c-1)(z+c)/((z-c)(z+c-1))$ at infinity.
Its poles at $b,1-b$ have opposite residues, so the coefficient
of $z^{-2}$ is minus twice the sum of the displayed ratios,
and directly it is $-2\sum_c c$. This proves the recurrence.
Taking the quotient $g^{\delta_k/\beta}/(g^{\delta_k}g^\beta)$
cancels the common factors, leaving
$$
       \frac{1}{N^{\underline n}\,n!}
                  \prod_{b\in\beta}\frac{(k+b)!}{2(k-b)!}.
$$
Combining with the powers of two gives (9).

Now take $\lambda=(s,s-1,\ldots,1)$ with $s$ a multiple of
four, $n=s(s+1)/2$, $k\ge2s$. Both
$$
        \beta_0=(s,s-1,\ldots,1),\qquad
        \beta_1=(2s-1,2s-5,\ldots,3)
$$
occur in $[\lambda]\otimes A^*$. The first follows by the
homogeneous spin product and duality. The second is the
principal hook constituent in [the proof of Bessenrodt's
Theorem 3.2](https://www.iazd.uni-hannover.de/fileadmin/iazd/Bessenrodt/Publikationen/mixkron.pdf#page=5).
Both have even spin parity. In comparing (9), the multiset
of $j$ values for $\beta_1$ dominates that for $\beta_0$
in increasing order. Indeed $\beta_1$ majorizes $\beta_0$,
so $\sum_i(\beta_i-l)_+$ is larger at every threshold $l$.
For the eigenvalues $e_0,e_1$ of (8) at these types this gives
$$
 \log(e_0/e_1)\ \ge\
 \frac{\sum_i(\beta_{1,i}^3-\beta_{0,i}^3)}{6N}
       =\Omega(n^2/N),
$$
using $\log(N-u)-\log(N-v)\ge(v-u)/N$ for $0\le u\le v<N$.
The cube sums have respective leading terms $s^4$ and $s^4/4$.
Even with $N=\Theta(n)$ large enough to contain both shapes,
the condition number of (7) is therefore exponential in $n$.

### The obstruction survives at half filling and on a single hook

Use the same inner staircase and take exactly $k=2s$, so
$N=4n-s$. We first lower bound the **absolute** Gram eigenvalue
$e_0$ rather than a ratio. Restoring the common factors in (9)
gives
$$
  r_\beta:=\frac{n!\,m_\beta}{(\dim B)d_\beta}
     =\frac{\prod_i\prod_{j=0}^{\beta_i-1}
                    (N-j(j+1)/2)}{N^{\underline n}} .
$$
Indeed the dimension of the top spin staircase is
$2^{(N-k)/2}g^{\delta_k}$, and tail and common multiplicity
factors cancel. Therefore
$$
  e_0=r_{\beta_0}\frac{d_\lambda^2/n!}
                     {d_\lambda m_\lambda/(d\dim B)}
                      \ \ge\ r_{\beta_0}\frac{d_\lambda^2}{n!}.
$$
The denominator is an ordinary isotypic probability, at most one.
List the triangular offsets $j(j+1)/2$ of $\beta_0$ in increasing
order, starting at index zero. Each offset is at most its index
because the first occurrence of $j$ has index $js-j(j-1)/2$.
The offsets sum to $(n^2-n)/6$ by the sum of cubes. Applying
the same log inequality as above, now against $0,\ldots,n-1$,
yields
$$
 \log r_{\beta_0}\ge\frac{n(n-1)}{3N}\ge (n-1)/12.
$$
For the ordinary staircase, hook $2i-1$ occurs $s-i+1$ times.
Thus
$$
 \log(d_\lambda^2/n!)=
      \log(n!)-2\sum_{i=1}^s(s-i+1)\log(2i-1)
      =(2-\log 8)n+O(s\log s).
$$
For example, replacing $\log(2i-1)$ by $\log(2i)$ costs
$O(s\log s)$ and the remaining Riemann sum uses
$\int_0^1(1-x)\log x\,dx=-3/4$. Since
$2+1/12-\log 8>0$, we conclude $e_0=\exp(\Omega(n))$.

Let $Q$ be the projector onto the degree-$n/2$ masks, and
choose a unit $v$ in the $\beta_0$ sector in (8). The whole
subspace $A\otimes v$ consists of eigenvectors at $e_0$.
The average squared projection of $|a\rangle\otimes v$
onto $Q$ over an orthonormal basis of $A$ is
$\binom n{n/2}/2^n$. Indeed each normalized Clifford mask is
maximally entangled between the two spin matrix indices, so
its partial trace on either side is $I/d$. For a vector attaining
at least the average, use its normalized projection as a test
vector on the compressed Gram. Its squared overlap with the
chosen full eigenvector is at least that average. Positivity
gives
$$
 \left\| Q K_\lambda^\dagger K_\lambda Q\right\|
       \ge e_0\binom n{n/2}/2^n=\exp(\Omega(n)).
$$
The average eigenvalue on this subspace is one by the norms of
the original subset columns.

Finally left multiplication by $C_{[n]}$ on the mask basis
sends a half-set to its complement with the exterior Hodge
sign up to a constant phase. It is unitary, changes the
permutation action by the sign character and hence exchanges
the two transpose hooks in this degree. Equation (7) gives
the same unitary on the output, so the Gram commutes with this
exchange. Both hook restrictions have identical norm and
normalized trace one. For the operator $K_\lambda$ restricted
to half filling, the squared norm is at most the sum of the
squared norms on the two orthogonal hook domains, by
Cauchy–Schwarz. Each single-hook Gram therefore has norm at
least half the last displayed bound, and minimum eigenvalue
at most one. Its condition number is exponential or infinite.

This rules out a uniform nonvanishing singular gap after scalar
normalization of (7), even on the hook singled out by
[the parity reduction](../reductions/phase-branches.md). It is a limitation
of the maximally entangled multiplicity embedding. A different
embedding or a circuit acting on the physical labels can escape it.
The [tests](../../../tests/test_spin_phase.py) check rectangular and
nonrectangular Bell embeddings at small size, the shifted complement
products, and the inequalities used in the exponential estimate.

### The exact weighting that would repair the Gram

The calculation also specifies a positive alternative to the
uniform Bell state. In the notation of (8), if all required
$m_\beta$ are nonzero, replace $J_\lambda$ by
$$
 J_\lambda^{\rm flat}|P\rangle=
     \sum_{\beta,r,l}
       \sqrt{\frac{d_\beta}{d\,d_\lambda m_\beta}}\,
       (I_l|P\rangle)\,|r\rangle\,|\beta,r,l\rangle .
$$
The first copy index $r$ belongs to $B$ in its $\beta$ block.
The second copy and $l$ are untouched reference data.
Tensor duality gives $\sum_\beta c_\beta d_\beta=d\,d_\lambda$
for $c_\beta$ the number of embeddings $I_l$, so this is
normalized. In (8) the scalar on every occupied isotype
becomes one. Hence replacing $J_\lambda$ by this state
makes (7) isometric for every exterior degree simultaneously.

For instance $k\ge\lambda_1+\lambda'_1-1$ suffices for all
required types under the even-size conventions. Indeed if
$\beta$ occurs in $[\lambda]\otimes A^*$ and $u=\beta_1$,
restriction to the first $u$ letters contains a basic spin
by deleting the lower rows of $\beta$ in the shifted rule.
The restriction of $A$ is a sum of basic spins on $u$ letters,
by the same rule. Tensor duality therefore forces
$[\lambda]\downarrow S_u$ to share a constituent with the
product of a basic spin and a dual basic spin. This product
has only hooks. To see it, take the restricted Clifford
module on $A$. Its endomorphisms on the first $u$ axes, together
with the spectator choices of the remaining axes, have basis
the Clifford monomials. Conjugation permutes the first $u$
indices with the exterior sign and fixes the others, so the
whole endomorphism module consists of hooks by
[the exterior-power splitting](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle).
It contains each required pair of basic modules because both
associates occur when the basic label splits. Hence a hook
of size $u$ fits in $\lambda$ and
$u\le\lambda_1+\lambda'_1-1$. Every strict shape of largest
part at most $k$ sits inside $\delta_k$, and the shifted
restriction supplies it with positive multiplicity, including
both associates by the sign symmetry of $B$.

The weighting above is an algebraic prescription. Preparing
it without access to the mixed spin multiplicity spaces,
and then consuming the input mask coherently, are separate
circuit problems. Simply applying $C_S$ controlled on the
subset leaves that subset intact. Projecting it onto the
uniform subset state loses inverse square root dimension in
amplitude even when the weighted map is exactly isometric.

## 7. Swapping out the implicit spin by two mask calls

There is a way around the conditioning of (7) if a different
projective intertwiner can be compiled. It makes no assumption
about preparing the weighted Bell state. Let $n=2m$ and $d=2^m$.
As in §6 write the physical staircase space as $A\otimes B$ with
$R(g)=S(g)\otimes T(g)$ for permutations of the first $n$ letters.
No basis conversion to this tensor splitting is assumed. Choose its
abstract spin basis so $C_i=\gamma_i\otimes I_B$ for the standard
$m$-qubit generators. Denote by $X$ an explicit $m$-qubit register.

### Exact Clifford swap

Let $\gamma_L$ denote the increasing product for a mask $L$,
and $q(L)=\binom{|L|}2\bmod2$. The following swap of $A$ with
$X$ acts trivially on $B$:
$$
 W=\frac1d\sum_{L\subseteq[n]} C_L\otimes\gamma_L^\dagger
  =2^{-n/2}\sum_L(-1)^{q(L)}\prod_{i\in L}(C_i\otimes\gamma_i).
                                                               \tag{10}
$$
The first expression is the matrix-unit expansion of a swap
in the Hilbert–Schmidt orthonormal basis $\gamma_L/\sqrt d$.
The second uses the sign of reversing a Clifford product.

The $n$ involutions $C_i\otimes\gamma_i$ commute. One call to
the mask selector of §5, combined with the explicit controlled
$\gamma_L$, implements their selected product. Sandwiching this
operation between Hadamards on a fresh $n$-bit selector computes
the joint binary eigenvalue label $y$, with eigenvalues $(-1)^{y_i}$.
On this sector the sign of (10) is
$$
      2^{-n/2}\sum_L(-1)^{q(L)+L\cdot y}
         =(-1)^{\lfloor n/4\rfloor+q(y+|y|\mathbf1)} .          \tag{11}
$$
Indeed the polar bilinear form of $q$ over $\mathbb F_2$ has
matrix $I+\mathbf1\mathbf1^T$, its own inverse at even $n$.
Translate by $y+|y|\mathbf1$ to remove the linear term. At
zero the sum is the real part plus the imaginary part of
$(1+\mathrm i)^n/2^{n/2}$. Apply this efficiently computable
sign and uncompute the label. Hence (10) takes **two** selector
calls and $\widetilde O(n)$ additional gates, including cleanup.
There is no linear combination of unitaries success penalty.

### A complementary projective embedding suffices

For a fixed input shape $\lambda\vdash n$ let $E_\lambda$ be
any implementable isometry into the physical staircase and work
with
$$
 E_\lambda(\rho_\lambda(g)\otimes\overline{S(g)})=
      (I_A\otimes T(g)\otimes I_{\rm work}) E_\lambda .       \tag{12}
$$
Equivalently its output action on the physical register is
$S_A(g)^\dagger R(g)$, where the first lift acts only on the
implicit spin. This is a condition on the map, without any
requirement to implement that output action first. The output
$A$ register can be arbitrary and entangled.

Encode the subset label $L$ as
$\operatorname{vec}(\gamma_L)/\sqrt d$ on two explicit spins
$X,Y$, using the row index first. This is an exact quasilinear
Clifford circuit. For the indicated Jordan–Wigner convention
let $l_i$ be its mask bits and put
$$
 a_j=l_{2j-1}+l_{2j},\qquad b_j=l_{2j}+\sum_{t>j}a_t
                 \pmod 2 .
$$
Then $\gamma_L=\mathrm i^{\sum_j l_{2j}} X^a Z^b$ with the
Pauli letters denoting the usual bit products. Earlier $Z$
strings do not meet a later $X$ site. The mask-to-$(a,b)$ map
is invertible by suffix parity. After the indicated phase use
Hadamards on $b$ and XOR the result into $a$. This produces the
claimed vector with no retained subset. Its transformation is
$S(g)\otimes\overline{S(g)}$ since conjugating the Clifford
monomial permutes its axes with the exterior reordering sign.

Feed $[\lambda]$ and $Y$ to $E_\lambda$, then apply (10) between
$X$ and the physical staircase. The input action before the swap
is $S_X(g)\otimes I_A\otimes T(g)$, with the work omitted.
Afterward it is $I_X\otimes R(g)$, so $X$ now holds the old
contents of $A$ as an opaque spectator. Splitting the ordinary
staircase tableau at its first $n$ cells therefore exposes an
ordinary Young carrier, with the rest of the output an allowed
copy isometry. In particular this is a one-sided coupling for
**all** exterior degrees and for the balanced hook in
[the phase construction](../reductions/phase-branches.md), using one
$E_\lambda$, two selector calls and $\widetilde O(N)$ extra
gates. For a coherent family retain $\lambda$ as a spectator
where required. A hybrid on these clean isometries bounds the
error by the sum of the call and synthesis errors.

Equation (12) exists abstractly when the complementary action
contains all required strict types. Extra copies can be supplied
by a trivial work register, since each nonzero target multiplicity
then increases by its dimension. Section 6 proves the sufficient
fit condition $k\ge\lambda_1+\lambda'_1-1$ under its even-size
conventions. This takes linear area for balanced shapes and can
take quadratic area in general. No fast implementation of (12)
is known here, and (6) still charges the fixed exchanges. The
swap solves the spin transfer and mask erasure conditional on
these primitives. It makes no use of an inverse of the poorly
conditioned map (7).

The [tests](../../../tests/test_spin_phase.py) compare (10) to the joint
spectral circuit, check (11) and every mask column of the Bell
encoder, and construct small (12) instances with independent
complex copy gauges by dense intertwiner averaging. They verify
the full ordinary exterior identity for every adjacent generator
after the swap. Dense averaging is solely a check of the reduction.
