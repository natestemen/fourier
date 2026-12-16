# Compact Fock coordinates for loose letters

15 December 2026. Use the [crossed normalization](../recoupling/square-recoupling.md)
with $A=(r^p)$, $\rho=(r+1,r^{p-1})$, $p,r\ge1$. Write $V=\mathbb C^p$
and use $A,B$ as row colours and $C,D$ as column colours, reserving
$A=(r^p)$ for the shape when unambiguous. A loose pair is one row
letter and one column letter outside the old simultaneously symmetric
slots. All four colours have fixed total representation
$Q_\rho=\det^r\otimes V$ with first coordinate as highest vector,
unless replaced by the determinant line after removing its marked
letter. The number of loose pairs is bounded by a constant.

In this encoding the following operations cost $\widetilde O(p)$
bounded-arity gates at public height capacity $p$.

* Expose another paired position of the symmetric tensor, take the
  adjoint, or reflect about the image of this exposure.
* Pass a loose letter through the other loose letters on its side,
  or test a marked colour for an old rectangle.
* Block encode a row or column Jucys–Murphy sum over old positions
  with scale $O(p+r)$. The scale is charged separately in simulation.
  A generic unit-gap spectral readout therefore costs
  $\widetilde O(p(p+r))$ by simulation for bounded physical time.

The construction uses no register having one entry per old slot.
The [reference](../../../experiments/box_walk.py) enumerates sparse columns for
small checks, without implementing the finite gates. The following
derivation specifies the signs needed for these operations.

## 1. Four short paths

Use the Cauchy decomposition of
$\operatorname{Sym}^n((V_A\oplus V_B)\otimes(V_C\oplus V_D))$
into four corner shapes in order $AC,AD,BC,BD$. Each corner
$\tau$ has a copy of $Q_\tau$ on each incident edge. The normalized
tensor realization pairs their Specht indices maximally, as in
[the Schur isometry](box-decoder.md). Keep the colours of
each loose half-slot as well. At an edge with ordered corners $a,b$
(first is left on a row, top on a column) and $h$ loose letters,
the required basis is
$$
 \operatorname{Hom}(\det^r\otimes V,Q_a\otimes Q_b\otimes V^{\otimes h})
 \ \simeq\
 \operatorname{Hom}(Q_b,Q_{a^\vee}\otimes V\otimes (V^*)^{\otimes h}),
 \qquad a^\vee_i=r-a_{p+1-i}.
$$
This is the usual permutation and dualization of invariant tensor
legs. Normalize every map by the Hilbert–Schmidt norm divided by
the square root of its source dimension. Thus reinterpreting a
unit map on the right as one on the left requires the multiplier
$\sqrt{p/d_b}$, where $d_b=\dim Q_b(p)$ in this note. With a
determinant instead of $\rho$, omit the first fundamental step
and replace $p$ in the multiplier by one.

The right side is an orthonormal path basis starting at $a^\vee$
and ending at $b$, with one up step followed by $h$ down steps
in loose-slot order. Each step is specified by its signed row.
All weakly decreasing integral weights are allowed in the path,
including negative last parts. Only the actual old corner shapes
must be polynomial. Pieri holds after a common determinant shift.
Four padded shapes, the colours and the short paths suffice even
when $h>1$ at one edge. With one loose letter absorbed into
a determinant and its colour known, the reduced path is empty.

### Phase choices

Use the real highest-vector convention for each isometry
$C_{a,i}:Q_{a+e_i}\to Q_a\otimes V$, with positive coefficient
at $h_a\otimes e_i$ on its highest vector. The coefficient is
nonzero. For example in a highest vector, a term involving the
largest fundamental index with nonzero coefficient must have a
highest vector on the other factor, by the raising equations.
The largest index is therefore $i$. For a reverse step bend the
same tensor, multiplying by $\sqrt{d_a/d_{a+e_i}}$. Identify
$h_{a^\vee}$ with the determinant basis vector times
$(w_0 h_a)^*$, where $w_0$ reverses the alphabet. Bending
$C_{a,i}$ to an up step from $(a+e_i)^\vee$ to $a^\vee$ then
has positive sign. Its highest coefficient is obtained by
applying $w_0$ on all three legs of the original coefficient.
These conventions apply to the maps at the edges. In a corner
an arbitrary common phase of the two real CG factors cancels.

In the unexposed marked input, if $b=a^\vee+e_i$, the coefficient
at $(w_0 h_a,h_b;e_i)$ is positive. The reversed map tests on
$(w_0 h_b,h_a;e_{p+1-i})$. Applying $w_0$ shows that the flip
sign in this convention is the constant
$(-1)^{r\binom p2}$. In particular an independent real gauge
for these four incident couplings only needs its flip signs
to compare the full input columns. If $\xi=\eta$, all edge
sign changes occur twice. Otherwise $\kappa=\omega=a$ and
the relative column factor is the product of the other gauge's
flips for $(a,\xi)$ and $(a,\eta)$. The two constant flips cancel.
For four determinants the ordinary rectangular predecessor
has identical first pair twice and reversed pair twice, so the
[rectangular Hahn formula](../recoupling/crossed-hahn.md) is unchanged.

## 2. Moving letters through a path

For two up steps use the Young orthogonal swap with diagonal
inverse difference of the two successive contents and positive
off-diagonal. This follows by applying the Jucys–Murphy content
rule after a common determinant shift. To check the sign for
distinct independently addable rows $i<j$, test the component
$h_a\otimes e_i\otimes e_j$. It vanishes on the order $j,i$
before the swap since the first added index in $Q_{a+e_j}$
paired against $h_a$ cannot be $i<j$ by weight dominance.
After swapping, its coefficient on that path is positive by the
two highest-vector tests. For two down steps reverse the path
and bend both factors, with normalization ratios telescoping.
Equivalently use the negatives of the removed contents in the
successive content rule.

Consider exchanging an up step and a down step. Distinct endpoints
leave only one path in each ordering and the swap coefficient
is $+1$. For equal endpoints $a$, let $i$ index the up-then-down
path, $j$ the down-then-up path, and set
$x_i=a_i+1-i$, $y_j=a_j-j$. The matrix is
$$
      S_{ji}=\frac{\sqrt{(d_{a+e_i}/d_a)(d_{a-e_j}/d_a)}}{x_i-y_j}.
                                                               \tag{1}
$$
Indeed bend the last dual letter back to a fundamental. The
overlap becomes the trace of the ordinary two-up swap from
$a-e_j$ to $a+e_i$ with intervening shape $a$, divided by
$d_a$ and multiplied by the two bending factors. More explicitly
the trace on $Q_{a+e_i}$ of that path coefficient is
$d_{a+e_i}/(x_i-y_j)$. The normalization multiplier on that
trace is $\sqrt{d_{a-e_j}/d_{a+e_i}}/d_a$. With distinct
endpoints this is the off-diagonal two-up swap, which is positive.
The scalar then has modulus one by one-dimensional unitarity.
Reversing the exchange uses the transpose.

Delete equal $x_i,y_j$ from the full lists. These are precisely
the forbidden additions and removals. Reading in increasing order
the remaining lists satisfy $y_1<x_1<\cdots<y_k<x_k$.
Weyl's dimension formula gives the two dimension ratios as the
squared interlacing masses, since cancellation leaves the same
products on the reduced lists. Thus (1) is exactly the transpose
of the square, degree-one [interlacing circuit](../compiler/exterior-compiler.md).
All lists can be computed, packed, translated to nonnegative
contents and uncomputed by a bounded number of scans and sorts.
An adjacent exchange between two loosely held letters of distinct
colours just exchanges their colour tags, leaving the path orders
within each colour unchanged.

## 3. Exposing a physical pair and testing a rectangle

For $n>0$, the canonical inclusion from the old symmetric power
to the one on $n-1$ positions with a new loose pair has amplitudes
$$
 \ell_{\tau,i}=
    \sqrt{\frac{\Delta_{\tau-e_i}}{n\Delta_\tau}}
    =\sqrt{\frac{p+\tau_i-i}{n}\frac{d_{\tau-e_i}}{d_\tau}}.    \tag{2}
$$
Choose the old corner $\tau$ and a legal removal $i$. The colour
factor squared is $|\tau|/n$. Restricting its paired Specht vector
by one letter gives the ratio of the two Specht dimensions.
This proves the first formula and the hook and Weyl formulas
give the second. A downward step to a nonpolynomial corner
from a zero final part has zero prefactor. The total squared
amplitude is one.

At a second corner append down step $-i$ to that edge's word.
At a first corner prepend down step $-(p+1-i)$ since its
starting dual weight has increased. Move both new letters to
their canonical places by §2. Bending gives positive signs as
in §1. For example, when the second corner $b$ splits as
$b-e_i$ and a letter, the edge multiplier changes from
$\sqrt{p/d_b}$ to $\sqrt{p/d_{b-e_i}}$ times
$\sqrt{d_{b-e_i}/d_b}$ for the down step. The first corner
uses the dualized map with the same alignment. Before these
path exchanges the old corner, row and colour choices can
be recovered from the new slots and extreme steps. Erase
all duplicate records at that point. The adjoint of this
isometry with a clean-ancilla test implements projection onto
its image. In particular sequential exposure and its inverse
give the full simultaneous symmetrizer on the old word and a
bounded number of loose pairs within the prescribed type sector.

For one loose half-slot in a specified colour with no other
loose letter of that colour, selecting the old determinant
requires $b=a^\vee=z$. In that case select the vector
$$
    \sum_{i:\ z+e_i\ {\rm legal}}
       \sqrt{\frac{d_{z+e_i}}{p\,d_z}}\ |+i,-i\rangle .         \tag{3}
$$
This is the normalized identity pairing of $V$ and $V^*$.
Taking the partial trace of each projection in $Q_z\otimes V$
gives the displayed coefficients, positive by the bending
convention. Equivalently the old determinant splits between
the corners and the loose letter is the first coordinate of
the external highest vector. Other colours and their paths
are spectators. After inverse preparation of (3), replace the
edge by the empty determinant path, retaining the known colour
of this half-slot. Restore (3) to undo the test. This works
when a previous colour has already been reduced to a determinant.
If the remaining operations use this letter on the opposite
alphabet, its reduced edge simply has the empty word.

Two details of the [asymmetric construction](box-balanced.md)
are useful here.

* Expose $y$ then $x$, selecting distinct left colours $B$
  then $A$. After dropping the successful $B$ cup its path is
  empty. The second exposure may be restricted to the two
  corners at $A$ from the start. Use (2) with the current
  total $n$, without renormalizing the restricted sum. One
  can first flag the colour by its current mass divided by
  $n$, then use the conditional corner law. An earlier mark
  whose colour was reduced on this side is omitted from the
  down-step count at that vertex. On the opposite side it
  remains live and counts normally. Left paths after the
  two tests are both empty, even when a subsequent transfer
  changes the right colour of either letter.
* On the right keep the stored order $y,x$. Require $y$ to
  have the second colour, called $D$ here. Projecting the
  remainder of that colour, **including $x$ if present**, to
  the determinant uses the first two steps of its path. They
  are the up step and the down step of $y$. Require their sum
  to be zero, apply (3) on that prefix and leave any remaining
  down step of $x$ intact. The proof is the same normalized
  identity contraction, tensored with the rest of the path.
  There is no endpoint-equality test on the entire path in
  this case. The projector commutes with $J_{\rm old}(x)$
  on the right, since that sum fixes $y$ and permutes only
  the remaining tensor legs, commuting with the block group
  on them. This is the projector in the numerical routine
  named `_old2` in the [reference](../../../experiments/box_balanced.py).

The [mass compiler](../compiler/exterior-mass-compiler.md) computes all
the dimension ratios of (2) or (3) in near-linear gate count.
Multiply by the displayed scalar factors, sum in a binary tree
and prepare the square roots of the resulting probabilities
using the corresponding conditional rotations. The factors
suppressed by exact zeros are detected by integer tests.
Public logarithmic guard precision suffices by the compiler's
relative-error bound and the polynomial range of the contents.

## 4. The old Jucys–Murphy sum

Let $x$ be a loose row letter and $J(x)=\sum_{u\ {\rm old}}(u\,x)$
act on the row alphabet. Split it as $J_C(x)+J_D(x)$ according to
the old column colour. Each summand preserves symmetry of the
old paired word. We describe $J_C$. The other three choices of
axis and opposite colour follow by exchanging the roles of the
coordinates. In oscillator notation
$$
 J_C=\sum_{a,b\in A\sqcup B,\ t\in C}|a\rangle\langle b|_x
                       \otimes a^\dagger_{bt}a_{at} .
$$
To see this, the second-quantized matrix unit acts on each
occupied pair in turn. Its annihilation is the map (2) times
$\sqrt n$, and creation is its adjoint at the corresponding
size. In particular this formula is independent of the total
number of old slots outside $C$.

For $x$ in colour $A$, fuse it into corner $AC$ as an extra
fundamental, using §2 to bring its step to the extreme position
of the $A$ edge and undoing the relabeling of §3. This is just
recoupling, without the scalar (2). Likewise a letter in $B$
fuses with $BC$. The part preserving the colour of $x$ has
eigenvalue the added content on the fused side, by the Young
rule on that corner. Undo this fusion after applying the diagonal.
Restricting the diagonal to one colour and summing over $C,D$
also implements the sum over old letters of that same row colour.

For the part transferring $x$ from $A$ to $B$, denote the old
shapes at $AC,BC$ initially by $a,b'$ and finally by $a',b$.
Thus $a'=a+e_i$, $b'=b+e_j$. In the fused basis the shapes
$a',b'$ are unchanged. Write $U=(a')^\vee$, let $W$ be the
path word of the opposite edge $C$ (a defining letter if
present, followed by its dual letters), and let $S_W$ move
one fundamental through $W$:
$$
 U\ \xrightarrow{+}\ a^\vee\ \xrightarrow{W}\ b'
 \qquad\longmapsto\qquad
 U\ \xrightarrow{W}\ b\ \xrightarrow{+}\ b'.
$$
The endpoints are fixed, so this is a product of §2 exchanges.
For an empty $W$ it is the identity. Write $c_i=a_i+1-i$
and $c_j=b_j+1-j$. The off-diagonal matrix in this basis is
$$
         \boxed{\ \operatorname{diag}_j\sqrt{p+c_j}\,
                 S_W\ \operatorname{diag}_i\sqrt{p+c_i}\ }.    \tag{4}
$$
The reverse direction is its adjoint. Invalid nonpolynomial
old corners at an endpoint can be projected away coherently.
If a zero last part was removed, its square-root factor vanishes.
All physical colours and actual corner labels are restored
through the new fusion basis.

To verify (4), let $C_a:Q_{a'}\to Q_a\otimes V$ and
$C_b:Q_{b'}\to Q_b\otimes V$ be the fundamental maps.
The oscillator coefficient before changing the opposite edge is
$\sqrt{\Delta_a\Delta_b/(\Delta_{a'}\Delta_{b'})}$.
The fused row maps contribute one by their normalizations.
The contraction on $C$ compares the two edge embeddings with
$C_a,C_b$ inserted. Write the old and new edge tensors as the
normalized paths $L_1:Q_{b'}\to Q_{a^\vee}\otimes W$ and
$L_2:Q_b\to Q_U\otimes W$. The two edge normalizations and
the normalized external trace give $1/\sqrt{d_b d_{b'}}$.
Turning $C_a$ into the map $Q_{a^\vee}\to Q_U\otimes V$
extracts $\sqrt{d_{a'}/d_a}$. The remaining tensor trace on
$Q_{b'}$ is $d_{b'}$ times the path exchange entry of $S_W$.
Thus the extra net multiplier is
$\sqrt{d_{a'}d_{b'}/(d_a d_b)}$. Multiplying and using
$d_{a'}/d_a=(p+c_i)\Delta_{a'}/\Delta_a$ and the same identity
for $b$ gives (4). This computation uses the whole word $W$,
so no choice or enumeration of intermediate nontrivial LR
multiplicities is needed.

### Gate cost and spectral scales

Every old corner fits its fixed margin and every intermediate
weight differs from such a shape or its reflected dual by
$O(1)$ boxes. The diagonal contents and $p+c_i,p+c_j$ are
bounded in magnitude by $R=p+r+O(1)$. Divide each square
root in (4) by $\sqrt R$ and implement the resulting contraction
with a flag rotation. There is no access to an array of choices
at unit cost. Each row lookup, path update or list reconstruction
uses an actual scan of the $p$-entry shape. Fixed path length
requires a bounded number of interlacing circuits. The diagonal
part divided by $R$ is another controlled signed rotation.
Combine the two Hermitian parts and the two colours by a
constant-size sum of unitaries, giving block scale $4R$.
In a Hermitian off-diagonal block use the forward and inverse
circuits controlled by the incoming colour and flip that colour.
Terms involving an extra loose letter are ordinary swaps.

Thus one normalized block call costs $\widetilde O(p)$.
A function of the normalized sum may require many calls.
For example, the old JM spectrum consists of integer contents
in $[-O(R),O(R)]$. To coherently write an eigenvalue one may
use a power-of-two Fourier grid larger than twice this range,
implementing its controlled exponentials for times
$2\pi 2^j/L$, $j<\log_2 L$ on a grid of size $L$. The total
physical time is bounded. Standard block Hamiltonian simulation,
or a Taylor-series implementation divided into $O(R)$ segments,
uses $\widetilde O(R)$ calls, costing $\widetilde O(pR)$ gates.
For the latter construction choose segments of duration at
most $\log 2/(4R)$, truncate the exponential at logarithmic
degree and pad the coefficient sum to two with opposite phases.
One step of oblivious amplitude amplification restores the
segment to the required accuracy. The unit-cost statement for a
normalized block therefore does not imply a unit-cost resolvent
near an eigenvalue. Give every controlled call and its inverse
an inverse-polynomial share of the error budget and telescope
the clean circuits, including discarded workspace.

The [tests](../../../tests/test_box_walk.py) check mixed swaps, exposure
and both JM actions, the cup projector and direct signed
symmetric-group moments. They are numerical tests of these
compressed operations, not a full gate-level synthesis.
