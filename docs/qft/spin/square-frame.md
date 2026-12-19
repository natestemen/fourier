# Sparse Clifford axes on the shifted square

Let $p$ be even, $m=p^2$ and $\beta=(2p-1,2p-3,\ldots,1)$ be
the [shifted shape associated to a square](mixed-spin.md). Its corners
have shifted contents $x=2i$, $0\le i<p$. Put
$$
 q_x=x(x+1)/2,\qquad a_i=q_{2i}=i(2i+1),\qquad
 d_i=q_{2i+1}=(i+1)(2i+1),\quad d_{-1}=0 .
$$
Use the Gram matrix
$$
 G_{ii}=1,\qquad G_{ij}=-w_{ij},\qquad
 w_{ij}=\frac{a_i+a_j}{(a_i-a_j)^2-a_i-a_j}\quad(i\ne j).
$$
We show that $\lambda_{\min}(G)\ge 1/(4p-2)$ and give a sparse
approximate frame, with exact comparison in the same Clifford space.
For a terminal operator
$D_m=\sum_i P_{2i}\otimes\Gamma(b_i)$ on the shifted carrier
and an independent spin, $P_{2i}$ tests the last content and
$b_i\cdot b_j=G_{ij}$. Conjugate by the shifted permutation action
to obtain $D_j$ at label $j$. With $P_\beta(b)$ the cost of a lifted
exchange of the two terminal halves of length $b$ in total, the
increasing ordered product over a coherent subset of the $m$ labels
has proposed clean cost
$$
 \widetilde O(m)+O\left(\sum_{v\text{ internal}} P_\beta(b_v)\right),
$$
where the tree bisects a terminal interval. This includes a fixed
spectator conversion if needed. The cost of a general dense shifted
exchange remains open.

## 1. A positive diagonal scaling

The second unweighted row already has $\sum_{j\ne1}w_{1j}>1$ at
$p=8$. To find a scaling, use the partial fractions, with $x=2i$,
$$
 G_{ij}=\frac{1}{2x+1}\left(
          \frac{(x+1)^2}{d_i-a_j}-\frac{x^2}{d_{i-1}-a_j}
                    \right).                                    \tag{1}
$$
Omit the second term at $i=0$. For $i>0$, combine denominators
using $d_i=a_i+x+1$ and $d_{i-1}=a_i-x$. The formula includes
the unit diagonal, also at zero.

Choose an integer $P\ge p$. Strict interlacing gives positive residues
$u_j$ in
$$
 \frac{\prod_{i=0}^{P-1}(z-d_i)}{\prod_{j=0}^P(z-a_j)}
             =\sum_{j=0}^P\frac{u_j}{z-a_j}.
$$
Indeed, at $a_j$ the numerator and the surviving denominator each
have $P-j$ negative factors. Substitution of $z=d_i$ in this identity
and (1) give $u_i=\sum_{j\ne i,\ j\le P}w_{ij}u_j$ for $i<P$.
Cancel consecutive factors in the residue formula, using
$a_i-a_j=(i-j)(2i+2j+1)$ and $a_i-d_j=(2i-2j-1)(i+j+1)$, to get
$$
 \frac{u_{i+1}}{u_i}
 =\left(1+\frac1{4(i+1)^2(4i+1)}\right)
   \frac{4(P-i)(P+i+1)}{(2P-2i-1)(2P+2i+3)} .
$$
Thus at fixed $i$,
$$
 h_i=\lim_{P\to\infty}\frac{u_i}{u_0}
      =(4i+1)\binom{2i}{i}^2/16^i .
$$
These numbers increase from one and stay below two, since the product
of the first factors is bounded by
$\exp(\sum_{i\ge0}1/(4(i+1)^2))<2$.

Retain any finite set of terms in the equation for $u_i$, divide by
$u_0$ and take the limit. Positivity shows
$\sum_{j\ne i}w_{ij}h_j\le h_i$ even on the infinite half-line.
For $x=2i$, $y=2j$ write
$A=1/((x-y)^2-1)$ and $B=1/((x+y+1)^2-1)$.
Direct factorization gives $w_{ij}=A+B+AB$. On the omitted tail
$j\ge p$ we have $h_j\ge h_i$, so
$$
 1-\sum_{j<p,\ j\ne i}w_{ij}h_j/h_i
     \ge \sum_{r=p-i}^\infty\frac1{4r^2-1}
     =\frac1{4(p-i)-2}\ge\frac1{4p-2}.                       \tag{2}
$$
Gershgorin applied to $\operatorname{diag}(h)^{-1}G\operatorname{diag}(h)$
now proves the stated lower bound. It survives decreasing any edge
weights, with symmetry and the unit diagonal preserved.

## 2. Positive low-rank pieces

Use the [dyadic cover](spin-phase.md#4-a-sparse-approximate-frame-with-an-exact-comparison-frame).
Handle immediate neighbors individually. Every other ordered pair
$i<j$ belongs to one coarsest pair of dyadic boxes of width $b$ with
starting indices $I,J$, where $J-I$ equals $2b$ or $3b$ and the
parents are adjacent. Intersect boxes with the active indices.

Put $c=d_{I-1}$, $X_i=d_i-c$, $Y_i=d_{i-1}-c$ and $Z_j=a_j-c$.
For these boxes $0\le Y_i\le X_i\le Z_j/2$. Indeed, from
$2I-1$ to $2i+1$ the displacement is at most $2b$, and to $2j$
it is at least $4b+1$. Use convexity of $x(x+1)/2$, starting at
zero instead if $I=0$. Consequently
$$
 w_{ij}=\frac{a_i+a_j}{(Z_j-X_i)(Z_j-Y_i)}
      =(a_i+a_j)\sum_{t\ge0}
           \frac{\sum_{s=0}^t X_i^s Y_i^{t-s}}{Z_j^{t+2}} .
$$
Keep $0\le t\le L$. There are at most $2(L+1)$ nonnegative
rank-one terms per box pair, since only the numerator $a_i+a_j$
needs splitting. The relative tail is at most
$\eta=\sum_{t>L}(t+1)2^{-t}=(L+3)2^{-L}$. Denote the resulting
edge weights by $\widetilde w$ and the unit-diagonal matrix by
$\widetilde G$. The scaling (2) bounds the absolute row sums of
$\operatorname{diag}(h)^{-1}(\widetilde G-G)\operatorname{diag}(h)$
by $\eta$. Symmetry before similarity then gives
$\|\widetilde G-G\|_2\le\eta$.

For each rank-one piece of $h_i h_j\widetilde w_{ij}$ write the
entries as $M u_i v_j$ with probability vectors $u,v$. Skip zero
pieces. Use the [weighted Haar construction](spin-phase.md#4-a-sparse-approximate-frame-with-an-exact-comparison-frame)
on these two sides. One column has entries $\sqrt M(u,-v)$.
Private columns on the first side are
$\sqrt M\operatorname{diag}(\sqrt u)H_u$ where $H_u$ has orthonormal
columns spanning $\sqrt u^\perp$ on its support, and similarly on
the second side. Use binary splits of the support and normalized
differences of the two child vectors. Each row touches at most
one private column per depth. This gives exactly the Laplacian of
the piece. Divide each row $i$ by $h_i$ and combine all pieces,
including the adjacent edges. The squared norm so far is
$\sum_j\widetilde w_{ij}h_j/h_i$ with $j\ne i$. Supply one extra
coordinate per row for the square root of the slack in (2), using
the truncated weights.

The resulting frame $\widetilde V$ has
$\widetilde V\widetilde V^T=\widetilde G$.
There are at most four box partners per site per level. With
$\ell=1+\lfloor\log_2 p\rfloor$, the number of modes is at most
$2p+8p(L+1)\ell$ and each row has at most
$3+8(L+1)\ell(\ell+1)$ nonzeros. Denote the number of modes by $r$.

## 3. Returning to the original spectator

An exact comparison frame on the same $r$ modes is
$$
 V=G^{1/2}\widetilde G^{-1/2}\widetilde V,\qquad
 \|V-\widetilde V\|_2\le\tfrac12\sqrt{4p-2}\,\eta .
$$
The final factor $\widetilde G^{-1/2}\widetilde V$ has orthonormal
rows. The square-root difference bound follows by solving
$G^{1/2}X+X\widetilde G^{1/2}=G-\widetilde G$ by the integral of
$e^{-tG^{1/2}}(G-\widetilde G)e^{-t\widetilde G^{1/2}}$ for
$t\ge0$, using (2) for both matrices. Since the Clifford norm of
a real vector is its Euclidean length, the same error bound holds
on the whole controlled last-corner operation. For $m$ leaves,
$L=O(\log(2m/\epsilon))$ suffices to make their total error at most
$\epsilon/3$.

If a particular square factor $H H^T=G$ on $p/2$ spin qubits is
required, append clean spectator qubits to reach $r$ qubits.
Use the first Majorana of each of these $r$ sites for the sparse
calculation. The rows of $H^{-1}V$ form an orthonormal frame in
that $r$-axis span. Take a special orthogonal transformation sending
the original $p$ axes to those rows. Complete the frame arbitrarily,
using an unused axis for the determinant sign. A fixed spin lift
before the entire product and its adjoint after it conjugate the
exact $V$ action back to $H$. The spectator extension is then clean.
In fact $V$ and $\widetilde V$ have identical row span, so even the
truncated vectors return to the same $p$ axes before synthesis
errors. This conversion is once per global product. Adjacent
Givens elimination on $2r$ axes takes $O(r^2)$ plane rotations,
or $\widetilde O(p^2)$ gates at the chosen accuracy. All matrices
are public. One may take $H=G^{1/2}$.

The public constants can be generated at polynomial classical cost.
The exact $h_i$ have $O(p)$ bits and are bounded away from zero.
The truncated pieces only require rational powers of polynomial
size, and all square roots can be approximated to inverse-polynomial
absolute shares of the desired tolerance. In particular the row
slack and the minimum eigenvalues are protected by (2). For the
spectator rotation, orthogonalize to the remaining axes by eliminating
the known $p$ rows, avoiding any assumption that a prescribed
completion is well-conditioned. A rotation on a pair of negligible
entries may be skipped, with their norm charged as error. Only the
sparse row lists and fixed public rotation sequences enter the circuit.

## 4. Shifted terminal routing

Run the [terminal recursion](spin-phase.md#5-a-reduction-to-fixed-terminal-exchanges)
with the shifted generators. Any projective phase of the half exchange
cancels in its conjugation. The last-content test commutes with all
earlier generators, so transporting the last label is independent of
the choice of lift. For increasing matrix order run the last half
first, then bring the first half to the end in order, process it and
undo the exchange. No mask-dependent choice of lift is needed.

In a terminal interval of length $b$, the shifted generator rule
preserves its cell set, even when it rotates spin axes. Only the
original corners in that set can supply the last cell at a descendant
leaf. Keep their sparse row lists by sorted join from the parent.
At the root the join uses the public rows. For a child sort the
requested spectator modes, remove duplicates and route them to
the front of the parent's packet by a fermionic permutation.
Compute its phase by counting inversions on occupied positions.
The physical spin attached to the shifted tableau is separate
from this spectator. A prefix of the packet now contains the
complete Jordan–Wigner strings for every requested mode. Applying
a leaf uses a sequence of plane rotations, one generator and
inverse rotations on a polylogarithmic number of sites. Recompute
the child cell set after its action to undo the mode routing and
all joins, before a sibling can request any overlapping modes.
Publicly padded packets cost $\widetilde O(b)$ per node.
Compare to the dense exact $V$ only after undoing these routes.

The shifted exchanges must include any necessary action on the
shifted carrier's spin, including its parity convention. The
[separated-group case](terminal-exchange.md#6-shifted-terminal-exchange-and-the-pin-sign)
does not cover a general dense interval. Assign inverse-polynomial
shares of the remaining error to exchanges, rotations and their
adjoints. The sum of interval lengths is $m$ at each depth, so
quasilinear exchanges at each length would suffice.

The [numerical reference](../../../experiments/square_frame.py) and
[tests](../../../tests/test_square_frame.py) check the residues,
scaled slack, rank-one cover, sparse Gram and exact-frame comparison.
They do not compile a dense exchange.
