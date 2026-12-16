# A whole panel as two ordered orthogonalizations

15 December 2026. This is an exact factorization for the
[fixed panel exchange](../routing/band-routing.md), including arbitrary
skew endpoints and arbitrary positive or negative signed runs.
It addresses the rectangle without pending match bits. The factorization
eliminates the internal grid of shapes. It leaves a difficult unitary
change of basis, with explicit examples where naive projection is
exponentially expensive.

## 1. One common Gram matrix

Fix $\kappa\subseteq\mu$ and take $D\ge\ell(\mu)$. The two panels
are lists $A,B$ of runs $(h,\sigma)$. A negative run corresponds
to $W_h^-=\bigwedge^h\mathbb C^D$ and a positive one to
$W_h^+=\operatorname{Sym}^h\mathbb C^D$. Put
$$
 W=\bigotimes_{a\in A}W_a\otimes\bigotimes_{b\in B}W_b,
 \qquad w=\mu-\kappa .
$$
Use *labeled* tensor slots in this fixed order on both sides of the
exchange. An ordinary tensor flip identifies the output factors with
the same slots. There is no sign for flipping two entire factors.
Use increasing row index inside each normalized exterior occupation.

Let $Q_\lambda$ be the polynomial $U(D)$ representation with unit
highest vector $q_\lambda$. On the weight-$\mu$ space of
$Q_\kappa\otimes W$, let $P$ be the orthogonal projector onto
the common kernel of the simple raising operators $E_{i,i+1}$.
Define a positive contraction on the fixed occupation space $W[w]$ by
$$
 G=(\langle q_\kappa|\otimes I)P(|q_\kappa\rangle\otimes I).
$$
Section 3 computes $G$ with no $Q_\kappa$ register.

For either order $o=AB,BA$, list all signed chains from $\kappa$
to $\mu$ in **decreasing lexicographic order** of the sequence of
prefix shapes, comparing row lengths from the top. Let $X_o$ send
each chain to the product of occupation vectors of its successive
row increments, routed to their labeled slots. This is a column
selection matrix. Put
$$
 R_o^\dagger R_o=X_o^\dagger G X_o,
$$
with $R_o$ upper triangular and positive diagonal. Both such Gram
matrices are positive definite whenever the sector is nonempty.
The entire exchange in the normalized signed basis is
$$
 \boxed{\displaystyle
 U_{BA\leftarrow AB} =
 R_{BA}^{-\dagger}\, X_{BA}^\dagger G X_{AB}\, R_{AB}^{-1}.}       \tag{1}
$$
The middle matrix and both normalizations use just one $G$.
Changing the order of orthogonalization or substituting a positive
square root for $R_o$ can change the answer.

For a determinant version, write $a_i,b_j$ for the columns of
$X_{AB},X_{BA}$, and $A_{<i},B_{<j}$ for their preceding columns.
Set $H_A=A_{<i}^\dagger G A_{<i}$ and
$$
 u_i=a_i-A_{<i}H_A^{-1} A_{<i}^\dagger G a_i
$$
with empty corrections zero. Define $H_B,v_j$ similarly.
Then $U_{ji}=v_j^\dagger G u_i/(\|v_j\|_G\|u_i\|_G)$.
Taking the Schur complement of the upper-left two blocks gives
the following determinant expression for the numerator.
$$
 \frac{1}{\det H_B\det H_A}
 \det\begin{pmatrix}
 H_B & -B_{<j}^\dagger G A_{<i} & B_{<j}^\dagger G a_i\\
 0 & H_A & -A_{<i}^\dagger G a_i\\
 b_j^\dagger G B_{<j} & -b_j^\dagger G A_{<i} & b_j^\dagger G a_i
 \end{pmatrix}.
$$
Here the upper-left block is block triangular. The norms are
successive square roots of ratios of principal Gram determinants.
These determinants can be exponentially large in **dimension**.
The useful factorization is (1) with the row operators below.

## 2. Why this is the physical unitary, including phases

Realize $Q_\kappa$ in the tensor power of $\mathbb C^D$ with a
fixed preceding tableau of shape $\kappa$. Schur–Weyl duality
identifies the highest-weight multiplicity at $\mu$ with the skew
Young action on the added positions. The ordinary permutation of
the added tensor factors acts in Young orthogonal convention.
Restrict each run to its specified character. Tensoring by an
exterior or symmetric power is multiplicity free by Pieri. Thus
the highest space in $Q_\kappa\otimes W$ has an orthonormal
basis $C_o$ given by precisely these signed chains. Equivalently
expand each run with its normalized [signed skew vector](../induction/batched-induction.md).
In the common labeled tensor slots the physical exchange is
$C_{BA}^\dagger C_{AB}$.

The coefficient of $q_\kappa\otimes X_o(x)$ in chain state
$C_o(y)$ is zero unless every prefix shape of $y$ dominates
the corresponding prefix shape of $x$. Indeed the tensor prefix
of the former belongs to the representation of its specified
prefix shape, while the latter has weight equal to its own
prefix shape. Every weight is dominated by its highest weight.
The coefficient matrix $C_o^\dagger(q_\kappa\otimes X_o)$
is therefore upper triangular in the specified order.

For the diagonal, fix the Schur–Weyl phases so that the coefficient
$z_T$ of the row word of a standard tableau $T$ in its highest
vector is positive. The following formula also proves this choice
is compatible with the positive off-diagonal Young convention:
$$
 z_T^2 =
 \prod_{(\lambda\to\lambda+e_i)\text{ in }T}
 \prod_{j<i}\left(1-\frac1{\lambda_j-\lambda_i+i-j}\right).
                                                               \tag{2}
$$
For the column-reading tableau the highest vector is a product
of initial coordinate wedges. The product in (2) telescopes to
one reciprocal factorial per column. For an adjacent legal swap,
let the higher path add the upper box first. Its own row word
has zero coefficient in the lower path by prefix dominance.
The adjacent generator therefore makes the lower path's diagonal
coefficient the higher one's times $\sqrt{1-1/d^2}$, with $d$
the difference of the two addable contents. In (2) the same ratio
of squares follows by comparing the one factor for that row pair
before and after the first box was added. Adjacent swaps connect
all standard orders, proving the assertion.

Inside a run choose the word consisting of the added rows from
top to bottom. Among all allowed orders its prefixes dominate
every other order. As above only the corresponding standard
path contributes to its row-word amplitude. Passing from this
word to the normalized occupation multiplies the coefficient
by $\sqrt{h!/\prod_i n_i!}$ for row increments $n_i$.
For a negative run the content order of this word is decreasing,
so the signed skew coefficient contributes
$(-1)^{\binom h2}$. Positive runs have positive coefficients.
Consequently the overall diagonal sign is the same for every
chain in either order. It cancels between the two frames.

For clarity, write $d_{ji}=\lambda_j-\lambda_i+i-j$ for the
gap at the start of one run. The squared triangular pivot is
the product over its runs of the following strictly positive
numbers:
$$
 \begin{aligned}
 p_-&=\prod_{i:n_i=1}\ \prod_{j<i:n_j=0}
                   \frac{d_{ji}-1}{d_{ji}},\\
 p_+&=\prod_i\prod_{j<i}\prod_{t=1}^{n_i}
                   \frac{d_{ji}-t}{d_{ji}+n_j-t+1}.
 \end{aligned}                                                 \tag{3}
$$
For a vertical run the factors in (2) for two selected rows
cancel those of the signed skew coefficient squared.
For a horizontal run the within-row skew products cancel the
factorials. Between rows $j<i$ the skew terms for box $t$ in row
$i$ telescope to $(d_{ji}-t)/(d_{ji}+n_j-t)$. Multiplying by
the next factor in (2) gives the displayed ratio. The initial
tableau coefficient cancels against $z_{T_\kappa}$.

Since $C_o$ spans the image of $P$, projection of the occupation
columns has the ordered QR decomposition $C_o R_o$ up to the
common sign. Taking the overlap proves (1), with no freely
chosen multiplicity gauge.

## 3. Eliminate the entire preceding representation

The next factorization of $G$ uses the Asherova–Smirnov–Tolstoy
extremal projector, in the form given by
[A. Molev, Theorem 2.8 and §2.3](https://arxiv.org/pdf/math/0211289#page=17).
For $i<j$ put
$$
 \delta=\kappa_i-\kappa_j+j-i,\quad
 \Delta=\mu_i-\mu_j+j-i,\quad h=w_i-w_j=\Delta-\delta .
$$
Decompose the occupation factors for rows $i,j$ under their
collective $SU(2)$ action. Write $s$ for twice the spin and
$q=(s-h)/2$ for the number of lowerings from its top on this
weight. Define $T_{ij}$ spectrally by
$$
                 T_{ij}(s)=\frac{\binom{\delta-1}{q}}
                                   {\binom{\Delta+q}{q}} .     \tag{4}
$$
A binomial with $q$ exceeding its nonnegative top is zero.
Then on $W[w]$
$$
              G=\prod_{i<j}^{\rm lex}T_{ij}.                  \tag{5}
$$
This is an ordered product of collective row-pair contractions.
The records involved are the signed runs, independent of any
interior shapes.

To derive it, use the normal order $(1,2),(1,3),\ldots,(2,3),\ldots$
in lexicographic order. With $(a)_k$ denoting the rising factorial,
the cited extremal projector has factors
$$
          \sum_{k\ge0}\frac{(-1)^k E_{ji}^k E_{ij}^k}
                               {k!(\Delta+1)_k}
$$
on the weight $\mu$. Here initially the operators act on **all**
factors. Each factor has weight zero, so its denominators are
the fixed displayed scalars. The sums terminate and all denominators
are positive. The product kills the raising operators on its output,
is self-adjoint and fixes highest vectors, hence equals $P$ there.

Expand the collective root powers according to which operations
hit $Q_\kappa$. In evaluating the product from the right, a row
block of fixed $i$ is encountered in decreasing $j$. At its start
the first $i$ coordinates of the preceding carrier still equal
$\kappa_1,\ldots,\kappa_i$. For each pair let $a_j$ be the number
of lowerings on that carrier minus its number of raisings.
After processing the suffix $j\ge k$ the defect of its first $i$
coordinates is $\sum_{j\ge k}a_j\ge0$ by weight dominance. The
increase of the row-index-weighted sum on that carrier in this
whole block is
$$
        \sum_{j>i}(j-i)a_j=\sum_{k>i}\sum_{j\ge k}a_j\ge0.
$$
It is strictly positive if any operation acts nontrivially on the
carrier. At the first such pair the raisings act before the
lowerings and would violate dominance, so a nonzero term must
first lower. Hence a return to the highest vector after *all*
blocks requires zero operations on the preceding carrier.
We can remove that carrier from every root operator while keeping
the denominators unchanged.

On the remaining weight, $E_{ji}^k E_{ij}^k$ has eigenvalue
$q^{\underline k}(h+q+1)_k$. The finite binomial summation
$\sum_k(-1)^k\binom qk (b)_k/(c)_k=(c-b)_q/(c)_q$
with $b=h+q+1$, $c=\Delta+1$ gives (4). One can verify the
summation first for $0<b<c$ by averaging $(1-x)^q$ under a
beta density and then by polynomial continuation in $b$.
Since $q+h\ge0$, (4) is in $[0,1]$.

Rows with $w_j=0$ give the identity in that pair. If $w_i=0$
and $w_j>0$, then $q=w_j$ and (4) is the scalar
$(\delta-w_j)/\delta>0$. The product of all such scalars cancels
from (1). Thus the active row indices and their shifted length
differences suffice, even on a short interval inside a huge skew
word. Their original spacings matter. Replacing them by consecutive
row indices without modifying the gaps would change (4).

## 4. A short antichain and a conditioning obstruction

Take a skew interval of $b$ boxes in distinct rows and columns,
one singleton factor per label. All orders are legal. Record a
basis state as the assignment of labels to occupied rows. Identify
the $b$ active rows by their original coordinates, omitting
inactive scalars as above. For two occupied rows the symmetric
and antisymmetric channels have twice-spins 2 and 0. Equation (5)
becomes the rational matrix product
$$
 G_0=\prod_{i<j}^{\rm lex}
                 \frac{\delta_{ij} I-S_{ij}}{\delta_{ij}+1},
                                                               \tag{6}
$$
where $S_{ij}$ swaps the labels of those two rows. Each
$\delta_{ij}\ge2$. This acts on the regular permutation space.
It commutes with every relabeling $L(g)$ of the labels themselves.
Order the basis by the row word in increasing lexicographic
order, which gives decreasing prefix shape order. Let
$R^\dagger R=G_0$ be the upper Cholesky factor. Equivariance of
projection, or (1) applied to this complete set of columns, gives
$$
    \rho_{\mu/\kappa}(g)=R L(g)R^{-1}
        = Z L(g) Z^\dagger,\qquad Z=R G_0^{-1/2}.            \tag{7}
$$
Thus a *single* unitary independent of $g$ suffices for all
controlled permutations on this family. The positive square-root
basis alone would return $L(g)$, missing $Z$.

The exact largest and smallest eigenvalues of $G_0$ are
$$
         1,\qquad
         \prod_{i<j}\frac{\delta_{ij}-1}{\delta_{ij}+1}.
$$
Indeed each factor has those individual extreme singular values,
and the alternating and constant vectors attain the product bounds.
The product is positive by the projection identity. For a staircase
with $\delta_{ij}=c(j-i)$ and fixed integer $c\ge2$, the smaller
eigenvalue is $\exp(-\Theta(b\log b))$ by summing the inverse gaps.
This is a serious obstruction to black-box inverse square roots.
It gives no lower bound on implementing $Z$ directly.

## 5. Even a product of three square carriers can project poorly

When the incoming bands have fixed carrier shapes $\alpha,\beta$
and fixed tableau indices, Schur–Weyl duality replaces their tensor
slots by the two factors $Q_\alpha,Q_\beta$. The stable permutation
transports the tableau indices unchanged. The residual space is
$$
 \operatorname{Hom}_{U(D)}(Q_\mu,
             Q_\kappa\otimes Q_\alpha\otimes Q_\beta).
$$
This is a Littlewood–Richardson recoupling problem. It is a
restriction of the signed formula when the chosen indices impose
its characters. The following example concerns a natural attempt to
obtain the common space simply by preparing weights and projecting.

Set $D=2r$, $\kappa=\alpha=\beta=(r^r)$ and
$\mu=((2r)^r,r^r)$. In $Q_\kappa$ write $v$ for its top vector
and $v_-$ for the opposite extreme weight, supported on the bottom
$r$ rows. Then
$$
 \|P(v\otimes v_-\otimes v)\|^2
   =\frac{\dim Q_\kappa}{\dim Q_{2\kappa}}
   =\prod_{i\le r<j\le2r}\frac{r+j-i}{2r+j-i}
   \le (3/4)^{r^2}.                                         \tag{8}
$$
For the proof, the two top factors are the highest vector of
$Q_{2\kappa}$ under its unique Cartan inclusion
$J:Q_{2\kappa}\hookrightarrow Q_\kappa\otimes Q_\kappa$.
The middle factor is $Q_\kappa^*\otimes\det^r$, in which
$v_-$ identifies with the functional $v^\dagger$ after dropping
the determinant twist. The desired final irrep is $Q_\kappa$
after dropping the same twist. Contracting the second leg of $J$
with that dual factor defines $T:Q_{2\kappa}\otimes Q_\kappa^*
\to Q_\kappa$. This intertwiner has multiplicity one by tensor
adjunction and uniqueness of the Cartan inclusion. The partial
trace of $JJ^\dagger$ gives
$TT^\dagger=(\dim Q_{2\kappa}/\dim Q_\kappa)I$. The test vector
maps to $v$ under $T$ and has the required weight, giving (8)
by normalization and the Weyl dimension formula.

For $r=8$ this probability is about $2.45\times10^{-12}$.
This concerns the specified product input and projector. A method
that starts in recoupled coordinates or prepares correlated factors
could behave differently.

## 6. Coherent cost and checks

The two frames are exact isometries with the same image, so a
unitary implementation of one followed by the inverse of the
other would clean its scratch. With full-output error $\epsilon/2$
on each promised image, the exchange has error at most $\epsilon$.
One needs a uniform implementation over endpoints and lengths.
Neither dense QR nor amplification of the raw projection has
established the required cost. For $r$ active rows and order $r$
runs, even a separate linear pass over the runs for each of the
$\Theta(r^2)$ collective row pairs would give a cubic cost
before normalization. The remaining target is a direct **unitary**
change of basis exploiting cancellations between the triangular
factors and the ordered product. Equation (7) is a concrete
instance with no multiplicity or legality ambiguity.

The [dense reference](../../../experiments/square_panel.py) computes the
highest space by stacked raising operators using a column realization
of $q_\kappa$. A second calculation constructs (5) from the spectra
of the collective $E_{ji}E_{ij}$ on the panel alone. The
[tests](../../../tests/test_square_panel.py) check (1), (3), (5), (7)
and (8), including a $3\times3$ nonempty skew panel of dimension
63, sign changes and an empty run. The comparisons use independent
literal Young actions.
