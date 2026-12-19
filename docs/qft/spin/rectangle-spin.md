# A Clifford transfer for nonsquare rectangles

The [square transfer](square-spin.md) extends to every rectangle
$R=(q^p)$ with even $p$ and $q>p$. Put $c=q-p$, $m=pq$ and
$\beta=(q+p-1,q+p-3,\ldots,c+1)$. Use the
[shifted convention](mixed-spin.md#2-a-prefix-compatible-shifted-convention)
on $V_\beta$ with generators $T_i$. As in the square case, two
calls to the same fixed unitary, or four coherent Clifford products,
replace the first mixed basis change by a one-sided converter, given
the inverse staircase map. A terminal horizontal domino necessitates
a change in the Clifford formula. The corrected collective Hamiltonian
has the old odd frequencies and an extra parity term of weight $pc$.

The product needs only $\widetilde O(pq)$ extra gates given
length-sensitive shifted exchanges. The staircase map still lives
at area $\Theta((p+q)^2)$. Section 5 removes this area overhead
for thin rectangles in exchange for a different basis change with
multiple output shapes. All these large circuit primitives remain open.

## 1. A local correction at the last box

Write $\gamma_i$ for the shifted spin axes, $W$ for an additional
spin with $p$ axes $\Gamma_i$, and $\Pi_T,\Pi_W$ for their parities
with convention $\Pi=\mathrm i^{d/2}\prod_{i=1}^d\gamma_i$. Set
$\chi=\Pi_T\Pi_W$. For last content $x=c,c+2,\ldots,c+2p-2$
write $P_x$ for its projector and put
$$
 a_x=x(x+1)/2,\qquad d_x=c/\sqrt{2a_x},\qquad
 b_x\cdot b_y=\frac{a_x+a_y-c^2}{a_x+a_y-(a_x-a_y)^2}.
$$
The diagonal is $1-d_x^2$. Section 5 gives a real frame spanning
$\mathbb R^p$. With $\alpha=\gamma_m$ take
$$
 D_m=\sum_x P_x D_x^{\rm end},\qquad
 D_x^{\rm end}=\Gamma(b_x)-\mathrm i d_x\alpha\chi.
$$
This is a Hermitian involution since the two terms anticommute.
It commutes with the first $m-1$ letters. Indeed both $\alpha$ and
$\chi$ anticommute with every earlier generator. Transport by
conjugation gives covariant $D_j$ for every label. All anticommute
with $\chi$.

Here is a direct verification of the Clifford relations. The last
two cells either occupy distinct original corners in both orders
or finish the bottom row in just one order. The latter is the
horizontal domino with contents $c-1,c$. A terminal operation on
$W$ alone would be identical for the two labels on that block,
giving anticommutator $2I$.

Write $x$ for the last content and $y$ for the preceding one.
In the two-order case set $t=T_{m-1}$ and abbreviate the terminal
operators by $X,Y$. In this basis
$$
 t=\begin{pmatrix}g&bv\\bv&h\end{pmatrix},\qquad
 g=\frac{\sqrt{a_x}\alpha-\sqrt{a_y}\gamma_{m-1}}{a_x-a_y},
 \quad v=(\alpha-\gamma_{m-1})/\sqrt2,\quad
 b^2=1-\frac{a_x+a_y}{(a_x-a_y)^2},
$$
with $h$ given by exchanging $x,y$ in $g$ and $gv=-vh$.
The upper off-diagonal of $tD_mt$ divided by $b$ equals
$gXv+vYh=Xgv-gvY$. The difference is
$[g,X]v+v[Y,h]=0$ since $d_x\sqrt{a_x}=d_y\sqrt{a_y}$ and
$\chi v=-v\chi$. Thus the corresponding anticommutator block
vanishes by $X^2=Y^2=I$. On the first diagonal its half is
$$
 (1-b^2)(1-d_x^2)+b^2 b_x\cdot b_y-\frac{d_x^2}{a_x-a_y}=0.
$$
Here $\{\alpha,g\alpha g\}/2=I/(a_x-a_y)$ and
$v\alpha v=-\gamma_{m-1}$. The second diagonal follows by exchange.
For the domino take just $g$, $b=0$, $a_x-a_y=c$ in the same
calculation, giving $1-d_c^2-d_c^2/c=0$. Covariance proves the claim.

## 2. Resolving the orientation

Factor $T_i=S_i(D) Z_i$ as in the
[square argument](square-spin.md#2-the-remaining-ordinary-representation-has-to-be-square),
where $S_i(D)=\mathrm i\Pi_D(D_i-D_{i+1})/\sqrt2$.
The two parities $\Pi_D,\chi$ commute with one another and both
anticommute with the $D_i$ and $T_i$. Thus $E=\Pi_D\chi$ is a
Hermitian involution commuting with $D,T$. For the shifted JM
operator $L_m$ the terminal formula gives
$$
 [L_m,D_m]=-\mathrm i\sqrt2 c\chi
          =-\mathrm i\sqrt2\Pi_D J_m(Z),
 \qquad J_m(Z)=\sum_{j<m} Z((j\,m)).
$$
Consequently $J_m(Z)=cE$. This permits two orientations.
Replace $D_i$ by $D_i'=E D_i$. Their parity is unchanged since
$m$ is even. Their new ordinary residual has generators $E Z_i$,
so its last JM operator is $cI$. Every removable corner has
content $c$, forcing one rectangle of size $m$ and width minus
height $c$. This is $R$. In the resulting decomposition
$$
 V_\beta\otimes W\simeq B\otimes[R]\otimes L
$$
$B$ is the spin for the corrected axes and $\dim L=\dim W=w=2^{p/2}$
by [the two dimensions](mixed-spin.md#1-the-two-maps).

Importantly $E$ acts trivially on $W$. It commutes with $L_m$,
hence with $P_x$ and with $\alpha$ since every $a_x>0$. It
commutes with $\chi$, so $[E,\Gamma(b_x)]P_x=0$ by the terminal
equation. The commutator commutes with $T$, and averaging $P_x$
under $T$ gives $p_x I$ with $p_x=g^{\beta-\square_x}/g^\beta>0$
by the shifted path trace argument in
[the square compression](square-spin.md#3-a-collective-hamiltonian-on-an-unknown-copy-space).
Hence $E$ commutes with every $\Gamma(b_x)$, proving the assertion.

## 3. The parity term on the copy space

Take an explicit conjugate basic spin $A$ with axes $\bar\gamma_i$.
Let $H=\sum_i\bar\gamma_i D'_i$ and $P=\prod_i\bar\gamma_i D'_i$.
The ordinary action $\overline S\otimes T$ has $R$ isotype
$[R]\otimes K\otimes W$. The top $H=m$ is the Bell space on
$A,B$ times $[R]\otimes L$. Applying all ordered corrected blades
to this top gives the exterior powers of the permutation module
tensored with $[R]\otimes L$. A blade of degree $s$ gives $r=s$
negative pair labels for even $s$ and $r=m-s$ for odd $s$.
Thus $P=(-1)^r$ and $H=m-2r$.

The rectangle restriction to two blocks still has complementary
pairs with multiplicity one. Self-transpose subdiagrams in $R$
are exactly those in its $p$ by $p$ square. Counting $R$ copies
by **blade degree** $s$ gives the polynomial
$$
 (\dim L)\prod_{j=1}^p(1+z^{2j-1}).
$$
In particular $\dim K=w\dim L$. The distinction between $s$ and
$r$ is essential because the rectangle has lost transpose symmetry.

Split each $P_x$ by the two signs of $M=-\mathrm i\alpha\Pi_T$,
writing $P_{x,\pm}=P_x(I\pm M)/2$. Each projector compresses to
$(p_x/2)I$ on the $R$ isotype. Indeed they commute with the first
$m-1$ letters and $[R]$ restricts irreducibly there. The group
average of $P_xM$ vanishes since every commutant operator commutes
with $\alpha$ while $\alpha$ negates $P_xM$ under conjugation.
Thus the two averages agree, which proves the compression by
Schur's lemma. Also $E$ commutes with $M$ since it commutes with
$\chi,\Pi_W,\alpha$.

On this isotype write $N_{x,\pm}$ for the compression of
$\bar\gamma_m E P_{x,\pm}$ divided by $p_x/2$, suppressing the
identity on the carrier. They are Hermitian contractions on $K$.
Set $G_{x,\pm}=\Gamma(b_x)\pm d_x\Pi_W$. The terminal compression
now reads
$$
 H=m\sum_{x,\pm}(p_x/2)N_{x,\pm}\otimes G_{x,\pm}.
$$
Every $G_{x,\pm}$ is a Hermitian involution. Their sums span the
original $p$ Clifford directions, hence they generate the whole
matrix algebra on $W$. On each top vector written as a matrix
$F:W^*\to K$, saturation gives $N_{x,\pm}F=F G_{x,\pm}^T$.
As in the square proof the $\dim L$ orthogonal top vectors
give $w$-dimensional isometric images filling $K$. Thus all the
$N_{x,\pm}$ are the corresponding transposes in one common basis
with a trivial factor $L$.

Diagonalize $m\sum_x p_x b_x b_x^T$ in orthonormal directions
$u_j$ with eigenvalues $h_j>0$. Denote the axes $\Gamma(u_j)$
by $W_j$, their hidden transposes by $K_j$ and put $Z_j'=K_j W_j$.
Averaging the two signs eliminates the mixed terms, so
$$
 H=\sum_j h_j Z_j'+h_0 P,\qquad
 h_0=m\sum_x p_x d_x^2,\qquad P=\prod_j Z_j'.
$$
To verify the parity identity, physically $P=\bar\Pi_A\Pi_D
=(\bar\Pi_A E\Pi_T)\Pi_W$. The parenthesized operator acts on
the pre-$W$ copies. Its product with $\Pi_W$ fixes the top, so
by the same spanning matrices it acts as $\Pi_W^T$ there.
The product of all $Z_j'$ is exactly $\Pi_W^T\otimes\Pi_W$
because both orthogonal determinant signs cancel.

A negative set $J$ among the $p$ pairs gives
$r=\sum_{j\in J}h_j+h_0\mathbf1_{|J|\ {\rm odd}}$,
with $r$ of the same parity as $|J|$. For even $J$ the degree
$s$ is the sum over $J$. For odd $J$ it is the sum over $J^c$,
since $h_0+\sum h_j=m$. Complementing odd subsets permutes them
as $p$ is even. Thus every subset sum occurs as an integer degree.
Comparison with the degree polynomial above gives exactly
$$
 h_j=2j-1\quad(1\le j\le p),\qquad h_0=m-p^2=pc .
$$

## 4. Two uses of one fixed swap still suffice

Choose the physical rotation
$$
 U=\exp(\mathrm i\pi(-1)^{m/2}P/4)\exp(\mathrm i\pi H/4).
$$
On the isotype, $W_j$ anticommutes with $P$ and every $Z_i'$
except $Z_j'$. Since $pc$ is even, its parity term contributes
only $\mathrm i^{pc}$ to conjugation by the second exponential.
The result before the first exponential is
$\mathrm i^{m-h_j} P K_j$. After both it is $(-1)^{j-1} K_j$.
On the full space the same calculation with $m$ frequencies one
and no extra term gives $U\bar\gamma_i U^\dagger=D'_i$ and
$U D'_i U^\dagger=\bar\gamma_i$.

Two **raw** selectors suffice per $U$. Compute the joint signs
of $\bar\gamma_i D_i$ by the Walsh sandwich in the
[square protocol](square-spin.md#4-transfer-all-the-copy-axes-at-once).
Their product is $P$ since $E^m=I$. The explicit parity
$\bar\Pi_A\chi$ commutes with all the raw pairs by two sign
changes. Read it coherently along with the signs. Its product
with $P$ is precisely $E$. Multiply the raw sign sum by this
bit's eigenvalue to obtain $H$, phase by the two exponentials
and undo. This needs no separate volume product or convention
for the overall sign of a hidden parity.

Pad $R$ to the [ordinary staircase](mixed-spin.md#1-the-two-maps)
of side $k\ge p+q-1$ divisible by four. Its shifted counterpart
contains $\beta$. After the inverse staircase map the prefix
is supported on $\beta$ by tensor reciprocity and §2, exactly as
in [the square converter](square-spin.md#5-obtaining-the-square-converter).
Normalize the tail parity. To map $S_i$ to $\bar S_i$, use the
odd-axis blade. It sends $\gamma_i$ to
$(-1)^{m/2-1}\bar\gamma_i$ and the real spin parity to
$(-1)^{m/2}$ times itself. The signs multiply to $-1$ for
both even and odd $m/2$, as required by conjugating $\mathrm i$.

Prepare $W,W'$ in the signed Bell state of the square protocol,
apply $U$ and swap $W,W'$. All $Z_j'$ are positive, so $H=m$.
Apply $U$ again with the supplied spin $Y$ replacing $A$. First
apply spin parity on $Y$ if $m/2$ is even, since
$\bar S_i=(-1)^{1+m/2} S_i(\bar\gamma)$. This inserts the
corrected spin lift into $B$, with $A,Y$ in the same idle Bell
state convention as in the square construction. Explicitly its
matrix in $Y,A$ order is a normalized blade intertwining
$\gamma_i$ with $\bar\gamma_i$. Use the even axes if $m/2$
is even and their complement if $m/2$ is odd. The one-sided output is
$V_\beta$ with coherent spectator work. The forward staircase
map on the other spin and the padded output gives the exterior
coupling. All steps reverse on their images.

## 5. Avoiding the staircase on thin rectangles

For this variant keep **every operation at size $m=pq$**. Suppose
we have a one-sided intertwiner and its inverse on its image,
$$
 C_\beta:A_m\otimes V_\beta\longrightarrow
                   \bigoplus_\nu[\nu]\otimes Y_\nu .
$$
Require access to just one known copy in the $R$ output. That is,
we can prepare $|v\rangle_R|y_R\rangle$ for every supplied
$|v\rangle_R$, in the image of $C_\beta$, with the same $y_R$.
A full decomposition with standard multiplicity labels gives this
for free by §3, since the $R$ multiplicity is $w^2=2^p$ and the
two basic spin conventions are equivalent. An arbitrary one-sided
encoding alone need not identify such a state.

Use $C_\beta^\dagger$ on this copy, normalize the basic lift, and
run the two transfers above. This gives the required first arrow
on $[R]\otimes\overline A_m$. Apply $C_\beta$ itself to the output
and the other spin of the mask. The result is the complete one-sided
exterior coupling, with the old copies as work. This also works
on any input padded to $R$, by keeping the original size prefix
on the final output. The same argument works for the square.
For even prefix size the cost is
$$
 2\,{\rm cost}(C_\beta)+2\,{\rm cost}(U)
       +{\rm cost}(y_R)+\widetilde O(pq)
$$
for a forward extraction, with its physical reverse available.
In particular the selector need not pay for a $q$-by-$q$ square
when $p$ is small. Supplying this version still would not cover
arbitrary input shapes at quasilinear area. A hook with both arms
of length $\Theta(n)$ needs a rectangle of area $\Theta(n^2)$.
The [two unrestricted pads](mixed-spin.md#7-two-fixed-spin-couplings-at-quasilinear-area-for-unrestricted-inputs)
avoid that rectangle using a different pair of hypotheses.

## 6. Sparse implementation and checks

For the [sparse square construction](square-frame.md) use the
following modifications. Index $x=c+2i$ and write $A_i=a_x$,
$B_i=a_{x+1}$ including $B_{-1}=a_{c-1}$. The partial fractions are
$$
 G_{ij}=\frac1{2x+1}
 \left(\frac{(x+1)^2-c^2}{B_i-A_j}
            -\frac{x^2-c^2}{B_{i-1}-A_j}\right).
$$
Use positive residues $u_j$ in
$$
 \frac{\prod_{i=0}^{p-1}(z-B_i)}{\prod_{j=0}^p(z-A_j)}
          =\sum_{j=0}^p\frac{u_j}{z-A_j}.
$$
They sum to one by the leading coefficient. Evaluating at all
$B_i$ and using the zero second numerator at $i=0$ gives
$\sum_{j=0}^p G_{ij}u_j=0$ for $i<p$. With $w_{ij}=-G_{ij}$
off the diagonal, the scaled diagonal slack is
$$
 G_{ii}-\sum_{j<p,\ j\ne i}w_{ij}u_j/u_i
       = w_{ip}u_p/u_i
       \ \ge\ \frac{1}{4p(p+1)(c+2p+1)} .
$$
Indeed $A_i+A_p-c^2\ge p(c+2p+1)$ and
$A_p-A_i\le2p(c+2p+1)$. The residue product for $u_p$ has factors
$(A_p-B_j)/(A_p-A_j)\ge1-1/(2(p-j))$ by convexity of $a_x$.
Their product is at least $1/(p+1)$ by comparison with
$\prod_{r=1}^p r/(r+1)$. Scaled Gershgorin proves positive
definiteness with this same lower bound.

In each separated block of [the dyadic cover](square-frame.md#2-positive-low-rank-pieces)
use the shift $B_{I-1}$ at the left boundary and split the weight
numerator as $(A_i-c^2/2)+(A_j-c^2/2)$. The denominators and
convexity estimate are unchanged. For the weighted Haar construction
scale by $u_i$ and complete each row to squared norm $G_{ii}$.
The same truncation estimate holds since $G_{ii}\le1$.
The inverse-polynomial slack permits logarithmic truncation degree.
The residues and shifted hook probabilities are public rationals
of polynomial bit length.

One extra local Clifford direction handles $\Pi_W$. Append a
qubit in the $X$-eigenstate $(-1)^{p/2}$. On this subspace the
next Jordan–Wigner axis $Z_1\cdots Z_{p/2} X_{\rm extra}$
equals $\Pi_W$. Rotate this axis to an extra reserved sparse
direction at the same time as the original $p$ axes, using the
[global frame conversion](square-frame.md#3-returning-to-the-original-spectator).
The coefficient $-\mathrm i\gamma_m\Pi_T$ acts on the last
shifted spin qubit only, because its leading parity string cancels.
Thus a leaf applies a unit vector of sparse axes controlled by the
terminal corner and this single-qubit observable. Include the
reserved direction in every nonempty packet. Undo all routes and
the global rotation before clearing the added qubit. This gives
the same $\widetilde O(p^2+m)$ overhead and operator-error allocation
as for the square, conditional on shifted exchanges of each length.

The [reference](../../../experiments/rectangle_spin.py) and
[tests](../../../tests/test_rectangle_spin.py) check the domino
and two-order blocks, the public spectra, both orientations and the
corrected transfer on the full $(3,3)$ isotype at six letters.
After spin insertion and Bell erasure the test checks a $160$ by
$160$ unitary and its intertwining on all five generators. This
uses all four input copies at once.
The tests use dense matrices for that example. They do not
supply fast dense exchanges or the staircase circuit.
