# A one-box Hamiltonian for the unrestricted parity test

Let $g$ map positions to values in $[n]$. For sets of values $I$
and positions $J$, write
$$
       h(g)=|I\cap gJ|,\qquad H|g\rangle=h(g)|g\rangle .
$$
The [hybrid parity reduction](frame-bridge.md#5-a-physical-second-index-and-a-standard-first-index)
needs the phase $(-1)^{h(g)}$ with **one ordinary Young tableau**
and one physical carrier. One fixed choice at each odd size
suffices, $I$ even labels and $J$ the first $(n-1)/2$ positions.

Here are explicit Hamiltonians for this problem, with unrestricted
shapes and multiplicities. They also work with both indices on
[signed masks](sign-grid.md). The results concern the operator
and its approximation by short products. There is still a
normalization and circuit problem for the balanced phase.
The subsequent [collective row](ferrers-star.md) and
[ordered product](ferrers-batch.md) constructions give proposed
quasilinear access to the [normalized whole count](ferrers-sum.md).
The [parity bound](ferrers-norm.md) explains why applying
that access repeatedly still falls short.

* On two masks the compressed count needs only corner moves
  of weight $+1$ with a sorting sign, and a diagonal boundary
  subtraction of weight $-1$. No LR coefficients enter.
* Exponentiating the raw count fails already at $n=2$. An
  integer frequency average repairs it exactly. The same
  calculation works with one standard index.
* A second repair uses strictly monotone sequences of changes
  of color. It gives an exact Hermitian extension **without**
  the frequency average. Each endpoint of the deletion has to
  be corrected. Keeping $O(\log((n+2)/\epsilon))$ changes
  in each factor suffices for phase error $\epsilon$ on the code.
  This is an operator error including leakage. It counts color
  changes on word registers. A change of the displayed tableau's
  distinguished label is a separate operation.
* An explicit family has exponentially large norm outside
  the code before truncation. Even the short expansion can
  have large absolute weights. We do not obtain a quasilinear
  synthesis by applying the shared partition theorem to these
  terms as they stand.

## 1. The two realizations and the edge test

Use one-based indices. Let $J_+$ be the positive row-word
embedding of $[\lambda]$ of histogram $\lambda$ and $J_-$ the
alternating column-word embedding of histogram $\lambda'$,
in the [stable conventions](sign-grid.md#1-the-transform-and-its-signs).
Thus the two encodings of the physical Fourier column
$b^\lambda_{P,Q}$ used here are
$$
    E:\ |\lambda,J_+P,J_-Q\rangle,\qquad
    Y:\ |\lambda,P,J_-Q\rangle.
$$
The last word in $Y$ is just the compressed $b^\lambda_{Q,C}$ of
the hybrid reduction. Its expansion and inverse on the code
take sorted permutation operations. Neither $E$ nor $Y$ is
assumed available to implement the Hamiltonians.

Let $\partial_{vu}$ delete position $u$ and value $v$ on $g(u)=v$,
standardizing both remaining alphabets. It is zero otherwise.
Then $H=\sum_{v\in I,u\in J}\partial_{vu}^\dagger\partial_{vu}$.
Move $v,u$ stably to last on their two banks. It suffices to
describe $\partial_{nn}$. Its ordinary Fourier action is
$$
 b^\lambda_{P,Q}\longmapsto
 \begin{cases}
 \sqrt{p_x}\ b^{\mu}_{P^-,Q^-},&
       P,Q\text{ end in the same box }x,\quad\mu=\lambda-x,\\
 0,&\text{otherwise},
 \end{cases}
 \qquad
 p_x=\frac{d_\lambda}{n\,d_\mu}.                               \tag{1}
$$
Restrict the matrix coefficient to permutations fixing $n$
and compare the two Fourier normalizations. Thus the edge
projector deletes a common corner and adds back a possibly
different box with the same prefix on each bank.

## 2. What a visible word color says about the last box

Use positive tensor words for now, with histogram
$\alpha=\lambda$. Let $F_{ij}$ replace color $j$ by $i$,
summed over the first $n-1$ sites, and $F_{ii}$ count color
$i$ there. Put $c_i=\alpha_i-i$. On a branch with last box
in row $r$ write the embedded vector as $\sum_i h_i\otimes|i\rangle$.
For $a<b$ the highest-weight and last Jucys–Murphy equations are
$$
 F_{ab}h_i=-[i=a]h_b,\qquad
 c_r h_i=c_i h_i+\sum_{j>i}F_{ji}h_j.                          \tag{2}
$$
For the first, total raising acts by zero. Indeed it would leave
a weight with the first $a$ counts too large for the shape by
Schur–Weyl duality. For the second, the last swap sum has
component $\sum_j F_{ji}h_j$, and the terms $j<i$ each give
$-h_i$. The diagonal term is $(\alpha_i-1)h_i$. These identities
also apply to entangled inputs.

For a unit vector the squared norms $w_{ir}=\|h_i\|^2$ satisfy
$(c_i-c_r)w_{ir}=\sum_{j>i}w_{jr}$ by taking the inner product
in (2). Thus
$$
 w_{ir}=\frac1{1+c_i-c_r}
                 \prod_{a<i}\frac{c_a-c_r}{1+c_a-c_r}
                 \quad (i\le r),\qquad w_{ir}=0\quad(i>r).
                                                                    \tag{3}
$$
In particular $w_{rr}\ge1/r$. On the word obtained by
deleting the final letter $r$, $h_r$ is highest by (2).
It is $\sqrt{w_{rr}}$ times the positive embedding of the
prefix, with the same sign for every $r$. To check that sign,
use the mask with the remaining colors in sorted order. Its
stable permutation slides the final member of row $r$ to last
through the later rows. The coefficient from row reading to
row reading of the prefix followed by $r$ is positive, since
the shortest slide must take every positive off-diagonal
entry. This fixes the intertwiner by multiplicity one.
Equivalently, the sorted coefficient for every prefix can
be compared on its row-reading line.

For the negative word let $\alpha=\lambda'$ and use (3)
in transposed coordinates. Multiplying a word by its sorting
parity conjugates the signed action to ordinary slot permutation
times the global sign. The same calculation therefore holds
with the last column $j$ in place of $r$. In stable negative
coordinates the sign of deletion at the last slot is again
positive by sliding the last member of column $j$ to last
from column reading. At any position $u$, moving that slot to
last gives sign $(-1)^{\#\{t>u:B_t=B_u\}}$.

Write $w^+$ and $w^-$ for the two triangular arrays. At a
removable box $x=(i,j)$ the two endpoint weights satisfy
$$
                       w^+_{ii}w^-_{jj}=p_x .                    \tag{4}
$$
Indeed the factors in $w^+_{ii}$ are $(h-1)/h$ from the
hooks above $x$ in column $j$, and those in $w^-_{jj}$
are from the hooks to its left. Exactly those hooks change
upon removal. This is the cancellation behind the integer lift.

## 3. A signed boundary with no denominators

List all removable corners $x_a=(i_a,j_a)$ in increasing row,
and let $z_a=j_a-i_a$, strictly decreasing. On two words
let $D$ delete the final two colors if they form a removable
corner, retaining the new shape, and give zero otherwise.
Define $T$ as $D^\dagger D$ **minus** the diagonal indicator
that the visible color pair equals
$$
                 (i_{a+1},j_a)\quad\text{for some }a.            \tag{5}
$$
For arbitrary $(v,u)$ conjugate by the stable moves of §1.
Let $T_{I,J}$ be the sum. Its entries are integers.
We claim
$$
                       E^\dagger T_{I,J} E=H .                   \tag{6}
$$
Here and below an equality of compressed matrices alone
does not imply the corresponding statement for exponentials.

**Off the shape diagonal.** For $\lambda\ne\tau$ the only
common $(n-1)$-box predecessor can be $\mu=\lambda\cap\tau$.
The operations commute with both permutations of the first
$n-1$ letters, forcing this prefix on both sides of each
nonzero matrix element. On that prefix the row and column
deletion components both land in the true prefix copies.
By (4) the factor is $\sqrt{p_xp_y}$ with $x=\lambda/\mu$,
$y=\tau/\mu$, precisely (1).

**On the shape diagonal.** For the two true endings $x_r,x_s$
put $v_a=w^+_{i_a i_r}$ and $b_a=w^-_{j_a j_s}$. The compressed
diagonal equals
$$
          \sum_a v_a b_a-\sum_a v_{a+1}b_a=[r=s]p_{x_r}.         \tag{7}
$$
Indeed the endpoints force $s\le a\le r$ in the first sum,
and equality follows from (4) for $r=s$. For $s<r$ and
$s\le a<r$, formula (3) gives
$$
 v_{a+1}b_a=
 \frac{z_a-z_r}{z_s-z_r}v_a b_a+
 \frac{z_s-z_{a+1}}{z_s-z_r}v_{a+1}b_{a+1}.
$$
To see this, put $t=j_{a+1}-i_a$. Telescoping over the
intervening equal rows gives $v_a/v_{a+1}=(t-z_r)/(z_a-z_r)$,
and the equal columns give $b_{a+1}/b_a=(z_s-t)/(z_s-z_{a+1})$.
Summing the identity cancels the first sum exactly.
The compression is scalar on each pair of prefix carriers
by branching. This proves (6).

## 4. One standard index and a first exact repair

For the hybrid encoding $Y$, perform the same construction
with one substitution. At target $v=n$ and position $u=n$,
read the last displayed box $x_r$.

* At fixed shape and column word $B$ use the diagonal
  $$
       \sum_a w^+_{i_a i_r}
              \big([B_n=j_a]-[a>1][B_n=j_{a-1}]\big).
  $$
* For a distinct shape $\tau$ change $x_r$ to a legal new
  last box $y=(k,l)$ and the last color $j_r$ to $l$ with
  coefficient $\sqrt{w^+_{i_r i_r}(\lambda) w^+_{kk}(\tau)}$.
  Leave everything earlier fixed. Require $B_n=j_r$.

Conjugate on the two registers as in §1 and sum to give
$T^Y_{I,J}$. Equations (4) and (7) prove $Y^\dagger T^Y_{I,J}Y=H$.
This is also the partial compression of the first lift on
the row index alone.

Here is the first failure of direct exponentiation. At
$n=2$, $I=\{2\}$, $J=\{1\}$, in order of shapes $(2),(1,1)$
and lexicographic words, the matrices are
$$
 Y=\begin{pmatrix}
 1/2&1/2\\1/2&1/2\\1/\sqrt2&-1/\sqrt2
 \end{pmatrix},\qquad
 T^Y_{I,J}=\begin{pmatrix}
 0&0&0\\0&1&-1/\sqrt2\\0&-1/\sqrt2&1/2
 \end{pmatrix}.
$$
The raw matrix has nonzero eigenvalue $3/2$. Its exponential
at angle $\pi$ misses the desired second column by $\sqrt{8/3}$
in Euclidean norm, although its compression is $\operatorname{diag}(0,1)$.

**Frequency average.** Write $K$ for the sum of transpositions
in the indicated slot action and $c(\lambda)$ for total content.
On two words put $Z=K_{\rm row}-K_{\rm col}$ and on the hybrid
put $Z=c(\lambda)-K_{\rm col}$. In each case the code is
**exactly** $\ker Z$. In a block labeled $\lambda$, the row
module has only types dominating $\lambda$, the column module
only types dominated by $\lambda$, with equality once each.
Total content strictly increases under strict dominance,
by elementary upward moves. Thus the only way to achieve
zero difference is to be in the desired copy.

Replace either raw sum by
$$
    \mathcal P(T)=\frac1{2\pi}\int_0^{2\pi} e^{itZ}T e^{-itZ}\,dt .
                                                                    \tag{8}
$$
The eigendifferences are integers. Averaging retains precisely
the equal-frequency blocks and hence acts by $H$ on the code,
including zero leakage. The exponential at angle $\pi$ now
gives the desired parity exactly. This operation would involve
unscaled swap sums. For a single hybrid summand one can replace
$Z$ in the conjugations by the last displayed content minus
the signed last swap star, in the order with the named letters
last. The difference is the content of the fixed displayed
prefix minus the transposition sum on the earlier word sites.
It commutes with both the raw summand and the two last operators.
This reduces the spectral calculation to one star per summand
but does not by itself give the desired circuit cost.

## 5. Second repair by monotone changes of color

Here is a different formula requiring no spectral evolution.
Use the positive notation of §2 on one word. After separating
the last site, keep all residual slices $h_i$ in a direct
sum, with histogram $\alpha-e_i$ in slice $i$. Write $d_r$
for the bare extraction of slice $r$ and $w=w_{rr}$.
Let $M$ have diagonal $c_i$ and strictly upper blocks
$M_{ij}=F_{ji}$ for $i<j$. It need not be self-adjoint.
In (2) each branch is a right eigenvector of $M$.

Define an operator row $L_r$ and operator column $R_r$
with $r$th component identity, supported respectively on
$j\ge r$ and $i\le r$. The remaining components are
$$
 \begin{aligned}
   (L_r)_j&=\frac{\sum_{r\le i<j}(L_r)_i F_{ji}}{c_r-c_j}
                   &&(j>r),\\
   (R_r)_i&=\frac{\sum_{i<j\le r}F_{ji}(R_r)_j}{c_r-c_i}
                   &&(i<r).
 \end{aligned}                                                    \tag{9}
$$
Then $L_r M=c_r L_r$ and $M R_r=c_r R_r$. Their expansions
are paths of strictly increasing colors with a diagonal-gap
denominator per step. The corrected deletion is
$$
           \boxed{\quad B_r=\frac{L_r+wR_r^\dagger-d_r}{\sqrt w} .\quad}
                                                                    \tag{10}
$$
It has **both** desired actions. On a true embedded vector
it deletes the last box if it ends in row $r$, and is zero
on all other endings. Its adjoint directly appends that box
on a true residual word.

To check the forward claim, $L_r$ annihilates the other
eigenspaces and returns $h_r$ on branch $r$. On every
highest input $R_r^\dagger h=h_r/w$. In fact each raising
along a path maps $h_i$ to $-h_j$ by (2). The signs cancel
the negative denominators, leaving a sum over all subsets
of earlier rows with product
$\prod_{i<r}(1+1/(c_i-c_r))=1/w$. Thus the extra pair in
(10) cancels on input. On a true residual highest vector,
$L_r^\dagger-d_r^\dagger$ vanishes because every nonempty
adjoint path starts with a raising. The remaining
$\sqrt w R_r$ reconstructs the full vector by (2), since
the endpoint coefficient there was $\sqrt w$.
The two cancellations take place at different ends.

For columns apply (9)–(10) at $\alpha=\lambda'$ after
multiplication by word sorting parity and undo the parity on
the residual word. Multiply by $(-1)^{\sum_{a>r}\alpha_a}$
to make bare extraction positive in the stable convention.
Indeed this is precisely the sorting parity ratio for
appending color $r$. This also fixes the relative signs
between different last boxes.

**Whole Hamiltonian.** At the last positions define $\mathcal D$
by summing over $x=(i,j)$ the factor $\sqrt{p_x}$ from (1)
times the product of the two corrected deletions $B_i^+$ and
$B_j^-$. Retain only the new shape $\mu$, coherently adding
contributions to the same output. In the hybrid use literal
last-box removal on the display instead of $B_i^+$. Conjugate
the input by the two stable moves for $(v,u)$, giving
$\mathcal D_{vu}$. Use
$$
          H_{\rm path}=\sum_{v\in I,u\in J}
                          \mathcal D_{vu}^\dagger\mathcal D_{vu}. \tag{11}
$$
On the code this is exactly $H$ in its new coordinates, as a
map into the full space. The proof uses (1) and both directions
of (10). It gives the exact phase under exponentiation even
if the two extensions (8) and (11) differ outside the code.

## 6. Only logarithmically many color changes are needed

Let $0<\epsilon\le1/2$. In (9) retain paths through length
$$
             q=\left\lceil C\log((n+2)/\epsilon)\right\rceil      \tag{12}
$$
for a sufficiently large absolute constant. Use identical
cutoffs on adjoints and keep all other factors unchanged.
The exponential of (11) at angle $\pi$ then has error at
most $\epsilon$ on the code, including arbitrary references.
This is a **degree** bound on one specific approximation.

Here is the needed norm calculation. Work on residual words
at fixed $S_{n-1}$ type $\sigma$ in ordinary tensor coordinates.
For every nonempty slice in (9) the histogram is $\alpha-e_j$
for some $j$. Allow the larger promise
$$
       \sum_{a\le m}\sigma_a \le 1+\sum_{a\le m}\alpha_a
                         \qquad\text{for every }m.               \tag{13}
$$
Use one $\sigma$ at a time. Color operators preserve it.
By Schur–Weyl duality the color action is a direct sum of
copies of highest weight $\sigma$. In particular the sum
of any $m$ coordinates of any weight is bounded by the
left side of (13). This follows by permuting colors and
using dominance of the highest weight.

### A row bound

For $i<k$ and vectors $v_j$ in slices $j=i+1,\ldots,k$,
possibly zero, we have an absolute constant $C_0$ with
$$
 \left\|\sum_{i<j\le k}F_{ji}v_j\right\|^2
       \le C_0(c_i-c_k)\sum_{i<j\le k}\|v_j\|^2 .               \tag{14}
$$
The difference of contents here can be much smaller than
the number of particles available for a transfer.

To prove this, put $U=\{i+1,\ldots,k\}$ and $d=k-i$.
On the direct sum indexed by $U$ use
$\mathcal J=(F_{bj})_{j,b\in U}$. On a color carrier of
$U$ of highest weight $\nu$, its least eigenvalue is at
least $\nu_d-d+1$. Indeed $\mathcal J$ is the transposition
star between an extra $U$-letter and the old $U$-letters,
with the other slots fixed. The possible eigenvalues are
the contents of addable boxes in the first $d$ rows.
This also follows by subtracting the two transposition sums.
The word slots outside $U$ can be fixed in making this argument.

In the sectors used below we have the first $i-1$ counts
$\alpha_1,\ldots,\alpha_{i-1}$, count $i$ either $\alpha_i$
or $\alpha_i+1$, and total in the first $k$ colors
$\sum_{a\le k}\alpha_a-1$. These conditions are invariant
under $U$-color changes. On any occurring $\nu$, take its
highest weight with the outside counts still fixed. Applying
(13) at $k-1$ to that weight proves $\nu_d\ge\alpha_k-2$.
Consequently the quadratic form of $F_{ii}I-\mathcal J$
has upper bound $c_i-c_k+2$ on both sectors.

Expanding the left side of (14), commute
$F_{ij}$ through $F_{bi}$. The commutator is
$[j=b]F_{ii}-F_{bj}$, giving the bound just proved.
The remaining sum is $\sum_{j,b}\langle F_{ib}v_j,F_{ij}v_b\rangle$,
bounded above by $\sum_{j,b}\|F_{ib}v_j\|^2$ by Cauchy–Schwarz.
For the column $D:v\mapsto (F_{ib}v)_{b\in U}$, the range
has count $\alpha_i+1$ at $i$. Every further $F_{ij}$ kills
this range by (13) at $i$. Thus on this range $DD^\dagger$
is exactly $F_{ii}I-\mathcal J$ by the same commutator.
This bounds the remaining sum and proves (14), since
$c_i-c_k\ge1$.

### The path estimate

For $R_r$ let $z^{(t)}_i$ be the squared norms after exactly
$t$ steps from the input in slice $r$. Use (14) up to $k=r$.
Then $z^{(t+1)}_i\le C_0\sum_{i<j\le r}z^{(t)}_j/(c_i-c_r)$.
Summing over paths gives, for unit input,
$$
             \sum_i z^{(t)}_i
               \le \frac{(C_1\log(2n))^t}{t!}.                \tag{15}
$$
Indeed the visited indices decrease strictly and the
reciprocal gaps sum to at most $1+\log n$.

For $L_r$ set $d_i=\max(1,c_r-c_i)$ for $i\ge r$. Starting
from arbitrary slices, iterate the strictly upper matrix
with blocks $F_{ji}/d_j$ for $r\le i<j$. Reading slice $r$
at step $t$ gives exactly the length-$t$ row of $L_r$.
Group the terms feeding $i$ according to
$2^a d_i\le d_j<2^{a+1}d_i$ for $a\ge0$. By (14) up to
the last $j$ in the group, its squared contribution is at
most $2C_0\sum_j z^{(t)}_j/d_j$ within that group.
Use Cauchy–Schwarz across groups with summable weights
$2^{-a/2}$. This gives
$$
 z^{(t+1)}_i\le C_2\sum_{j>i}
          \sqrt{d_j/d_i}\,z^{(t)}_j/d_j.
$$
The square-root ratios telescope. Equivalently iterate on
$\sqrt{d_i}z_i^{(t)}$. For a fixed start index the $t$
denominators on a path to $r$ are distinct **indices**
above $r$, with $d_j$ summing reciprocally to $O(\log(2n))$.
This gives
$$
        z^{(t)}_r\le\sqrt{2n}\,(C_3\log(2n))^t/t!               \tag{16}
$$
for unit input. No independence assumptions enter either
bound. They bound each degree after summing the paths,
including their signs.

By summing the square roots of (15)–(16), both series
have polynomial norm on (13) and tails below
$\epsilon n^{-p}$ for any fixed $p$ by increasing $C$ in
(12). For example $t!\ge(t/e)^t$ gives a geometric tail
above a sufficiently large multiple of $\log(2n)$.
These bounds apply to the adjoints on the same direct
sums. The extra factors in (10) cost at most $\sqrt n$.

### Why the promise survives the intermediate error

For a true input, after bringing the specified slot to last,
the residual types are all one-box predecessors of $\alpha$
in the positive convention. The same statement holds in
the transposed convention on the other bank. The truncated
deletion can populate the wrong predecessor for the displayed
residual shape $\beta=\alpha-e_r$. But every resulting
$\sigma=\alpha-e_s$ obeys (13) for **every**
$\widetilde\alpha=\beta+e_t$ to which the adjoint can add
back a box. In fact the sum for $\sigma$ exceeds that for
$\beta$ by at most one on every prefix. This verifies the
extra allowance used in (14), including when the first
deletion has erred.

It follows by the product difference identity that the
truncated (11) differs from the exact generator by at most
$\epsilon/\pi$ on the code for sufficiently large $C$.
There are polynomially many choices of sites and corners,
the display maps are contractions, and all word factors
on the indicated residual types have polynomial norm.
The bound is uniform on the direct sum over input shapes.
For clarity, one can sum the errors of blocks by the maximum
number of neighbors on either side of the shape graph times
the largest block error. Each input or output has at most
$n(n+1)$ neighbors via one deletion and addition, so this
step does not cost the number of partitions. The truncated
generator is Hermitian on the full space. Duhamel comparison
uses its unitary propagator after the single error insertion
and the exact code-preserving evolution before it. This proves
(12) for the phase.

## 7. A second failure and a cap on the full extension

Even for $q=O(\log n)$, using (9) unchanged off the promise
can be very expensive. Take $\alpha=(d+1,d^{d-1})$ and $r=1$.
Then $B_1=L_1$. In slice $b=q+1\le d$ take the uniform
residual word of that histogram. Each $F_{ji}$ on the
uniform slice $j$ goes to the uniform slice $i$ with factor
$\sqrt{\alpha_i\alpha_j}\ge d$, by counting words.
The consecutive path from $1$ through $b$ alone contributes
at least
$$
                           d^q/(q+1)! .
$$
Every other summand is nonnegative. This is superpolynomial
for $q$ a positive constant times $\log n$ and exponential
in $d$ at $q=d-1$. These uniform states need not obey (13).

**Cap a row together.** For each $i$ group $j>i$ into shells
$2^a\le c_i-c_j<2^{a+1}$. For a nonempty shell with largest
index $k$ form the operator row $(F_{ji})_j$ on those
slices. Clip its singular values from above at
$\sqrt{2(c_i-c_k+2)}$. Use the component blocks of that
clipped row in (9), and their adjoints where appropriate.

This change has **exactly zero effect** on (13) by the proof
of (14). The row decomposes by residual type, including its
left and right singular spaces, so clipping on other types
does not affect either direction on the promised types.
Further, (14) now holds on the **entire** word space up to
an absolute constant. For any prefix ending at $k$, split
the row into complete shells and possibly a final partial
shell. Taking some columns cannot increase the norm of a
row. The sum of the squared shell bounds is at most a
constant times $c_i-c_k$ by geometric summation. Applying
Cauchy–Schwarz to the sum of the row outputs proves the claim.

Thus the same degree and tail estimates give a polynomial
norm extension on the entire space. The modified Hamiltonian
continues to give the exact answer on the code without a
cutoff, and obeys the same phase error bound with (12).
The clipping is a spectral operation on a **collective**
row, which changes the locality of its individual entries.
The logarithmic bound counts factors of these new blocks.
It is not a bound of logarithmic physical support after
clipping.

**What still costs gates.** A single raw $F_{ji}$ is a sum
over sites with coefficients one. In a narrow shell its
collective cap can be much smaller than that elementary
selection scale. Polynomial global norm does not provide
unit-cost access to a normalized block. Moreover the actual
test requires the entire sum over the cut, and the distinguished
value on the displayed side varies. Paying for one full
pass over the word or tableau separately at each value would
lose the target. A sufficient next step is to simulate (11)
at angle $\pi$ at the [one-sided error criterion](frame-bridge.md#1-the-two-encodings)
in quasilinear gates, including all of these operations. The
[physical permutation speed bound](merge-copy-transport.md#7-a-speed-limit-for-equivariant-transport-on-permutations)
does not apply directly in these different coordinates.

## 8. Checks

The [reference](../../../experiments/ferrers_hits.py) and
[tests](../../../tests/test_ferrers_hits.py) use rational arithmetic
for (7) through $n=13$. They check the integer compression through
$n=5$ by enumerating signed Ferrers incidences. For every diagram,
removable corner and both word conventions through $n=6$, they
compare (10) and its adjoint with independent Young-matrix word
embeddings. The shape $(3,2,1)$ needs both endpoint corrections
and a path of length two in the first-row test.
On the histogram $(4,3)$ the cap changes the operator on
the full space. The tests verify both promised actions after
that change, in the ordinary and alternating conventions.

At $n=5$ there are 120 input columns in a 701-dimensional
hybrid register. For $I=\{2,4\}$ and $J=\{1,2\}$ the full
Frobenius errors $\|\exp(i\pi T)Y-Y(-1)^H\|_F$ of the raw,
frequency-averaged and monotone-path matrices are respectively
about $14.40$, $9.5\cdot10^{-14}$ and $6.2\cdot10^{-14}$.
This calculation uses the exact finite path lengths and dense
matrix exponentials. It provides no large-size runtime evidence.
