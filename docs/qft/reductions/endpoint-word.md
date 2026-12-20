# Factoring the endpoint on rectangle words

Take the [signed RSK endpoint](hecke-carrier.md#1-the-available-action)
$W_N^*=F_N(0)^T C_N$. There are two simplifications of the test
used to extract ordinary RSK from this intertwiner.

* **One diagonal sign suffices.** Conjugating permutation parity by
  $W_N^*$ gives a phased version of simultaneous tableau transpose.
  This single involution on unrestricted words is equivalent to
  reversible RSK up to logarithmically many calls, linear size
  padding and quasilinear other gates.
* **The actual exchange factors exactly.** Choose the column-major
  seed in the [rectangle test](hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau).
  In tableau coordinates its unknown suffix state is a tensor
  power of identical signed shuffles with an explicit common
  phase. The transpose construction replaces every shuffle by
  the same deterministic ordering.

These statements concern the RSK part of the reduction. Even a
fast transpose would still leave the final
[one-sided intertwiner](hecke-accuracy.md) for the full Young QFT.

## 1. A diagonal test and a deterministic exchange

Write $w(P,Q)$ for inverse RSK. Define two involutions on words
$$
 D|g\rangle=\operatorname{sgn}(g)|g\rangle,\qquad
 T w(P,Q)=w(P^\top,Q^\top).
$$
Write $e(P)$ for the sign of the inversion count of the sequence
of row numbers in increasing label order, and
$n(\lambda)=\sum_i(i-1)\lambda_i$. Then
$$
 (W_N^*)^\dagger D W_N^*|w(P,Q)\rangle
  =(-1)^{n(\lambda)+n(\lambda^\top)}e(P)e(Q)
         |T w(P,Q)\rangle .                                     \tag{1}
$$
Indeed the orthogonal Young matrix for any adjacent transposition
has the reciprocal content difference on the diagonal and a
nonnegative off-diagonal. Transposition of tableaux negates the
diagonal and preserves the off-diagonal. The signs $e$ disagree on
each legal adjacent swap. Thus the map
$|P\rangle\mapsto e(P)|P^\top\rangle$ intertwines the sign twist
with shape $\lambda^\top$. Applying this identity to both matrix
indices gives (1) with the two endpoint phases from $C_N$.
Permutation parity costs $\widetilde O(N)$ by counting the swaps of
a sorting network.

Let $c$ complement all values of a permutation, and write $P^*$
for Schützenberger evacuation. The
[RSK reversal symmetries](hecke-rsk.md) give
$$
 E=Tc,\qquad E w(P,Q)=w(P^*,Q).
$$
This operation exchanges the order of arbitrary direct summands
**in the insertion tableau only**. More precisely, for horizontal
concatenation $I\mid P$ (shift the labels of $P$ by $|I|$ and
append its rows to those of $I$), one has
$$
 (I\mid P)^*=P^*\mid I^* .
$$
Indeed direct sums of words concatenate both tableaux horizontally.
Every insertion in the second summand meets only letters from that
summand on its bump path, since all other letters are smaller.
Reversing and complementing the entire word evacuates both tableaux
and reverses the order of the two summands, proving the formula.

Take $B=(b^H)$ of area $a=bH$, the column-major tableau $D_B$,
and $s=w(D_B,D_B)$, a direct sum of $b$ descending runs of length
$H$. Reverse complement fixes $s$, hence evacuation fixes $D_B$.
For $|P|=m$ this gives the exact word identity
$$
   E_{a+m}\big(s\oplus E_m(w(P,Q))\big)
          =w(P\mid D_B,D_B\mid Q).                               \tag{2}
$$
Under the height promise $\ell(\lambda)\le H$ the right insertion
tableau consists of $P$ followed by a skew filling with the labels
$m+(j-1)H+i$ at $(i,\lambda_i+j)$ for $1\le i\le H$, $1\le j\le b$.
It is independent of the entries of $P$ for fixed shape. Thus (2)
works directly in place of the quantum motion in
[display, replacement and iteration](hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail).
There is no need to compute that shape or the skew filling.

For input size $n$ choose $n_0$ the next power of two. Use the
carrier rounds with $b=1,2,4,\ldots,n_0$, $H=n_0/b$, padding the
gathered word to $m=n_0$ with increasing high letters. Each round
uses (2), replaces the exposed columns, then reverses (2). This
takes four calls to $T$ at sizes $n_0,2n_0$ combined. Conversely
RSK, transposing the two displayed tableaux and reversing RSK
implements $T$ at the original size. The transposes themselves
cost $\widetilde O(n)$ by sorting.

For an approximate circuit with unrestricted phases and Euclidean
error at most $1/16$ on each clean basis input to $T$, the two
calls in (2) give at most $1/8$ error up to phase on the padded
test words by a triangle inequality through the ideal intermediate
word. The [basis amplification proof](hecke-accuracy.md#2-removing-all-errors-and-phases-from-the-classical-map)
applies verbatim to (2) and its physical adjoint. Hence
$O(\log(2n)\log(\log(2n)/\xi))$ calls suffice for clean operator
error $\xi$ in reversible RSK for $0<\xi\le 1/2$. One can also
replace the phased test by a circuit returning the correct
transpose string with any fixed probability greater than $1/2$
on each word, using majority, XOR and reversal for $T$ itself.
This relaxation relies on the classical output of this test.

## 2. Exact factorization of the quantum exchange

Keep the height promise and the same seed. Let $h$ move the last
$m$ labels to the first $m$ in order and the first $a$ to the last
$a$ in order. For $x_i=\lambda_i-i$, padding $\lambda$ by zeros,
put
$$
 v_\lambda(r)=(-1)^{\operatorname{inv}(r)}
 \sqrt{\frac{1}{H!}
       \prod_{k<l}\left(1-\frac{1}{x_{r_l}-x_{r_k}}\right)}
 \qquad (r\in S_H).                                               \tag{3}
$$
Interpret $r$ as an ordered list of rows. Its amplitude vanishes
exactly when some equal-length run of $\lambda$ occurs out of
row order. These are the forbidden orders of adding one box per
row to $\lambda$. For lists $r^1,\ldots,r^b$ of legal orders let
$P[r^1,\ldots,r^b]$ append those successive row lists to the
label-order row sequence of $P$. Then
$$
 \rho_{B+\lambda}(h)|D_B\mid P\rangle
 =\sum_{r^1,\ldots,r^b}
  \left(\prod_{j=1}^b v_\lambda(r^j)\right)
  |P[r^1,\ldots,r^b]\rangle .                                     \tag{4}
$$
The coefficient of the order $1,\ldots,H$ in every list is
positive, including the overall sign. The recording tableau stays
$D_B\mid Q$ under the concealed action $(W^*)^\dagger L_h W^*$.
Taking just the identity order in every list with amplitude one
recovers (2).

**Support and relative signs.** By the
[carrier argument](hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau)
the first $m$ labels form $P$. Each successive group of $H$
labels must transform by sign since its preimage under $h$ fills
a column of $D_B$. Fix the boundary shapes of each such group.
In the skew shape between them, two boxes in one row preclude a
sign vector. Indeed a horizontally adjacent pair can be made
consecutive in some linear extension of the cell order, since
it is a cover. There the generator acts by $+1$ and the coefficient
must vanish. Legal adjacent swaps connect all linear extensions,
and their off-diagonal entries are nonzero, propagating the zero.
Thus each group adds one box in every row. This forces every
boundary shape to be $\lambda+(j^H)$.

Within group $j$, the contents are $x_i+j$. For consecutive
labels with content difference $d$ (later minus earlier), the
ratio of the swapped to the original coefficient for sign must
be $-(1+1/d)/\sqrt{1-1/d^2}$ on a legal swap. This is exactly
the ratio in (3). Adjacent inversions in an equal-length run
give a zero factor for the corresponding pair of rows, whereas
all factors on legal orders are positive. For normalization,
sum the products in (3) over all orders and multiply by the
Vandermonde $\prod_{i<j}(x_j-x_i)$. The result is the
antisymmetrization of $\prod_{i<j}(x_j-x_i-1)$. Its top part
is $H!$ times the Vandermonde and all lower parts vanish by
alternation. Connectivity and normalization give (4) up to
a common sign.

**Overall sign.** Here is a phase check in the ordinary
Schur–Weyl realization on tensors with alphabet $1,\ldots,H$.
For a partition $\alpha$ of height at most $H$, realize the
Young module as highest-weight tensors of weight $\alpha$.
Let $Y(T)$ be the orthonormal Young basis with the specified
positive off-diagonals and $u(T)$ the pure tensor of the
row sequence of $T$. One can choose the common phase so that
$$
                    \langle u(T),Y(T)\rangle>0
$$
for every $T$. To see this, at any prefix of shape $\beta$ of
$T$, a word occurring in $Y(T)$ has at most
$\beta_1+\cdots+\beta_k$ letters at most $k$ in that prefix.
Indeed the prefix is in the Schur–Weyl component $\beta$ by
Young restriction, and each weight of that component satisfies
this bound by column strictness. In particular $u(T)$ cannot
occur in $Y(T')$ when the row sequence of $T'$ is lexicographically
larger. For the row-major tableau the overlap is nonzero since
the product of antisymmetric column tensors placed in its slots
is highest weight with nonzero coefficient there, and no other
basis vector can contribute. Choose that overlap positive.
Along a legal adjacent swap taking $T$ to a lexicographically
larger $T'$, evaluate $s_iY(T')$ on $u(T)$. The overlap for $T'$
is the overlap for $T$ times the positive off-diagonal.
Sorting inversions of a row sequence back to row-major always
uses legal swaps, proving positivity throughout.

Let $\Omega$ be the normalized determinant tensor with positive
coefficient at $1,\ldots,H$. Then
$$
             Y(D_B\mid P)=\Omega^{\otimes b}\otimes Y(P).
$$
In fact the right side is highest weight of weight $B+\lambda$,
and every prefix has the indicated Young shape. Within the
determinant factors use antisymmetry of the partial column,
and after them use that tensoring by the determinant power
adds $B$ to every prefix shape. Positivity fixes its phase.
The exchange sends it to $Y(P)\otimes\Omega^{\otimes b}$, whose
coefficient at $u(P\mid D_B)$ is positive. All other terms on
the right of (4) have lexicographically larger row sequences,
so the identity-order coefficient has positive sign as claimed.

Formula (4) gives a product state **in tableau coordinates**.
It gives no free access to $\lambda$ or to any of these lists
in the word basis. In particular using it after an unrestricted
RSK conversion would already have paid for the conjugation
problem in §1.

## 3. A word algorithm for the deterministic exchange

The following implementation of (2) uses no evacuation or tableau
register. Number values starting at 1. Reverse the input word
$w(P,Q)$ to get $y$. Use ordinary patience sorting on $y$, placing
each value on the leftmost pile with a larger top or starting a
new pile at the right. Pile indices are exactly the
[one-row increasing subsequence ranks](hecke-rsk.md#1-one-row-by-sorted-scans).
The number of piles is $W=\ell(\lambda)\le H$ by reversal.

For stages $j=1,\ldots,b$ set $M=m+(j-1)H$. Within each current
pile $k$ in time order perform the following shift.

* Output the last value as $z_{jk}$. At every time write the
  preceding value of that pile, or $M+k$ at its first time.
* For unused $W<k\le H$ output $z_{jk}=M+k$ directly.

Use the resulting time sequence for the next patience sort.
Denote the final sequence by $y^{(b)}$. The output of (2) is
$$
   (z_{1H},\ldots,z_{11},\ z_{2H},\ldots,z_{21},\ \ldots,\
        z_{bH},\ldots,z_{b1})\ \Vert\ \operatorname{reverse}(y^{(b)}).
                                                                    \tag{5}
$$
Here $\Vert$ is ordinary word concatenation without relabeling.

To verify one shift, insert the original and shifted words in
parallel. At each time the shifted insertion tableau is the
original one with the top row removed and $M+k$ appended at
the bottom of each nonempty column $k$. The recording tableaux
are identical. Indeed, a new pile $k$ inserts $M+k$ at the right.
Otherwise the shifted input is the value bumped from the first
row. It follows the original insertion path one row higher until
that path would append in column $l$. There it bumps $M+l$, which
appends immediately below in the same column since all entries
to its left are smaller. This proves the invariant by induction.
The final pile tops are exactly the removed row.

Initially the two tableaux are $P^\top,(Q^*)^\top$ by reversal.
The removed rows with the unused positions filled as above are
therefore precisely the first $b$ columns of $P\mid D_B$. The
reversed remainder inserts to the right part of this tableau
with recording $Q$. Gluing the words works by the
[boundary argument](hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
since the combined insertion tableau is standard. This proves (5).

One stage costs $\widetilde O(m+H)$ gates. It is cleanly invertible
at this cost since the times with entries above $M$ are precisely
the append times, the other entries are bumps and the output tops
give the final row. Apply the
[inverse one-row circuit](hecke-rsk.md#2-inverting-a-row-by-changing-signs).
The sequential cost $\widetilde O(b(m+H))$ still charges for
recomputing the piles on the full word at each stage.

## 4. When all the shifts can be batched

Let $r_t^{(s)}$ be the pile index of time $t$ after $s$ shifts,
including $s=0$ for the original $y$. The proof of (5) shows
that this is the column of the original bump path at row $s+1$,
repeating the final column $c_t$ once it ends. In particular it
is nonincreasing and eventually equals $c_t$, the column of
time $t$ in the original recording tableau of $y$.

There is a simultaneous criterion for $r_t^{(s)}=r_t^{(0)}$ for
all $t$ and $0\le s\le b$. Compute **only the initial piles**.
For any adjacent piles $A,B$ in that order, number their entries
in time order, starting at 1. Put
$$
 p_q=\#\{A\text{ entries earlier than }B_q\},\qquad
 f_j=\#\{A\text{ entries larger than }B_j\}.
$$
The criterion is that for every such pair and every $q$,
$$
       p_q-q\ \ge\
       \max_{\max(1,q-b)\le j\le q}(f_j+1-j).                    \tag{6}
$$

Indeed under unchanged pile indices the shifted list in pile $k$
after $s$ stages consists of the entries at offsets $q-s$ of
the original list, extended to indices $l\le0$ by virtual entries
$m-lH+k$. Each list is strictly decreasing. In a time scan the
intended assignment is therefore correct exactly if the top in
the preceding pile is smaller at each placement outside the
first pile. At time $B_q$ this means
$A_{p_q-s}<B_{q-s}$. For $j=q-s>0$ it means
$p_q-s\ge f_j+1$, giving (6). For $q-s\le0$ the comparison
already follows since the term $j=1$ implies $p_q\ge q$, and
ties in virtual stage order favor the left pile. Induction on
stages and within each stage on time proves sufficiency as well
as necessity.

Both counts in (6) use sorted joins on adjacent piles, once by
time and once by value. The window maxima use doubling of
contiguous ranges with fixed offsets after sorting by pile and
time. Thus the criterion is checkable in $\widetilde O(m)$ gates.
On this promise all $b$ stages cost $\widetilde O(m+bH)$ in total.
For a pile of length $d$, output the entries indexed by
$d,d-1,\ldots,d-b+1$ as its successive $z$ values and those
indexed by $1-b,\ldots,d-b$ at its times. For the inverse,
pile indices computed on the final sequence equal the original
ones by (6), so the same sorted routing undoes the shifts.
This clean circuit is a promise result. In particular a
replacement of the displayed columns would also have to satisfy
the promise to use this inverse in a carrier round.

Taking $b=m$ in (6) recognizes exactly when every bump path is
vertical. This gives a separate quasilinear reversible RSK
conversion on that family **for the word on which the test is
run**. In pile $k$ the times are the recording column in order
and the values are the insertion column in reverse order, so
sorting gives both directions. All rectangles pass by the
[rectangle formula](hecke-carrier.md#2-reading-a-rectangle-when-its-recording-tableau-is-fixed)
and its vertical deletion proof. All column-reading words pass
as well, with arbitrary shape and insertion tableau.

One measure of the remaining work for nonstationary inputs is
the total distance moved by pile indices. For an original
recording tableau of $y$ inside a box of width $W$ and height
$L$, one has
$$
  \sum_{s\ge0}\sum_t (r_t^{(s)}-r_t^{(s+1)})
     = \sum_t(r_t^{(0)}-c_t)\le (W-1)(WL-m).
$$
The times with a common initial pile index form a decreasing
subsequence and thus number at most $L$. Both multisets of
indices are consequently obtained by discarding $WL-m$ entries
from $L$ copies of $1,\ldots,W$. This gives the bound by
subtraction. It does not yet provide a circuit to locate and
update the moving positions without rescanning.

The [finite checks](../../../tests/test_endpoint_word.py) compare
the phased permutation with dense endpoint matrices, the product
state with ordinary Young generator products, and the word shifts
and batching criterion with direct RSK.
