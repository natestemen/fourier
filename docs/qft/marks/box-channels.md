# Exact copy counts for a rectangle with one extra box

Use the [crossed array](../recoupling/square-recoupling.md) with
$R=S=\alpha=\beta=\rho=(r+1,r^{p-1})$, $p,r\ge1$. Put
$$
 E=(r+2)\binom{p+r-1}{p-1},\qquad
 B=\binom{r+1}{2}\binom{p+r-2}{p-2},
$$
where $B=0$ for $p=1$. **Exactly $E$ final shapes have one LR
copy and $B$ have two copies.** The full transform has dimension
$E+4B$. Every doubled output has a symmetric and an alternating
copy under factor interchange. This sharpens the preliminary
bound of eight in the [rectangular Hahn calculation](../recoupling/crossed-hahn.md).

The [two-box decoder](box-decoder.md) uses the path counts
in §2 to resolve the copies through their common predecessor.
The [balanced circuit](box-balanced.md) uses the same
predecessor with two successive spectral projections.
It uses the polar basis of the projected paths. The exchange
basis described in §3 is a separate convention. For width one
see the [single-Hahn circuit](box-hook.md).

For example $(p,r)=(2,1),(2,2),(3,2),(4,4)$ give dimensions
$10,24,60,810$, respectively. The $p=r$ family has dimension
of order $p^2\binom{2p}p$. The combinatorial labels below avoid
enumerating these spaces on a circuit.

## 1. Inputs are length-four walks with a repeated vertex

Pad each input shape with zeros to length $p$. Write
$D(a)_i=r-a_{p+1-i}$, allowing negative entries. Then
$$
                  c^\rho_{a,b}=1\quad\Longleftrightarrow\quad
                  b=D(a)+e_i\text{ for some }i .
$$
All other coefficients vanish. Indeed $Q_\rho=\det^r\otimes
\mathbb C^p$ and dualizing $Q_a$ reduces the tensor coupling to
adding a single box to $D(a)$. A determinant shift gives ordinary
Pieri even at a negative last part.

Use this condition for edges between two copies of the partitions
inside $\rho$. Distinct vertices on one side have at most one
common neighbor on the other. Two distinct weights admitting a
common one-box extension force that extension to be their
coordinatewise maximum. Therefore along the walk
$\kappa,\xi,\omega,\eta,\kappa$ either $\kappa=\omega$ or
$\xi=\eta$. All inputs are given once by

* $(a,b,b,a)$ for an edge $(a,b)$,
* $(a,b,c,a)$ and $(b,a,a,c)$ for distinct ordered neighbors
  $b,c$ of $a$.

For $a\subseteq(r^p)$ the degree $d(a)$ is the number of distinct
parts, including zero if present. For $a_1=r+1$ it is one,
since the last part of $D(a)$ must be repaired. To count edges
in the first case, mark a part value of $a$ and delete one
occurrence. This leaves an arbitrary partition inside
$(r^{p-1})$ and a mark in $[0,r]$. In the second case remove
the leading $r+1$ and use it as a separate mark. This gives $E$.
Choosing two different **unordered** marks and removing one
occurrence of each leaves a partition inside $(r^{p-2})$.
Thus $\sum_a\binom{d(a)}2=B$ and the input count is $E+4B$.

In particular each $B$-dimensional list is indexed by a two-subset
of $r+1$ sites and a $(p-2)$-subset of $p+r-2$ sites using the
usual shifted partition coordinates. This is a label bijection.
A factorization of the amplitudes requires a separate argument.

## 2. Outputs are two-step paths

For a partition $T$ of $2(pr+1)$ with at most $2p$ parts, put
$$
 \gamma_i=T_i-r,\quad \delta_i=T_{p+i},\quad
 \lambda_i=r-\delta_{p+1-i}\qquad(1\le i\le p).
$$
If $\gamma$ has a negative part or $\lambda\nleq\gamma$
coordinatewise the multiplicity vanishes. Otherwise
$$
       c^T_{\rho,\rho}=\#\{\lambda\nearrow\mu\nearrow\gamma\},
$$
where each arrow increments a single part by one, preserving
weakly decreasing order. A common shift handles a negative
part of $\lambda$. The two additions can be in either order
exactly when they start at distinct addable rows of $\lambda$.

To prove the formula, first take $\delta_1\le r$. The skew shape
$T/\rho$ is the disconnected product of $\gamma/(1)$ and
$\delta$ in disjoint rows and columns. Assume $T$ contains $\rho$,
as required by the LR rule. This is automatic for any proposed
two-step path since $|\gamma|=|\lambda|+2$ and $\lambda\ge0$.
Deleting a box from $\gamma$ gives all Schur terms of
$s_{\gamma/(1)}$, once each. The coefficient of $s_\rho$ in
$s_\mu s_\delta$ is one precisely for
$\mu=\lambda+e_i$ by §1. This proves the count.

When $\delta_1>r$, deleting the vertical comparison between the
two pieces of the LR tableau can only increase the count. Indeed
the row reading order remains the same when the upper piece
is translated to the right. The separated count still uses
$\mu=\lambda+e_i$ with $\mu$ nonnegative. Since
$\gamma_p\ge\delta_1-r$ and $\lambda_p=r-\delta_1$, a path of
two additions forces
$$
        \delta_1=r+1,\qquad \lambda_p=-1,\qquad
        \gamma=\lambda+2e_p,\qquad \mu=\lambda+e_p.
$$
There is a unique separated tableau. Its upper piece has no
letter $p$ because $\mu_p=0$. The first row of the lower piece
has length $r+1$ and must contain a $p$ if $p>1$. Otherwise
the counts after this row, denoted by $\nu$, satisfy
$\nu_1\le r+1$ and $\nu_i\le\mu_{i-1}$ for $2\le i\le p-1$
by the lattice reading rule. The total increment would be at
most $r+1-\mu_{p-1}<r+1$ since $\mu_{p-1}\ge1$. The rightmost
entry is therefore $p$, strictly above the upper piece's
letters in value. This restores the only vertical comparison
at column $r+1$. For $p=1$ the upper piece is empty. This proves
the formula including the boundary. Shapes longer than $2p$
cannot occur by the LR column bound.

There are exactly $B$ double shapes. Start at any
$\lambda\subseteq(r^p)$ and choose two different addable rows
among its first $p$ rows, corresponding to two distinct part
values. The resulting $T=(r+\gamma_1,\ldots,r+\gamma_p,\delta)$
is a partition and recovers the marks. The boundary case is
single. By equality of the input and output dimensions for
the crossed unitary, the remaining number of shapes is $E$.

## 3. Basis for the two copies

Let $F_T$ be the swap of the two $\rho$ factors on their real LR
space at $T$. We give an elementary trace test. Put
$\beta_i=T_i+2p-i$ for $i=1,\ldots,2p$. Split these numbers
by parity. If the two groups do not each have size $p$, the
trace is zero. Otherwise divide each group by two, rounding down,
and subtract $(p-1,\ldots,0)$ in decreasing order to obtain the
two quotient partitions $u,v$. Then
$$
       \operatorname{tr}F_T=(-1)^{n(T)}c^\rho_{u,v},
       \qquad n(T)=\sum_i(i-1)T_i .
$$

Indeed, evaluate $Q_T$ on the block matrix
$\left(\begin{smallmatrix}0&X\\I&0\end{smallmatrix}\right)$
with $X=\operatorname{diag}(x_1,\ldots,x_p)$. In the decomposition
under the two general linear groups, the trace pairs only equal
shapes $a$ on the two sides. The trace on their carrier factors is
$s_a(X)$ by the ordinary swap trace identity. The coefficient
of $s_\rho(X)$ is therefore $\operatorname{tr}F_T$.

The eigenvalues of the block matrix are $\pm\sqrt{x_i}$. Adding
and subtracting the paired columns of the Weyl alternant separates
even and odd powers. The determinant vanishes unless each parity
group has size $p$. The factors $\sqrt{x_i}$ in the odd group
cancel against the denominator. The two remaining alternant
quotients are $s_u(X)s_v(X)$. The relative sorting sign is
$(-1)^{n(T)}$, since the number of odd powers in even row
positions is $\sum_{i\text{ even}}T_i$ modulo two, while the
denominator has its odd powers in odd positions. This proves
the trace formula. The LR flip on the Specht side is the same
involution by Schur–Weyl duality.

By §1 the absolute trace is at most one. A two-dimensional
orthogonal involution has even trace, so the double space has
one $+$ and one $-$ line. On a single line the sign is
$(-1)^{n(T)}$. This is an intrinsic choice of the two lines.
Their relative orientation is a gauge choice in computing
actual amplitudes.

## 4. Exact symmetry sectors of the crossed transform

At each $T$ write the two output indices as a matrix $M$, in the
same orthonormal copy basis for both couplings. The crossed
transform intertwines
$$
 \xi\leftrightarrow\eta\ \longmapsto\ M^{\mathsf T},\qquad
 \kappa\leftrightarrow\omega\ \longmapsto\ F_T M^{\mathsf T}F_T.
$$
The first symmetry transposes the coupling array and the second
reflects in the opposite diagonal. For the latter all four inner
couplings reverse their factor orders. Their signs cancel in pairs
because either $\kappa=\omega$ or $\xi=\eta$, and a flip and its
inverse have the same real sign on a single line. The crossed
normalization is invariant under these operations.

For the two input types with ordered distinct neighbors, take
normalized sums and differences of the two orderings. The two
families of differences each give a $B$-dimensional sector. In
the flip eigenbasis their output lines are respectively
$(E_{+-}-E_{-+})/\sqrt2$ and $(E_{+-}+E_{-+})/\sqrt2$,
one per double shape. The two transforms agree up to signs
and reindexing because swapping whole rows takes one to the other
and multiplies the output on one side by $F_T$.

The even sector has dimension $E+2B$, with only diagonal copy
entries. The full row swap splits it further. It exchanges
the two families of sums and takes $(a,b,b,a)$ to $(b,a,a,b)$
with positive sign, as the two inner flips are inverse. Its
trace is the number of self-edges
$$
   F=\begin{cases}
   \binom{(p+r-2)/2}{(p-1)/2},&p,r\text{ both odd},\\
   0,&\text{otherwise}.
   \end{cases}
$$
Indeed the pair sums $a_i+a_{p+1-i}$ must equal $r$ except for
one value $r+1$ at the middle row. That row is $(r+1)/2$ and
the upper half is arbitrary between this value and $r$. Hence
the two diagonal signs give blocks of dimensions
$B+(E+F)/2$ and $B+(E-F)/2$.

The shape tests, parity calculation and mark conversions all use
linear scans in $p$ up to logs. Exchange sums use one two-level
rotation per binary choice. For the inner flips one can orient
distinct ordered source pairs by transport under the swap. A
self-pair has sign $(-1)^{n(\rho)}$ by the same alternant argument
with target $\rho$ and a large enough alphabet, since the
multiplicity is one. These operations supply a symmetry reduction
in this gauge. They leave the amplitudes within each block open.

The [enumerator](../../../experiments/box_channels.py) includes local path
and parity tests and closed dimension formulas. The
[tests](../../../tests/test_box_channels.py) compare all output shapes in
small examples to an independent LR reading-word recursion and
check both reflection identities in actual signed Young matrices.
