# The signed RSK endpoint of the real Hecke path

Use the [real Hecke conventions](hecke-barrier.md#1-basis-trace-and-conventions)
and ordinary row insertion on the one-line word of a permutation. Write
$P(g)$ for the insertion tableau, $R(g)$ for the recording tableau and
$N(\lambda)=\sum_i(i-1)\lambda_i$. Define the signed permutation
$$
 C_n|g\rangle=(-1)^{N(\lambda)}|P(g),R(g)\rangle .
$$
For $q=e^{-T}\le 1/2$ the following bound holds on **all** inputs,
including inputs entangled with a reference,
$$
 \|F_n(-T)-C_n\|_{\rm op}\ \le\ 8\binom{n+1}{2}q.                 \tag{1}
$$
Thus $T=O(\log(n/\epsilon))$ suffices for a clean endpoint. A
quasilinear circuit for $W_n(-T)=F_n(0)^T F_n(-T)$ would give
a **full two-index Young QFT**. The [carrier reduction](hecke-carrier.md)
derives a clean reversible RSK circuit from the same transport, including
all shapes. Sections 4–5 below give a direct baseline for RSK and simpler
consequences of transport alone.

## 1. Exact local growth rule

Let $r_x(\lambda)=\beta_{\lambda+x}/\beta_\lambda$ for an addable
cell $x$, with the positive trace weights at $t=-T$. Identify a
cell with its content in arguments of the generator coefficients
$a,b$. We use row numbers to encode tableau paths.

Factor a permutation ending in $k$ as
$g=(s_k\cdots s_{n-1})\widetilde h$, where $h$ standardizes the
first $n-1$ entries and $\widetilde h$ fixes $n$. This adds exactly
$n-k$ inversions. Restriction of the Young matrices to the smaller
group and the trace normalization therefore factor the transform
through $F_{n-1}(t)$ on $h$. For a fixed incoming recording tableau
of shape $\lambda$, the remaining map has entries
$$
 (k,P)\longmapsto (P',x),\qquad
 \sqrt{r_x(\lambda)}\,
 \rho^{\lambda+x}_t(T_k\cdots T_{n-1})_{P',P+x}.                 \tag{2}
$$
The new recording tableau appends $x$. This map is orthogonal for
each $\lambda$, since the entire transform and its preceding change
of basis are orthogonal, and incoming recording paths correspond
bijectively to output recording prefixes.

There is a scan of (2) in order of increasing value. Insert a star
at position $k$ in the old left path. Before the star, emit old
cells unchanged. At the star, the output and old prefixes agree,
say at $\lambda$, and one emits a new cell $x$ with amplitude
$\sqrt{r_x(\lambda)}$. Thereafter the output prefix exceeds the old
one by a cell $y$, the carried cell. On reading an old step
$p:\kappa\to\lambda=\kappa+p$, there are two possibilities.

* If $y\ne p$, emit $p$ and keep $y$ with coefficient one.
* If $y=p$, emit a new cell $x$ and carry that same cell. The
  coefficients, including the star column, form the square block
  $$
  A_\lambda(x,*)=\sqrt{r_x(\lambda)},\qquad
  A_\lambda(x,p)=a(x-p)
       \sqrt{r_x(\lambda)/r_p(\lambda-p)} .                     \tag{3}
  $$
  Here $x$ ranges over addable and $p$ over removable cells.

To check the scan, induct on the length of (2). For $k=n$ there is
only the star column at the last step. For $k<n$, act first with
$T_{n-1}$ on the last two cells $p,x$ of $P+x$. The diagonal term
leaves them in order, so the shorter scan must end with extra cell
$p$ and its normalization $\sqrt{r_p(\kappa)}$. Dividing it out
gives (3). The swapped term is present exactly when $x$ and $p$
can be added to $\kappa$ in either order. It emits $p$, carries $x$
and has coefficient $b(x-p)\sqrt{r_x(\lambda)/r_x(\kappa)}$.
For each old shape and fixed final old cell $p$, the shorter scan
is an orthogonal map by (2) at the preceding size. Undoing all these
shorter maps on the input side of (2) leaves the direct sum of the
blocks (3) and the singleton swapped terms. Indeed the final output
cell coincides with the carry exactly in the blocks (3), and every
possible earlier output path to $\lambda$ occurs for each column.
Thus each block is orthogonal and the positive singleton is one.
This argument also verifies that no extra gauge is hidden in (3).

## 2. Dimension-independent local error

Set $Q=q^2$. If $x$ is added in row $i$, the hook product gives
$$
 r_x(\lambda)=q^{2(i-1)}c_x,\qquad
 (1-Q)^2\le c_x\le1 .
$$
The factor $c_x$ is a product of $(1-Q^h)/(1-Q^{h+1})$ over old
hooks in the row and column of $x$. Within either ray the old
hook lengths are distinct, so the product on that ray is bounded
below by the telescoping product over all positive lengths.

Use the limiting signed permutation of (3) that sends the star
to row 1 positively and a removable row $j$ to row $j+1$
negatively. These are exactly the addable rows. For $d=x-p$,
$$
 a(d)=\frac{1-Q}{1-Q^{|d|}}
 \begin{cases}
 -q^{-1} & d<0,\\
 q^{2d-1}& d>0 .
 \end{cases}
$$
For $i>j$ the distance $d$ is negative. For $i\le j$ it is at
least $1+j-i$. Consequently a column with target row $u$ has
entry at most $q^{|i-u|}/(1-Q)$ in absolute value off its target,
also for the star. The target has the stated sign and magnitude
between $(1-Q)^2$ and 1 by the formula and orthogonality.
In every row and every column the absolute sum of the difference
from the limit is at most
$$
 2Q+\frac{2q}{(1-Q)(1-q)}\le 8q .
$$
The geometric-mean bound on the spectral norm gives the same
estimate in operator norm. The inactive and singleton branches
are exact. Telescoping through $1+2+\cdots+n$ steps proves the
claimed error for the signed growth rule, without a factor from
the number of tableaux.

## 3. Which permutation and which signs?

At the star the new value enters the top row. As old values
increase, the first old cell in that row after the insertion
coincides with the carried extra cell. Its occupant is bumped to
the next row. Subsequent values behave in the same way, since the
carry always marks the extra cell at the end of the current
prefix row. This is Schensted row insertion. The final carried
row gives the recording step. Ending in row $i$ costs exactly
$i-1$ negative coefficients. Their product is $(-1)^{N(\lambda)}$,
proving (1).

The other endpoint follows by transposition. Let $e(P)$ be the
sign of the entries of $P$ read in row-major order, and let
$D|g\rangle=\operatorname{sgn}(g)|g\rangle$. Then
$$
 F_n(T)=U F_n(-T)D,\qquad
 U|P,R\rangle=e(P)e(R)|P^\top,R^\top\rangle .
$$
Transposition negates the axial distance, so $a_T(-d)=-a_{-T}(d)$
and $b_T(-d)=b_{-T}(d)$. Each legal adjacent swap changes $e(P)$.
Trace weights obey $\beta_{\lambda^\top}(T)=\beta_\lambda(-T)$
by the hook formula. These identities give the stated equality
on every reduced product.

## 4. Reversible cost and the remaining condition

The signed row rule admits a simple $\widetilde O(n^2)$ gate,
$\widetilde O(n)$ space implementation. Convert the permutation
to successive ranks among prefixes by repeated deletion and
standardization, with inverse insertion and relabeling. Each
step scans the current list. Equivalently the ranks can be
computed by a divide-and-conquer inversion count using sorting.
In the path register shift a blank to the insertion rank by a
controlled rotation of the suffix. Scan with initially blank
carry, replacing the two blanks at the star by $(1,1)$. While
active, equal row labels $(j,j)$ become $(j+1,j+1)$ and unequal
labels stay fixed. Equality of row labels here is equality of cells
because both extend the same old prefix. At the end the carry is
the new recording row. The reverse scan decrements equal pairs,
recovering the star at $(1,1)$, and leaves unequal pairs fixed.
A modular increment on the equal subspace suffices, and temporary
rank data can be erased from the star location during the scan.
For example, erase the current rank by XOR with the public scan
position controlled by the two blanks immediately before the
increment. Each local gate acts on logarithmic words. No memory
oracle is needed.

A faster classical comparison algorithm for the two tableaux is
given by [Tiskin, ESA 2022](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2022.86).
A classical time bound alone does not count coherent address
routing or specify inverse cleanup. The [reversible row and column algorithm](hecke-rsk.md)
gives $\widetilde O(n^{3/2})$ gates and $\widetilde O(n)$ workspace
unconditionally in both directions.

Write $W_*=F_n(0)^TC_n$. A circuit for $W_n(-T)$ with error $\eta$
approximates $W_*$ within $\eta+8\binom{n+1}{2}e^{-T}$. In particular,
$$
 F_n(0)=C_n W_*^T .                                               \tag{4}
$$
The [carrier reduction](hecke-carrier.md) performs the remaining
RSK conversion in (4) using $O(\log(2n))$ calls to the same endpoint
transport at size $2n$ and quasilinear overhead. The open condition
is relative transport to the endpoint. The
[small-parameter theorem](hecke-uniform.md) covers only a neighbourhood
of the origin.

## 5. What transport alone buys

There is an explicit family of columns for which the RSK conversion
in (4) is cheap. Let $w(P)$ read the rows from bottom to top,
increasing within each row. Inserting these rows builds $P$. More
precisely, when a whole new row is inserted above an already built
suffix, its $j$th letter bumps down the $j$th column to its first
vacancy. All earlier columns are already in final order, and the
old entries below each new one are larger by column strictness.
Hence the recording path $R_\lambda$ depends only on the shape.
It is obtained by concatenating $1,\ldots,\lambda_i$ **as column
numbers** in order of decreasing $i$ and taking running occurrence
counts of each column. Sorting by row and value computes $w(P)$.
Every row boundary in this word is a descent, so cutting it at
descents recovers the row labels. All the required sorts, prefix
counts and their reverses cost $\widetilde O(n)$ gates and space.

Write $|b^\lambda_{P,R}\rangle=F_n(0)^T|\lambda,P,R\rangle$.
Correcting the known sign and using $W_*$ on $w(P)$ gives
$|b^\lambda_{P,R_\lambda}\rangle$. Left multiplication by any
controlled $h\in S_n$ followed by the inverse encoding therefore
implements $\rho^\lambda_0(h)$ on $P$. Multiplication and inversion
of permutations cost $\widetilde O(n)$ by sorting. This works in
superposition over shapes and controls. Inverting the group label
exchanges the two tableau indices.

There is also a clean random partner construction. Use the group
isometry
$$
 J|g\rangle=(n!)^{-1/2}\sum_y|gy,y\rangle,\qquad
 J|b^\lambda_{P,R}\rangle=d_\lambda^{-1/2}
            \sum_i |b^\lambda_{P,i}\rangle|b^\lambda_{R,i}\rangle .
$$
The second identity follows by expanding
$\rho_0(xy^{-1})_{P,R}$ in the real frame. Uniform permutation
preparation can use independent ranks and the
[quasilinear decoder](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding). For $R=R_\lambda$, apply $W_*^T$ to both outputs. The
second word is $w(i)^{-1}$ by RSK symmetry, and the two endpoint
signs cancel. This gives, with the input consumed,
$$
 |P\rangle\ \longmapsto\ d_\lambda^{-1/2}
    \sum_i |\operatorname{RSK}^{-1}(P,i)\rangle|i\rangle .
$$
For a general second index the same split leaves two words with
a common recording partner, both still encoded. Projection onto
a specified partner would have probability $1/d_\lambda$. This
is why the split by itself does not supply the remaining conversion
in (4). The constructions here use a constant number of transport
calls, so their clean errors add with constant overhead.

The [dense checks](../../../tests/test_hecke_crystal.py) compare the
growth rule with independently multiplied generators, verify the
two endpoint gauges, and test the split with its explicitly
decodable reference path.

## 6. An endpoint derivative can change every position

Use $q$ as the parameter and let $U(q)=C_n^T F_n(\log q)$,
extended by $U(0)=I$. The right derivative exists since the
local entries in §2 are powers of $q$ with nonnegative exponents
times factors analytic at zero. For $n=2m$ and $m\ge2$ take
$$
 \begin{aligned}
 g&=(1,m+1,\ldots,2m-1,2,\ldots,m,2m),\\
 h&=(m+1,\ldots,2m,1,\ldots,m).
 \end{aligned}
$$
These one-line words are involutions. Both have just the descent
$m$ on both sides, yet $g(i)\ne h(i)$ for every $i$. Their entry
satisfies
$$
                         U'(0)_{h,g}=-1.                       \tag{5}
$$

Indeed, let $g_0$ omit the final $2m$ of $g$. Its increasing
second run $2,\ldots,m$ bumps the larger entries of the first row
in order. Thus both its tableaux are the row-major tableau $R$
of $\lambda=(m,m-1)$. The two tableaux of $h$ are obtained from
$R$ by appending $2m$ in row 2. Since $g$ ends with its largest
letter, (2) has the identity transversal and gives exactly
$$
 U(q)_{h,g}=(-1)^m\sqrt{r_{(2,m)}(\lambda)}\,
                  F_{n-1}(\log q)_{\lambda,R,R\,;\,g_0}.
$$
The square root is $q(1+O(q^2))$ by §2, and the remaining factor
tends to $(-1)^{m-1}$. This proves (5).

In particular every sum of operators each preserving the letters
outside a proper subset of positions has operator distance at least
one from this derivative. Their entries may otherwise depend on
the whole permutation, with no coefficient bound. This matrix
element is invisible to commutation with the diagonal ascent signs
on either side. The test concerns a specific derivative at $q=0$.
It gives no lower bound on a product of gates implementing a
finite transport.
