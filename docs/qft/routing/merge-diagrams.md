# A deterministic total shape with two arbitrary added diagrams

The most literal extension of the [two-mark calculation](merge-crystal.md)
fails immediately. Take $p=2,r=1$ and try to add two horizontal
boxes to **every** margin. Use corners $a=d=(1)$ and
$b=c=(2,1)$. All four couplings to $(3,1)$ are legal by Pieri.
But the count matrix in (1) of that calculation is
$$
 \begin{pmatrix}0&0&0&2\\0&1&1&0\\0&1&1&0\\2&0&0&0\end{pmatrix}.
$$
Its first two rows have insertion shape $(2,2)$. Matching the
weights has selected a different irreducible.

Instead keep two margins rectangular and specify the **whole
boundary chain** of each remaining margin. This accommodates
arbitrarily large additions and arbitrary LR multiplicities.

## 1. The result

Put $A=(r^p)$ and $D(d)_i=r-d_{p+1-i}$. Use the
[growing-diagram margins](../marks/mark-transport.md)
$$
 \begin{array}{cc|c}
     a & b & A+\eta\\
     b & d & A\\ \hline
     A+\theta & A & T
 \end{array}
 \qquad b=D(d),\qquad |\theta|=|\eta|=k .
$$
The two diagrams have at most $p$ rows. The lower and right
determinant restrictions force the two $b$'s, and $d\subseteq A$.
The other incoming copies are indexed by LR tableaux of shape
$a/d$ and contents $\theta,\eta$, by dualizing $b$ in $U(p)$.
There is no bound on $k$ here.

**Classical rule.** Every copy at these four corners goes to
$$
                   \boxed{T=(r+a_1,\ldots,r+a_p,D(d)).}         \tag{1}
$$
The two output copies depend separately on the two input
copies with the same added diagram. In compatible coordinates
they pass through unchanged. The sign is
$(-1)^{N(T)+N(a)+N(d)+N(A+\eta)+N(A+\theta)}$ by the
[six-factor formula](merge-six.md). In LR tableau coordinates
the rule and its inverse take $\widetilde O(p+k)$ gates,
including the signs. Store a skew filling by the list of its
$k$ entries in row order, with row indices, and compute shape
sums from the row lengths. No ranks among LR tableaux are needed.

**Scattering consequence.** In ordinary coupled coordinates,
$XJ$ lies within $24e_m$ in operator norm of a map performing
(1) followed by a tensor product of two unitaries on the two
copy spaces at that label, for $m=2pr+k$, $24e_m<1$. This is
uniform over all corner and total labels. In particular measuring
a different total shape on such an input has probability at most
$(24e_m)^2$. Replacing the copy unitaries by identities would
need a separate argument. The [ordinary transform bound](../marks/mark-transport.md)
has its own dependence on $k$ and the copy convention. This
statement does not implement general scattering.

**Update.** The [growing-mark calculation](merge-marked-growth.md)
now supplies a proposed quantum circuit for this family in compact
coordinates. The [horizontal case](merge-strip-quantum.md) also
has a separate solution using one scalar phase per fork.

## 2. The two independent boundary chains

Use the notation of the [matrix growth proof](merge-crystal.md#2-a-representative-integer-matrix)
with position groups on the vertical axis. Fix an LR filling of
$a/d$ with content $\theta$. Form its companion $B$ by placing in
row $h$ the row numbers $v$ of the entries $h$ of the filling,
sorted increasingly. Its shape is $\theta$ and its content is
$x_v=a_v-d_v$. The lattice reading rule makes $B$ column strict.
Indeed the number of $h+1$ entries through any row of the filling
cannot exceed the number of $h$ entries through the preceding row.
Let $B_{\le v}$ denote the shape of the letters through $v$.
Set the boundary at all first-child positions and the first $v$
high values to
$$
 Z(0,v)=(r+(B_{\le v})_1,\ldots,r+(B_{\le v})_v,
                        a_{v+1},\ldots,a_p).                     \tag{2}
$$
Choose the other chain $Z(u,0)$ independently using $\eta$.

Here is a check of realizability. Write $n_{hv}$ for the number
of $v$'s in row $h$ of $B$. Column strictness in $a/d$ says
$$
 d_v+\sum_{s<h}n_{sv}\ \ge\
 d_{v+1}+\sum_{s\le h}n_{s,v+1}.                                \tag{3}
$$
These are just comparisons of row endpoints at each letter.
In particular $a_v-n_{vv}\le d_{v-1}$ for $v>1$, with the
bound $r$ sufficient at $v=1$. In (2) the added numbers of
cells in rows $1,\ldots,v$ are $n_{hv}$ with $r-a_v$ added
in row $v$. They are nonnegative by this bound, and the
new row $v$ has length $r+n_{vv}\ge a_{v+1}$ and is bounded
by the previous length of row $v-1$ for $v>1$. The other
interlacings follow from $B$. This gives horizontal strips.

The high skew tableau of (2) rectifies to the lowest tableau
of shape $b$. In bottom-up row reading every $v$ can be paired
with an earlier $v+1$. Indeed compare the number of $v+1$'s
strictly below row $h$ with the number of $v$'s in and below
row $h$, for $h\le v$. Their difference is the left side less
the right side in (3), hence nonnegative. Its weight is
$(r-d_1,\ldots,r-d_p)$, determining the claimed lowest tableau.
Distinct $B$ give distinct chains and recover all copies by the
LR count.

To realize these chains simultaneously, take the two low
tableaux of $a$ highest and use (2) to extend each. Prescribe
the southeast matrix with entries $d_{u+v-1}-d_{u+v}$,
extending parts by zero. Its two tableaux are highest of shape
$d$, by the triangular growth rule. Each off-diagonal corner
has a high-alphabet tableau fixed to the lowest $b$ just found.
The other tableau and the associated binary mask can be recovered
by undoing the classical binary map (4) of the
[six-factor note](merge-six.md) at the specified chain.
Equivalently undo RSK with one arbitrary compatible recording
and read the two subwords. Only their mask and the requested
side of their tableaux are used. The two recoveries use different
legs of the corners. Joining the four corner permutations with
the four masks gives a representative. Each second margin has
the lowest $b$ followed by highest $d$, which gives the full
rectangle. For instance the combined word has weight $(r^p)$
and its row-reading signatures cancel completely, since the
surpluses on the two factors are opposite. Standardization
preserves these shapes.

## 3. Two triangles meeting at a fixed diagonal

For a companion let $\sigma[s,t]$ be the insertion shape of
its row word restricted to letters $s,\ldots,t$ and use the
empty shape for empty intervals. Put $l=\min(u,v)$, $h=\max(u,v)$.
The complete solution on the southeast square is
$$
 Z_k(u,v)=\begin{cases}
    a_k & k>u+v,\\
    r+\sigma[l+1,h]_{k-l} & l<k\le h,\\
    r+a_k-d_{u+v+1-k} & \text{otherwise}.
 \end{cases}                                                     \tag{4}
$$
The middle band uses the companion of $\theta$ if $v>u$ and
of $\eta$ if $u>v$. In particular it disappears on the diagonal.
This is the reason the two copies remain separate.

We recall the interval identity behind the check. For $u<v$
write
$$
 M=\sigma[u,v],\quad B'=\sigma[u,v-1],\quad
 W'=\sigma[u+1,v-1],\quad H'=\sigma[u+1,v].
$$
Removing the smallest letter strip by jeu de taquin gives
$$
 H'_s=\max(M_{s+1},W'_s)+\min(M_s,W'_{s-1})-B'_s,\qquad
 W'_0=+\infty.                                                  \tag{5}
$$
This is the [Gelfand–Tsetlin toggle](https://www.math.ucla.edu/~galashin/papers/toggle.pdf#page=2).
Indeed the strip of holes left after rectifying through $v-1$
is $B'/W'$. Switch it through the last horizontal strip $M/B'$.
Columns occupied by both force a vertical slide. In row $s$ the
remaining freely sliding interval runs from
$\max(M_{s+1},W'_s)+1$ to $\min(M_s,W'_{s-1})$. Exchanging the
free counts of holes and letters reflects the old endpoint
$B'_s$ in this interval, giving (5). Rectification commutes with
taking a value interval up to Knuth equivalence, which identifies
these four shapes.

The endpoint inequalities needed in the full growth grid are
$$
        M_1\le a_u-d_v,\qquad M_{v-u+1}\ge a_v-d_u .             \tag{6}
$$
In fact each column of the original skew LR tableau on rows
$u,\ldots,v$ gives a strictly decreasing subsequence of the
restricted companion word. The entries of a column increase
downward, so their original row numbers appear in decreasing
order in the bottom-up companion reading. There are at most
$a_u-d_v$ columns. At least $a_v-d_u$ meet all the rows.
The first bound follows from longest increasing subsequences.
For the second, a union of $v-u$ weakly increasing subsequences
misses at least one letter per full column. Apply
[Greene's theorem](https://www.symmetricfunctions.com/rsk.htm)
and the height bound $v-u+1$.

Now substitute (4) into the growth rule (2) of the
[two-mark proof](merge-crystal.md#2-a-representative-integer-matrix)
at $u<v$. At row $u$ the western neighbor has length
$r+a_u-d_v$ and the northern neighbor $r+M_1$. At row $v$
the west has $r+a_v-d_u$ and north $r+M_{v-u+1}$. Thus (6)
selects west for the first maximum and north for the second.
Between them the growth equation for row $u+s$ is exactly
(5), with the minimum at the first step supplied by $M_1$
and the maximum at the last by $M_{v-u+1}$. Outside that band
the neighbor lengths agree except at the two stated seams.
The differences carried from row $k-1$ telescope the $d$ terms
from $-d_{u+v-k}$ to $-d_{u+v+1-k}$, with the first difference
supplied by the matrix entry. At $u=v$ both neighbors have the
same single middle part $r+x_u$, independent of the companion,
and the same substitution applies. The transpose checks $u>v$.
Together with (2) this proves (4).

At $u=v=p$ this yields (1). On the two final edges only one
companion occurs on each edge. The original left margin
$A+\theta$ determines the final position copy above
$A+\theta,A$, and the top margin $A+\eta$ determines the final
value copy above $A+\eta,A$. This is easiest to see by taking
$v=p$ and varying $u$ for the position copy. Both high child
tableaux are the fixed highest rectangle. From the interval
shapes on the final edge one recovers the companion uniquely
by undoing the toggles (5), or by bijectivity of the classical
map since the other edge is independent. Thus it is legitimate
to name the output copies by the original LR fillings.

The [small reference](../../../experiments/merge_diagrams.py)
starts independently with all ordinary LR recordings at the
output, runs inverse RSK, and compares the entire southeast
square with (4). The [tests](../../../tests/test_merge_diagrams.py)
include different diagrams on the two sides and repeated copies.

Adding [one box to a third margin](merge-third.md) makes the
total shape depend on the top copy. The first saturated interval
of its companion word determines the change.
