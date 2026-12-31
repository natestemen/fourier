# The two marks in the crossed RSK rule

For four equal margins $\rho=(r+1,r^{p-1})$ the [six-factor
formula](merge-six.md) needs a signed permutation. This includes
the ten-channel example at $(p,r)=(2,1)$. We give a scan for both
directions, including **which copy on each side** of a doubled
shape. It uses $\widetilde O(p)$ gates in compact coordinates.
The $2p$ by $2p$ matrix and its array of partitions below are
only for the proof.

## 1. The scan

Use one-based rows. Pad to $p$ parts, and write
$D(a)_k=r-a_{p+1-k}$, permitting a negative last part.
Name the corners $\left(\begin{smallmatrix}a&c\\ b&d\end{smallmatrix}\right)$.
The outputs are $T=(r+\gamma,D(\ell))$ and rows $x,y$ of the
last value and position in the insertion and recording tableaux
respectively. Choose a second child recording obtained by appending
a first-row box to a rectangle. Restore the sign
$(-1)^{N(T)+N(a)+N(b)+N(c)+N(d)}$ by a scan.

* If $a\ne d$, then $b=c$ by [one-box duality](../marks/box-channels.md).
  Take $\ell=D(b)$ and write $a=\ell+e_i$, $d=\ell+e_j$.
  Set $\gamma=\ell+e_i+e_j$ and $x=y=j$.
* If $a=d$, write $D(b)=a-e_I$, $D(c)=a-e_J$. The two marked
  rows $I,J$ end constant runs of $a$. Write $i,j$ for the **first**
  rows of those runs.
  * For $I\ne J$ use $\ell=a$, $\gamma=a+e_i+e_j$, $x=i,y=j$.
  * For $I=J>i$ use $\ell=a$, $\gamma=a+e_i+e_{i+1}$,
    $x=y=i+1$.
  * For $I=J=i$ use $\ell=a-e_i$, $\gamma=a+e_i$ and $x=y=i$.
    The exception is $a_i=0$, which forces $i=p$. Use $x=y=p+1$.

In the last exception $D(\ell)_1=r+1$. The usual common
rectangular predecessor then removes a box in row $p+1$ and one
in row $p$, as in the [two-step decoder](../marks/box-decoder.md#2-a-common-predecessor-for-both-copies).

To invert, the bottom half gives $\ell$, and $\gamma-\ell$
specifies the unordered two steps. Two additions in the same
row identify the last case, with $a=d$ the middle partition and
$b=c=D(\ell)$. For additions in different rows with a forced
order use the long run case. If both orders work and $x=y$,
$d=\ell+e_x$ and $a$ takes the other step. If $x\ne y$, take
$a=d=\ell$ and recover $I,J$ by the ends of the two runs. Every
operation uses a constant number of scans and equality tests.
Compute, swap and erase by the inverse. This accounts for
coherent access to the row lists.

## 2. A representative integer matrix

Use matrix RSK with weak rows, reading position groups in order,
values increasing within each group. Standardize equal values in
order of appearance. At each matrix corner the shape of the
standardized permutation is the same as for the integer matrix
there. The shapes of the subwords on the position or value halves
are the four exterior shapes. Thus a single representative with
these data suffices. The [classical limit](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
is independent of the exterior tableaux, and all four incoming
multiplicities are one.

Rows are position groups and columns value groups. Order both
axes as $-p,\dots,-1,1,\dots,p$. Extend all parts past $p$ by
zero. The nonzero entries can occur only at
$$
 \begin{aligned}
   w_{-i,-j}&=a_{i+j-1}-a_{i+j}, &
   w_{i,j}&=d_{i+j-1}-d_{i+j},\\
   w_{-i,i}&=b_{p+1-i}, &
   w_{i,-i}&=c_{p+1-i}.
 \end{aligned}                                                     \tag{1}
$$
We use the [RSK growth rule, §2.5](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v24i4p6/pdf#page=17).
At each vertex $Z$, let $N,W,B$ be the north, west and northwest
shapes, and $w$ the intervening matrix entry. With $S e_k=e_{k+1}$
and coordinatewise positive part, the rule is
$$
 Z=N+S(W-B)+(1-S)(W-N)_+ +w e_1.                                \tag{2}
$$
Indeed this takes the maximum of the two neighbors in the current
row and carries the excess of their minimum over the diagonal
predecessor to the next row.

In the northwest quadrant, omitting the last $s,t$ groups gives
$(a_{s+t+1},a_{s+t+2},\ldots)$ by (2). Rotation through 180 degrees
preserves shape by reversing both orders, giving $d$ in the southeast.
The two antidiagonals have shapes $b,c$ by their sorted lengths.

Let $K_a$ be the row where $a_{K_a}+b_{p+1-K_a}=r+1$, with sum $r$ elsewhere.
Take the first $p-s$ position groups and the first $p+v$ value groups.
The shape is
$$
  (r^{(v-s)_+},a_{\max(v,s)+1},a_{\max(v,s)+2},\ldots)
                    +[s<K_a\le v]e_1.                            \tag{3}
$$
For $v\le s$ no positive column is seen. At $v=s+1$ the entry
$r-a_v+[v=K_a]$ extends the first row. For $v>s+1$, put $h=v-s$.
The west unmarked list has $h-1$ leading copies of $r$ followed
by $a_v,a_{v+1},\ldots$. North drops that $a_v$. Their maximum
is west. The minimum minus northwest is $(r-a_v)e_{h-1}$,
which (2) carries to row $h$.
For the marks, both neighbors carry the extra first box if
$s+1<K_a<v$, and so does their diagonal predecessor. Exactly one
neighbor carries it at either endpoint $K_a=s+1,v$ and the
predecessor has none. This proves (3). Transposition and reversal
of both orders give all four margins $\rho$.

## 3. The exact southeast growth diagram

Write $u,v$ for the numbers of positive rows and columns already
included. Put $l=\min(u,v)$ and $h=\max(u,v)$. The base array for
a partition $\lambda$ is
$$
 G_k(u,v)=
 \begin{cases}
 \lambda_k & k>u+v,\\
 r & l<k\le h,\\
 r+\lambda_k-\lambda_{u+v+1-k} &\text{otherwise}.
 \end{cases}                                                     \tag{4}
$$
Take $\lambda=a$ if $a=d$, and $\lambda=D(b)$ otherwise.
Use (4) algebraically even if an entry of this base alone is
negative. For $\lambda$ in place of $d$, (4) solves (2) with
the unmarked boundary. In fact for $u<v$ the predecessor
difference $W-N$ is
$(\lambda_u-\lambda_v)(e_u-e_v)$. Thus the correction in (2)
is $(\lambda_u-\lambda_v)(e_u-e_{u+1})$. Subtracting the adjacent
parts in (4) gives $G-N-S(W-B)$ equal to that correction plus
$(\lambda_{u+v-1}-\lambda_{u+v})e_1$. On the diagonal the
correction is zero and transposition handles $u>v$.

Here are all additions to $G$. Write $e_k=0$ for $k\le0$.

**If $a=d$**, add
$$
 [v\ge I]e_{\min(i,u+1)}+[u\ge J]e_{\min(j,v+1)} .              \tag{5}
$$
When $I=J$ and $l\ge I$, replace (5) by
$$
  e_i+\begin{cases}
         e_{i+1} & i<I,\\
         e_{u+v+1-i} & i=I.
       \end{cases}                                               \tag{6}
$$

**If $a\ne d$**, add $F_i+H_j$ with
$$
 F_i=\begin{cases} e_{l+1} & l<i\le h,\\ e_i&\text{otherwise},\end{cases}
 \qquad H_j=\begin{cases}
 -e_{u+v+1-j} & h<j,\\
 e_j& l\ge j,\\
 0 &\text{otherwise}.
 \end{cases}                                                     \tag{7}
$$
Along either edge these formulas reduce to (3). At $u=v=p$
they give exactly the shapes in §1.

### Verifying the two perturbations

Use $u<v$, abbreviate $h_0=\lambda_u-\lambda_v$, and subtract
the base in (2). For a perturbation $f$ the test is
$$
 f=f_N+S(f_W-f_B)+(1-S)R+\delta w\,e_1,\quad
 R=\big(h_0(e_u-e_v)+f_W-f_N\big)_+-h_0e_u.                     \tag{8}
$$
The following table gives all nonzero corrections $R$ when
treating the two terms separately. Substitution in the first
equality of (8) verifies the update.

| Term | Condition | $R$ |
|---|---|---|
| First of (5) | $u<i,\ v=I$ | $-e_u$ |
| First of (5) | $u<i,\ v>I$ | $e_{u+1}-e_u$ |
| Second of (5) | $u=J$ | $e_j$ |
| $F_i$ | $u<i,\ v=i$ | $-e_u$ |
| $F_i$ | $u<i,\ v>i$ | $e_{u+1}-e_u$ |
| $H_j$ | $v=j$ | $-e_u$ |
| $H_j$ | $u=j$ | $e_u$ |

Only $H_j$ changes the source, by
$\delta w=[u+v-1=j]-[u+v=j]$. In the region $v<j$ this creates
and then shifts the negative unit vector in (7).
For (5) each loss at $u$ needs $h_0\ge1$, guaranteed by
$u<i\le I\le v$. If $u\ge i$ and $v=I$, the first term instead
subtracts at $i$ from $W-N$, with no effect on the positive part
since $u=i$ implies $h_0=0$. For different marks a simultaneous
gain at $j$ cannot hit this last subtraction. At $u=v$ with
different marks the newly arriving vectors are handled by the
maximum, with at most one new arrival. For (7), $i,j$ are
distinct addable rows of $\lambda$. A loss at $u$ has a strict
drop between $u$ and $v$, and two losses imply two such drops.
At $v=i$ the extra $e_v$ in $f_W-f_N$ is absorbed by the
negative part there. On the diagonal the neighbors in (7)
coincide. These checks allow the listed corrections to be added.

For the collision $I=J$ at $u=v=I$, both neighbors carry $e_i$
and the diagonal predecessor has no mark. Equation (2) gives
$e_i+e_{i+1}$. For $u=I<v$, north and northwest carry $e_i$.
The west side has in addition $e_{i+1}$ if $i<I$, retained by
the maximum. If $i=I$ the additional $e_v$ is absorbed by the
negative difference at $v$ since the run ends at $I$. The shift
therefore puts it in row $v+1$. Farther inside, either the two
units stay constant or the moving one advances one row per step
by (8). This is exactly (6). The other triangle follows by symmetry.

## 4. Identifying the copies

We still need the row of the last entry with the stipulated
recording for the second child. The high value alphabet $1,\dots,p$
in (1) has weight $(r^p)+e_K$, with $K=I$ in (5)–(6) and
$K=j$ in (7). Its insertion tableau has shape $\rho$, so the
first $r$ columns are full and the extra cell contains $K$.
Change that letter to $p$ by successive crystal operations
$f_K,\dots,f_{p-1}$. After standardization this is the
row-reading rectangle followed by the extra box. It suffices to
find the row $x$ of the last value in the resulting joint tableau.

Here we use the [word crystal and RSK compatibility](https://arxiv.org/pdf/2403.09938#page=16).
Reading rows bottom to top, left to right, cancel pairs $(v+1,v)$
in the subword on these two letters and change the rightmost free
$v$ to $v+1$. This acts on the insertion tableau and preserves
the recording. On concatenated words it acts inside one factor
by the same rule, since earlier surplus $v+1$ letters can cancel
only an initial segment of the later free $v$ letters. Thus
the two high corners retain their shapes. The other corners are
untouched. The output copy identified at the chosen recording
is the one for the original input since the classical limit of
the [square frames](merge-six.md#2-comparing-the-frames-of-a-square)
uses identity on the external carriers. We may make the analogous
choice separately on the position side.

Take the edge $u=p$ in (4)–(7). Its successive differences give
the row counts of each high value $v$ in the joint tableau.
Below row $p$ the shape at step $v$ is
$(r-\ell_v,\ldots,r-\ell_1)$. In the singleton run case of (6)
the moving unit gives exactly the correction from $a$ to $\ell$
in this expression. Consequently the lower tableau fills each
column of height $h$ by $p-h+1,\dots,p$. For $v<p$ all of its
$v$'s pair off, leaving $\ell_v-\ell_{v+1}$ unmatched $v+1$'s.

For the two distinct runs of (5), set $z=j,x=i$. For (7), put
$z=i,x=j$. In either case the top $p$ rows have counts, for $v\ge K$,
$$
       \lambda_v e_v+[v<z]\,(e_{v+1}-e_v)+[v=K]e_x.             \tag{9}
$$
For (6) with $i<I$ use $\lambda_v e_v+[v=K]e_{i+1}$, with
$x=i+1$. For $i=I$ use just $\lambda_v e_v$ and $x=i$ except
at the seam.

At each step $v\ge K$, the earliest occupied row of $v$ is $x$
after the preceding change. For (9) we have $x\le K$ and the
subtraction at $v<z$ is legal because $\lambda_v>0$. At the
first step in the singleton run case $\lambda_K>0$ unless on
the seam. At every subsequent step the previous operation has
added one copy in row $x$.

The rightmost $v$ in this earliest row is free. To see it,
the lower rows have the pairing just described. In the upper
part all $v+1$ letters precede the $v$ letters in reading order
except possibly one early $v$ in row $v+1$ from (9). If $v+1<z$
it has a preceding $v+1$ in row $v+2$. If $v+1=z$, the start
of the run at $z$ implies $\ell_v>\ell_{v+1}$, so a lower surplus
pairs it. All remaining $v$ letters then occur after all remaining
$v+1$ letters. The total excess is one. Hence $f_v$ adds to row
$x$, proving the induction. The final $p$ strip has its rightmost
box in that same earliest row. On the seam $K=p$, $\lambda_p=0$
and the entire final strip is below the top half, starting in
row $p+1$. This proves the claimed $x$. Transpose (1) to get $y$.

The [reference implementation](../../../experiments/merge_crystal.py)
also constructs the output labels independently, by enumerating
skew tableaux, checking rectification and doing inverse RSK.
The [tests](../../../tests/test_merge_crystal.py) compare every
arrow at small sizes and verify the intermediate growth diagrams
including collisions and negative complement entries. The
[scattering circuit](merge-marked.md) uses only the scan in §1.
The [next case](merge-diagrams.md) shows why the count matrix
fails with two extra boxes and replaces it by a construction
for arbitrary diagrams on two adjacent sides.
