# The full horizontal third margin by one insertion row

Let $A=(r^p)$, $|\theta|=k$, $|\eta|=k-f$, $0\le f\le k$,
with at most $p$ rows in both diagrams. In the crossed array
$$
 \begin{array}{cc|c}
    a&b&S=A+\theta\\
    c&d&A\\ \hline
    R=A+\eta&A+(f)&T
 \end{array}
$$
put $D(t)_i=r-t_{p+1-i}$, $d'=D(b)$, $x=d-d'$.
Then $d\subseteq A$, $c=D(d)$ and $b/c$ is a horizontal strip
of size $f$, by determinant duality and Pieri. Equivalently,
$d'_i\le d_i$ and $d'_i\ge d_{i+1}$ for $i<p$. There is
**no restriction on how many rows the strip meets**. A negative
last part of $d'$ is allowed, with the same translation of both
skew endpoints as in the [single-row calculation](merge-third.md).

**Claim.** In the compact coordinates below, the entire signed
classical permutation of the [six-factor identity](merge-six.md),
including both LR copies and its inverse, costs
$$
                   \boxed{\widetilde O(p+k)}
$$
bounded-arity gates. Arithmetic uses logarithmic words in
$m+1$, $m=2pr+k$. This is an exact reversible calculation.
The six quantum basis changes and the ordinary crossed transform
have their own costs. The estimate excludes conversion
of physical permutations into compact labels.

## 1. Shared capacity and the first failed shortcut

Use the [LR companions](merge-diagrams.md#2-the-two-independent-boundary-chains)
$B,L$ of the top and left input copies. Their skew shapes and
contents are $a/d',\theta$ and $a/d,\eta$, respectively. Thus
the row lengths of $B$ are $\theta$ and its weight is $a-d'$.
The two other input copies are unique. Number rows from one.

Try running the [single-row width test](merge-third.md#3-an-arbitrary-number-of-boxes-from-a-single-row)
separately for every nonzero $x_i$ and adding the answers. At
$p=3,r=1$, take
$$
 a=(2,1,0),\quad d=(1,1,0),\quad d'=(1,0,-1),\quad
 B=((1,3),(2)),\quad L=((1)).
$$
The two calls for $i=2,3$ each give $(0,1,0)$. Their sum would
give $(2,3,0)$ above the rectangle, which is not even a partition.
The correct displacement is $(1,1,0)$, with $T=(4,3,1,1)$.

Here is a shared calculation. Start with $\lambda=d'$, $y=x$.
For each row $h$ of $B$ from top to bottom, write $n_i$ for its
letter counts and $\mu=\lambda+n$. Starting at $i=p$ and working
down to $2$, send
$$
           (y_i+\mu_i-\lambda_{i-1})_+
$$
units from $i$ to $i-1$, including any units just received.
Write $y'$ for the result. The new row of $B'$ has counts
$$
                 n'_i=\mu_i+y'_i-\lambda_i-y_i^{\rm old}.
                                                               \tag{1}
$$
Continue with $\lambda=\mu$, $y=y'$. Finally set $\Delta=y$,
$\gamma=a+\Delta$. The output in compact coordinates is
$$
 \boxed{T=(r+\gamma_1,\ldots,r+\gamma_p,c),\qquad
        Q\text{ copy }B',\qquad P\text{ copy }(a,L).}          \tag{2}
$$
Here $B'$ is an LR companion for $\gamma/d$ of content $\theta$.
The $Q$ copy uses the [two-diagram output convention](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal).
On the $P$ side choose the second child tableau to be the
row-reading rectangle followed by $f$ steps in row one. Its
rectangular part uses the old copy $L$ at total $(r+a,c)$.
The last $f$ steps are the rows of $\gamma/a$ in weakly
decreasing order, with row $i$ repeated $\Delta_i$ times.
These steps recover $a$. This convention fixes each output
copy using just the data of its own coupling.

The sign is $(-1)$ raised to
$$
      N(T)+N(a)+N(b)+N(c)+N(d)+N(\theta)+N(\eta),
      \qquad N(t)=\sum_i(i-1)t_i .
$$
The four determinant contributions cancel in the
[general sign](merge-six.md) and $N((f))=0$.

## 2. Why a single insertion row suffices

Start a multiset of available sites with $k$ copies of site one
and $\lambda_{i-1}-(\lambda_i+y_i)=d'_{i-1}-d_i$ copies of
site $i$ for $2\le i\le p$. Read each row of $B$ **right to
left**, still working from top to bottom. On letter $i$ remove
the largest available $j\le i$, emit $j$, and add site $i+1$.
Site $p+1$ can never be requested. Reverse the emitted sequence
within each row to get $B'$.

During a row the deposited sites all exceed the remaining
requests. At site $i$ the demand is $n_i$ plus the overflow
from larger sites. Its excess over the old supply is exactly
the transfer in §1. The numbers filled are (1). The new supply
at $i>1$ through $p$ is
$$
    \lambda_{i-1}-\lambda_i-y_i^{\rm old}-n'_i+n_{i-1}
      =\mu_{i-1}-\mu_i-y'_i .
$$
The initial supply at one suffices for all $k$ requests. Also
$0\le y'_i\le\lambda_{i-1}-\mu_i$ for $i>1$, since the
old-to-new step of $\lambda$ is horizontal. Thus both the
new step $\lambda+y^{\rm old}\to\mu+y'$ and the final
$a\to\gamma$ are horizontal. The strip length is preserved
and the updated skew chain starts at $d$.

Negate all site indices. The operation is now ordinary insertion
of $-i-1$ into a sorted row, bumping the smallest strictly larger
value $-j$. The requests within one row are weakly increasing,
as are their bumps. For two consecutive request rows $\alpha,\beta$
of lengths $l\ge n$, strict columns of $B$ give
$\beta_s<\alpha_{l-n+s}$. After the first row all its requests
are still present in order. At step $s$ of the second row the
witness $\alpha_{l-n+s}$ is still available. Indeed earlier
step $t$ removes at most the value $\alpha_{l-n+t}$, taking
the earliest equal copy. Consequently the bump of $\beta_s$
is at most $\alpha_{l-n+s}$, strictly smaller than the bump
of $\alpha_{l-n+s}$. Reversing order and sign proves the columns
of $B'$ are strict. Together with the horizontal skew chain,
this is exactly the companion condition.

**Inverse.** From $T$ recover $\gamma,d$. Start with
$a_{i-1}-\gamma_i$ copies of $i$ for $2\le i\le p$, and
$k$ copies of $p+1$. Read $B'$ bottom to top, left to right.
On $j$ replace the least site $h>j$ by $j$ and recover $i=h-1$.
This undoes each step because no site in $(j,i]$ was present
when $j$ was chosen. Site one cannot be bumped in reverse, and
padding the largest site does not change any choice on valid
inputs. Recover $d'=a-\operatorname{wt}(B)$ and $b=D(d')$.
The inverse needs no saved transfer pattern.

**Fixed wiring.** In either direction store the initial sorted
row by at most $p+1$ run lengths. For request $z_t$ initialize
the slot score to one plus the number of initial entries $\le z_t$.
Use a sort and prefix sums. The final slot is
$$
  s_t=1+\max\left\{
        \#\{\text{initial entries}\le z_t\},
        \max_{u<t,\ z_u\le z_t}s_u\right\}
$$
with zero for the empty maximum. This follows by imagining
the sorted preload inserted first. The
[one-row sorted scans](../reductions/hecke-rsk.md#1-one-row-by-sorted-scans)
compute all slots with these initial scores, breaking ties by
increasing time. Sort requests by slot and time. The first
in each slot bumps the corresponding initial value, found by
merging slot numbers with cumulative run endpoints. Each later
one bumps the previous request there. All sorts have public
size $O(p+k)$, including the conversion between companion and
skew labels. Copying and reversing the work, then erasing the
old labels with the inverse, gives the stated clean bound.

## 3. Repairing the right margin in the actual RSK square

The remaining issue is why the calculation gives the *particular*
permutation selected by RSK. The [failed representative](merge-third.md#3-an-arbitrary-number-of-boxes-from-a-single-row)
used lowest $b$ followed by highest $d$ on the right. We will
raise the high letters of the top half before joining the two.
Work with the [usual word crystal convention](merge-crystal.md#4-identifying-the-copies).
In bottom-up row reading, match each $v$ to the last unmatched
$v+1$ to its left. The operator $e_v$ changes the first
unmatched $v+1$ to $v$. Iteration changes the first requested
number of such unmatched letters. These operations on an
alphabet interval commute with insertion, and preserve recordings
of the whole word and of the interval. In particular they preserve
the top LR copy by the binary map, as in the
[output argument](merge-strip-edge.md#4-reading-the-two-copies).

Use the [boundary construction](merge-diagrams.md#2-the-two-independent-boundary-chains)
for $B$ with inner $d'$ and for $L$ with inner $d$. The high
skew tableau of the top margin rectifies to lowest $b$. Apply
to its high alphabet, in descending order of $v$,
$$
        e_v^{\alpha_v},\qquad \alpha_v=\sum_{i>v}x_i,
                      \qquad v=p-1,p-2,\ldots,1 .               \tag{3}
$$
The southeast quadrant is still the triangular $d$ matrix
and the left boundary is unchanged.

On the straight lowest $b$ tableau this modifies only its first
row. Its original first-row counts are
$m_i=d'_{i-1}-d'_i$, with $d'_0=r$. Row $h$ has $m_{i-h+1}$
letters $i$ for $i\ge h$. The lower $v+1$'s still pair with
$v$'s at step $v$. The first row has
$m_{v+1}+\alpha_{v+1}\ge\alpha_v$ free $v+1$'s since
$d'_v\ge d_{v+1}$. Its final counts are
$m_1+\alpha_1$ and $m_i-x_i$ for $i>1$.
For $1<v<p$ the number of free $v+1$'s is now
$x_v+m_{v+1}-x_{v+1}=d_v-d_{v+1}$. For $v=1<p$ it is
$d_1-d_2-x_1$. Appending highest $d$ cancels them all.
The weight is $(r+f,r,\ldots,r)$ and the word is highest.
This proves the right margin with its unique Pieri copy.
For $p=1$ the same conclusion is immediate from the weight.

## 4. How the repair changes the boundary

Let $\lambda^h$ be the skew chain after the first $h$ companion
rows, so $\lambda^0=d'$ and $\lambda^p=a$. Let $y^h$ be the
distribution in §1 at the same cut. For $1\le v<p$ write
$U_{h,v}$ for the number of changes in (3) at step $v$ in
skew rows **strictly below** $h$. Put $U_{0,v}=\alpha_v$ and
$U_{h,p}=0$. Then
$$
 U_{h,v}=\min\{U_{h-1,v},\,S_{h,v}+U_{h,v+1}\},\qquad
 S_{h,v}=\begin{cases}
       \lambda^{h-1}_v-\lambda^h_{v+1} & h\le v,\\
       0 & h>v .
       \end{cases}                                               \tag{4}
$$
Indeed the original count of high letter $i$ in skew row $h$
is $n_{hi}+[h=i]\,(r-a_i)$, with $n_{hi}$ the count in $B$.
Subtract the number of $v$'s in rows $\ge h$ from the number
of $v+1$'s strictly below $h$. The result is $S_{h,v}$, always
nonnegative by the skew column inequalities. The preceding
step adds $U_{h,v+1}$ to that surplus. This is the stack size
just after reading the $v$'s of row $h$. Later cancellations
remove the most recent unmatched letters first. The first
$\alpha_v$ surviving letters therefore have below-row counts
given by the successive minima (4).

For $v\ge h$, (4) gives
$$
                    U_{h,v}=\sum_{i>v} y_i^h .                  \tag{5}
$$
This is exactly the capacity recurrence. The tail after
choosing site $v+1$ is the smaller of its former total and
the new tail strictly beyond that site plus its capacity
$\lambda^{h-1}_v-\lambda^h_{v+1}$. For $v<h$,
$U_{h,v}=U_{h,h}$ by (4), since $U_{h-1,v}\ge U_{h,h}$
by the preceding row and (5). The entries $y_i^h$ with $i\le h$
are already final, as later rows of both $B$ and $B'$ have
no such letters in (1).

At value cut $v\ge1$ the change to row $h$ of the boundary
is $U_{h-1,v}-U_{h,v}$. For $h\le v$ this is the change in
the number of letters $\le v$ of row $h$ from $B$ to $B'$
by (1) and (5). For $h>v$ it is $\Delta_h$. Hence
$$
 Z(0,0)=a,\qquad
 Z(0,v)=(r+(B'_{\le v})_1,\ldots,r+(B'_{\le v})_v,
                         \gamma_{v+1},\ldots,\gamma_p).        \tag{6}
$$
This is the ordinary upper boundary for $\gamma,d,B'$ at
every **positive** cut. The unchanged origin still matters.
The [edge calculation](merge-strip-edge.md) propagates (6)
and the original left boundary through the square. It proves
both copy identifications in (2). An
[independent calculation by LR inequalities](merge-seam.md)
checks the total and the full upper triangle.

## 5. Checks

The [insertion calculation](../../../experiments/merge_strip.py)
uses run-length preloads. The [independent reference](../../../experiments/merge_strip_reference.py)
enumerates ordinary LR labels, reconstructs all four masks and
corner permutations, and runs ordinary RSK. It decodes the
two rectangular output labels independently by inverse RSK.
The [tests](../../../tests/test_merge_strip.py) compare both
directions and both copies. The six main size choices give
10,214 arrows including 6,923 with the strip in multiple rows.
No large gate array or quantum LR rotation is simulated.

With [four horizontal margins](merge-four.md), the two
high-alphabet repairs can be combined directly on row lengths.
