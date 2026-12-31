# A third marked margin splits a copy space

Keep the notation of the [two-diagram rule](merge-diagrams.md).
The next change is just one more box. Take $A=(r^p)$ and
$$
 \begin{array}{cc|c}
    a&b&A+\theta\\
    c&d&A\\ \hline
    A+\eta&A+\square&T
 \end{array}
 \qquad |\theta|=k,\quad |\eta|=k-1 .
$$
Here $\square=(1)$, both diagrams have height at most $p$, and
we use the signed classical permutation of the
[six-factor identity](merge-six.md). The number of incoming
copies can be arbitrarily large.

## 1. Failure on nine letters and a replacement rule

Set $p=3,r=1$, $\theta=(2,1)$ and $\eta=(2)$. Fix the corners
$a=b=(2,1)$, $c=(1,1)$ and $d=(1)$. There are two copies at the
top margin. All three other couplings are unique.

| Top companion by rows | Row receiving the extra box | Total $T$ |
|---|---:|---|
| $(1,2),(3)$ | 3 | $(3,2,2,1,1)$ |
| $(1,3),(2)$ | 2 | $(3,3,1,1,1)$ |

Thus there is no function of the four corner shapes alone giving
the total shape. Even arbitrary changes of incoming copy basis
preserve the two nonzero ranks in this example.

**Rule for all sizes.** The determinant coupling gives $c=D(d)$.
By duality and Pieri, $b=c+\square$ in an addable row, so that
$$
             d'=D(b)=d-e_i,\qquad 1\le i\le p.
$$
The top copy is an LR filling of $a/d'$ of content $\theta$.
The left copy is a filling of $a/d$ of content $\eta$. These
identifications follow by moving the dual factor across the
intertwiner in $U(p)$. If $d'_p=-1$, translate both ends of
$a/d'$ one column right, which twists both by the same determinant.
Write $B$ for the [companion](merge-diagrams.md#2-the-two-independent-boundary-chains)
of the top filling. Read its rows bottom to top and each row left
to right. Let $w(j,i)$ be the length of a longest weakly
increasing subsequence using only letters between $j$ and $i$.
Then
$$
 \boxed{\displaystyle
 s=\min\{j\le i:w(j,i)=a_j-d_i+1\},\qquad
 T=(r+a+e_s,\ c).}                                               \tag{1}
$$
In particular the bottom half is still fixed and the left copy
does not influence $s$. The set is nonempty since the number of
letters $i$ is $a_i-d_i+1$. In the example the words are $312$
and $213$. The interval $[2,3]$ has widths one and two,
respectively, and the threshold there is two.

**Gate bound.** The clean computation of $T$ retaining its input
costs $\widetilde O(p+k)$ gates. Form the companion word by a sort.
Mask letters exceeding $i$, reverse time and negate the letters,
breaking ties by increasing new time. The
[one-row circuit](../reductions/hecke-rsk.md#1-one-row-by-sorted-scans)
gives all increasing subsequence lengths ending at each letter
in this new order. These are the allowed starting lengths in
the original order. Take maxima by original letter and suffix
maxima over the alphabet. This gives every $w(j,i)$ in one pass.
Find the first equality, write the shape and reverse the work.
No random access to a mutable tableau is charged as a single gate.

## 2. Proof by the growth rule

Use the [boundary chains and growth rule](merge-diagrams.md#2-the-two-independent-boundary-chains)
from the two-diagram calculation. On the top boundary substitute
$d'$ for $d$. On the left use $d$ as before. The southeast
matrix still has entries $d_{u+v-1}-d_{u+v}$. The top boundary
argument works with negative last part as well, since it only
needs the upper bound $d'_1\le r$ and the skew column comparisons.
The high value tableau of the top half is now lowest $b$.
Follow it by highest $d$. To verify the right margin, use column
reading on the lowest tableau, columns left to right, bottom up.
Deleting the new top letter of the column that grew in $c\to b$
gives the lowest word of $c$. The shorter concatenation has shape
$A$. Adding one letter increases the sum of the first two row
lengths by at most one by Greene's theorem. The new weight has
$r+1$ identical letters $i$, forcing the first row to have
length $r+1$ by the same bound for one row. All remaining rows
have length at most $r$ and the alphabet has size $p$. This
forces $A+\square$ (immediate for $p=1$). There is just one
copy here. Thus these simultaneous boundaries give actual inputs.

Let $u,v$ count positive position and value groups. In the
[unperturbed formula (4)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal)
keep the entries $a_h$ for $h>u+v$ and
$$
                 r+a_h-d_{u+v+1-h}
$$
for $h\le\min(u,v)$ or $\max(u,v)<h\le u+v$. In the first
of these two ranges add $[h=s][v\ge i]$. The middle entries
for $u>v$ are unchanged. We verify these assertions while
computing the middle entries above the diagonal one row of the
grid at a time.

### Passing from $u=j-1$ to $u=j$

The current middle entries at $(j-1,v)$, after subtracting $r$,
are a tableau chain $M(v)$ on letters $j,\ldots,p$. It is the
companion of an LR filling on these rows of $a$ with inner
weight $f$. Initially $f=d'$. Once the extra box has been
placed, $f=d$ on all remaining rows. Before placement, $M(v)$
is the rectification of $B$ restricted to $[j,v]$ by the usual
interval toggle, so $M_1(i)=w(j,i)$ for $j\le i$.

At $v=j$ the two lengths in row $j$ are $r+a_j-f_j$ from
above and $r+a_j-d_j$ from the left. At $v>j$ the corresponding
lengths are $r+M_1(v)$ and $r+a_j-d_v$ before any placement
in this row. The [interval bounds (6)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal)
give
$$
             M_1(v)\le a_j-f_v,\qquad
             M_{v-j+1}(v)\ge a_v-f_j\ge a_v-d_j.
$$
Consequently the only possible excess of the northern length
at the first comparison is one unit at $v=i$. The second
inequality keeps the comparison at row $v$ unchanged. The
first excess occurs exactly at $j=s$ in (1), including the
diagonal case $j=i$. Thereafter the west length in row $s$
retains the unit. For $h<j$ already carrying the unit, the
north and west corrections are $[v\ge i]$ and $[v-1\ge i]$.
Their maximum retains the unit and their minimum cancels the
northwest correction in the carry. Below the diagonal the
comparison at the first middle row already favors the neighbor
carrying any such unit, by the same interval bound for the left
companion. On the diagonal the smaller length is unchanged.
All rows beyond the middle therefore have the same carries as
in the unperturbed calculation. This proves the stated outer
entries provided the next middle chain has the claimed property.

### Why the unit cannot split again

If no excess occurs, the middle chain is just the ordinary
interval toggle. Here is a verification that also handles the
step where the excess occurs. Write $P_v=[j=s][v=i]$ and let
$H(v)$ be the new middle chain, starting with $H(j)=0$.
Define
$$
 n_{hv}=M_h(v)-M_h(v-1),\qquad
 C_h(v)=(M_{h+1}(v)-H_h(v-1))_+,\quad C_0(v)=0 .
$$
For $v>j$ the growth rule in row $j+h$ is exactly
$$
 H_h(v)-H_h(v-1)
    =n_{hv}+C_h(v)-C_{h-1}(v)-[h=1]P_v.                         \tag{2}
$$
Indeed the maximum contributes $C_h(v)$ above the old endpoint,
and the minimum in the previous row loses $C_{h-1}(v)$, or
$P_v$ in the first row. At the last row the lower interval
bound gives the same maximum. For $j=i=s$ the placement was
already on the diagonal, so no $P_v$ is needed for $v>j$.

For clarity, $H$ is an interlacing chain. Inductively
$M_{h+1}(v-1)\le H_h(v-1)\le M_h(v-1)$. Thus
$C_{h-1}(v)\le n_{hv}$ for $h>1$. Also $P_v\le n_{1v}$
since an excess at $v=i>j$ requires
$M_1(i)>a_j-d_i\ge M_1(i-1)$. Formula (2) gives
$H_h(v)\ge\max(H_h(v-1),M_{h+1}(v))$.
The inequality $C_h(v)\le M_h(v-1)-H_h(v-1)$ gives
$H_h(v)\le M_h(v)$. Finally $H_h(v-1)\ge H_{h+1}(v)$
follows from $H_{h+1}(v)\le M_{h+1}(v)-C_h(v)$
by the same bound. This establishes the induction, starting
from the single letter at $j$.

Summing (2) over $h$ shows the new weight on each remaining
letter $v$ is $a_v-f_v-P_v$. It remains to check the
[skew column inequalities (3)](merge-diagrams.md#2-the-two-independent-boundary-chains)
with inner parts $f_v+P_v$. For $j<v<p$, denote the old slack by
$$
 D_{h,v}=f_v+\sum_{z<h}n_{zv}
             -f_{v+1}-\sum_{z\le h}n_{z,v+1}\ \ge0 .
$$
Using (2), the new slack is
$$
 D_{h,v}+C_{h-1}(v)+[h=1]P_v-C_h(v+1).
$$
It is nonnegative. Indeed (2) implies
$H_h(v)\ge M_{h+1}(v)+n_{hv}-C_{h-1}(v)-[h=1]P_v$.
Also $n_{h+1,v+1}-n_{hv}\le D_{h,v}$ by $D_{h+1,v}\ge0$.
Combine the two bounds in the definition of $C_h(v+1)$.
Thus the updated companion is valid. After the first excess
the inner parts are exactly $d$ on the remaining rows, so no
other excess is possible. Evaluating at $u=v=p$ proves (1).

## 3. An arbitrary number of boxes from a single row

Replace $A+\square$ by $A+(f)$ and take $|\eta|=k-f$, $f\ge1$.
Restrict the input to $b=c+f e_{p+1-i}$, so $d'=d-fe_i$.
There is still just one right copy by Pieri. All $f$ letters
removed from the lowest $b$ to recover the lowest $c$ in the
column argument are $i$. Thus the first row of the combined
word has length at least $r+f$ and the first two rows have at
most $2r+f$ boxes. This gives the required right margin.

The boxes need not arrive together. For $p=3,r=1$, $f=2$,
$\theta=(4)$, $\eta=(2)$, take $a=(3)$, $b=(3,1)$, $c=(1,1)$
and $d=(1)$. The top companion has word $1133$. One added box
arrives in row one and one in row two, giving $T=(5,2,1,1,1)$.

In general set $F_0=0$ and compute
$$
 F_j=\max\{F_{j-1},w(j,i)-a_j+d_i\}\quad (1\le j\le i),\qquad
 F_j=f\quad (j>i).
$$
Then the total is
$$
           \boxed{T=(r+a+\Delta,\ c),\qquad
                         \Delta_j=F_j-F_{j-1}.}                 \tag{3}
$$
The cost is still $\widetilde O(p+k)$. The only change in
the circuit is a scan of prefix maxima.

To prove (3), run the same induction with current inner
weight $d' + F_{j-1}e_i$ on the remaining rows. At a step
$j\le i$ only $v=i$ can have a positive excess. Pass its
whole size $P_i$ into row $j$ and put $P_v=0$ for $v\ne i$.
The bound $P_i\le f-F_{j-1}$ follows from the first interval
inequality, so the new inner weight is dominant. The update
and all slack inequalities in (2) allow an arbitrary nonnegative
integer $P_i$ bounded by $n_{1i}$ when $j<i$. This bound again
follows from $M_1(i-1)\le a_j-d_{i-1}\le a_j-d_i$.
The corrections retained in earlier rows are their respective
$\Delta_h$ for $v\ge i$. The maximum keeps each correction
and the minimum cancels it in the next carry as before.

It remains to compute the excess without advancing the chain.
Before step $j$ every $M(v)$ with $v<i$ is unchanged from
ordinary interval rectification. At $v=i$ only $M_1(i)$ has
changed, decreasing by $F_{j-1}$. This holds initially, and in
(2) the $C_h(i)$ depend only on $M_{h+1}(i)$ and $H_h(i-1)$,
all unchanged. Thus precisely the first part of the next chain
decreases, by $F_{j-1}+P_i$. The incoming width is consequently
$w(j,i)-F_{j-1}$, giving the asserted prefix maximum. At $j=i$
the single-letter width forces $F_i=f$.

**Where this stops.** Even a horizontal strip supported on two
rows can break the choice of representative. Take $p=2,r=1$,
$c=d=(1)$ and $b=(2,1)$. The two new cells of $b/c$ occupy
different columns, so the right target $(3,1)$ is allowed.
Lowest $b$ followed by highest $d$ gives the word $2121$ of
shape $(2,2)$. The word $2111$ does have the desired shape and
the correct two factor shapes. Its first factor has changed
weight, so the top boundary must be rebuilt as well. Adding
separate versions of (3) ignores this coupling.

This change repairs the [original four-margin example](merge-diagrams.md)
locally. Use $a=d=(1)$, $b=c=(2,1)$ and the zero-based permutation
$$
                   (0,7,4,5,\ 2,3,6,1).
$$
Cut both axes after four letters. The high values in position
order are $7,4,5,6$, with $4,5,6$ grouped as the first letter
and $7$ as the second. These give $2111$. The permutation is
an involution, so the high positions give the same word. The
low and high halves on both axes now all have shape $(3,1)$,
and the total is $(4,2,1,1)$. The [multi-row calculation](merge-strip.md)
generalizes this change for a horizontal third margin and gives
both output copies by a single insertion row.

## 4. Consequence and remaining cost

For a fixed corner quadruple the classical projector selecting
total $T$ tests just the top copy and acts as identity on the
left copy. Its rank is the number of top companions passing
(1) times the left multiplicity. In ordinary coordinates one
must conjugate this test by the top input LR unitary. By the
[six-factor estimate](merge-six.md), the effect obtained by
measuring the total after $XJ$ is within $48e_m$ in operator
norm of this conjugated projector, by the triangle inequality
for two isometries. Here $m=2pr+k$. Computing the classical
test leaves open both that rotation and the output copy map.

The [reference](../../../experiments/merge_third.py) compares the
subsequence calculation with a full integer growth diagram.
The [tests](../../../tests/test_merge_third.py) also independently
enumerate the output LR tableaux and undo RSK to compare every
corner-to-total count. There are 3,817 single-box arrows across
seven size choices, including $d'_p=-1$. Another 1,595 arrows
test (3) for strips of lengths two through four. Of these,
1,074 send the strip to more than one row.
