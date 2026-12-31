# Both output copies for a horizontal third margin

Here is a local proof of the [upper triangle formula](merge-seam.md)
that also identifies the **other** output tableau. The incoming
boundaries are those of (1) there, with
$$
 \begin{array}{cc|c}
 a & b & S=A+\theta\\
 c & d & A\\ \hline
 R=A+\eta & A+(f) & T
 \end{array}
 \qquad A=(r^p),\quad c=D(d).
$$
Let $\Delta=\gamma-a$, where $\gamma/a$ is a horizontal strip
of size $f$ and $\gamma$ has at most $p$ parts. Let $B'$ and $L$
be the companions for $\gamma/d$ and $a/d$ with contents $\theta$
and $\eta$. The top boundary uses $\gamma,B'$ from the first
positive value group onward. The left boundary uses $a,L$,
including at the origin. The southeast entries are
$d_{u+v-1}-d_{u+v}$, with parts extended by zeros.

Take the four external carriers in row-reading order except that
on the right we take the rectangle first, then $f$ entries in row
one. In the [two-diagram copy convention](merge-diagrams.md) the
outgoing recording copy $Q$ is $B'$, with total
$T=(r+\gamma,c)$. The outgoing insertion copy $P$ has the
unmarked label $L$ at the prefix $(r+a,c)$. Its final $f$ entries
lie in the rows of $\gamma/a$ **in decreasing row order**, with
repetitions. In particular this copy records $a$ as well as $L$.

## 1. A strip on each partial insertion tableau

Write $Z(u,v)$ for the actual growth diagram. Let $Y(u,v)$ be
the [unmarked array (4)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal)
with outer partition $a$, inner $d$ and both companions $L$.
In this auxiliary square both nonrectangular margins are $R$.
Use $\widehat Y$ for the analogous array with outer partition
$\gamma$ and both companions $B'$. All additions of $\Delta$ to
shapes are componentwise, with zero padding.

Fix a positive position group $u$. View
$Y(u,0),\ldots,Y(u,u)$ as a skew tableau of high letters
$1,\ldots,u$ over a low tableau of shape $Y(u,0)$. Augment its
last shape to $Y(u,u)+\Delta$, filling the new cells with $u$.
This is legal. For $h\ge2$,
$$
       Y_h(u,u)+\Delta_h\ \le\ Y_{h-1}(u,u-1).
$$
For $h\le 2u$ both sides contain the same summand
$r-d_{2u+1-h}$, including the singleton middle row on the
right. Beyond $2u$ both sides have just the bare parts.
Thus the inequality is $\gamma_h\le a_{h-1}$. The added cells
form a horizontal strip even together with the old letters $u$.

Starting with this augmented tableau, apply in order
$$
              e_{u-1}^{\,f},\ e_{u-2}^{\,f},\ldots,e_1^{\,f}.   \tag{1}
$$
Use the [word crystal convention](merge-crystal.md#4-identifying-the-copies).
In bottom-up, left-to-right reading, cancel pairs $(i+1,i)$.
Each $e_i$ changes the first free $i+1$ to $i$. A power changes
an initial segment of the free $i+1$ letters. Before augmentation
the count of each $v\le u$ is
$$
 (r-d_v)+\sum_{j=1}^u(d_{j+v-1}-d_{j+v})=r-d_{u+v}.
$$
Thus before the step at $i$ the excess of $i+1$ over $i$ is
$f+d_{u+i}-d_{u+i+1}\ge f$. All the powers exist.

We prove simultaneously that

* $Z(u,0),\ldots,Z(u,u)$ is this transformed chain for each $u\ge1$.
* $Z(u,v)=\widehat Y(u,v)$ whenever $v\ge u$ and $v\ge1$.

At $u=0$ the upper assertion is the given boundary. At $(1,1)$
the unmarked north and west shapes agree. The actual north adds
$\Delta$ and the west and northwest stay fixed. Thus the
[growth rule](merge-seam.md#1-boundary-data-and-answer) adds
$\Delta$ at $(1,1)$. This proves the first assertion for $u=1$
since (1) is empty. The result agrees with $\widehat Y(1,1)$,
and subsequent entries of this row agree by the growth rule.

## 2. A single local comparison

For $u\ge2$ write $t=u-1$ and abbreviate
$$
 J=Y(t,t),\quad C=Y(u,t-1),\quad W=Y(u,t),\quad E=Y(u,u).
$$
Write $\mathbf e_h$ for a coordinate vector. For the unmarked
array,
$$
 C-J=s(\mathbf e_u-\mathbf e_t),\qquad
 s=d_t-a_u+\sigma_2[t,u]\ge0,                                \tag{2}
$$
where $\sigma[t,u]$ is the insertion shape of the row word of
$L$ restricted to $t,u$. Indeed only the two middle rows of
$C$ differ. The lower difference is as displayed by the
[interval bounds (6)](merge-diagrams.md#3-two-triangles-meeting-at-a-fixed-diagonal).
The two differences sum to zero since the interval contains
$a_t-d_t+a_u-d_u$ letters.

First augment the old chain at $t$ by $\Delta$ and insert
position group $u$ through value $t$, **before** the crystal
operations. The earlier vertices in this row are unchanged.
In computing the last vertex the north shape $J$ becomes
$J+\Delta$ and west is $C$. The maximum keeps all the
increments except $m=\min(s,\Delta_u)$ in row $u$. The
minimum carries these $m$ to row $u+1$. The new vertex is
$$
                  W+\Delta-m\mathbf e_u+m\mathbf e_{u+1}.       \tag{3}
$$

The very same change results from augmenting $E$ and applying
just $e_t^f$. To see this let
$n_{h,u}=E_h-W_h$ and $n_{h,t}=W_h-C_h$ count the two letters
before augmentation. For $h\ge2$ the explicit unmarked formula
gives
$$
              E_h-W_h=W_{h-1}-J_{h-1}.
$$
Indeed in each row the two differences have the same contribution
from the shifted $d$ terms, with the same cutoff at $h=2u$.
It follows that
$$
 n_{h,u}-n_{h-1,t}=C_{h-1}-J_{h-1}
                   =s\big([h=u+1]-[h=u]\big).
$$
Adding $\Delta_h$ more letters $u$ increases each difference by
$\Delta_h$. In bottom-up reading each row's $t$ letters cancel
the latest available $u$ letters from lower rows. Row $u+1$
therefore has $s$ extra survivors before accounting for the
deficit at $u$. If $\Delta_u<s$, the remaining deficit cancels
$s-\Delta_u$ survivors from row $u+1$. All other differences
are nonnegative. The first row has an additional
$d_{2u-1}-d_{2u}$ old letters $u$, which come last. Thus the
first $f$ free letters occur in precisely the row counts
$\Delta-m\mathbf e_u+m\mathbf e_{u+1}$. Applying $e_t^f$
gives (3) and leaves all vertices through $t-1$ unchanged.

## 3. Commuting the earlier steps and closing the diagonal

For $i=t-1,\ldots,1$ the remaining operations commute through
insertion of group $u$ in the following sense. On the old
augmented chain at $t$, just before the step at $i$, at least
$f+d_{t+i}-d_{t+i+1}$ letters $i+1$ are free. The appended
group contains exactly $d_{t+i}-d_{t+i+1}$ letters $i$.
They can cancel only a terminal segment of the old free letters.
The first $f$ selected letters still belong to the old word.
By [crystal compatibility with insertion](merge-crystal.md#4-identifying-the-copies)
the result is the same as first operating on the old tableau,
then inserting the group unchanged. For this comparison one
may use the row word of the old tableau and the increasing word
of the appended group through letter $t$. Low letters do not
affect the signatures. The old low tableau and appended low
word may be taken from the unmarked representative since its
left chain is unchanged.

Now use the induction hypothesis at $t$. The resulting vertices
through $t$ are precisely $Z(u,0),\ldots,Z(u,t)$. The last
vertex stays (3) since none of these later operations change
the shape through $t$.

At $(u,u)$ the actual northwest, north and west are respectively
$$
  J+\Delta,\qquad W+\Delta,\qquad
  W+\Delta-m\mathbf e_u+m\mathbf e_{u+1}.
$$
Here $Y(t,u)=W$ and $\widehat Y(t,u)=W+\Delta$ by the
singleton interval formula. The maximum's extra $m$ in row
$u+1$ is canceled by the minimum's loss of $m$ in row $u$
in the next carry. The result is $E+\Delta=\widehat Y(u,u)$.
This finishes the transformed chain and propagates agreement
with $\widehat Y$ along the rest of the row. Induction proves
both assertions.

## 4. Reading the two copies

The edge $v=p$ agrees with the unmarked problem for
$\gamma,d,B'$, so its recording copy is $B'$. The edge $u=p$
is the augmented chain for $a,d,L$ followed by (1).
Before (1) the old letters $p$ all lie in columns at most
$r+a_p$. Indeed $Y_h(p,p-1)=Y_h(p,p)$ for $h<p$.
All added letters $p$ lie strictly farther right, in rows
$1,\ldots,p$. Standardizing equal letters from left to right
therefore preserves the entire original insertion path and
appends the rows of $\gamma/a$ from bottom to top.

The old high skew tableau rectifies to the rectangle. After
augmentation its rectification has shape $A+(f)$. There are
$r+f$ copies of the letter $p$, and deleting the $f$ new
letters leaves the old word. The sum of the first two row
lengths increases by at most $f$ by Greene's theorem. Thus the
first length is $r+f$, all others are at most $r$, and the
alphabet has only $p$ letters. The case $p=1$ is immediate.
The weight forces the lowest tableau of this shape, with
standardization the rectangle followed by $f$ first-row boxes.

Finally (1) preserves the copy. In detail, hold the external
recording of the **whole word** fixed and realize the augmented
insertion tableau by inverse RSK. The operators on the high
alphabet preserve this recording and also the recording of the
high subword, by word crystal compatibility. Low letters and
the low/high mask stay fixed. In the [binary map](merge-six.md#1-exact-binary-maps)
the changed high insertion tableau is a child carrier, so its
change preserves the restriction copy on the whole insertion
index. Equivalently one can label the copy by undoing (1) to
the prescribed child carrier. This proves the asserted decoding
of $P$ including the order of the last $f$ rows.

The [small independent reference](../../../experiments/merge_strip_reference.py)
assembles the four masks and corner permutations from ordinary LR
tableaux and decodes both output copies. The large growth diagram
and the crystal steps in this proof are unnecessary in a circuit
using the stated labels.
