# A cost of exposing vertical subsets during restricted preparation

Consider [the restricted inverse grid, equation (4)](collective-reset.md#5-a-sufficient-block-preparation).
One input chain is highest and the other has a highest prefix followed
by $b$ arbitrary vertical steps. Even on those inputs, a circuit
that exposes each updated vertical subset separately at every layer
can spend $\Omega(K^2 b)$ gates. The example has fixed exterior
diagrams, fixed positive margins and equal tail lengths.

## 1. Scope of the lower bound

Use any fixed reverse order of the mixed grid respecting dependencies.
Group its cells into consecutive batches. They need not be matchings.
Suppose the following hold.

* At batch boundaries each tail V step has its own register on fixed
  wires. It encodes the current subset of diagram rows selected by
  that step, in the computational basis. The code is injective at each
  length. It may depend on the cut, step, length and fixed problem
  parameters. Two equal subsets at the same step and cut have the
  same code regardless of the other labels. Other data can use
  separate wires. Any physical moves between registers are charged.
* Each batch approximates its ideal transformation on **the actual
  ideal prefixes of the promised preparations**, with vector error
  at most a sufficiently small absolute constant. There is no
  accuracy requirement on other legal inputs to the batch.
* Gates have bounded arity. A batch updates any given V register
  at most $w$ times, where an update means crossing one H step.

For $3\le b=o(K)$ and $1\le w\le c_0 K$ with a sufficiently small
constant $c_0$, some fixed instances require
$$
                     \Omega(K^2 b/w)
$$
gates. In particular, using a subpolynomial $w$ cannot give the
desired fixed power saving. The argument counts qubits touched
inside a batch. It allows arbitrary synthesis and interference within
the batch. It leaves open larger batches, codes that depend on other
live labels, and circuits that only implement the final isometry.

## 2. A family of promised inputs

Let $h$ be a multiple of four of order $K$, for example
$h=4\lfloor K/48\rfloor$. Put $q=6h$, $a=q-1$ and $s=b$, so
$a+s\le K$ and $s\le 6h$ for sufficiently large $K$. Set
$$
  \mu=(q-1,q-2,\ldots,1),\qquad
  \lambda_r=q+1-r+(s-3)[r\le 2h]\quad(1\le r\le q).
$$
Use the V prefix $h_V(\mu)$ of length $a$ and the H chain
$h_H(\lambda)$. Every V step in the tail has length $2h$.

Fix one tail index $3\le i\le s$ and a column $4h\le j\le 5h$.
Use $[d]=\{1,\ldots,d\}$. Choose $F$ by taking one row from each
pair $\{2t-1,2t\}$, $1\le t\le h$. Vary the choice for
$h/4<t\le 3h/4$ and fix the other choices. These inputs form a
cube of dimension $h/2$. Define the tail by

* step $i$ selects $F\cup\{j-h+1,\ldots,j\}$,
* steps 1 and 2 split the complement in $[q]$ into two groups of
  size $2h$, in increasing order,
* every remaining step selects $[2h]$.

Together the three distinguished steps add one box to each row.
At any partial stage they have added zero or one box per row.
The unit gaps of $\mu$ padded to $q$ rows allow all these additions
and the other steps only increase the gap after $2h$. Thus each
chain is legal with the same $\mu,\lambda$.

The strict predecessors of cell $(i,j)$ in the reverse grid order
have row at least $i$ and column at least $j$. In each such cell
the V selection lies strictly above its H column index. Indeed the
later V steps select only $[2h]$, and step $i$ has maximum $j$.
Undoing one of those crossings leaves the selection unchanged and
gives no hit. Every selected position is forced in the
[mixed minor](../hexagon/minors.tex), since the H strip adds only
in its own row. The restored H strip still adds only in that row.
Induction in the predecessor rectangle gives the stated deterministic
V selection all the way up to $(i,j)$.

Incomparable cells may intervene in the actual order. They do not
alter the incident steps or their two fixed neighboring shapes.
Equivalently, incomparable crossings commute on the signed frontier,
as in the [stripe argument](stripe-barrier.md#3-almost-all-crossings-are-good-on-average).
Consequently the V register of step $i$ is in its prescribed basis
state before any batch ending that step at column $j$.

## 3. A linear number of outcomes with probability of order at least $1/h$

At $(i,j)$ write $R$ for the southwest and $S$ for the northeast
shape. The southwest shape has length $j-1$ with
$$
 R_r=q+1-r+(i-3)[r\le2h]\quad(r<j).
$$
Write $D=F\cup\{j-h+1,\ldots,j-1\}$. Then
$S_r=R_r-[r\in D]$ for $r<j$ and $S_j=\lambda_j-1$.
In decreasing order the content coordinates are
$$
 y_r=R_r-r,\qquad x_r=y_r+1-[r\in D]\ (r<j),\qquad
 x_j=\lambda_j-j.
$$
The extra bottom zero coordinates cancel. The rows $D$ are forced
and the strict gaps of $R$ exclude other ties in this list.
The only selected free output of the forward cell is $x_j$.
Thus the inverse, besides the star, can select **each**
$l\in U=[j-1]\setminus D$. It then leaves V subset $D\cup\{l\}$.
The signs from the forced rows disappear upon squaring.

Write $d_t=y_t-x_j$. By the [Cauchy residues](../hexagon/grid.tex)
the probability of this event is
$$
 p_l=\frac{1}{d_l}
        \prod_{t\in U}\frac{d_t}{d_t+1}
        \prod_{t\in U\setminus\{l\}}\left(1-\frac{1}{y_l-y_t}\right).
                                                        \tag{1}
$$
Indeed the squared residue at $x_j$ gives the first product and
the squared column normalization at $y_l$ gives $d_l$ times the
second. For all $t\in U$ we have $2h\le d_t\le16h$ and
$|U|\le4h$. The first product is at least $e^{-2}$.

Let $l$ be the unselected member of a variable pair. Exactly one
member of every other pair is also in $U$. For each
$1\le k\le h/4$ group the members from the two pairs $k$ places
to the left and right. Their absolute content distances from $y_l$
lie in $[4k-2,4k+2]$. Their two factors in the second product have
product at least
$$
 (1+1/(4k+2))(1-1/(4k-2))=1-\frac5{16k^2-4}.
$$
These paired products together are at least $e^{-2}$ by
$\log(1-z)\ge-2z$ for $0\le z\le1/2$ and
$\sum_{k\ge1} k^{-2}\le2$. Remaining factors to the left exceed
one and those to the right have distance at least $h$. Their product
is at least $e^{-8}$. We obtain
$$
                   p_l\ge c/h,\qquad c=e^{-12}/16 .       \tag{2}
$$

## 4. Why encoding the subset differently still costs gates

Consider a batch whose last crossing on step $i$ is $(i,j)$.
All later cells of this batch leave the V subset of that step
unchanged. In particular (2) applies at batch output. Two inputs
$F,F'$ differing on one variable pair share an output subset.
Select the missing member of the pair in each case. Both results
contain the entire pair and agree everywhere else.

Color each cube vertex by its input bits on the wires of that V
register **untouched** by the batch circuit. For an input of color
$z$ the circuit outputs those bits as $z$ with certainty. At vector
error $\epsilon$ the ideal output therefore has squared mass at
most $\epsilon^2$ on other values. For any vertex its shared
subsets for the different neighbors are distinct. By (2), at most
$\epsilon^2 h/c$ incident edges have a shared output that disagrees
with that vertex's color on the untouched wires.

Every bichromatic edge has at least one such disagreement, since
the shared subset has the same output code at its two ends. The
average degree in monochromatic edges is at least
$h/2-2\epsilon^2 h/c$, hence at least $3h/8$ for
$\epsilon^2\le c/16$.

If the circuit touches $t$ wires of this register, injectivity of
the input code bounds each color class by $2^t$. A subset of $m$
cube vertices spans at most $m\log_2(m)/2$ edges. To see this, split
on a coordinate into sizes $pm,(1-p)m$ and use induction on the two
halves. At most $m\min(p,1-p)$ edges join them, bounded by half
the binary entropy times $m$ by concavity. Thus the average
monochromatic degree is at most $t$, proving $t\ge3h/8$.

Sum over all qualifying last crossings. In each batch their V
registers are disjoint, and each gate touches only constantly many
wires. Every tail row $i\ge3$ crosses the $h+1$ columns of interest
consecutively in its own order. With at most $w$ visits to that row
per batch, at least $\lfloor(h+1)/w\rfloor$ batches end its visits
in the interval. This gives the claimed bound. Although the
witnesses depend on the batch and row, the circuit and its touched
wires are fixed for the entire promised set.

The [finite checks](../../../tests/test_seed_obstruction.py) construct
the actual paths, verify deterministic predecessors on small instances,
compare (1) with the inverse exterior matrices and check the common
outputs across neighboring inputs.
