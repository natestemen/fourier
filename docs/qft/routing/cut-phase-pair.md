# Two scalar phases per crossing, with all angles computed together

The [sorting reset](tableau-reset.md) can dispense with its
selector walk. After the [commuting content readout](content-pulses.md#2-a-single-commuting-readout),
keep the tableau as a control. The **only** nonclassical
operations still needed on the physical word, apart from known
position permutations, are an ordered sequence of
$O(N\log^2(2N))$ phases of the form
$$
  E(Y,w,z)=I+(z-1)\mathbf1[C_Y=w],
  \qquad C_Y=\sum_{i<j,\ i,j\in Y}D((ij)),\quad |z|=1.          \tag{1}
$$
Every crossing uses two of these, with **the same angle**.
The entire sequence, including its angles, can be specified in
$\widetilde O(N)$ ordinary gates. No correction needs an intermediate
tableau readout or reflection walk. This is a statement about the
form of the unitary.
A fast gate implementation of the ordered phases remains open.

## 1. A rotation with a known scalar

For one crossing let $X$ be the positions before the two chunks
$A,B$ in the current virtual order. Work throughout on the
original word wires. The planned order fixes the shape on $X$
and its total content $c(X)$. With
$$
 \begin{split}
      P&=\mathbf1[C_{X\cup A}=c(X)+c(A)],\\
      Q&=\mathbf1[C_{X\cup B}=c(X)+c(B)],
 \end{split}                                                     \tag{2}
$$
these are exactly the source and pulled-back target tests of the
[block overlap argument](tableau-reset.md#5-postponing-the-physical-permutations)
on the current sector. Indeed $C_X$ acts there by the known
scalar and commutes with both tests. This is still true when a
parallel operation changes an internal order earlier than $X$'s
end, since it preserves the endpoint shape. On a general word
outside the sector the test of a single central sum can have
extra solutions. The construction does not use it there.

For any source vector $u$, denote by $v$ the desired destination
pulled back before the physical permutation. Then
$Pu=u$, $Qv=v$, $Qu=av$ and $Pv=au$, with real positive $a$
and
$$
          p=a^2=\prod_{x\in A,y\in B}
           \left(1-(c(x)-c(y))^{-2}\right)\in[3/4,1].
$$
Choose $z$ on the upper semicircle by $\operatorname{Re}z=1-1/(2p)$.
Write $E_P=I+(z-1)P$ and similarly for $Q$. Then
$$
  E_P E_Q u
    =\big(z+p(z-1)^2\big)u+a(z-1)v
    =a(z-1)v .                                                    \tag{3}
$$
The scalar in the last line has modulus one. Thus first phase
the **new** cut, then the **old** cut, and multiply the control
by $\overline{a(z-1)}$. This fixes the relative phase across all
orders and shapes. Simply dropping the last scalar can spoil
the Young intertwiner. The formula acts identically on all
multiplicity spaces and does not need an energy test of the
common prefix on its own. It also works with one-dimensional
internal orders and with arbitrary superpositions of orders.

For all rectangles at one pair of merge depths use one common
physical order on entry. The sets in (2) are unions of at most
two intervals, given by the two prefix lengths of the growing
rectangle. Their target integers come from two tables of prefix
sums. After the ordered list apply the known total permutation
at that depth pair. In the [simultaneous exchange model](content-pulses.md)
one can keep the differences $K$ instead of (2) to ensure
disjoint pair supports and use the short-time equality filter
twice. The factor for the majority sign walk disappears.

## 2. Near-linear arithmetic for all the angles

A direct product for each crossing would evaluate a factor
for every inversion of the tableau. There can be quadratically
many. Even scanning every chunk again at each meeting would
charge too much.

Use the positive distances $u$ and $v$ from the
[corner of the exchange](tableau-reset.md#cutting-one-exchange-into-chunks)
on the two lists. Every cross gap is $u+v$. Within each
chunk group distances by dyadic bin $U\le u<2U$. For each
nonempty bin store exactly the integer moments
$$
                 A_{U,j}=\sum_u (2U-1-u)^j,\quad 0\le j\le L,
$$
using the count at degree zero. Define $B_{V,j}$ on the other
axis in the same way. These short tables are **shared** across
all opposite chunks.

For one pair of bins put $h=2(U+V)-2$, $r=2U-1-u$, $s=2V-1-v$.
Thus $u+v=h-r-s$ and $(r+s)/(h-1)<1/2$. In the sum for
$-\log p$, the contribution of this bin pair is, to order $L$,
$$
\begin{split}
 &-A_{U,0}B_{V,0}\log(1-h^{-2})\\
 &+\sum_{j=1}^L
    \frac{(h-1)^{-j}+(h+1)^{-j}-2h^{-j}}{j}
     \sum_{k=0}^j\binom jk A_{U,k}B_{V,j-k}.                    \tag{4}
\end{split}
$$
Expand $2\log(u+v)-\log(u+v-1)-\log(u+v+1)$ about $h$ to
obtain this expression. The omitted absolute error per cell
pair is at most $4\cdot2^{-L}$. The inner sum exactly accumulates
$(r+s)^j$. One can combine the three reciprocal powers with an
integer common denominator before rounding. The coefficients
are nonnegative by convexity, including for adjacent bins and
the endpoint $h=2$.

At each depth pair assign a record to each chunk and a task
to each crossing. Construct the moments by segmented sums over
the cells. Copy tables to tasks by sorted joins, using unchanged
basis data as controls. The [chunk count](tableau-reset.md#accounting-for-controls)
bounds the total number of tasks and records by $O(N)$ at those
depths. Each table has $O(L\log(2N))$ entries, with
$O((L+1)\log(2N))$ bits each. Each task evaluates only
$O(\log^2(2N))$ bin pairs. All powers, binomials, products
and denominators in a term fit $O((L+1)\log(2N))$ bits.

For a desired gate error $\eta$, choose $L=O(\log(N/\eta))$
so $4N^2 2^{-L}\le\eta/100$. The constant term can use the
logarithm series in $h^{-2}\le1/4$ to the same precision.
Round each final rational term with a polynomial share of the
tolerance. Exponentiating the negative sum and clipping to
$[3/4,1]$ gives a probability with error $O(\eta)$. The phase
parameters in (3) are Lipschitz there, since the cosine lies
between $1/3$ and $1/2$. Reversible elementary arithmetic,
conditional phases, inverse computation of the angles and
undoing the sorted joins thus require $\widetilde O(N)$ gates
and scratch over the entire sort at polynomially divided error.
A hybrid on the ideal word sectors absorbs the small phase
errors. No power of the alphabet size appears in this part.

[Dense tests](../../../tests/test_cut_phase_pair.py) and the
[reference implementation](../../../experiments/cut_phase_pair.py)
compare the shared moments with direct overlap products, verify
the positive phase including the scalar, and use only the
central projections (2) on the physical register between
initial readout and the final permutation. They include
repeated negative letters, complex multiplicity gauges and
the full two-index matrix on $S_5$. The reference diagonalizes
the scalar tests numerically. It does not imply a fast circuit
for (1).
