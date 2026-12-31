# Sampling exchanges with a square in every packet

Use the [five-position packets](frame-packets.md) with four auxiliary
slots of type $(2,2)$ and one free slot. Fix the right index $D$ of
each square. All left indices and allocations of distinct values are
free. Put $m=a+b\ge2$, $a=\lfloor m/2\rfloor$, and take the first
$a$ packets as the left child. Use the [prefix exchanges](frame-tree.md#1-the-target-on-two-lists)
$X_j$ and membership projectors $P_j$, with values $0,\ldots,5m-1$.

There are two useful consequences of keeping the local square.

* The full cross-swap sum has norm **exactly $13ab$** on the promised
  space. A sharper formula holds at every prefix. The resulting
  constant gap for $X_j/(25ab)$ survives empirical sampling, even if
  almost all draws repeat the same two packets.
* Subject to the [shared partition simulation](../reductions/shared-partition.md),
  one can apply **all** the following pulses in increasing $j$ in
  $\widetilde O(m)$ bounded-arity gates. Each step first applies
  $\exp(i\theta_j P_j)$, then applies
  $$
                       \exp\big(i f_j(X_j/(25ab))\big).
  $$
  For example $f_j$ can be $\log(1-x)$, $(1-x)^{-1}$ or $\arcsin x$.
  Section 3 states the uniformity and scale conditions. There is one
  pulse per prefix, and the operators may fail to commute.

Section 4 gives a separate reservoir lift allowing a square to gain
and lose values. Two blanks in a square leave one local state.
Forgetting its internal state at the *first* blank would give a
different transfer. None of these results implements the complete
scattering gate. Its coefficient of $X_j$ is unnormalized.

## 1. Local coordinates and a sharp prefix norm

Store a sorted four-element set and a two-dimensional left carrier
for each square. Its decoding is the isometry taking $p$ to
$F_4^\dagger|(2,2),p,D\rangle$ on the sorted alphabet. The free
slot holds its own value. Decoding or encoding a packet uses a
constant-size Young matrix and comparisons of $O(\log m)$-bit
names. In particular no change of basis on a whole child is needed.

Call a value low if it is at most $j$. Let $r,s$ count the low
values in the left and right children, so $r+s=j+1$. These counts
are preserved by $X_j$. Write
$$
        u_a(r)=(\min(r,3a),\,\max(0,r-3a)).
$$
On the full promised space with these counts, the largest and
smallest eigenvalues of $X_j$ are
$$
                   \boxed{\ \pm u_a(r)\cdot u_b(s)\ }.             \tag{1}
$$
Here the two endpoints can use different allocations and carriers.

**Cutting a single square.** Fix the number $l$ of low letters in
a guard. Under separate relabelings of its low and high alphabets
the left carrier restricts as follows.

| $l$ | Low and high types |
|---|---|
| 0 | $\varnothing\otimes(2,2)$ |
| 1 | $(1)\otimes(2,1)$ |
| 2 | $(2)\otimes(2)$ and $(1,1)\otimes(1,1)$ |
| 3 | $(2,1)\otimes(1)$ |
| 4 | $(2,2)\otimes\varnothing$ |

The two middle lines at $l=2$ follow directly in the tableau basis.
The adjacent transpositions on the first two and last two letters
act by the same sign, positive on the row reading and negative on
the column reading. The other entries follow by branching. This
uses a fixed **right** index throughout, so fixing $D$ does not
select a particular summand in the middle case.

**Combining packets.** Fix all high sets in the packets, the low
counts per guard and singleton, and the summands just described.
Low labels are assigned in all possible ways. In each child this
gives the induced representation on the low labels from those
local types. Indeed the group acts transitively on assignments of
the low sets, and the stabilizer acts on their fibers by the
displayed restrictions. The high factors are spectators. The same
argument induces the two children to $S_{r+s}$.

For a diagram $\lambda$ let $c(\lambda)$ be total content. In
the channels of child types $\alpha,\beta$ and total type $\lambda$
the eigenvalue is
$$
             c(\lambda)-c(\alpha)-c(\beta).
$$
In fact the transposition sum on all low values exchanges every
pair, and subtraction of the two sums on the current child
alphabets leaves precisely the cross swaps. The within-child
sums act fiberwise in the last induction.

By the Littlewood–Richardson rule $\lambda$ is dominated by the
rowwise sum $\alpha+\beta$, which occurs with multiplicity one.
Moving a box to an earlier row increases total content, so the
upper endpoint for these children is
$c(\alpha+\beta)-c(\alpha)-c(\beta)=\sum_i\alpha_i\beta_i$.
Each guard contributes at most two to the first row and each
singleton at most one. Thus $\alpha$ is dominated by $u_a(r)$,
and likewise for $\beta$. Twice using summation by parts against
a decreasing sequence bounds the dot product by (1).

To attain it for $r\le3a$, distribute the low values with capacity
two in each square and one in each singleton. Choose row types
and take the rowwise sum. For $r>3a$, fill those capacities first,
then distribute the excess into the second rows of the squares,
using $(2,1)$ and $(2,2)$ as needed. Rowwise addition now gives
exactly $u_a(r)$. Make the corresponding choices on the other
side and add again. Transposing all the low types is allowed by
the table, changing the high type too when $l=2$. The transposed
couplings occur by the sign twist, and total content changes sign.
This proves (1). At $r=5a,s=5b$ the answer is $9ab+4ab$.

## 2. Compressing a whole sample

Write $X_{ik,j}$ for the part of $X_j$ between packets $i$ and $k$
in opposite children. It commutes with the slot permutations of
each guard. Its compression to the two records above is Hermitian
with norm at most $13$ by (1) with one packet per side. The bound
holds for any active alphabet on the pair, by increasing
standardization. Define the local operation to be zero for malformed
records or repeated values in the pair. It preserves the pair's set
of names and hence has a Hermitian extension of the same norm.

Here is the local averaging rule for expressions involving individual
slots. Write $V_e$ for decoding a set $e$ of records and $R_\pi$ for
the right action of $\pi\in S_4^e$. A symmetrized physical term $B$
on those records has compressed block
$$
 V_e^\dagger\left(\frac1{24^{|e|}}
             \sum_\pi R_\pi^\dagger B R_\pi\right)V_e .         \tag{2}
$$
Prepare independent uniform elements of $S_4$ on the records,
apply the controlled conjugation and undo the preparation. There
is no exponential factor in the block scale. For an invariant
physical expression the twirl may be inserted by linearity. When
averaging the terms of a product, conjugate the **whole product**
by the same choices. The right action itself can move the fixed
index $D$. In particular $V_e^\dagger B V_e$ for a noninvariant
$B$ need not equal (2).

For a term involving just one specified slot of a guard and no
other dependence on its slots, its direct compression *does* equal
the compression of its four-slot average. To see this, on the full
$(2,2)$ isotypic block it commutes with the $S_3$ fixing that slot.
The restricted right carrier is irreducible, so the block is scalar
on the right carrier and already invariant there. This argument also
applies independently at two distinct guards. It does not authorize
compressing in the middle of a repeated contact. For example let
$B$ swap one guard slot with its singleton. Then $B^2=I$ but
$(V^\dagger B V)^2=I/4$. The four-slot sum is the last
Jucys–Murphy element, with possible added contents $2,-2$.

Let $z$ be any probability law on the $m$ records and let $A,B$
now denote the sets of left and right packets. Use the compressed
pair operators to define
$$
     Y_j(z)=\frac{m^2}{25ab}
          \sum_{i\in A,\ k\in B} z_i z_k X_{ik,j}.
$$
Uniform weights give $Y_j=X_j/(25ab)$ in the code. On every law
and the entire record space,
$$
     \|Y_j(z)\|\le\frac{13m^2}{25ab}z(A)z(B)
                  \le\frac{117}{200}<\frac35 ,                 \tag{3}
$$
using $m^2/(ab)\le9/2$ at a balanced cut. It matters here that a
sample selects packets, with all their slots together.

On an empirical list of polylogarithmic size this operator has a
block at scale $3/5$. Condition on one draw in each half, select
the ordered pair and use the block $X_{ik,j}/13$. Attenuate by
the known ratio of the first bound in (3) to $3/5$, taking the
zero block when a half is absent. For the pair block, sort its ten
names and keep the sorted list and number of low names. There are
only eleven possible standardized Hermitian matrices, each of
constant dimension. Use a fixed unitary dilation of each scaled
matrix, then restore the alphabet. Thus this argument has a large
absolute constant, but takes polynomial cost in the logarithms
and precision bits. The bound on the scale uses the actual pair
matrix. Selecting one of the 25 elementary swaps separately
would give a weaker bound.

## 3. An ordered circuit for normalized exchanges

Take $L=2+\lceil\log_2((5m+2)/\epsilon)\rceil$. Suppose each
$f_j(x)=\sum_{h\ge0}c_{j,h}x^h$ is real on the real axis with
$|c_{j,h}|\le C L^C(3/2)^h$ for a fixed $C$. The angles modulo
$2\pi$ and coefficients through polynomial order must be computable
from their indices to polynomial bit precision in $\operatorname{poly}(L)$
gates. Arbitrary tables with expensive index access are excluded.

By (3), truncating at $O_C(L)$ terms suffices for error
$\epsilon/(100m)$ uniformly on all laws. The sum of absolute
coefficient weights times the corresponding block scales is at
most $C L^C\sum_h(9/10)^h$. Products reuse the same empirical
list and record registers. The truncated expression has degree
$O_C(L)$ in $z$. These are the hypotheses of the
[empirical interpolation rule](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages).

To handle the kicks let $D_j=\exp(i\theta_j P_j)$ and
$W_j=D_j\cdots D_1$. The ordered circuit is
$$
     W_{5m-1}\prod_{j=5m-1,\ldots,1}
            \exp\big(iW_j^\dagger f_j(Y_j)W_j\big),
$$
where the rightmost factor acts first. Each $W_j$ factors over
records. A right packet contributes the phase for each value in
$[1,j]$ on that packet. In the compressed basis this only reads
the set and the singleton. Thus conjugating a sample uses only its
records, even when the angles vary with the value. Apply the last
$W_{5m-1}$ by a single scan.

For clarity, split $[0,1]$ into $J=5m-1$ equal intervals and use
the local time $u=Jt-(j-1)$ in interval $j$. The skew generator
there is
$$
       iJ\,6u(1-u)\, W_j^\dagger f_j(Y_j)W_j .
$$
The integral of the scalar envelope is one on each interval.
The vanishing endpoints make the schedule continuous and the
Lipschitz constant is at most $O(J^2\operatorname{poly}(L))$.
Time and interval arithmetic take polynomial bit cost. The
extensive prefactor $J/m$ after extracting $m$ is bounded by five.
Apply the [shared partition construction](../reductions/shared-partition.md)
**once** to this time-dependent generator using the interpolation
rule above. The truncation error summed over all intervals is at
most $\epsilon/20$. The remaining precision budget covers the
simulation, the local matrix implementations and the two global
coordinate conversions. This gives the stated clean gate cost,
conditional on that simulation result.

## 4. Deletion into a symmetric reservoir

Allow a partial injection on the $5m$ source slots with distinct
target names and identical blanks. Project each guard to the same
matrix unit for $D$ under permutations of its slots. For $l$ blanks
in one guard its remaining distinct-name carrier is the invariant
space of the $l$ blank permutations in the table of §1, taking the
blanks as the high symbols. For $l=0,1,2$ it is respectively
$(2,2),(2,1),(2)$, of dimensions $2,2,1$. More blanks give zero.
Equivalently, distinguish the blanks temporarily, average over
their permutations, and erase their order with normalized orbit
vectors. The conversion is local and constant-dimensional.

On a guard containing $u$ write
$D^u=\sum_{v=1}^4|\bot\rangle\langle u|_v$ for deletion of that
name. This operator commutes with all guard-slot permutations.
With no blanks it is a relabeling, of singular values $1,1$.
With a single blank it satisfies
$$
            (D^u)^\dagger D^u=I+L_{(u,\bot)} .
$$
Indeed either blank can receive $u$ on reinsertion. The
transposition of values has eigenvalues $1,-1$ on $(2,2)$,
so the singular values including the kernel are $\sqrt2,0$.
With two blanks the projected deletion vanishes. Thus one can
retain the local carrier throughout, with a genuine rank loss
at the second deletion.

Here is a clean evolution in these coordinates. Let $E$ be the
sum of all one-slot deletions divided by $\sqrt m$, including
the singleton slots. Each occupied slot may be deleted, and the
reverse inserts an unused target. Use the
[symmetric injection lift](merge-reservoir.md#1-physical-slots)
$V$ with **four reserve slots per packet**. Missing target names
are stored in the uniform superposition of all injections into
these $4m$ slots, with blanks elsewhere. A packet can have at
most three source blanks, so there are always at least $m$ unused
reserve slots. The usual reversible subset and permutation
preparations and sorting implement this lift in $\widetilde O(m)$.

Let $N_i$ be the source blank count of packet $i$ and let $T_{ik}$
be the sum of the 20 partial transfers from its source slots into
blank reserve slots of packet $k$. The sum includes the four slots
of the guard symmetrically and hence reduces its code. A local
implementation can decode the one guard, transfer, then encode.
The case $i=k$ uses the same record. Put
$$
        G(z)=\left(\sum_{i,k}z_i z_k T_{ik}\right)
                  \left(4-\sum_i z_i N_i\right)^{-1/2}.
$$
On malformed records set the local counts to zero and restrict
transfers to valid local inputs and outputs. The last factor on
the right has argument in $[1,4]$ for **every** law. The transfer
norm is at most 20. On the uniform law $\mathbf u$,
$$
       G(\mathbf u)V=VE/m,\qquad
       G(\mathbf u)^\dagger V=VE^\dagger/m .
$$
Indeed with $h$ missing names the transfer of a specified name
gains $\sqrt{(4m)_{h+1}/(4m)_h}=\sqrt{4m-h}$ in the normalized
injection basis. The input factor $(4-h/m)^{-1/2}$ turns this
into $\sqrt m$ before division by $m^2$. Both directions preserve
the symmetric reserve and one occurrence of each target. This
derivation holds before projection on the guards for the relevant
ranks, so the local singular values above are already included.

The scalar inverse square root has a uniformly convergent binomial
series in $\sum z_i N_i/4$ of ratio at most $3/4$. The same
sample rule therefore implements $\exp(t(E-E^\dagger))$ for
polylogarithmic $|t|$ in $\widetilde O(m)$ gates, with a single
lift and its inverse. This supplies an elementary square-preserving
transfer. It gives no identification of the required scattering
operator with such a transfer.

## 5. Scope and checks

The [finite tests](../../../tests/test_merge_square_sample.py)
check square deletion and its lift, a repeated contact, the sharp
spectral endpoints by small Littlewood–Richardson products, and
the ordering of diagonal kicks. The clean cost estimates use the
analytic arguments above.

For the full exchange, (1) gives norm $13ab=\Theta(m^2)$. The
actual [scattering equation](frame-tree.md#1-the-target-on-two-lists)
couples it with strength $g$ in logarithmic time and has distinct
high and low reference evolutions. The normalized pulses of §3 do
not bound the cost of that product. On prefixes consisting of at
most three low values per packet on average in each child,
(1) can even give the unguarded norm $rs$. A synthesis of the
promised merge still needs a way to handle these scales together.

## 6. A single final pulse fails at any angle

There is a stronger limitation on the proposed pulse train. Set
$a=b$, put $l=5a$ and let $P$ test if the largest value is in the
second child. Consider a trial with any operations preserving $P$
followed by any single final function of the full cross-swap sum
$X=X_{2l-1}$. The operations before that function can include
all the shorter prefixes, in any order, and all the diagonal kicks
from §3. There is an input in the packet promise for which the
trial has overlap at most $1/\sqrt 2$ with the ideal large-coupling
endpoint. This remains true if the preceding operations temporarily
leave the packet space while conserving $P$.

Take the same child shape $\alpha=(3a,2a)$ in both halves. This
type occurs in the fixed right copies by the rowwise-sum argument
of §1. Put the smallest $l$ values on the first half and the rest
on the second. Choose any ordinary Young insertion basis vector
in each half and compatible right vectors, so $P=1$. By the
[two-list identity (6)](merge-six.md#1-exact-binary-maps) and
the binary crystal rule, the ideal output has total type
$T=\alpha+\alpha$. Indeed the two classical words concatenate
on consecutive increasing alphabets and their insertion shapes
add row by row. The diagonal phases preserve these types.

Let $\Pi$ project onto this total and these two child types in
the whole physical permutation register. Then
$$
                         \Pi P\Pi=\tfrac12\Pi .
$$
The compressed operator commutes with both within-child right
actions. The copy of $\alpha\otimes\alpha$ in $T$ is unique,
so the compression acts only on the left carrier. Exchanging the
position halves preserves $\Pi$ and acts only on the right,
yet it sends $P$ to $I-P$. This proves the equality. In particular
$\|\Pi P\|=1/\sqrt2$. The final pulse commutes with $\Pi$ since
$X$ is the total transposition sum minus the two child sums.
Hence the claimed bound holds even without an angle restriction.
For finite coupling subtract the crystal error from the resulting
vector error lower bound $\sqrt{2-\sqrt2}$. That error is at most
$4e_{2l}$ by the binary comparison of $U_q$ with $U^*$ in the
[six-factor proof](merge-six.md#3-making-all-the-deformed-labels-classical-at-once).

Even with several full pulses interleaved among arbitrary operations
conserving $P$, there is a cost in normalized evolution time. The
off-diagonal block of $X$ across $P$ has at most $l$ ones per row
and column. Only swaps touching the largest value contribute.
Hence $\|[P,X/l^2]\|\le1/l$. For
$f(x)=\sum_r c_r x^r$ on the packet sector, put
$B(f)=\sum_{r\ge1}r|c_r|(13/25)^{r-1}$. The power rule and
Duhamel give $\|[P,\exp(i f(X/l^2))]\|\le B(f)/l$ on that
sector. For this estimate require that all intermediate operations
preserve the sector. The ideal output has norm $1/\sqrt2$ outside
$P$. Thus error $\eta$ from the endpoint requires
$$
                  \sum_{\rm full\ pulses} B(f)
                         \ge l(1/\sqrt2-\eta).
$$
This bound does not exclude quasilinear gates. In particular it
leaves room for one collective evolution of extensive strength
with time-dependent kicks, or an operation that changes the
representation of the data.
