# Fewer amplification rounds for the exterior transform

18 December 2026. **Analytic variant and numerical reference.** This is
an optional implementation of the [exterior walk](exterior-resources.md#4-coherent-one-particle-walk).
The [slab-free bound](../routing/slab-free.md) also works with the
original walk. The present variant reduces a counted rotation cost
by spending more arithmetic on a table shared by all particles.
There is no compiled gate comparison yet.

## 1. A positive upper bound with inexpensive matrix products

Use the strict interlacing orthogonal matrix $A$ with the
[previous normalization](exterior-resources.md#1-interface-and-bounds),
$k\le K$ modes and $d$-bit coordinates. Write $|A|$ for entrywise
absolute values and $c=1+\lceil\log_2 K\rceil$. Then
$$
                     \|\,|A|\,\|_2\le c.
$$
Indeed the sign is positive on and below the diagonal and negative above,
after putting a possible star **first for this norm calculation only**.
Pad to a power of two with zeros. Split off the diagonal. At a fixed
most significant differing bit of the two rank indices the allowed
blocks are the two off-diagonal children of each diagonal parent.
Their row supports are disjoint and their column supports are disjoint.
Each block is a signed restriction of $A$ of operator norm at most one.
The triangle inequality over bits and diagonal proves the bound.
The physical column order keeps the star last. This is the sign
decomposition behind the [earlier positive scaling method](../../../NEW_METHODS.md#135-closing-the-finite-precision-core).

Partition finite pairs into the [same separated boxes](exterior-resources.md#3-integer-moments-for-the-residue-masses),
including singleton neighbors at distance one. For a block of width
$w$ and offset $j\in\{-3,-2,2,3\}$ take
$g=(|j|-1)w+1$, the minimum possible integer gap over the complete
boxes. Use $g=1$ for singletons and the star, and $\beta_*=1$.
On this block set
$$
 C_{xy}=\alpha_x\beta_y/g,\qquad |A|\le C\le3|A|.
$$
The ratio follows from the maximum gap $(|j|+1)w-1$. For the star
the envelope is exact. Positivity gives $\|C\|_2\le3c$ by testing
against absolute input and output vectors. Unlike the actual inverse
gaps, this envelope is **rank one on each box pair**. A product by
$C$ or its transpose needs a segmented sum per occupied box and a
bounded number of shifted joins per level.

## 2. Balancing and exact amplification

Choose the public values
$$
 t=\lceil22c/7\rceil,\qquad \theta=\pi/(4t+2),\qquad s=\sin\theta,
 \qquad H=s\begin{pmatrix}0&C\\C^t&0\end{pmatrix}.
$$
Since $s<1/(4c)$, $\|H\|_2<3/4$. Take the least $e$ with
$8K\,9^e\le16^e$. Compute
$$
 z=(u,v)=\sum_{i=0}^{e-1} H^i {\bf1}
 \quad\text{by}\quad z_0={\bf1},\qquad z_{i+1}={\bf1}+H z_i.
$$
Use $z_{e-1}$. Every component is at least one and at most
$4\sqrt{2K}$. The remainder $H^e{\bf1}$ has norm at most $1/2$.
Thus $Hz\le z-\tfrac12{\bf1}$ componentwise. This gives a positive
failure probability at every source.

For each row $x$ and column $y$ use the following probabilities of
the common label $(x,y)$ before applying the gap flag.
$$
       L_{y|x}=s C_{xy} v_y/u_x,\qquad
       R_{x|y}=s C_{xy} u_x/v_y.
$$
Make up the remaining mass by a side-private failure label preserving
the source. Invalid raw words also have side-private failures. A
source chooses a box descriptor and then a partner within that box.
For example the row descriptor mass is
$s\alpha_x\sum_{y\in B}\beta_yv_y/(g u_x)$ and its conditional
weights are $\beta_yv_y$. The column uses $\alpha_xu_x$.
In the column launch use signed accepted amplitude $g/(x-y)$,
or $+1$ on the star. The rejected component is orthogonal to all
row launches. The descriptor is uniquely determined from the pair on
the common support. The overlap on that support is therefore
$$
    \sqrt{L_{y|x}R_{x|y}}\,g/(x-y)=s A_{xy}.
$$
Separate source labels make the two launches isometries. Private
failures ensure no overlap with invalid labels. The [same two
reflections](exterior-resources.md#4-coherent-one-particle-walk) repeated
$t$ times take the column launch to the row launch times $+A$,
with the correct phase in each sector. The wedge uses independent
particle reflections, the same shared tables and the usual signed
permutation and its adjoint.

There are two singleton descriptors, four per each of $d-1$ levels,
one star and one failure. Take $g_d=\lceil\log_2(4d)\rceil$. At each
descriptor bit and each coordinate bit there is **one** computed
probability rotation per particle, using a batched prefix lookup.
Neither the number of partners nor the active set is used to skip a
gate. If the partner is the star or a private failure, use padded endpoint
decisions. A column launch from the star still samples an ordinary row.
The selected angle count per particle for launches and their inverses is
$$
             (2t+1)\,[2(d+g_d)+1].
$$
The one extra angle is the column gap flag. This counts the two initial
and final launches and four per amplification round. At $K=1414,d=21$
it gives $t=38$, $e=17$ and 4,389 angles. The original uniform box
schedule gives $t=512$ and 44,075 angles.

## 3. Precision and additional costs

Here are sufficient asymptotic precision rules. They do not set
prices for the finite comparison. Use the same $D$ as the
[exterior proposition](exterior-resources.md#1-interface-and-bounds).
On inactive slots substitute zero contributions and an identity
default. On a nonempty geometry use a computed positive vector
$\widehat z$ in **both** launches. The ideal comparison may use this
very vector since it cancels from the overlap. For instance, require
$\|\widehat z-z\|_2\le1/16$. Then $\widehat z\ge15/16$ and
$H\widehat z\le\widehat z-\tfrac14{\bf1}$. It suffices to approximate
each exact update on its actual input to Euclidean error at most $1/64$,
by summing the geometric contraction. This only needs inverse-polynomial
accuracy in the public capacities and coordinate range.

More explicitly, throughout the iteration inputs have magnitude
$O(\sqrt K)$ by induction. Each positive factor $\alpha,\beta$ is
between $2^{-d}$ and $2^d$ by the residue bounds. Each update
can be evaluated as products, box sums, division by an integer
$g\ge1$, and one sum over descriptors. No subtraction of nearly
equal terms occurs in this update. Compute factors from the
[integer masses](exterior-resources.md#3-integer-moments-for-the-residue-masses)
by integer square root. Use $O(D)$-bit dyadics for factors, weights
and the stored vector. Products of a bounded number of these dyadics
and sums with $O(d+\log K)$ guard bits can be formed exactly, with
one fixed-point rounding per division and final coordinate.
For example, bound each factor error including $s$ and each rounding
by $\delta_0=2^{-B}$, $B\ge 12(d+\lceil\log_2(K+1)\rceil+4)$.
The expanded sum for one component contains at most $K$ terms with
three approximated factors $s,\alpha,\beta$, one vector entry
bounded by $8\sqrt{2K}$ and a divisor at least one. Telescoping
products and including at most $4d$ rounding errors bounds the
component error by
$[1000 K^{3/2} 2^{2d}+4d+1]\delta_0$, sufficient for the stated
Euclidean tolerance. Request the necessary extra $O(d)$ guard
bits in the mass calculation before taking square roots. Evaluate
$s$ by the same public rational series as the original walk.

For launch error $\eta$, use the above $B$ enlarged by
$2\lceil\log_2(32/\eta)\rceil$ for the factors and divisions in
the descriptor probabilities. The private failure is computed as
the exact complement of the stored sum. The margin is at least
$1/(32\sqrt{2K})$ before rounding. Dividing by $\widehat z_i\ge15/16$
costs at most a factor two in the product bound. Summing absolute
errors over descriptors still uses at most $K$ contributing pairs
and $4d$ divisions. Including the complement doubles that bound.
The Euclidean error of the square-root state is at most the
square root of this $\ell_1$ distance. Within each occupied box use the positive dyadic weights
$\widehat\beta_y\widehat v_y$ or $\widehat\alpha_x\widehat u_x$
and exact prefix sums. Each weight has relative error at most
$2^d\delta_0$ from replacing the exact residue factor, so the
normalized square-root error is at most $4\cdot2^d\delta_0$.
Zero branches use exact decisions. For the gap flag use integer
masses $g^2$ and $(x-y)^2-g^2$, with the sign applied separately.
There is no derivative bound needed at exact acceptance.

Allocate the remaining launch tolerance among the $d+g_d+1$
probability rotations by the [integer angle and phase-safe synthesis
rules](exterior-resources.md#probability-rotations-and-synthesis).
For example take $\eta=\xi/[16K(8t+2)]$ and reserve half of it for
rotation arithmetic and synthesis. Use the unchanged wedge budget
with the remaining error. The same reflection and ideal-image
adjoint estimates apply. Only $O(D)$ bits are required.

The $e-1$ updates each visit $O(Kd)$ mode/descriptor slots, using
a constant number of sorts per level and schoolbook arithmetic
on $O(D)$-bit words. Even retaining their Boolean histories this
costs $O(KD^5)$ gates and qubits. Build descriptor trees of total
size $O(Kd)$, plus coordinate prefix tables for the two weighted
lists. A dyadic partner box is a binary prefix, so no separate
coordinate tree per descriptor is needed. Lookups use the
[original batched joins](exterior-resources.md#probability-rotations-and-synthesis).
At most $O(D)$ launch layers per invocation and $O(D)$ invocations
still fit $O(KD^7)$ gates and $O(KD^5)$ live qubits. The extra
work per cell can be significant. Fewer angles alone do not establish
lower total cost.

The [numerical reference](../../../experiments/balanced_box_launch.py)
uses floating-point arithmetic and materializes both launch matrices for
small examples. [Checks](../../../tests/test_balanced_box_launch.py)
cover all 255 nonempty subsets of a three-bit coordinate universe,
with the square or star ordering as appropriate, and additional
padded and asymmetric examples. They compare both Gram matrices,
the signed overlap, the box iteration against the dense series and
the complete reflected state including rejected components.
