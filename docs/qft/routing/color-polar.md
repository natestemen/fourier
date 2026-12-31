# Direct polar transfer of the paired LR copies

The [normalized paired LR transformation (5a)](color-kernel.md#removing-the-remaining-indices-inside-each-color)
has a direct realization by **two polar factors with the same right
singular vectors**. It works at all the rounded determinant endpoints,
even for overlapping columns. It uses no intermediate descent and
no conversions from a residual no-hit sector. The two rectangular
blocks needed for the realization fit the budget individually under
the Bell and reset hypotheses.

There is a serious condition problem. On the balanced staircase
even the **relative** condition number of the actual equal-count
block, restricted to the required V type, is
$$
                 \boxed{\ \exp(\Theta(m\log k))\ }                 \tag{1}
$$
as the number $k$ of squares grows. This holds for every side
length $t\ge1$, with $m=kt^2$ and even $k$. It also holds for
the grouped V map in the polar realization, even after
[combining opposite orders](#6-pairing-the-two-orders-does-not-fix-the-relative-scale)
with equal weights. The proof gives
an explicit product of positive two-square filters for the output
Gram matrix. The transformation with **all** counts is an isometry.
The bound concerns using the square sector to implement it.
The [four-site test](color-braid.md) also excludes a particular
local unitary completion of the factors in (8). The
[rotating-frame construction](color-flag.md) gives a different
completion for the physical seed with a shared quantum memory.

## 1. A direct circuit with a singular-value parameter

Use the two real skew spaces $D=[\Lambda/\theta]$ on V and H.
Let $W$ be the [singleton descent](color-kernel.md#1-use-the-two-actions-only-once)
including the terminal colored permutation, at this peak.
Attach the references $[\beta],[\alpha]$ as in (5a), with the
unique shortest H copy $J$. Write $\mathcal W=1\otimes W$, taking
both references along. Let $P$ project to the joint invariants
of the two reference and path pairs, and $P'$ to the corresponding
invariants with colored matches in place of paths. These are group
averages for $S_m\times S_m$. In particular $P'\mathcal W=\mathcal W P$.

On V group consecutive rows with both endpoint lengths constant.
The new boxes in each group form a straight rectangle, up to
translation. Fill these rectangles one at a time from the top,
allowing **every** internal standard tableau. Let $j_V$ insert
these paths. On H do the same by columns from the left, grouping
by the two column heights. Write $j=j_V\otimes j_H$, with identity
on the references understood. Empty rectangles can be dropped.
Consider the two contractions
$$
                    C=P j,\qquad B=P'\mathcal W j .               \tag{2}
$$

Both grouped sets are cyclic under their respective slot actions.
Indeed the linear extensions of a skew shape are connected by
swapping adjacent incomparable boxes. To reach another extension,
bubble its next box to the front of the remaining list. Each
swapped pair has axial distance of magnitude at least two, so
the new path is a linear combination of the old path and its
image under the adjacent generator. This proves cyclicity even
from one tableau. If a joint invariant is orthogonal to the range
of $j$, it is orthogonal to all its slot translates, since arbitrary
reference vectors are allowed. Hence $\operatorname{ran} C=P$,
where we identify a projector with its image.

For a contraction $X$, write $u(X)$ for its polar partial isometry,
zero on the kernel. As $B=\mathcal W C$, the result is
$$
                  u(B)u(C)^\dagger=\mathcal W P .                 \tag{3}
$$
The two factors pass through exactly the same initial space,
including all internal LR phases. Start with $|I\rangle |J\rangle$.
Prepare the latter from the unique shortest H path by carrier
extraction. On each orbit of the two actions at histogram $z$,
move the matching to the identity and the colors to $c_z$, applying
the corresponding actions to the references. Erase the uniform
orbit register. The orbit has $m!L_z$ elements, so the remaining
coefficients are exactly
$\sqrt{m!L_z/(d_\alpha d_\beta)}\,I^T K_{c_z}J$.
The deterministic [paired copy transfer](color-kernel.md#removing-the-remaining-indices-inside-each-color)
finishes (5a). The procedure reverses on the image.

### Implementing the two contractions

The projections are success blocks of uniform permutation preparation,
controlled actions and unpreparation. The controlled skew action
is needed only for $C$. On the colored side use ordinary endpoint
relabelings. For $B$ the only seed preparation is **$\mathcal W j$**.
Here are details to avoid invoking the desired descent inside it.

* Take $0<\gamma<\delta/12$ and the [determinant endpoints](determinant-seed.md#1-sufficient-target)
  at lattice exponent one. Each side has $O(1+K^\gamma)$ rectangles.
  For a known tableau in each V rectangle, divide its rows into
  intervals of height at most $d=\lceil K^{1-2\gamma}\rceil$.
  Within an interval use consecutive full columns, top to bottom.
  On H use the transposed construction. These give one fixed
  standard index in each rectangle. Each full column of height $h$
  on V contributes $(-1)^{\binom h2}$ in the signed expansion.
  A full H row contributes $+1$. Include these known signs.
* Prepare the two physical states with opposite highest indices
  by the [localized whole-irrep maps](rounded-seed.md#3-removing-both-ends-without-a-probability-loss),
  one rectangle interval at a time in reverse order. Use the
  [signed transpose](collective-reset.md#5-a-sufficient-block-preparation)
  on H. Combine by the [inverse index split](joint-seed.md#2-splitting-the-child-and-bending-both-legs)
  at $\Lambda$ and run the [physical reassembly](joint-seed.md#6-a-sufficient-fast-circuit-on-the-paths-alone)
  **backwards**. It gives the signed hit tables including the
  terminal table. Expand the signed orbits to singletons.
  This prepares $W$ on the chosen grouped indices.
* For each original rectangle the interval action is that straight
  representation, including across the subdivision boundaries.
  Extract the known indices by the two actions on the colored
  matching, replace them by the supplied indices, and undo extraction.
  The known indices clear against the endpoints. This works on
  entangled inputs by equivariance and consumes all the supplied
  tableau data. Arbitrary classical permutations of the order of
  disconnected squares work as well.

There are $O(K^{2\gamma})$ local intervals, costing in total
$\widetilde O(K^{3-\delta+2\gamma}+K^{3-2\gamma})$.
During localization only the active interval and the old physical
copy need participate. The enlarged frame for combining and
reassembling has side $L=O(K^{1+2\gamma})$, even allowing $O(K)$
runs per interval. Thus the reassembly and signed layouts cost
$\widetilde O(K^\gamma L^{3-\delta}+M^{3/2})$.
The [carrier and permutation costs](color-kernel.md#cost) fit
$\widetilde O(M^{3/2}+K^{1/3}M^{4/3}+(1+K^\gamma)K^2)$, using
dyadic capacities for the original intervals. For $M=O(K^{2-\gamma})$
the combined per-use cost is $\widetilde O(K^{3-4\gamma/3})$.

To implement the polar factors from these blocks, let $\eta$ be a
lower bound on their smallest nonzero singular value. In the two
subspaces specifying a success block, the sum of their projectors
minus identity has eigenvalues $\pm s$ on a principal plane of
overlap $s$. Its sign exchanges the two unit vectors with positive
overlap. Use the [reflection walk](tableau-reset.md#2-a-reflection-removes-the-small-leakage)
with phase resolution $O(\eta)$ and coherent majority for the sign.
On the required spaces this takes $O(\eta^{-1}\log(1/\epsilon))$
uses, with no action prescribed on zero singular planes. Charge
precision per use at $O(\epsilon)$ divided by the number of uses.
Thus the per-use tilde hides powers of $\log(K/(\epsilon\eta))$,
which need not be polylogarithmic in $K$ for an exponentially
small $\eta$.
One may use the actual unitaries for the seed preparations, including
all work wires in the success tests. Close agreement on clean,
valid seed inputs bounds the error of the compressed matrices in
operator norm. To see stability, split the ideal Hermitian dilation
into positive, negative and null spectral spaces. For a perturbation
of norm $e<\eta/4$ the off-block overlap from one nonzero sign to
the opposite sign or small spectrum is $O(e/\eta)$, by the separated
spectra bound below. Thus no assumption about a circuit's extension
off the promised initial space is required.

In detail, for projectors onto eigenvalues at least $\eta$ of $H$
and at most $\eta/2$ of $\widehat H$, their overlap $X$ solves
$H_+ X-X\widehat H_-=E$ in the two bases, with $\|E\|\le e$.
Integrate $e^{-uH_+} E e^{u\widehat H_-}$ from zero to infinity.
This bounds the overlap by $2e/\eta$. Negating both operators
covers the other sign. Apply this to the off-diagonal Hermitian
dilation of a success block, whose sign has the polar factors in
its off-diagonals. The walk implements the same transfer on the
large singular planes.

There is a crude explicit uniform choice even for overlapping
columns. Write an invariant vector as reference coefficients
indexed by two paths. Moving to an adjacent incomparable order
on either path multiplies the coefficient norm by at most
$(1+1/|d|)/\sqrt{1-d^{-2}}\le\sqrt3$ for axial distance $d$.
This follows from invariance, since the adjacent generator on
the reference is unitary. From one grouped pair every other
pair takes at most $m(m-1)$ swaps. There are at most $(m!)^2$
pairs. Hence $\eta=3^{-m(m-1)/2}/m!$ suffices, by applying
the estimate to $C^\dagger$ on unit invariants. This makes
the construction uniform but expensive.

For example $\eta\ge K^{-c\gamma}$ with $c<1/3$ would give
$\tau=1/3-c$ using this accounting. Such a bound fails here.


## 2. Opposite orders give the same polar factor

Specialize to [the staircase](balanced-rank.md). Put $s=t^2$,
$Q=(t^t)$, $H=S_s^k$, $\sigma=[Q]^{\boxtimes k}$,
$N=[S_m:H]$ and $\mathcal D=\operatorname{Ind}_{H}^{S_m}\sigma$.
Use orthonormal coset copies of $\sigma$.
For each ordering $o$ of the squares let $j_o$ fill the squares
in that order and then act by the permutation restoring the slots
to the original square names, preserving order within each square.
In this convention every $j_o$ intertwines the **same** $H$.
Define
$$
       L_o:\mathcal D\longrightarrow D,\qquad
       [g,x]\longmapsto D(g)j_o x .
$$
There is no $N^{-1/2}$ here. Let $\bar o$ denote reversed order.
For a box $x$ let $c_x$ be its actual content. Then
$$
  L_{\bar o}^\dagger L_o=a\,1,\qquad
  a=\prod_{i<j}\prod_{x\in Q_i,\,y\in Q_j}
                      \sqrt{1-(c_x-c_y)^{-2}} .                   \tag{4}
$$
Indeed, compare a grouped column to the opposite grouped sector.
In their native orders factor the intervening permutation on the
right by the within-block subgroup. The stable representative has
at most $\binom k2 s^2$ inversions. The opposite word requires
that many exchanges, by the [block reversal argument](color-spectral.md#6-why-simply-projecting-a-block-shuffle-is-expensive).
Equality requires reversing all block pairs. This is exactly the
same coset after restoring names. Its all-exchange term gives $a$
and preserves all internal tableaux. This proves every block of
(4). The maps are square by disjointness, so
$L_{\bar o}=a L_o^{-\dagger}$, with identical polar factors.

Take $C_o=P_\beta(1\otimes j_o)$ for the V part of (2). On the
copy space, writing $L_{o,\beta}$ for the multiplicity matrix,
$$
  C_o C_o^\dagger=\frac1N L_{o,\beta} L_{o,\beta}^\dagger,
  \qquad C_{\bar o} C_o^\dagger=\frac aN\,1 .                     \tag{5}
$$
Indeed, between invariants one can average $j_o j_o^\dagger$
over conjugation by the slot action. This gives
$L_o L_o^\dagger/N$ by summing cosets. The same proof works for
mixed orders. Thus concatenating the two blocks with weights
$1/\sqrt2$ gives a squared singular floor $a/N$ by arithmetic
and geometric means. There is no inverse-polynomial guarantee.

In fact *any* normalized horizontal concatenation of these grouped
orders, with a coherent input register naming the order,
has tiny overlap in this realization. For an isometric copy $I$,
$$
 \|C_o^\dagger |I\rangle\|^2
     =\operatorname{Tr}(j_o^\dagger I I^\dagger j_o)/d_\beta
     \le d_Q^k/d_\beta .
$$
The same inequality holds on all unit vectors of the copy space,
since a normalized linear combination of orthogonal embeddings is
isometric. A normalized concatenation averages these squared forms.
A further slot permutation leaves the bound unchanged.
For $\beta=((2t)^{kt/2})$, $d_Q^k\le t^m$ by the regular
representation. With $l=kt/2$, the rectangular hook formula gives
$$
 d_\beta=\frac{m!}{(l!)^{2t}}
             \prod_{i=0}^{2t-1}\binom{l+i}{i}^{-1}
 \ \ge\ (2t)^m\exp[-O(t\log(m+1)+t^2\log(2k))] .
$$
Use the largest multinomial term and
$\binom{l+i}{i}\le\binom{l+2t}{2t}$. The squared overlap is at most
$\exp[-(\log 2-o(1))m]$ as $k$ grows. This even bounds the sum
of the probabilities for all $k!$ orders when $k\log k=o(m)$,
up to changing the $o(1)$. The next sections show why correcting
just an overall scale on a single natural order would still fail.

## 3. Identifying the actual equal-count map

Take $o=+$ in geometric order, top to bottom. Let $A$ be the
[actual equal-count block](color-tree.md#2-an-invertible-block-of-the-actual-descent)
with shortest H path and arbitrary singleton V input. Identify
the output with $\mathcal D$ using the name sets of the squares.
The first square emitted is the top one, then the bottom one,
alternating the two ends. Fix the internal gauges as below. Then
$$
                        A=b L_+^\dagger                         \tag{6}
$$
for a real scalar $b$.

Here is a proof that fixes the orientation. Choose the very first
pivot row of the [triangular minor](color-tree.md#a-nonzero-pivot-for-every-input-word).
It puts the $t$ hits in each inverse strip scan as late in that
scan as possible, hence on the first $t$ available labels.
The corresponding input is row reading within each square in
geometric order. Deleting the top square and turning preserves
this rule, since reversing the numbering and turning a row-reading
square gives row reading again. This history attains every individual
lexicographic minimum, and the first row has just that one nonzero
column. Its coefficient is the signed product of the pivot amplitudes.

Inside the allocation of names for this row let $e$ be the
corresponding basis vector of H run assignments. Its projection
to the output square space is a positive multiple of a unit
vector fixed by the product of within-row subgroups. This fixed
line is unique in $\sigma$. Identify its unit vector with the
tensor product of row readings, fixing the sign of the
$H$-intertwiner. Equivalently, the projection norm squared is
$d_Q^k/(s!/(t!)^t)^k$ by transitivity of the run assignments.
The row calculation now gives $A^\dagger$ on this line, with
$b$ equal to the signed pivot product divided by the projection
norm. The $H$ orbit spans the entire allocation by irreducibility,
and the $S_m$ translates span all allocations. This proves (6).

In particular the output Gram $AA^\dagger$ on type $\beta$
is, up to one scalar, precisely the Gram of the grouped induced
map. Passing to multiplicities or changing the paired LR gauge
preserves its nonzero eigenvalues. This uses the normalized
[orbit transfer](color-kernel.md#3-the-normalized-problem-on-representatives),
including the factor $\sqrt{L_z}$.

## 4. The two-square filters

Number squares geometrically. For a pair $i<j$ let $r=j-i$ and
$D_0=2rt$ be the difference of their central contents. In the
induced model, first induce these two factors together. On the
constituent $\mu$ of $[Q]*[Q]$ define
$$
 g_r(\mu)=
  \frac{\prod_{y\in\mu\setminus Q}(D_0-c(y))}
       {\prod_{x\in Q}(D_0+c(x))},\qquad
 f_r(\mu)=g_r(\mu)/g_r(B_0),\qquad B_0=(t^{2t}),                \tag{7}
$$
where contents now use *local* straight coordinates. Write
$F_{ij}$ for the operator with these eigenvalues $f_r$ and
identity on the other factors, extended by induction.

**Product rule.** Take any adjacent sorting schedule reversing
all square names with each pair crossed once. For the chronological
list of pairs $p_1,\ldots,p_h$,
$$
                    AA^\dagger=F_{p_h}\cdots F_{p_1}.            \tag{8}
$$
Although the individual filters are positive, the proof of
positivity of the whole product uses its Gram interpretation.
No commutation of overlapping pairs is assumed.

### Derivation from the Young generators

First consider only two squares $A_0,Q$ with the first northeast
of the second. Write $L_{AB},L_{BA}$ in fixed slot names. By
(4), $L_{AB}=L_{BA} G/a_{AB}$ for
$G=L_{AB}^\dagger L_{AB}$ and the pair overlap $a_{AB}$.
We show that $G$ has eigenvalues $g_r(\mu)$.

Move one box $x$ of the first square past the entire second square.
Hold the earlier and later path steps fixed. At this stage the
local diagram is a singleton and the second square, and
$z_x=D_0+c(x)$ is their content offset. Set
$\Omega_x=\sum_{y\in Q}(x\,y)$, using the names of the slots
in the two factors. On the grouped seed with $x$ first, the
singleton-square Gram acts as
$$
                              1-\Omega_x/z_x .                  \tag{9}
$$
Indeed there are $s+1$ cosets. The diagonal block is identity,
and the block for interchanging $x$ with the first square slot
is $-1/z_x$ times identity by the adjacent generator. Conjugate
by permutations within the square for every other slot.
Equation (9) describes the action **on the seed**. Extend by
equivariance, rather than using the same left group-algebra
element on every coset.

By (4) for this smaller diagram, the old grouped vector equals
$(1-\Omega_x/z_x)$ applied to the new grouped vector in restored
names, divided by the singleton-square overlap. Move the boxes
of $A_0$ from last to first in a fixed tableau $T$. Restoring
names at each step keeps the transpositions in (9) on their
original labels. The overlaps multiply to $a_{AB}$. Pull all
group actions through $L_{BA}$ by equivariance and cancel it.
For the identity coset seed $v_T$ with arbitrary second index
this gives
$$
 G v_T=(1-\Omega_s/z_s)\cdots(1-\Omega_1/z_1)v_T .             \tag{10}
$$

For clarity, evaluate the **adjoint** row of (10). Read the
second square first, then the first square in reverse label order.
Put $J_x=\sum_{y>x,\ y\in A_0}(x\,y)$ and $X_x=J_x+\Omega_x$.
These $X_x$ are the successive ordinary Jucys–Murphy elements
in that order. On the seed $J_x$ has eigenvalue $-c(x)$,
since turning the square and reversing labels preserves the
seminormal matrices and negates local contents. Thus
$$
 \langle v_T| (z_1-\Omega_1)\cdots(z_s-\Omega_s)
     =\langle v_T|\prod_{x=1}^s (D_0-X_x).                      \tag{11}
$$
To check the order, $J_x$ commutes with all **earlier factors
already replaced** $X_y$ for $y<x$, since they sum against every
later label. Hence move $J_x$ to the left when replacing
$z_x-\Omega_x=D_0-X_x+c(x)+J_x$. The product on the right is
the product of content differences for the boxes added after
$Q$, so on final type $\mu$ it is the numerator in (7).
The denominator is independent of $T$. The rows on all translated
seeds follow by equivariance. This proves the spectral formula
without choosing LR vectors.

For the full diagram each adjacent change of grouped order
therefore contributes the induced operator $G_{ij}/a_{ij}$,
by holding the outside paths fixed and translating the seeds.
After the last crossing use (4) to cancel the total overlap.
This gives $L_+^\dagger L_+=G_{p_h}\cdots G_{p_1}$.
The scalar in (6) is determined in modulus by the carrier
$(t^{kt})$ of the full V columns. Every pair there has type
$B_0$, by the width bound and the two-square height bound.
The [full-table reference](color-kernel.md#5-a-deterministic-reference-on-the-balanced-staircase)
lands entirely in this output with unit norm. Thus
$|b|^2=\prod_{i<j}g_{j-i}(B_0)^{-1}$, proving (8).


## 5. Conditioning on the required multiplicities

Let $c_\mu=\sum_{x\in\mu}c(x)$. Every pair channel lies between
$B_0$ and $( (2t)^t )$ in dominance, since both its width and
height are at most $2t$. In a move of a box to an earlier row,
its content increases. Thus $0<f_r(\mu)\le1$. For $r\ge2$,
expanding the logarithm in (7) gives uniformly
$$
       \log f_r(\mu)
        =-\frac{c_\mu+t^3}{2rt}+O(t^2/r^2),\qquad
       0\le c_\mu+t^3\le2t^3 .                                  \tag{12}
$$
There are $t^2$ numerator factors and each content has modulus
below $2t$. For $r=1$ even the worst channel has
$-\log f_1=O(t^2)$. At the horizontal extreme each denominator
in the ratio $g_1(B_0)/g_1(((2t)^t))$ is at least $t-j+1$ for
local column $1\le j\le t$ of the added square, and the numerators
are at most $4t$. Use $t\log((4t)^t/t!)=O(t^2)$.
In particular (12) holds with uniform error also at $r=1$.

On the $\beta=((2t)^{kt/2})$ multiplicities, the normalized
trace of the observable $c_\mu$ is the same for every pair.
Indeed permutations of the equal inducing factors conjugate the
pair-type measurements, without reference to their geometric
distance. Moreover their content sums, as operators, add to
$c_\beta$ times identity. On a seed the pair class sum is the
sum of all transpositions connecting the two blocks, since the
two internal class sums each act by $c_Q=0$. Adding and
translating gives the claim. Consequently
$$
       \operatorname{avg}(c_\mu+t^3)
       =\frac{c_\beta}{\binom k2}+t^3
       =\frac{k+2}{2(k-1)}t^3 .                                 \tag{13}
$$
Write $R$ for the multiplicity dimension and $Z$ for (8) on
this space. Multiplicativity of determinants, without simultaneous
diagonalization, now gives
$$
  \frac{\log\det Z}{R}
     =-\frac{k+2}{4(k-1)}t^2\sum_{r=1}^{k-1}\frac{k-r}{r}
        +O(m)
     =-\tfrac14 m\log k+O(m).                                    \tag{14}
$$
The geometric mean of the singular values of $A_\beta$ is
therefore $\exp[-\tfrac18 m\log k+O(m)]$.

**A direction with much larger norm.** First reverse the top
half and bottom half separately, then cross the two halves.
Choose each half to have type $\xi=(t^{kt/2})$ and couple the
two to $\beta$. Such a vector exists since each half stacks
its squares vertically and the two halves add rowwise.
Equivalently these are successive extremal LR components.
Within a half every pair lies in $B_0$ by the width of $\xi$.
All the internal filters in (8) fix this unit vector. Among the
crossing pairs at distance $r$ there are at most $r$. Each costs
at most $O(t^2/r)$ in log inverse norm by (12), so the remaining
product sends the vector to norm at least $\exp[-O(m)]$.

The smallest eigenvalue of $Z$ is at most its geometric mean.
The product of all individual least eigenvalues also bounds it
below by $\exp[-O(m\log k)]$, by supermultiplicativity of the
least singular value and positivity of $Z$. Since $\|Z\|\le1$ we obtain
$$
 \tfrac18 m\log k-O(m)\ \le\
       \log\kappa(A_\beta)\ \le\ O(m\log k).
$$
This proves (1). Equations (5) and (6) give exactly the same
condition number for $C_+$ on its nonzero singular space. On H
the desired copy has dimension one, so the nonzero H singular
value changes only the common scale.

## 6. Pairing the two orders does not fix the relative scale

The two reverse orders in (5) have reciprocal singular values
up to a scalar. One might hope their equal superposition makes
the resulting block well conditioned after one common rescaling.
In fact its condition number still satisfies (1). The extra fact
needed is a one-sided estimate on the **unnormalized** Gram
$Y=L_{+,\beta}^\dagger L_{+,\beta}$, namely
$$
                       Y\ \ge\ \exp[-O(m)]\,1 .                  \tag{15}
$$
Multiplying the worst individual two-square estimates would
lose an extra $\log k$ in the exponent. We use the width $2t$
of the final carrier before taking norms.

### Inserting one square through a list of others

Realize the multiplicity space on the fixed internal tableau
lines of the $k$ squares in $[\beta]\downarrow H$.
The product on the right of (10) acts there as the two-square
Gram matrix, up to transpose. To see this, project the identity
coset seed with these indices to the $\beta$ isotypic space of
$\mathcal D$. It is proportional to
$\sum_u U_u|T\rangle\otimes |u\rangle$ for orthonormal real
$H$-embeddings $U_u:\sigma\to[\beta]$. This follows directly by
forming the induced intertwiner
$[g,v]\mapsto\rho_\beta(g)U_u v$ and normalizing by Schur
orthogonality, with the same constant for every $u$.
The left side of (10) acts on $u$ and the right side acts on
$U_u|T\rangle$. Thus the latter preserves the indicated space
and gives exactly the transpose there. The pair Gram is symmetric.

Reverse the list by moving square one past every later square,
then square two past every later square, and so on. In each such
move use (10) on the common fixed lines. The singleton factors
for *different* moving labels $x$ and *different* target squares
$j$ commute by disjoint support. We can therefore do all
crossings of one $x$ in succession, preserving the order of its
target squares and the order within each pair. For square $i$
and $x\in Q_i$, the operators in this row of crossings are
$$
  1-\frac{S_r}{2rt+c(x)},\qquad
  S_r=\sum_{y\in Q_{i+r}}\rho_\beta((x\,y)),\qquad
  1\le r\le k-i .                                               \tag{16}
$$
Use the larger subspace requiring only the target squares to
have type $Q$, with no constraint on the moving square. Each
factor preserves it. Here $\|S_r\|\le t$ by adjoining one box
to $Q$ with possible contents $\pm t$. Moreover for **any**
set $E$ of these targets,
$$
                        \sum_{r\in E} S_r\le 2t\,1 .
$$
Indeed this is the star transposition sum for adjoining $x$
after all the slots of those targets. Every possible branching
shape fits inside $\beta$, so the added content is at most
$2t-1$. This upper bound suffices even though the negative
eigenvalues can be much larger in modulus.

For $R\le r<2R$ group consecutive factors into packets of at
most $\lfloor\sqrt R\rfloor$ terms, using dyadic $R$. On a
packet starting at its smallest distance $r_0$, the product
in either order is
$$
               1-\frac{\sum_{\text{packet}} S_r}{2r_0t}
                        +O(1/R)
$$
in operator norm. Each perturbation is $O(1/R)$, so the
sum of products of order two or higher is $O(1/R)$, and
freezing the denominators costs another $O(1/R)$.
The displayed leading operator has smallest eigenvalue at
least $1-1/R$. For sufficiently large $R$ the packet thus
has least singular value $\ge 1-O(1/R)$. There are
$O(\sqrt R)$ packets in the band. Summing $O(1/\sqrt R)$
over dyadic bands costs $O(1)$ in log inverse norm per $x$.

The finitely many small distances $r\ge2$ each have least
singular value at least $2/3$. At $r=1$ the factor is bounded
below by $(t+c(x))/(2t+c(x))$. For local column $j$ this is
at least $j/(3t)$, so the total log loss over a moving square
is at most $t\log((3t)^t/t!)=O(t^2)$ for this distance.
The full insertion returns to the fixed lines before the next
square begins. Multiplying the bounds proves (15).

### Consequence for the pair

Write $D_*=\prod_{i<j}g_{j-i}(B_0)$. Expanding (7) as in (12)
gives $\log D_*=\tfrac12 m\log k+O(m)$, including the adjacent
terms whose log cost is $O(t^2)$ each. Since $Y=D_*Z$, §5
gives
$$
 \log\lambda_{\max}(Y)=\tfrac12 m\log k+O(m),\qquad
 \frac1R\log\det Y=\tfrac14 m\log k+O(m),
$$
where $R$ again denotes the multiplicity dimension.
By (4)–(5), after omitting the common factor $1/(2N)$ the
stacked copy Gram has the eigenvalues of $Y+a^2Y^{-1}$.
By (15) and $a\le1$, adding the second term increases each
log eigenvalue by at most $O(m)$. The largest log eigenvalue
and the average log eigenvalue still differ by
$\tfrac14 m\log k+O(m)$. In particular, the equal-weight
concatenation has
$$
  \tfrac18 m\log k-O(m)\ \le\ \log\kappa\
                         \le\ \tfrac14 m\log k+O(m).
$$
The same upper estimate sharpens §5 for the single order.
This argument concerns concatenation of the two V orders with
a common H factor. It permits a further common scalar rescaling.

### The actual singular-value cost of (2)

Return to the original V order from the top and H order from
the left. On H, transpose the staircase, twisting both reference
and path actions by sign. The two twists cancel in the invariant
projector. The grouped rectangles go to the top-first order,
and $\alpha^\top=(t^{kt})$ is the full-column type. The signs
of individual tableau transposes are diagonal changes of basis.
Thus the sole nonzero H singular value is $\sqrt{D_*/N}$ by
the full-column calculation in §4 and (5). On V, (5)–(6) show
that the singular values are those of $A_\beta$ multiplied by
the same $\sqrt{D_*/N}$. Since (2) uses the tensor product,
$$
        s_i(C)=s_i(B)=\frac{D_*}{N}\,s_i(A_\beta)                 \tag{17}
$$
on the nonzero singular spaces. With $\log N=m\log k+O(m)$,
(14)–(15) now put the inverse smallest nonzero singular value
of (2) in the range
$$
 \tfrac58 m\log k-O(m)
       \ \le\ \log(1/\eta_{\rm actual})\
       \le\ \tfrac34 m\log k+O(m).
$$
The known direct reflection procedure therefore loses an
exponential factor already in its query budget.

## 7. Finite checks and scope

At $t=1$ the normalized factor for pair $i,j$ on the copy
representation is simply $(2r-\rho_\beta((i\,j)))/(2r+1)$.
The following uses that product, with $m=k$.

| $k$ | copies | smallest singular value of $A_\beta$ | largest | ratio | $1/\eta_{\rm actual}$ for (2) |
|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 0.24696 | 0.39516 | 1.60 | 15.8 |
| 6 | 5 | 0.09267 | 0.27711 | 2.99 | 190 |
| 8 | 14 | 0.03193 | 0.19594 | 6.14 | 3,343 |
| 10 | 42 | 0.01033 | 0.13907 | 13.46 | 79,075 |
| 12 | 132 | 0.00318 | 0.09891 | 31.14 | 2,371,209 |

The last column measures the scale in the polar procedure,
before precision factors and the cost of a single block use.
It is not an estimate of gates for the unrestricted QFT.

The [finite reference](../../../experiments/color_polar.py) and
[tests](../../../tests/test_color_polar.py) check both polar factors
against the full kernel including unequal counts, both reference
actions, overlapping columns, the reverse-order identity with
internal square indices, the two-order spectrum on four squares,
the six two-square eigenvalues at $t=2$, the actual equal-count
Gram matrix at $t=1$, and the determinant formula on small
balanced copy spaces. These calculations check the identities.
The gate estimates need the separate circuit analysis above.

The result rules out a cheap **uniform scalar rescaling followed
by ordinary singular-value amplification** of this block. It does
not apply to direct unitary implementation of the polar factors,
a different choice of generating subspaces, or a circuit using
the other counts before projection. In particular, (8) specifies
the success Gram of a product, leaving the output on the other
histograms and the relative phases of any unitary completion to
be determined. No positive $\tau$ for unrestricted $S_n$ follows.
