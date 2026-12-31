# A local signed unitary inside the determinant

Take the [signed replacement](merge-flow.md) at $p=k$ and let
$b\le k$. After the parity twist a hole means one missing source
and one missing target in the matching of marked letters.

**Proposed bound.** Physical columns with **at most $b$ input
holes** have a clean circuit using
$$
                      \widetilde O(k(b+1)^3)
$$
bounded-arity gates. No shape or carrier labels are supplied.
The bound includes all marked types, coherent superpositions
of the input ranks, unrestricted output ranks and conversion
to and from the physical permutation. It is quasilinear for
**polylogarithmically many holes**, including the two broad
marked shapes where the [width estimate](merge-completion.md)
degenerates. The powers of the logarithms and constants can be
large. The construction does not give quasilinear complexity
uniformly over all $b$.

The [fixed-hole interpolation](merge-fixed.md) approximates
a deletion and then projects away earlier images. Its exponential
loss occurs even on nearly one-row shapes with large Durfee size.
We interpolate the **whole weighted unitary** using the
[upper determinant expansion](merge-determinant.md), including
the preceding additions. Each interpolation node is a physical
circuit for a smaller balanced problem on a restricted set of
local diagrams. The potentially ill-conditioned sum over
intermediate shapes appears only in the proof.

## 1. Local balanced gates with the prescribed signs

Use partial matching coordinates as in the signed flow. For
an alphabet of size $K$ let $U_K$ denote the exact signed
degree polar after twisting. On rank $K-h$ inputs with internal
shape $\lambda$, the two marked types $\alpha,\beta$ add $h$
boxes to $\lambda$ in horizontal strips. Our local circuit
will require $h\le b$ and defect $K-h-\lambda_1\le D$.

There is a block for $U_K$ on these inputs, zero outside them,
of normalization one and cost $\widetilde O(K(1+D+b))$.
To see the signs, choose the order **marks first, ordinary
letters last** on both axes. At the reference masks order the
occupied letters before the holes. A forward incidence column
is proportional by a positive constant to a coarse completion
on the last $K+h$ letters. Apply the ordinary Fourier transform.
On total $(K+h,\lambda)$ this puts the internal tableau first
and uses the symmetric suffix of length $K+h$. The positive
horizontal Pieri vector on $(K+h,\lambda)/\lambda$ overlaps
the two-step vector through $\alpha$ positively. Indeed the
two-step vector is supported on the same strip orders, restricted
to prefix $\alpha$, with all nonzero entries positive. Likewise
for $\beta$. Equivalently any global line sign of the symmetric
suffix occurs twice. For other masks, shuffling the marks acts
on the same two inductions. Thus the highest-degree polar,
which [selects this total](merge-flow.md#2-orthogonalize-by-degree),
has the following exact realization.

1. Fourier transform the permutation of occupied letters and
   induce with the holes on both sides by positive Pieri
   transforms, retaining the two marked tableaux and $\lambda$.
2. Replace $\lambda$ by $(K+h,\lambda)$, append the positive
   ordinary suffixes of size $K$ to the marked tableaux, and
   inverse Fourier transform on $2K$ letters. Compress the
   ordinary uniform orbits back into partial matchings.

All these diagrams have Durfee size at most $2+\sqrt{D+b}$.
Use the [hook encoders](../growth/hook-recursion.md) and
[positive strip streams](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
with their hook boundaries. Sizes can be coherent with padding
to the largest length at each level of the balanced recursion,
routing inactive slots to blank registers. For arbitrary inputs
implement step 1 by the adjoint of the restricted inverse
encoder, with a blank-work and valid-label test. The flag can
add further restrictions on $\lambda$, and one can apply any
bounded scalar computed from these labels before step 2. There
is no need to implement a global marked Fourier transform.

## 2. Scale and subset size

Let $L=2+\lceil\log_2((k+2)/\epsilon)\rceil$ and $B=b+1$.
Use the [dyadic scale test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
on one marked action of the global alphabet. On a good estimate
$s$ for marked type $\alpha$, write
$$
         s_0=k/(k+1-\alpha_1),\qquad s_0/8\le s\le32s_0.
$$
Use squared error budget for bad estimates. For $s<2^{16}$
the [width circuit](merge-completion.md) with constant $\delta$
suffices, since $\alpha_1\le(1-\delta)k$ for all sufficiently
large $k$. For example one can take $\delta=2^{-20}$ for
$k\ge 2^{20}$ and use §1 on the entire alphabet below that size.

Suppose henceforth $s\ge2^{16}$. Choose the degree bound $M$
and local alphabet sizes $K_i$ by
$$
       M=\lceil C_1 B L^2\rceil,\quad
       R=\lceil C_2 s M^3 L\rceil,\quad
       K_i+b=\left\lceil\frac{R}{(i-1/2)^2}\right\rceil,
                      \qquad 1\le i\le M .
$$
The absolute constants can be taken successively large. If
$k+b\le\lceil4R\rceil$, use §1 directly at $K=k$. Indeed the
global defect is at most $k-\alpha_1\le32k/s$, which in this
case is $\widetilde O(B^3)$. The remainder of the analysis
assumes $k+b>\lceil4R\rceil$. Then every node satisfies
$$
             c C_2 M L\ \le K_i/s\le 5 C_2 M^3 L .
$$
All nodes and the global size exceed the output cutoff
$R_0=\lceil C_0 s B L\rceil$ used below. Choose $C_0$ before
$C_1,C_2$.

For $K=K_i$ put $e=k-K$ and write $[V]_K$ for the following
sandwich. Choose a uniform exterior of $e$ occupied edges
coherently, leave those edges untouched, and apply $V$ to the
matching on the two complementary alphabets of size $K$.
Unprepare the exterior as a uniform $e$-subset of the occupied
output edges. The local and global hole counts are identical
on input and identical on output. Reversible subset preparation,
sorted routing and inverse routing cost $\widetilde O(k)$.
The exterior size is independent of **both** hole counts.
Therefore this is one block for the entire stack of ranks,
with no rank-dependent loss.

**Local defect band.** On a good global input of hole count
$h\le b$, the internal defect $d=k-h-\lambda_1$ obeys
$k/(16s)\le d\le32k/s$. Indeed
$k-\alpha_1-h\le d\le k-\alpha_1$, with $k/s$ much larger
than $b+1$. At a node of size $K$ retain only the local
internal defect $d'$ satisfying
$$
                   K/(64s)\le d'\le 128K/s .                    \tag{1}
$$
The omitted squared norm upon exterior preparation is at most
$O(\exp(-cK/s))$ for an absolute $c>0$. The averaged local
projector is central on the occupied letters. By restriction
and normalized trace its failure probability is that of the
prefix of length $K-h$ of a uniform standard tableau of
$\lambda$. One can also see the subgroup projection by fixing
both occupied masks and the exterior. On the remaining
permutation take the central projection on its source
alphabet. Averaging the exterior now averages that subgroup
over all choices, with the original masks unchanged. This
proves the operator estimate on superpositions.

For the probability bound fix the order of the lower tableau
and shuffle it with the top row. Unconditionally the prefix
defect has hypergeometric mean $(K-h)d/(k-h)$ between
$K/(32s)$ and $64K/s$. The validity event has probability
at least $1-d/(k-h-d+1)>1/2$, since every binary ballot
shuffle keeping the top count at least the entire lower
count is valid. The two usual sampling tails thus increase
by a factor at most two on conditioning. This argument applies
to every lower order. The same band contains all global
defects at $K=k$ on the good sector.

## 3. Normalize the fused determinant

In local formulas use $K$ in place of $k$ and write
$\lambda,\alpha,\beta$ for the local labels. For any relevant
box $x$ set
$$
 u_x=\frac{K+h-c(x)}{K+b},\qquad
 G_K=s^{-1/2}\prod_{\gamma\in(\alpha,\beta)}
                     \prod_{x\in\gamma/\lambda}\sqrt{u_x}.
$$
Write $F_h$ for the inverse diagonal Gram square root of
[the determinant](merge-determinant.md#1-statement). The
diagonal input multiplier $\Phi_K=F_h G_K$ simplifies to
$$
 \Phi_K^2=\frac{C_{K+h,K-h}(\lambda)}s\,
                     \frac{(K+h)_{2h}}{(K+b)^{2h}} .            \tag{2}
$$
Here $(t)_j$ is falling and $C_{z,n}(\lambda)=
\prod_{i\ge1}(z+i)/(z+i-\lambda_i)$. On (1) this is bounded
above by an absolute constant. The first factor of the
content product is comparable to $s$, while the remaining
factors multiply to at most $e^2$. The falling ratio is at
most one. At global $K=k$ it is bounded below by a positive
constant since $k\gg B^2$. Thus on the good global sector
$U_k\Phi_k$ has polar $U_k$ and a constant singular gap.
Evaluate (2) by sums of logarithms on the labels in §1.

Let $P$ cut off output hole counts above $R_0$, and let
$Q_K$ select (1) and $h\le b$. The actual node is
$$
                         V_K=P U_K\Phi_K Q_K .                  \tag{3}
$$
This has constant block normalization. We analyze $P U_K\Phi_K$
on all $h\le b$ before restricting (1).

**Path expansion for analysis.** Choose an intermediate hole
count $0\le j\le h$, put $c=h-j$, and sum all ways to add
$c$ disjoint edges among the old holes. Apply the factor
$G_K$ before adding. On the $c$ added slots apply the multiplier
$$
       \sqrt{(K-j)_c}\,(K+b)^{-c}\prod_{x\in\mu/\lambda}u_x^{-1},    \tag{4}
$$
where $\mu$ is the intermediate internal shape. Finally for
$r\ge j$ delete $r-j$ edges, each possible deletion with
coefficient $(-1)^{r-j}/\sqrt{(K-j)_{r-j}}$. Keep $r\le R_0$.
Sum over $j$. This is exactly the upper determinant expansion
$E T^{\mathsf T}\Phi_K$ restricted to the indicated ranks.
Indeed raw additions have coefficient
$\sqrt{(K-j)_c}\,B(\mu,\lambda)$ by the deletion calculation.
Equation (4) supplies one more such square root and the content
denominator of (5) in the determinant, and $G_K$ is the
remaining normalization.

For clarity, place the occupied edges in common slots and
order the two hole sets separately. The input factors use
the Jucys–Murphy sums of swaps on the last $h$ slots on each
side, as in the [mask Gram](merge-fixed.md#2-gram-of-the-mask-intertwiner).
For additions, first choose the $c$ new endpoints on each side.
Sum all bijections on them. For each such pair of endpoint sets
this appends a symmetric permutation to the old matching. On
one side of this extended permutation use the last $c$ JM
elements with the old occupied slots first. Only $\mu/\lambda$
horizontal occurs and the symmetric product in (4) has exactly
the stated eigenvalue. In detail, fix the source order and
let a slot permutation act on the target labels. On the
extended permutation this is right multiplication in that
source order. The old right type is $\lambda$ and the
new right type is trivial by the sum over bijections. The
multiplier preserves this restriction, while the full
intermediate type $\mu$ resolves it by Pieri. Then forget
the old and new distinctions
by summation. The orders within each slot group are immaterial
because each product is symmetric in its own strip variables.
This realization will also apply to symmetric polynomials in
place of the factors.

**Global output tail.** In every term on good input, $\mu$
contains $\lambda$ with at most $b$ extra boxes. Its defect is
at least $k/(16s)$ and $(k-j)/(k-j+1-\mu_1)=O(s)$. With the
old $j$ holes distinguished on both sides the deletion is the
complete-column deletion on $k-j$ letters. By the
[complete-column tail](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
the norm above $R_0$ is at most
$O(\sqrt{s}\exp(-c'(R_0-b)/s))$. Forgetting distinctions
costs at most $\binom rj\le k^b$. Additions, input multipliers
and all slot operations before deletion have crude norms at
most $k^{O(B)}$ by counting the choices and using $u_x^{-1}
\le 2k$ on actual spectra. The polynomial number of ranks is
absorbed here too. Taking $C_0$ sufficiently large gives global
tail error below $(\epsilon/(k+2))^{10}$. No local output
tail estimate is required because (3) implements the projected
block directly.

## 4. A polynomial proxy of small total degree

On (1) every $u_x$ in the three strips in $G_K$ and (4) lies in
$$
              [1/(128s),512/s]\ \cup\ [1/2,2] .               \tag{5}
$$
For the first row use $K-h-\lambda_1=d'$ and $d'\gg b$.
For any lower row the content is at most $d'+b$ and at least
$-(d'+b)$ up to an additive one. The argument applies also
to the intermediate shape, which adds at most $b$ boxes.

We replace the product of the $\sqrt{u_x}$ and $u_x^{-1}$
factors in each term by a single symmetric polynomial within
each of the three groups of variables. It has total degree
less than $M-b$, absolute error at most $\exp(-C_3 BL)$ on
(5), and magnitude at most $\exp(C_4 B L^2)$ on the entire
cube $[0,3]$. Here $C_3$ can be any prescribed large constant,
then $C_1,C_4$ are sufficiently large. Coefficients depend
on $h,j,s,k,b,\epsilon$ and are independent of $K$.

Here are details of the degree estimate. Construct a degree
$O(L)$ polynomial $q$ approximating $u^{-1/2}$ to relative
error $1/100$ on (5). Use fixed polynomials on the two
constant intervals, scaling the small one as $\sqrt{s}\,q_0(su)$.
They exist by truncating the binomial series about the midpoint
of each interval. Blend them by a binomial majority polynomial
in $u/3$, with threshold between $512/(3s)$ and $1/6$.
The exponential tail beats the fixed polynomial growth in
$s\le k$ on the wrong interval. This gives $|q|\le\exp(O(L))$
on $[0,3]$ and $|1-u q^2|\le1/16$ on (5).

Use the identities
$$
   \sqrt u=(u q)(1-(1-uq^2))^{-1/2},\qquad
   u^{-1}=q^2(1-(1-uq^2))^{-1}
$$
where $q>0$ on the two bands. Truncate the multiplied binomial
series at **total** series order $m=C_5 BL$ across all
$\le3b$ boxes. The tail in absolute value before the leading
products is bounded by $2^{-m}(1-2/16)^{-3b}$ by doubling
all series variables. The leading products are bounded by
$\exp(O(BL))$. This gives the desired accuracy and degree,
and the full-cube bound follows by the same monomial count
with at most $\exp(O(L))$ per factor. The polynomial is an
analysis tool, so its coefficients are never synthesized.

Call the resulting map $\widehat V_K$, retaining $P$ and the
input restriction $h\le b$ but dropping the defect test.
On the band (1) it differs from (3) by at most
$(\epsilon/(k+2))^{10}$. To see the operator estimate, fix
the old masks and the newly chosen endpoint sets before
forgetting them. The three strip operators admit the indicated
joint spectral calculation on the intervening types. More
explicitly, the uniform addition with its old/new flags
preserves $\lambda$ on the old slots, while the input
multipliers are scalar on $(\lambda,\alpha,\beta)$. The
added-slot symmetric multiplier commutes with permutations
of the old slots and acts by the strip contents. Equivalently,
one can first decompose at fixed marked types and then use
(4) entrywise on the possible $\mu/\lambda$. There are at
most $k^{O(B)}$ such choices **per row and per column**, by
adding or deleting at most $b$ boxes in specified rows.
The same sparse bound applies before the final deletion,
whose whole norm is at most $(k+1)k^b$ by distinguishing the
old holes. Thus the losses are $\exp(O(BL))$. On arbitrary
inputs $\|\widehat V_K\|\le\exp(O(BL^2))$ by the full-cube
bound and the same argument. All slot spectra in use give
$u_x\in[0,3]$.

Consequently on the good global sector
$$
              [V_K]_K=[\widehat V_K]_K+O((\epsilon/(k+2))^9)
                                                                  \tag{6}
$$
in norm, since the norm of the omitted local component is
$O(\exp(-c K/(2s)))$. Choose $C_2$ large after all proxy
constants. At $K=k$ the band contains the whole good input.

## 5. Why the whole sandwich interpolates

Put $x=1/(K+b)$. The **matrix** $[\widehat V_K]_K$ is a
polynomial in $x$ of degree less than $M$ on all integer
node sizes and at $k$. To prove this, expand the three
symmetric polynomials in slots. Each factor $u$ is
$1+(h-b)x-xJ$ in terms of its JM element $J$. A term with
$v$ powers of $x$ thus contains at most $v$ actual swaps.
Each swap involves a hole slot or a new slot and at most one
original occupied slot. Swaps permute endpoint labels in the
slots. Choose the added edges by the hole slots **after** the
first two groups of swaps, and delete by slot number after
the remaining swaps. Permuting the names of the old slots
on both sides does not affect the sum. This description
may use any common ordering of the old edges and any
independent initial hole orders.

Fix $h,j,r$ and a term including its slot choices. Of the
$c=h-j$ new slots let $a$ be deleted. There are $r-j-a$
deleted old slots. Let $u$ count distinct *surviving* old
slots touched by any swap, on either side, so $u\le v$.
Exactly $t=r-j-a+u$ old slots must avoid the exterior.
An exterior avoiding these gives the same output. Denote
$q=h+t-r=c-a+u$, so $0\le q\le c+v$. The factor from the
two uniform subsets and the normalized deletion is
$$
 \begin{aligned}
 &\frac{\binom{k-h-t}{k-K}}
 {\sqrt{\binom{k-h}{k-K}\binom{k-r}{k-K}}}
 \ \frac1{\sqrt{(K-j)_{r-j}}}\\
 &\qquad =
 \sqrt{\frac{(k-r)!}{(k-h)!}}\,
 \frac{(K-r)_q}{(k-r)_q}\,
 \frac{1}{\sqrt{(K-j)_c}} .                                    \tag{7}
 \end{aligned}
$$
The final denominator is canceled by the **other**
$\sqrt{(K-j)_c}$ from the triangular factor. Specifically
$(T^{\mathsf T}\Phi_K)_{\mu\lambda}$ in raw addition coordinates
has coefficient (4) times $G_K$.
This follows since the numerator of the determinant's (5)
at balance is $(K-j)_c$, while raw addition already supplies
one square root. The remaining $K$-dependence of the term
is $x^{c+v}(K-r)_q$, a polynomial of degree at most $c+v<M$
because $q\le c+v$ and $K=x^{-1}-b$. This calculation counts
all coincidences of swap partners and all possible subsequent
deletions of the added edges. For a nonexistent choice of
exterior the falling numerator is zero. Terms globally
impossible are omitted from the start.

The interpolation nodes in the scaled variable $Rx$ round
$(i-1/2)^2$ down by at most $(i-1/2)^4/R$. The evaluation point
$R/(k+b)$ lies to the left of them. Before rounding the
absolute Lagrange weight at zero is
$$
 \frac{2}{i-1/2}\frac{\prod_{j=1}^M(j-1/2)^2}
                          {(M-i)!(M+i-1)!}
 \le\frac{2}{i-1/2}.
$$
Indeed $(1-1/(2j))^2\le j/(j+1)$ and the factorial denominator
is smallest at $i=1$. Rounding never enlarges a numerator
beyond its bound at zero. Each difference of nodes loses at
most a fraction $M^3/(R|j-i|)$ using the one-sided errors.
Thus the product of reciprocal losses is bounded by
$\exp(O(M^3(1+\log M)/R))=O(1)$. The total absolute weight is
$O(\log(M+1))$ independently of $s$.

## 6. Circuit cost and scope

Prepare a signed linear combination of the **actual** blocks
$[V_{K_i}]_{K_i}$ with these real Lagrange weights. They can
be computed by sums of logarithms on nonzero rational factors
with polynomially bounded bit lengths, using $O(M^2)$
arithmetic operations. At the fixed global size $k$ the
sandwich has empty exterior. Equations (6)–(7) and the output
tail show that the combined block, up to its polylogarithmic
normalization, approximates $U_k\Phi_k$ on the entire good
sector. The $h$ labels need no range tests or later erasure
because every node implements the complete direct sum on
the promised input ranks. In particular the choice of $K_i$
is shared across them.

On $h\le b$ each ideal node block intertwines the two marked
actions. The selection and unpreparation sum uniformly over
exteriors and the local band restriction is invariant under
both local marked actions. Consequently both the block and
its adjoint preserve global marked types. Use singular vector
transformation with an inverse-polylogarithmic cutoff to
extract the polar on the good marked types, using the gap
from (2). On these types polar perturbation is polynomial in
the inverse gap by the inverse square root formula. The
implemented blocks may take smaller inverse polynomial
precision by telescoping, comparing with the ideal equivariant
ones. The bad scale contribution costs at most twice its
amplitude. Undo the scale test on the output because every
good branch has the same ideal polar $U_k$. This works on
coherent superpositions of the marked types.

The local defect cap is $\widetilde O(B^3)$ for every node.
A single multiplexed block costs $\widetilde O(k B^3)$ by
§1, using the maximum padded size and defect over the nodes,
plus the sort and subset operations. In the padded hook
recursion a subproblem of capacity $n$ with actual size
$t\le n$ has two children of actual sizes
$\lfloor t/2\rfloor,\lceil t/2\rceil$, each fitting capacity
$\lceil n/2\rceil$. Per-level capacities sum to $O(k)$.
Inactive letters use controlled skips in each strip stream.
The coefficient arithmetic also fits the bound. The number
of block calls is polylogarithmic. Finally the signed flow's
orbit conversions and parity twists cost $\widetilde O(k)$.
The small-scale and direct global cases have the same or
smaller total cost.

The [reference checks](../../../tests/test_merge_subsets.py)
compare the normalized expansion, the two-sided slot count
and the positive local polar with small exact or dense
calculations. They also interpolate an entire column with
three JM factors, one addition and zero, one or two deletions.
The approximation and gate estimates are
analytical. With order-$k$ initial holes the subset bound
provides no saving. Reducing the local defect requirement,
or finding a cheaper local transform at large defect, remains
necessary for this route to reach unrestricted balance.
