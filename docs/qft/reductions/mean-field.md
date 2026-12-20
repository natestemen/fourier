# Coherent random partitions for a short dense evolution

The [shared partition extension](shared-partition.md) covers a
larger interaction budget, time dependence and growing arity.
It uses the cancellation in §2 below.

Consider $n$ labeled sites, each holding $O(\log n)$ bits. For
fixed $R$, let $H_e$ be a skew-Hermitian operator on each nonempty subset
$e$ of at most $R$ sites, extended by identity on the other sites.
Write $(a)_k=a(a-1)\cdots(a-k+1)$ here, with $(a)_0=1$.
Suppose that for $r=|e|\ge1$ the operator
$$
              \frac{(n-1)_{r-1}}{\eta}H_e
$$
is available as the clean corner of a unitary at polylogarithmic
cost in size and inverse error, given the site names and the
$r$ records together in increasing name order, independent of
their temporary slots. There is no free access to a large table.
The bound $\eta$ is public. Common parameters can be in an
unchanged quantum register with efficient arithmetic.

**Claim.** For any fixed $\delta>0$ and $C$, if
$\eta\le C n^{-\delta}$, then
$$
                    \exp\left(\sum_e H_e\right)
$$
has a clean bounded-arity circuit costing
$n\,\operatorname{poly}_{R,\delta,C}(\log((n+2)/\epsilon))$
gates at operator error $\epsilon$. The same bound holds with
controls and in reverse. The logarithm's degree can depend on
$\delta$. The termwise norm sum can be of order $n^{1-\delta}$.

For example the signed swap tangent $A$ in the
[Hecke interpolation](hecke-barrier.md#2-the-derivative-on-the-actual-permutation-register)
has terms of norm $1/2$. On a pair of distinct values its
normalized term is a signed exchange, and we can set it to
zero on a tie. This gives a quasilinear implementation of
$e^{tA}$ up to $|t|\le C n^{-1-\delta}$. Already at
$|t|\le c n^{-3/2}$ this makes the entire relative transform in
[§5 of that argument](hecke-barrier.md#5-a-wider-interval-by-removing-the-first-derivative)
quasilinear. The higher order application needs more than just
the tangent. This lemma does not prepare an absolute Fourier frame.

## 1. An averaged product with a small differential error

Pad to a power of two with zero terms on any extra site. Increase
$\eta$ by a constant depending on $R$ to compensate for the
denominator change. Use $n$ for this padded length. At a node
with $d$ sites use the inherited normalized local blocks $B_e$ on
the original names and generator
$$
       H=\sum_{e\subseteq[d]} a_{d,|e|}B_e,\qquad
       a_{d,r}=\eta/(d-1)_{r-1} .
$$
All sums omit the empty set. At a nonleaf node take $b\mid d$,
$2R\le b\le d$. Put the $d$ site names into uniformly random
numbered slots in blocks of $b$ slots. Write $\pi$ for the
assignment. Let $K_\pi$ be the sum of generators of the child
blocks, using the same rule with $b$ in place of $d$. Then
$\mathbb E K_\pi=H$ because an $r$-set is together with probability
$(b-1)_{r-1}/(d-1)_{r-1}$. The evolution $U_\pi(s)=e^{sK_\pi}$
is a product of disjoint child evolutions.

For $0\le s\le1$ put $Y(s)=\mathbb E U_\pi(s)$. For each $e$,
write $\mathbb E_e$ for conditioning on $e$ being together.
Then
$$
 D(s)=Y'(s)-HY(s)
     =\sum_e a_{d,|e|}B_e(\mathbb E_e-\mathbb E)U_\pi(s).       \tag{1}
$$
The key bound is an implementation by linear combination of
contractions of total absolute weight
$$
                 \boxed{\quad O_R(d\eta^2/b).\quad}             \tag{2}
$$
It applies for $\eta$ below a sufficiently small constant and is
uniform in $s$. Only a polylogarithmic number of products and
child layers is needed on a selected branch to reach the desired
accuracy. No inverse of $Y$ is used.

To see why conditioning is local, choose the first name of $e$
as anchor. Given its slot, choose distinct ordered destination
slots for the remaining names uniformly among the other $b-1$
slots in that block, independently of the assignment. Move the
names to those slots in order by swaps. This gives precisely
the conditional distribution, since for each fixed list of
destinations the remaining bijection is uniform. Telescope the
change of $U_\pi$ over at most $R-1$ swaps. Reveal all names
and slots touched by this procedure, including the original
locations of the names of $e$ and the occupants of the destination
slots. There are at most $2R$ such names. On the unrevealed slots
the bijection is still uniform.

## 2. Cancelling the contributions with just one marked site

Here is the estimate for each telescoped difference. Mark $l$
names and their $l$ slots. A list of layers can assign the marked
names to their slots differently in each layer. Unmarked names
use a **common uniform bijection** to the remaining slots in
every layer. Consider two products of the same form
$$
       B^{(0)} U_{\pi_1}(s_1) B^{(1)}
           \cdots U_{\pi_j}(s_j) B^{(j)},\qquad
                    \sum_i s_i\le 1.
$$
All $s_i$ are nonnegative. The inserted contractions are fixed
given the marked information, identical on both sides and
independent of the free bijection. The two products differ in
that **in each layer** the two assignments are identical or
differ by a transposition of marked names. The transposition may
depend on the layer. Take the difference of the products averaged
over the free bijection.

One expansion produces terminal terms of total weight at most
$C_R l\eta/b$ and further differences of this same form with
total weight at most $C_R\eta$, at most $l+2R$ marked sites
and at most one more layer per product. To prove it, telescope
over the layers. For a changed layer with assignments $+$ and
$-$ and duration $s_i$ use
$$
 U_+(s_i)-U_-(s_i)=s_i\int_0^1
       U_+((1-v)s_i)(K_+-K_-)U_-(v s_i)\,dv .                \tag{3}
$$
Thus the layer sum has weight at most one. It suffices to
handle the inserted generator difference. The surrounding
product, including both displayed fragments, is common to the
two terms in that difference for a given free bijection.

* Subsets containing neither of the moved names cancel. Unary
  terms cancel too. In each assignment count sets containing a
  moved name and at least one other marked name. Choose one
  moved name, one other mark in its block, then $r-2$ slots in
  that block. This costs at most
  $4l\sum_{r=2}^R a_{b,r}(b-2)_{r-2}=O_R(l\eta/b)$ including
  both assignments. Use a canonical order or reject duplicate
  descriptions. These are terminal terms.
* For a set meeting the marks just at a particular moved name
  $i_0$, let $k=r-1$, and let $f_\pm$ count free slots in
  the block of $i_0$ in the two assignments. Average over one
  ordered uniform $k$-tuple of distinct unmarked names. If
  fewer than $k$ exist the contribution is zero. On side
  $\pm$ assign the tuple uniformly to distinct free slots of
  that block and average the remaining bijection uniformly.
  The resulting weight on this side is
  $$
                    w_\pm=\frac{\eta(f_\pm)_k}{k!(b-1)_k}.
  $$
  This follows by counting the possible partner slots, with
  $k!$ descriptions of each subset. Use zero if $f_\pm<k$.
  The excess on the heavier side is terminal. It is
  $O_R(l\eta/b)$ since $|f_+-f_-|\le l$ and changing one
  available slot changes $(f)_k$ by at most $k(b-1)_{k-1}$.
* For the common weight $\min(w_+,w_-)$ the inserted $B_e$
  is now the **same** on both sides, since its logical site
  names are the same. Couple the placements of the chosen
  tuple. Sample both ordered slot lists and start with a
  uniform extension of the first placement. Send it to the
  second placement by at most $k$ slot transpositions, moving
  each tuple member in turn. This gives a uniform extension
  of the second placement, even if the slot lists overlap,
  since the permutation of slots is fixed by the lists.
  These changes of free slots are made simultaneously in
  **every** layer, with all previously marked assignments kept
  as they were in the common surrounding product. Telescope
  over the transpositions. Reveal the occupants of the two
  lists and mark their union. The other slots remain uniformly
  filled, and each difference satisfies the induction condition.
  The contractions, including $B_e$, stay fixed during this
  telescoping. The weight is at most $k\eta/k!$ per moved
  name and arity. There are at most two moved names.

The cancellation in the last step uses the average. A bound on
one sample of $K_+-K_-$ would lose the factor $1/b$.

Starting with at most $2R$ marks, terminate the expansion after
$L$ stages, dropping continuing differences. The total weight
of retained terms is bounded by
$$
             \frac{C'_R\eta}{b}
              \sum_{j\ge0}(j+1)(C_R\eta)^j=O_R(\eta/b).
$$
The dropped operator norm is at most $2(C_R\eta)^L$ per initial
difference. Since $\sum_e a_{d,|e|}\le R d\eta$, this proves
(2) and gives error at most $O_R(d\eta(C_R\eta)^L)$ in (1).
In particular $L=O_R(\log((n+2)/\xi))$ suffices at local
precision $\xi$.

## 3. From the differential error to the unitary

Write $V(s)=e^{sH}$. Integrating (1) gives
$$
              V(s)=Y(s)-\int_0^s V(s-u)D(u)\,du .
$$
Iterate this equation. The term of order $j$ uses one $Y$ and
$j$ ordered $D$ factors, integrated over nonnegative durations
of sum at most $s$, with the leftover time used by $Y$.
The sign is $(-1)^j$. One can simply draw $j$ independent
uniforms in $[0,1]$ and reject a sum larger than $s$, without
needing normalized simplex integrals. Each $Y$ has weight one.
Choose $b$ so the bound (2), including sampling overheads, is
at most $1/8$. The sum of the resulting geometric weight bounds
is at most $8/7$. Dropping orders above $O(\log(2/\xi))$
gives error $O(\xi)$ by the integral formula with a final
unitary $V$. Replacing $D$ by a uniform $\xi$ approximation
costs $O(\xi)$ in the series by telescoping and the same
geometric bound.

Prepare the product selectors coherently, apply the selected
products and unprepare the selectors, retaining separate success
flags for all matrix corners. Pad the total weight to two with
zero blocks. At exact target corner $V/2$, a single oblivious
amplification gives $3(V/2)-4(V/2)(V/2)^\dagger(V/2)=V$.
For operator error $O(\xi)$ in the corner the polynomial changes
by $O(\xi)$, so the clean vector error including leakage is
$O(\sqrt{\xi})$. This uses unitarity of the full circuit and
comparison with a unit vector in its success space. No success
test uses a group representation label.

## 4. Gates, uniform selection and recursion

All sampling statements above can be used as coherent selection
rules. Here are details of their cost and normalizations.

1. To choose the initial set, use the weights
   $\binom{d}r a_{d,r}=d\eta/r!$ and rank a uniform subset of
   fixed size. The initial telescope uses $R$ padded choices.
   At depth $j$ of §2 use the public mark bound $2R(j+1)$.
   For terminal choices with two marks, choose the moved name
   and one other mark from padded lists, check the common block
   and sample the remaining distinct slots. Reject orderings
   other than the canonical description. For one-mark choices
   the counts $f_\pm$ are obtained from the marked lists. The
   excess and common weights are elementary rational multiples
   of $\eta$. Attenuate with a success flag by the ratio to
   their stated bounds, including padding for the choice of
   moved name and arity. A zero ratio gives a zero block.
   Use $\sqrt{s_i}$ as the amplitude for picking layer $i$,
   filling any probability deficit with a zero block. In
   contrast, a ratio used to attenuate a selected corner is
   itself a flag amplitude. The transposition telescope
   has at most $R$ terms. Thus one can sample the stopping depth
   with weights proportional to $(j+1)(C_R\eta)^j$ up to the
   cutoff. All constants can be enlarged as functions of $R$
   only. For instance a common $10^4(R+1)^5$ suffices for each
   one-step choice bound before summing the series.
2. Conditional uniform assignments need only lists of polynomial
   length in the truncation order and one final uniform
   permutation on the remaining names. Reveal marks by sampling
   without replacement and keep the sampling tape until reversal.
   For each selected layer route the site records by their
   assignment, execute the disjoint child circuits and route
   back. Keep the original name with each record, even while
   its value changes. Both routing and inverse routing are
   reversible sorts. Selecting an inserted $B_e$ on arbitrary
   named records can use a scan. The per-layer overhead including
   [uniform permutation preparation](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
   is $\widetilde O(d)$. Unused slots in a selected product are
   identities. If several child gates need the same classical
   controls, copy in the computational basis and reverse the
   copies after use. All products have polylogarithmic length.
3. Use dyadic grid points in (3) and the simplex formula.
   All durations are at most one. A product with $L'$ fragments
   has Lipschitz bound polynomial in $n,L'$ for its time
   parameters, since every generator norm is at most $R n\eta$
   and all exact evolutions are unitary. Equivalently one can
   bound the discretization before expanding the telescope,
   using (1) and the derivative bound $O_R((1+n\eta)^2)$ for
   $D$. In (3) discretize the single integral at each step
   before expanding the new differences. Each step's integrated
   remainder is bounded by the mesh times a polynomial in $n,L$
   before summing with the geometric continuing weights.
   For a simplex cutoff, rounding a tuple of length $j$ moves
   the sum by at most $j$ mesh widths, and its continuous
   density is at most one by conditioning on one uniform.
   No loop over grid points is used. Polynomially small meshes
   in $\xi/n$ and polylogarithmic bit lengths therefore suffice.
   Uniform probabilities, arithmetic, amplitudes and synthesized
   rotations can use inverse-polynomial shares of the local error,
   with squared tolerances for square roots near zero. All
   decisions on validity or equality of site names are exact.
4. Fix $0<\alpha<\min(\delta,1)$. At each nonleaf use
   $d/b$ the largest power of two at most
   $\min(n^\alpha,d/(2R))$. Stop on lengths below $4R$.
   For sufficiently large $n$ the continuing ratio $C_R\eta$
   is below $1/2$, the bound in (2) is below $1/8$, and the
   depth is $O(1/\alpha)$ because the same global $n^\alpha$
   is used at all levels. Leaves have constant size, constant
   weight and a truncated exponential series with constant
   amplification overhead. Finite exceptional sizes may split
   time into a bounded number of pieces. At every level the
   total length of children per selected layer is their parent's
   length. The circuit uses polylogarithmically many such layers
   per level. Child calls on different selections use the same
   public schedule with coherent controls. Give each child
   an inverse-polynomial share of the parent's squared error.
   A fixed number of levels keeps every precision logarithm
   polynomial in $\log((n+2)/\epsilon)$. Apply the clean hybrid
   on ideal forward products and use the physical inverse in
   amplification. This proves the claim, without random input
   assumptions or a query model for large registers.

The [finite tests](../../../tests/test_mean_field.py) check
conditional sampling, the averaged derivative, the paired and
excess terms for two- and three-site interactions, and the order
of the noncommuting factors in the integral. They use random
local matrices on the one-excitation sector and enumerate small
assignments. They do not synthesize a full circuit.
