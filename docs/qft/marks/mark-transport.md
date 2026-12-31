# A growing arbitrary diagram on one rectangle in each pair

15 December 2026. Write $A=(r^p)$, $L=p+r$, $c=r-p$ and
$m=2pr+k$. Fix $\eta,\theta\vdash k$ of height at most $p$.
Add the parts to the first rows of $A$ coordinatewise. For the
[crossed matrix](../recoupling/square-recoupling.md) take
$$
          (S,\alpha)=(A+\eta,A),\qquad
          (R,\beta)=(A+\theta,A).
$$
The two diagrams can differ. Both incoming and outgoing couplings
may have multiplicities.

**Update.** [Continuous height and skew transport](mark-continuation.md)
replace §6's dense pivots by a different copy convention with
polynomial dependence on $k$ at fixed margins. The older real
convention and its cost are retained below for comparison.

**Circuit claim.** In the real copy convention below the cost is
$$
 \boxed{\displaystyle
   \widetilde O\left((k+1)^{O(1)}p(L+k)
                      +\exp(O(k\log(k+1)))\right).}             \tag{1}
$$
The exponential term is **additive**. For $p=O(r)$ this gives
quasilinear cost for $k=o(\log m/\log\log m)$, and also for a
sufficiently small constant times that scale. A larger transform,
with both external powers left reducible in the path coordinates of
§4, costs just the first term and allows polylogarithmic $k$.
Its output basis mixes external types. Substituting this cheaper
map for a fixed-margin block would omit a basis change.

This is an analytic estimate with small algebraic checks. It uses
the [compact loose-letter circuits](box-walk.md), [shifted
spectral transfers](box-balanced.md) and [rectangular Hahn
circuit](../recoupling/crossed-hahn.md). A single rectangular predecessor
can have [exponentially little weight](strip-gram.md). We
normalize a matrix at **each** added letter. The expensive circuit
never amplifies the product of those weights. For single horizontal
strips the [scalar construction](strip-gram.md) also dispenses
with the exponential term in the fixed-margin basis.

The [single-box companion](mark-companion.md) extends the proof
to a nonrectangular second factor on each side. It includes a
separate construction when the lower half crosses the rectangle.

## 1. A space containing every copy

Use the [paired symmetric tensors](box-decoder.md#1-a-coherent-change-from-corner-labels-to-schur-coordinates).
On either side the alphabet is $W=V_0\oplus V_1$, with both
summands of dimension $p$, and the block group is $G=U(p)\times U(p)$.
Put
$$
 E_j=(\det^r\boxtimes\det^r)\otimes V_0^{\otimes j},\qquad
 \mathcal H_j(T)=\operatorname{Hom}_G(E_j,Q_T(W)).
$$
Use the Hilbert–Schmidt inner product, equivalently unit invariant
tensors with the source dualized. Normalize an isometry on each
irreducible source copy by dividing by the square root of that
copy's dimension. In the [bent coordinates](box-walk.md)
replace the initial single up step at colour zero by $j$ up steps.
The two sides have independent sets of these steps. The paired
Specht vector $\Phi_T$ has norm one. Resolving the $S_j$ action on
the external steps into an irrep and a specified tableau gives the
ordinary crossed map with this irrep added to the rectangle. Indeed
one may decompose the source into orthogonal isometries before the
[normalized placement trace](../recoupling/crossed-hahn.md#2-a-polynomial-identity-for-the-crossed-normalization).
The tableau is a spectator in both frames.

At size $2pr+j$, set
$$
 \gamma_i=T_i-r,\qquad \lambda_i=r-T_{2p+1-i}\quad(1\le i\le p).
$$
The space is nonzero precisely when $T$ has at most $2p$ rows
and $0\le\lambda\subseteq\gamma$. Then, as an $S_j$ module,
$$
 \mathcal H_j(T)\simeq\bigoplus_{\zeta\vdash j}
     \mathbb C^{c^{\gamma}_{\lambda,\zeta}}\otimes[\zeta],
   \qquad \dim\mathcal H_j(T)=f^{\gamma/\lambda}.              \tag{2}
$$
Use real bases throughout. To prove this, $T$ must contain
$A+\zeta$. If $T_{p+1}>r$, separating the upper and lower parts
of $T/(A+\zeta)$ by shifting the top right only drops column
comparisons in the LR rule. The lower diagram fails to fit in
$A$, so even the separated coefficient is zero. Otherwise the
two components already separate. Pairing the lower part with the
upper skew Schur function to obtain $\det^r$ forces its rotated
complement $\lambda$ in $\gamma/\zeta$. This gives (2).

Write $\nu_\mu=(r+\mu_1,\ldots,r+\mu_p,r-\mu_p,\ldots,r-\mu_1)$
for the rectangular-pair total indexed by $\mu\subseteq A$. The
**top paths** from $\nu_\lambda$ to $T$ add in the first $p$ rows.
Their contents are those of $\gamma/\lambda$ translated by $r$.
Write $u=c+d$ for a content, so $d>0$ on top. The top paths split
by last content $u$ into the top paths of each legal $U=T-\square_u$.
Their number is the entire dimension in (2).

## 2. A matrix lower bound at each new letter

Work in the Specht multiplicity space of rectangles $A,B=A$ and
$j$ singleton marks at total $T$. Couple the first $j-1$ marks
to $A$, allowing all shapes $A+\zeta'$ with at most $p$ rows.
Keep every order and copy. With new singleton $x$ put
$$
 X=J_{A,\text{ earlier marks}}(x),\quad Y=J_B(x),\quad
 Z=X+Y-cI,\qquad H=X+pI ,
$$
where $J_D(x)=\sum_{i\in D}(i\,x)$. The old restriction commutes
with both sums. In the order adding $x$ last the space is
$\bigoplus_U\mathcal H_{j-1}(U)$ over all admissible predecessors,
including lower removals. Here $Z=dI$ on the summand for content
$u=c+d$. In the other order, adding $x$ to the old marked factor,
$H$ is zero for row $p+1$, and is $L+\operatorname{ct}(\zeta/\zeta')$
on allowed additions. Its support is exactly $\mathcal H_j(T)$
in this latter coupling. All these identifications are isometric.

Since $Y$ has possible eigenvalues $r,-p$, the operator
$H-Z=rI-Y$ squares to $L(H-Z)$. Hence
$$
 ZH+HZ=Z^2+LZ+H^2-LH,\qquad H^2-LH\succeq-(j-1)H.
$$
Compress to the positive $Z$ summands. The inverse of $M\mapsto DM+MD$
for positive $D$ is the positive map
$N\mapsto\int_0^\infty e^{-tD}N e^{-tD}\,dt$. Apply it with
$D=Z_++(j-1)I/2$ to get
$$
 H_{++}\succeq
      \operatorname{diag}_{d>0}\frac{d(L+d)}{2d+j-1}.
$$
Also $H\preceq Z+LI$. Therefore the square map
$$
 C_T=\sqrt H\,\iota_+ (L+Z_+)^{-1/2}:
      \bigoplus_{u>c}\mathcal H_{j-1}(T-\square_u)
                         \longrightarrow \mathcal H_j(T)
$$
satisfies
$$
                  I/(j+1)\preceq C_T^\dagger C_T\preceq I.    \tag{3}
$$
Here $\iota_+$ includes the top summands. Equation (2) makes
the dimensions equal. A lower bound on each column norm alone
would not control cancellations between copies.

## 3. A scalar spectral law in every multiplicity space

Make a normalized identity pair between a new physical $W$ letter
and its external dual, including **both** colours equally. This
temporarily uses $E_{j-1}\otimes W$ instead of $E_j$. In the bent
paths use a coherent colour bit and an ordinary normalized cup for
that colour. The external tag and the physical colour can subsequently
differ. The seed test undoes the entire cup including the superposition
of tags. It requires no previous transfer.

At fixed old total $U$, let $P_a$ project the new physical letter
and old representation to $U+\square_a$ via the JM sum with **all**
older letters on this side. For the seed isometry $I_0$,
$$
 I_0^\dagger P_a I_0=w_a I,\qquad
 w_a=\frac{\dim Q_{U+\square_a}(2p)}{2p\dim Q_U(2p)}
      =\frac{2p+a}{2p}\frac{\Delta_{U+\square_a}}{\Delta_U}.   \tag{4}
$$
Tracing the identity pair takes the normalized partial trace of the
fundamental CG projector. The result commutes with $U(2p)$ and its
trace fixes the scalar, including on entangled multiplicities.
A forbidden addition has weight zero. The [weighted interlacing
estimate](strip-gram.md#3-a-spectral-estimate-uniform-in-the-rectangle-dimensions)
gives $\sum_{a\ne u}w_a/(a-u)^2\le w_u$.

Apply the [shifted-kernel circuit](box-balanced.md#5-coherent-preparation-without-an-inverse-overlap-penalty)
at target $u$. It implements $P_u I_0/\sqrt{w_u}$. Indeed for
$B_s=(J-u)\otimes Z_{\rm Pauli}+sI\otimes X_{\rm Pauli}$ the
normalized frames of $B_s^{-1}(I_0\otimes|0\rangle)$ have positive
scalar cross-Grams by (4). The first overlap is at least $1/\sqrt2$,
each dyadic step at least $1/2$, and the endpoint overlap at least
$1/\sqrt2$. The polar transfers preserve every vector in these frames,
including its phase. The other side and loose letters outside the
current prefix are spectators. No register for $U$ is required.

Now select the **external** new tag zero. On a transition
$\zeta'\nearrow\zeta$ of the marked factor put
$\rho'=A+\zeta'$, $\rho=A+\zeta$ and $x_0=\operatorname{ct}(\rho/\rho')$.
Before normalizing by (4) the coefficient is the ordinary Specht
recoupling times
$$
 \sqrt{\frac{\dim Q_\rho(p)}{2p\dim Q_{\rho'}(p)}}
 \sqrt{\frac{\Delta_T\Delta_{\rho'}}{\Delta_U\Delta_\rho}}
       =\sqrt{\frac{p+x_0}{2p}\frac{\Delta_T}{\Delta_U}} .
$$
The first factor is the normalized invariant tensor restricted to
one orthogonal fundamental summand. The second is the
[one-letter placement trace](box-balanced.md#2-asymmetric-exposure).
Dividing by $\sqrt{w_u}$ gives $\sqrt{(p+x_0)/(2p+u)}$.
Since $2p+u=L+d$, this is precisely the $u$ column block of $C_T$.
The unused colour was important for the scalar law during transfer.

## 4. Two independent top words, one common physical path

For a fixed skew diagram, every legal content word is connected to
every other by swapping neighbours with content gap greater than one.
Indeed the orders are linear extensions, and a reversible adjacent
pair of boxes is incomparable, hence has gap at least two. Conversely
a comparable adjacent pair in a linear extension is a cover, with gap
one. Occurrences on the same diagonal have a forced order. The
canonical word is the lexicographically first extension. From any word,
choose the least remaining letter having no earlier remaining letter
within distance one, then repeat. This is the lexicographic sort of the
partial order generated by the noncommuting pairs. It uses only the
word and works with repeated contents.

At each prefix an ordinary input word can be encoded reversibly by
the canonical word and a stack specifying which possible last letter
was used, then which last letter of the smaller class, and so on.
A possible last occurrence has no later letter within distance one.
Delete it and canonicalize the rest. All candidates and the moves
between representatives are computable in $\operatorname{poly}(k)$
word operations. Two words in the same class share the canonical
word but have independent stacks.

Given $T$ and two top words, trade $T$ for $\nu_\lambda$ and keep
only one canonical word and the two stacks. Adding at these contents
uniquely recovers $T$. Apply the inverse rectangular Hahn transform to
$\nu_\lambda$. This leaves the old paired state in corner coordinates
with one rectangular line on each side and **no** explicit shape
register for the old total.

Grow the first side from $j=1$ to $k$, then the other side independently.
The $j$-letter canonical word is known from the final word and the
still unused choices above $j$. Denote the total of this prefix by
$T_j$ for the proof alone. Take the following projected unitary at
this step.

1. The next stack entry specifies $u$. The incoming physical prefix
   has the canonical order for the word with $u$ deleted and carries
   an arbitrary vector of $\mathcal H_{j-1}(T_j-\square_u)$.
   Implement §3 with that target and flag the external colour test.
2. The physical prefix now has $u$ last. Move it into the common
   canonical order by adjacent interchanges. To change the physical
   embedding from one order to its neighbour, sandwich a physical
   swap between the two ordered JM projectors. Its compression is
   $\sqrt{1-1/(u-v)^2}\,I\ge\sqrt3\,I/2$ in the Young convention.
   Take its polar **at each interchange**. This gives the identity on
   the total representation in the new path, even on arbitrary copies.
   The projectors use direct JM readings, so this step never invokes
   a previous reorder.
3. Erase the choice coherently against a uniform vector on $j$
   padded positions. All temporary routing and choice data are undone
   before this projection using the choice, the common word and the
   remaining stack. The block on the specified source is
   $C_{T_j}/\sqrt j$. Take its polar by [singular vector
   transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
   at a public cutoff below $1/\sqrt{j(j+1)}$ by (3).

For the last polar, the source predicate checks a legal choice,
zero work, the shorter external colour layout and the shorter
canonical JM path with that choice deleted. It acts on the whole
previous multiplicity space. The destination checks zero flags,
the new layout and the canonical JM path. The rectangular starting
total and the other side are invariant sectors throughout. Inside
each used sector these predicates pick the full spaces in (3).
Their direct implementations do not call any preceding polar or
Hahn preparation. Retain the undecoded later choices as controls.
Every step consequently consumes one choice with unit ideal amplitude.
The real unitary from top words to $\mathcal H_j$ obtained by
this recursion will be denoted $V_j$. The two physical paths now
coincide, while their two vectors in $\mathcal H_k(T)$ are independent.

## 5. Restoring the symmetric pairs and clearing their schedule

First join the loose pairs, in the common path order, to the symmetric
word. Suppose the new total is $D$ on both sides and its size is $N$.
Before joining, decomposition under the full two unitary groups gives
a shared predecessor $U$ and the two fundamental embeddings. On the
equal-total sector the symmetrizer is identity on both carrier factors
times the projector onto
$$
      |s_D\rangle=\sum_{U\nearrow D}\sqrt{d_U/d_D}\,|U\rangle ,
$$
where $d$ denotes Specht dimension. This is restriction of the paired
Specht vector in the common real gauge. The new left JM sum is
diagonal with the removed content as eigenvalue. These facts hold
after taking the block-group invariants with any future loose legs.

For the down probabilities $b_u=d_{D-\square_u}/d_D$ one has
$$
       \sum_{v\ne u} b_v/(u-v)^2\le b_u-1/N.
$$
Indeed if $F$ is the addable-content rational function of
[the interlacing argument](box-balanced.md#4-a-spectral-estimate-at-each-requested-content),
then $(z-1/F(z))/N=\sum b_v/(z-v)$ by residues of the hook
formula and the expansion at infinity. Logarithmically differentiate
$-(z-u)/F(z)$ twice at $u$. Its value is $N b_u$ and the
second derivative is at least $-2N b_u$ by alternating distances
starting with an addable content on each side. The term $z(z-u)$
contributes another $2$ to the second derivative. This proves the
bound. Hence the **inverse** shifted-kernel transfer from the
specified path to the symmetrized pair has constant overlap at its
last scale. The seed projector is computed by inverse paired
exposure, testing its clean image, and re-exposing. It needs only
the current pair. No product of the ratios $d_U/d_D$ is paid.

One record remains, the ordered canonical word. To clear it perform
a temporary asymmetric peeling on the resulting paired state. At
each step expose a pair, require left physical colour zero, and
contract the new left letter against the last external dual by the
inverse normalized $p$-cup. Keep its right half. In the above
$\rho'\nearrow\rho$ channels the coefficient is the Specht
recoupling times
$$
 \sqrt{\frac{d_U}{d_T}}
 \sqrt{\frac{\dim Q_\rho(p)}{p\dim Q_{\rho'}(p)}}
 \sqrt{\frac{\Delta_T\Delta_{\rho'}}{\Delta_U\Delta_\rho}}
       =\sqrt{\frac{p+x_0}{Np}} .
$$
Here $T$ denotes the total at this peel, of size $N$. For each old
external path, recoupling over **all** predecessors is an isometry
on the allowed new summands. Different old paths are orthogonal,
and the right inverse CG embeddings separate totals. This remains
true with earlier right letters present. The singular values are
therefore at least $\sqrt{r/(Np)}$. Take each peel's polar
separately at cost $O(\sqrt{Np/r})$ calls up to logarithms.
Only local validity and cup tests are used.

Read all right JM contents on the exposed path. Any possible old
rectangular total is $\nu_\mu$ with $\lambda\subseteq\mu\subseteq\gamma$.
The positive shifted letters $u-c>0$ add from $\mu$ to $\gamma$,
and the negative ones remove from $\mu$ to $\lambda$ in the
reflected bottom rows. Reverse the latter subsequence, reflect each
$u$ to $2c-u$ and prepend it to the positive subsequence. This gives
a legal top word from $\lambda$ to $\gamma$. Canonicalize it, subtract
the stored schedule, undo the calculation and readouts, and reverse
the peeling. The calculated canonical word is independent of the
exposed branch. A sorted histogram alone could lose the order of
neighbouring contents. This completes cleanup on both copies.

## 6. Recovering ordinary external types and LR copies

The local polars in §4 choose coordinates on the **whole** source
power. They do not in general intertwine the ordinary adjacent
generators on top words. For example at $p=r=2$, $T=(5,4,2)$,
the last generator has intertwining defect about $0.00598$ in
operator norm. One must compute the actual representation in
these coordinates. The following auxiliary calculation takes place
before erasing $T$, outside the spectral transfers.

### A finite model independent of the large Specht dimensions

At fixed $T$ take all paths from **all** rectangular predecessors
$\nu_\mu$ to $T$. Each content word determines its predecessor by
removing boxes backwards. By §5 these words are obtained from a
top word by cutting it into two pieces, reversing and reflecting
the first, and shuffling the pieces in order. There are at most
$2^k k!$ words. They can be generated by a single initial scan of
$T$ and work exponential only in $k\log(k+1)$. Store just the
nonempty row intervals of $\gamma/\lambda$, with their actual
indices, and reject cuts with $\mu_1>r$. Record whether a candidate
extension past $r$ is possible by testing its changed rows. Empty
intervals require no lookup. The same method works for the incoming
skew intervals after duality. In particular there is no scan of
$p$ rows per generated word.

The adjacent mark swaps $S_i$ are the usual positive off-diagonal
Young matrices on these words. In this frame let
$H_i=p+J_{A,\text{marks before }i}(x_i)$. Then
$$
 H_{i+1}=S_iH_iS_i+S_i,\qquad
 (H_1)_{w,w}=(L+d)/2,\qquad
 (H_1)_{\bar w,w}=\sqrt{L^2-d^2}/2,                            \tag{5}
$$
where $d=w_1-c$ and $\bar w$ reflects the first content about $c$
while fixing the suffix. The last entry is absent at $|d|=L$.
As in the [two-box calculation](box-decoder.md#2-a-common-predecessor-for-both-copies),
interchanging the two rectangles equates the two diagonal
contributions to their sum. Each shifted involution has square
one, and their difference anticommutes with their sum. Thus the
only off-diagonal possibility reflects $d$, with the displayed
magnitude. At fixed first total and fixed suffix there is at most
one line on either side. The recurrence is the ordinary JM identity.

Here is why all the signs in (5) can be positive simultaneously.
The undetermined sign is an edge sign between $\mu$ and
$\mu+\square_i$ inside $A$. It does not depend on a later suffix
by restriction. On a diamond of two independent additions $i,l$
with positive shifted contents $d_i,d_l$, couple to the total
obtained by both top additions from $\nu_\mu$. Compare the
$(+i,+l)$ to $(-i,-l)$ matrix elements of the commuting products
$H_1 H_2$ and $H_2 H_1$. Terms with fewer than two flips vanish.
The former product flips $l$ then $i$, the latter flips $i$ then
$l$. Each includes the same strictly positive swap product
$$
 \sqrt{1-(d_i-d_l)^{-2}}\sqrt{1-(d_i+d_l)^{-2}} .
$$
The flip magnitudes also agree. The two products of edge signs
therefore coincide. Any two growth paths to $\mu$ differ by such
diamonds, so propagating a line sign from the empty diagram gives
the positive gauge. At the original rectangular paired line this
sign occurs twice and cancels. The subsequent calculation of
compressed swaps also cancels a simultaneous line rephasing.

In this auxiliary basis compute $V_j$ as follows. Start at the
one rectangular line. For each top removal append its content to
the columns of the previous $V_{j-1}$ in its own path summand and
divide those columns by $\sqrt{2p+u}$. Multiply the resulting
matrix by $\sqrt{(H_j)_+}$ and take the isometric polar. Here the
positive part only extends the formula off the legal old subspace.
This is exactly §4 in the ordinary Specht coordinates. In particular
the physical canonical path reorder carries the total-identity map,
leaving the Specht overlap coordinates of the new external vector
unchanged. The actual external generators in the circuit's top-word
basis are
$$
                         V_k^\dagger S_i V_k .                  \tag{6}
$$
One may also see this by exchanging two of the external defining
factors before bending. In Schur–Weyl coordinates the exchange
acts by the same two singleton swaps on the marked factor.

### A reproducible copy convention

Take the row-reading tableau of each specified external type.
In (6) form the joint projector onto its JM contents by the
recurrence for successive JM operators and interpolation on
integers between $-k$ and $k$. The rank is the desired LR
multiplicity, computable by rounding the trace. On the corner
side the up-step representation is the ordinary skew Young
action from $a^\vee$ to $b$, $a^\vee_i=r-a_{p+1-i}$. Apply the
same rule there. Negative lower coordinates are allowed, with
a common determinant shift if necessary. Use the real bending
and ordered-corner conventions of [the compact model](box-walk.md).
The unmarked edges are determinant lines.

For a projector of dimension $D$ and rank $h$, select $h$ coordinate
columns by successive approximate maximum residual diagonals,
subtracting each normalized rank-one direction. Use a fixed
deterministic rounding protocol and smallest-index tie break.
Define the exact gauge by the positive polar of the **exact**
selected columns. At each step with nonzero residual rank the
true maximum diagonal is at least $1/D$. Fixed pilot accuracy
giving residual diagonal error below $1/(4D)$ suffices to select
pivots of squared norm at least $1/(2D)$. The Gram determinant
is then at least $(2D)^{-h}$ and the other eigenvalues are at
most one. One explicit precision rule is to recompute the exact
residual formula
$P-P_I(P_I^\dagger P_I)^{-1}P_I^\dagger$ for the selected
columns $P_I$ by successively doubling working precision with
outward error bounds until each diagonal is enclosed to this
accuracy. Compare the rounded midpoints. The preceding determinant
bound permits a public cap of $\operatorname{poly}(D)$ guard
bits for this procedure, with halted branches padded. The pilot
is independent of the requested final tolerance. Recompute
the polar to that tolerance using the same pivot list.

Before §4, convert each total copy index into its selected vector
in the top-word basis. After §5, invert the incoming copy frames
on the corner up steps. The other indices of the specified
external tableaux are then fixed and clear. Orthogonality and
block equivariance give exactly the inverse crossed map in the
specified real gauges. Inverting the circuit gives the forward
map. The gauges concern the named ordered LR triples. If the
same triple is used elsewhere with a different convention its
conversion must also be charged.

## 7. Accounting and scope

* A normalized JM block uses $\widetilde O(p\,\operatorname{poly}(k+1))$
  gates with scale $O(L+k)$. The four edge paths have $O(k+1)$
  letters. A loose letter crosses them by the same adjacent
  exchanges, and the $O(k)$ other loose terms are actual swaps.
  A cup test or one bare exposure has the same gate bound. These
  operations charge for each full quantum shape scan.
* Shifted transfers and content readouts take
  $\widetilde O((L+k)p\,\operatorname{poly}(k+1))$ gates.
  Equation (3) and the $1/\sqrt j$ erasure cost at most
  $\widetilde O(j+1)$ repetitions per local polar. There are
  polynomially many path reorders, symmetrizations and peels.
  Each peel has $\sqrt{Np/r}\le p\sqrt{2+k}$ up to a constant.
  The rectangular preparation costs $\widetilde O(pL)$.
  Products of earlier preparation costs never occur.
* The auxiliary calculation has at most $\exp(O(k\log(k+1)))$
  entries and subproblems, even with a separate calculation
  for every prefix. In (5) the eigenvalues of $H_i$ lie within
  $k$ of $0$ or $L$ by the addable boxes of $A$ after at most
  $k-1$ steps, including invalid old channels. Interpolate the
  positive square root on the union of these integer lists.
  Intermediate products require $O(k\log(L+k+1))$ guard bits
  per interpolation up to polynomial factors. Polar inverses
  in (3) have polynomial condition, and the pivot step has
  the explicit precision bound above. Inverse square roots of
  positive matrices can for instance use the rescaled Newton
  iteration $Y\gets Y(3I-MY^2)/2$ starting at $I$ for $0<M\le I$.
  Scalar eigenvalues reach fixed relative accuracy in logarithmic
  condition-number time, then converge quadratically. Rounding
  the polynomial-length matrix computation requires only polynomial
  guard precision in its dimensions and logarithms of size and
  inverse error, by bounding the norms of intermediate iterates
  and telescoping. Dense isometries can be completed by the same
  pivot rule on the complement and synthesized by plane rotations.
  All these operations use reversible arithmetic on the still
  available endpoint or corner data and are undone there. They
  occur **outside** all large spectral and amplification loops.
* As in [the two-letter error argument](box-balanced.md#7-resources-errors-and-limitations),
  take inverse-polynomial shares of the error in the circuit
  lengths, use squared tolerances for compressed-to-clean polar
  errors, and telescope the resulting unitaries. Nested polar
  transformations have bounded nesting depth. Consecutive
  letter stages use their own direct source predicates. Coherent
  parameters require public caps on $p,L+k,k$, with dyadic
  aspect-ratio bins as in that argument. A classically generated
  phase sequence is charged by the number of its synthesized gates.

The [transport checks](../../../tests/test_mark_transport.py) compare the
signed auxiliary model to direct small skew Specht actions, test
the Lyapunov bound and recover the scalar strip probabilities.
The case $p=3,r=2,T=(5,4,3,2,1)$ has six top paths and two
independent copies for the mark $(2,1)$. The
[cleanup checks](../../../tests/test_mark_cleanup.py) independently average
the paired permutation projector, check exact down probabilities
and test reconstruction from signed paths. These are component
checks. Neither the full finite-precision circuit nor the
asymptotic gate count has been independently certified.

Here the second factor of each output coupling is a rectangle.
It supplies the two-point spectrum of $Y$ in §2. Arbitrary
nodes of the [Fourier tree](../recoupling/recoupling-tree.md) lack this
property. Even with that property the first term of (1) has
polynomial dependence on the number of extra boxes. The result
does not yield quasilinear cost on all permutations.
