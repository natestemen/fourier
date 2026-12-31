# Two sweeps and a commutator cascade at exact balance

Consider the [signed replacement](merge-flow.md) after parity
twist, on **physical permutations**. Let $k$ be the number of
marks and set $L=2+\lceil\log((k+2)/\epsilon)\rceil$. On one
specified marked axis, call it the target, impose
$$
         \max(\beta_1,\ell(\beta))\le w\le k^{3/5}L^c
$$
for any fixed $c\ge0$. Section 6 further allows height
$\widetilde O(k^2/w^2)$ at width $w$. There is a proposed clean
$\widetilde O(k)$ circuit at $p=k$ for **all** input and output
ranks in this sector, arbitrary compatible source types and
both carriers. No labels are supplied. The same compressed
circuit works up to any $s=\sqrt{k/p}\le1$, with orbit
conversion costing $\widetilde O(p+k)$.

The [all-orders argument](merge-auxiliary.md) extends the
square-box case to every fixed sublinear power of $k$.
The [earlier sweep](merge-sweep.md) permits arbitrary height
for width $\widetilde O(\sqrt k)$. The extra height hypothesis
here lets us pass that width by a polynomial factor. In particular
one can take $k=d^5+d^3$ and $\alpha=\beta=(d^3,(d^2)^{d^3})$
with $h$ of order $d^3$. The Durfee size, hole count and first
row all grow, with $h\beta_1/k$ of order $d$.

The construction needs three changes.

* The second commutators can grow. All third commutators
  with source weights have polylogarithmic norm. Symmetric
  sweeps and a differentiation argument propagate that bound.
* Sweep the sources in groups and then sweep the active targets
  **inside** each group. Only free sources of that group move
  between the inner updates.
* Obtain the target move phase up to a conserved scalar by
  exponentiating a commutator of the resulting fast rotations.
  Extrapolation works because the next commutators are small.

All logarithmic overheads include inverse precision. We can
assume $\sqrt k\le w\le k/8$. Smaller widths are covered by
the earlier sweep. If the upper inequality fails then $k$ is
polynomial in $L$ and the [polynomial gate](merge-shift.md)
suffices. The exponents of logarithms in this note can be large.

## 1. A third commutator that saves a power

Let $C_i$ add an edge on source $i$ with weight $1/\sqrt k$,
$C_I=\sum_{i\in I}C_i$, $E=C_{[k]}^\dagger$,
$Y=E^\dagger-E$, and $Z=i(E^\dagger+E)$. Let $N$ count holes.
These operators preserve the target sector. Write $S_b$ for
deleting the edge on source $b$ when occupied, forgetting its
target. Stack these into $S$ with $b$ recorded. On any occupied
source mask, with $n=k-h$ edges, one has
$$
 S^\dagger S=n I+M,\qquad M=c_\beta-c_\nu-\binom h2\le hw .
$$
Here $M$ moves a target to a free label, $c_\xi$ is total
content, and $\nu$ is the internal type. This is the
[erasure identity](merge-sweep.md#1-erasing-one-endpoint).
Use $h\le w$ and let
$$
                   T=\sqrt{w(1+w^2/k)} .
$$
Forgetting the recorded $b$ has norm at most $\sqrt{h+1}$,
since $b$ is now a hole. Consequently $C_I$ and its adjoint
have norm $O(T)$ even for arbitrary coefficients of modulus
at most one on individual sources.

We claim that **every** nested bracket of three such weighted
letters, creation or deletion, has norm
$$
                    O((w+1)T/k)=\mathrm{poly}(L).              \tag{1}
$$
In proving this we may split by equality of the three actual
source indices. For distinct variables use disjoint color sets
as in the [sweep argument](merge-sweep.md#2-a-commutator-counts-its-distinct-batches).
Averaging over independent random colors loses a constant.
For each variable combine its repeated weights and decompose
the resulting complex weight into a bounded linear combination
or integral of subset indicators by thresholds of positive
and negative real and imaginary parts.

A pair of distinct indices gives only a transfer
$[C_i,C_j^\dagger]=M_{ij}/k$, where $M_{ij}$ moves the
occupied target at $j$ to blank $i$. A third distinct source
commutes. With three equal indices, the only nonzero case
up to adjoint and sign reduces to $2C_i C_i^\dagger C_i
=2 C_i N/k$. Summing has the required bound. For two
distinct indices use Jacobi to start with the distinct pair.
Up to adjoint, $M_{ij}$ commutes with $C_i$, leaving
$[M_{ij},C_j]$. For disjoint source sets $I,J$ the sum is
$$
 \sum_{i\in I,j\in J}[M_{ij},C_j]
  = C_I N_J-\sum_{i\in I} J_{i,J} C_i .                         \tag{2}
$$
Here $N_J$ counts holes in $J$ and $J_{i,J}$ exchanges the
new target at $i$ with each occupied target in $J$.
In the first order the new edge moves from $j$ to $i$.
In the other order an old target at $j$ moves to $i$ and the
new target occupies $j$, which gives the indicated exchange.

**Bounding the exchange without losing a factor at the fold.**
Take its adjoint on a fixed occupied mask $B$. In the
intermediate space with a distinguished erased slot $b\in B$,
let $K$ move this distinction from $b$ to each other $i\in B$
by permuting the two source slots. At output distinction $i$,
the component of $\Pi_I K\Pi_J S$ is
$S_i J_{i,J}$ for $i\in I$, since deleting $j$ then moving
$i$ to $j$ agrees with swapping and deleting $i$. Here
$\Pi_I,\Pi_J$ test the distinction. Thus the adjoint in question
is exactly this operator followed by forgetting the distinction
and dividing by $\sqrt k$.

On this distinguished space $K$ is the full transposition
sum on $B$ minus the block-diagonal transposition sum on the
remaining $n-1$ slots. On the target promise the latter slots
have type contained in $\beta$ by horizontal restriction.
Inducing one additional slot shows that $K$ has eigenvalues
the contents of one addable box, of absolute value at most
$w+1$. This holds on the entire distinguished target sector,
including after either projection. The original $B$ is
recoverable until the fold, whose norm is at most $\sqrt{h+1}$
even across different $B$. Combining with the estimate on $S$
proves (1) from (2).

## 2. Extrapolation with only third brackets small

For clarity we give the precision argument used for both
sweeps and for the later commutator rotations. Use caps
$J_*=\lceil C L\rceil$ on Taylor degrees with sufficiently
large $C$. Polynomial in $L$ factors raised to the Taylor
degree are harmless by using times $|t|\le L^{-C'}/C'$,
with $C'$ chosen last.

On the target promise every nested commutator of length
$3\le a\le O(J_*)$ with arbitrary bounded source weights
is bounded by $\mathrm{poly}(L)^a$. To prove it, work with
skew generators first. A weighted creation or deletion is a
constant linear combination of such generators. For a nested
bracket $B$ already bounded and a new skew generator $W$,
interpolate $e^{tW}B e^{-tW}$ at zero using the derivative
weights of the [product argument](merge-product.md#4-recovering-a-small-commutator-without-paying-for-e).
Its norm is at most $\|B\|$ on the sector. Its $J_*$th
derivative has whole-space norm at most
$k(C_1(a+J_*))^{C_1(a+J_*)}$ by the
[connected assignment count](merge-local-flow.md#2-counting-one-nested-commutator).
Indeed every edge has weight at most $O(1/\sqrt k)$, and
the source weights have bounded modulus on each assignment.
The same crude bound holds for higher brackets used inside
this argument, independently of the desired sharper bounds.
Taylor approximation on the indicated short interval therefore
gives derivative error below one, and the sum of the absolute
derivative weights is polynomial in $L$. This increases
the sharp bound by at most a polynomial in $L$ and an additive
one per bracket. Start at (1) and iterate. Jacobi expands
other bracketings into right-nested ones at cost at most
$(C_2a)^{C_2a}$ terms.

In particular an ordered sum of such brackets over source
**groups** satisfies the same estimate. For any equality
constraint on group indices use the Fourier sum of the
indicator of zero difference, of absolute weight one.
For strict inequality use the Fourier expansion on differences
modulo twice the group count, of absolute weight $O(\log(k+2))$.
After this expansion each occurrence is an independently
weighted sum of individual letters. Only $O(a)$ constraints
are needed to specify a weak order. This argument needs no
local hole cap.

For a partition into groups let $Y_i$ now denote the sum
of the skew generators for group $i$. Use the symmetric sweep
$$
 V(t)=\prod_{i=1}^B e^{tY_i/2}\prod_{i=B}^1 e^{tY_i/2},
 \qquad W_r(t)=e^{-tY}V(t/r)^r .
$$
The proof of [sweep extrapolation](merge-sweep.md#3-extrapolating-a-sweep)
now applies with the following changes. In $W_r' W_r^\dagger$
both the constant and the linear coefficient vanish, since
the palindromic product agrees with $e^{tY}$ through order
two. Every higher coefficient uses the ordered bracket bound
just proved, with a binary choice of half per factor. The
whole-space Duhamel remainder in that proof still applies
with this extra choice. Copy ordering gives polynomials in
$1/r$ exactly as before. Therefore interpolation at zero
on the cubic nodes there gives a signed combination of
$V(t/r)^r$ within any prescribed inverse polynomial precision
on the target sector, with absolute weight at most seven
and $r=\mathrm{poly}(L)$. The same statement holds for the
adjoint. Only short times were used, so bounded times need
polynomially many in $L$ such combinations with cleaning
after each one.

## 3. One outer sweep with an inner sweep at each group

Set $B=\lceil k/w\rceil$ and partition sources uniformly into
$B$ groups of sizes at most $w$. Write $D_0=1+w^2/k+L$ and
let $r_{\max}=\mathrm{poly}(L)$ bound the extrapolation nodes.
A matching with at most $w$ holes has at most $C_3D_0$ holes
in every group except with inverse polynomial probability,
by the [random partition estimate](merge-sweep.md#4-one-sweep-costs-a-scan-up-to-logarithms).
Use the coherent random permutation and its reversal from
that proof. The failure amplitude estimate is uniform over
superpositions because the initial count tests are diagonal.

Store one target or blank per source, and pass a sorted list
of the free targets, padded to $w$, between updates. In the
ideal outer sweeps $N\le w$ holds even within a factor, since
each $Y_i$ preserves the target action. For precision analysis
one can define the factor on the full space by keeping the
exterior sources fixed and acting on the active target alphabet
formed by the free list and all targets at group $i$. If that
alphabet exceeds $2w$ bypass the update. Otherwise the
unrestricted action on that group of at most $w$ sources and
at most $2w$ targets gives exactly the desired factor on the
promise. A temporary output list can hold all $2w$ targets.
Check that it fits back in the global list, sending overflow
to a failure flag. On the ideal promised trajectory overflow
is zero. This latter projection is important if count cutoffs
were inserted for the error estimates and thus lost the
target symmetry. On the full matching space the corresponding
ideal operation with both list checks is a contraction.

### The inner extrapolation

At fixed exterior and active alphabet, partition the active
targets into $B$ groups of at most $\lceil2w/B\rceil\le 3D_0$
letters. Inside the source group now store a source name or
blank per active target, sorted by target, and pass the list
of **free local sources** between updates. Conversion in
both directions is by sorting. Use §2 again with the roles
interchanged, retaining the global edge coefficient $1/\sqrt k$.

Here the extrapolation prior to limiting the free list is
valid on the whole local space, even without a representation
promise. At bracket length $a\ge3$, the connected assignment
bound for the local alphabets gives
$$
                (C_4a)^{C_4a}\,w\,(w/k)^{a/2}.
$$
Indeed they have at most $2w$ slots on either side. Extra
powers of two are absorbed by the absolute constant. This
bound holds also for any one ordering of the target groups,
by imposing the order on actual assignments. At $a=3$ it is
polylogarithmic since $w^{5/2}/k^{3/2}\le L^{5c/2}$, and
higher orders only improve the power count. Thus symmetric
sweep extrapolation through short times applies, shortening
the common outer segment if needed. The inner factors are
applied only for times at most the outer segment length.

### Free-list precision

The following estimate records why a source group never needs
a long free list in the inner circuit. Call its hole count $u$.
Restricting to $u\le H$ gives a generator of norm at most
$$
                2m\sqrt{H/k}                                  \tag{3}
$$
for an update on $m$ active targets. There are at most $m$
deletion proposals and $mH$ opposing proposals. The overlap
of the two preparations attains this scale. The same argument
bounds the entire local generator using $m\le 2w$.

Here is a useful cap estimate for either one exact local
evolution or an inner product of repeated sweeps. Through
the cap $H$ use the integral of (3) over the full product,
which is at most
$$
                  C_5 |t| w\sqrt{H/k}.
$$
Each group occurs twice per sweep at half time and each
repetition divides the time by the repetition count. A path
from $u\le H_0$ to $u\ge H-1$ needs at least $H-1-H_0$
transitions, each changing $u$ by one. With $H\ge 2H_0+C_6D_0$
the integral is at most $(H-1-H_0)/(4e)$ for sufficiently
large $C_6$, since $D_0\ge w^2/k$. The ordered exponential
tail starting at that degree is exponentially small in $H$,
uniformly at all intermediate times. Duhamel at the boundary
then makes the capped and exact products agree on these
inputs to inverse polynomial error, since the unrestricted
norm and total duration are polynomially bounded. This also
bounds the output tail there, including for reversed products.

For the outer product, a given source group is updated at
most $2r_{\max}$ times, with its count unchanged by other
updates. To track inputs to successive calls without repeated
doubling, let $R=2r_{\max}+1$ and
$\Delta=\lceil C_7 R D_0\rceil$. Start below $\Delta$, then
allow one more $\Delta$ per visit. The one-call tail for an
increase by $\Delta$ is negligible uniformly for all these
counts. Indeed in the same proof cap at the current allowed
count plus $\Delta$, so $H\le (R+1)\Delta$ and
$C_5w\sqrt{H/k}\le(\Delta-1)/(4e)$ by the choice of $C_7$.
One can insert the increasing count projections for the
analysis, commuting idle-group projections past the other
updates. The local estimates apply at each visit, also to
the ideal contractions with list checks. Telescoping bounds
the total error. The initial projection away from bad random
partitions costs only its norm on the original input.

Use $H_0=(R+1)\Delta$ as the input guarantee for an inner
combination. Its adjoint must be valid on the ideal output.
By the doubling estimate that output fits below
$H_1=2H_0+C_6D_0$ up to negligible tails. Set the actual
storage cap $H_*=2H_1+C_6D_0$ so that both the extrapolated
block and its adjoint are accurate through $H_1$.
The [low-count cleaning argument](merge-tradeoff.md#2-a-sweep-for-few-initial-holes)
applies verbatim. Pad the signed normalization to a fixed
constant with reciprocal $\sin(\pi/(4m'+2))$ for an integer
$m'$. The block and its adjoint have near-ideal product
through $H_0$, so a constant number of oblivious amplification
steps gives a clean local evolution there. Only afterwards
is the global output list checked. Thus local calls can be
composed without multiplying their normalizations.

Each capped inner factor costs $\widetilde O(D_0)$ by scans
and a bounded-time simulation, since (3) is at most
$\mathrm{poly}(L) D_0^{3/2}/\sqrt k=\mathrm{poly}(L)$.
An entire inner combination costs $\widetilde O(w+B D_0)$.
The outer product therefore costs
$$
                   \widetilde O(Bw+B^2D_0)=\widetilde O(k).
$$
The exact outer products and adjoints have uniform error
estimates on the target sector after averaging the source
permutation. One may use the same oblivious amplification
argument for the outer signed sum, since the ideal answer
stays in the sector. In particular no hidden sector predicate
is needed. This implements $e^{tY}$ with bounded coherent
times and either sign. Conjugating by hole-count phases
gives $e^{tZ}$ as well.

## 4. Recovering a phase for the second bracket

Let $Q=[Y,Z]=2i[E^\dagger,E]$. We can implement $e^{u Q}$
at cost $\widetilde O(k)$ for polylogarithmic coherent real
$u$. The apparent difficulty is that $\|Q\|$ can grow as
a power of $k$. Use the group commutator
$$
       V(t)=e^{tY}e^{tZ}e^{-tY}e^{-tZ},
       \qquad F(t)=e^{-t^2Q}V(t).
$$
For short $t$ we claim that for positive integers $m$
of polynomial size in $L$,
$$
 e^{-t^2 Q} V(t/m)^{m^2}
       = I+\sum_{a=3}^{J_*}t^a P_a(1/m)+ O(2^{-J_*}),
 \qquad \deg P_a\le a,\qquad P_a(0)=0 .                        \tag{4}
$$
The constants are uniform on the target sector. We give
details because a direct absolute expansion using $\|Q\|$
would fail.

First expand $e^{-\tau Q}F(x)e^{\tau Q}$ through weighted
degree $J_*$, counting $x$ as degree one and $\tau$ as two.
For a fixed $\tau$ its left generator in $x$ is
$$
 e^{-(\tau+x^2)Q}\big(V'(x)V(x)^\dagger-2xQ\big)
                  e^{(\tau+x^2)Q}.
$$
The middle expression starts at degree two in $x$, since
$V=I+x^2Q+O_k(x^3)$. Its degree $b$ coefficient consists of
brackets of length $b+1$. Each outer $Q$ bracket increases
that length by two and carries weight two. Hence all terms
have length at least three and enjoy §2's sharp bounds.
Explicitly, expand the fixed four conjugations and the
outer $Q$ conjugation by Duhamel, stopping at weighted order
$J_*$ or the next order when a $Q$ bracket jumps by two.
The remainders have a final exact outer conjugation, an
isometry in operator norm. The crude whole-space bound of
§2 applies to the remaining nested bracket, since replacing
each $Q$ bracket by two ordinary brackets via Jacobi costs
only a factor two. Thus for $|x|\le|t|$, $|\tau|\le t^2$
the generator remainder is at most
$k(CJ_*)^{CJ_*}|t|^{J_*}$. Solving the state equation by
matching coefficients in $x$ and keeping $\tau$ as a
parameter gives the finite expansion
$$
 e^{-\tau Q}F(x)e^{\tau Q}
   =I+\sum_{a+2b\le J_*,\ a\ge3} x^a\tau^b H_{ab}
       +O(2^{-2J_*}).
$$
The coefficients have norm at most $\mathrm{poly}(L)^{a+2b}$.
Indeed each product has total bracket length $a+2b$ after
integration and there are at most $(C J_*)^{C(a+2b)}$
compositions. Substitution gives a geometric defect tail at
this time scale and skew evolution bounds the integrated
error, just as for the sweep.

Factor the left side of (4) as the ordered product of these
conjugates with $x=t/m$ and $\tau=j t^2/m^2$ for
$j=m^2-1,\ldots,0$ in that order. Each selected nonidentity
factor has size bounded by a geometric series starting at
order $|t|^3/m^3$ up to logarithmic factors. Consequently
the product truncation above degree $J_*$ has a geometric
bound independent of $m$. More explicitly, $\ell$ selected
positions cost at most $m^{2\ell}$ choices. The associated
power of $1/m$ is at most $m^{-3\ell}$ after bounding
$j/m^2$ by one.
Truncation errors telescope with bounded product norms.
For total degree $a$ the exact sum of index monomials over
decreasing distinct positions is a polynomial in $m^2$ of
degree at most $\ell+\sum b_i$, by successive power sums.
Dividing by $m^a$ leaves only positive powers of $1/m$
when $\ell\ge1$, since $a\ge3\ell+2\sum b_i$. This proves (4).

Interpolate on the same [cubic nodes](merge-fixed.md#7-stable-interpolation-even-with-growing-h)
in $1/m$. The signed combination of $V(t/m)^{m^2}$ now has
constant normalization and implements $e^{t^2 Q}$ after
cleaning. Taking adjoints and repeating short intervals
gives the claimed times. All products of ideal pulses
preserve the promise. Errors of the supplied evolutions and
their adjoints may be telescoped after using their blank-work
blocks on fresh registers.

## 5. Returning to the determinant

Let $X=M/k$ be the target move. Direct cancellation of
disjoint edge pairs as in the
[collective calculation](merge-collective.md#2-the-first-correction-is-another-collective-commutator)
gives on a fixed marked pair
$$
            Q/(2i)=2X+\frac{k-N-N^2+c_\alpha-c_\beta}{k}.
$$
All terms commute. Thus a $Q$ pulse and a rank phase give
$e^{iu X}$ up to a scalar depending on the marked pair.
Only conjugations of equivariant blocks by this pulse are
needed, so the scalar cancels even at coherent times and
on superpositions of the marked types.

An $E$ block of scale $\widetilde O(T)$ follows by
differentiating $e^{tY}$ at zero on $|t|\le c_1/T$ and
selecting the rank-increasing direction in holes, with
a negative sign. The derivative weights on Chebyshev
nodes have absolute sum $O(J_*^2 T)$ and the Taylor error
is negligible by the norm bound in §1. For $[Q,Y]$ instead
take the quadratic coefficient of
$$
                    e^{tQ}e^{tY}e^{-tQ}e^{-tY}.
$$
Its left generator has zero constant term and every
positive degree involves brackets of length at least three
after substituting $Q=[Y,Z]$. Indeed conjugating $Q$ by
itself produces no change, and all remaining brackets
contain both $Q$ and $Y$. The same finite argument as
in §4, now with $t$ of weight one for either pulse and
length at most twice the order plus two, gives a Taylor
error exponentially small in $J_*$ on a short inverse
polylogarithmic interval. Extract the quadratic coefficient
by interpolation there with weight sum polynomial in $L$
(the second derivatives of the degree-$j$ Chebyshev
polynomials on the unit interval are $O(j^4)$). This
gives $[Q,Y]$ at polylogarithmic scale. On a deletion
from $j$ holes isolate
$$
               [X,E]_{j+1,j}
         =-\frac1{4i}[Q,Y]_{j+1,j}+\frac{j+1}{k}E_{j+1,j}.
$$
The second summand has polylogarithmic scale by (1)'s
power count. Rank selection here and above uses a modular
count phase or a reversible comparison, since only one
direction of a nearest-neighbor operator is retained.

We can now implement the entire interaction-picture
residual of the [product connection](merge-product.md#5-factoring-the-physical-generator).
In the notation there the one-step Fourier multipliers
$R_u(d),W_{m,u}(d),g(d)$ are functions of the change in $X$.
Their bounded-weight expansions use precisely the conjugations
available above, since $w\le k/8$. The rank and content scalar
$H_j$ uses the same ordered JM sums as there with scale
$O((j+1)/k)$. Those estimates require only the constant
content gap, not $w^2/k$ bounded. For a single deletion
subtract the free $E$ using
$$
 e^{H_j}g(d)R_0(d)-1
    =(e^{H_j}g(d)-1)R_0(d)+s^2(d-1/k)R_0(d).
$$
The first term costs $\widetilde O((w+1)T/k)$ in block
normalization, and the second uses $[X,E]$ and $E/k$.
Both are polylogarithmic. For $m\ge2$ use the same weighted
products of $E$ as in that connection, each with
normalization at most $(C L^C T)^m/(m k^{m-1})$.
The sum is polylogarithmic since $T^2/k=O(w/k+w^3/k^2)$
and $L^C T/k\le1/2$ after excluding sizes polynomial
in $L$. The first omitted degree beyond $C' L$ is then
negligible. These estimates concern the whole target
sector since it reduces all ideal factors. All primitive
block errors can be made inverse polynomially small before
composition. In a long product of blocks, use the normalized
contractions for telescoping and the stated total weight for
the outer sum.

This implements $\mathcal A(s)-Y$ at polylogarithmic
normalization. The [reverse-order interaction picture](merge-product.md#6-clean-simulation)
uses a polynomial in $L$ number of the controlled sweeps
and residual calls, each at cost $\widetilde O(k)$. This
proves the proposed bound subject to the cited circuit
primitives.

The same proof gives controlled evolution of the entire
[matrix logarithm](merge-logarithm.md) at any intermediate
parameter on these bounds. Its one-step term is unchanged.
At $m\ge2$ use $m$ copies of the weighted one-step deletion
with $u=0$ and $W_{1,0}=1$ in every copy. The coefficient
$(-1)^m(s^3/k)^{m-1}/m$ is unchanged, so the same convergent
normalization estimate applies. At width
proportional to $k$, the estimate (1) can grow linearly,
and the group sizes in the second sweep would also be
too large. Quasilinear implementation of the logarithm
on that whole sector remains open.

## 6. A refinement for taller shapes

With the same width hypothesis $w\le k^{3/5}L^c$ one can
replace $\ell(\beta)\le w$ by
$$
                \ell(\beta)\le \frac{k^2}{w^2}L^{c'}
$$
for any fixed $c'\ge0$. This uses an additional cancellation
on the side that forgets the distinction. The only step
requiring the height bound was the exchange in (2). The
conclusion needed there is a polylogarithmic norm. The
power count $(w+1)T/k=\mathrm{poly}(L)$ used in §5
continues to hold independently.

Let $F$ forget the erased-slot distinction. Work at fixed
$n=k-h$ before erasure. The part of $F\Pi_I K\Pi_J S$ with
$|K|\le2w$ is covered by the previous estimate, and $K$
cannot exceed $w+1$ on the positive side. For $u\ge2w$
let $P$ select $-2u\le K<-u$. We claim
$$
                  \|F\Pi_I P\|^2 \le C_8 k/u .                 \tag{5}
$$
First drop $\Pi_I$. Indeed the number of holes in $I$ after
forgetting exceeds the number before erasure (computed from
the original $B$) by exactly one on $\Pi_I$ and zero otherwise.
Therefore $F\Pi_I$ is a Fourier coefficient of $F$ between
the two count phases. The count computed from $B$ commutes
with $K$. This bounds $\|F\Pi_I P\|$ by $\|FP\|$ on the
target sector.

At fixed output target mask order the occupied targets,
list their matched source names first and put the $h+1$
holes last in symmetric order. Then $F^\dagger$ is
$\sqrt{h+1}$ times separating the first hole slot as
the distinguished one. In these coordinates $K$ exchanges
this first hole slot with each of the $n-1$ occupied slots.
On an internal type $\mu$ and marked source type $\alpha$
the scalar of $FPF^\dagger$ is thus
$$
 \sum_{x\in\alpha/\mu:\,-2u\le c_x<-u}
        \prod_{y\in\alpha/\mu,\ y\ne x}
                    \left(1+\frac1{c_y-c_x}\right).
$$
This follows from the
[first-box probability](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
on the positive strip. Projecting the first box and averaging
the hole slots again preserves both labels by symmetry.

Separate the contents $c_y<-u/2$. There are at most $2k/u$
such boxes since they lie in distinct columns of height
greater than $u/2$. Factors from the other contents contribute
at most $\exp(2(h+1)/u)=O(1)$ for each selected $x$.
On the separated set of $b$ contents alone all the products
are nonnegative and sum to $b$. This last identity follows
by expanding $\prod_y(1+1/(c_y-t))$ into simple fractions
and comparing the coefficient at infinity. Thus (5) holds.

Combining (5) with the unmodified norm of $S$, the
contribution of this band to a third bracket is at most
$$
     \frac{2u}{k\sqrt k}\sqrt{C_8 k/u}\sqrt{k+w^2}
      = O\left(\sqrt{\frac uk}\sqrt{1+w^2/k}\right).
$$
This is polylogarithmic throughout the spectrum by the
refined height hypothesis. Dyadic bands suffice. The remaining
proof uses only the new polylogarithmic bracket estimate
and the original width bound.

The [small physical tests](../../../tests/test_merge_cascade.py)
use [direct matrix calculations](../../../experiments/merge_cascade.py)
of (2), its distinguished fold, the spectral first-box formula,
the marked-pair phase cancellation, the commutator pulse product
and nested sweeps. At $k=3$ the nested sweep error in operator
norm at $t=0.35$ drops from $0.00262$ to $8.73\cdot10^{-10}$
with five geometric extrapolation nodes on each level. The
commutator pulse error at $t=0.19$ drops from $0.0582$ to
$3.91\cdot10^{-9}$ with six nodes. These are small algebraic
checks using exact local exponentials. The size and precision
estimates above are analytical.
