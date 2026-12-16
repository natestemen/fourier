# A subquadratic Young action on arbitrary skew intervals

15 December 2026. Research proposal in the clean, bounded-arity gate
model. The ambient tableau has size at most $N$. In the recursive
arguments take $N$ large enough to reserve $b$ cells for temporary
padding, as in §9.3. This costs at most a factor two in the cap.
The input stores the
$b$ actual cells of an interval by coordinates, and the supported
permutation can be coherent. Tildes hide fixed powers of
$\log(2N/\epsilon)$ at clean vector error $\epsilon$, including on
entangled inputs. No free indexed memory is assumed.

**Reading guide.** There are two independent arguments. For the
[unrestricted three-halves bound](three-halves.md), start with
[§9.1](#91-canceling-a-prefix-of-the-color-induction). The first
eight sections can be read separately.

| Where | Proposed result | Circuit dependency |
| --- | --- | --- |
| [§§9.1–9.3](#91-canceling-a-prefix-of-the-color-induction) | A virtual prefix cancels. A rounded endpoint bounds the number of corners on every remaining active path. | The active panel calls smaller transforms explicitly. |
| [§10](#10-binary-refinement-of-the-rounded-endpoint) | $\widetilde O(N^{1/4}b^{5/4})$ for any controlled permutation of the interval | Joint induction with $F(n)=\widetilde O(n^{3/2})$ |
| [§§9.4–9.5](#94-exponents-at-every-short-and-intermediate-scale) | Full exponent $3/2-s/64$ **if** a balanced open rectangle has a fixed saving $\Delta>0$ in its side-length exponent, with $0<s\le\min(\Delta/128,1/128)$ | The required subcubic rectangle remains open. |
| [§§1–8](#1-the-generator-and-an-absolute-bound-on-every-string) | For each fixed $\eta>0$, $\widetilde O_\eta(b^{5/3+\eta})$ for equal-sign exchange and $\widetilde O_\eta(b^{7/4+\eta})$ for arbitrary controlled permutations | Only the latter uses the earlier $5/3$ full-transform proposal. |

The spin bounds depend polynomially on $b$ alone, even for
$N\gg b^2$, with no gap or chain-length promise. The rounded-cut
method has a smaller width exponent but also depends on the ambient
size. Both methods assume the local circuits cited below. The tests
check finite instances and individual algebraic identities.

**Spin argument (§§1–8).** Equal-sign exchange means swapping two
consecutive horizontal runs, or two consecutive vertical runs, in
the normalized signed basis.

Even two neighboring sites on rows of logarithmic length can have
a legal commutator entry of order $b^2$, as shown in
[the collective-spin calculation, §5](square-batch.md#5-what-survives-without-a-density-assumption).
The spin method chooses a small set of strong sites **coherently**,
simulates them together, and includes the cost of changing the choice
as the state evolves. The choice is stored by overlapping amplitudes.

## 1. The generator and an absolute bound on every string

Use [the signed exchange identity, §1](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs).
After removing forced columns there are $a\le b$ free sites of distinct
integer contents $x_1<\cdots<x_a$. For bits $z_i\in\{0,1\}$ put
$s_i=1-2z_i$, and let $z^i$ denote a flip at $i$. We need fixed-time
evolution, up to a known phase and the corresponding transpose signs,
of the real Hermitian matrix
$$
 H=\sum_i H_i,\qquad H_i|z\rangle=h_i(z)|z^i\rangle,\qquad
 h_i(z)=\prod_{j\ne i}\sqrt{1-s_j/(x_i-x_j)}.                \tag{1}
$$
The legal chain prefixes form an invariant subspace. We work on **all**
bit strings throughout, including within simulation subroutines.
Zero factors at axial distance one are retained exactly. The phase is
$i^{-d}$ for $\exp(i\pi H/2)$, with $d$ the actual total number of
cells including forced ones.

Write $m_i(z)$ for the product in (1) omitting the factors at distance
one. Uniformly over every pattern,
$$
 h_i(z)\le 2m_i(z),\qquad
 \sum_i m_i(z)\le C b\log(2b).                                \tag{2}
$$
Also $m_i$ changes by at most a constant factor under at most two
flips. For the sum let
$$
 F(w)=\prod_{j:z_j=1}(1+1/(w-x_j)),\qquad
 G(w)=\prod_{j:z_j=0}(1-1/(w-x_j)).
$$
The residues of $F$ are nonnegative and sum to the number of ones.
Those of $G$ are nonpositive with absolute sum equal to the number of
zeros, by integrality and the expansion at infinity. For any $L\ge1$,
$$
 \sum_i |F(x_i+\mathrm i L)|+
 \sum_i |G(x_i+\mathrm i L)|\le C b\log(2b).                 \tag{3}
$$
Indeed from any pole the sum of the reciprocal distances to the
evaluation points is $O(\log(2b))$. At $L=1$ the product of the
two absolute values to the power $1/2$ is comparable to $m_i$.
The self and unit-distance factors on the complex line are bounded
above and below by constants. For the remaining factors the errors of
their logarithms sum to $O(\sum_{r\ge2}r^{-2})$. This proves (2)
by the arithmetic-geometric mean inequality.

We use one block-encoding convention repeatedly. A matrix sending
$|z\rangle$ to $\sum_e a_e(z)|T_e z\rangle$ for reversible moves
$T_e$ can use incoming and outgoing proposals $p_e(z)$ and
$q_e(T_ez)$. They may be subprobabilities with separate rejection
flags. Prepare the incoming square roots, rotate a success flag by
$$
 \frac{a_e(z)}{\Lambda\sqrt{p_e(z)q_e(T_ez)}},
$$
make the move and undo the outgoing preparation. Use $\Lambda$
bounding the ratios before normalization. Uncompute auxiliary
values while the move label and one endpoint are available. A
zero-probability move must have zero coefficient. A scan and a
binary tree of partial sums suffice to prepare or erase a distribution
on $s$ weights in $\widetilde O(s)$ gates. For (1) one can use
$p_i=q_i=h_i/(C b\log(2b))$ since $h_i(z)=h_i(z^i)$. Smaller lists
and spectator-controlled variants obey the same convention.


## 2. Coherent upper bounds for flip strengths

Take integer $L=\lceil b^\tau\rceil\ge2$. Partition the integer line
into blocks of length $L$ with first points $y_B=BL$. Keep only the
occupied blocks, at most $b$ of them. Adjacent blocks mean adjacent
**integer block indices**, including any empty blocks. For a site $i$
in block $B$ the near set is the three blocks $B-1,B,B+1$ and the far
set is its complement. Use base-two logarithms for the fields
$$
 q_B(z)=\tfrac12\sum_{j\ {\rm far}}\log_2(1-s_j/(y_B-x_j)),
 \qquad
 q_i^*(z)=\tfrac12\sum_{j\ {\rm far}}\log_2(1-s_j/(x_i-x_j)).
$$
Write $n_i(z)$ for the near product in (1), excluding $i$. Then
$$
 \begin{split}
 h_i=n_i\,2^{q_i^*},\qquad
 n_i&\le C L,\qquad |q_i^*-q_B|\le C,\\
 \sum_B \#B\,2^{q_B(z)}&\le C b\log(2b),\\
 \sum_B |q_B(z^j)-q_B(z)|&\le C\log(2b)/L.                 \tag{4}
 \end{split}
$$
Here $\#B$ counts its actual sites. The first bound follows by
telescoping the largest possible factors on either side of the pivot.
The log change for each far site upon moving the evaluation point
within the block is $O(L/r^2)$ at distance $r\ge L$ from the block,
with total $O(1)$. The same estimate holds when moving to
$x_i+\mathrm i L$ and taking log moduli. There are at most $3L$ near
sites and their complex log moduli are $O(1/L)$ each. This compares
$2^{q_B}$ with $|F(x_i+\mathrm i L)G(x_i+\mathrm i L)|^{1/2}$
up to constants and proves the sum by (3). For the last bound the
only changing summand is at site $j$, and far block centers are
spaced by $L$.

For a real $q$, $r=\lfloor q\rfloor$ and $f=q-r$, define
$$
 \phi(q)=\cos(\pi f/2)|r\rangle+\sin(\pi f/2)|r+1\rangle .
$$
This unit vector is continuous even at integers and has Lipschitz
constant $\pi/2$. Define the isometry
$$
 W|z\rangle=|z\rangle|\Phi(z)\rangle,\qquad
 |\Phi(z)\rangle=\bigotimes_B\phi(q_B(z)).
$$
At fixed label vector $\ell$ use dyadic upper bounds
$B_i=C_0 L\,2^{\ell_B}$ for $i$ in $B$, with $C_0$ sufficiently large.
For every label in the support of $W$,
$$
                   \sum_i B_i\le C_1 b L\log(2b).             \tag{5}
$$
Use signed label registers for the public $O(\log(2b))$ range of
fields. For labels violating (5) substitute a zero Hamiltonian. A
loose dyadic cap makes this test exact.

Specify a Hamiltonian $H_\ell$ well-behaved on every string even
when that string did not produce the label. Fix an even integer $p$
to be chosen later. Choose a nonincreasing cutoff $\chi$ equal to
one below zero and zero above one, with bounded derivatives through
order $p$. On the unit interval use one minus the normalized
integral from zero to the argument of $u^p(1-u)^p$. For $i$ in $B$ set
$$
 \widehat h_i(z)=h_i(z)\,
      \chi(q_i^*(z)-\ell_B-C_2), \qquad
 H_\ell|z\rangle=\sum_i\widehat h_i(z)|z^i\rangle .           \tag{6}
$$
Choose $C_2$ larger than the comparison constant of (4) plus two,
and $C_0$ to allow this cutoff width. Then
$$
 0\le\widehat h_i\le \min(h_i,B_i),\qquad
 \widehat h_i(z)=h_i(z)\quad\text{when }\ell\in
                    \operatorname{supp}\Phi(z).             \tag{7}
$$
Both factors in (6) are independent of bit $i$, so $H_\ell$ is
Hermitian.

For $j\ne i$ let $w_{ij}=1/(1+|x_i-x_j|)$ and put $w_{ii}=1$.
With $\Delta_j f(z)=f(z^j)-f(z)$, for any set $S$ of at most $p$
distinct indices other than $i$,
$$
 \left|\prod_{j\in S}\Delta_j\,\widehat h_i(z)\right|
 \le C_p B_i\prod_{j\in S} w_{ij}.                            \tag{8}
$$
In the near product each differenced scalar factor is bounded by
$C w_{ij}$ times its maximum, including gap one. The product of the
maxima is at most $CL$. For the far product, $q_i^*$ is an affine
function of its bits with increments $O(w_{ij})$. Integrate the
corresponding derivative of $2^q\chi(q-\ell_B-C_2)$ over those
increments. Its derivatives through order $p$ are bounded by
$C_p2^{\ell_B}$. There is also a sharper first difference bound
$$
       |\Delta_j\widehat h_i(z)|\le C_p m_i(z) w_{ij}.         \tag{9}
$$
For gaps at least two compare the original factors multiplicatively
and use the Lipschitz bound on $\chi$. At gap one use (2), with the
unit-distance factors already omitted in $m_i$.


## 3. Erasing the labels without losing precision

Let $K=\bigoplus_\ell H_\ell$ act with the label as spectator.
Let $D=KW-WH$ be a rectangular map from the original space to the
space with labels. By (7),
$$
 D|z\rangle=\sum_i h_i(z)|z^i\rangle
                     \big(|\Phi(z)\rangle-|\Phi(z^i)\rangle\big).
                                                               \tag{10}
$$
This is an identity on the input. No assumptions about labels after
a period of evolution are required. The map has a block encoding at
normalization
$$
             \Gamma=C b\log^2(2b)/L                           \tag{11}
$$
using $\widetilde O(b)$ gates.

To see this, telescope the product difference in (10) in increasing
block order. The summand at block $B$ has the labels for $z^i$
before $B$, the difference of the two local vectors at $B$, and the
labels for $z$ afterwards. For a fixed $i$ let $R$ be the block of
$i$. Blocks with $|B-R|\le1$ have zero difference. Otherwise each
component of the local difference has magnitude bounded by
$C/(L(|B-R|-1))$ by the Lipschitz bound. The support is the union
of two pairs of consecutive integers. List the distinct candidates
in sorted order and pad to four. Prepare a subdistribution
$$
 p_{i,B,k}=\frac{h_i(z)}{C b\log(2b)}\,
           \frac{1}{C'\log(2b)(|B-R|-1)}\,\frac14
$$
for the far blocks and these four **ranks** $k$. The same formula
holds at the destination $z^i$, independently of the output labels.
The sum over occupied blocks is bounded by the harmonic estimate
even with large empty gaps. The preparation first chooses $i$, then
scans the block list for its conditional distribution. A single
success rotation inserts the signed local component divided by its
bound, with the constant adjusted for (11). Prepare all other label
vectors as in the telescoping summand. Reverse arithmetic using $z$
and the move index. Flip $i$ and erase the move proposals against
$z^i$, projecting only the move and success scratch. In particular
the local basis label remains as **output** of this rectangular
encoding. These steps realize (10) by the proposal rule of §1.
The choice $k$ specifies one basis vector at the distinguished block,
so no normalized vector for a nearly cancelling difference is needed.

Put $U(t)=e^{-itH}$, $V(t)=e^{-itK}$ and
$M(t)=W^\dagger V(t)W$. Direct differentiation of
$V(t-s)WU(s)$ and use of $W^\dagger W=I$ give
$$
 U(t)=M(t)+\mathrm i\int_0^t W^\dagger V(t-s)D\,U(s)\,ds.   \tag{12}
$$
In particular $M$ need not be unitary and the formula never inverts
it. Iterate (12). The term of order $r$ has $r$ factors of
$W^\dagger V(\cdot)D$ and one $M$, integrated over the ordered
simplex of $r$ times. Its absolute normalization is at most
$(|t|\Gamma)^r/r!$ since each $V,W$ has norm one. The residual
after order $r$ is bounded by $(|t|\Gamma)^{r+1}/(r+1)!$ directly
from (12) and $\|U(s)\|=1$. If $|t|\Gamma$ is a small enough
constant, this is an ordinary truncated series with total
normalization at most two and logarithmic truncation order. It
uses only logarithmically many calls to the **fixed-label** evolution
with coherent durations no greater than $|t|$.

For precision, prepare the order with truncated exponential weights.
Sample that many independent uniform time registers in superposition
and sort them for the order of the factors, retaining the permutation
for reversal. Apply the factor encodings with distinct scratch
registers and unprepare the times and order. Consecutive time
differences give the durations in (12), including the two ends.
Discretization and amplification are detailed in §6. This construction
also applies with both Hamiltonians negated. No extraction of an
irrep occurs inside the correction.


## 4. A small group of strong sites and its coupling to the rest

Take $0<\delta<1/3$ and choose parameters with
$$
 \tau>\delta,\qquad \alpha>\delta,\qquad
                    \alpha+\tau+\delta<1 .                   \tag{13}
$$
The outer time cap is $t_0=c b^{-1+\delta}$ for a fixed small $c$.
Thus (11) gives $t_0\Gamma=O(1)$, with a constant as small as needed.
Call an occupied block strong if its common $B_i$ exceeds
$R=b^{1-\alpha}$, allowing a fixed dyadic rounding of this public
threshold. Let $\mathcal S$ be the union of the entire integer
intervals of strong blocks and put
$$
 a_i=\max(0,1-\operatorname{dist}(x_i,\mathcal S)/L).
$$
Use zero weights for empty $\mathcal S$. The high sum $A$ uses
$a_i\widehat h_i$ and the low sum $B$ uses $(1-a_i)\widehat h_i$,
where $B$ here denotes an operator. **Their supports can overlap.**
A low pivot ($a_i<1$) satisfies $B_i\le R$. Every high pivot
($a_i>0$) is in a strong block or an adjacent block.

For labels in the support of $W$ the bounds $B_i$ in two adjacent
occupied blocks are comparable within absolute factors. To see this,
the two field centers differ by $L$. The common far terms change
by $O(L/r^2)$ at distance $r\ge L$ as in (4). At most $2L$
sites pass into or out of the far list and each contributes
$O(1/L)$. The two rounded exponents have bounded additional error.
Thus a high pivot has $B_i\ge c'R$ on these labels and (5) gives
a public high capacity
$$
                  s_H=O(b^{\alpha+\tau}\log(2b)).
$$
Test this capacity explicitly and set $H_\ell$ to zero on any
violating label, as for (5). This does not affect (7) or (10).
For such rejected labels the entire evolution is the identity.
The high weights are determined by the labels using the three
neighboring block records.

### High evolution

Pack the high records by a reversible sort controlled by the labels.
On an evolution of $A$, bits outside the high list are spectators. For each high
pivot cache the near-product contribution and the far-log contribution
from all bits outside the high list in one batched computation, with exact zero
flags. All high coefficients can now be recomputed in
$\widetilde O(s_H)$ gates on any changed high pattern. Their sum is
bounded by (2) and (7), uniformly in the outside bits and the label.
Use the matched proposal of §1 with weights $a_i\widehat h_i$ and scale
$C b\log(2b)$ on that list. Equivalently one can propose using
$m_i$ and insert the factor $a_i\widehat h_i/m_i$ in a flag. The latter
proposal weights have polynomial lower bounds. Simulate times through $t_0$
by dividing into $O(1+t_0 b\log(2b))$ segments of small constant
normalized time, using the exponential series as in §3 for a
constant block Hamiltonian. No segment scans outside the packed list. Erase
the caches against the unchanged outside bits and restore the layout.
The whole high evolution costs
$$
       \widetilde O(b+b^\delta s_H)=\widetilde O(b)
$$
by (13). The cache is recomputed on every call to this evolution,
including when low bits have changed since the preceding call.

### Cross commutator

The commutator $[A,B]$ admits a block encoding with normalization
$$
              \Lambda_\times=C_p b R\log^3(2b)/L             \tag{14}
$$
in $\widetilde O_p(b)$ gates. First, on each occupied block $C$,
put $u_j=2^{\ell_C}$ times the **near** product for $j$ omitting
unit-distance factors. For all $j$ in this block,
$$
 \widehat h_j\le C_p u_j,\qquad
 |\Delta_i \widehat h_j|\le C_p u_j w_{ij}\quad(i\ne j).
$$
These follow as in (8)–(9), retaining the actual near factors at
gaps greater than one and bounding the far function and its derivative
by $C_p2^{\ell_C}$. Every $u_j$ changes by at most a constant factor
under two flips. Inside any block containing a low pivot,
$$
                  \sum_{j\in C}u_j\le C_p R\log(2b).
$$
Indeed each such $2^{\ell_C}$ is at most a constant times $R/L$.
The near list is common to every site in the block and contains at
most $3L$ sites. Apply (2) on that list and sum over the central
block only. These estimates are uniform even when the bit string
is incompatible with the fixed labels.

For each unordered pair keep the orientation $a_i>a_j$ and skip ties.
By antisymmetry its contribution to $[A,B]$ is $a_i-a_j$ times the
commutator of the two unweighted clipped flips. Its coefficient at
$|z^{ij}\rangle$ is
$$
 (a_i-a_j)\big(
 \widehat h_j(z)\Delta_j\widehat h_i(z)
       -\widehat h_i(z)\Delta_i\widehat h_j(z)\big).
$$
The taper gives $|a_i-a_j|\le\min(1,|x_i-x_j|/L)$. Use (2), (9)
for $i$ and the $u_j$ bounds for $j$. The absolute coefficient
is at most $C_p m_i(z)u_j(z)/(L+|x_i-x_j|)$. For fixed $i$ the
sum of $u_j/(L+|x_i-x_j|)$ on low sites is at most
$C_p R\log^2(2b)/L$. This follows by summing the preceding block
bound against inverse block distances, including the central and
adjacent blocks at cost $O(1/L)$ each per unit mass.

Propose $i$ on the high list with weights $m_i(z)/(Cb\log(2b))$,
then $j$ on the low list with weights $u_j(z)/(L+|x_i-x_j|)$
divided by the uniform sum bound. Reject pairs with $a_i\le a_j$.
At $z^{ij}$ use the same proposal. Both weights change by at most
a constant factor and nonzero proposals have polynomial inverse
bounds. These distributions use a constant number of full scans.
Compute the signed coefficient on the indicated flips and use the
matched proposal rule. This proves (14).

Use the first-order product $S(t)=e^{-itA}e^{-itB}$. Its generator
$G(t)=\mathrm i S'(t)S(t)^\dagger$ satisfies
$$
 A+B-G(t)=\mathrm i\int_0^t e^{-ivA}[A,B]e^{ivA}\,dv .
$$
Hence $S(t)^\dagger e^{-it(A+B)}$ has generator
$S(t)^\dagger(A+B-G(t))S(t)$. A uniform integral register, (14)
and the high and low evolutions give a block at scale
$t_0\Lambda_\times$. The normalized time through $t_0$ is at most
$O_p(b^{2\delta-\alpha-\tau}\log^3(2b))$, bounded by (13).
Use a truncated time-ordered series, with the same preparation,
sorting and precision conventions as §3, then apply $S(t)$.
Only the **first** commutator crosses this split. The potentially
large higher commutators between strong neighbors are included
in the grouped high simulation.


## 5. Corrected product simulation on low sites

We give the changes to
[the corrected product construction, §3](square-batch.md#3-correcting-each-product-step-at-logarithmic-precision-cost).
The global public bound at a low pivot is $R=O(b^{1-\alpha})$.
Use the exterior spectator cache of §4, now with sites outside the low list
frozen. Within each recursive sublist $I$ of $s$ low sites freeze
the remaining bits and use their contributions as additional cache
entries. These entries are controlled by actual spectator bits,
which are unchanged over the call in question.

### A connected bound without a Pauli expansion

For an ordered list of $p+1$ pivots $i_0,\dots,i_p$, consider the
nested commutator starting at $i_0$ and successively commuting with
each new pivot Hamiltonian in (6). It sends each string to its XOR
with the multiset of pivots, times a scalar. That scalar is bounded by
$$
 C_p R^{p+1}
       \prod_{k=1}^p\left(\sum_{j<k} w_{i_k i_j}\right).      \tag{15}
$$
To prove this, at stage $k$ also bound the mixed differences of its
scalar at distinct external sites $T$ outside the pivots, for
$k+|T|\le p$. Multiply the bound through stage $k$ by
$\prod_{\ell\in T}\sum_{j\le k}w_{\ell i_j}$, and allow constants
depending on $p$. The base case is (8). If the old scalar is $f$
with total XOR mask $u$, and the next pivot is $i$ with scalar $g$,
the new scalar up to sign is
$$
          g(z)\Delta_i f(z)-f(z)\big(g(z\oplus u)-g(z)\big).
$$
At a fresh pivot the first difference supplies the connecting sum
by induction. In the second term telescope the mask into distinct
single flips at previous pivots and use (8). For a repeated pivot
the connecting sum is at least one, so simple differences of bounded
terms suffice. External differences split between factors by the
discrete product rule, with shifted bit arguments. All estimates
are uniform in the shifts. The induction therefore holds also
with those differences, proving (15).

For any partition of $I$ into groups, the sum of the corresponding
$p$-fold group commutators, restricted to any efficiently testable
schedule as in the product construction, has a block encoding at
normalization
$$
                  C_p s R^{p+1}\log^p(2b).                  \tag{16}
$$
Each group is assumed to occur in only $O_p(1)$ stages with bounded
coefficients. Draw the initial pivot uniformly over $s$ positions.
For each new pivot choose a previous position uniformly and then
a rank offset with probability at least
$c/((1+|r|)\log(2b))$ for each legal offset $r$, including zero.
One can use dyadic distance bands and reject out-of-range choices.
The marginal over the preceding position thus dominates the relevant
sum in (15) up to $O_p(\log(2b))$, because sorted ranks differ by
no more than actual contents. Use the **marginal** probability in
the rotation, obtainable by summing over the $O_p(1)$ preceding
positions. The auxiliary choice is retained and reversed with the
proposal. Equivalently prepare each next pivot directly by a scan
of the active list. All proposals here depend only on the site
list and the sampled indices.

Draw stage occurrences from their constant-size lists and reject
disallowed schedules. Compute the scalar of the nested commutator
on the current string by the at most $2^p$ ordered products of
flips. A scan of the active list and the cached factors suffices
for each of these $O_p(1)$ evaluations. Insert that scalar, including
its sign, divided by (16) times the proposal probability. Erase the
arithmetic and apply the total XOR. Reverse the move preparation.
This costs $\widetilde O_p(s)$ gates, also when a selected term has
its own conjugating prefix. In that case put the prefix and its
inverse around the **entire** scalar-times-XOR block. The scalar
must be computed on the string in the selected frame.

### Recursion and time scale

Choose $p$ even with $(p+1)(\alpha-\delta)>1$. At a nontrivial
node split the list into $m=\lceil b^\gamma\rceil$ consecutive
groups as evenly as possible, with $\gamma>0$ arbitrarily small
and fixed. Use the symmetric order-$p$ product of these groups.
Write it $S(t)=\prod_j e^{-it B_j}$ with signed coefficients of
magnitude at most one after constant subdivisions. Write
$\mathcal A_j(t)$ for conjugation by its $j$th exponential. The
exact generator is
$$
 G(t)=\sum_j\mathcal A_1(t)\cdots\mathcal A_{j-1}(t)B_j .
$$
Its Taylor coefficients through degree $p-1$ agree with the
constant target sum. Expand the conjugations from inside to outside
with a remaining budget $q$, initially $p$. Retain powers through
$q-1$, reducing the budget by the degree used. At the integral
remainder
$$
 \int_0^1\frac{(1-v)^{q-1}}{(q-1)!}\,
       \mathcal A_j(vt)(-\mathrm it\,\mathrm{ad}_{B_j})^q\,dv
$$
stop and leave the outer conjugations intact. All lower polynomials
cancel in the generator difference. The remaining contributions
are $p$-fold commutators with stage indices nonincreasing from inside
to outside, strictly below the original term's stage. The stage
multiplicities and the remainder variable determine the bounded
factorials and weights. This is exactly the schedule covered by (16).
No sum over all stage tuples is charged. A masked pass over stages
executes an arbitrary selected prefix including a partial last stage.

As in §4, conjugate the generator difference by $S$ and integrate
the correction. Its normalized time is at most
$$
 C_p s (R t_0)^{p+1}\log^p(2b)
       \le C'_p b^{1-(p+1)(\alpha-\delta)}\log^p(2b)=O_p(1).
$$
A singleton just rotates its bit about $X$ using the cached
coefficient. Each larger node uses polylogarithmically many passes
over its children, with $\widetilde O_p(ms)$ additional gates per
pass for preparing and erasing their caches from the parent list.
The depth is $O_\gamma(1)$ since $m$ uses the root cap throughout.
Within a level the sum of list capacities before repeated calls
is $O(b)$ by balanced splits, stopping at singletons. Thus one
low evolution through $t_0$ costs $\widetilde O_{p,\gamma}(b^{1+\gamma})$.
These recursions never amplify an irrep extraction or a call to
the full transform.


## 6. Compiling the controlled operations and the error budget

**Field evaluations.** A list of $s$ active sites has records for
the contents, physical qubits, original block numbers, fixed labels
and cached spectator contributions. For each target $x$ the logarithm
of a product from source $j$ is a difference of the two log distances
to $x_j+s_j$ and $x_j$. The [dyadic log-potential algorithm](../induction/time-cuts.md)
evaluates the lists of sources and targets in $\widetilde O(s)$
gates. Keep the original source identity for omissions and test
zero distances by sorted joins. The same procedure works within
each pair of blocks consisting of one target block and one of its
three near blocks. Group sources and targets by the block of the
**unshifted** source, making three copies. All the separate near
computations batch by adding the block key to the dyadic sorts.
The total record count per scale stays $O(s)$. For a far field
subtract the near log sum from the total after omitting all singular
summands in both computations. Those summands occur only in the near
set. For a near product restore a zero flag for a true zero numerator
and omit the self factor. To obtain $m_i$ exclude both unit-distance
sources, also by sorted joins. This handles the field at an occupied
block's first point even if that point is itself a source.

The same calculations update a child's caches from its parent's
list by taking only the sources outside the child. Sum the new
logarithms into the old cached values and combine zero flags.
No ancestor list is revisited. Reverse the cache computation after
the child while those spectator bits still have their original
values. High and low layouts and their inverses depend on fixed
labels and geometry. The assigned high capacity is public by (5),
and the low list can be padded to $b$. A child split on a padded
list simply masks empty pivots. Rank proposals can use contiguous
active ranks after compaction or reject absent terminal slots.
Use fixed empty branches for an empty list, for no free sites, or
for a zero-length run.

**Numerical decisions.** The ideal label preparation can be compared
directly with approximate fields. Across an integer the amplitudes
of the basis components that change support tend to zero, and the
whole vector is Lipschitz. Prepare the adjacent pair by one rotation,
add its offset to the floor, and clear the branch bit using the
computed floor and output label. Uncompute the field from the
unchanged string. In (10) the local basis candidates can change
order at a rounding boundary. Analyze the projected block by
summing over its four ranks first. The implemented sum approximates
the difference of the two continuous vectors regardless of that
ordering. For a direct uniform implementation one may instead
enumerate four signed contributions using a **common** local
integer origin, taking the union of both rounded supports and
combining equal basis coefficients before the flag rotation.
Use a fixed margin in the bound for the rotation and field precision
much finer than $1/N$. Each nonzero far proposal has inverse at
most polynomial in $N$, apart from the $h_i$ factor which cancels
identically in (10). For zero $h_i$ use an exact zero mask.
The label-controlled splits of §4 compare integer exponents to
public rounded dyadic thresholds and require no tests on small
quantum amplitudes.

Every nonzero elementary product of (1) on a subset of indices
lies between $b^{-O(1)}$ and $b^{O(1)}$ by the harmonic bound on
the log factors after exact zero tests. The numerical cutoff is
a fixed polynomial on a bounded interval with continuous joins.
In particular one never divides by a small cutoff value or a small
commutator. The positive proposals based on $m_i$, the harmonic
distances and the rank offsets have polynomial inverse bounds.
For (16) evaluate signed differences to fixed **additive** accuracy,
using polynomially many guard factors for the division by the
proposal, even when the difference is nearly zero. All estimates
are uniform for fixed $p,\gamma,\delta,\alpha,\tau$. Rotations use
square roots of clipped probabilities or a signed amplitude with
a unit complementary component. Constant-factor slack is allowed
in every normalization. Standard reversible elementary arithmetic
and finite-basis synthesis with $O_{p,\gamma}(\log(2N/\epsilon))$
bits, enlarged by fixed constants for the accuracy budgets below,
give polylogarithmic overhead per scalar operation.

**Series and amplification.** Each bounded normalized time can be
split into a constant number of pieces with sum of absolute series
weights at most two. For (12) choose $c$ small enough directly.
For the time-dependent unitary corrections in §§4–5 the integrand
is the generator in the product frame even for segments starting
at a positive time. Its absolute Dyson tail is bounded by the
exponential tail at the public normalized time. Truncate at order
$O(\log(2/\xi))$ for block tolerance $\xi$. A differentiated
integrand in each formula has polynomial operator norm for fixed
parameters. This follows by differentiating the real unitary
exponentials, bounded powers of time and the fixed-order remainder
weights. There are only polynomially many stages in a pass, and
no measurement or time-dependent classification. Sorting rounded
time samples changes each ordered coordinate by at most one mesh
unit. A mesh of inverse polynomial width in $N,1/\xi$ therefore
suffices by telescoping. Only its binary registers are required.

Use a separate block workspace per factor and pad the series to
normalization two with a zero block. For a compressed block $X$
approximating the target unitary divided by two, one oblivious
amplification step has block $3X-4XX^\dagger X$. This is within
$O(\xi)$ of the target and the orthogonal leakage has norm
$O(\sqrt\xi)$ on every input. The amplified unitary therefore has
clean vector error $O(\sqrt\xi)$. No amplification is needed for an
individual move, label, selected frame or term of (12). For adjoints
of clean unitary implementations the same vector estimate follows
by applying the forward error bound to the ideal inverse image.
At the next level, first reason with exact clean lower evolutions
and then substitute their compiled circuits, using fresh scratch
or scratch that is clean along the ideal comparison. A gate hybrid
charges each actual call and its adjoint once, including inside the
amplification steps. The nesting depth of simulations is fixed for
fixed exponents. The number of occurrences is polynomial in $b$
and the logarithmic accuracy parameter. Inverse-polynomial budgets
in $N,1/\epsilon$, squared at block-to-vector conversions, suffice.
This comparison requires correctness of a fixed-label evolution
on **all** strings, as established by (6)–(9), rather than only
on the vectors that initially produced a label.

**Total.** The extra layers of §§3–4 use only polylogarithmically
many calls per time step. The step costs
$\widetilde O_\eta(b^{1+\gamma})$ and $O(b^{1-\delta})$ steps
give the constant rotation in §1. Choose $\delta$ arbitrarily close
to $1/3$ from below, then $\tau,\alpha$ as in (13) and $\gamma$
arbitrarily small. This proves the proposed $5/3+\eta$ exponent
for the equal-sign exchange. Small fixed caps may use the direct
finite matrices.


## 7. Applying it to arbitrary controlled permutations

Use the [band schedule](band-routing.md) and
[the equal-sign variant, §4](square-batch.md#4-a-subquadratic-controlled-permutation).
Let $w$ be a public chunk capacity, $e=1/\ell$ the band width in
the exponents, and $a\le c$ the two row exponents. Each band admits
a seed with $w^{a+e}$ horizontal or $w^{1-a}$ vertical runs, rounding
as in the band schedule. Either choice has total harmonic public
run capacity $\widetilde O(w)$. The cost of changing seeds by
irrep extraction is accounted for separately.

* When $c\le1/4$, seed both horizontally. Split the runs once into
  subruns of cap $\lceil w^{3/4}\rceil$. Each side has at most
  $\widetilde O(w^{1/4+e})$ subruns. Each pair crosses by §6.
  With signed-exchange slack $\eta_0$ the total cost is bounded by
  $$
    \widetilde O\left(w^{1/2+2e+(3/4)(5/3+\eta_0)}\right)
      =\widetilde O\left(w^{7/4+2e+3\eta_0/4}\right).
  $$
* For $a\ge3/4$ use the transposed vertical construction.
* Otherwise use the first band's horizontal seed against the second
  band's vertical seed. The [local mixed exchange](../induction/routing.md#local-cost-of-a-mixed-exchange)
  costs the sum of the run caps up to logarithms, so the total is
  $\widetilde O(w^{2-c}+w^{1+a+e})=\widetilde O(w^{7/4+e})$.

There is no chain promise on either endpoint of an exchange. A
signed run restricts to its character on every consecutive subdivision.
Expand and recompress on the desired subdivision before an entire
crossing, with the inverse conversion afterwards. The composite
permutation preserves each internal order. For a single orientation
change use [the signed skew preparation](../induction/skew-calendar.md) on
each public run. With length $h$ and at most $h$ chains this costs
$\widetilde O(h^{3/2})$, summing to $\widetilde O(w^{3/2})$
per band conversion. This step includes recompression of variable
subrun lengths determined by unchanged controls.

The number of reseeding stages remains $O_\ell(1)$ per chunk.
While collecting one index $a\le1/4$ through higher indices use
the horizontal seed on the moving band, with partners horizontal
through index $1/4$ and vertical thereafter. At $a\ge3/4$ use
vertical throughout. In the middle use horizontal against vertical.
Reverse on uncollection. Between collected groups only one pair
of indices is active. These choices work with the saved chunk shape
and the carrier restoration of the band schedule.

For completeness, write $P(b)$ for the arbitrary controlled action,
$U(b)$ for the fixed gather, $T(b)$ for the panel exchange and
$F(b)$ for the project's existing full transform with cost
$\widetilde O(b^{5/3})$. With fixed subdivision $M$ and
$w=\lfloor b/M\rfloor$ the recursive panel charge remains
$O_\ell(M)(P(w)+F(w))$. Variable offsets use the surrounding window
with the permutation extended by fixed points. There is no factor
depending on the ambient shape. The gather has two half-size
gathers and one panel, and the arbitrary action two half-size
actions and two gathers. Choose any $p_*>7/4$ and $e,\eta_0$ small
enough that the displayed nonrecursive exponents are strictly below
$p_*$. In units of $A b^{p_*}$ give the gather a small fraction
of the action budget and the panel a small fraction of the gather
budget. Both half-size sums have limiting ratio $2^{1-p_*}<1$.
The panel's recursive fraction is bounded by
$$
 O_\ell(M^{1-p_*})+
 O_\ell(A^{-1}M^{1-5/3}b^{5/3-p_*}).
$$
Fix $M$ large and then $A$ large to absorb these terms, additive
work and base cases. The common logarithmic factor can be fixed
at the top. The simulation subroutines do not contain the recursive
extractions, so a polynomial gate hybrid suffices throughout.
This gives $\widetilde O_\eta(b^{7/4+\eta})$.

## 8. Checks and scope

The [finite reference](../../../experiments/skew_uniform.py) and
[tests](../../../tests/test_skew_uniform.py) check the label defect,
its tensor telescoping, the Duhamel sign and projection, the
residue estimates, and the connected finite-difference bound.
The tests also sum the overlapping high and low commutator exactly.
They do not certify the gate estimates or the full recursion.
The width dependence in the equal-sign crossing is now independent
of the ambient size. The fixed-union identity (1) still does not
itself represent the addition and deletion of matching vertices
in an open growth region.


## 9. A different bound that closes the short-interval gap

**Rounded-cut argument (§§9–10).** Choose a virtual tableau with
a prefix endpoint obtained by rounding row lengths. The prefix
transform cancels by intertwining. This leaves two mixed sweeps
and a stable exchange on an interval whose intermediate shapes
have few corners. The argument uses mixed signed cells, mixed
exchanges, signed preparation and irrep extraction.

The cut identity (18), its phase (19) and the implementation of the
active exchange apply to any rounding scale. There are three ways
to choose that scale. The [three-halves proof](three-halves.md#3-a-panel-at-every-ambient-scale)
uses a single size-dependent rounding. Section 10 refines it one
bit at a time. In §§9.2–9.5 we instead give the parameters for
the conditional [elongated-band reduction](skinny-bands.md).
Only the conclusion in §9.5 assumes a subcubic balanced rectangle.

Let $N$ be the common ambient cap of that reduction and $0<s\le1/128$.
Put $\sigma=s/4$, $e=1/\ell\le\sigma/4$. We show a panel bound
with nonrecursive cost
$$
           \widetilde O_{\ell,M,J}(b N^{1/2-\sigma/4})
               \qquad (b\le N^{1-s}),                         \tag{17}
$$
and the same recursive structure as
[the slab accounting](skinny-bands.md#4-preventing-a-quadratic-number-of-expensive-recursive-calls).
The choice of $e$ can be made smaller. $M,J$ are sufficiently large
fixed subdivisions in this section. The endpoint construction itself
costs $\widetilde O(b+N^{1-\sigma})$ when used. It fits (17) above
the direct quadratic cutoff, as checked in §9.4.

### 9.1. Canceling a prefix of the color induction

Take an interval from $\kappa$ to $\mu$ of length $d\le2w$,
$w=\lfloor b/M\rfloor$. We want the stable exchange of two consecutive
bands of right letters. First consider bands seeded with horizontal
runs. In the [virtual left color induction](skew-action.md)
choose a prefix ending at a partition $\lambda\subseteq\mu$ and then
a suffix of vertical strips ending at $\mu$. For the prefix choose
the row-reading tableau of $\lambda$. In the suffix the strips
can occupy many different columns. Use the **normalized signed
chain** of these strips as the virtual left vector. This is a
unit vector fixed up to its character by the prescribed left
subgroup. The right action does not change it. No individual
standard tableau needs to be alternating across these columns.

Let $R(g)$ permute the $d$ input positions of the color transform,
including the permutation sign within each negative color. Under
the full transform $U$, this is the skew Young action on the
right path and identity on the virtual left index. Factor
the color transform as $U=V P$ where $P$ processes just
the prefix, with the suffix colors still pending. At the cut one
has a new prefix chain ending at $\lambda$, an old suffix chain
from some $\xi$ to $\kappa$, and a word of $d$ positions. Each
position contains either a pending suffix color or an active letter
of a skew path from $\xi$ to $\lambda$. For a general input to
$P$ the new endpoint can vary. The suffix transformation $V$ leaves
the entire new prefix chain fixed. Thus $V^\dagger$ started at our
virtual vector only needs the indicated $\lambda$ sector. For
the proof all chains of the full color transform may be kept.

The conjugated action $P R(g)P^\dagger=R_{\rm cut}(g)$ has these
rules for an arbitrary right permutation $g$.

1. Route the active mask and the pending colors by $g$.
2. On the active skew word apply the Young action of the permutation
   from its input ranks to its output ranks. These ranks count only
   positions with active letters, in increasing position order.
3. Multiply by the sign of the induced rank permutation within every
   pending negative color. Both boundary chains are spectators.

Indeed at fixed pending positions and colors $P$ is the ordinary
prefix color transformation on just the active subsequence with
its own old endpoint $\xi$. It intertwines permutations on these
ranks. The pending colors label a disjoint part of the alphabet,
so no equality or character phase arises in a crossing of active
and pending slots. For two pending positions only equal negative
colors give a minus sign. Equivalently these statements verify
each of the three types of adjacent generator at the cut. The
recovery of the mask from the output is by the inverse permutation.
This proves the desired conjugation on the full direct sum, and
$$
             U R(g) U^\dagger
                =V R_{\rm cut}(g) V^\dagger .                \tag{18}
$$
Implement the right side in the order $V^\dagger$, the cut action,
then $V$. The prefix tableau stays fixed in this direct sum, so
a compressed $\lambda$ and the suffix strips suffice. The circuit
never builds the explicit prefix tableau or executes $P$.

For the panel exchange the cut is particularly simple. In a
horizontal right run the active subword is a normalized horizontal
strip and each pending vertical color occurs at most once. To see
this, standardize the representative with its active slots first
and remaining colors increasing. The stabilizer imposes the
positive character on the active slots and excludes a repeated
negative color. The orbit vector is the uniform normalized shuffle
of this active strip with the distinct pending colors. No phase
occurs in a permutation of distinct pending colors within one run.
Different masks and colors are orthogonal in the uncompressed cut.
This gives the canonical compressed coordinates used by the
opposite-sign cells of $V$.

If the two bands are $X,Y$, each with several runs, write $n_{iX}$
and $n_{iY}$ for the counts of pending color $i$ in these bands.
A stable exchange moves the pending **columns of the hit table**
with their runs and contributes
$$
                    (-1)^{\sum_i n_{iX} n_{iY}}.              \tag{19}
$$
Within each run the order and the normalized shuffle are unchanged.
The active letters undergo exactly the stable exchange of the two
active panels. Their lengths are sums of the actual run lengths
minus the pending column sums. Thus (19) and the active operation
are independent of any particular placement in the orbit vector.
There is no summation over masks in the implementation.

Apply $V^\dagger$ with the original run order. Expand the active
strips, apply the active panel exchange to ordinary words, then
recompress on the transported run lengths. Use (19) and route the
pending table. The old suffix chain and the pending totals per color
are unchanged. Apply $V$ with the exchanged run order. The compressed
right character is preserved because stable transport conjugates
each run subgroup to its copy in the new order. In particular the
final recompression is on its ideal image. The shape $\xi$ can be
obtained from $\lambda$ and the active strip increments or from
the old suffix. The two active lengths, any temporary ranks and
the sign data can all be cleared against the moved columns and the
known band order. There is no retained order label. Outside the
signed compression (18) applies on the entire right representation,
so the restored virtual left vector has precisely its initial phase.
Any appearances of intermediate total shapes other than $\mu$ in
$V$ are allowed. One must not project onto $\mu$ inside that operation.


### 9.2. A rounded endpoint and all possible active subshapes

Take $L_0=\lceil N^{1/2-\sigma}\rceil$ and set
$$
 \lambda_r=L_0\lfloor\mu_r/L_0\rfloor,\qquad
 \lambda_r^{(j)}=\min(\mu_r,\lambda_r+j),\quad
                           0\le j\le L_0.
$$
All these sequences are partitions, as componentwise minima of
decreasing sequences. Each step is a vertical strip, adding one
cell in precisely the rows whose residual is at least $j$.
These are the suffix strips of §9.1, with empty steps masked.
The full tableau prefix of area $|\lambda|$ is **never constructed**.

Every shape $\theta$ on any active path at the cut satisfies
$\theta\subseteq\lambda$ and $|\lambda|-|\theta|\le d\le b$.
Consequently, for $b\le N^{1-4\sigma}$, the number of distinct
positive row lengths of $\theta$ is at most
$$
                         C_* = O(N^{1/2-\sigma}).              \tag{20}
$$
Indeed at most $N^{1/2-\sigma}$ rows of $\lambda$ have length
exceeding $N^{1/2+\sigma}$. Its remaining positive rows have only
$O(N^{2\sigma})$ distinct lengths by rounding. On a single plateau
from which $d_j$ boxes were deleted, $r$ different resulting
lengths cost at least $0+1+\cdots+(r-1)$ deletions. Sum
$1+\sqrt{2d_j}$ over plateaus. Cauchy–Schwarz gives an additional
$O(N^{2\sigma}+\sqrt{b N^{2\sigma}})$, proving (20). This is a
bound on **every** active word and every ordering between its
endpoints. It is independent of the carrier label and of how
the hits are distributed over the suffix.

Only $\widetilde O(b+L_0\sqrt N)$ setup gates are needed, even
when the original interval does not supply explicit endpoints.
Sort its cells by row. On a changed row set the outer length to
the maximum occupied column, on an unchanged interval of rows use
the next changed row's outer length, and below the last change
use zero. Subtract the occupied count on each row for the inner
shape. As in [the endpoint argument](skinny-bands.md#4-preventing-a-quadratic-number-of-expensive-recursive-calls)
the inner length just above an unchanged gap is at least the
original outer length in the gap, so these are valid endpoints
of no greater area and leave all actual coordinates unchanged.
Represent gaps by their endpoints, without expanding their rows.
The $O(b)$ records coalesce into at most $O(\sqrt N)$ constant
plateaus by the area bound. One scan of these plateaus computes
$\lambda$ and a scan per $j$ computes the entire compact strip
of $\lambda^{(j)}/\lambda^{(j-1)}$ by merging adjacent equal
column positions. Thus every suffix strip has $O(\sqrt N)$
records even if its physical length is very large. The lengths
also come directly from the same scans. All input endpoint data
erase from the invariant set of output cells. In the case of
empty bands a masked identity suffices.

The inverse and forward sweeps in (18) use the ordinary opposite-sign
open cells, costing $\widetilde O(\sqrt N)$ per pair, including
the compact boundaries. A moving V strip has room for $O(\sqrt N)$
interval records and a moving H strip has the same cap or its
smaller public length cap. Update only the active cell and its
adjacent boundary data. The dense pending table has one bit per
pair. Row and column sums, sign and table routing cost a constant
number of scans up to logarithms. This accounts for long vertical
strips without writing their individual boxes.

### 9.3. Implementing the central panel and its extractions

Apply **one level** of the [ordinary band panel](band-routing.md)
to the two active subsequences, using a secondary chunk bound
$u=\lceil w/J\rceil$. There are $O(J)$ chunks. This level uses
$O_\ell(J)$ calls each to $P_N(u)$ and $F(u)$, and a fixed number
depending on $\ell,J$ of band-pair crossings. The hypothesis of
that panel holds for arbitrary active words. In particular there
is no extraction on a mixture of active and pending positions.
All active shapes encountered by an ideal index change remain
within $\lambda$ and within $b$ deletions of it. More explicitly,
the group actions in an extraction preserve both endpoints of the
active skew interval, and (1) of the band routing note acts in
that same representation for every carrier and every copy.
A replacement of a carrier index is inside its copy, irrespective
of the labels initially used to seed the external right bands.
The extraction may leave the individual horizontal strip lines
temporarily. This is why the active interval is expanded into
ordinary words **before** its panel algorithm. The outer suffix
sweeps are not invoked on its intermediate states.

Within the active panel's nonrecursive work, a horizontal strip
uses at most one changed row per plateau of its initial shape,
plus one possible new row. A vertical strip obeys the transposed
statement, with the same number of distinct lengths. Equation (20)
therefore bounds every mixed exchange by $\widetilde O(C_*+1)$
via [the local ribbon calculation](../induction/routing.md#local-cost-of-a-mixed-exchange).
There are $O_{\ell,J}(w^{1+e})$ such run pairs. Signed conversions
in the panel and immediately around it can even use the elementary
one-box law for $\widetilde O_{\ell,J}(b(C_*+1))$ gates. This
bound uses the endpoints of each completed substrip in the
interval, hence also applies to that law's internal residual
strips. No $\sqrt N$ table is allocated at a short ribbon crossing.

All chunk and band lengths at this level are computed from
unchanged capacities, saved irrep shapes, the cut's two lengths
and the current public stage. For a recursive supported action
of width $u$ use the usual surrounding window in the active word
if it has enough positions. Otherwise pad temporarily by row-one
boxes at its known endpoint and extend the permutation by fixed
points. This padding is only for a recursive action charged at its
full ambient rate. It is erased before the next compressed
crossing. The parent cap convention $N-b$ and child cap $N-u$
from the slab argument applies since $u\le b/2$. Padded shape
labels do not enter the proof of (20). Segment compaction and
its inverse preserve the actual order inside each active list.


### 9.4. Exponents at every short and intermediate scale

For $b\le N^{1/2-\sigma/4}$ use direct adjacent generators,
at cost $\widetilde O(b^2)$ within (17). Otherwise assume
$$
              N^{1/2-\sigma/4}<b\le N^{1-4\sigma}.
$$
In this range the setup cost of §9.2 is at most
$\widetilde O(b N^{1/2-3\sigma/4})$. Use the [complete-row bands](band-routing.md#2-the-row-bands)
and the [small-slab conversions](skinny-bands.md#4-preventing-a-quadratic-number-of-expensive-recursive-calls)
with secondary width $u$, permitting separate reseeds at each pair
of bands. For ordered row exponents $a\le c$ put
$Z=N^{1/2-\sigma/2}$. Use these cases in order.

* If $w^{1-c}\ge Z$, give both bands horizontal seeds. Through
  the entire vertical suffix the number of right runs is
  $O_J(w^{c+e})$. The two sweeps together cost
  $$
       \widetilde O_J(\sqrt N\,L_0\,w^{c+e})
            \le\widetilde O_J(b N^{1/2-\sigma/2+e}).
  $$
* If $w^a\ge Z$, use the transpose of the whole interval with
  both bands vertical in the original coordinates. Now the right
  run count is $O_J(w^{1-a})$ and the same estimate holds.
  Include the parity change on the ordinary input and output
  words and the sign of the whole block permutation. This is
  precisely the ordinary sign twist of the stable exchange.
* In the remaining case use H against V directly. Since
  $w^{1-c}<Z$ and $w^a<Z$, the sum of public length charges is
  $\widetilde O_J(w^{2-c}+w^{1+a+e})
                  =\widetilde O_J(b N^{1/2-\sigma/2+e})$.

The active panel in each of the first two cases costs
$\widetilde O_{\ell,J}(b N^{1/2-\sigma+e})$ beyond its recursive
calls by (20). For conversions away from this cut use the
[batched preparation](../induction/skew-batching.md) with per-run cost
$\widetilde O(h N^{1/3})$ at length cap $h$, or the stronger
[calendar bound](../induction/skew-calendar.md). The total padded length
per fixed stage is $\widetilde O_{\ell,M,J}(b)$. Since
$e\le\sigma/4$, all nonrecursive costs fit (17).

Initial chunk extractions and their inverses cost $O_\ell(M)$
calls of cap $w$. The $O_\ell(M^2)$ band pairs each use at most
$O_\ell(J)$ secondary extractions for the outer slab orientations
and for §9.3 together. Thus the full recursive panel charge is
$$
 O_\ell(M)(P_N(w)+F(w))
           + O_\ell(M^2 J)(P_N(u)+F(u)).                    \tag{21}
$$
Constants in this expression are independent of $M,J$. Empty
branches and coherent lengths are handled by the same public
capacities, with no extra recursion at an individual cell.
No amplitude amplification encloses (21).

### 9.5. Conditional consequence for the full QFT

Assume the [balanced open-star hypothesis](skinny-bands.md)
with saving $\Delta>0$, including the promised dimensions, incoming
edges, internal matching and complete clean inverse. Fix
$0<s\le\min(\Delta/128,1/128)$, $\sigma=s/4$, and
$e=1/\ell\le\sigma/4$. The long-interval and full-grid nonrecursive
terms there are $\widetilde O(N^{3/2-2s})$ for $b\ge N^{1-s}$
and at full size, respectively. For the shorter panels use (17).
For example choose
$$
 q=1+\sigma/16,\qquad \beta=1/2-\sigma/8,\qquad
                  p=q+\beta=3/2-\sigma/16 .
$$
Then $b N^{1/2-\sigma/4}\le N^\beta b^q$ for all $b$, and
$\beta+(1-s)q>3/2-2s$. There is slack for the additive work
in both ranges. The full transform uses the $n^p$ budget at its
own size $n$, with a common ambient cap a fixed multiple of $n$.

For simultaneous induction take budgets $A N^\beta b^q$ for the
controlled action, successively smaller fixed fractions for the
gather and panel, and $A' n^p$ for the full transform. Use a common
logarithmic factor. The two half-size sums have limiting ratio
$2^{1-q}<1$. First make $A/A'$ small enough for any whole-word
actions in the full grid at ambient $O(n)$. Relative to its panel
budget, (21) is at most a fixed constant times
$$
 M^{1-q}+M^{2-q}J^{1-q}
   +(A'/A)(M^{1-p}+M^{2-p}J^{1-p})(b/N)^\beta .
$$
The same subdivision choices absorb the smaller extractions in
the full grid and the long panels. Choose $M$ then $J$ sufficiently
large, then scale $A,A'$ together for additive work and the finite
bases. At each length first prove the panel, gather and controlled
action bounds, then the full bound, using the common ambient cap
convention in §9.3. Whole-word calls at a given size are made in
this order. Equivalently one can state the action bound for all
ambient caps of a given size with actual shape area at most $N-b$
and instantiate it at $N=2n$ in the full grid. Smaller full
transforms use their own $2n'$ ambient cap. The same polynomial
gate hybrid as in [the band proof](band-routing.md#5-simultaneous-induction)
charges all approximate extractions, sweeps and conversions.

This gives the conditional exponent $3/2-s/64$ for the full
transform. In particular a subcubic circuit in the side length
for the balanced open-star rectangle alone suffices under the
other existing gate proposals. **No such circuit is supplied here.**
The conditional deduction does not use the simulation of §§1–7.

The [rounded-suffix checks](../../../tests/test_skew_uniform.py) build the
compressed suffix $V$ directly from opposite-sign cells with no
prefix transformation, use (19), and compare every column from the
prescribed virtual seed against the ordinary stable exchange.
They include every output coordinate, including leakage from that
seed. Across eight small examples the maximum discrepancy was below
$5\cdot10^{-16}$ in Euclidean norm. Omitting (19) gives error
greater than $0.5$ on each. The independent [cut checks](../../../tests/test_color_cut.py)
test adjacent generators on uncompressed active and pending slots.
Random plateau deletions test the combinatorial count. These are
component checks rather than an asymptotic gate certification.

## 10. Binary refinement of the rounded endpoint

The [single-scale proof](three-halves.md) charges every cell of
a virtual sweep at the ambient corner bound. Instead refine the
rounded endpoint one binary digit at a time and allocate registers
according to the number of corners at each level. The proposed
cost becomes
$$
                    \widetilde O(N^{1/4} b^{5/4})             \tag{22}
$$
for an arbitrary controlled action and a panel in ambient cap $N$.
This includes the recursive calls under the joint induction in
§10.4. Compared with $N^{3/10}b^{6/5}$ this saves a factor
$(N/b)^{1/20}$. The full-transform exponent stays at $3/2$.

For $b\le N^{1/3}$ the direct quadratic circuit satisfies (22).
Otherwise take $L$ the next power of two at or above $(Nb)^{1/4}$
and put $V_0=N/L$. Use the prefix $\lambda_r=L\lfloor\mu_r/L\rfloor$
as in §9 but a different vertical suffix. At levels
$t=L/2,L/4,\ldots,1$ use $t$ steps. The virtual prefix after $j$
steps of the current level is
$$
 \Lambda^{(t,j)}_r
    =2t\lfloor\mu_r/(2t)\rfloor
         +j\,\big(\lfloor\mu_r/t\rfloor\bmod2\big)
                        \qquad(0\le j\le t).
$$
Within each plateau of the first summand the selected rows are
the top rows. Adjacent plateaus differ by at least $2t$ before
the additions. Thus every displayed sequence is a partition,
each increment is vertical, and the end of a level is precisely
the beginning of the next. The last endpoint is $\mu$. The total
number of steps is $L-1$, including empty ones.

### 10.1. A changing corner cap

In a fixed virtual prefix of level $t$, at most $N/V_0=L$ rows
come from rows of $\mu$ longer than $V_0$. In the remaining rows
the fixed virtual prefix has at most $O(1+V_0/t)$ positive
plateaus. As in §9.2, the number of distinct row lengths of
**every** subshape within $b$ deletions is bounded by
$$
 C_t=O\left(L+\frac{V_0}{t}+
                         \sqrt{\frac{b V_0}{t}}\right).       \tag{23}
$$
One can use $O(\sqrt N)$ whenever smaller. To cover integer
rounding in (23), $V_0/t$ is bounded below by an absolute
positive constant throughout $b\le N$. A row of length zero
cannot acquire a positive part by deletion. The initial cut at
$\lambda$ has $O(L)$ corners under the same deletion bound
since $N/L^2\le L$ and $\sqrt{bN}/L=O(L)$.
Consecutive level caps are comparable within constants.
Most importantly,
$$
 \sum_{t} t C_t
   =O\left(L^2+V_0\log(2L)+\sqrt{bV_0 L}\right)
   =\widetilde O(L^2).                                      \tag{24}
$$
The $V_0/t$ term cannot simply be dropped on the finer levels.
The last inequality uses $N/L\le L^2$ for $b\ge N^{1/3}$.


### 10.2. Coherent support through the sweep

The cap applies to **all ideal cell inputs and outputs of the
suffix**, including the forward sweep after changing the active word.
Index its vertices by the number $i$ of vertical steps and the
number $j$ of processed horizontal runs. At the right edge of
the rectangle the shape at $i$ is the fixed virtual prefix
$\Lambda_i$. Let the number of horizontal runs be $r$ and
their prescribed full lengths be $k_1,\ldots,k_r$.

Take $V^\dagger$ in reverse column order $j=r,\ldots,1$ and
within each column in decreasing $i$. On this ideal sweep
every exposed vertex shape $\theta_{ij}$ satisfies
$$
       \theta_{ij}\subseteq\Lambda_i,\qquad
       |\Lambda_i|-|\theta_{ij}|\le \sum_{v=j+1}^r k_v .
                                                               \tag{25}
$$
At the bottom edge the given horizontal path to $\mu$ already
has this property. At the right edge equality holds with zero
deletions. Inverting one cell creates its northwest vertex
$(i-1,j-1)$. Its northeast neighbor $(i-1,j)$ is unchanged,
and each output basis element has a horizontal strip from
the former to the latter of size at most $k_j$. This proves
(25) at the new vertex. The inequalities hold on the entire
span, so the input can be entangled with pending hits, other
bands and external references. In particular the active panel
at the cut uses only shapes within $b$ deletions of $\lambda$.

For the forward sweep after transport, (18) identifies its
**entire ideal output** with the restored virtual seed times
the desired action. The ideal state on each intermediate
frontier equals the inverse of the remaining cells applied to
that output. These inverse cells are an initial part of the
reverse column sweep for the exchanged run order. Thus (25)
applies to the forward direction too, even where cancellation
between histories is required. The proof is about the ideal
state on each frontier. It does not assume an arbitrary input
to the suffix has a fixed virtual output.

Store compact shapes on the frontier. At a cell of level $t$ the
two neighboring vertical indices have comparable caps by (23).
The open mixed cell uses only $\widetilde O(C_t)$ gates, including
ties and its possible star, since the free interlacing coordinates
and three boundary descriptions have this size. A horizontal
strip modifies at most one row in each old plateau, and a
vertical strip can split one plateau into at most two. Local
candidate outputs therefore fit a constant enlargement of the
incoming record bounds. If a register must be compressed further
for the next step, reversibly separate its overflow space and
leave it as scratch. It is zero on the ideal state by (25).
No test is measured. A circuit hybrid compares this trajectory
with approximate local unitaries, including the zero scratch.

There is no whole-frontier copy per cell. For a forward column
$j$, store the old vertical path in slots $0,\ldots,L-1$
with their respective vertical caps. The new top vertex comes
from the horizontal path. At step $i$ read the old slots
$i-1,i$ and the moving new vertex at height index $i-1$.
Replace the old slot $i-1$ by that new vertex and carry the
new southeast vertex as the moving one. The old northwest
vertex and the current hit are consumed by the unitary.
At the bottom, transfer the old bottom endpoint to the
bottom path and finish the new vertical path. This is a
local register permutation around each cell and is reversed
for the inverse sweep. Adjacent cap changes cost $O(C_t)$
records. A single top or bottom endpoint conversion per
column fits the budget.

To initialize the virtual seed scan the compressed $\mu$ once
per level and mark the rows with bit $t$ set, grouped by the
$2t$-plateaus. Their column positions at each $j$ differ by a
known shift. The strip and prefix lists can be replicated in
$\widetilde O(\sum_t t C_t)$ gates. The setup and its reversal
therefore cost $\widetilde O(b+\sqrt N+L^2)$ including synthesis
of the original endpoints as in §9.2. This is within (22).
The pending table, exterior boundaries and their signs also fit,
since each horizontal run can pay the total
$\widetilde O(L^2)$ for its column, including a cap-$\sqrt N$
endpoint conversion.


### 10.3. Dyadic bands, small subruns and additive work

Use complete row bands $[2^j,2^{j+1})$ inside each chunk of
capacity $w$. A band of scale $v=2^j$ has at most $v$ rows
and at most $w/v$ columns. For scales $v\le v'$ use the rounded
suffix with horizontal seeds when $w/v'\ge L$, and its transpose
with vertical seeds when $v\ge L$. In either case the number
of right runs is $O(Jw/L)$ including the small-slab factor.
Use fixed $M$ and the polylogarithmic $J$ of §10.4. In either
case $w\ge L$. This allows the padded count even for short bands.
Refine each run's public harmonic capacity into pieces of cap
$L$ **before** compressing to signed coordinates. This adds
$\widetilde O(Jw/L)$ runs by harmonic padding. The original ordinary seed word
restricts to the indicated character on each piece, whether
it is a row or column of the carrier. Apply the ordinary one-box
conversion separately on these pieces. This avoids a preparation
of any larger signed skew vector. At the return, expand the
pieces and perform the inverse carrier reseeding on the resulting
ordinary words. The internal orders of all pieces are preserved.
The total conversion cost is at most the sum of the squared
piece capacities up to logarithms, hence $\widetilde O(JwL)$.
By (24) the suffix sweeps cost $\widetilde O((Jw/L)L^2)=
\widetilde O(JwL)$ too.

If neither scale condition holds, direct H against V has both
run counts $O(JL)$ before refining. After refinement the added
$\widetilde O(Jw/L)$ pieces fit this bound up to logarithms
since $w\le b\le L^2$. The local mixed exchange costs the sum
of the two piece capacities up to logarithms. Sum this bound
over all pairs to get $\widetilde O(J^2w L)$. The same ordinary
one-box conversions fit.

In the active panel at the cut all shapes have $O(L)$ corners.
An inner dyadic pair at capacity $u$ has at most $u$ mixed cells
since the smaller row scale times the larger band's width is
at most $u$. This panel may keep its inner signed runs whole
because every admissible intermediate strip has the corner cap,
also while deleting successive boxes in the one-box preparation.
Thus ordinary conversions and all local exchanges in this
panel fit (22) outside recursive calls. The numbers of bands,
chunk pairs and subchunks are polylogarithmic. In particular the
setup bound in §10.2 is affordable even once per outer pair.

### 10.4. Recursive charge

Use the public layout of
[the three-halves construction, §§2–4](three-halves.md#2-a-uniform-public-layout).
In particular take a sufficiently large **fixed** $M$,
$D=1+\lceil\log_2(2b)\rceil$, $J=D^{30}$, $w=\lfloor b/M\rfloor$
and $u=\lceil w/J\rceil$ above its fixed base threshold.
Change only the interval cutoffs, the virtual chain, the cap of
the pieces in §10.3 and the action budget. The full grid still uses
the original dyadic slab schedule of that construction and its
$\widetilde O(n^{3/2})$ additive work. The primary encounters
take place in the original band order, with no whole-word unsort
at full size.

For clarity, there are $O(M^2 D^2)$ primary encounters. One
secondary active panel uses $O(J)$ chunks with $O(D)$ bands each
and at most $O(D^2)$ grouped reseeding stages, so its calls number
$O(JD^3)$. Outer slab changes at a pair cost $O(J)$ calls at
that same size. The primary chunk save and restoration alone
use $O(M)$ extractions. The width-$w$ and width-$u$ calls on
the full grid obey the same upper bounds.

Apply the simultaneous induction with $q=5/4,\ \beta=1/4$ and
$p=3/2$. Relative to the panel budget, the children cost at most
a fixed constant times
$$
 M^{1-q}+ D^5 M^{2-q}J^{1-q}
            =M^{-1/4}+ M^{3/4}D^{-5/2}.
$$
The Fourier children have the same or smaller powers. The full grid
uses the same upper bound with the fixed $2^{1/4}$ ambient factor
absorbed. Choose $M$ then the fixed direct base threshold.
For the two halving recurrences the child fraction is at most
$(3/4)^{1/4}<19/20$ and the same coefficient choices as in the
three-halves construction suffice. Use the $N-b$ actual ambient
convention of §9.3 and the [common precision budget](three-halves.md#4-closing-the-recursive-cost-without-an-exponent-loss).
Polynomial dependence on $D,M,J$ in additive costs is absorbed
in a fixed logarithm power. This proves (22) under the mixed-cell,
ribbon and one-box circuit proposals.

The [binary checks](../../../tests/test_skew_uniform.py) compare the suffix
conjugation with the full physical block exchange on eight examples
at $L=4$, including all off-seed output entries. For both orders of
the right runs they also enumerate reverse cell histories and check
(25) at every reached vertex before any summation over alternate
histories. A separate direct calculation with $\kappa=(5,3,2)$,
$\mu=(8,5,3)$, $L=8$ and both run lengths three had cut dimension
3370 and maximum column discrepancy below $3\cdot10^{-15}$.
The tests include random binary levels through $L=64$.
