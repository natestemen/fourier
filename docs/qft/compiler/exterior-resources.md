# A finite-gate exterior transform at arbitrary precision

The [local exterior matrix](exterior-compiler.md#interface-and-convention)
occurs in the [three-halves construction](../routing/three-halves.md).
Here is a precision-parametric circuit proof. It uses the same block
encoding and wedge convention as the executable, with a different mass
calculation using exact integer moments. The estimates below do not
extrapolate the binary64 synthesis measurements.

## 1. Interface and bounds

Let $K,d\ge1$ be public. The active count $k\le K$, degree $0\le v\le k$,
and the two lists of distinct $d$-bit nonnegative coordinates can be
quantum data. After a common translation and cancellation of ties,
the active prefixes must satisfy one of the two strict orders

$$
 y_1<x_1<\cdots<y_k<x_k,\qquad
 x_1<y_1<\cdots<y_{k-1}<x_k.
$$

In the second case append a star column, ordered last. The empty case
uses no columns. For positive square roots define

$$
 \alpha_x^2=\frac{\prod_y|x-y|}{\prod_{x'\ne x}|x-x'|},
 \qquad
 \beta_y^2=\frac{\prod_x|y-x|}{\prod_{y'\ne y}|y-y'|},\qquad
 A_{xy}=\frac{\alpha_x\beta_y}{x-y},\quad A_{x*}=\alpha_x .
$$

The products use only finite nodes. The input subset $P$ occupies the
first $v$ of $K$ coordinate slots in increasing order, with the star
encoded as $2^d$ and zero padding. Keep the lists, counts and geometry
unchanged. The output on the same slots is

$$
       |P\rangle\longmapsto
       \sum_{|Q|=v}\det A[Q,P]\,|Q\rangle .
$$

**Proposition.** For $0<\xi\le1/2$ put
$D=2+d+\lceil\log_2(K+1)\rceil+\lceil\log_2(1/\xi)\rceil$.
A uniform reversible circuit approximates this isometry with clean
operator error at most $\xi$, using

$$
 \boxed{O(KD^7)\ \text{Clifford+T gates},\qquad
        O(KD^5)\ \text{live qubits}.}                         \tag{1}
$$

This holds with arbitrary reference systems, inactive suffix data,
an external enable, and for the adjoint on the ideal image. A
deterministic compiler uses $K\,\mathrm{poly}(D)$ bit operations.
The data-dependent calculation occurs inside the circuit. Both
geometries can be multiplexed at constant cost factor. Forced
coordinates and the signs used to change tableau gauges are the
responsibility of the surrounding basis maps.

To verify normalization put $X(z)=\prod_x(z-x)$ and
$Y(z)=\prod_y(z-y)$. For $k>0$, partial fractions give
$Y/X=c+\sum_x\alpha_x^2/(z-x)$ with $c=1$ in the square case
and $c=0$ in the star case. The residue of $X/Y$ at each finite
$y$ is $-\beta_y^2$. Evaluating the first identity at two zeros
of $Y$, subtracting and dividing by their difference gives column
orthogonality. Its derivative at each zero gives unit column norm.
For a star, $c=0$ gives orthogonality to the extra column and the
coefficient at infinity gives $\sum_x\alpha_x^2=1$.

On either side of a fixed node the distances alternate between
numerator and denominator factors. For an increasing alternating
sequence in $[1,2^d]$, pairing consecutive factors from either end
bounds its numerator-to-denominator ratio between $2^{-d}$ and
$2^d$. Thus every positive squared weight lies in
$[2^{-2d},2^{2d}]$.

## 2. A public precision schedule

Write $\ell(a)=\lceil\log_2(a+1)\rceil$ for nonnegative integers.
Use the following sizes, independent of the actual lists or degree.

$$
\begin{aligned}
 J&=2^{\lceil\log_2(4d+4)\rceil},\quad t=4J,\quad f=\ell(K),\\
 C&=8K(d+1)(8t+2)+4K f,\\
 b&=\max\{8,\lceil\log_2(2C/\xi)\rceil\},\quad u=2^{-b},\\
 B&=b+2d+4,\quad p=B+4d+\ell(2K)+2\ell(d)+16,\\
 S&=K(b+1)\big[(4t+2)(d+1)+2 f\big],\qquad
 \delta=\xi/(2S).
\end{aligned}                                                    \tag{2}
$$

A dyadic target rounded down by a factor less than two suffices for
arbitrary $\xi$. The plan spends at most $Cu$ on arithmetic and
$S\delta$ on synthesis. All bit lengths $b,B,p,\log(1/\delta)$
are $O(D)$. Here $S$ counts slots for controlled public rotations,
including inverses. Balanced Hadamards, signs and permutations can
be implemented exactly.

## 3. Integer moments for the residue masses

This variant of the [dyadic mass calculation](exterior-mass-compiler.md)
avoids fixed-point products in the potentially ill-conditioned sum.
Let $H=2K$, charge each $x$ by $-1$ and each finite $y$ by $+1$,
and pad with zero charges. For a target coordinate $a$ sum
$e_s\log|a-s|$ over other sources $s$, then negate the result
if $a$ is a $y$. The answer is the logarithm of its squared weight.

Use dyadic widths $w=1,2,\ldots,2^{d-2}$ in powers of two, with
no levels if $d=1$. For pairs at distance at least two take the
largest width whose box indices differ by at least two. The parents
are neighbors, hence the signed offset $j$ is $\pm2$ or $\pm3$.
For magnitude three the higher index must be odd. The pair is
assigned once, as nesting preserves the neighbor condition at
coarser levels. Distances one contribute zero. Self pairs never
enter the sum.

For one target and its source box at offset $j$, write

$$
 a_s=2(s\bmod w)+1-w,\quad c=2jw+2(a\bmod w)+1-w,\qquad
 M_i=\sum_{s\ \mathrm{in\ box}} e_s a_s^i,\quad 0\le i\le p .
$$

Take zeroth powers as one. Since $a-s=(c-a_s)/2$ and
$|a_s/c|\le1/3$, the contribution of this entire box is

$$
    M_0\log(|c|/2)-\sum_{i=1}^p\frac{M_i}{i c^i}
           + E,\qquad |E|\le H\,2^{-p}.                       \tag{3}
$$

The tail bound follows from the geometric series with ratio $1/3$.
Compute the displayed sum exactly over denominator $p! |c|^p$.
For example, generate powers of $c$ in order and divide the signed
common denominator by each $i c^i$ exactly, using the sign of
$c^i$ separately. No denominator is zero on a legal offset.

For the logarithm let $r=\lfloor\log_2|c|\rfloor$,
$q=(|c|-2^r)/(|c|+2^r)$. Replace $\log(|c|/2)$ by
$(r-1)L_p(1/3)+L_p(q)$ with
$L_p(q)=2\sum_{i=0}^{p-1}q^{2i+1}/(2i+1)$.
Both arguments belong to $[0,1/3]$ and the tail at each is at
most $2^{-p}$. Here $r\le d+2$. For $q=A/F$ the integer common
denominator $(2p)!\,F^{2p}$ works. These denominators and the
one in (3) have $O(p(d+\log(p+1)))=O(D^2)$ bits. Even using
their product to combine the three terms preserves this bound.
The same width, enlarged by a fixed factor, holds for powers,
moments, scaled numerators and all partial sums by
$|M_i|\le H\,2^{di}$ and $|c|<2^{d+3}$.

Round the combined rational down to $p$ fractional bits once
per box. Empty or rejected offsets contribute zero. Accumulate
these dyadics exactly. The total log error is bounded by

$$
 \Delta\le4d\,H(d+6)2^{-p}<1/4,
$$

since each level has at most four accepted offsets, each costing
at most $H(d+6)2^{-p}$ including the floor. With $z$ the resulting
signed log, $|z|\le 2d+1\le p$. Evaluate $\exp z$ by the Taylor
sum through degree $m-1$, $m=16p$, exactly over denominator
$m!\,2^{pm}$. Every integer again has $O(D^2)$ bits. One can
generate the numerator powers and factorials successively with
$O(m)$ multiplications and exact divisions. The absolute tail is

$$
 e^p p^m/m!\le e^p(e/16)^{16p}<2^{-p}.
$$

The mean value theorem bounds the effect of log error by
$2^{2d+1}\Delta$. Substituting (2) gives
$2^{2d+1}\Delta+2^{-p}<2^{-B-2}$, for instance using
$H<2^{\ell(H)}$ and $d(d+6)\le7(d+1)^2$. Round to nearest
with $B$ fractional bits, obtaining error less than $2^{-B}$.
Every positive mass and every nonempty sum of them then has
relative error at most $u/16$. Exact integer addition needs
$B+2d+\ell(K)+2$ bits for a sum. Empty groups are exact zeros.
Inactive outputs are masked to zero.

**Cost of sharing the moments.** The two sorted lists interleave in
a known order. Replace inactive suffix nodes by the largest coordinate
and charge zero. At each width and offset the source keys and shifted
request keys are already sorted separately. Use signed box keys with
a source-before-request tie break and a separate padding bit. Merge
the two padded runs by reversing one and using a bitonic merge with
$O(K\log(2K))$ comparators. A segmented prefix sum delivers all
$M_i$ to repeated target keys. Route the answers back on the saved
switches. The sums and controls are then reversible without disturbing
copied answers. This implements $O(Kd(p+1)\log(2K))$ word operations,
including the $O(p)$ arithmetic per level and target. In particular
no full scan is repeated separately for each target.

Let $W=O(D^2)$ bound the integer widths above. Each word operation
can write a fresh word with $O(W^2)$ gates and reusable Boolean
scratch, using schoolbook products and restoring division. Copy the
word out and reverse its Boolean tape before the next instruction.
Keeping all word results until the final mass copy and reversal uses
$O(Kd(p+1)\log(2K)W+W^2)=O(KD^5)$ qubits. Multiplications
and divisions occur only in the $O(Kd(p+1))$ arithmetic steps.
The additional merge and prefix steps require just $O(W)$ gates
each for comparisons, moves and additions. Thus both directions
together cost
$O(Kd(p+1)(W^2+W\log(2K)))=O(KD^6)$ gates.
Masked invalid divisions use a fixed default, so the Boolean circuit
extends to a permutation of the full physical basis.

## 4. Coherent one-particle walk

Use the [separated-box launches](exterior-compiler.md#a-direct-signed-rotation-inside-each-separated-pair).
There are two singleton descriptors for signed distance one,
at most four per width of (3), and one for a possible star.
The $J$ slots in (2) suffice including padding. A descriptor
determines a matched box pair from either occupied source, or a
miss. Put

$$
 \theta=\pi/(4t+2),\qquad z_0=J\sin\theta,\qquad
 a^2=\sum_{x\in B_1}\alpha_x^2,\qquad
 g^2=\sum_{y\in B_2}\beta_y^2 .
$$

For a star use the entire row set, $g=1$ and gap one. With a
uniform descriptor, the row launch $L$ retains $x$ and prepares
$y$ with amplitudes $\beta_y/g$. The column launch $R$ retains
$y$, prepares $x$ with amplitudes $\alpha_x/a$, applies the gap
sign and rotates a flag to have zero amplitude
$h=z_0 ag/|x-y|$. Use the positive sign at the star.

For the physical projectors, both launches are defined on **every**
raw source word. Check source membership by batched lookup.
For an invalid source, empty partner, invalid descriptor or padded
entry, set a side-specific failure bit that is always clear on
the other side. Preserve the source. A common component must
therefore have two valid launches. For each finite pair there is
exactly one common descriptor. The resulting overlap is

$$
 (L^\dagger R)_{xy}
  =J^{-1}(\beta_y/g)(\alpha_x/a)\operatorname{sgn}(x-y)h
  =\sin\theta\, A_{xy}.
$$

The star has the same identity with $\beta_y/g=1$. Both cross
blocks between valid and invalid labels vanish. All comparisons
and table queries are reversed before leaving a launch, with
unmatched branches given total Boolean defaults.

All entries of a matched rectangle have the same sign. Testing
the submatrix between its two normalized positive weight vectors
gives $ag/\max|x-y|\le1$ by orthogonality of $A$. The largest
gap divided by the smallest is at most three for separated boxes
and one for singletons. For a star $a=1$. Thus
$h\le 3 z_0<3\pi/16$. No singular endpoint occurs in the
acceptance-angle calculation.

Apply the column launch, then $t$ repetitions of
$(2RR^\dagger-I)(I-2LL^\dagger)$ in operator order, then undo
the row launch and place its surviving label in the input slots.
Each reflection is a launch, a signed zero test on all non-source
signal wires and the inverse launch, with the order chosen for
conjugation. For a unit column vector $q$ the orthonormal pair

$$
    u_1=LAq,\qquad
    u_2=(Rq-\sin\theta\,u_1)/\cos\theta
$$

spans an invariant plane. In these coordinates the column launch
is $(\sin\theta,\cos\theta)$. The signed reflection product takes
$(\sin\phi,\cos\phi)$ to $(\sin(\phi+2\theta),\cos(\phi+2\theta))$.
Since $(2t+1)\theta=\pi/2$, the final vector is $+LAq$. This
fixes the relative phase across degrees, counts and geometries.

### Probability rotations and synthesis

Read partner coordinates by their binary prefixes, with exact
zero or unit branches on empty children. Keep all prefix sums in
a shared, read-only table computed using segmented scans, one
representative per occupied prefix. A simultaneous lookup of many
queries uses the [sort, scan and reverse procedure](../routing/five-thirds-audit.md#1-a-lookup-circuit-whose-inverse-works-on-failure-branches).
Repeated requests do not consume table data. Each rotation target is
excluded from its lookup keys and arithmetic controls, so all scratch
clears even for a nonzero target. In particular the implemented
launch and its literal inverse preserve the zero arithmetic work
subspace on arbitrary signal inputs. The reflection tests the
signal registers there. There is no need to reflect a second
time about the preparation of the shared mass table.

For two nonempty child masses the tree half-angle is
$\arctan\sqrt{m_1/m_0}$, with derivative at most $1/4$ in the
log ratio. The relative error $u/16$ of each mass costs at most
$u$ in that angle. Compute $z_0^2$ classically to absolute error
$2^{-b-8}$ using Machin's formula and the sine series. For example
use $P=b+2\ell(J)+24$ terms in the alternating series for both
arctangents in $\pi=16\arctan(1/5)-4\arctan(1/239)$ and $P$
terms of sine on the resulting rational argument. The arctangent
tails are below $2^{-P}$, the sine argument is below $1/10$ and
its tail is below $2^{-P}$. Sine is 1-Lipschitz and multiplication
by $J^2$ costs at most $2^{2\ell(J)}$. Rounding the final result
to $b+10$ bits fits the stated tolerance. These public rational
calculations use only polynomially many bits in $D$.
Since $1/9\le J/(8J+1)\le z_0$, this gives relative error
less than $u$. Use the product of that dyadic and the two rounded
mass sums over the exact squared gap to specify the flag probability.
All these words have $O(D)$ bits. The amplitude ratio lies between
$(1-u)^{3/2}$ and $(1+u)^{3/2}$. Consequently
$|\widehat h-h|\le3u h$ and $\widehat h<3/4$. The arccosine
half-angle error is less than $6u$.

The [integer probability rotation](exterior-angle-compiler.md#fixed-point-arithmetic)
adds at most $1.5u$ in operator norm with $b$ angle bits. It uses
$O(D^2)$ Boolean gates and work per rotation and $b+1$ public
increments. Its CORDIC constants can be computed as rationals to
within one scaled unit as in that proof. Only the angle index and
the symbolic multiples of $\pi$ are needed. Before finite synthesis,
one clean launch thus has error at most $e=8(d+1)u$, by telescoping
on the ideal sampling tree and taking a maximum over the retained
source and descriptor. The flag bound is needed only for ideal
sampled partners. It need not hold for arbitrary dirty signals
inside the walk.

Two isometries at distance $e$ have range projectors at distance
at most $2e$ and corresponding reflections at distance at most
$4e$. On the raw launch spaces the miss actions agree. The two
outer launches cost $2e$ in total, since the inverse is evaluated
on its ideal image. The two reflections cost $8te$. This proves
a clean one-particle error $(8t+2)e$ before public synthesis.

For one controlled $R_y(\varphi)$, synthesize a projective
approximation $V$ to $R_y(\varphi/2)$ of error $\delta/2$.
Emit $V,\mathrm{CX},V^\dagger,\mathrm{CX}$ in time order.
On control zero this is exactly identity. On control one it is
$XV^\dagger XV$ with error at most $\delta$, independent of the
global phase of $V$. The controlled word is accurate on both
target basis states. Any additional enable is conjoined into
the control bit before this construction. Exact Boolean gates
and their controlled versions use fixed Clifford+T templates
with clean helpers. A conditional overall sign uses a phase
on the enable. A controlled Hadamard can alternatively be
implemented by conjugating a controlled Pauli with a fixed
Clifford+T change of axis.

As in the [direct-induction paper](../../../paper.tex), use
[van Melkebeek and Watson, Theorem 4.3 and §4.3](https://theoryofcomputing.org/articles/v008a001/v008a001.pdf#page=26)
with the inverse-closed algebraic single-qubit Clifford+T set.
For a single qubit the emitted word length grows by a factor
five per precision improvement $e_{j+1}=O(e_j^{3/2})$, so it is
$O(\log^4(1/\delta))=O(D^4)$, with deterministic polynomial
bit compilation time in $D$. The public rotation targets are
computable to the required accuracy by rational series. Charge
a fixed share of $\delta/2$ to that evaluation. Adjoint calls
reverse the actual word.

## 5. Wedges, error and resources

Apply the [signed permutation construction](exterior-wedge-compiler.md)
before the walks and its physical adjoint afterwards. The ranks of
a random permutation are independent uniform digits, with inactive
positions fixed. Each digit needs at most $f$ nontrivial boundary
splits and exact balanced splits elsewhere. Use the same integer
probability rotations with the two exact child counts, so each
boundary split costs at most $1.5u$ before synthesis. The signs
and prefix-rank erasures are exact on the ideal injective support.

For fixed invariant data, all active particle walks are separate
unitaries with private launch wires. Batched reads followed by
uncomputation implement the same product on clean arithmetic
work. The walk uses a separate reflection per active particle,
never a single test of joint success. On perfect inputs the
antisymmetric tensor space maps to itself. Expanding the two
signed permutation sums gives the stated determinant. By the
tensor-product hybrid, $K$ times the one-particle error suffices.
The two wedges together cost at most $3K f u$ before synthesis.
There are $(4t+2)$ launch calls per particle counting inverses,
at most $d+1$ probability rotations per call, and $2f$ boundary
rotations for both wedges. Thus the slot count $S$ in (2)
covers all synthesized increments. Telescoping over physical
words and then over the ideal clean operations gives

$$
   K(8t+2)e + 3K f u + S\delta \le Cu + S\delta\le \xi .
$$

The final inverse wedge is evaluated on the ideal antisymmetric
image. For any unitary approximation $U$ to a clean map $V$ and
any promised input $\psi$,
$\|U^\dagger V\psi-\psi\|=\|V\psi-U\psi\|$ with the clean
embeddings understood. This also gives the adjoint claim for
the entire construction, without assuming exact final cleanup.
The empty active set and $v=0$ have identity action. Coherent
direct sums take a maximum over the unchanged classical labels.

| Operation | Gates | Peak live qubits |
| --- | --- | --- |
| Compute and erase integer-moment masses | $O(KD^6)$ | $O(KD^5)$ |
| Construct and erase both prefix tables | $O(KD^2)$ | $O(KD^2)$ |
| Both wedges including digit rotations | $O(KD^6)$ | $O(KD^4)$ |
| One launch on all slots | $O(KD^6)$ | $O(KD^4)$ |
| All $O(D)$ launch calls, reflections and output routing | $O(KD^7)$ | $O(KD^4)$ |

For the prefix tables, use linear scans at each depth over ordered
lists of $K$ nodes and $O(D)$-bit records. Each lookup layer,
even if it reads the whole prefix table, sorts $O(KD)$ records
of $O(D)$ bits in $O(KD^4)$ gates and Boolean tape. There are
$O(d+1)$ layers per launch. Reuse the tape between layers after
the rotation and its control uncomputation. All per-slot arithmetic
fits within this scratch. The $O(KD^2)$ public increments per
launch account for its gate bound. For the wedges the two routing
trees need $O(K\log^3(2K))$ comparisons on $O(D)$-bit records.
There is no need to retain a history bit per synthesized quantum
gate. Reflections and padding are linear in the signal width.
Combining the rows gives (1).

The [integer reference](../../../experiments/exterior_resources.py)
and [tests](../../../tests/test_exterior_resources.py) check the
precision schedule, log boxes, rational mass calculation and
arbitrary-precision guard inequalities. They do not enumerate
the complete finite-gate circuits.
