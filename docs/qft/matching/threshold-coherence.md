# A collective threshold with coherent boundary errors

15 December 2026. The [binary search reduction](../spin/vacuum-response.md#9-a-different-sufficient-primitive-with-just-one-jump)
requests a signed gap on adjacent levels. A weaker primitive
suffices. The central test may have an entire transition band with
**arbitrary noncommuting effects**. Only the sum across shifts must
have a particular symmetry. Even the error in that sum can move
the hidden label.

## 1. Sufficient primitive and cost

Use $16\mid n$, $m=n/4$, and let $Q$ have eigenvalue
$q_n(h)$ on $|\widehat h\rangle$, the number of all-odd image
pairs in the adjacent matching. Write $L_P$ for left translation
in Young coordinates. Assume reversible access to a binary
experiment controlled by an integer cut $a$, with positive effect
$E_a$ on the logical Young space. For example with physical size
$N=4n$, use [suffix padding](../spin/vacuum-response.md#2-moving-the-count-with-fixed-points)
of count $N/8-a$. This realizes the logical cut $q_n(h)\ge a$
at the one physical threshold $N/8$. The effects are compressed
between identical pads. No cross-shift matrix elements are used.

Take $1\le w\le m$ and suppose the ideal effects satisfy

1. $0\le E_a\le I$. On $Q$ levels $b<a-w$ the effect is zero
   and on $b>a+w$ it is identity. On $[a-w,a+w]$ it can be an
   arbitrary positive contraction, including dense off-diagonal
   entries. It suffices to supply $-w\le a\le m+w$. Continue by
   constants outside this range.
2. With $T_a=1_{Q\ge a}$, the **integrated error**
   $$
          K=\sum_{a=-w}^{m+w}(E_a-T_a)                         \tag{1}
   $$
   commutes with the left translations used for bin swaps in
   [matching recovery](../spin/blade-weak.md#2-reading-an-unknown-matching-from-one-fixed-phase).
   Any right convolution satisfies this symmetry. A scalar offset,
   even unknown, is allowed. There is no requirement to implement
   $K$, to know its entries, or for $[K,Q]$ to vanish.

The actual controlled effects may approximate these in operator
norm to inverse-polynomial precision $\xi$ in $n$ and $1/\epsilon$.
With the project's extension and matching circuits, the full
two-index QFT to clean error $\epsilon$ costs
$$
       \boxed{\quad \widetilde O\big(w(n+C(4n,\xi))\big).\quad} \tag{2}
$$
Here $C$ charges the controlled physical experiment including its
inverse. Tildes hide logarithms in $n/\epsilon$. Thus a quasilinear
test may have a polylogarithmic width, no reliable point at the
nominal cutoff, and coherent contamination even in its accumulated
answer. This is conditional. We have not constructed that test on
arbitrary Young labels.

The right-convolution case is genuine. Take a right transposition
$R$ between different public pairs. It is a Hermitian involution
moving $Q$ by at most one. As a mathematical example, use $w=2$.
Set $E_a=T_a$ outside the slab, with block $\frac12 I$ inside.
Add $\frac14 R$ on just those $R$-orbits whose **smaller** count
is $a$. Each such orbit fits in the slab. Every orbit is used once,
so $K=-I/2+R/4$. Both the individual effects and $K$ can fail to
commute with $Q$. The construction specifies allowed errors, not
a fast synthesis of the slabs.

## 2. What has to be simulated

Put
$$
       A=Q+K=\sum_{a=-w}^{m+w} E_a-(w+1)I .
$$
Each $E_a-T_a$ is supported on its slab by self-adjointness, and
has norm at most one. Hence $\|K\|\le 2w+1$ by summing the slab
projectors, and $K$ has bandwidth $2w$ in the integer spectrum
of $Q$. In particular $A$ has a large commuting part and a small,
short-range perturbation. The relevant range is in pair count,
irrespective of distance between permutations.

For each controlled public swap word $x$ and its shift $x\oplus u$
form the two conjugates by the corresponding left actions,
$$
 A_1=Q_1+K,\qquad A_2=Q_2+K,\qquad [Q_1,Q_2]=0 .
$$
The same $K$ has bandwidth $2w$ in **both** counts.
The goal is $e^{i\pi(A_1-A_2)}$. This is exactly the sign of the
difference of counts, giving one Walsh readout in the matching
algorithm. For other right templates conjugate this **entire**
operation by a public right translation, which need not commute
with $K$. Using an ordinary product of full-time exponentials
would be incorrect for noncommuting $K$.

There are two issues. The extensive sum defining $A$ should not
cost $n$ experiment calls per short step. Also, a product formula
for the difference should not pay for the norms of $Q_1,Q_2$.
We deal separately with the two issues.

## 3. Short-time simulation by overlapping intervals

We first implement $e^{itA}$ for $|t|\le 1/(2w+1)$ to clean error
$\delta$ at polylogarithmic cost in experiment calls. Put
$p=\lceil c\log(2/\delta)\rceil$ with a large constant $c$ and
$B=16w(p+1)$. Take grid stops $a_j=-w-1+jB$ through the first stop
greater than $m+w$. Include one interval per consecutive pair.
Put $f(z)=\sin^2(\pi z/2)$ and
$$
       F_j=f(E_{a_j})-f(E_{a_{j+1}}).
$$
Grid effects commute, since each acts as identity or zero on the
other's uncertain slab and the slabs are disjoint. They decrease
from identity to zero in operator order. The $F_j$ are positive,
sum to identity and are supported in the enlarged intervals
$I_j=[a_j-w,a_{j+1}+w]$. Define $H_j=F_{j-1}+F_j+F_{j+1}$,
setting missing terms to zero. Then $H_j=I$ on $I_j$ enlarged
by another $B-2w-1$ levels at either end, within the spectrum.
Indeed all terms with index distance at least two vanish there.

**Preparing the two operator-valued lists.** Use
[reflection simulation](../spin/blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment)
on the signed block $I-2E_a$ to rotate a fresh bit by
$e^{-i(\pi/2) E_a\otimes Y}$. Its one probability on an eigenvalue
$z$ is $f(z)$. This conversion works for destructive experiments.
Binary search for the last positive grid test using fresh bits
and retaining the path. In a joint eigenbasis every test is
deterministic except possibly one. The distribution of the
resulting interval has probabilities given by the eigenvalues
of $F_j$, since the uncertain test is used once if present.
Copy the interval to a new register and reverse the search.
Compressing the search work back to zero gives the block column
$\sum_j |j\rangle F_j$. In particular these are the effects
themselves, not their square roots. This costs $O(\log n)$
controlled rotations. A uniform linear combination of shifts by
$-1,0,1$ of the interval register, flagging out-of-range indices,
gives the block column $\sum_j|j\rangle H_j/3$.

**Local sums.** For each $j$ retain only cuts in
$$
       [a_j-2w-B,\ a_{j+1}+2w+B]\cap[-w,m+w]
$$
in the definition of $A$. Replace earlier effects by identity
and later effects by zero. Call the resulting operator $A_j$.
Its diagonal part after replacing all effects by $T_a$ is a
function of $Q$. Its remaining part has norm at most $2w+1$
and bandwidth $2w$. Throughout $I_j$ enlarged by $B$,
$A_j$ and $A$ agree on all input vectors. The truncated diagonal
and the retained perturbation separately agree there as well.

Simulate $e^{it A_j}$ coherently by a block encoding of the
uniform average over the $O(B)$ retained cuts, including zero
padding to a fixed length. Earlier identity terms and the
subtracted scalar give a known scalar phase, computed from $j$.
A cut address takes only logarithmic arithmetic. The signed block
$I-2E_a$ and an identity term give the desired average, or
equivalently simulate the average signed block and adjust the
phase. Split into $O(1+|t|B)=O(p)$ constant-time pieces of the
average and apply the same Taylor construction. No loop over
intervals or table of effects occurs.

**Locality and cleanup.** In the interaction expansion about $Q$
each insertion of $K$ moves levels by at most $2w$ and the
diagonal phases never move them. The terms through order $p$
for $e^{-itA}F_j$ and $e^{-itA_j}F_j$ coincide, by the local agreement.
These terms also lie where $H_j$ acts as identity. Each omitted
tail has norm at most $\sum_{r>p}1/r!$ because
$|t|(2w+1)\le1$. Taking adjoints and summing therefore gives
$$
 \left\|\sum_j F_j e^{itA_j}H_j-e^{itA}\right\|
             \le 2\,(\#\text{intervals})\sum_{r>p}1/r! .       \tag{3}
$$
For this crude summation increase $p$ to
$\lceil c\log(2n/\delta)\rceil$. The right side is then
$O(\delta^2)$ with an arbitrarily small constant.

Use the $H$ column on input, apply the controlled local
exponentials, and use the adjoint of the $F$ column on output,
with separate zero-work projections. This gives the sum in
(3) divided by three. The different columns are essential to
avoid dephasing across a grid boundary. Constant normalization
can be removed by ordinary oblivious amplitude amplification.
For clarity, a block within $\epsilon_0$ of $U/\Lambda$ for a
unitary $U$ and fixed $\Lambda\ge1$ can be attenuated to target
scale $\sin(\pi/(4l+2))\le 1/\Lambda$ for a fixed integer $l$.
On each singular plane the $l$ amplification rounds send singular
value $x$ to $\sin((2l+1)\arcsin x)$, with the corresponding
orientation. This follows by composing the two reflections on
that plane. For exact scaled $U$ the result is $U$. The output
block is an odd polynomial in the input block and its adjoint
with fixed coefficients, so the block error is $O(\epsilon_0)$
by telescoping. Clean vector error is $O(\sqrt{\epsilon_0})$
by real overlap. This proves the short-time claim.

## 4. Removing a noncommuting common error

We use the general idea of a
[well-conditioned multiproduct formula](https://arxiv.org/abs/1907.11679)
from Low, Kliuchnikov and Wiebe. We give explicit nodes and a
separate interaction-picture estimate here because an error bound
in terms of the largest individual generator would lose the
desired scaling.

Set $d=2w$, $D=Q_1-Q_2$ and use the analytic family
$$
 V_l(z)=e^{-izD}
          \left(e^{iz A_1/l} e^{-iz A_2/l}\right)^l,\qquad l\ge1 .
$$
The large prefactor is for analysis only. We claim a uniform
constant bound on $\|V_l(z)\|$ for $|z|\le r=1/(16(d+1))$.

Indeed conjugating $K$ by $e^{iz_1Q_1} e^{iz_2Q_2}$ costs at most
$$
           \|K\|\exp\!\big(d(|\operatorname{Im}z_1|
                                    +|\operatorname{Im}z_2|)\big).
$$
Each unit-vector matrix element is a Laurent polynomial in
$e^{iz_1},e^{iz_2}$ of individual degrees in $[-d,d]$. On the
two unit circles it is bounded by $\|K\|$. Apply the maximum
principle to the polynomial and its reversal in one variable at
a time. This uses simultaneous diagonality of the $Q_i$ and the
two bandwidth bounds.

In the product of $2l$ segments, remove the commuting diagonal
evolution continuously, starting at the rightmost factor. At each
point the generator remaining in this interaction picture is
$\pm iz K/l$ conjugated by the diagonal evolution so far, using
a parameter of length one per segment. Each accumulated diagonal
time has absolute value at most $|z|$. At the end the interaction
picture is precisely $V_l(z)$. The norm bound from its ordered
exponential is
$$
          \|V_l(z)\|\le\exp(2|z|\,\|K\|e^{2d|z|})\le 2 .
$$
This argument is independent of $\|Q_i\|$.

For each order $j\ge1$ the Taylor coefficient of $V_l$ at zero
is a polynomial in $1/l$ of degree at most $j$ with constant
coefficient zero. To see this write the two-factor step as
$I+\sum_{b\ge1} (z/l)^b C_b$ with $C_1=iD$. At order $j$ the
$l$th power has terms $\binom lh l^{-j}$ times products of $h$
positive-order coefficients adding to order $j$. Only $h=j$
has a nonzero constant term, namely $(iD)^j/j!$. Multiplying
by the prefactor cancels all positive orders of that constant
part. This is a formal coefficient identity before applying
the norm bound.

For $J\ge2$ take $J$ positive integers $l_i$ such that interpolation
of a polynomial of degree $J-1$ at $0$ from nodes $1/l_i$ has
bounded absolute coefficient sum.
For an explicit choice let $M=32J^{10}$ and
$l_i=\lceil M/i^4\rceil$, $i=1,\ldots,J$. The rescaled nodes
$M/l_i$ differ from $i^4$ by at most $J^8/M$. Before rounding,
the absolute interpolation weight at $i$ is
$$
 \prod_{j\ne i}\frac{j^4}{|j^4-i^4|}
   =\frac{2(J!)^2}{(J-i)!(J+i)!}
                     \prod_{j\ne i}\frac{j^2}{j^2+i^2}
   \le 2\cdot2^{-(i-1)} .
$$
Every separation was at least one and the numerators only
decreased, so rounding increases the weights by at most
$(1-2J^8/M)^{-J}<2$. Thus the rounded signed weights $c_i$
have $\sum_i|c_i|\le8$. Their rational products have
$O(J\log J)$ bits and can be computed by ordinary reversible
arithmetic. The high degree in $J$ here is solely a simple
asymptotic construction.

By interpolation all terms up to degree $J-1$ in
$\sum_i c_i V_{l_i}(z)$ agree with identity. Cauchy's coefficient
bound on the disk above gives for real $|t|\le r/2$
$$
 \left\|\sum_{i=1}^J c_i
      (e^{it A_1/l_i}e^{-it A_2/l_i})^{l_i}
          -e^{itD}\right\| \le 32\cdot 2^{-J}.                 \tag{4}
$$
Use a linear combination of unitaries with weights $|c_i|/8$,
retaining the signs as phases and padding unused weight by an
orthogonal failure flag. Control the product lengths by the
public interpolation index. Apply the same constant normalization
correction as in §3. Each factor is a short-time simulation from
§3 with the appropriate left translation and inverse.
$J=O(\log(2/\delta))$ gives clean error $\delta$ after choosing
the block error sufficiently small. Repeating $O(w)$ such steps
at equal times totaling $\pi$ gives the required sign.

## 5. Precision, consequences and scope

Use (4) with $O(\log^2 n)$ derivative readouts and the
[clean two-index decoder](../spin/blade-weak.md#3-breaking-the-remaining-symmetry-and-cleaning-the-transform).
All translations, pad preparations, grid searches and controls
cost quasilinear gates per physical call, including the inverse.
The only polynomial repetition outside them is the $O(w)$ steps.
At a fixed amplification level give each inner block a sufficiently
small inverse-polynomial share of the squared desired error. There
are a constant number of nested amplification levels, so these
precisions still have $O(\log(n/\epsilon))$ bits. All individual
exponentials of a signed block change by at most the absolute
evolution time times its operator error by the integral identity.
This includes the controlled cut superpositions, since the
control index is retained. Use fresh simulation work, with the
exact comparison acting on arbitrary trial and search data.
For an amplified block compare its actual zero-work matrix
directly with the ideal scaled unitary by forward hybrid error,
then use the singular-plane bound. This avoids assumptions on
the physical experiment on failed or dirty branches. The
synthesis and extension costs follow as in the
[reflection construction](../spin/blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment).
This proves (2) without a random access memory or a transform
inside the experiment.

A particularly simple application is an unknown translated
response $E_a=e(Q-a)$ with flat tails zero and one and arbitrary
values in $[-w,w]$ of its integer argument, all lying in $[0,1]$.
The integrated error is scalar by reindexing. No monotonicity in
the transition region is needed. Even flat tails with a constant
spectral gap for a scalar response suffice. Coherently estimate
the signed score to a fraction of that gap by phase estimation
and median repetition as in the
[response filter](../spin/vacuum-response.md#a-filter-with-almost-orthogonal-neighboring-records).
The resulting positive effect is the same scalar function of
each shifted score. Replace its exponentially close tails by
zero or one in the ideal comparison. A promised inverse-polylog
gap changes the cost only by logarithms.

**Additional nonsymmetric errors.** In (1) one may allow
$K=K_0+Z$ where $K_0$ has the required left symmetry and $Z$ is
hidden diagonal with $\|Z\|\le 2w+1$. For (4) absorb the translated
$Z_i$ into the diagonal $Q_i$, leaving $K_0$ in the interaction
picture. It has bandwidth $2w$ for each original $Q_i$ and norm
at most $2(2w+1)$. Conjugation by the additional commuting diagonal
exponentials costs at most $e^{4(2w+1)|z|}$ in the analytic bound.
Shrinking $r$ by a constant suffices. Section 3 continues to use
the original $K$ unchanged.

Suppose, for a uniform logical $h$, that
$$
      \mathbb E_h |e^{i\pi Z(h)}-1|^2\le10^{-6}.
$$
Use the [24 families](../spin/blade-correction.md#3-a-constant-number-of-quadratic-families-for-random-permutations).
For each one, average the displayed squared error over its
uniform swap word $x$ at fixed $h$. The resulting mean over $h$
is unchanged by translation. Except on a fraction at most
$24\cdot10^{-4}$, all such conditional averages are at most
$.01$. For any retained $h$ the error norm in a single derivative
Walsh trial is at most $.2$ by the triangle inequality on the two
translated phases, since both $x$ and $x\oplus u$ are uniform.
The probability of an incorrect syndrome word is at most $.04$.
Fresh trials and bitwise majority correct all words with high
probability in logarithmically many repetitions. Every ideal
difference phase preserves the hidden label even with these
systematic errors. The traffic estimate and
[Bell correction](../spin/blade-correction.md#1-a-random-factorization-without-a-fourier-call)
then give the full bounded-error-to-clean reduction at the same
asymptotic cost.

The sum condition is substantive. Unconstrained boundary errors
can replace $Q$ by a rounded-down even count already at width one.
The resulting threshold data at all unmodified cuts then identify
only the count pair. Our argument uses the symmetry of the
integrated error, and makes no impossibility claim for other
uses of the translated experiments.

## 6. The same relaxation on the one-tableau matching module

Combine with [the matching reduction](threshold-geometry.md)
and [general domino extension](threshold-domino.md). Here
$n=2\bmod4$, $n\ge6$. On **all** perfect matchings of $2n$
letters let $Q$ count the all-odd edges, with maximum $m=n/2$.
Use $n+4w$ extra pairs for the physical threshold. Its cut is
$(2n+4w)/4=n/2+w$. The suffix count $n/2+w-a$ runs between
zero and $n/2+2w$, fitting the suffix for every cut in (1).
Compress the positive effect by the matching extension, now on
arbitrary even-row tableaux. Require the flat tails of §1 and
the sum symmetry only for relabeling the **first $n$ vertices**.
There is no symmetry requirement on second-half relabelings of $K$.

Sections 2–4 apply verbatim to these effects. On the crossing
seed with matching $M_\pi$ let $A$ be the odd mask in either
half, and let $P,R$ relabel the first and second halves.
Apply the simulated difference for $P$ and identity, conjugating
that whole operation by $R$ on the other half. This gives
$$
             (-1)^{(P^{-1}A\oplus A)\cdot\pi R^{-1}A}.
$$
Every even mask $I$ is an XOR of two first factors using
two layers of disjoint adjacent swaps. Express the mask in the
path-edge basis and separate even and odd edges. Since $|A|$
is odd, every mask $J$ is an XOR of at most three second
factors by the same decomposition, adding $A$ if needed.
Thus six differences suffice for $(-1)^{I\cdot\pi J}$ for
arbitrary $J$ and **even** $I$.

Take $I$ with its first $n-1$ bits independent and last bit their
XOR. A Walsh sandwich gives all entries of $\pi J$ relative to its
last bit, hence the entire word up to complementation. Use the
ordinary binary point codes with one additional bit equal to one
only at input point zero. Orient the reported singleton word
by taking its minority bit. The exceptional output point is
$\pi(0)$, so the original code bits at this point are all zero.
This fixes every other complement.
The [prefix action and four-use decoder](threshold-geometry.md#4-tail-error-the-prefix-action-and-clean-output)
finish the transform. The resulting cost is (2) with physical size
$4n+8w$ in $C$, using one even-row tableau. This application
uses the common-error hypothesis of §1. The additional nonsymmetric
errors of §5 relied on a different averaging argument.

[Finite checks](../../../tests/test_threshold_coherence.py) and
[reference calculations](../../../experiments/threshold_coherence.py)
test coherent off-diagonal examples, the asymmetric interval
sandwich, interpolation moments and cancellation, and the extra
marker for the matching reduction.
