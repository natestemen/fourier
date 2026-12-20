# Quasilinear preparation of signed strips of arbitrary shape

The [signed strip vector](batched-induction.md#2-a-signed-strip-of-arbitrary-size)
of up to $H$ cells, in an ambient diagram of size $n$, admits a
proposed circuit of cost
$$
             H\,\operatorname{polylog}((n+H+2)/\epsilon)
                     \quad\text{gates and qubits}.
$$
This handles **all chain counts, lengths and spacings**. The input is
an explicit list of the strip's cells or its chain intervals, with
size and orientation retained as coherent controls. Output the
ordinary word on those cells, with clean error at most $\epsilon$,
including references. The adjoint compresses the corresponding
signed line. The gate model has bounded arity and no unit-cost
indexed reads.

For example, a batch of conversions in the
[band schedule](../routing/slab-free.md) with total public run
capacity $\widetilde O(b)$ now costs $\widetilde O(b)$, including
when every strip has many chains and some are long. This removes
the factor $\sqrt m$ in the [calendar bound](skew-calendar.md)
for chain cap $m$. The interior mixed crossings, recursive
extractions and permutations of the resulting words are separate.
This result alone leaves the full QFT exponent unchanged.

The circuit combines two ingredients from the earlier preparations.
It uses a rational function of the deletion process as in
[short chains](skew-short-chains.md) and a fixed list of attempted
deletions as in [sparse tableaux](../growth/sparse-tableau.md).
The new step is to take the **reciprocal** rational function.
Its drift is linear. Each chain gets its own smoothing height and
predicted peak time. A packing estimate on these heights keeps the
total number of attempts quasilinear even though individual rates
can be as large as the entire strip.

## 1. A martingale with a linear drift

Use directional contents $x=\sigma c$ with $\sigma=\pm1$.
At any stage the remaining set $U$ is a union of disjoint integer
chains. Deleting the head of a chain increments its head by one,
and an exhausted chain stays inactive. The squared first-box law
is $A_x(U)/|U|$ where
$$
 A_x(U)=\prod_{v\in U\setminus\{x\}}
                      \left(1-\frac1{x-v}\right)
$$
on $U$ and zero elsewhere. Only heads have positive mass. This law
iterated on the remaining strip gives exactly the squared word law.

An epoch starts at $D$ of size $k>0$ and performs $\lceil k/2\rceil$
deletions. Write $U_s$ for the set after $s$ deletions and
$j=k-s$ for its size. For $z=a+\mathrm i Y$, $Y>0$, set
$$
 P_U(z)=\prod_{x\in U}\left(1-\frac1{z-x}\right)
       =1-\sum_{x\in U}\frac{A_x(U)}{z-x},\qquad R_U=1/P_U .
$$
The expansion is by residues. The rates sum to $|U|$. Also
$R_U(z)=1+\sum_{x\in U}B_x(U)/(z-x-1)$ with $B_x\ge0$ and
$\sum_x B_x=|U|$, by the same expansion with reversed coordinates.

Put $R_s=R_{U_s}(z)$ and $\Delta R_s=R_{s+1}-R_s$.
Deleting $x$ gives $\Delta R_s=-R_s/(z-x)$. With $\mathbb E_s$
denoting expectation given the history through $s$ deletions,
the probabilities $A_x/j$ give
$$
 \mathbb E_s \Delta R_s=\frac{1-R_s}j,\qquad
 \mathbb E_s |\Delta R_s|^2
       =|R_s|^2\frac{\operatorname{Im}P_{U_s}}{jY}
       =\frac{-\operatorname{Im}R_s}{jY}.                      \tag{1}
$$
Through the last pre-deletion step $s_*=\lceil k/2\rceil-1$,
this gives a martingale starting at zero with increments as shown,
$$
 M_s=\frac{k}{j}(R_s-1)-(R_0-1),\qquad
 \Delta M_s=\frac{k}{j-1}(\Delta R_s-\mathbb E_s\Delta R_s)
                    \quad(s<s_*).
$$
In particular $R_s=C_s+(1-s/k)M_s$ where
$C_s=(1-s/k)R_0+s/k$.

Let $L$ be a sufficiently large integer multiple of
$\lceil\log_2((n+H+2)/\epsilon)\rceil$, $0<\epsilon\le1/2$, and put
$J=2^{16}L$. For any fixed query with $Y\ge J$ put
$$
     d=\min_{0\le u\le1/2}|(1-u)R_0+u|.
$$
If $d\ge J/(4Y)$ then, except with probability $4e^{-L}$,
$$
    |R_s|\ge\tfrac12 |C_s|
                         \qquad(0\le s\le s_*).                 \tag{2}
$$

To prove this stop when $|M_s|\ge d/2$ or at step $s_*$.
At the minimizer in the definition of $d$ one has
$|R_0|\le2d+1$ and $-\operatorname{Im}R_0\le2d$.
Before stopping, $|R_s|\le3d+1$ and $-\operatorname{Im}R_s\le 5d/2$.
Since $k/(j-1)\le2$ for $s<s_*$, centering the increment gives
$$
 |\Delta M_s|\le 4(3d+1)/Y\le28d/J,\qquad
 \mathbb E_s|\Delta M_s|^2\le 4\frac{-\operatorname{Im}R_s}{jY}.
$$
As $\sum_{s<s_*}1/(k-s)\le1$, the accumulated conditional variance
of each stopped component is at most $10d/Y\le40d^2/J$.
For either sign of a component $X$ with
$V_s=\sum_{r<s}\mathbb E_r[(\Delta X_r)^2]$,
$\exp(\theta X-\theta^2V)$ is a supermartingale for
$\theta=J/(1024d)$ by taking conditional expectations in
$e^u\le1+u+u^2$ at $u=\theta\Delta X$ with $|u|\le1$.
At the stopping time, a crossing requires some signed component
at least $d/4$. The exponential bound gives probability at most
$4\exp(-\theta d/4+40\theta^2d^2/J)\le4e^{-L}$ after a union over
four choices. Without a crossing $|R_s-C_s|\le d/2$ gives (2).

## 2. Choosing the heights and charging each scale

Let $l_i$ and $h_i$ be the initial left endpoint and length of
chain $i$. At dyadic heights $Y\ge\max(J,h_i)$ query
$R_0(l_i+\mathrm iY)$ to absolute error at most $1/(100Y)$.
Use the first height for which its estimate $\widehat R$ passes
either test
$$
      \operatorname{Re}\widehat R\ge1/2
            \quad\text{or}\quad -Y\operatorname{Im}\widehat R\ge J .
                                                                    \tag{3}
$$
Call the selected height $Y_i$. Testing through the next power
of two at least $\max(J,8k)$ always suffices since
$|R_0-1|\le k/Y$. The selected query has $d\ge J/(4Y_i)$ by
the real part in the first case and the absolute imaginary part
in the second. This uses the actual approximate comparison,
including at threshold ties.

**Packing lemma.** For every starting strip,
$$
          \sum_i Y_i=O\big(kJ\log^2(2n+2k+2J)\big).              \tag{4}
$$
The initial heights cost at most $2\sum_i(J+h_i)$. All extra
cost is the sum of the heights at failed tests, since a doubling
adds its previous height.

Fix one dyadic $Y$ and partition the line into half-open intervals
of length $Y$. For every interval with a failure choose a failing
head $a$. Let $m$ be the number of initial heads in that interval.
The argument of $P_D(a+\mathrm iY)$ is
$$
 \phi=\sum_{x\in D}\int_x^{x+1}\frac{Y\,dv}{(v-a)^2+Y^2}
           \in (0,\pi).
$$
Each head supplies one occupied unit interval and the missing
unit interval immediately preceding it. The occupied intervals
are distinct and the missing intervals are distinct. Each is at
distance at most $2Y$ from $a$. Since the whole-line integral
is $\pi$, both $\phi$ and $\pi-\phi$ are at least $m/(5Y)$.
It follows that $-Y\operatorname{Im}R_0
=Y|R_0|\sin\phi\ge 2m|R_0|/(5\pi)$. Failure in (3) implies
$-Y\operatorname{Im}R_0\le2J$ and $\operatorname{Re}R_0\le0.51$.
Consequently
$$
       m\le 5\pi J\,|P_D|\le 11\pi J\,|P_D-1| .
$$
For any fixed $x$ the sum of $1/|a+\mathrm iY-x|$ over the chosen
heads is $O(\log(2n+2)/Y)$ by spacing of their intervals.
Use the positive residues of $P_D$ to sum the last display.
At most $O(kJ\log(2n+2)/Y)$ heads can fail at this height.
This proves (4), including sparse inputs with very long gaps.

The queries cost $\widetilde O(k)$ in a circuit at size $k$.
For example, sum $\log(z-x)-\log(z-x-1)$ for all sites by the
[batched complex log calculation](skew-short-chains.md#3-reading-conditional-masses-for-all-prefixes-at-once)
at all requested heights and exponentiate. The real part of the
query can be integral here since its imaginary part is at least
one. On a dyadic source interval of width $s$ centered at $c$
with $|a-c|\ge2s$ use the series in $(x-c)/(z-c)$, of ratio at
most $1/4$. Split closer intervals down to singletons. Each query
uses constantly many intervals per level. Sorted joins retrieve
all the signed moments, with logarithmic degree sufficient for
inverse-polynomial accuracy. Both $|P|$ and $|R|$ are at most
$1+k/Y$. Hence the log and exponential routines require only
polynomially many logarithmic bits, including guard bits for
the sum and (3).

## 3. A fixed schedule of attempts

The selected queries depend only on the starting strip. Taking
a union of (2) over all chains costs at most $4ke^{-L}$ and
controls every $s=0,\ldots,s_*$ simultaneously. On a good trajectory
the current head $x_i$ remains within $Y_i$ of $l_i$, so its
pole contribution to $\operatorname{Im} P$ gives
$$
   A_{x_i}\le 2Y_i\operatorname{Im}P
      \le\frac{4Y_i}{|(1-s/k)R_0+s/k|}.                         \tag{5}
$$
Inactive names have zero rate.

Use the selected estimate in (3) and put $a_i=\operatorname{Re}\widehat R$.
If $a_i\ge1/2$, set $r_i=0$. Otherwise take $r_i$ to be the nearest
integer to $-ka_i/(1-a_i)$ clipped to $[0,\lceil k/2\rceil-1]$.
Then for $d_s=1+|s-r_i|$ the deterministic integer envelope
$$
       w_{s,i}=\min\left(k,\left\lceil
            \frac{64kY_i}{2^{\lfloor\log_2 d_s\rfloor}}\right\rceil\right)
                                                                    \tag{6}
$$
dominates the rate in (5) on good paths. Indeed the actual
rate is always at most $k$. In the first case the denominator
in (5) is at least $0.49$. In the second case, if the cap $k$
is inactive, $d_s>64Y_i$, and the absolute real part computed
from $a_i$ is at least $(d_s-2)/(2k)$ by clipping and rounding.
The modulus of the true denominator is at least $J/(4Y_i)$,
so its estimate differs by at most one tenth of the true modulus.
This gives the bound with slack.

Take $W_s$ the smallest power of two at least
$2(k+\sum_i w_{s,i})$. Assign each chain a disjoint interval of
$w_{s,i}$ codes and make all excess codes dummy. Each attempt
draws a uniform code and an independent comparison fraction.
For a proposed chain accept if the fraction is less than
$\min(1,A_{x_i}/w_{s,i})$. Within each step take the first
successful attempt and ignore later ones. Provide
$$
       T_s=\left\lceil\frac{L W_s}{k-s}\right\rceil
$$
attempts, flagging a timeout if none succeeds. Without clipping
the success probability is $(k-s)/W_s\le1/2$ and the conditional
law is exactly $A_x/(k-s)$. Coupling until the first envelope
violation or timeout therefore costs at most
$5ke^{-L}$ in probability. By (4) and harmonic
summation over (6),
$$
 \sum_s W_s=O\big(k^2+k\log(2k)\sum_iY_i\big),\qquad
 \sum_s T_s=O\big(kLJ\log^3(2n+2k+2J)\big).                     \tag{7}
$$

**Avoiding the rectangular table.** Each chain has only
$O(\log(2k))$ constant-weight intervals of steps by (6).
Decompose each into disjoint nodes of a dyadic time tree.
Sort by node and chain to allocate code intervals within each
node. A step uses its ancestor nodes in a fixed order, with
offsets given by prefix sums of their weight totals. Deliver the
totals by sorted joins for all steps. This gives every $W_s$ and
$T_s$. Expand the attempts into chronological slots using prefix
sums of $T_s$ and a sorted join with public slot numbers.

For any simultaneous list of attempt codes, look up each step's
ancestor totals, identify the node, and locate the code within
it by a sorted predecessor join against the node's intervals.
Given a step and a known successful chain, find its unique
ancestor node by requests for that chain at all the ancestors.
This recovers the interval for the inverse sampling routine.
Both directions cost $\widetilde O(k)$ on the entire list in
(7), with independent registers for repeated requests. These
lists only require the starting strip and the raw code bits.
They do not require advance knowledge of which attempts succeed.

## 4. Time recursion and positive cleanup

Use the [time recursion for fixed names](../growth/sparse-tableau.md#3-a-reversible-time-recursion)
on the chronological attempt slots. Here are the precise changes.
Represent $P_U$ by integer charges, initially $-1$ at each chain
start and $+1$ one beyond its end. A deletion at $x$ adds $+1$
at $x$ and $-1$ at $x+1$. Keep at a target $y$ the exact net
charge there and the sum of charge times $\log|y-z|$ at all
other sites $z$. At the current head of an active chain the net
charge is $-1$ and exponentiating this sum gives $A_y$.
The possible rates lie in $[1/k,k]$ when positive. For the lower
bound, use at most $k-1$ factors below one at distinct distances
at least two in the first-box product.

For each chain appearing $a$ times in an interval of the balanced
time recursion, keep the entry head and tables at that head
through offset $a$. There are at most twice the interval length
in records. On completion of its left subinterval, shift each
right entry head by the count of left successes of that name,
using sorted joins. The requested right offsets are contained
in the parent list. Add the successful left charges to the
right targets by the same batched log-distance sums, separating
zero distances exactly. Leaves compare the current rate with the
scaled comparison fraction, update at most once per step and
pass the step's success bit through recursive boundaries. Use
a persistent failure flag with fixed defaults after timeout.
The tables and shifts over one depth cost $\widetilde O(k)$
including bounded integer and real arithmetic. Save all work,
copy the deletion list and reverse once.

For clarity, forward evaluation still leaves the raw random bits
entangled with the word. The following inverse conditional
preparation clears those bits with **positive amplitudes**.
At a fixed good recorded word each step's pre-deletion state is
determined. Put $p_s=(k-s)/W_s$. The first success index has
geometric weights $p_s(1-p_s)^j$ at zero-based $j<T_s$,
independent of which chain succeeded. Include the timeout branch
of probability at most $e^{-L}$ in this auxiliary preparation.
Independent Bernoulli bits followed by a scan give this index.
Erase the bits after the first success by inverse rotations and
the earlier bits and success bit from the index.

* Later attempts have unrestricted uniform code and fraction.
  The successful one has a uniform code in its chain's interval
  and uniform fraction in the accepting interval. These are
  ordinary controlled interval states on bounded binary registers.
* Each earlier attempt is uniform conditional on rejection.
  Start with uniform code and fraction, compute the rejection
  predicate, and on rejection flag success with auxiliary amplitude
  $1/(2\sqrt{1-p_s})$. Uncompute the predicate. The good part is
  the normalized rejection state divided by two. One ordinary
  amplitude amplification step with the positive sign makes
  the state deterministic. Explicitly, if $U$ prepares the slot
  and $\Pi$ selects its good flag, apply
  $U(2|0\rangle\langle0|-I)U^\dagger(I-2\Pi)$ to $U|0\rangle$.
  Clear the resulting good flag by a bit flip in each enabled
  slot. Use the displayed signs under control, since the number
  of enabled slots is coherent. Each zero reflection is local to
  one slot including its flag. All slots together use a constant
  number of simultaneous query layers.
* The raw attempts determine the success index. Recompute their
  predicates, scan for the first success and erase the index.
  For all these query layers the current head is the initial
  head plus the number of strictly earlier **steps** of that
  name. Evaluate the charge sums with a dyadic decomposition of
  the preceding step prefix. Each event and query needs only
  logarithmically many time intervals, using the same sorted
  moment calculation within each interval. Give each query a
  fixed dyadic decomposition determined by its own target and
  step. Use exact integer moments on dyadic coordinates and a
  prescribed summation and rounding order per target. The answer
  is then independent of the other targets in that layer, even
  with finite precision. With the word fixed, the joins implement
  independent slot predicates on superposed codes and clear their
  work before the reflections.

This describes the ideal conditional state for the continuous
comparison fractions, up to the timeout component. With finite
fractions use thresholds rounded to $b$ bits, evaluating each to
absolute error $O(2^{-b})$, $b=O(L)$ with a sufficiently large
constant. In both tape preparations use identical uniform padding
for unused slots and bits beyond each effective code width.
Compare with ideal fractions by adding unused
uniform binary tails. For the forward recursion the probability
of a discrepancy on the correct trajectory is at most
$O(2^{-b}\sum_s T_s)$, since every used fraction is fresh.
For inverse preparation at a fixed good word a rounded failure
predicate changes a uniform slot vector by $O(2^{-b/2})$, including
the constant amplification polynomial $3a-4a^3$ at good amplitude
$a$ near $1/2$. The successful interval changes its normalized
vector by $O(k2^{-b/2})$ since its conditional accepting fraction
is at least $1/k^2$. Use identical finite step-based thresholds
in inverse preparation and index erasure. At ideal thresholds
the index is completely determined on the conditional support.
The same uniform-tail comparison on those conditional intervals
bounds erasure errors, even if the time recursion used different
rounding. This argument needs accuracy of each predicate only
on the intended uniform or conditional vectors.

More explicitly one can compare both preparations with the joint
positive vector of the exact word and the independent raw tapes
conditioned on that word through the first success of each step.
On good words without timeouts, disintegrating the forward uniform
tapes gives exactly those geometric and interval amplitudes,
including the word amplitude. Bad trajectories and timeouts cost
at most the square root of their probability in each comparison.
The finite comparisons above add
$\operatorname{poly}(n+H,L)2^{-b/2}$ in norm. Thus the inverse
conditional circuit applied to the forward state leaves a clean
word to error $\operatorname{poly}(n+H,L)e^{-\Omega(L)}$.
Exact integer operations, clamping log rates to
$[-\log k,\log k]$ on active heads, squared tolerances for
small rotations and reversible synthesis to inverse-polynomial
shares of the target error give the stated precision cost.

Restart at sizes $\lfloor k/2\rfloor$ until empty, using public
caps $\lfloor H/2^j\rfloor$ for epoch $j$. Equation (7) gives fixed
slot budgets in every epoch, including coherent sizes. Epoch
states can be recovered from the deletion list by sorting, and
all temporary histories used to update the next strip erase.
An initial interval representation expands into individual
cells by prefix sums and ranked joins. Apply the phase
$\sigma^{\#\{i<j:c_i>c_j\}}$ by sorting **physical** contents,
retaining the original word. The squared first-box product
already used directional contents. Summing over the geometric
caps and taking a clean isometry hybrid proves the proposed
quasilinear cost, including the adjoint on the ideal image.

## 5. Finite comparison and cleanup checks

The [reference checks](../../../tests/test_strip_fast.py) exercise
the discrete martingale and its variance bounds, the height packing,
scheduled code intervals, time recursion and conditional tape law.
For four small strips, both physical signs and 512 attempts per step,
they also contract the conditional adjoint with the forward uniform
tape. One attempt keeps every code, fraction and flag amplitude
through the two reflections. At fixed word and first-success index
the slots factor. Sum the products of their overlaps, then sum against
the signed target amplitudes over all legal words. For overlap $a$
with the clean target the joint vector error is $\sqrt{2-2a}$,
including all orthogonal garbage and timeout components.

| Directional contents | 4 fraction bits | 10 fraction bits |
| --- | ---: | ---: |
| $-3,0$ | 0.02228 | 0.000345 |
| $0,1,4$ | 0.04334 | 0.000699 |
| $-5,-1,0,2$ | 0.04901 | 0.000671 |
| $0,1,4,7,8$ | 0.06484 | 0.001019 |

Reversing the sign of the controlled reflection product gives
error above 1.4 in all eight cases. These small instances use the
capped branch of (6), exact rational thresholds before rounding
and numerical rotations. The nonconstant envelopes are tested
separately. This checks amplitudes and cleanup, with fault-tolerant
synthesis and large-instance resource estimates still open.
