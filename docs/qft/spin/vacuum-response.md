# Parallel reconstruction from a symmetric vacuum response

15 December 2026. The [average-error decoder](blade-correction.md)
allows a small constant fraction of arbitrary mistakes. With symmetry
we can allow an **inverse-polylogarithmic average advantage over a
coin flip**, of either sign. In fact the circuit need never predict
the parity. It suffices that its response changes often enough
between neighboring pair counts. One biased product-state probe tests
all swap positions simultaneously.

The [amplified bound](#7-amplifying-only-informative-trials) is
$\widetilde O((n+C)/\sqrt\eta)$ for mean squared change at least
$\eta$ and experiment cost $C$. A
[robust version](#11-allowing-systematic-departures-from-symmetry)
tolerates mean squared deviations of order $\eta$ on padded inputs
at cost $\widetilde O((n+C)/\eta)$. The
[threshold alternative](#9-a-different-sufficient-primitive-with-just-one-jump)
uses binary search. These reductions are conditional. The
[double-coset circuit](vacuum-radial.md) does not implement
the required observable on arbitrary Young labels.

## 1. What is needed

Number letters from zero. On $m$ even letters take $E$ to be the odd
letters and $M_0$ the matching of consecutive pairs starting at zero.
Write
$$
 q_m(h)=\#\{\{v,w\}\in M_0:h(v),h(w)\in E\}.
$$
The [vacuum sign](blade-weak.md#1-from-the-blade-to-a-quadratic-boolean-phase)
is $(-1)^{q_m(h)}$. There are also $q_m(h)$ pairs with neither image
in $E$. For left permutations preserving the colors and right
permutations preserving the matching, the orbits are exactly the levels
of $q_m$. Indeed we can first align the three types of pairs and their
orientations, then relabel within each color.

Let $16\mid n$, $N=2n$, $L=\lceil10\sqrt N\log(2N)\rceil$. Work at
sufficiently large sizes that $2L\le n/8$. Assume a reversible binary
experiment on physical Young registers has signed clean block
$$
 \langle 0|U_N^\dagger Z_{\rm ans} U_N|0\rangle
    \simeq A_N=\sum_{h\in S_N}a(q_N(h))|\widehat h\rangle
                                    \langle\widehat h|,\qquad |a|\le1,
 \tag{1}
$$
where $\widehat h=F_N|h\rangle$, $a$ is real and the comparison is in
operator norm to precision $\xi$ on valid inputs (compress on both
sides). **Hidden diagonality is an additional hypothesis.** Invariance
under the two subgroup actions alone does not give it. The experiment
can otherwise destroy the input. We will only use certain compressions
of (1), as detailed below.

**Reduction.** Suppose we know a lower bound $1/N\le\eta\le1$ such that
$$
 D_N=\frac1{2L+1}\sum_{|j-N/8|\le L}|a(j+1)-a(j)|^2\ \ge\ \eta .
 \tag{2}
$$
No table of $a$ is required. Given the project's
[Fourier extension](../growth/fourier-extension.md) and
[paired tableau preparation](blade-correction.md#1-a-random-factorization-without-a-fourier-call),
the simpler, unamplified implementation of the two-index Young
transform to clean error $\epsilon$ costs
$$
       \widetilde O\!\left(\eta^{-2}\big(n+C(N,\xi)\big)\right)
 \tag{3}
$$
if (1) costs $C(N,\xi)$, with $\log(1/\xi)=O(\log(N/\epsilon))$.
Tildes hide logarithms of $N$ and $1/\epsilon$. Thus a quasilinear
experiment with inverse-polylogarithmic variation suffices. Section 7
improves the dependence on $\eta$ using a wider shift window. Conversely
the full QFT supplies $a(j)=(-1)^j$ by decoding, counting and reversing.
Round the input size up to a multiple of 16 by adding fixed points in
the permutation encoding and invert the Fourier extension on output.
Finitely many small sizes can use direct circuits.

## 2. Moving the count with fixed points

For an integer $s$ in $I=[n/8-2L,n/8+2L]$, extend by $n$ fixed points
and swap the middle two letters in each of the first $s$ consecutive
quadruples of the suffix. Call this suffix permutation $d_s$.
Each changed quadruple makes one all-odd and one all-even pair. Hence
$$
 V_s|\widehat r\rangle=|\widehat{r\oplus d_s}\rangle,\qquad
 q_N(r\oplus d_s)=q_n(r)+s.
$$
Use prefix extension and disjoint controlled adjacent Young actions,
in $\widetilde O(n)$ gates even in superposition over $s$.
It is enough that **each** $V_s^\dagger A_{\rm actual} V_s$ is
within $\xi$ of the logical diagonal with entries $a(q_n(r)+s)$.
There is no requirement on off-diagonal blocks between different
$s$ since the control register is retained.

Compress first by including $V_s$ in the experiment, then simulate
the exponential of this signed block for unit time, obtaining
$$
                |\widehat r\rangle\longmapsto
   e^{i a(q_n(r)+s)}|\widehat r\rangle .
 \tag{4}
$$
Use the [reflection and Taylor construction](blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment)
with no target $Y$ and two half steps, since $e^{1/2}<2$.
It costs a logarithmic number of calls to the experiment and inverse.
In the exact comparison circuit the internal work returns clean.
If a direct diagonal phase is available one can instead use its squared
chord differences in (2) and skip the simulation.

For any integer $b$ with $|b-n/8|\le L$, averaging over a uniform
$s\in I$ gives
$$
 \mathbb E_s|e^{ia(b+1+s)}-e^{ia(b+s)}|^2
 \ \ge\ \frac4{\pi^2}\frac{2L+1}{4L+1}\eta
 \ \ge\ \gamma,\qquad \gamma=\eta/8.                          \tag{5}
$$
Indeed $b+I$ covers the entire window in (2), and the angle difference
has absolute value at most two. Keep a fresh uniform $s$ in each trial.
This gives a common lower bound even when the unknown changes are
concentrated on only a subset of the levels.

## 3. Reading all the differences in one trial

Use any one of the [24 families](blade-correction.md#3-a-constant-number-of-quadratic-families-for-random-permutations).
A public right translation $Q$ chooses one of three input matchings.
Write $M=hQM_0Q^{-1}h^{-1}$ for its image under the hidden $h$.
A public left matching $P$ pairs even and odd letters in blocks of 16.
Its bins are edges $i=(v,w)$, its binary incidence matrix is $B$ and
$P(x)$ swaps the bins selected by $x$. All translations and inverses
have linear adjacent length. The **integer** count is
$$
 b(x)=q_n(P(x)hQ)=\sum_{v<M(v)} z_v z_{M(v)},\qquad z=E\oplus Bx .
$$
Write $x^{i,c}$ for $x$ with coordinate $i$ set to $c$. Then
$$
 d_i(x)=|b(x^{i,0})-b(x^{i,1})|\in\{0,1\},\qquad
 d(t)\oplus d(0)= B^T M B\, t\pmod2 .                         \tag{6}
$$
If the bin is itself an $M$ edge its contribution stays zero.
Otherwise the two settings select exactly one of the two mate colors,
so $d_i$ is their XOR. In particular $d_i$ depends on at most two
other bits. Mates in one external bin give constant one. In the
internal case the row of $B^TMB$ vanishes, also as required by (6).

For a chosen word $t$ set $p=\gamma/64$. Prepare the product of
$$
      \sqrt{1-p}\,|t_i\rangle+\sqrt p\,|1-t_i\rangle
$$
over all bins. Translate by $P(x)$ and $Q$, apply (4), undo the
translations and undo the product preparation. Retain the resulting
bits and the shift register. Conditional on $\widehat h$ the probability
of output one at bin $i$ is exactly
$$
 P_i(t)=p(1-p)\,\mathbb E_{s,x_{-i}}
 \left|e^{ia(b(x^{i,0})+s)}-e^{ia(b(x^{i,1})+s)}\right|^2.   \tag{7}
$$
Undo bit $i$ first. Its one amplitude is a signed difference times
$\sqrt{p(1-p)}$. The remaining control words are orthogonal and their
inverse preparations do not affect this marginal. The expectation
uses independent flips of the other bits at rate $p$. This calculation
gives a readout for **every** row in the same trial.

If $d_i(t)=0$, at least one of at most two bits must flip to produce
a signal. Since the squared chord is at most four,
$$
                 P_i(t)\le 8p^2(1-p)=\gamma p(1-p)/8.
$$
For $d_i(t)=1$ the derivative survives with probability at least $1-2p$.
To use (5) we need central counts for most of these flip patterns.

## 4. Controlling the exceptional set

For a uniform permutation on $m$ letters the preimage of $E$ is
a uniform half-set. The mean of $q_m$ is $m(m-2)/(8(m-1))$.
Exchanging one selected letter with one unselected changes the count
by at most one. Reveal the $m/2$ letters without replacement. Coupling
the possible next choices by their transposition bounds each Doob
increment by one, so for $u>1$
$$
         \Pr(|q_m-m/8|>u)\le 2e^{-(u-1)^2/m}.                  \tag{8}
$$

For each fixed word and either forced setting, $P(x^{i,c})hQ$ is
uniform for uniform $h$. Average (8) over flips, then apply Markov.
Except on a fraction at most $32e^{-(L-1)^2/n}$ of $h$, the probability
over $x_{-i}$ that either count misses the logical window is at most
$1/8$. Union bound over the $O(n\log n)$ choices of row, probe and
family below. The total discarded fraction is $n^{-\omega(1)}$.
This argument concerns a fixed, public list of probes.

On the remaining inputs, for each $d_i(t)=1$,
$$
 P_i(t)\ \ge\ p(1-p)\gamma(1-2p-1/8)
           \ \ge\ 3\gamma p(1-p)/4.
$$
Threshold the one frequencies at $\gamma p(1-p)/2$. By multiplicative
Chernoff bounds, $O(\gamma^{-2}\log n)$ independent trials per word
give probability of **any** row error below $1/100$ with a suitable
constant. Rows within a trial can be highly correlated. Independence
across trials holds for fixed $h$ because the ideal phase preserves
that label and the trial work is fresh.

## 5. From the readout to both indices

Each row in (6) has at most two nonzeros. Use the zero word and the
binary coordinates of the nonzero bin labels $u$ and their cubes $u^3$
in $\mathbb F_{2^\ell}$, $\ell=\lceil\log_2(n+1)\rceil$.
XOR with the zero readout. For two distinct labels the sums
$S=u+v$ and $T=u^3+v^3$ determine $uv=(T+S^3)/S$.
Zero syndrome is empty and a single label is the case of one zero
root. Solve the binary linear system $X^2+SX=uv$ for the roots and
check the answer. The [field decoder](blade-weak.md#2-reading-an-unknown-matching-from-one-fixed-phase)
uses polylogarithmic gates per row, including total handling of invalid
words.

For clarity, the eight matchings per right translation pair block
offset $2j$ to $2((j+r)\bmod8)+1$ for $r=0,\ldots,7$.
Vote for both vertices of each recovered neighboring bin.
If each source block sends at most two vertices to any target block,
the true mate gets at least seven votes and a wrong candidate at most
three. The [traffic estimate](blade-correction.md#3-a-constant-number-of-quadratic-families-for-random-permutations)
bounds failure by $O(1/n)$ for each uniform matching. The right
templates are $M_0$, its cyclic shift by one, and $M_0$ with its first
three pairs replaced by $(0,2),(1,5),(3,4)$. Their images give the
[marked alternating cycle](blade-weak.md#3-breaking-the-remaining-symmetry-and-cleaning-the-transform).
Sorted joins and pointer doubling recover $h$ reversibly. Use a fixed
total fallback on malformed reports and retain the entire tape.
The whole permutation report has average failure $e<1/8$ for large
$n$. No pointwise guarantee was used.

Apply the [Bell factorization and coherent correction](blade-correction.md#1-a-random-factorization-without-a-fourier-call)
$$
 |\widehat g\rangle\longmapsto
  \frac1{\sqrt{n!}}\sum_{xy^{-1}=g}|\widehat x,\widehat y\rangle .
$$
Each factor is marginally uniform, so the predicted quotient is wrong
with probability at most $2e$ for **each** $g$. Apply a Walsh character
of the predicted quotient and reverse. The exact signed compression is
diagonal since both hidden labels are retained, with gap at least
$1-4e$ in the correct direction for every character. The reflected
walk and coherent majority amplify this constant gap with logarithmic
overhead. A Walsh sandwich reads the entire word. The
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
then gives the full transform.

There are $24(1+2\ell)$ probe settings, $O(\eta^{-2}\log n)$ trials
per setting, and logarithmically many repetitions in the clean
correction. Every trial has quasilinear overhead apart from the calls
to (1). Keep fresh simulation work and compare to exact controlled
phases on arbitrary control data, including inverse calls. Use the
[unitary extension estimate](blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment)
when reflecting about prepared subspaces.
Take a per-call tolerance bounded by $\epsilon$ divided by a sufficiently
large polynomial in $N$ and $\log(2/\epsilon)$, including arithmetic
and synthesized rotations. Telescoping then proves (3) without
assuming that a failed physical experiment preserves a label.

More generally $N>n$ may be a multiple of 16 with
$N/n\le\operatorname{polylog}(n/\epsilon)$. Use $N-n$ dummy letters
and center the shift at $(N-n)/8$. It suffices that the shift windows
fit inside $[0,(N-n)/4]$. In the estimates using a central physical
window, (8) still gives a superpolynomially small logical tail
since $N\ge n$. The [coherence note](vacuum-coherence.md#6-removing-even-score-symmetry-by-splitting-after-padding)
uses this freedom to keep the count-shifting suffix short.

## 6. Weak advantage and zero advantage

Let $K=N/2$. For uniform $h$,
$$
 p_j=\Pr(q_N(h)=j)=
 \frac{\binom Kj\binom{K-j}j2^{K-2j}}{\binom{2K}K}.
$$
Its successive ratios $(K-2j)(K-2j-1)/(4(j+1)^2)$ show unimodality
with mode $K/4+O(1)$. Stirling gives $p_*=\max_jp_j=O(N^{-1/2})$.
Set $\beta=|\sum_jp_j(-1)^ja(j)|$. Extend $p$ by zero and $a$ by
its endpoint values. Add a shifted copy of the alternating sum and
use $\sum|p_{j+1}-p_j|=2p_*$ to obtain
$$
 2\beta\le \sum_j p_j|a(j+1)-a(j)|+2p_*.
$$
Cauchy, (8) and the maximum atom bound give
$$
 (2\beta-2p_*)_+^2\le (2L+1)p_*D_N+N^{-\omega(1)} .
$$
An average prediction advantage $\delta$ in either orientation gives
$\beta=2\delta$. Hence inverse-polylogarithmic advantage suffices,
even when the predictor is systematically reversed on whole levels.
Applying this to an unknown predictor needs only a promised lower
bound on the advantage.

For example $c(j)=\cos(2\pi j/3)$ has $D_N\to3/2$ and correlation
$O(N^{-1/2})$ by summation by parts against a mean-zero periodic
sequence. For **exactly zero** parity correlation set
$$
 a(j)=\tfrac12(c(j)-\beta_c(-1)^j),\qquad
 \beta_c=\sum_jp_j(-1)^jc(j).
$$
This is bounded by one and has $D_N\to3/8$. These examples specify
sufficient responses, not their circuits.

## 7. Amplifying only informative trials

We can replace $\eta^{-2}$ in (3) by **$\eta^{-1/2}$**. This matters
for a sparse response. A circuit recognizing a single central level,
with a constant jump there, would give a full transform in
$\widetilde O(n^{1/4}(n+C))$ gates. Weak parity advantage $\delta$
above the atom scale gives overhead $\widetilde O(1/\delta)$.
The argument uses the same signed block with a wider range of shifts.
It still does not require access to a classical table of the response.

### A smooth enough shift distribution

Set $s_0=(N-n)/8$, $H=4L$, $R=\lceil80\log_2 N\rceil$ and sample
$$
 w_s\ \propto\ 2^{-\lfloor |s-s_0|/H\rfloor},
 \qquad |s-s_0|<RH.
$$
Include one extra available shift at the upper end. These fit for all
sufficiently large sizes. Prepare the shell by $O(R)$ controlled
rotations with known integer weights, then a uniform signed offset in
the shell, counting the center once. Keep the shift control.
The weight of each offset with $|s-s_0|\le 2L$ is at least $1/(4H)$.

Fix any function $0\le u(j)\le1$ on the adjacent physical levels.
Write $W(b)=\sum_s w_s u(b+s)$ and $W_*=W(n/8)$. For $|b-n/8|\le L$,
$$
      W_*/2-N^{-60}\le W(b)\le 2W_*+N^{-60}.                  \tag{9}
$$
After shifting the summation index, common weights differ by at most
a factor two and the discarded boundary mass is at most $N^{-60}$.
Upgrade the good-$h$ event in §4 to require probability at most
$N^{-50}$ of an out-of-window count, both for free $x$ and each
forced bit. Equation (8) and Markov still discard a superpolynomially
small fraction. Use a **constant** flip probability $p=1/128$ here.

### A filter with almost orthogonal neighboring records

For scale $\tau$ a negative or zero power of two, estimate both
$a(j)$ and $a(j+1)$ coherently to accuracy $\tau/16$, using (4)
with shifts $s,s+1$ and $j=b(x)+s$. Keep the estimates and all
estimation work. This takes $\widetilde O(1/\tau)$ uses. For instance,
phase estimation on the unit-time phase has no wrapping ambiguity on
$[-1,1]$ after using signed angles. Take a sufficiently large constant
times $1/\tau$ time samples and the median of $O(\log N)$ fresh
estimates. The probability of either estimate missing is at most
$N^{-100}$ for every $j$ in the ideal circuit. This estimate uses
controlled unitary phases, available from the signed block. Mark
success if the estimates differ by at least $\tau$.

Denote the unnormalized success record by $G_j$ and its squared norm
by $u(j)$. The ideal record depends only on $j$.
$$
 |\Delta a(j)|\ge 2\tau\ \Longrightarrow\ u(j)\ge1-N^{-100},
 \qquad |\langle G_j,G_{j+1}\rangle|\le 3N^{-50}.               \tag{10}
$$
For the second inequality discard the bad estimates in both records.
A remaining successful record at $j$ has first estimate at distance
at least $15\tau/16$ from $a(j+1)$. The next record has first
estimate within $\tau/16$ of this value. Thus their good parts have
disjoint support. This holds for an arbitrary pattern of signs,
plateaus and jumps. By contrast two equal counts give identical
records including garbage. All controlled translations and internal
phase work have been undone before comparing records.

### Conditioning does not erase the parallel readout

For one probe word, the success probability $A$ before undoing the
product preparation is $\mathbb E_x W(b(x))$. The joint probability
of success and a one at row $i$ after undoing it is
$$
 p(1-p)\mathbb E_{x_{-i},s}
       \|G_{b(x^{i,0})+s}-G_{b(x^{i,1})+s}\|^2 .              \tag{11}
$$
This is (7) for vector amplitudes, projecting only on the common
success flag. Suppose $W_*\ge N^{-10}$.
On good $h$, (9) puts $A$ between $(1/2-o(1))W_*$ and
$(2+o(1))W_*$. For central counts with unequal settings, (9) and
(10) put the shift-averaged squared distance in (11) between
$(1-o(1))W_*$ and $(4+o(1))W_*$. Equal settings give zero.
The out-of-window contribution is at most $4N^{-50}$.
Consequently the probability of row one **conditional on success**,
divided by $p(1-p)$, is
$$
 \begin{cases}
 \le 16p+o(1)<1/5 & d_i(t)=0,\\
 \ge (1-2p)/2-o(1)>2/5 & d_i(t)=1 .
 \end{cases}
$$
Use threshold $3p(1-p)/10$. Only $O(\log N)$ successful samples
are needed per word. Neither the value of $W_*$ nor the number of
changes in the response is needed to choose this threshold.

### Finding a useful scale coherently

Take dyadic $\tau$ from 1 down to the first value at most
$\sqrt\eta/4$. Let $J$ be the number of scales. The central population
with $|\Delta a|<2\tau_{\min}$ contributes at most $\eta/4$ to (2).
Partition the rest into $[2\tau,4\tau)$, including the maximum 2.
Some scale has central density at least
$3\eta/(64J\tau^2)$ in its interval. By the lower bound on $w_s$
and (10), at that scale $A\ge c\eta/(J\tau^2)$ for every good $h$
and every probe, with an absolute $c>0$.

For each scale run fresh trials with a uniform random number of Grover
iterations from zero through $T_\tau-1$, where
$$
 T_\tau=\left\lceil C_0\tau\sqrt{J/\eta}\right\rceil .
$$
Mix these trials equally with zero iterations. Retain the choices in
orthogonal registers. Reflect about zero **trial work**, leaving the
input label alone, conjugated by the preparation, and use the success
flag for the other reflection.
The exact comparison preparation is controlled by the hidden label
on every trial state. For fixed $h$ the two-dimensional rotation
therefore multiplies the whole successful vector by a common scalar.
It leaves the conditional law (11) intact. For $A=\sin^2\theta\le1/2$
the mean success of the randomized part is
$$
 \frac12-\frac{\sin(4T_\tau\theta)}{4T_\tau\sin(2\theta)} .
$$
Taking $C_0$ large enough gives constant success at the useful scale.
For $A>1/2$ the unamplified part suffices.

Try $O(\log N)$ times per scale with a large constant, keeping a
fixed sufficiently large multiple of $\log N$ successful samples from
the first scale that supplies them, separately for each probe. If
none qualifies use a fallback. On good inputs the useful scale
qualifies with high probability. A scale with $W_*<N^{-10}$ supplies
even one success with probability at most
$O((1+T_\tau)^2 N^{-10}\log N)$, since
$|\sin((2r+1)\theta)|\le(2r+1)|\sin\theta|$. Union bound over all
scales and probes. For all other scales the conditional threshold
works, even given the success flags, by independence of the fresh
trials. Keep the records, flags and all reversible selection work.
The same average-error correction in §5 applies.

Finally $(1+T_\tau)/\tau=O(\sqrt{J/\eta})$ at **every** scale.
Including precision, inverse calls, sorting and amplification gives
$$
 \boxed{\quad \widetilde O\big((n+C(N,\xi))/\sqrt\eta\big).\quad} \tag{12}
$$
All phase estimates above are analyses of exact comparison circuits.
No successful branch has to be synthesized to relative precision.
Budget absolute operator errors over the entire amplified unitary
as in §5. The range $\eta\ge1/N$ keeps this a polynomial call count.


## 8. A lower bound that survives coherent error and padding

Here is a restriction on any proposed fast implementation of (1).
In the [point-degree model](blade-joint.md#1-model-and-success-criterion)
let $t$ charge the physical experiment $U_N$ alone, allowing arbitrary
shape-preserving gates and free transposition. Even if **only the
padded compressions** in §2 are accurate, at $N=2n$ we have
$$
 \max_{|j-N/8|\le L}|\Delta a(j)|\le
             O(t/N+\xi+1/N).                                  \tag{13}
$$
In particular $\xi=o(\sqrt\eta)$ forces $t=\Omega(N\sqrt\eta)$.
The [Chebyshev walk](vacuum-synthesis.md#an-explicit-response-attaining-the-bound)
matches this order for the task of supplying *some* response.
A single isolated jump of constant height already costs linear
point degree. This is a constraint on changes of shape, with no
superlinear elementary gate lower bound.

**The central operator.** Let $B_m=\binom m2$ and $T_m$ be the
average of left multiplication by a transposition. Its scalar at
$\lambda$ is $c_\lambda/B_m$, with $c_\lambda$ the sum of box
contents, by the Young diagonal form of the sums of transpositions
with given larger endpoint. Put $D=T_N^2$. Tensoring with the point
module removes and adds one box by restriction and induction.
This changes $c_\lambda$ by at most $2(N-1)$. Transposition of
the shape only negates it. Hence one degree changes the eigenvalue
of $D$ by at most $8/N$. In the signed contraction
$A=\langle0|U_N^\dagger Z_{\rm ans}U_N|0\rangle$ the total degree
is at most $2t$ and every nonzero block has spectral separation
at most $16t/N$.

This is an **operator norm** estimate on a commutator, with no
dimension factor. For any unit vectors $v,w$, take the Laurent
polynomial on the circle
$$
 p(e^{i\theta})=\langle v| e^{i\theta B_N^2 D}
                A e^{-i\theta B_N^2 D}|w\rangle .
$$
Its frequencies are integers in $[-b,b]$ with
$b=\lfloor 16t B_N^2/N\rfloor$, and it has modulus at most one.
For $b>0$, $z^b p(z)$ is a polynomial of degree at most $2b$ bounded
by $\max(1,|z|^{2b})$ by the maximum principle inside and outside
the unit disk. Its derivative at 1 is at most $2eb$ by Cauchy on
radius $1/(2b)$. Differentiate the Laurent polynomial at $\theta=0$
and take the supremum to get
$$
                   \|[D,A]\|\le (2e+1)16t/N .                  \tag{14}
$$
The zero-frequency case is immediate. This avoids assuming anything
about the diagonal entries of a nearly diagonal circuit.

**Almost invariant padded spaces.** With $V=V_s$ and
$\alpha=B_n/B_N$ we have
$$
 T_N V=\alpha V T_n+E,\qquad
 \|E\|=\sqrt{B_N-B_n}/B_N .
$$
Indeed the translations involving a suffix point take the padded
support into mutually disjoint cosets of the prefix subgroup.
Two distinct such transpositions have a product moving a suffix
point, so their translated isometries have orthogonal ranges.
Squaring gives $\|DV-\alpha^2VT_n^2\|\le2\|E\|$.
Compress (14) on the two sides, writing
$F_s|\widehat h\rangle=a(q_n(h)+s)|\widehat h\rangle$.
The triangle inequality yields
$$
 \alpha^2\|[T_n^2,F_s]\|\le (2e+1)16t/N+4\|E\|+2\alpha^2\xi .
 \tag{15}
$$
The error outside the padded block may have order-one norm.

**A witness on two levels.** Use the uniform normalized hidden
vectors on $q_n=b$ and $q_n=b+1$, for $b=n/8$.
With $k=n/2$ the upward and downward transition probabilities
from level $l$ for $T_n$ are
$$
 p_l^+=\frac{(k-2l)(k-2l-1)}{B_n},\qquad
 p_l^-=\frac{4l^2}{B_n}.
$$
For an increase, choose two mixed pairs and either of two swaps.
For a decrease choose one full and one empty pair and one endpoint
in each. The level space is invariant and its off-diagonal entry
is $\sqrt{p_b^+p_{b+1}^-}$ by reversibility.
This is bounded below by an absolute constant. Each holding
probability is at least $2\binom k2/B_n$ from same-color exchanges,
so the same lower bound up to a constant holds for $T_n^2$.
Thus the corresponding commutator entry has magnitude at least
$c|\Delta a(b+s)|$ for an absolute $c>0$. Choose $s=j-b$,
which is in §2's shift interval. As $\alpha=\Theta(1)$ at
$N=2n$, (15) proves (13). More generally (15) displays the
dependence on the size ratio.

## 9. A different sufficient primitive with just one jump

There is a useful distinction between a single marked level and a
**threshold**. For $N=2n$ suppose the response is negative below
$N/8$ and positive at and above it, with $|a(j)|\ge\zeta$.
Here allow every shift $0\le s\le n/4$ in the compression promise.
For any logical count $b\in[0,n/4]$ the first positive shift is
$n/4-b$. Reversible binary search using (4) and sign estimation
to accuracy $\zeta/2$ finds that shift in $O(\log n)$ comparisons.
One may include a virtual negative sentinel at $s=-1$.
Keep all comparisons, compute the parity of the recovered count,
and reverse. Since the ideal comparisons are deterministic, give
each estimated comparison wrong amplitude $O(\epsilon'/\log n)$
and telescope against the deterministic search, retaining comparison
work. Equivalently implement each comparison by compute, copy the
sign, reverse, at twice the wrong amplitude in clean error.
The [exact vacuum decoder](blade-weak.md#3-breaking-the-remaining-symmetry-and-cleaning-the-transform)
then costs $\widetilde O((n+C)/\zeta)$, including its phase precision.
A known reversed orientation works as well. This bypasses the
$N^{1/4}$ overhead of using variation alone for such a response.
Equation (13) still rules out sublinear point degree for constant
gap. A cheap collective threshold remains an open target.

The [matching reduction](../matching/threshold-geometry.md) now reduces
the physical register to one tableau, with each allowed shape
appearing once. The [transition-band construction](../matching/threshold-coherence.md)
removes the need for a sharp pointwise decision under an additional
symmetry of the integrated error.

## 10. What the query overhead measures

The square-root dependence in (12) is sharp up to logarithms for
**reconstruction from translated responses alone**. To state this
precisely, take $h\in S_n$ as a hidden classical parameter. The
only access is a reversible response on query registers $P,Q,s$ at
count $q_n(PhQ)+s$. Allow arbitrary permutations on the two sides,
coherent superpositions and arbitrary intervening gates independent
of $h$. There is no input copy of $|\widehat h\rangle$ in this
query model. The parallel trials above are valid here as well.

* For $a(j)=\sqrt\eta\,(-1)^j/2$ use the one-bit rotation
  $R_y(\arccos a(j))$, so its initial-zero signed expectation is
  $a(j)$. Then $D_N=\eta$ and every query and inverse is
  $O(\sqrt\eta)$ from the constant zero-score oracle. By the
  unitary hybrid bound $T$ queries give distance at most
  $O(T\sqrt\eta)$ from an $h$-independent output. Recovering a
  uniform $h$ with constant probability needs
  $\Omega(1/\sqrt\eta)$ queries.
* Even for deterministic answers the central equality test
  $[j=N/8]$ requires $\Omega(n^{1/4})$ queries. In the all-zero
  computation a fixed query has expected squared weight on the
  marked inputs at most $\max_j\Pr(q_n(h)=j)=O(n^{-1/2})$,
  because $PhQ$ is uniform for each address. Replace calls one at
  a time with the earlier calls still zero. Each replacement costs
  at most twice the square root of the marked weight in vector norm.
  Jensen and summation bound the average final distance by
  $O(Tn^{-1/4})$. The all-zero computation succeeds at most $1/n!$
  on average. The signed equality response has $D_N=8/(2L+1)$,
  matching (12) up to logarithms.

Neither hybrid applies to arbitrary operations on a supplied
Fourier column. In particular, these are not gate lower bounds
for the full QFT.

## 11. Allowing systematic departures from symmetry

Even exact dependence on the pair count is unnecessary. Here is a
robust variant with cost $\widetilde O((n+C)/\eta)$, still quasilinear
for inverse-polylogarithmic variation. Use the wider shift law of §7.
Suppose each compressed signed block is within operator error $\xi$
of a hidden diagonal with real entries $a_s(h)$, $|a_s(h)|\le1$.
There need only **exist** a profile $a$ satisfying (2) for which
$$
 \mathbb E_{h,s}\sum_{c=0}^1
  |a_{s+c}(h)-a(q_n(h)+s+c)|^2\ \le\ c_0\eta ,               \tag{16}
$$
with $h$ uniform on the logical group, $s$ distributed as $w_s$,
and $c_0>0$ a sufficiently small absolute constant. No knowledge
of the profile, the error set or its signs is required. For bounded
corruptions this permits a fixed positive fraction of errors at
constant variation. This law is on the **padded inputs**. A small
exceptional set among all physical permutations could contain every
one of those inputs. Coherent off-diagonal error still needs the
separate operator guarantee or a [coherence argument](vacuum-coherence.md).

**Calibration.** Put $g_j=e^{ia(j)}$, $u(j)=|g_{j+1}-g_j|^2$,
and use $W,W_*$ from (9). The estimates there apply to $u/4$.
Since $w_s\ge1/(16L)$ in the central window and the squared chord
is at least $4|\Delta a|^2/\pi^2$, we have $W_*\ge\eta/32$.
Use $p=1/1024$ and set $r=p(1-p)$. Alongside each product probe
at word $t$ take a calibration trial with the same distribution
on $x,s$. A fresh Hadamard bit chooses between shifts $s,s+1$,
then undergoes another Hadamard. Its one probability in the ideal
radial experiment is
$$
                B(t)=\tfrac14\mathbb E_x W(b(x)).
$$
In the data trial use (7) with the new shifts. Call a word central
if the free count and each forced pair miss the window with
probability at most $N^{-50}$ over the flips, as in §7.
For such a word, at sufficiently large sizes,
$$
 .12W_*\le B(t)\le .51W_*,\qquad
 \frac{P_i(t)}{rW_*}\ \begin{cases}
       \le .005 & d_i(t)=0,\\
       \ge .48 & d_i(t)=1 .
 \end{cases}                                                  \tag{17}
$$
Indeed for an unequal pair of settings the averaged squared chord
is $W$ at the smaller count, and the derivative can change with
probability at most $2p$. The tail contribution is negligible.

Use the exact comparison phases $e^{ia_s(h)}$ for the possibly
asymmetric diagonal. For fixed $h,t,P,Q$ define
$$
 Z=\mathbb E_{x,s}\sum_{c=0}^1
   |a_{s+c}(P(x)hQ)-a(b(x)+s+c)|^2.
$$
The Euclidean distance between actual comparison and radial trial
vectors, for either data or calibration, is at most $\sqrt Z$.
This follows before undoing any product rotations by orthogonality
of the controls and $|e^{iv}-e^{iw}|\le|v-w|$. In particular the
square roots of **all** marginal probabilities change by at most
$\sqrt Z$, simultaneously, with no factor for the number of bins.
If $Z\le10^{-4}rW_*$, then for the perturbed probabilities
$$
 .11W_*\le B'\le .52W_*,\qquad
 P_i'/(rB')\le .07\quad(d_i=0),\qquad
 P_i'/(rB')\ge .85\quad(d_i=1).
$$
Thus $O(\eta^{-1}\log N)$ fresh trials of each type and threshold
$.3r$ times the empirical calibration frequency give the whole
$d(t)$ with error at most $1/100$ by Chernoff and a union bound.
For example require the calibration within a factor $1\pm1/4$
and use binomial domination at the two displayed data boundaries.

**Correct words, not individual rows.** For uniform $h$ and an
independent uniform $t$, every fixed translation preserves uniformity
of $h$. Thus $\mathbb E Z\le c_0\eta$ by (16). By Markov and (8),
the chance of a noncentral word or excessive $Z$ can be made below
$10^{-5}$ for each family, using the fixed lower bound on $W_*$
and choosing $c_0$ sufficiently small.
Markov again and the union bound over 24 families leave all but
$24\cdot10^{-3}$ of the hidden permutations with bad-word fraction
at most $1/100$ in **every** family. For each required field word
$t$ choose a fresh uniform word $v$. Estimate $d(v)$ and
$d(v\oplus t)$, and XOR. By (6) the correct result is $B_P^T M B_P t$,
where $B_P$ is the incidence matrix of the public matching. Both
words are uniform. Hence for each retained $h$ the entire syndrome
column is right with probability at least $.96$. Repeat with fresh
words $O(\log N)$ times, retaining the words, and take reversible
bitwise majorities. A union bound gives error below $.01$ over
all needed bits and settings. Together with the traffic exception
this is below $1/8$ average permutation error for large $n$.
Use §5 unchanged. Only the physical synthesis errors must now
decrease with final precision. The systematic deviations in (16)
are handled in the exact label-controlled comparison circuit.

## 12. Finite checks

The [finite references](../../../experiments/vacuum_response.py) and
[tests](../../../tests/test_vacuum_response.py) check the integer shifts,
product-state interference against the row formulas, a sparse
one-level filter through recovery of all three matchings, Grover
rotation, the zero-correlation example, threshold search, the
transposition witness and padding leakage. The calibration tests
inject persistent errors depending on the control word and shift,
then check the masked decoder with deliberately corrupted words.
These tests use dense states or exact estimates at small sizes.
They do not compile the missing Young-register experiment.
