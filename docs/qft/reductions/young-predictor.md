# Superlinear gate bounds on intervals of symmetric-group sizes

The [all-sizes packing argument](young-lookup.md) gives a power of
$\log\log n$ over the baseline at constant error. Here we obtain a
power of $\log n$ over the baseline on intervals. For the exact
transform and sufficiently high precision, the [matching argument](young-batch.md)
gives a power of $\log n$ over the baseline at every large size.

Write $G(n)$ for the minimum number of two-qubit gates for the full
[Young orthogonal transform](../hexagon/main.tex) with binary one-line
inputs, two separately stored tableau indices in the manuscript's
box coordinates and clean isometry error at most $1/4$ in operator
norm on the legal subspace. The result also holds for two tableau
row words. Allow arbitrary depth, arbitrary pairs of wires, free one-qubit
gates and any finite number of clean ancillas. The circuit is unitary.
Logarithms are base two.

**Theorem.** There are constants $c,\eta>0$ such that for every
sufficiently large integer $p$ there are powers of two
$p^\eta\le d\le w\le p$ for which
$$
  32dw\le\log n\le d^2w
  \quad\Longrightarrow\quad
  G(n)\ge c d^3 n w\ge c d\,n\log n .
$$
Consequently $G(n)=\Omega(n(\log n)^{1+\eta/(1+2\eta)})$ on these intervals.
In particular no family uses $O(n\log n)$ gates at every size. The
intervals grow without bound, even in the ratio of their endpoint
logarithms. The argument does not show that they cover a tail of the
integers. It proves an infinite limsup for $G(n)/(n\log n)$ and leaves
the liminf to the separate packing argument. Section 6 widens the intervals to
$32w\le\log n\le d^2w$ using the stronger formal result.

## 1. External lower bound

We use Theorem 7.4 and Definitions 7.2–7.3 of Claude,
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf)
(December 2026). See also
[$\texttt{GuessingIsHard}$ and $\texttt{NoPredictor}$](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Statements.lean).
We use only the paper's exponent three. The reduction below is separate
from the external Lean development.

For each sufficiently large $p$ the theorem supplies $d,w$ as above.
Put $L=2^w$. For **every** power of two $t$, sample $t$ independent
uniform permutations $\pi$ of $[L]=\{0,\dots,L-1\}$ and independent
uniform arrays $Y,Z$ of $tL$ words of $w$ bits. We write
$(\pi Y)_{\pi(i)}=Y_i$ within each list. A predictor sees permuted
fixed labels of $2w$ bits and the two arrays. Choose label $(i,0)$
at position $i$, so at position $j$ it sees $i=\pi^{-1}(j)$.
For a quantum predictor with one bit of output $e$, the bound is
$$
 \mathbb E_\pi\left|\mathbb E_{Y,Z,\text{circuit}}
 (-1)^{e+\langle\pi Y,Z\rangle}\right|<2^{-tL/d}
 \qquad\text{if its size is at most } d^3 tLw .
$$
The binary inner product includes every word and bit. This model
allows general two-qubit channels, measurements and reuse of classical
bits. We will construct such a predictor if $G(n)$ is too small.

## 2. Two inversions

For any legal permutation $g$, real orthogonality gives
$F|g^{-1}\rangle=S F|g\rangle$, where $S$ swaps the tableau indices.
If $U$ has clean error $\delta$, then $U^\dagger S U$ inverts with
vector error at most $2\delta$. Indeed $SU|g\rangle$ and
$U|g^{-1}\rangle$ are each within $\delta$ of $F|g^{-1}\rangle$.
One inversion on a legal basis input therefore gives the exact inverse
upon measurement with probability at least
$(1-2\delta^2)^2\ge49/64$. We measure after each inversion and use
fresh workspace. When both ideal inputs are legal, the probability
of two correct answers is at least $(49/64)^2>1/2$.

Each inversion costs $O(G(n)+n\log n)$ gates in the predictor model.
Merge successive one-qubit operations on each wire between two-qubit
gates. Wires in no two-qubit gate and outside the data and swapped
registers can be dropped as they have no effect on the measured bits.
The swap costs at most $O(n\log n)$ for the manuscript's two lists of
box coordinates, or two tableau row words. We embed a smaller
permutation on the first slots and fix all unused slots. Converting
zero-based values to one-based values and back by a binary increment
or decrement costs $O(\log n)$ per slot. On malformed measured words
use any fixed total decoding, for instance subtraction and truncation.

One can also use just unitaries and a final measurement, as in the
formal predictor model. Keep the first answer, copy its computational
bits to fresh qubits by CNOTs and use the copies as classical controls.
Retaining the original register makes distinct answers orthogonal.
Prepare fair coins by Hadamards while keeping a copy, and compute each
classical gate reversibly into fresh space. This costs a constant
number of two-qubit gates per Boolean gate, including the decomposition
of Toffoli gates. Retaining all garbage gives the same distribution
on the final measured bit.

## 3. Packing the lists

Put $R=8d$, $H=L^R$ and let $t$ be the largest power of two with
$tL\le n$. Then $n/2<tL\le n$. For $\log n\ge32dw$,
$$
 t=RHB,\qquad B\ge H^2
$$
with $B$ a power of two, since $\log(2RLH^3)\le32dw$ for large $d$.
List indices are $(s,a)$ with $s\in[R]$, $a=(h,l)\in[H]\times[B]$.
Represent indices by fixed-width bit strings and use XOR for addition.
At every $(a,j)$ concatenate the $R$ inverse keys and the $R$ words
of $Z$ into strings
$$
 I_{a,j}=(\pi_{s,a}^{-1}(j))_{s\in[R]},\qquad
 V_{a,j}=(Z_{s,a,j})_{s\in[R]} .
$$
Both strings have $\log H$ bits. Pad $V_{a,j}$ on the right with
$\log B-\log H$ fresh independent fair bits to form $W_{a,j}$.

1. Invert the array on $HBL$ positions given by
   $$
    (a,j)\longmapsto(b,j),\qquad
    b=(h\oplus I_{a,j},\,l\oplus W_{a,j}).
   $$
   Call the event that this array is a permutation $E$.
   On $E$, a correct answer at $(b,j)$ yields $a$. XOR of the two
   high parts yields the entire vector $I_{a,j}$.
2. Expand to $R$ slots at each $(b,j)$. Invert the array
   $$
    (s,b,j)\longmapsto(s,a,\pi_{s,a}^{-1}(j)).
   $$
   On the correct branch this is a permutation of $tL$ slots. It is
   the first inverse applied independently for each $s$, followed by
   the given inverse permutations within lists.
3. At $(s,a,i)$ the second answer gives $(s,b,j)$ with
   $j=\pi_{s,a}(i)$. XOR the low parts of $a$ and $b$ and take block
   $s$ from the first $\log H$ bits. The recovered word is
   $Z_{s,a,\pi_{s,a}(i)}=(\pi^{-1}Z)_{s,a,i}$.

These steps involve fixed wiring and word operations. In particular
$s$ in the last extraction is the *position* of the output, so no
variable-index selection circuit is needed. The two inversions, local
processing and final inner product cost at most
$C(G(n)+n\log n)$ gates for an absolute $C$.

## 4. The first array is legal often enough

For each high part $h$ form a histogram for every $j$,
$$
   D_h(j,x)=\#\{l:I_{(h,l),j}=x\},\qquad x\in[H].
$$
The vectors $D_h$ are independent and identically distributed across
$h$. Their coordinates within one vector need not be independent.
They take at most $(B+1)^{LH}$ values. If the probabilities of those
values are $q_v$, convexity gives
$$
 \Pr[D_h\text{ all equal}]=\sum_v q_v^H
 \ge (B+1)^{-LH(H-1)} .
$$
Given equal histograms with common value $D$, for each $j$ and target
high part $u$ there are exactly $\sum_h D(j,u\oplus h)=B$ sources.
Conditional on the keys, the low parts are still independent uniform
strings, since the $Z$ words and padding are independent. Each of the
$LH$ groups fills its $B$ positions with probability $B!/B^B$.
Writing $M=HBL=tL/R$ gives
$$
 \Pr(E)\ge (B+1)^{-LH(H-1)}(B!/B^B)^{LH}\ge 2^{-3M}.
$$
Indeed $B!\ge (B/e)^B$ and $(H-1)\log(B+1)/B\le1$ for large $H$
uniformly in $B\ge H^2$, by monotonicity of $\log(B+1)/B$.

## 5. Invalid inputs cannot cancel the correlation

Denote the actual decoded array by $\widehat Z$, even on failures.
Only now use $Y$, returning $e=\langle Y,\widehat Z\rangle$. For
fixed $\pi,Z$, padding and measurement outcomes, character
orthogonality gives
$$
 \mathbb E_Y(-1)^{e+\langle\pi Y,Z\rangle}
 =[\widehat Z=\pi^{-1}Z].
$$
Thus the mean correlation is exactly the probability of recovering the
entire array. No check of $E$ and no promise about the unitary on
illegal strings are needed. It is at least
$$
 \tfrac12\,2^{-3M}>2^{-8M}=2^{-tL/d}.
$$
The external theorem implies
$C(G(n)+n\log n)>d^3tLw>d^3nw/2$. Since $\log n\le d^2w$ and
$d$ tends to infinity, this yields $G(n)\ge d^3nw/(4C)$.
Finally $\log n\le d^2p\le d^{2+1/\eta}$ gives
$d\ge(\log n)^{\eta/(1+2\eta)}$.

## 6. Wider intervals and coverage

The formal version of Theorem 20.1 gives a stronger threshold. See
[NoQuantumPredictor and QuantumPredictorBound](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Predictors/Butterfly.lean),
the [quantum reduction](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Quantum.lean)
and the [signed predictor bound](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Predictors.lean).
Specialize to one digit, arity two and exponent three. With possibly
different $\eta,d,w$ this replaces $2^{-tL/d}$ by $2^{-tL}$. Now set
$R=8$ throughout. For $\log n\ge32w$ we still have $B\ge H^2$,
and the lower bound on the correlation exceeds $2^{-8M}=2^{-tL}$.
The same gate bound follows throughout $32w\le\log n\le d^2w$.

For these intervals take $0<\eta<1/3$, decreasing it if necessary.
Let $\mathcal H$ be the set of sizes where
$G(n)\ge c n(\log n)^{1+\eta/(1+2\eta)}$. Then
$$
 \rho:=\liminf_{X\to\infty}
 \frac{1}{\ln\ln X}\sum_{\substack{3\le n\le X\\ n\in\mathcal H}}
       \frac{1}{n\ln n}\ \ge\ \frac{2\eta}{1-\eta}.
$$
To see this, suppose $\rho<1$ and let $X$ approach infinity along
a sequence attaining the liminf. Fix $0<s<1$ and choose
$p=\lfloor(\log X)^{1-s}\rfloor$. Put $x=\ln(\log X)$,
$y=\ln p=(1-s)x+o(1)$, $u=\ln w$ and $v=\ln d$. Thus
$\eta y\le v\le u\le y$. The prefix below $2^{32w}$ contributes
at least $\rho u-o(x)$ by the definition of the liminf. The hard
interval from $2^{32w}$ to $\min(X,2^{d^2w})$ contributes
$\min(2v,x-u)-O(1)$ by integration of $1/(n\ln n)$. Hence
$$
 \rho x\ge \min\big((\rho+2)\eta y,\ x-(1-\rho)y\big)-o(x).
$$
The second entry exceeds $\rho x$ by $(1-\rho)s x+o(x)$.
Divide by $x$ and let $s$ decrease to zero to obtain
$\rho\ge(\rho+2)\eta$. This proves the claim.

There is also an all-cutoffs statement for a different quantity. Take
$p=\lfloor(\log X)/32\rfloor$ and $n=2^{32w}\le X$. Then
$$
 \max_{3\le m\le X}\frac{G(m)}{m\log m}
 \ \ge\ \frac{G(n)}{n\log n}
 \ \ge\ (c/32)d^3
 \ =\ \Omega((\log X)^{3\eta}).
$$
This applies to any nondecreasing upper bound on the normalized cost
of a family. There is no monotonicity assumption on the minimum $G$.

## 7. Scale issue for this construction

The following gives a sufficient target for this method. For each
power of two $w$, let $P(w)$ be the infimum of $s/(tLw)$ over all
power-of-two list counts $t$ and all predictors of size $s$ achieving
correlation at least $2^{-tL}$ for the address labels in Section 1.
The construction with $R=8$ works for **every** such $w$ with
$32w\le\log n$, independently of the external theorem. Thus
$$
 \frac{G(n)}{n\log n}+1
 \ \ge\ \frac{1}{2C\log n}
   \max_{\substack{w\text{ a power of two}\\32w\le\log n}} wP(w).
$$
In particular it would suffice to show
$\max_{w\le x} wP(w)=\omega(x)$, even if some widths have cheap
predictors. Conversely, any unbounded sequence with
$G(n)\le A n\log n$ forces $P(w)\le 2C(A+1)(\log n)/w$ for
**all** these widths at each size on the sequence.

The external result supplies $P(w)\ge d^3$ at a width chosen
somewhere in $[p^\eta,p]$. It gives no guarantee that
$wd^3$ dominates $p$ for the chosen width. The second inversion
uses a full address per word after expanding the packed keys. Even
free local processing would leave the factor $w/\log n$ in the
normalized bound. Padding the inversion with fixed points alone
does not fix this issue. The [all-sizes proof](young-lookup.md)
instead applies a bijection to many lists packed in one word.

The [finite checks](../../../tests/test_young_predictor.py) exercise the
packing and correlation identities. They do not establish the asymptotic
lower bound or formalize the reduction.
