# Computing a coherent probability rotation

The [angle compiler](../../../experiments/exterior_angles.py) implements the
probability rotations in the [exterior transform](exterior-compiler.md).
It takes two little-endian
unsigned words $A,B$ of width at most $w$, a Boolean enable and a target
qubit. For $0\le A<B$ put $\phi=\arccos\sqrt{A/B}$. The desired action
is $R_y(2\phi)$ on an arbitrary target. On zero it gives amplitudes
$\sqrt{A/B},\sqrt{1-A/B}$. The disabled action and the cases $A\ge B$
(including $B=0$) are identity. These defaults also apply on failure
branches. Inputs can be in superposition.

For $b\ge1$ output precision bits, the arithmetic error in operator norm
is at most $1.5\,2^{-b}$. The emitted circuit uses $O((w+b)^2)$ X,
CNOT and Toffoli gates with the same bound on work bits, plus at most
$b+1$ controlled public rotations. The implementation uses no
data-indexed angle table. An optional XOR interface writes the angle
index $j$ to a separate $b+1$-bit answer word, so a later circuit can
retrieve precomputed angles via the shared lookup.

## Fixed-point arithmetic

Set $m=b+3$, $g=b+4+\lceil\log_2(m+1)\rceil$ and $S=2^g$.
Obtain $x=\lfloor S\sqrt A\rfloor$ and
$y=\lfloor S\sqrt{B-A}\rfloor$ by reading base-four digits in
descending order, appending $g$ zero pairs. If the previous root is
$r$ with remainder $d$, the new remainder candidate is $4d+e$ for
digit $e$. Subtract $4r+1$ and append a one to the root precisely
when this difference is nonnegative. Otherwise keep $4d+e$ and
append zero. Indeed $(2r+1)^2-(2r)^2=4r+1$. After $j$ pairs,
$0\le d<2r+1$ fits $j+1$ bits. Including the signed trial subtraction,
each step takes $O(j+1)$ Boolean gates.

For $i=0,\dots,m-1$ set $s_i=1$ when $y\ge0$ and $s_i=-1$ otherwise.
Accumulate the signed integer increments
$$
 s_i\,\operatorname{round}\left(\frac{2S}{\pi}\arctan(2^{-i})\right).
$$
For the next decision update both coordinates from the same old pair,
$$
 x'=x+s_i\lfloor y/2^i\rfloor,\qquad
 y'=y-s_i\lfloor x/2^i\rfloor.
$$
The shifts use sign extension. No last update is needed.
The $i=0$ increment is $S/2$. The other public constants are computed
as rationals by the alternating series for $\arctan(1/q)$ at $q\ge2$
and the identity $\pi=16\arctan(1/5)-4\arctan(1/239)$.
With $g+10$ working bits each arctangent error is below $2^{-g-10}$.
The resulting scaled increment error, including integer rounding, is
less than one unit. The constants depend on $b$ alone. Each has
polynomial classical computation cost in $b$.

Coordinates use $g+\lceil w/2\rceil+3$ signed bits. The norm growth of
the unrounded updates is at most
$\prod_i\sqrt{1+4^{-i}}\le\exp(2/3)<2$. Each floor update adds a
vector of norm at most $\sqrt2$. Starting even from two separately
maximal unsigned radicands, the resulting magnitude is bounded by
$2\sqrt2(S\,2^{w/2}+m)<4S\,2^{\lceil w/2\rceil}$, so there is no
wrap. Invalid $A>B$ branches use a masked modular difference as their
radicand and produce the identity. The angle accumulator fits $g+3$
signed bits since $\sum_i \arctan(2^{-i})<2$ and the total integer
rounding error is at most $m$.

Round the accumulator to the nearest multiple of $2^{g-b}$ and clamp
the resulting index to $[0,2^b]$. Handle $A=0<B$ and $A\ge B$ by
their known endpoints. Index $j$ represents $R_y(j\pi/2^b)$. Each
increment controlled by a bit of $j$ is a public power-of-two fraction
of $\pi$. The arithmetic tape is uncomputed after the rotations, since
no Boolean decision depends on the target. Reversing the XOR interface
also works for a nonzero initial answer.

## Error on all branches

Compare with the real-coordinate trajectory starting at
$S(\sqrt A,\sqrt{B-A})$ and taking the **same computed signs**. Its
angle before step $i$ is $r_i=\phi-\sum_{k<i}s_k\alpha_k$ with
$\alpha_i=\arctan(2^{-i})$. Its norm is at least $S$ for $B\ge1$.
Divide both trajectories by the accumulated gains. The initial floor
and the update errors give a relative discrepancy at most
$\rho=\sqrt2(m+1)/S$. This accounts for wrong sign decisions near
the axis. A wrong sign requires $|\sin r_i|\le\rho$.

Starting with $0\le r_0\le\pi/2$, the first sign is positive, so
$|r_1|\le\alpha_0$. Inductively $|r_i|\le\alpha_{i-1}+\arcsin\rho$
stays below $\pi/2$. With the correct sign, use
$\alpha_{i-1}\le2\alpha_i$. With a wrong sign use
$|r_i|\le\arcsin\rho$. Both give $|r_{i+1}|\le\alpha_i+\arcsin\rho$.
Thus the physical half-angle error before public gate synthesis is at most
$$
 \alpha_{m-1}+\arcsin\rho+\frac{\pi m}{2S}+\frac{\pi}{4\,2^b}
 \ \le\
 \left(\frac14+\frac{\sqrt2}{8}+\frac{\pi}{32}+\frac{\pi}{4}\right)2^{-b}
 <1.5\,2^{-b}.
$$
Clamping cannot increase the error. The operator norm error of two
such rotations is bounded by their half-angle difference. Coherent
controls take a direct sum, so the bound is uniform with arbitrary
reference systems.

The [finite lowering pass](../../../experiments/finite_gate_lowering.py) gives an
additional sum of operator errors of the actual public words. Its
conjugate-pair construction cancels projective phases, and the inverse
uses the exact adjoint word. A tolerance $\delta/(2(b+1))$ per increment
and $b\ge\lceil\log_2(3/\delta)\rceil$ suffice for target error $\delta$
in the mathematical model. The executable public angle interface uses
binary64 values and a finite synthesis search. Its numerical checks have
a rounding floor and do not certify arbitrary precision. The integer angle
computation itself uses no floating-point arithmetic.

## Checks

The [tests](../../../tests/test_exterior_angles.py) run the emitted Boolean gates
for all 4,096 six-bit input pairs, including zero denominators, invalid
ratios and dirty answer words. They require all arithmetic work to clear.

| Fraction bits | Boolean gates for angle XOR | Largest half-angle error in radians |
|---:|---:|---:|
| 1 | 6,016 | 0.46365 |
| 4 | 11,847 | 0.06624 |
| 8 | 23,807 | 0.003990 |
| 12 | 37,723 | 0.0002524 |

A separate three-bit mass test with five angle bits, a runtime enable,
and synthesis tolerance $0.002$ emitted 63,170 Clifford+$T$ gates in the
tested environment. The sum of actual word errors was below $0.004082$.
The test propagates a coherent superposition including both target values
and checks the adjoint round trip. Finite-word rotation matrices are
multiplied from the synthesized words. These counts concern one probability
rotation and exclude the rest of the exterior transformation.

## Optional grid synthesis

Pass `synthesizer=GridSynthesizer(1e-9)` to the finite lowering pass.
For a public controlled rotation $R_y(\theta)$, Qiskit's `gridsynth_rz`
supplies a finite approximation to $R_z(\theta/2)$. Conjugating by $SH$
takes $Z$ to $Y$. Calling this new word $V$, the active branch implements
$X V^\dagger X V$ and the inactive branch implements $V^\dagger V$.
A common phase of $V$ cancels on both branches. The backend reuses the
exact Clifford+$T$ shortcut for multiples of $\pi/2$ and takes the literal
adjoint of the cached positive word for negative angles.

For tolerance $\tau$ the search requests $\max(\tau/4,10^{-15})$.
Acceptance requires that the matrix multiplied from the word pass the
operator-norm test against $R_y(\theta)$ at $\tau$, without fitting a
global phase. This binary64 check is numerical evidence and gives no
interval certificate near the rounding floor. A miss raises
`SynthesisFailure` before the word enters the cache. Search runtime and
word lengths can vary with the synthesis implementation. The tested
Qiskit 2.3.0 interface has no seed parameter.

At $\tau=10^{-9}$, one copy of each controlled angle $\pi/2^j$ for
$j=0,\ldots,14$ used 6,684 elementary gates in this environment.
The maximum measured error was $2.17\times10^{-10}$ rounded up, and
their sum was below $1.27\times10^{-9}$. The
[grid tests](../../../tests/test_exterior_synthesis.py) independently simulate
all four input columns of each emitted word and check the clean
auxiliary on a materialized circuit. A full transform must weight every
error and gate count by how often the corresponding word occurs.

## Independent rational certificate

The [verifier](../../../experiments/exterior_certificate.py) returns an exact
`Fraction` bounding the operator error for the *binary64* target angle.
It reads the actual controlled word and checks the local wires, the two
CNOTs, and the literal inverse pairing. Negative angles are reduced to
their adjoints. Unsupported words are rejected. It does not use the
synthesizer's numerical error estimate, matrix or half-word metadata.
A complete budget must also charge for representing the ideal public
angle in binary64.

The control-zero block is exactly the identity. The active matrix
$X V^\dagger X V$ and the target are both in $SU(2)$. Their difference
has the form
$\left(\begin{smallmatrix}a&-\bar b\\b&\bar a\end{smallmatrix}\right)$,
so its operator norm equals the length of its first column. The verifier
propagates that column exactly in
$\mathbb Z[\sqrt 2,i,1/2]$ and rounds its four real coordinates down
using integer square roots. On a grid of spacing $1/P$ the resulting
Euclidean error is at most $2/P$.

For $x=|\theta|/2$, choose $k\ge0$ with $x/2^k\le1$ and
$P=2^{128+2k}$. Rational Taylor evaluation of sine and cosine stops when
the first omitted term is at most $1/P$ in magnitude. Taylor's remainder
bound applies through the intervening zero coefficient. After rounding
down, the complex exponential has error at most $3/P$. Perform $k$
squarings, truncating both components after each one. If the current
error is at most $r/P\le1$, the next is at most $(3r+2)/P$ by
$2d+d^2\le3d$ for $0\le d\le1$. Starting at $r=3$, the numerator is
always below $4\cdot3^k<P$. An integer square root rounded up bounds
the distance between the two grid points. Adding both radii proves the
claimed upper bound with no floating-point operations after reading the
target angle.

The [certificate tests](../../../tests/test_exterior_certificate.py) compare
against independent high-precision matrix products and singular values,
including a binary64 approximation to $\pi$ and deliberate corruption
of the emitted words. For the 25 grid words at $\pi/2^j$,
$j=0,\ldots,24$, with synthesis tolerance $10^{-9}$, the largest
rational bound in this run was below $2.46\times10^{-10}$.
