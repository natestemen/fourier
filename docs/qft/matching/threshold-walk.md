# Can the two-color walk use a cheap address at every step?

15 December 2026. There is a linear gate obstruction **per separately
implemented segment** of the natural central-comparison walk, even
if only its two-dimensional rotating plane is used. The data can be
encoded arbitrarily before the first segment and the encoding can
change completely at each boundary. Thus a quasilinear algorithm by
this route needs a genuinely long collective step, or a different
interface between steps. A single clean scalar signal at one nearly
resonant time would already suffice for the full transform.
Section 4 proves the linear cost even on the actual two branches
of a controlled forward trajectory at one fixed count adjacent to
the threshold. It uses a unitary rational function of the segment.

## 1. The rotation and one useful time

Use $N=2k$ letters with $4\mid k$ and $z=h^{-1}E$ the preimage
of the alternating half-set. Let $j$ count the $11$ pairs among
the $k$ consecutive pairs, $p_i=z_{2i}\oplus z_{2i+1}$ and
$\sigma_i=-(-1)^{p_i}$. Put
$$
 Q=\operatorname{diag}(\sigma_i),\quad
 u=k^{-1/2}\sum_i|i\rangle,\quad W=(2uu^\dagger-I)Q,\quad
 \alpha=u^\dagger Q u=1-4j/k,\quad \theta=\arccos\alpha .
$$
At $\alpha=0$ the count is exactly at threshold. The sign of the
cosine of the walk eigenangle distinguishes $j<k/4$ from $j\ge k/4$
when equality is resolved using a cutoff halfway between $0$ and
$4/k$. Ordinary coherent phase estimation on $u$ at precision $1/k$
therefore uses $O(k)$ steps for constant error, with logarithmic
amplification. Alternatively the
[Chebyshev signal](../spin/vacuum-synthesis.md#an-explicit-response-attaining-the-bound)
is $u^\dagger W^d u=\cos(d\theta)$.
The [one-image split](../reductions/point-hook.md#1-one-hidden-image-in-full)
implements $Q$ with two color phases and one public minus sign,
at proposed cost $\widetilde O(k)$ including reversal. Reflection
about $u$ is a uniform range preparation, a reflection about zero
and its inverse preparation, with polylogarithmic cost. Thus the
separate-step implementation is quadratic up to logarithms.

**One-time revival.** Take the nearest even $d$ to $\pi k/4$.
Use a Hadamard test on $u$ and correct the public sign
$(-1)^{d/2+k/4}$. Its mean is
$$
       (-1)^j \cos\!\left[d\arcsin(4x/k)-\pi x\right],
           \qquad x=j-k/4 .
$$
For $|x|\le k/8$, the absolute angle in brackets is at most
$C(|x|/k+|x|^3/k^2)$ by Taylor's theorem. Under uniform $h$,
the [bounded-difference tail](../spin/vacuum-response.md#4-controlling-the-exceptional-set)
gives $\mathbb E x^2=O(k)$ and $\mathbb E x^6=O(k^3)$, with
exponentially small probability outside this interval. The mean
failure of the sign test is consequently $O(1/k)$ by
$1-\cos y\le y^2/2$. In particular, it eventually meets the
[constant average-error criterion](../spin/blade-correction.md).
It suffices to realize the **signed block** of this one test to
the required operator precision, even by a destructive experiment.
There is no need to accurately resolve the eigenangles everywhere.
On the two central levels the corrected signs also have opposite
orientation up to $O(k^{-2})$ error. The oscillations farther away
make this a direct route to the vacuum decoder, not a monotone
comparison there.

## 2. A lower bound with changing data encodings

For $|\alpha|<1$ put $v_\sigma=(Qu-\alpha u)/\sqrt{1-\alpha^2}$.
The orthonormal basis $u,v_\sigma$ has
$$
       W^{\pm d}u=\cos(d\theta)u\mp\sin(d\theta)v_\sigma .        \tag{1}
$$
Fix one level $j$. All $\binom{k}{2j}$ choices of the negative
coordinates of $\sigma$ occur. Assign $j$ of them to full pairs
and the rest to empty pairs, orient the mixed pairs arbitrarily,
then map the selected letters to $E$. Fix one $h$ per pattern.

Suppose a segment implements $W^d$ on just this plane to vector
error $\epsilon$ with fresh work returned clean, for every $h$.
Precisely, for any unit vector $a$ in the plane, require
$$
        U\big(|B_h\rangle |a\rangle |0\rangle\big)
             \simeq |B'_h\rangle W_h^d|a\rangle |0\rangle .    \tag{2}
$$
The data states can be arbitrary and the two encodings need not
agree. All work depending on $h$ is counted as data. A phase
depending on $h$ can be put in $B'_h$. The address has to be
available separately at both ends.
Use fixed data, address and scratch wires at the interface, charging
any swaps that move data to the address or back. Arbitrary changes
of data basis are allowed, including entanglement with idle data.
No promise is made on other address states.
Let $b$ be the number of distinct input data qubits touched by
the circuit, and write $s=|\sin(d\theta)|>0$. For
$$
        T=\left\lceil \frac{k(1-\alpha^2)}{s^2}
                         \log(10k)\right\rceil,\qquad
        T\epsilon\le1/10,
$$
we have
$$
                \boxed{b\ge \log_2\binom{k}{2j}-2.}            \tag{3}
$$
In particular every bounded-arity circuit for the segment costs
$\Omega(k)$ gates when $j$ stays a constant fraction away from
the two endpoints of its range. Work, routing, nonlocal
connectivity and computation between data touches are unrestricted.

**Proof.** Alternate $U$ and $U^\dagger$ with fresh addresses in
state $u$ and fresh work. Unitarity implies (2) in reverse on
the whole ideal output plane, in particular at $u$. The ideal
evolution thus gives $T$ independent address records alternating
between the two signs in (1), with no data reset circuit. A
hybrid gives final vector error at most $T\epsilon$ because it
compares the two operations on the ideal input at each step,
even when the actual state leaks outside the promise.

On each record choose a uniformly random one of the two alternating
perfect matchings of the cycle of $k$ address positions. Measure in
the basis of sums and differences of each matched pair, normalized
by $\sqrt2$. A minus outcome on $\{i,i+1\}$ is impossible when
$\sigma_i=\sigma_{i+1}$. Otherwise its probability, including
the probability of selecting that matching, is exactly
$$
                     \frac{s^2}{k(1-\alpha^2)} .
$$
Indeed the uniform part cancels, and the coordinate difference of
$v_\sigma$ is $\pm2/\sqrt{k(1-\alpha^2)}$.
A union bound over all $k$ edges gives probability at least $.9$
of seeing every differing edge. These edges recover the whole
sign pattern up to a common sign. Guess that sign by a fair coin.
The success probability including the vector error is at least
$.45-.1=.35$.

This decoder uses only the reduced state on the $b$ touched input
qubits. All idle qubits are spectators in the entire forward and
reverse sequence, even if initially entangled with the touched
ones. For $M$ equiprobable messages any measurement of a $b$-qubit
encoding has success at most $2^b/M$. Indeed for density matrices
$\rho_i$ and effects $D_i$, sum
$\operatorname{tr}(D_i\rho_i)\le\operatorname{tr}D_i$
over the messages. This proves (3).
The proof needs just the forward promise at $u$ and the inverse
promise at $u$. The full plane is a convenient way to obtain both.

## 3. Consequences for segmentation

For **every** integer $1\le d\le k/8$ one can choose a level with
$|\alpha|\le 1/2$ and $s$ bounded below by an absolute constant.

* If $d$ is odd use $j=k/4$. Then $s=1$.
* If $d$ is even, round $k(1-\sin(\pi/(4d)))/4$ to the nearest
  integer. The target $\alpha$ is at most $\sin(\pi/8)$ and the
  rounding costs at most $2/k$. For large $k$ the angle error after
  multiplication by $d$ is at most $4d/(\sqrt3 k)\le1/(2\sqrt3)$.
  The ideal absolute sine was $1/\sqrt2$, giving a constant gap.

Thus if a walk of length $\Theta(k)$ is assembled from clean
segments of length at most $D\le k/8$ at individual error
$O(1/(k\log k))$ with sufficiently small constant, (3) forces
$\Omega(k^2/D)$ gates. The data encoding can be completely
different after each segment. For a standard dyadic
phase-estimation schedule one may apply (3) to each separately
implemented power on its active control branch. There are only
logarithmically many such powers if the powers themselves are
primitive, so this does not rule out quasilinear cost in that case.

Even if (2) is required only at the two **adjacent threshold
levels**, use $j=k/4-1$ for even $d\le k/8$. Now
$s=|\sin(d\arcsin(4/k))|\ge 2d/k$ for large $k$. The linear
bound still holds at error $O(d^2/(k^3\log k))$ per segment.
For example a family of approximate circuits with polylogarithmic
precision overhead can be tested at this precision with only
logarithmic losses. The argument also applies to coherent
superpositions of powers by fixing one admissible exponent.

The argument so far has an important limitation. If one only promises
the **single forward trajectory** from $u$ through consecutive
segments, the inverse at $u$ need not be correct. Section 4 recovers
a reusable record for a controlled trajectory. An address
entangled with the data across boundaries, or a signal compressed
directly to a scalar as in §1, is outside (2). This bound leaves
the unrestricted threshold and the full gate exponent open.

[Finite checks](../../../tests/test_threshold_walk.py) using the
[walk reference](../../../experiments/threshold_walk.py) verify the revival
against the balanced count law, the actual powers on the rotating
plane, the differing-edge probabilities on both time directions,
the two choices of witness levels and the rational reconstruction
in §4 with random complex completions on the unpromised subspace.

## 4. A controlled segment only on its actual forward state

The two-state requirement above can be weakened substantially when
the long walk is controlled, as in a Hadamard test. Suppose the
segment covers times $r$ through $r+d$, with
$0\le r<r+d\le k/8$. Require only the following two transitions,
with clean work to error $\epsilon$. On the inactive branch it maps
$B_h\otimes u$ to $B'_h\otimes u$. On the active branch it maps
$B_h\otimes W_h^r u$ to $B'_h\otimes W_h^{r+d}u$. The two branches
have the same data encodings at each boundary. We do not assume
correctness on the rest of the rotating plane. For
$\epsilon\le c/(k^4\log k)$ with a sufficiently small constant,
**each such segment must still touch $k-O(\log k)$ data qubits**.
Only the single adjacent threshold level $j=k/4-1$ is needed.

To prove this, compose the active operation with the inverse of the
inactive operation on a fresh uniform address and fresh control.
Use separate controls initialized to one and zero respectively
and retain their prescribed values. Preparation of all fixed data
can be conjugated away. The resulting unitary $V$ on the same
touched qubits, address and trial work satisfies
$$
     V(Ax+By)\simeq Cx+Dy,\qquad
       x=B_h\otimes u,\quad y=B_h\otimes(-v_\sigma),
$$
with zero trial work implicit, error at most $2\epsilon$, and
$(A,B)=(\cos a,\sin a)$, $(C,D)=(\cos b,\sin b)$,
$a=r\theta$, $b=(r+d)\theta$. This uses the inactive inverse
only at $u$ and on the ideal data $B'_h$.

**A unitary rational function recovers a reusable record.** Write
$\mu=\sin(a+b)$ and $\nu=\cos(a+b)$. If $|D|\ne |B|$, set
$$
              F(V)=(DI-BV)^{-1}(DV-BI).
$$
This is unitary since $|D-Bz|=|Dz-B|$ on the unit circle. It acts
on just the same qubits. Its use is purely in the dimension lower
bound, where the decoder may perform an arbitrary measurement.
The identities $D\nu-C\mu=-B$ and $A\mu-B\nu=D$ give
$$
 \|(DI-BV)(\nu x+\mu y)-(DV-BI)x\|
   =|\mu|\,\|Cx+Dy-V(Ax+By)\|\le2|\mu|\epsilon .
$$
Consequently $F(V)$ on $x$ returns the original data and prints
the address $\nu u-\mu v_\sigma$ with error at most
$2|\mu|\epsilon/\big||D|-|B|\big|$. This step replaces the missing
inverse promise on the active branch. The coefficients depend
only on the fixed level and the two times, hence are known to the
decoder independently of the message.

At the chosen level $\theta=\pi/2-\arcsin(4/k)$. For every integer
$1\le l\le k/4$, $|\sin(l\theta)|\ge c_1/k$ for large $k$.
Indeed for odd $l$ the corresponding cosine is bounded away from
zero and for even $l$ the sine has argument in $[4/k,1+o(1)]$.
This applies to $d$ and $2r+d$. Hence
$$
      |D^2-B^2|=|\sin(d\theta)\,\mu|\ge c_1^2/k^2,\qquad
      |\mu|\ge c_1/k .
$$
The record error is even at most $4\epsilon/|\sin(d\theta)|$
by cancellation. Repeat $F(V)$ with fresh trial work and address
$O(k^3\log k)$ times and use the differing-edge measurement of §2.
The total error is at most $O(k^4\log k\,\epsilon)$, proving the
claim. The dimension
bound is $\log_2\binom{k}{k/2-2}-2=k-O(\log k)$.

A serial controlled walk of length at least $k/8$ with clean
segments of length at most $D_{\max}\le k/16$ thus costs
$\Omega(k^2/D_{\max})$ even under this trajectory-only promise.
Use all the complete segments in its first $k/8$ steps. The
result permits a changing program but relies on the common data
state on the two branches. Branch-dependent memory at intermediate
times and a direct computation of the scalar remain possible.
