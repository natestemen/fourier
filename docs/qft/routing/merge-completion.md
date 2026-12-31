# Completing hidden edges and truncating the balanced flow

Consider the [signed flow](merge-flow.md) with $p\ge k$. Apply
the parity twist there, so both ordinary groups act trivially.
A partial matching between the $k$ marked sources and $k$ marked
targets has $h$ holes if it has $k-h$ edges. All widths below refer
to **post-twist** marked representations.

**Proposed circuit.** Take all inputs with at most $b$ holes and
at least one marked type of first-row length $w\le(1-\delta)p$,
where $0<\delta\le1$. The same circuit works for both choices of
side, with no type labels supplied. Its gate cost on the matching
register is
$$
                \widetilde O\left(\frac{k}{\delta}
          \min\{k,(b+1)/\delta^2\}^2\right)
            \subseteq\widetilde O\big(k(b+1)^2/\delta^5\big).
$$
For example, at $p=k$ with $b$ and $1/\delta$ of order
$k^{1/10}$, this is $\widetilde O(k^{17/10})$.
It agrees with the signed-flow unitary on this whole subspace
including superpositions, to clean operator error $\epsilon$.
Here logarithms include $p$ and $1/\epsilon$. The ordinary orbit
conversion and parity twists add $\widetilde O(p+k)$ gates.

* At $p=k$ this allows $b$ and $1/\delta$ polylogarithmic and
  unbounded Durfee size. In particular it gives growing numbers
  of input holes with general carrier states at a balanced cut.
* At $p\ge(1+\eta)k$, one can take $\delta=\eta/(1+\eta)$ with
  **no marked type restriction**.
* The circuit acts on a promised set of columns. Their outputs
  need not obey the input hole bound. This does not give the full
  balanced unitary. The [top column](merge-limit.md) handles $b=0$
  even without the width condition.

## 1. A collective completion and its first failure

For a matching $x$ with occupied source set $B$, complete the
missing edges uniformly. This is the isometry
$$
 J|x\rangle=\frac1{\sqrt{h!}}\sum_{g\supseteq x}|g,B\rangle .
$$
Sorting and uniform permutation preparation suffice. The incidence
matrix $Z$ in the [degree construction](merge-flow.md#2-orthogonalize-by-degree)
obeys an exact intertwining on the mask alone,
$$
  (I\otimes Z_{\rm bit})J=JZ,\qquad
  (Z_{\rm bit})_{C,B}={\bf1}_{B\subseteq C}
    \sqrt{\frac{(h)_j}{(p-h+j)_j}},\qquad j=|C|-|B|.
$$
Here $(a)_j$ is falling and the ratio is used only for nested
sets. Indeed exposing $j$ additional edges leaves $(h-j)!$
extensions of each refined matching.

The tempting idea is to orthogonalize this much simpler Boolean
matrix by degree and undo the completion. Already at $p=k=2$
the compressed block $A=J^\dagger(I\otimes U_{\rm bit})J$
has $\|A^\dagger U-U^\dagger A\|=1/2$ numerically for the true
matching unitary $U$. Even its polar misses by about $0.361$.
The obstruction is erasing the hidden permutation.

There is a stronger witness at $p=k$. On complete matchings
consider the uniform vector and the alternating vector. Both
give the same initial mask. The ideal uniform output has exactly
uniform **hole count** on $0,\ldots,k$, by the
[harmonic extension](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
with every $z_h=1$. The ideal alternating output has at most
one hole. Indeed an alternating marked source representation
vanishes on any orbit stabilized by a pair of missing sources. The two remaining
weights are each $1/2$ by the same harmonic formula, since
$z_0=z_1=1$ and all higher subset averages vanish.
Any gate preserving $g$ and acting on other registers controlled
by $g$ gives the **same** mask weight distribution on both inputs
before erasing the completion. The ideal distributions have total
variation distance $1-2/(k+1)$, so a clean implementation in
these coordinates needs vector error at least half that distance
on one input. The argument allows arbitrary collective mask
operations and work. It assumes the desired output before final
decoding is the completed ideal state.

## 2. An exact square on the matching register

Write $N$ for physical hole count and let $H=H(t)$ and $B=B(t)$
be the [physical filter operators](merge-flow.md#5-a-physical-filter),
$0\le t\le1/\sqrt p$. Let $C_s$ be the sum of all marked source
transpositions. Set
$$
                      G=H-t^2 C_s+kt^2 I .
$$
The subtracted operator commutes with both $H$ and $B$ by marked
equivariance. The conjugations in the signed filter are unchanged.
Put
$$
 T|x\rangle=\sum_{i\text{ missing}} |x,i\rangle,\qquad
 S|y\rangle=\sum_{i\text{ occupied}} |y-e_i,i\rangle ,
$$
where $e_i$ is the unique edge from source $i$. Then
$$
   G=(T\rho+tS)^\dagger(T\rho+tS),\qquad
                       \rho=\sqrt{1-(N-1)t^2}.                 \tag{1}
$$
Indeed $T^\dagger T=N$ and $S^\dagger T$ adds an edge.
Also $S^\dagger S=k-N+M$, where $M$ moves a used target to an
unused one, summed over all possibilities. In $H-t^2C_s$ the
occupied-source swaps cancel, and the source pairs with two
holes subtract $t^2\binom N2$ on the diagonal. This gives (1).

Fix marked types $\sigma$ on sources and $\tau$ on targets.
For now take $w=\tau_1\le(1-\delta)p$. In the physical $h$-hole
space resolve the internal edge permutation into type $\lambda$.
Then $\tau/\lambda$ and $\sigma/\lambda$ are horizontal strips
of size $h$. The sum of all target swaps is the sum of the
internal swaps, $\binom h2 I$ and $M$. Thus $M$ has value
$c_\tau-c_\lambda-\binom h2$, where $c$ denotes content sum.
Since the added columns are distinct, their total content is
at most $h w-h(h+1)/2$. It follows that $M\le h(w-h)$.

For a unit vector let $x=\|T\rho\psi\|^2$,
$y=\|tS\psi\|^2$ and $z=\langle N\rangle$. Using (1),
$$
 x\le z,\qquad y\le1+z,\qquad x-y\ge\delta z-1,\qquad
       \langle G\rangle\ge(\sqrt x-\sqrt y)^2.
$$
For example if $z\ge2/\delta$, the last quantity is at least
$\delta^2 z/20$ by dividing $(x-y)^2$ by $(\sqrt x+\sqrt y)^2$.
For all $z$ this implies the operator bounds
$$
             N\le20\delta^{-2}(G+I),\qquad G\le4N+2I.          \tag{2}
$$

## 3. Two tridiagonal matrices give two exponential tails

Write $U=U(t)$ for the exact degree unitary, and
$D=U N U^\dagger$ for spectral holes. On the $h$ spectral
holes associated to internal type $\lambda$, $G$ has value
$$
          h+t^2\left(\binom h2+c_\lambda-c_\sigma+h\right).
$$
It is at least $\delta h$ by the previous content bound and
$\sigma_1\le\lambda_1+h\le w+h$. It is at most $4h$ by the
trivial content lower bound $-k$ per added box. Thus
$$
                  \delta D\le G\le4D,\qquad [G,D]=0.
$$
These spectral identities use the signed-flow continuation for
real $t$. If the source is narrow instead, exchange the two
sides in the proof, subtracting the target sum instead. Both
shifted operators differ by a scalar on each joint type and
give identical conjugations, including after any physical
hole truncation.

In physical holes $G$ is tridiagonal by its entries. Conversely
$N$ is tridiagonal in spectral holes. In fact for $t>0$, if
$x$ has $h>0$ holes then
$$
       N Z|x\rangle=h Z|x\rangle-
          \frac{t}{\sqrt{1-(h-1)t^2}}
                   \sum_{y\text{ adds one edge to }x} Z|y\rangle.
$$
Each extra edge of an extension contributes once. Thus $N$
raises the incidence filtration by at most one, and by symmetry
its degree matrix is tridiagonal. At $t=0$ this is immediate.

Let $P_a=[N\le a]$, $Q_a=[D\le a]$. For positive integral $l$,
$$
 \begin{aligned}
  \|(1-P_L)Q_a\|&\le
    \left(\frac{100(a+l+1)}{\delta^2(L+1)}\right)^l,\\
  \|(1-Q_L)P_a\|&\le
    \left(\frac{6(a+l+1)}{\delta(L+1)}\right)^l.                \tag{3}
 \end{aligned}
$$
For the first estimate use $N^l Q_a$. Each application raises
the spectral hole cutoff by at most one, so both input and output
are in $Q_{a+l}$. The compression of $N$ there has norm at most
$100(a+l+1)/\delta^2$ by (2). On the physical tail $N^l$ is
at least $(L+1)^l$. For the second use $G^lP_a$, the physical
bandwidth and $G\ge\delta D$ with commuting factors. This
argument uses no positivity assumption about matrix entries.

## 4. Simulate on few holes without measuring any representation

The signed [gap filter](merge-flow.md#5-a-physical-filter)
needs only gaps of magnitude at least $\delta$ on the
promised sector. Indeed every contributing pair of distinct
spectral ranks has nested lower diagrams. Each lower addition
has content $c\le w-1$, so the eigenvalue drop
$1+t^2(h-c)$ is at least $\delta$. No condition on gaps outside
the promised types is necessary.

Use the normalized time $s=\sqrt k t$. Split it into dyadic
intervals of $\max(1-s^2,\delta)$, stopping at $s=\sqrt{k/p}$.
On each interval choose a lower bound $\gamma\ge\delta/2$
for this maximum, within a factor two of its values. Each
interval has $s$-length $O(\gamma)$. Both the spectral gap
and the coercivity estimates above hold with $\gamma$ replacing
$\delta$ because $1-wt^2\ge\max(1-s^2,\delta)$.

Apply the [Gaussian representation](merge-flow.md#6-gate-cost-and-precision)
of $1/|x|$ down to $\gamma$. Take the local tolerance
$\xi=(\epsilon\delta/(k+2))^{C}$ for a sufficiently large
absolute constant and choose $l=\lceil\log_2(1/\xi)\rceil$.
Conjugation times have magnitude $O(l/\gamma)$, with absolute
integral weight $O(\sqrt l/\gamma)$. The argument from the full
flow applies on the promised subspace since the number of
distinct total energies is polynomial in $k$.

Choose $L=\min(k,\lceil500(b+2l+1)/\gamma^2\rceil+1)$.
We claim the whole inner evolution can be truncated to $P_L$.
Assume $L<k$ since otherwise nothing is truncated.
By the first line of (3), $Q_{b+l}$ has norm tail at most
$\xi$ past $(L-1)/2$ physical holes. The first conjugation
on $Q_b$ stays in $Q_b$. We show that even after applying
$B$ its spectral tail past $b+l$ is polynomially small.

Indeed $B=[f(N),G]$ where $f(h)=-t^{-1}\sum_{j<h}(1-jt^2)^{-1}$
with $j$ starting at zero. For the proof alone truncate this
geometric series at powers below $l$, giving a polynomial
$f_l$ of degree at most $l$ in $h$ by power summation.
There is no numerical division by $t$ in the circuit. Even as
$t$ goes to zero the remainder has bound
$$
 |f(h)-f_l(h)|\le \sum_{j<h}\sqrt j\,
          \frac{(jt^2)^{l-1/2}}{1-jt^2}
 \le \begin{cases} O(k^{3/2}\xi), & h\le k/2,\\
                    O(k^{5/2}), & h\le k .
      \end{cases}
$$
Thus $\|(f-f_l)(N)Q_b\|$ is polynomial in $k$ times $\xi$.
The same estimate holds for the commutator error up to a
polynomial factor since $G$ preserves $Q_b$. By spectral
tridiagonality $[f_l(N),G]Q_b$ lies in $Q_{b+l}$, proving
the claim. It extends by continuity to zero. The second
full conjugation preserves this spectral tail bound. Applying
(3) again bounds the physical tail past $L-1$ by
$\operatorname{poly}(k)\xi$ throughout the second evolution.

Replace $G,B$ by $P_L G P_L,P_L B P_L$, extended by zero.
For $L=k$ the replacement is exact. Otherwise at each stage
$G-P_L G P_L$ and $B-P_L B P_L$ annihilate the lower physical
band through $L-1$. The previous tail bounds and Duhamel's
inequality give $\operatorname{poly}(k,l,1/\delta)\xi$ error
per conjugation on $Q_b$, since the untruncated operators have
polynomial norm even at $p=k$. These estimates apply to each
ideal intermediate state, then telescope by the triangle
inequality. Use a Hermitian generator after multiplying the
skew block by $i$, for example with paired conjugate terms.
The compressed generator need only approximate the full one
on $Q_b(t)$ at each $t$. In fact the ideal evolving column
starts at most $b$ holes and belongs to that instantaneous
space by the definition of $D$. Duhamel on this path proves
the final clean error bound after allocating tolerances.
There is no gap assumption on the spectrum of $P_L G P_L$.

For cost, $G$ on this band has diagonal $h(1-ht^2)+kt^2$,
at most $kL$ target moves in either direction at weight $t^2$,
and additions at weight at most $1/\sqrt k$ with at most $L^2$
forward and $k$ reverse proposals. The geometric mean of
proposal counts gives block scale $O(L+1)$ in total. For $B$
use the actual $h^2$ forward choices and the $k-h+1$ reverse
choices at each addition. The output hole count recovers $h$,
so a common normalization requires only the maximum
$$
     \max_{1\le h\le L}
       \frac{h\sqrt{k-h+1}}{\sqrt{1-(h-1)t^2}}\le L\sqrt k .
$$
Proposal generation uses uniform ordinals and scans of the
partial matching, with invalid moves rejected on both sides.
Each block takes $\widetilde O(k)$ gates. Inner conjugations
use $\widetilde O(L/\gamma)$ such blocks by Hamiltonian
simulation. In normalized time the outer generator contains
$B/\sqrt k$. Its scale including the filter is
$\widetilde O(L/\gamma)$. Over this interval of length
$O(\gamma)$ it uses $\widetilde O(L)$ filtered queries.
Its time-ordered series, precision and quadrature use the
[same bounds as the untruncated flow](merge-flow.md#6-gate-cost-and-precision)
with the indicated scales. Derivatives of the compressed
entries are polynomially bounded for the whole interval since
$1-(h-1)t^2\ge1/k$. Summing $\widetilde O(kL^2/\gamma)$ over
the dyadic intervals proves the proposed cost.

## 5. Limits and checks

When both marked diagrams are close to a row at $p=k$,
the square estimate can lose essentially all coercivity.
The alternating/uniform example in §1 gives the extreme
difference in spreading for complete matchings.
When the input already has order $k$ holes the truncation
also gives no asymptotic saving. The separate
[local expansion](merge-local-flow.md) addresses all ranks
with a larger ordinary spectator.

The [reference matrices](../../../experiments/merge_completion.py)
and [tests](../../../tests/test_merge_completion.py) compare the
completion identity, its failed polar, the square (1), the two
bandwidths, the polynomial commutator approximation and
invariance of the conjugations under the central shift. These are small matrix checks. The asymptotic cutoff
and gate count are analytical.
