# A prime cyclic clock from two inequivalent actions

There is a one-sided alternative to the [binary clock](binary-clock.md).
It uses one ordinary Young action $L$ with any multiplicities. A second
action $T$ agrees with $L$ on the parity stabilizer and **has no nonzero fixed
vector**. At prime size, one disjoint commutator then forces a complete
set of relative point labels on every orbit reached from an $L$-fixed
seed. No right Young action, separation test or specified matrix
elements are needed. A clock squaring a single edge ratio makes the
readout logarithmic in the number of calls to a single fixed involution.

This is a conditional reduction. Section 4 gives a minimal model and
identifies the missing circuit. The two actions there are inequivalent,
so a change of basis on a single representation cannot supply the
second action.

## 1. A circuit target

Choose an odd prime $p\ge\max(5,n+1)$ of order $O(n)$, for example by
sieving and Bertrand's postulate. Put $b=\lceil\log_2 p\rceil$,
$E=\{2,4,\ldots,p-1\}$, $k=|E|$, $K=S_E\times S_{E^c}$.
Write $s_{ij}=(i\,j)$ and $s=s_{12}$. On the same finite-dimensional
space take two unitary representations $L,T$ of $S_p$ with

* $L$ in ordinary Young coordinates with an accessible first tableau,
  and an efficiently preparable unit $L$-invariant vector $\psi$,
* $T$ with no nonzero $S_p$-invariant vector,
* $T|_K=L|_K$ and $[T(s),L(s_{34})]=0$.

Set $B=T(s)L(s)$. For fast readout suppose also that a unitary $C$
commutes with $L$ and
$$
                  C B C^\dagger = B^2 .                         \tag{1}
$$
The clock may simply be a phase on a multiplicity label. The exact
result imposes no order condition on $C$ or $B$.

For the **single** fixed permutation
$$
                  P=(12)(34)\cdots(p-2,p-1)
$$
the full two-index Young transform of $S_n$ takes **$16b$
unconditional calls to $T(P)$** including adjoints, $O(b)$ clocks
or inverse clocks and $\widetilde O(p)$ other bounded-arity gates,
assuming the seed and register conversions also have quasilinear
cost. The only controlled group actions used are disjoint adjacent
layers of $L$. Clean implementation error $O(\epsilon/b)$ with a
sufficiently small constant per charged call suffices. Section 5
treats inexact algebraic identities separately.

## 2. Flatness from one disjoint pair

For a $k$-set $A=aE$ put
$$
                   W_A=T(a)L(a)^\dagger .
$$
Agreement on $K$ makes this well defined and $W_E=I$. For $u\ne v$
let $B_{uv}=L(g) B L(g)^\dagger$ where $g(2)=u,\ g(1)=v$.
This is well defined too. In fact $B$ commutes with $L$ of all
permutations of $3,\ldots,p$. Within each parity use agreement on $K$
and disjointness in both actions. The single cross transposition
$(34)$ joins the two parities. Also $B_{vu}=B_{uv}^\dagger$ by
conjugation with $L(s)$.

For $u\in A,\ v\notin A$, take $gE=A$ in this definition. Then
$$
             W_A^\dagger W_{A-u+v}=B_{uv}.                     \tag{2}
$$
Indeed the two representatives are $g$ and $gs$. For any three
distinct points $u,v,w$ telescope (2) from $A$ to $A-u+w$.
Starting with $u$ present and $v,w$ absent gives the first product
below. Starting with $u,v$ present and $w$ absent gives the second,
by moving $v$ first.
$$
                 B_{uw}=B_{uv}B_{vw}=B_{vw}B_{uv}.             \tag{3}
$$
Both choices exist since $2\le k\le p-2$. Thus $X_i=B_{ip}$ for
$i<p$ commute, $X_p=I$, and $B_{uv}=X_u X_v^\dagger$. This also
gives commutation on disjoint edges.

A simultaneous eigenspace is labeled by $p$ unit complex numbers
$z_i$ modulo common multiplication, with $B_{uv}$ eigenvalue
$z_u/z_v$. The action $L(a)$ permutes these labels by
$(az)_i=z_{a^{-1}i}$. With $q(z)=\prod_{i\in E}z_i$, telescoping
(2) from $E$ to $aE$ gives the action of $T(a)$ on a vector $v_z$
in that eigenspace,
$$
                 T(a)v_z=\frac{q(az)}{q(z)} L(a)v_z .         \tag{4}
$$
Here $az$ is the literal permutation of the chosen representative.
Indeed $T(a)=W_{aE}L(a)$ and the eigenvalue of $W_{aE}$ at $az$ is
$\prod_{i\in E}(az)_i/\prod_{i\in aE}(az)_i$. The quotient in
(4) is independent of the starting representative.

## 3. Primality forces a complete alphabet

Let $v_z=P_{[z]}\psi$ for the joint spectral projector and consider
any orbit of nonzero such vectors. They are orthogonal for different
labels and $L(a)v_z=v_{az}$ with no phase. If no nonidentity common
rotation preserves the multiset of entries of $z$, all permutations
of this representative give **unique** representatives of their
respective classes. Repeated entries are harmless here. On this orbit
the vector
$$
                 \sum_{[y]\text{ in orbit}} q(y) v_y
$$
is nonzero and $T$-invariant by (4), contradicting the hypothesis.

Consequently a nonidentity rotation preserves the multiset. Its
order is finite because it permutes a finite set of nonzero numbers.
All its cycles on the circle have the same length, so its order
divides the total count $p$, including multiplicities. Primality forces
one cycle of length $p$ and no repetitions. After division by $z_p$
the entries are exactly all $p$-th roots of unity. All such label
classes are in a single orbit.

Write $\omega=e^{2\pi i/p}$ and $z_i/z_p=\omega^{x_i}$. The words
$x$ are bijections $[p]\to\mathbb Z_p$ with $x_p=0$. There are
$(p-1)!$ and the group fixing $p$ acts freely and transitively.
Label them by permutations $g\in S_{p-1}$ so that $x_i=g^{-1}(i)$
for $i<p$. Normalize the corresponding vectors to $v_g$. Then
$$
 \psi=\frac1{\sqrt{(p-1)!}}\sum_g v_g,\qquad
                 L(a)v_g=v_{ag}\quad(a\in S_{p-1}).
                                                               \tag{5}
$$
This argument works even with many copies of the trivial $L$-type.
Only the orbit of the prepared vector matters.

## 4. Minimal model and readout

**Explicit realization.** Use the $(p-1)!$ rooted words themselves
as an orthonormal basis. For $a\in S_p$, permute the word and subtract
$(ax)_p$ from every entry to root it again. This defines $L(a)$.
For $T(a)$ apply the same permutation of words with amplitude
$$
      \omega^{\,\sum_{i\in E}(ax)_i-\sum_{i\in E} x_i}.
                                                               \tag{6}
$$
The exponent is unchanged by a common shift. It telescopes under
composition before rerooting, proving the representation law.
The two actions agree on $K$, and $B$ is diagonal with value
$\omega^{x_2-x_1}$, giving the disjoint commutator. Take $C$ to
multiply each word by $2^{-1}\bmod p$ as a permutation of basis
states. It commutes with $L$ and satisfies (1).

The stabilizer of a class acts on its representative by all translations
$x\mapsto x+c$. It is cyclic of order $p$, acting by the trivial
character for $L$ and by $\omega^{kc}$ for $T$. Thus these actions
are induced from the trivial and a primitive character of that same
cyclic subgroup. In particular $T$ has no fixed vector, since an
invariant coefficient at each word must vanish. This model attains
the dimension lower bound from (5). The same reasoning identifies
the two actions on the span in (5) for every solution.

In a Young decomposition of $L$, choose multiplicity bases
diagonalizing $C$. Its order in this model divides $p-1$, so its
eigenvalue exponent can be included in $O(\log p)$ bits with the
copy label. There is only one trivial seed. The missing operation
is the fixed involution (6) at $a=P$ **in those Young coordinates**.
Working directly in the rooted word basis makes both actions cheap
but leaves the required Young carrier inaccessible.

**Reading the phases.** Use only the path on $1,\ldots,p-1$.
By (2), the fixed gate
$$
           Q=T(P)L(P)^\dagger
                  =\prod_{i=1,3,\dots,p-2} B_{i+1,i}            \tag{7}
$$
has exponent $\sum_{i<p}(-1)^i x_i$ on $v_g$. Select an arbitrary
subset of the $p-2$ path edges. Let $M_o,M_e$ be the products of
the selected swaps with odd and even starting points, respectively.
Put $Q_M=L(M) Q L(M)^\dagger$. Interchanging the endpoints changes
the exponent by $2(x_i-x_{i+1})$ at an odd edge and by the negative
of that quantity at an even edge. Thus $Q_{M_o}Q_{M_e}^\dagger$
has exponent
$$
                  2\sum_{i\text{ selected}}(x_i-x_{i+1}).
$$
This requires two fixed calls regardless of the selection. All the
$L$ layers, including $L(P)$, use the adjacent Young two-term rule.

Prepare independent uniform $t_i\in\{0,\ldots,p-1\}$ on the path edges.
For $0\le r<b$ select the edges whose $t_i$ have bit $r$ set.
Conjugate the preceding two-call product by $C^r$ to raise its
eigenvalue to $2^r$ by (1) and covariance. Neighboring clock powers
cancel, leaving $2b$ fixed calls and $O(b)$ clocks. On $v_g$ this
prepares for each edge $i$ the Fourier state
$$
                  p^{-1/2}\sum_{t=0}^{p-1}\omega^{td_i}|t\rangle,
               \qquad d_i=2(x_i-x_{i+1})\bmod p.               \tag{8}
$$

For completeness, subtracting one modulo $p$ on (8) has eigenvalue
$\omega^{d_i}$. Binary phase estimation with $b+5$ bits and
rounding to the nearest multiple of $1/p$ succeeds with probability
above $1/2$ by a constant. In fact the probability of each bin at
circular bin distance $d>0$ from the true phase is at most
$1/(4d^2)$ by the geometric sum and the chord bound on sine.
A wrong rounding requires distance at least $16$. All controlled
powers are modular subtractions by public constants. Repeat
$O(\log(p/\epsilon))$ times coherently, copy the majority value
and reverse the estimators. The vector error is at most twice the
square root of the failure probability. With this value remove
the phase in (8) and reverse the uniform preparation. The uniform
preparation itself uses a binary prefix tree with branch weights
given by counts of remaining completions, computed from the current
prefix and $p$. The work per edge is polylogarithmic. Distinct
$g$ retain their orthogonal $v_g$ throughout, so the precision
bound extends to arbitrary superpositions. Synthesis errors of
the elementary gates add by the unitary hybrid bound.

Divide by two modulo $p$ and use prefix sums to obtain $x_i-x_1$
for $i<p$. The missing constant is their sum modulo $p$, since
$\sum_{i<p}x_i=0$ and $p-1=-1\bmod p$. Invert the list to obtain
$g$ by reversible sorting. Use
this read on $\psi$, replace the input $h\in S_n$ by $g^{-1}\bar h$
where the bar fixes the padding through $p-1$, and reverse the read.
This gives
$$
               |h\rangle\longmapsto
           \frac1{\sqrt{(p-1)!}}\sum_g v_g|g^{-1}\bar h\rangle .
$$
By (5) this intertwines the left input action with $L$ on the
first register. Restrict the first tableau to its first $n$ labels
and use the [four-use cleanup](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
The $2b$ fixed calls per read, two reads per intertwiner and
four intertwiners give the stated $16b$ total. All other fields
are allowed to be arbitrary coherent multiplicities. Each inverse
is used on its ideal image.

## 5. A sufficient operator-norm stability condition

Here is a stronger set of tests allowing defects. Keep $L,T$ exact
representations with their fixed-vector hypotheses and keep $C$
unitary commuting with $L$. Bound by $\delta$ each of

* the disagreements of $L,T$ on the distance-two generators of $K$,
* the disjoint commutator in §1 and the defect in (1),
* $\|B^p-I\|$.

The last test is additional. It holds exactly in the minimal model.
For sufficiently small $p^8\delta$ the same circuit has additional
clean error $O(bp^8\delta)$. The exponent here is deliberately loose.
In particular choosing $\delta$ a sufficiently small multiple of
$\epsilon/(bp^8)$ suffices.

To verify this, write $\eta=O(p^2\delta)$. Stabilizer words have
length $O(p^2)$, so $W_A$ is independent of representative up to
$O(\eta)$. Within either parity on $3,\ldots,p$ use distance-two
generators. Together with $(34)$ their graph contains a spanning
path, so the same length bound gives commutation of $B$ with every
permutation fixing $1,2$ to $O(\eta)$. Fix representatives for each
$B_{uv}$ by conjugation, using identity at $(2,1)$. These edges
are covariant under $L$ to $O(\eta)$ and (2), (3) hold to $O(\eta)$.
Hence $X_i=B_{ip}$ commute pairwise to $O(\eta)$,
$B_{uv}=X_uX_v^\dagger+O(\eta)$ and $\|X_i^p-I\|\le\delta$.

Let $V$ be the zero-sum subspace of $\mathbb F_p^p$. For
$v=\sum_{i<p}a_i(e_i-e_p)$ take
$A(v)=\prod_{i<p}X_i^{a_i}$ in fixed order with exponents in
$[0,p-1]$. These unitaries multiply to defect $O(p^4\eta)$.
Reordering $O(p^2)$ letters costs $O(p^4)$ interchanges, and
reducing powers uses at most $O(p^2)$ applications of the order
test. Covariance under $L(a)$ holds to the same precision. Replace
each conjugated letter by $X_{a(i)}X_{a(p)}^\dagger$ and reorder
and reduce as before, counting inverse letters as single letters.
Thus $(v,a)\mapsto A(v)L(a)$ is an approximate representation of
$V\rtimes S_p$ with multiplication defect $O(p^6\delta)$.

The [finite-group rounding argument](binary-clock.md#5-stability-in-operator-norm)
gives an exact representation $\widehat A(v)L(a)$ within
$O(p^6\delta)$ uniformly, restoring $L$ exactly. In particular
$\widehat B_{uv}=\widehat A(e_u-e_v)$ approximates $B_{uv}$
to that precision. Set
$$
          \widehat T(a)=\widehat A(1_E-a1_E)L(a).
$$
The vector argument is a cocycle, so this is a representation.
Telescoping (2) through at most $p$ exchanges shows that
$\|\widehat T(a)-T(a)\|=O(p^7\delta)$ uniformly. Averaging over
$a$ gives orthogonal projections onto invariant subspaces at
distance less than one. Since the original projection is zero,
the corrected one is zero too. The exact proof in §§2–3 applies
to $L,\widehat T$ without a corrected clock.

Finally $\|C^r B_{uv} C^{-r}-B_{uv}^{2^r}\|\le(2^r-1)\delta$
by iteration. Replacing the powered edge by
$\widehat B_{uv}^{2^r}$ costs $O(p^7\delta)$ since $2^r\le p$.
A matching has at most $p$ factors, and the approximate telescoping
in (7) itself costs $O(p\eta)$. The controlled conjugation is a
direct sum over selections, so the worst block incurs
$O(p^8\delta)$ error. Summing over the calls proves the bound.
No correction from the rounding proof has to be implemented.

## 6. Why matching the common irreducibles is insufficient

In the minimal model the multiplicity difference between $L$ and
$T$ at $\lambda$ equals the character $\chi^\lambda(c)$ of a
$p$-cycle $c$. Indeed average over the cyclic stabilizer with the
two character weights. The identity terms cancel, the remaining
powers are all conjugate, and the sum of the nontrivial character
over the nonidentity elements is $-1$. This difference vanishes
outside the hooks. On the hook with $r$ boxes below the first row
it is $(-1)^r$, by the [exterior realization](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle)
and
$$
             \prod_{j=1}^{p-1}(1+t\omega^j)
                  =\frac{1+t^p}{1+t}.
$$
The $p$ hooks already exhaust the column orthogonality sum
$\sum_\lambda|\chi^\lambda(c)|^2=p$.

Nevertheless $T(P)-L(P)$ has nearly full rank in the required
common coordinates. More precisely its singular values are
$|1-\omega^r|$ with relative multiplicities
$$
       m_0=\frac{1+(p-1)\alpha}{p},\qquad
       m_r=\frac{1-\alpha}{p}\ (r\ne0),\qquad
       \alpha=\frac{(-1)^k}{\binom{p-1}k}.
$$
To see this, right multiply the difference by $L(P)^\dagger$.
The exponent of $Q$ is $2\sum_{i\in E}x_i$ since all $p-1$ nonzero
residues sum to zero. The entries at $E$ are a uniform $k$-subset
of those residues. Each nontrivial Fourier coefficient of this
sum distribution equals $\alpha$ by taking the coefficient of
$t^k$ in the preceding product, since any nonzero multiplier
permutes the nonzero residues. Fourier inversion gives the formula.

An additive correction to $L(P)$ approximating $T(P)$ with
operator error below one must have rank at least
$(2/3-O(1/p))(p-1)!$. Otherwise its kernel intersects the singular
subspace for $|1-\omega^r|\ge1$. In particular the common nonhook
summands cannot just be identified and left alone with a correction
supported on the hooks. The total hook dimension is at most
$\sum_r\binom{p-1}r^2\le 4^{p-1}$ in either induced module.
This obstruction applies to additive low-rank corrections only.

## 7. What the multiplicity clock saves

Consider a restricted synthesis model on the minimal space. Start
the carrier in $\psi$, allow controlled $L(a)$ for any $a\in S_p$
and arbitrary work operations off the carrier, and count calls to
$T(P)$, even controlled. Require the output to intertwine the left
regular input of $S_n$ with $L|_{S_n}$ on the carrier and trivial
action on all work, to error below one. With no clock, $t$ calls
require $2t+1\ge n$. Allowing arbitrary controlled powers of $C$
for free still requires $2^t+t\ge n$.

Indeed use the spanning vectors
$$
           f_w=\sum_x \omega^{\sum_i w_i x_i}|x\rangle,\qquad
           w\in\mathbb F_p^p,\quad \sum_iw_i=0.
$$
The initial seed is proportional to $f_0$. The zero sum removes
the effect of rerooting, so $L(a)$ simply permutes $w$. A call
to $Q$ adds the word $(-1,1,\ldots,-1,1,0)$, and $T(P)=Q L(P)$.
Each power of $C$ scales $w$ by a power of two. Expanding the
controls linearly, after $t$ calls every term has $w$ a sum of
at most $t$ permuted copies of that word, with optional individual
scalings if clocks are allowed. Without clocks its entries lie
among $-t,\ldots,t$ modulo $p$. With clocks there are at most $t$
positions touched by a zero entry. All other positions take at
most $2^t$ distinct signed sums of the same list of scalars.

If there are fewer than $n$ distinct entries, two of the first
$n$ agree. The corresponding transposition fixes $f_w$, so its
projection onto the $S_n$ sign type vanishes. This holds separately
for every term, including entangled work coefficients. The normalized
alternating input in the regular representation must map to a unit
vector of sign type in an ideal extraction. Orthogonality rules out
error below one. This bound does not allow general operations on the
Young tableau or its multiplicities and gives no lower bound on
unrestricted QFT circuits.

The [finite checks](../../../tests/test_one_sided_clock.py) exercise
the induced actions, local identities, clock readout and the failure
of the separation argument at composite size.
