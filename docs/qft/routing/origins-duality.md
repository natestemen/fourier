# A different starting point via the mixed Schur singlet

There is a physical intermediate basis between permutations and
the two Young indices. Use $n$ ordinary color registers and $n$
dual color registers. Keep only the vectors invariant under
$U^{\otimes n}\otimes\bar U^{\otimes n}$. For $d\ge n$ colors,
this space has exactly $n!$ dimensions.

**Result of this investigation.** For every fixed $\delta>0$,
there is a choice of power-of-two dimension $n\le d=O_\delta(n^{1+\delta})$
for which the *canonical orthonormalization of the permutation
contractions* costs $\widetilde O_\delta(n)$ bounded-arity gates
in both directions. The algorithm uses a spectral gap for Pauli
rotations and recursively orthonormalizes small buckets of colors.
It never needs a Young QFT. A simpler construction at $d=\Theta(n^2)$
is in §4. The proof is a proposed circuit argument, with small
numerical checks in §6.

The remaining task is now precise. Prepare the **singlet with
given up and down paths** in this physical encoding, consuming
the path registers, or implement its inverse. Even a one-way
isometry with the right phases suffices. Merely projecting onto
the singlet space is already cheap. No speedup of the complete
unrestricted QFT follows yet.

## 1. Which earlier algorithms give both indices?

Use clean coherent outputs on arbitrary inputs, including external
references. For the ordinary Schur decomposition write
$$
  (\mathbb C^d)^{\otimes n}
   =\bigoplus_{\lambda:\ell(\lambda)\le d}
      V^d_\lambda\otimes[\lambda],\qquad
  D_\lambda=\dim V^d_\lambda,\quad f_\lambda=\dim[\lambda].
$$
The weight with the first $n$ letters all distinct is regular
under position permutations. The $U(d)$ Gelfand–Tsetlin label
at this weight is a second standard tableau. In conventions
matching the permutation action, the two labels give precisely
the Young transform, up to inversion, basis signs and the
phase on each shape. For example, row and column permutations
of a bosonic permutation matrix give the commuting regular
actions. On both sides the nested unitary shapes on the first
$j$ letters coincide with the corresponding nested symmetric
group types. Indeed, restrict to the positions occupied by
the first $j$ letters. Each appears once, and Schur–Weyl
duality pairs the alphabet shape with the same symmetric-group
shape on those positions. Relabeling the positions conjugates
the corresponding central projectors and preserves their types.
Choosing the Young phases on each side and the positive identity
coefficient fixes the transform. A generic circuit for an
unspecified Schur basis need not supply these conventions.

| Starting circuit | What it buys and what must still be charged |
|---|---|
| [Bacon, Chuang and Harrow](https://arxiv.org/abs/quant-ph/0601001), subgroup-adapted Schur transform | The recursive fundamental Clebsch–Gordan couplings give a genuine alternative to a permutation FFT. At $d=n$, the high-dimensional BCH implementation analyzed in [Burchardt et al., §8](https://arxiv.org/pdf/2509.22640#page=29) gives $\widetilde O(n^5)$ as an upper bound. Compression to the occupied letters has no effect on a permutation. |
| [Krovi](https://arxiv.org/abs/1804.00055) and [the corrected algorithm, §§1.4 and 4](https://arxiv.org/pdf/2509.22640#page=3) | Sort by letter, form the appropriate coset state, apply the symmetric-group QFT, then convert the surviving multiplicity basis. The 2025 analysis charges $\widetilde O(n^4)$ using its QFT subroutine. At distinct letters the subgroup is trivial. The permutation Fourier step is the original problem. With repeats, getting the right multiplicity dimension does not perform the split-basis conversion. |
| [Nguyen, §§2.6 and 3](https://arxiv.org/pdf/2310.01613#page=13) and [Grinko, Burchardt and Ozols](https://arxiv.org/abs/2310.02252), mixed Schur | The up-down path is the useful object. At terminal weight zero it is exactly two standard tableaux when the first $n$ steps are ordinary and the last $n$ dual. The general [sequential cost](https://arxiv.org/pdf/2310.01613#page=19) is bounded by $\widetilde O(nd^4)$ on $n+n$ slots. At rank $n$ this yields $\widetilde O(n^5)$. The invariant restriction below has extra structure. |
| [Cervero-Martín, Mančinska and Theil](https://arxiv.org/abs/2410.15793), unitary mixed Schur sampling | Discarding the permutation multiplicity is allowed for this sampling task. On the singlet, the retained unitary label is trivial and the discarded multiplicity carries the entire answer. |
| [Burkat and Fitzpatrick, Appendix on approximate implementation, p. 53](https://arxiv.org/pdf/2506.09151#page=53), Paldus transform | A fermionic orbital register with two spin states admits a quasilinear approximate transform by computing angles coherently. This is powerful for a two-letter coupling. The two-state spin alphabet is fixed. Its cost does not establish a many-letter coupling bound. |
| [Schmidhuber and Harrow, Theorem 3.1 and §§3.2–3.5](https://arxiv.org/pdf/2612.37677#page=27), bosonic Howe transform | One boson per row and per column gives the regular problem on an $n\times n$ array. The theorem is polynomial in both array dimensions and polylogarithmic in boson number. The useful idea for us is transporting operations through an equivariant isometry. The [existing reset route](collective-reset.md) uses highest vectors. Here the special vector will instead be a singlet. |

Two other differences matter. A unitary action on slots, or a
label measurement by group phase estimation, may leave an
unknown vector in a representation space. That vector must be
erased coherently. Also, a dual letter transforms under $\bar U$.
A negative name in the [signed word representation](../growth/hook-recursion.md)
introduces an alternating character on its repeated positions.
They are different extensions of ordinary letters. The signed
convention is related to the super tensor convention by the
inversion sign among unequal negative letters. It supports all
shapes with $O(\sqrt n)$ letters of each sign, but the full
signed word at a single presentation with this alphabet has
dimension at most $(O(\sqrt n))^n<n!$ for large $n$. The
[existing word reduction](color-quasilinear.md) keeps other
registers. Simply shrinking the alphabet of the distinct-word
Schur problem cannot replace those registers.

## 2. The two physical bases of the singlet

Let $H=(\mathbb C^d)^{\otimes n}$ and let $\rho(\pi)$
permute its tensor positions. Use column labels in the dual
register and row labels in the ordinary register in vectorization.
Define the map $V$ on computational permutations by
$$
  V|\pi\rangle=d^{-n/2}\operatorname{vec}\rho(\pi),\qquad
  G=V^\dagger V,\qquad E=V G^{-1/2}.
$$
The Bell pairs are connected according to $\pi$. For $d\ge n$,
the operators $\rho(\pi)$ are linearly independent by restricting
to distinct letters. They span the commutant by Schur–Weyl
duality. Thus $E$ is an isometry onto the entire singlet.

The other basis is
$$
 {\cal M}|\lambda,P,Q\rangle=
  D_\lambda^{-1/2}\operatorname{vec}
      (I_{V^d_\lambda}\otimes |P\rangle\langle Q|) .             \tag{1}
$$
The operator in parentheses has support in just one summand.
This definition fixes all phases. In the mixed Schur chain
the first $n$ steps build $P$, and the next $n$ remove the
boxes of $Q$ in reverse order if dual slots are processed in
reverse order. Indeed the invariant vector of the unitary
pair is the normalized identity. Restricting the remaining
dual slots selects the corresponding earlier ordinary type on
the path to the trivial representation. Equivalently each
dual removal intertwiner is the adjoint ordinary addition bent
by the canonical tensor pairing, rescaled to an isometry by
a positive dimension ratio. This gives the phase convention
in (1). A different implementation must account for its own
path phases.

Writing $F$ for the target QFT, orthogonality immediately gives
$$
 {\cal M}^\dagger V
    =\bigoplus_\lambda\sqrt{g_\lambda}\,F_\lambda,
 \qquad
 g_\lambda=\frac{n! D_\lambda}{d^n f_\lambda}
           =\prod_{b\in\lambda}(1+\operatorname{cont}(b)/d),
 \qquad {\cal M}^\dagger E=F.                                 \tag{2}
$$
Here the first formula denotes stacked row blocks of $F$.
The product follows either from the two dimension formulas or
by inserting letters into cycles. In the right regular action
$G$ is convolution by $d^{\#\mathrm{cycles}(\pi)-n}$, with
$$
        G=\prod_{i=1}^n (I+J_i/d),\qquad J_i=\sum_{h<i}(h,i).
                                                                    \tag{3}
$$
At each insertion one starts a new cycle or inserts the new
letter after an earlier one. The commuting Jucys–Murphy sums
act by contents. At $d=n$ the raw Gram condition number is
$\binom{2n-1}{n}$, comparing a single row and a single column.
Normalizing each computational column already gives norm one
and leaves this problem intact.

## 3. A quasilinear projector with no path readout

Take $d$ a power of two. In the mixed action the scalar center
cancels, so $SU(d)$ and $U(d)$ have identical fixed spaces.
By [Baer and Haah, Theorem 1.3(1)](https://arxiv.org/pdf/2607.20919#page=3),
the average action of a uniformly chosen nonidentity Pauli
rotation on $\log_2 d$ qubits has operator norm at most $15/16$
off those fixed vectors, in **every** finite-dimensional unitary
representation. In particular it works on the mixed tensor
power. This is the additive operator norm of one moment matrix.
No multiplicative design estimate or dimension factor is needed.

Prepare the Pauli and angle coherently, perform the same rotation
on all ordinary slots and its conjugate on all dual slots, then
undo the preparation. The zero-work block is the moment matrix.
A uniform angular grid of power-of-two size greater than $2n$
integrates every occurring frequency exactly. Include the identity
Pauli for simple bit preparation if desired, reducing the gap by
a factor at most $4/3$. A controlled Pauli rotation uses basis
changes, a parity and a controlled phase on each slot. With
fresh work for $O(\log(1/\eta))$ repetitions the zero block
approximates $\Pi=EE^\dagger$ within $\eta$ in operator norm.
This costs $\widetilde O(n)$ gates including coherent controls
and rotation synthesis at polynomial rank.

A clean approximate reflection is available by conjugating the
zero-work reflection with the repeated circuit. On the invariant
space acceptance is certain in the ideal gate model. Off it,
the norm of the accepted part is at most $\eta$, giving at most
$2\eta$ reflection error. This is useful on arbitrary physical
inputs. The projector by itself has no dependence on the two
individual paths.

## 4. The easy encoding with many colors

Prepare a uniform string $x$ of $n$ independent colors and its
reordering $\pi x$. If the entries are distinct, sort both lists
and recover the entire matching to erase $\pi$. Flag collisions
and leave their retained work outside the success block.
Call the successful part $A$, with no renormalization. This
operation and its inverse use reversible sorts, hence
$\widetilde O(n)$ gates. Distinct colorings have no nonidentity
stabilizer, so
$$
                  V^\dagger A=pI,\qquad
                p=\frac{d(d-1)\cdots(d-n+1)}{d^n}.
$$
It follows that $\Pi A=E pG^{-1/2}$ has polar isometry $E$.
For $d\ge 4n^2$, both $p$ and $1/\|G\|$ are bounded below by
positive constants by (2). Apply [singular vector transformation,
Theorem 26](https://arxiv.org/pdf/1806.01838#page=27) to this
block with the invariant projector realized as above. This
constructs $E$ with only logarithmic overhead. The comparison
can be made against ideal reflections with a hybrid error bound,
or directly using the approximate projected block and stability
of the polar isometry at a constant minimum singular value.

## 5. Smaller ranks by conditioning on coarse colors

Write the current size as $t$ and $d=sr$. Split a color into
a bucket in $[s]$ and an internal color in $[r]$, with both
sizes powers of two. The following construction works with a
coherent size register and a public upper bound on $t$.

For independent uniform bucket labels $a=(a_1,\dots,a_t)$,
let $V_a$ keep $a,\pi a$ on the two sides and assign an
independent rank-$r$ Bell pair to every edge. Then
$V=s^{-t/2}\sum_a V_a$ with orthogonal summands. Define
$G_a=V_a^\dagger V_a$. It is right convolution on the
stabilizer of $a$ by the rank-$r$ Gram kernel. Thus
$$
 G_a=\prod_i(I+Z_i),\quad
 Z_i=\frac1r\sum_{h<i:\ a_h=a_i}(h,i),\qquad
 Y_i=J_i/d,\qquad G=\prod_i(I+Y_i).
$$
The $Z_i$ commute for fixed $a$ since they are the Jucys–Murphy
elements within the separate buckets. The full $G$ is central.
The key estimates are
$$
 \mathbb E Z_i=Y_i,\qquad
 \mathbb E(Z_i-Y_i)^2=
        \frac{i-1}{r^2}\left(\frac1s-\frac1{s^2}\right) I .     \tag{4}
$$
For distinct $h,l<i$ the two equality events with $i$ are
pairwise independent. Every repeated transposition squares
to the identity. This proves (4) without averaging over a
particular representation.

Let good assignments have every bucket of size at most a public
cap $B\le r/2$. On those assignments, implement the local polar
isometries to form the success block
$$
         A=s^{-t/2}\sum_{a\ {\rm good}} V_aG_a^{-1/2}.
$$
The reversible input layout retains $a,\pi a$ and the induced
permutation of positions within each bucket in increasing local
orders. These data reconstruct $\pi$ by sorting. Run the smaller
encoders on these permutations, keeping the two bucket lists
as the high bits of the physical outputs. Undo the sorting of
the internal colors under control of their respective lists.
The lists also determine the lengths and all routing controls,
so the other workspace can be cleared. Bad assignments are
flagged orthogonally. There is no measurement.

By orthogonality and (2),
$$
      E^\dagger A=G^{-1/2}
           \mathbb E[\mathbf1_{\rm good} G_a^{1/2}].            \tag{5}
$$
The expectation is central by relabeling the slots. In particular
(5) has positive eigenvalues and the polar isometry of $\Pi A$
is again $E$. The point of (4) is to lower-bound these eigenvalues
even when the raw Gram is extremely ill-conditioned.

Let $\tau$ be normalized trace on an arbitrary Specht irrep,
$q=\Pr({\rm bad})$ and $p=1-q$. Assume $t/d\le1/2$.
On good assignments $Z_i$ and $Y_i$ have norms at most $1/2$.
Taylor's inequality for trace log gives
$$
 \tau\log(I+Z_i)\ \ge\
 \tau\log(I+Y_i)+\tau((I+Y_i)^{-1}(Z_i-Y_i))
                          -2\tau((Z_i-Y_i)^2).
$$
Along the segment between the two arguments, the inverse has
norm at most two. Differentiating log determinant twice gives
the displayed bound, without requiring the arguments to commute.
The unconditional mean of the linear term is zero and its
absolute value even on bad assignments is at most $4t/r$.
The quadratic loss on the good event is at most its
unconditional mean before division by $p$. Summing and using
(4) therefore yields
$$
 \mathbb E_{\rm good}\tau\log G_a
 \ \ge\ \log g_\lambda-\frac{4qt^2}{pr}
                              -\frac{t(t-1)}{psr^2}.
$$
Jensen's inequality applied to the random eigenvalue of
$\log G_a/2$ now lower-bounds the eigenvalue of (5) by
$$
       p\exp\left(-\frac{2qt^2}{pr}
                         -\frac{t(t-1)}{2psr^2}\right).        \tag{6}
$$
The loss depends on $t^2s/d^2$, whereas the small eigenvalues
of the raw Gram can be exponentially small in $t^2/d$.


## 6. Recursion, precision and a numerical check

Fix a positive integer depth $h$. Set
$$
 s=2^{\lceil(\log_2 n)/h\rceil},\quad
 L=128\lceil\log_2(n+2)\rceil,\quad
 T_i=2^i L s^{h-i},\qquad d_i=r_*s^{h-i},\quad 0\le i\le h ,
$$
where $r_*$ is the next power of two at least
$256\cdot4^h L^2\sqrt{s}$. Handle $n=1$ directly.
Node $i$ has size at most $T_i$ and rank $d_i$. Use $s$ buckets,
$r=d_{i+1}$ and $B=T_{i+1}$ for $i<h$. Each load has mean
at most $B/2$, so the binomial tail and a union bound give
$q\le s\exp(-B/6)$. Also $B/r\le1/2$ and
$t/d_i\le1/(256\sqrt{s})$ throughout. Equation (6) is
bounded below by an absolute constant. Each leaf has
$r_*\ge4 T_h^2$ and can use §4. Empty buckets cost no
nontrivial representation operations.

At a given level the sum of the padded capacities is
$2^i L s^h$. The public schedule uses $s$ child circuits
per node and coherent lengths, with each child's empty padding
returned clean. The root has
$d_0=\widetilde O_h(n^{1+1/(2h)})$ colors. Choose
$1/(2h)<\delta$. Each node's amplification requires logarithmically
many calls to its local preparation and inverse, and each
projection uses the logarithmic-depth repetition in §3. For
fixed $h$ the whole cost is $\widetilde O_h(n)$ gates, where
the tilde permits fixed powers of $\log((n+2)/\epsilon)$.
The degree of this logarithm and the constants can grow with
$h$. This argument gives no quasilinear statement at $d=n$.

At each node use an input projector testing a valid permutation,
blank padding and blank work. The output test checks zero work
including the collision flags and the work of the invariant
projector. Reversible sorting and zero tests cost
$\widetilde O(T_i)$ gates. These are the two subspace tests
for singular vector transformation.

For precision, take the errors of the child isometries much
smaller than the parent error squared divided by the number
of children and calls. Each projected block then changes by
at most the sum of these errors plus the projector error,
using only the forward child guarantee on valid routed data.
At constant minimum singular value, $X(X^\dagger X)^{-1/2}$
is Lipschitz in $X$ with an absolute constant by the integral
for the inverse square root. Apply singular vector transformation
to the actual block with its actual adjoint. Accuracy
$O(\epsilon^2)$ on the final projected block gives $O(\epsilon)$
clean norm error including leakage. In particular an arbitrary
extension of a child on garbage registers causes no loss.
At constant recursion depth the required precision still has
logarithmic bit length.

A small check used literal permutations, each Gram entry
$r^{\#\mathrm{cycles}(\pi^{-1}\sigma)-t}$ multiplied by
$[a=\pi^{-1}\sigma a]$, and ordinary positive matrix square
roots. For this diagnostic keep all assignments, including
singular $G_a$ when present, and evaluate the right side of
(5) as a matrix expression.

| $t$ | $s$ | $r$ | Minimum eigenvalue | Maximum eigenvalue |
|---:|---:|---:|---:|---:|
| 3 | 2 | 2 | 0.866025 | 0.987048 |
| 4 | 2 | 3 | 0.921555 | 0.987793 |
| 4 | 3 | 3 | 0.958478 | 0.987848 |
| 5 | 2 | 4 | 0.943214 | 0.988231 |

The average raw Gram matched the rank-$sr$ Gram within
$3\cdot10^{-15}$ in maximum entry error. These are checks
of the averaging identities, outside the conservative rank
schedule of the proof. No large circuit was synthesized.

## 7. What the reduction leaves open

The quasilinear encoder $E$ carries both permutation actions
to physical slot permutations, because the Gram is central.
The circuit can also reflect about its full image. The open
operation $\mathcal M$ in (1) is much more specific than a
general mixed Schur transform. It is enough to prepare the
invariant matrix unit for two supplied tableaux, **consuming
the labels**. The product $\mathcal M^\dagger E$ then gives
the full QFT, and conversely $E F^\dagger$ gives the
invariant matrix units. A generic mixed Schur circuit at
the rank above is still expensive. The reduction removes the
ill-conditioning of ordinary contractions as a separate obstacle.

One possible next test is coherent construction of just the
diagonal matrix units $P=Q$. Each is a vectorized projector
onto an ordinary Schur copy. An algorithm there must still
address the conversion to off-diagonal pairs and the erasure
of the tableau labels. The Pauli gap projects to the *sum*
of all the matrix units' subspaces and cannot by itself
distinguish these labels.

## 8. The bridge back to the old tower

Here is a way to compare the two algorithms on exactly the same
operation. Use a common color rank $d\ge n$ for sizes $b<n$ and
$n$. Write $\iota$ for padding a permutation by fixed points.
Let $W$ append $n-b$ normalized Bell pairs in the new positions.
Define the ideal padding in the orthonormal encodings by
$U=E_n\iota E_b^\dagger$ on the smaller singlet. We have
$W V_b=V_n\iota$, hence
$$
 E_n^\dagger W E_b
     =G_n^{1/2}\iota G_b^{-1/2}
     =\left(\prod_{i=b+1}^n (I+J_i/d)^{1/2}\right)\iota .       \tag{7}
$$
The first $b$ factors commute with the later ones and restrict
through $\iota$. Here and below $J_i$ acts on the right.

**For one placement, the weights stay close.** In matrix-unit
coordinates both paths acquire the same suffix. Starting at
shape $\mu\vdash b$, ideal padding gives each path $\gamma$
ending at $\lambda$ the amplitude
$\sqrt{b! f_\lambda/(n! f_\mu)}$ by branching and Fourier
orthogonality. Equation (7) multiplies this by
$\prod_{i>b}(1+c_i/d)^{1/2}$, with $c_i$ the new box contents.
The result is exactly $\sqrt{D_\lambda/(d^{n-b}D_\mu)}$.
These are two normalized path measures in square-root form.

Under the ideal growth law, conditional on the shape just
before step $i$, the new content has mean zero and second
moment $i-1$. Indeed $\iota_i^\dagger J_i\iota_i=0$ and
$\iota_i^\dagger J_i^2\iota_i=(i-1)I$ for one-step padding
$\iota_i$. Only the repeated transpositions fix the new
letter. As $(\sqrt{1+x}-1)^2\le x^2$ for $x\ge-1$, the
conditional sum of products of the two square-root weights
is at least $1-(i-1)/(2d^2)$. Iterate this bound, conditioning
from the last step backwards. Outputs from distinct old matrix
units have disjoint path labels, even between the two
constructions. It follows that on the **entire** smaller singlet
$$
         \|W-U\|^2\le\sum_{i=b+1}^n(i-1)/d^2
                  =\frac{n(n-1)-b(b-1)}{2d^2}.                 \tag{8}
$$
The same holds after any fixed relabeling, or a controlled one
if the control is retained. In particular $d\gg n$ suffices
for vanishing error here.

**What changes when the address must disappear?** Take any
left transversal $t$ of $S_b$ in $S_n$. Form the horizontal
concatenation $B$ of the maps $L_t W$ on the smaller singlet,
where $L_t$ permutes the ordinary slots. This is a linear map,
with no unitarity assumed. On the corresponding permutation
coordinates let $R|t,h\rangle=|t\iota(h)\rangle$. Equation (7)
and commutation with left translations give
$$
 E_n^\dagger B(I\otimes E_b)
   =\left(\prod_{i=b+1}^n(I+J_i/d)^{1/2}\right)R .
$$
Thus its polar isometry is exactly the desired coset merge in
the physical encoding. But its condition number is
$$
          \kappa(B)=\prod_{i=b+1}^n
                    \sqrt{\frac{d+i-1}{d-i+1}} .               \tag{9}
$$
The row and column shapes attain both extremes. At $b=n/2$
and $d=\Theta(n^{1+\delta})$, $0<\delta<1$, (8) gives
$O(n^{-\delta})$ norm error for each individual column of
isometries, whereas (9) grows as $\exp(\Theta(n^{1-\delta}))$.
This rules out inferring cheap uniform polar amplification
from proximity on individual cosets. It is no lower bound on
other implementations. For example, at the rank of §6
the two encoders and the permutation bijection $R$ implement
the polar directly for efficiently routed representatives.
They do so **in physical singlet coordinates**. Reading the
Young paths remains the missing conversion.

The [finite checks](../../../tests/test_origins_duality.py)
compare the color matrices, bucket averages and both effects
in (8)–(9).
