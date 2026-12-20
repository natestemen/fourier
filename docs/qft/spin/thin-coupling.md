# Both mixed-spin couplings at small height and their exact range of shapes

Let $n\ge2$ be even. Use the [full basic spin and shifted
conventions](mixed-spin.md#1-the-two-maps) $A_n,V_\sigma$.
For an ordinary diagram $\lambda$ write
$$
 d(\lambda)=\max\{i:\lambda_i\ge i\},\qquad
 s(\lambda)=\min_{a\ge0}(a+\lambda_{a+1}).
$$
These are the sides of its largest square and largest staircase
$\Delta_h=(h,h-1,\ldots,1)$. Indeed $\Delta_h\subseteq\lambda$
exactly when $h\le a+\lambda_{a+1}$ for every $a$.
One has $d\le s\le 2d$, by containment and by taking $a=d$.

**Two circuits.** Given the [rectangular converter](shifted-readout.md)
at its proposed polynomial dependence on height, both one-sided
intertwiners
$$
 \begin{aligned}
 [\lambda]\otimes\overline A_n
       &\longrightarrow\bigoplus_\sigma V_\sigma\otimes W_\sigma
                 &&(s(\lambda)\le p),\\
 A_n\otimes V_\sigma
       &\longrightarrow\bigoplus_\lambda [\lambda]\otimes Y_\lambda
                 &&(\ell(\sigma)\le p)
 \end{aligned}                                                    \tag{1}
$$
cost $n\,\operatorname{poly}(p,\log((n+2)/\epsilon))$ gates,
including the respective clean adjoints on the images. The input
shapes may be coherent. The promises concern arbitrary vectors,
with no specified tableau, invariant subspace or copy orientation.
The multiplicity fields are opaque. In the first arrow the full
redundant spin need not be independent of the spectators.
In particular both directions of mixed coupling are quasilinear
for polylogarithmic $p$.

**Exact support.** Say $\lambda$ and $\sigma$ are incident when
$[\lambda]$ occurs in $A_n\otimes V_\sigma$. Equivalently
$[\lambda]\otimes\overline A_n$ and $V_\sigma$ share a projective
constituent by tensor reciprocity. For each $\lambda$ the set of
incident shifted lengths has **no gaps**,
$$
 \boxed{\{\ell(\sigma):\sigma\text{ incident to }\lambda\}
                 =\{d(\lambda),\ldots,s(\lambda)\}.}            \tag{2}
$$
This is an existence statement for each length, with no claim that
every strict shape of that length is incident. Section 5 gives the
resulting exact support after any number of successive spin pairs.
The support proof is independent of the gate bound.

## 1. Signed letters and one spin

For a signed alphabet with $a$ positive and $b$ negative symbols,
let $M_{a,b}$ be the length-$n$ word representation. An adjacent
generator swaps the letters and pays a minus sign just for
two equal negative letters. All histograms are included.
It contains precisely the ordinary types satisfying
$\lambda_{a+1}\le b$. Indeed each histogram induces the product
of its letter characters. By Pieri one gets $a$ horizontal
and then $b$ vertical strips. Conversely fill the first $a$ rows
as horizontal strips and the lower portions of the first $b$
columns as vertical strips, allowing empty strips.

Two useful equivalences follow directly from the Clifford signs.
In the [permuting lift](mixed-spin.md#1-the-two-maps) $S_i$, conjugation
permutes the spin axes by the adjacent transposition $s_i$.
For a word $y$ let $L(y)$ be its negative positions and $f(y)$
the inversion count of the subword of negative letters, in a fixed
order. Set
$$
                   G(y)=(-1)^{f(y)}\gamma_{L(y)}
$$
in increasing position order. Then
$$
 |y,z\rangle\ \longmapsto\ |y\rangle G(y)z
 \quad\text{intertwines}\quad
 M_{a,b}\otimes A_n \simeq M_{a+b,0}\otimes A_n.               \tag{3}
$$
If $\eta(y)$ is the equal-negative sign at $i$, then
$S_iG(y)S_i^\dagger=\eta(y)G(s_i y)$. Swapping two negative
positions reverses one pair in the blade. Swapping two distinct
negative letters also changes the inversion parity. The
conjugated formula holds for $\overline A_n$. Inversion parity
and controlled spin products take quasilinear work by reversible
sorting and a fixed scan with the
[partial parity encoding](spin-phase.md#3-endpoint-transport-and-a-shortcut-for-the-whole-volume).

For $h$ ordinary colors, pair each color $u_i$ with the blade
bit $z_i$ in the [Bell encoding](mixed-spin.md#3-a-hook-coupling-without-a-separate-terminal-exchange)
of $A_n\otimes\overline A_n$. The adjacent action on these bits
pays a minus for any neighboring ones. Take $(u,0)$ positive
and $(u,1)$ negative. Multiply by the inversion sign of the
color subword with bit one. The same two-letter comparison gives
$$
 M_{h,0}\otimes A_n\otimes\overline A_n \simeq M_{h,h}.         \tag{4}
$$
Ordinary position permutations in the left-hand color tensor act
together with both spins. The partial action on just the color
tensor and the **first** spin has shifted lengths at most $h$,
and contains every $V_\sigma$ of length at most $h$. This follows
from the [highest frames](higher-carry.md#2-highest-frames-with-a-fixed-spin-gauge)
and [occurrence of every path](shifted-readout.md#1-a-leading-coefficient-with-an-inverse-polynomial-bound).
The permuting and difference lifts are unitarily equivalent by
[the spin convention change](mixed-spin.md#4-a-quasilinear-circuit-for-any-disjoint-matching),
as are the two conjugate conventions.

## 2. The two circuits

Only a polynomial dependence on the alphabet size $k$ is needed
for the signed word transform. Here is the gate argument without
an assumption on fast large interlacing matrices. Use the
[single-strip induction rule and its proof](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
for each new letter. Compute its subset of positions among letters
so far by stable sorting. The old endpoint, the new chain label
and the emitted tableau are the fields of the
[word transform](../growth/hook-recursion.md#1-the-signed-word-transform).
The subset and old tableau are consumed by the local rule.
Every ordinary prefix has at most $k$ distinct row lengths because
the endpoint fits the relevant fat hook. Thus all shape and
admissibility tests, alternating signs and lists of interlacing
nodes use polynomially many operations in $k$ and $\log(n+2)$.
Store equal-row runs with lengths and multiplicities. Each strip
occupies $O(k+1)$ intervals of contents by the horizontal rule
or its transpose.

The active matrix is orthogonal of order $O(k+1)$. Every entry
is a signed square root of a rational from products of $O(k+1)$
integer differences of $O(\log(n+2))$ bits, by the interlacing
residues and reciprocal derivatives. Exact integer products
followed by bisection therefore suffice. To implement such a
matrix, pad to public power-of-two order $K=O(k+1)$ by identity.
On column $j$ prepare a uniform row $i$, rotate a flag with the
signed entry as success amplitude and project the column register
onto uniform by inverse preparation. The clean block is the
matrix divided by $K$. Thin its amplitude to
$\sin(\pi/(4K+2))$ and amplify by $K$ ordinary two-reflection
rounds. Both singular spaces are full on the padded index.
The compact shape controls are unchanged at this point in the
local rule. One can use the same reversals in an inverse transform.
The number of steps on $N$ positions is at most $Nk$. All
arithmetic, angle synthesis, indexed scans, and inverse calls
fit $N\operatorname{poly}(k,\log((N+2)/\epsilon))$ by allocating
inverse-polynomial shares of the error per elementary operation.
This suffices for both $k=p$ and $k=2p$ below.

Choose a rectangle $R=(q^p)$ with $q$ even, $q\ge p$, and
$M=pq$. Its strict partner has $\beta_i=q+p+1-2i$.
Taking $q$ the least even integer at least $n+p$ works for both
arrows. We can always cap the public $p$ at $n$.
We use $B_R:[R]\otimes\overline A_M\to V_\beta$,
a unitary on the entire indicated spaces.

* **Ordinary to shifted.** Pick $a+b=p$ with
  $\lambda_{a+1}\le b$. Invert the signed word transform on the
  chain in §1 with the supplied tableau. This embeds one copy
  of the whole carrier. Keep $\lambda,a,b$ as controls, apply
  (3) in the conjugate convention and transform the unsigned
  word by the $p$-letter positive transform. Its ordinary shape
  has at most $p$ rows. Append a deterministic row-order suffix
  to reach $R$. Append a spin tail of parity $+1$ to
  $\overline A_n$ as in [the prefix padding](mixed-spin.md#3-a-hook-coupling-without-a-separate-terminal-exchange).
  Apply $B_R$ and expose the first $n$ shifted cells and their
  first $n/2$ spin qubits. The shifted generator formula on
  those labels is unchanged by the suffix. All other fields
  are spectators.
* **Shifted to ordinary.** Append shifted cells in row order
  to reach $\beta$ and extend the shifted spin with fixed
  tail qubits. Its first $n$ labels already act on the prefix
  axes alone. Extend the separate $A_n$ spin with a positive
  parity tail. Apply $B_R^\dagger$ to the shifted register.
  There is no copy projection here since its domain is all
  of $V_\beta$. Put $[R]$ into a $p$-letter positive word by
  inverse transformation on its row chain. Use (4) at $M$ and
  transform the $2p$ signed letters. Expose the first $n$
  ordinary tableau cells and their shape. Keep the suffix,
  signed chain and any original shape controls as spectators.

The incoming ordinary or shifted shape may be saved, since it
is invariant. No tableau index is copied into a spectator.
Successive operations intertwine every adjacent generator
of the prefix. Hence the ordinary output acts on the specified
Young tableau alone and by Schur's lemma all its copies use
isometries independent of that tableau. The shifted output uses
the specified redundant convention, including both associates
when required. Each reverse call acts on its own image and
therefore has the same clean vector error there. All steps are
isometric, so a hybrid on the ideal trajectory suffices even
for reference-entangled inputs. The signed operations cost
$M\operatorname{poly}(p,\log((M+2)/\epsilon))$, the same form
as the rectangular hypothesis. Since $M=O(np)$, this proves (1).
For a known small maximum strict part in the second arrow the
weaker padding condition $q\ge\max(p,\sigma_1+p-1)$ suffices.

## 3. The two necessary bounds

By (4), the ordinary decomposition of $A_n\otimes V_\sigma$
with $\ell(\sigma)=h$ is contained in $M_{h,h}$. Consequently
$d(\lambda)\le h$ on all its ordinary labels. Conversely if
$s(\lambda)=a+b$ with $\lambda_{a+1}\le b$, then (3) embeds
$[\lambda]\otimes\overline A_n$ into the $s(\lambda)$-color
tensor with basic spin. Hence every occurring strict label has
length at most $s(\lambda)$. This uses the spin JM-square
classification in [the shifted convention](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
The argument depends only on the representations.

## 4. Every intermediate length occurs

Fix $d(\lambda)\le h\le s(\lambda)$. Work in the left side of
(4) with spins viewed as vectorized operators, inner product
$\operatorname{Tr}(X^\dagger Y)/\dim A_n$. Thus the empty blade
is the identity. Use the first spin for the partial shifted
action with the color tensor. Let $P_h$ project to final shifted
length $h$ for this partial action, and $P$ to shifted prefix
shape $\delta_h=(h,h-1,\ldots,1)$ on the first
$k=h(h+1)/2$ sites. The ambient spin remains the full $n$-axis
spin even if $k$ is odd. Since shifted paths retain their rows
and there are only $h$ colors, $P_hP=P$. The operator $P_h$
commutes with the full ordinary diagonal action, hence with
its ordinary $\lambda$ projector $Q_\lambda$.

### Compression on a positive prefix

On an initial blade supported entirely after $k$, the part of
$P$ retaining that blade is
$$
                       B=\operatorname{Tr}_{A_n}(P)/\dim A_n
$$
on the prefix colors, taking the trace on the partial action's
spin. Every other term **adds** occupied sites in the prefix.
Indeed $P$ is a polynomial in the prefix shifted JM squares.
In the permuting lift, every summand of a JM element is an
odd-length product of prefix generators by the JM recurrence.
Even products cancel all total parity operators up to signs,
leaving Clifford coefficients on the first $k$ axes only.
Distinct blades are orthogonal in the ambient even spin.

$B$ commutes with the prefix color $U(h)$ and with ordinary
site permutations by invariance of the spin trace. It is scalar
on the ordinary $\Delta_h$ isotype by Schur–Weyl duality.
The scalar there is
$$
                   g^{\delta_h}/f^{\Delta_h}=2^{h-k}>0 .       \tag{5}
$$
To see it, take the ordinary highest space of weight $\Delta_h$.
In the color tensor with spin it has dimension
$f^{\Delta_h}\dim A_n$. Within $P$, only the shifted highest
frames themselves can have that weight. Every nonempty lowering
word drops it strictly in dominance. There is one full spin frame
per shifted tableau, giving rank $g^{\delta_h}\dim A_n$.
The ratio is [the staircase hook identity](mixed-spin.md#1-the-two-maps),
valid for the tableau counts in either parity.

### Ordinary projection after the prefix test

Let $\mu$ consist of the top $h$ rows of $\lambda$ and put
$m=|\mu|$. Since $\Delta_h\subseteq\mu$ and the remaining
rows have width at most $h$, we can choose a vector $v$ as
follows in the signed word description of (4).

1. The first $m$ letters are positive. Take an ordinary
   $[\mu]$ copy on them, with the first $k$ cells of some
   tableau forming $\Delta_h$. Such a tableau is obtained by
   a row-order extension. Use any unit vector in that prefix
   subspace of this copy.
2. The remaining letters are negative, one distinct symbol per
   lower column, in contiguous constant blocks of the respective
   column lengths. Their blade support consists of the last
   $n-m$ sites and their colors are fixed.

Then $Q_\lambda v\ne0$. Indeed under the subgroup on the first
$m$ positions and the separate final blocks, the chosen copy
with its fixed suffix carries $[\mu]$ times the sign characters.
Translates to distinct placements of the negative blocks have
disjoint word supports. They realize exactly the induction
of this subgroup module, in which $\lambda$ occurs by the
successive lower-column vertical strips. Compression of
$Q_\lambda$ to the chosen placement is scalar by irreducibility
under this subgroup, and positive since otherwise the entire
induced module would have zero projection.

The sign conversion in (4) is constant on the designated
negative suffix. Thus (5) says the part of $Pv$ of blade degree
$n-m$ is $2^{h-k}v$. The remaining terms have strictly larger
degree. Ordinary diagonal permutations preserve blade degree,
so
$$
    \|Q_\lambda P v\|\ \ge\ 2^{h-k}\|Q_\lambda v\|>0.
$$
Although $P$ need not commute with $Q_\lambda$, we have
$Q_\lambda P=P_h Q_\lambda P$. This proves simultaneous occurrence
of the ordinary type and some shifted type of length $h$,
establishing (2). The compression in (5) can be exponentially
small. It is only used to prove nonvanishing.

## 5. How far can repeated thin couplings get?

In the diagram graph at **fixed $n$**, start at $(n)$ and make
$t\ge1$ successive pairs of transitions, ordinary to shifted
and back. Allow every incident edge in (2), with all intermediate
shifted lengths capped by an integer $p\ge1$. The reachable
ordinary shapes are exactly
$$
       \boxed{\quad d(\lambda)\le\min(p,2^{t-1}).\quad}         \tag{6}
$$
In particular even arbitrarily many such transitions through
polylogarithmic heights miss an entire square of side
$\lfloor\sqrt n\rfloor$ for large $n$.

Necessity follows from $d\le h\le s\le 2d$ at each edge and
$s((n))=1$. For $t=1$ the only one-row strict diagram is $(n)$
and it meets all hooks by (2). For the induction take any target
$\lambda$ satisfying (6), and choose an incident $\sigma$ of
length $h=d(\lambda)$. It occurs in the $h$-color tensor with
basic spin. Apply (3) backwards with
$a=\lfloor h/2\rfloor$, $b=\lceil h/2\rceil$.
Some ordinary constituent $\nu$ of $M_{a,b}$ must then be
incident to this same $\sigma$. It satisfies
$d(\nu)\le\max(a,b)=\lceil h/2\rceil$ and so is reached in
$t-1$ pairs. Appending $\nu,\sigma,\lambda$ proves sufficiency.
This argument uses actual incidence with a common strict
diagram, beyond merely overlapping intervals of lengths.

Consequently the minimum number of pairs needed for full shape
support is $1+\lceil\log_2\lfloor\sqrt n\rfloor\rceil$ if
$p\ge\lfloor\sqrt n\rfloor$, and no finite number suffices
below that cap. A diagram attaining maximum Durfee side is a
square with any remainder added to its first row.

This is a support statement for steps carrying one ordinary
or one shifted label at a time. It says nothing about circuits
that couple several nontrivial carriers jointly or change
the group action. Under the thin cap even sign transposition
and arbitrary copy choices cannot undo the last-step Durfee
bound. Reading a smaller ordinary prefix cannot increase
Durfee size. A physical Fourier output confined to this sector
has squared overlap with any permutation column at most
$(4ep^2/n)^n$ by the [fat-hook dimension bound](../growth/hook-recursion.md).
Equation (6) is not a general QFT gate lower bound.

The [tests](../../../tests/test_thin_coupling.py) check (2) and (6) by
exact character inner products through even size ten. For a
cycle representative with distinct adjacent generators only
diagonal tableau choices can return to the starting tableau.
Taking the two spin traces pairs consecutive factors within
each cycle. The test compares this evaluation with explicit
generators on small shapes. It also checks (3) and both
circuits of (1) with arbitrary complex rectangular copy gauges.
