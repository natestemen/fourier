# A colored permutation model for a square on both axes

Let $R=(q^q)$ have $M=q^2$ ordinary letters. Add $k$ marks per
axis. Fix one pair of ordinary carrier indices of type $R$. The
formula below handles every hit count, including $q=2$ and
arbitrarily many marks. It retains the permutation on the holes
as well as the permutation on the matches.

* Sections 1–2 give a local formula and two commuting signed
  permutation actions when $q\ge k$.
* Sections 3–5 propose a quasilinear change of basis for both
  actions when $q\ge Ck$ for a sufficiently large absolute $C$ using the
  [shared partition simulation](../reductions/shared-partition.md).
  It separates both arms of the square but leaves their internal
  permutations in the group basis.
* Section 6 combines this with a correction of the two marked
  actions to implement the unsigned classical replacement for a
  consistent choice of ordinary copy bases at the same cost.
* The cost is in compressed coordinates. The construction does
  not convert a physical $q^2$-letter square in that cost or
  merge [many independent squares](frame-packets.md).

## 1. One star of transpositions

Store a target name and a bit at each marked source. Write
$(\pi,H)$ for the permutation of names and the set of red bits.
A blue edge is an actual match. A red edge records the old
partner of a source whose edge has been broken. Write $X_i,Z_i$
for bit flip and sign, with $Z_i=+1$ on blue. Write $P_{ij}$
for exchanging target names only and $S_{ij}$ for swapping the
whole records. Put
$$
                  J_i=\sum_{j\ne i}[j\in H]P_{ij}.
$$
This commutes with $X_i,Z_i$. Restrict the permutation of the
red edges to Fourier types inside $R$. At $q\ge k$ this imposes
no constraint. The sum of physical transpositions exchanging
source $i$ with an ordinary slot has compressed matrix
$$
           \boxed{B_i= Z_i J_i + X_i\sqrt{q^2-J_i^2}.}           \tag{1}
$$
For $q<k$ use the positive part under the square root off the
code. The target version is obtained by inversion
$(\pi,H)\mapsto(\pi^{-1},\pi H)$ and exchanging the ordinary
indices. In particular $B_i^2=q^2$ on the code.

**The Gram.** Start with the ordinary matrix coefficient of
$R$ and the marked permutation $\pi$. For each injection of
$H$ into the ordinary slots, swap targets between the marks
in $H$ and their assigned slots. Sum with unit weights, giving
a raw map $D_H$. Distinct $H$ or different leftover matchings
give orthogonal vectors. On the permutation of the $h=|H|$
red edges, the Gram at type $\mu$ is
$$
              G_H(\mu)=\prod_{x\in\mu}(q^2-c(x)^2),           \tag{2}
$$
zero off the square. Use its isometric polar $V_H$ on the support.

Indeed, use the [rectangular orbit calculation](merge-limit.md#1-a-rectangular-input-and-its-opposite-orbit).
Let $\nu$ be the rotated complement of $\mu$ in $R$.
At output $lwr^{-1}$ the ordinary coefficient associated with
the old hole permutation $z$ is
$\sqrt{d_R/M!}\,(\rho_R(l\tilde z^{-1}r^{-1}))_{ab}$, where
$\tilde z$ acts on the last $h$ ordinary slots in reverse order.
The reversed suffix carries the straight shape $\mu$ by the
content rule. Contracting with a normalized Fourier column on
$z$ leaves the corresponding matrix unit on that suffix times
$\sqrt{d_R/M!}\sqrt{h!/d_\mu}$. The unit orbit vector has
coefficient $d_R/\sqrt{\mathcal O d_\nu}$ where
$\mathcal O=(M!)^2/(M-h)!$. Squaring the ratio gives
$(M)_h d_\nu h!/(d_R d_\mu)$, which equals (2) by the hook
formula. This restriction calculation requires $h\le M$ but
does not require $k\le q$. At $h>M$ there are no injections.
The orbit vectors exhaust the sector by restriction to the
stabilizer of the ordinary matching. The polar respects relabeling
and inversion of both axes.

**The blocks of the star.** For blue $i$, swapping with an
unused ordinary source extends the injection by $i$ in every
possible way. In raw coordinates the new column is exactly
$D_{H+i}$. Passing to the polar gives the off-diagonal block
$\sqrt{G_{H+i}/G_H}$ on the supported inputs. The ordinary
branching rule applied with $i$ last gives the quotient
$q^2-J_i^2$. Attempts to leave the square have content $\pm q$
and vanish. Swapping with an already used ordinary source,
paired with $j\in H$, exchanges the old names at $i,j$.
The sum is $J_i$, unchanged by the polar since it is invariant
under permutations of $H$.

For red $i$ the off-diagonal follows by adjunction. The square
of the physical star is $q^2 I$ since the only addable contents
of the square are $\pm q$. Its red diagonal must therefore
be $-J_i$, by the vanishing off-diagonal of that square:
the blue-to-red block commutes with $J_i$ and is onto the red
support. Every removal from an allowed $\mu$ has $|c|<q$.
This proves (1), including the boundary cases.

## 2. Two actions on the two arms

From here take $q\ge k$. The right Jucys–Murphy operators and
their arm signs are
$$
       Y_i=B_i+\sum_{j<i}S_{ij},\qquad Z_i'=\mathrm{sign}(Y_i).
$$
Every occurring total consists of the square, a straight arm
$\lambda$ on the right, and a straight arm $\mu$ below. The added
$k$ boxes cannot reach $(q+1,q+1)$. Their contents are $q+c$ on
the right and $-q+c$ below, for the straight contents $c$.
The two arms have no common row or column. In particular every
interleaving of two standard paths on the arms is legal.

Write $S_i=S_{i,i+1}$. Define
$$
 D_i=\tfrac12(I-Z'_i Z'_{i+1})(Y_{i+1}-Y_i)^{-1},\qquad
 T_i=(S_i-D_i)(I-D_i^2)^{-1/2}.                               \tag{3}
$$
The inverse gap need only be used on mixed pairs. On a same-arm
pair this is the usual Young action on that arm. On a mixed
pair, the two diagonal entries of $S_i$ are the signed
reciprocal gaps and the off-diagonal is their positive complementary
square root. The absolute gap is at least $2q-k+2$.
Thus $T_i$ simply interchanges the arm labels there. Consequently
$T_i,Z'_j$ represent the signed permutation group
$G=(\mathbb Z/2)^k\rtimes S_k$: in path coordinates these are
the induced action on the two arm tableaux with shuffle masks,
and the signs of the masks. The left copies by inversion commute
with the right ones since the two full Young indices are separate.

## 3. Which change of basis is synthesized?

Set $s=k/q$, starting at zero. Work with $Y_i/q$, which has
limit $X_i$. For small $s$ the signs and (3) are analytic in
$s$, using only the mixed inverse there. All group relations
and commutations extend from integer sides $q\to\infty$ by
analyticity. At zero the generators are bit flips and whole
record permutations on the right, and their conjugates by
inversion on the left. These are the right and left regular
actions on signed permutations.

Let $R_s,L_s$ denote these two moving representations. For
$U_s(u,v)=R_s(u)L_s(v)$ let
$$
     A_s=\mathbb E_{u,v} U_s'(u,v)U_s(u,v)^\dagger,\qquad
     W'=A_s W,\qquad W(0)=I.                                    \tag{4}
$$
This is an exact real orthogonal transport. In fact
$C(x)=U_s'(x)U_s(x)^\dagger$ obeys
$C(xy)=C(x)+U_s(x)C(y)U_s(x)^\dagger$. Averaging over $y$
gives $U_s'(x)=[A_s,U_s(x)]$, proving the intertwining.
Thus $W$ after an initial Hadamard on every color takes the
ordinary two color masks (sources and targets) to the two actual
arm masks in the Young paths. Furthermore it intertwines the
within-arm permutation actions on both sides. On fixed masks
this follows by using the subgroup preserving each color set.
The $T_i$ action moves letters to contiguous sets without a
rotation whenever opposite colors cross.

For analysis, Fourier transform the blue permutation and the red
permutation separately on input. Each pair of tableaux on each
arm, with its two masks, is sent to its ordinary pair of interleaved
paths past the square. Schur's lemma on both within-arm groups
and transport by the mixed swaps give this up to one common sign
for each pair of arm shapes. No algorithm for the internal transforms
is used. The [separate flow](merge-square-flow.md) handles the
all-blue input under a less restrictive size hypothesis.

**Fixing the signs.** They are all positive in the ordinary Young
convention. Test against the compressed vector $v=(1,\varnothing)$,
the identity marked permutation without any broken edges. For
each pair $\lambda,\mu$ take an input $u$ with identical masks
on both axes and identical paths on both sides of each arm, in
the internal Fourier basis just described. Write $H$ for the
product of color Hadamards. Let $\Delta_\gamma=d_\gamma/|\gamma|!$.
The real analytic scalar
$a(s)=\langle v,W(s)Hu\rangle$ starts at
$2^{-k/2}\sqrt{\Delta_\lambda\Delta_\mu}>0$. At integer square
sides the ideal interleaved column has positive overlap
$\sqrt{\Delta_T/\Delta_R}$ with $v$, where $T$ is the total.
Indeed $v$ in physical space is the ordinary coefficient on
the square concatenated with the marked identity. Restrict the
ordinary Young matrix to that subgroup and use orthogonality
on the prefix. Identical suffix paths give the positive identity
entry even if the two ordinary carrier indices differ.

Therefore $a(s)^2=\Delta_T/\Delta_R$ at the sequence $s=k/q$
accumulating at zero. The right side is a positive rational
function of $s$ on the small interval. Explicitly, with
$h_{ij}=2q+1-i-j$, it equals
$$
\Delta_\lambda\Delta_\mu
\prod_{x\in\lambda}\frac{q+c(x)}{2q+c(x)}
\prod_{y\in\mu}\frac{q-c(y)}{2q-c(y)}
\prod_{i\le\ell(\lambda),\,j\le\mu_1}
\frac{(h_{ij}+\lambda_i)(h_{ij}+\mu'_j)}
     {h_{ij}(h_{ij}+\lambda_i+\mu'_j)} .
$$
The first two products change one arm at a time. The last
corrects the hooks of square boxes affected by both changes.
This follows by telescoping the hook lengths along each extended
row or column. Analyticity now gives equality of the squares
throughout the interval, and positivity at zero fixes every sign.
This fixes the ordinary paths, without choosing any LR copy
rotations for a different tree.

## 4. Local series on one axis

A literal average over whole permutations in (4) would be too
costly. Use the [list normalization](merge-cocycle.md#3-local-taylor-coefficients).
A length-$b$ list of scale $a$ is $k^{1-b}$ times a sum over
$b$ ordered record names, allowing repeats, with each summand
implemented as a matrix corner of normalization $a$ using only
those names. A repeated name uses the same register. Products
of anchored averages use independent uniform names. Dummy names
can always pad the order.

**Analytic gates.** The normalized content is
$$
  Y_i/q=X_i\sqrt{1-s^2(J_i/k)^2}
               +s\left(Z_i J_i/k+k^{-1}\sum_{j<i}S_{ij}\right).
$$
Its order-$d$ coefficient needs the anchor and $d$ averaged
names, at absolute weight at most $C^d$. The same holds with
a changed constant for $Z'_i$ by expanding
$(Y_i/q)((Y_i/q)^2)^{-1/2}$ about squared value one.
For the mixed inverse use $D_i=(s/k)D_i^*$, where, writing
$M_i=(1-Z'_i Z'_{i+1})/2$ and $V=(Y_{i+1}-Y_i)/q$,
$$
 D_i^*=M_i\,\frac{V}{4}\sum_{r\ge0}
             \left(M_i(1-V^2/4)\right)^r .
$$
The series argument is zero at $s=0$, since $M_i$ selects
opposite $X$ signs there. Thus only positive-degree coefficients
of that argument are needed. The expression uses two anchors and
$d$ averaged names at order $d$, at scale $C^d$ up to a constant.
Therefore $T_i S_i=I+O(s/k)$ has degree $d\ge1$ with two
anchors, $d-1$ averaged names and scale $C^d/k$. Extra powers
of $1/k$ are attenuations. Likewise $Z'_i X_i=I+O(s)$ uses one
anchor, $d$ averaged names and scale $C^d$.

These series converge absolutely in the local normalizations on
a fixed small interval. Replace each positive-degree input series
by its absolute scalar majorant and use the geometric and binomial
series at zero. For a truncated product one samples degree splits
from these majorants, with slack sent to failure. Convolution tables
through degree $D$ and a fixed number of function levels cost
$\mathrm{poly}(D)$ entries. For a power of a series starting in
degree one its exponent is at most $D$. This implements the local
corners in polynomial cost in $D$, name length and precision.

**Sorting and sign events.** A uniform group element is an ordinary
uniform permutation followed by independent fair flips at the final
positions. Realize the permutation by the proof sort of
[the cocycle argument](merge-cocycle.md#2-sort-once-in-the-proof).
Name wires by final positions. Move name 1 to the front, then 2 to
second place, and so on. Each pair of names crosses at most once.
Strip the ordinary swaps from the $T_i$ gates to the input side.
Each correction acts on its two final names. In every list term the
comparisons with the prefix in $Y_i$ use the order of wires at
this crossing. They need only the initial relative order of the
sampled names. Indeed at a crossing putting $a$ just before $b$,
$a<b$, names below $a$ are already at the front. Of the remaining
names other than $a,b$, those preceding $b$ initially are on the
left, and all others on the right. The crossings occur in increasing
$a$, and for fixed $a$ in reverse initial order of $b$.

Apply flips in increasing order at the end. Strip the $X_i$ factors
to the input side too. This conjugates each earlier local term
by ordinary bit flips on just its named records. Thus
$$
                    R_s(u)=E_s(u)\,X(u)\,S(u),
$$
with $S(u)$ a pure record permutation, $X(u)$ a product of on-site
flips, and $E_s$ a product of corrections starting at identity.
For each term one uniform relative order of its distinct names and
one independent bit per name suffice for the entire calculation.
These choices are held fixed across all factors of the term.

In $C_R(u)=R'_s(u)R_s(u)^\dagger$ differentiate one correction,
multiply by its adjoint and conjugate by every later correction.
The degree $d-1$ seed from an event of degree $d\ge1$ has,
after summing over anchors, length $d+1$ at scale $C^d$.
This counts both single and pair events using their respective
normalizations, absorbing the factor $d$ by increasing $C$.

## 5. Two axes without a global sort per term

By independence,
$$
 A_s=\mathbb E_u C_R(u)+
        \mathbb E_u R_s(u)\left(\mathbb E_v C_L(v)\right)R_s(u)^\dagger .
                                                                    \tag{5}
$$
The left average has the right expansion with inverted storage.
It commutes with every whole source permutation $S(u)$: the
left representation and its derivative commute with ordinary
right translations for all $s$. This follows first from the
two physical axes at integer sides, then analytically. Thus the
$S(u)$ factors in (5) can be removed **before** truncation.
It remains to conjugate the left list by the local flips and
the right correction events.

Here is how to express each target list in source storage.
Fix a term of length $b$ and sum over all ordered source lists
of that length. On the distinct source support $I$, read the
set of names $J=\pi(I)$. Replace each name of the source list
by its counterpart under the increasing bijection $I\to J$.
Use these target names in the original target term. Locally
invert the records on $I$ to target storage, apply the term and
restore source storage. Every elementary operation permutes
payloads inside the selected set or acts on bits. In particular
the set $J$ remains available for uncomputation. Use zero on
repeated payload values in distinct records off the code. For
each input permutation the correspondence on ordered lists is
bijective: recover $I$ as $\pi^{-1}(J)$ and then undo the
increasing bijection. Thus the sum is exact, with the same
scale and length. Inverting globally between successive
commutators would not have this cost.

### Counting by trees instead of chronological histories

For a correction event $E$ use
$$
       \operatorname{Ad}_E B-B=[E-I,B]E^\dagger .
$$
Expand each conjugation once as identity plus this difference.
Each selected event is distinct. Charge degree $d\ge1$ to its
order-$d$ term and degree $d$ to the order-$(d-1)$ derivative
seed. A node of degree $d$ has $d+1$ ordered slots at scale
$C_0^d$ with prefactor $k^{-d}$ in the sum over its names.
Indeed the two factors at an event share their anchors, and the
additional averaged names concatenate. Pad any shortage with
independent dummy names, retaining excess inverse powers of $k$
as attenuations. Include the degree splits, event kind, derivative
factor and both commutator orders in $C_0^d$. A node disjoint
from every earlier node gives zero before splitting its commutator.
Keeping overlaps only through dummy slots is harmless. Individual
terms preserve the code and commute on disjoint sets.

The key feature of §4 is that the **anchors and sampled initial
order determine the chronology**. Each pair crosses at most once,
and each flip occurs at most once. We can sum over connected trees
and recover the chronological order afterwards. This avoids a
factor of the current support size at every step.

1. For one nonzero history root the tree at the seed. Attach each
   later node to the earliest previous node sharing a name. Of
   the equal slot pairs on those two nodes choose the first in
   lexicographic order, parent slot first. At each parent slot
   arrange the attached children in chronological order.
2. Conversely choose a rooted tree with an ordered sequence of
   children at every slot, and one incoming slot on each nonroot
   node. Identify the two names on every tree edge, summing all
   remaining slots independently. This leaves $n+1$ free names
   for total degree $n$. Indeed each new degree-$d$ node adds
   $d$ free slots. The product prefactor is $k^{-n}$ as required.
   Repetitions among the free names are allowed.
3. With the shared random order and bits of §4, test event existence
   and distinctness, sort the events by time, and check the seed,
   parent rule, slot pairs and sibling orders. Reject any failure.
   Apply the chosen products in their actual chronological nesting,
   which can differ from the tree traversal. Every retained history
   occurs exactly once, including when several slots have equal
   names. This argument first holds for a fixed permutation and
   flip set. Sampling their restriction to these names then gives
   the same average since every test uses just this restriction.

Here is an explicit bound including the distributions of children
among slots. Let $F(x)$ count trees with an incoming slot at the
root, marking total degree by $x$. Let $G(x)$ count trees with no
incoming slot at the root. The nonnegative series satisfy
$$
 F=\sum_{d\ge1}(d+1)x^d(1-F)^{-d-1},\qquad
 G=\sum_{d\ge1}x^d(1-F)^{-d-1}.
$$
At $x=1/32$, substituting $1/2$ for $F$ in its right hand side
gives $2((1-1/16)^{-2}-1)<1/2$. Iteration from zero bounds
$F$ by $1/2$ and $G$ by $2/15$. Thus there are at most $32^n$
trees at degree $n$. To sample uniformly, tabulate coefficients
through $n$ by degree, with convolutions for the sequence
$1+F+F^2+\cdots$ and its first $n+1$ powers. Split degree among
the slots and successive children in proportion to the completion
counts. All counts have polynomial bit length and the recursion
visits $O(n)$ slots. The resulting normalization is at most
$(32C_0)^n$ and each local circuit has polynomial cost in
$n,\log k$ and the requested bit precision.

For the second term of (5), first expand the target average by
this rule. A degree-$r$ target list, after the local inversion
above, is a **single root** with $r+1$ source slots and scale
at most $(32C_0)^r$. The bare flips conjugate just this root.
Append source events by the same tree rule, with the root before
all of them. No target chronology has to be compared with a
source chronology. In particular the target tests depending on
payloads stay inside the root circuit. Source overlaps use all
its free slots. The count for the outer tree is again at most
$32^n$, so both terms of (5) have scale at most $C_1^n$ after
increasing the absolute constant.

### Truncation and simulation

For each fixed $k$ we started with finite products of convergent
local series. The tree estimate gives the uniform tail bound
$$
       \left\|A_s-\sum_{n=1}^D s^{n-1}[s^{n-1}]A_s\right\|
                  \le k C_1 (C_1s)^D/(1-C_1s).
$$
Take $s\le 1/(2C_1)$, increasing $C_1$ to stay in the analytic
interval of §4. Choose $D$ a sufficiently large multiple of
$L=2+\lceil\log_2((k+2)/\epsilon)\rceil$. The remainder is below
$\epsilon/4$ and the retained scales including $s^{n-1}$ sum to
a constant independent of $k,\epsilon$. Take skew parts
and rescale the interval to unit time. Group lists by distinct
support as in [the subset sampler](merge-square-flow.md#5-converting-the-tuple-average-to-shared-partitions).
At support size $a$ the factor $k/\binom ka$ equals
$a/\binom{k-1}{a-1}$. Conditional onto-word sampling and the
local block constructions give the shared partition hypotheses,
including time derivatives bounded by $2^{\mathrm{poly}(L)}$.
Duhamel's estimate and shared partition simulation yield the
proposed $k\,\mathrm{poly}(L)$ cost. One needs the final value
$k/q$ to polynomially many bits in $L$, and smaller values can
be rounded to zero when below the error budget.

## 6. An all-rank replacement in the compressed square model

The transport above separates the two arms. One additional
change of representation gives an **equivariant replacement**
in these coordinates. We use the [unsigned classical arrows and
the freedom of LR bases](merge-telescope.md#3-which-unitaries-can-be-dropped).
It is important to check the copies when a Littlewood–Richardson
coefficient exceeds one.

### The classical path rule

Take $q\ge k$ and the two ordinary margins equal to $R$.
The ordinary corner is $\nu$, the rotated complement of $\mu$
in $R$, both crossing corners are $\mu$, and the marked match
corner is $\lambda$. Write $|\mu|=h$, $|\lambda|=k-h$.
The shape and the two **whole paths** have the following rule.

* The total is the square with $\lambda$ to the right and $\mu$
  below it.
* For the insertion path past $R$, read marked values in order.
  A value in an ordinary position appends to the lower arm
  according to its crossing-corner insertion tableau. A value
  in a marked position appends to the right arm according to
  the matching-corner insertion tableau.
* For the recording path exchange positions with values and use
  the corresponding recording tableaux.

Here is a counting proof that includes the intermediate prefixes.
Use ordinary RSK on all permutation words giving the two square
margins. Inspect all ordinary values and just the lowest $j$
marked values. Let $\mu_j,\lambda_j$ be the insertion shapes
of the two selected high subwords in ordinary and marked
positions respectively. Delete the matching-corner subword.
Every increasing subsequence in what remains lies entirely in
the ordinary positions or entirely among the ordinary values.
Hence its length is at most $q$. The low values already give the
square. The new boxes must lie below it, where the suffix is
straight and rectifies to $\mu_j$ by interval restriction.
Restoring the deleted subword can only add its separate
Greene bounds to every initial row sum. Thus the actual shape
is dominated by
$$
              (q+\lambda_{j,1},\ldots,q+\lambda_{j,q},\mu_j).
                                                               \tag{6}
$$
Here we use the [subsequence characterization of row sums](https://math.berkeley.edu/~corteel/MATH249/08.0_pp_286_560_Symmetric_Functions.pdf#page=132).

The proposed right sides themselves form a pair of tableau paths,
including the analogous bounds in the inverse word. They give a
bijection onto all pairs with the two prescribed square prefixes
(the prefix tableaux may be arbitrary). To invert, recover the two
masks and the four marked arm tableaux from the suffixes. The two
prefix tableaux on the ordinary margins can have any entries.
Use the inverse [binary crystal rule](merge-six.md#3-making-all-the-deformed-labels-classical-at-once)
$U^*_{\nu,\mu}$ on each, with the **unique** copy for the rectangle
join $\nu,\mu\to R$, ignoring signs. This recovers its ordinary
mask, its ordinary-corner tableau and the remaining tableau of
its crossing corner. Apply inverse RSK separately to all four
corners and restore the masks. The binary rule guarantees the
required ordinary margins.
The actual RSK map is also a bijection onto this same set. Hence
the sums of each prefix statistic over the entire finite domain
agree. Every dominance inequality in (6) is equality, separately
for each prefix and on each axis.

In particular at fixed corners the map on each axis just
interleaves two tableaux using that axis's own mask. In the
classical incoming frame that triple of data is equivalently the
marked carrier and the incoming copy, by binary insertion with
the red child first. The marked carrier is unchanged in the
outgoing restriction. By the binary crystal factorization the
output copy is independent of the carrier. The path rule shows
it is independent of the other axis as well. This proves the
separate copy bijections, even for repeated couplings.

### Correct the two marked actions

Let $B(s)=W(s)H$, with $H$ the color Hadamards, and consider
one axis in its own record order. The ordinary marked action
pulled back by $B(s)$ has a direct circuit description on the
input masks. On two adjacent letters of the same color it is
$S_i$. On mixed letters $i,i+1$ put
$$
 L_u=\sum_{v<i} [\mathrm{color}(u)=\mathrm{color}(v)]S_{uv},
 \qquad
 D=(L_{\rm blue}-L_{\rm red}) ,
$$
where blue and red denote the two members of this pair.
Use $D=0$ on equal colors. $D$ is Hermitian, commutes with
the exchange of the pair, and gives the difference of straight
arm contents. With $n_i$ the red bit, put
$$
 B_i^{\rm mix}=(n_i-n_{i+1})S_i,\qquad
 \widehat S_i(s)=
 \exp\!\left(\arcsin\!\left(\frac{s/k}{2+sD/k}\right)
                  B_i^{\rm mix}\right)S_i.                       \tag{7}
$$
In the notation $L_{\rm blue},L_{\rm red}$ the indicated
operators use the current color and preserve it. For a red
then blue pair the second content less the first is $2q+D$,
and reversing the colors negates the difference. The positive
square root in the Young action gives exactly (7). Equivalently
use (3) to restore the deleted diagonal. This proves the claimed
pullback, since $B(s)$ matches interleaved paths and their
ordinary Young signs. The generators in (7) lie in the algebra
of signed permutations on that axis in the color basis, so
their two axes commute.

Let $\widehat R_s$ denote (7) on one axis and let $J_s$ be its
transport from whole-record swaps at zero, using
$\mathbb E_g \widehat R_s'(g)\widehat R_s(g)^\dagger$ as in (4)
with the ordinary symmetric group. Make the same construction
on the other axis. These transports stay in their respective
commuting algebras. Both cost $k\,\mathrm{poly}(L)$ at the same
small parameter as §5. Indeed $D/k$ uses one averaged name and
constant scale. At positive order $d$ the correction in (7)
has scale $C^d/k$ on two anchors and $d-1$ averaged names,
by the geometric and arcsine expansions. The single-axis
proof in §§4–5 applies without any flip events. For the second
transport sort to inverse storage once and back. The composite
$$
                  B(s) J_s^{\rm source} J_s^{\rm target}         \tag{8}
$$
therefore commutes with ordinary relabeling of both sets of
marks. All these operations run in the same $k$-record space.

### Which copies (8) implements

On one axis use the induced basis consisting of masks and two
arm tableaux. For each marked type $\alpha$, take its ordinary
incoming embedding into that basis for the join
$\mu,\lambda\to\alpha$. Transport by $J_s$ and identify the
result with the skew suffix past $R$ by interleaving. This is
an ordinary orthonormal embedding for $R,\alpha\to T$, since
(7) is precisely the skew action there. Label it by the output
copy of the classical bijection above. These choices are legal
simultaneously. The total recovers both arms. A triple with
this square as first child and a nonempty second child has a
larger, nonsquare parent. The rectangle joins themselves have
multiplicity one and can be fixed first. If a chosen marked
embedding was itself obtained at a smaller square, use it
unchanged. Thus one may choose bases in increasing parent size.

For clarity, the incoming coordinates here really are the two
permutation records of §1. On fixed masks transform the two
internal permutations in the proof. The red transform supplies
the marked ends of the two crossing edges. The two ordinary ends
couple to $\nu$ through the rectangle; the intertwiners there
are the reversed suffix embeddings used in (2), with the same
reversal on both sides. Equivalently, contract the red Fourier
column with $\rho_R(l\tilde z^{-1}r^{-1})$ as in §1. The two
matrix-unit indices occur in opposite order, exactly because a
marked source goes to an ordinary value and conversely. The
positive normalization in (2) removes their common scalar.
Changing the real sign of a rectangle embedding has no effect
since it occurs on both axes. The blue permutation is untouched.

Consequently (8) implements the unsigned-arrow replacement
for these bases, in the **compressed square sector**. This does
not assert a physical basis conversion or a choice agreeing
with separately prescribed copy matrices. In particular it
does not replace the full finite-coupling scattering matrix.

## 7. Scope

The [finite checks](../../../tests/test_merge_square_frame.py)
compare (1) to literal six- and seven-letter swaps. At seven
letters they also check the zero Gram eigenvalues on $(3)$
and $(1,1,1)$ and invariance of the remaining support.
They compare (7) on both axes to the six-letter Fourier matrix
with distinct square prefixes.
They test (3) and both commuting group actions on three marks,
and the hook ratio through $(q,k)=(5,4)$. The path checks
exhaust all pairs at $q=k=2$ and sample larger pairs including
$q=k=6$ with two copies of $(3,2,1)$ in $(2,1)\otimes(2,1)$
under induction. Tree counts agree with the generating functions
through degree six. Direct chronological enumeration at $(n,k)=(3,3)$
and $(4,2)$ agrees term by term with the tree sampler, including
repeated names. These tests do not verify the asymptotic simulation.

There is also a quantitative obstacle to extracting the transform
by postselection. On the [fully matched input with a square of
side at least $8k$](merge-square-flow.md#6-a-smaller-transform-for-the-explicit-receiver),
the probability of selecting all $k$ edges is at most $(9/16)^k$
for every input. The typical smaller receiver still needs its
own Young transform to expose both indices.

The square in this construction is shared by both axes.
At $q=2$ and $k>2$ equation (1) still
applies but the two independent arms and the small-parameter
bounds need not hold. In particular this is not an implementation
of the single-axis packet merge. The [packet sampling construction](merge-square-sample.md)
works on that different input promise.
