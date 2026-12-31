# Peeling a macroscopic row without transforming its tail

Here is a proposed physical first-row isometry on a restricted
family with unbounded Durfee size. The calculation uses the
[free uniform occupation](merge-product.md#3-a-small-physical-block-for-the-target-moves)
and a two-color spin transform. It does not evaluate a large
symmetric-group Fourier transform.

Take a permutation of $n$ letters with Fourier support in
$\gamma=(a,\omega)$ where
$$
 t=n-a\le 10^{-5}n,\qquad
 \omega_1,\omega'_1\le \sqrt n\, L^{C},
 \qquad L=2+\lceil\log((n+2)/\epsilon)\rceil .
$$
Here $C$ is fixed. Empty tails are allowed. Both carriers can
be arbitrary, and the labels are not supplied. The proposed
$\widetilde O(n)$ circuit coherently outputs $a$ and a partial
matching with $a$ holes. On this sector its matrix is
$$
       \frac{E_a}{\sqrt{C_\gamma}},\qquad
 (E_a)_{x,g}=\frac{\mathbf1_{x\subseteq g}}{\sqrt{a!}},
 \qquad C_\gamma=\binom na\frac{f^\omega}{f^\gamma}
           =\prod_i\frac{a+i}{a+i-\omega_i}.                    \tag{1}
$$
Here $|x|=t$ and $f$ denotes standard tableau dimension.
The remaining permutation has type $\omega$. The two masks
carry the positive horizontal Pieri embeddings, with both
marked types still $\gamma$. This is an induced basis for
the top row. It need not agree with the first row of a Young
tableau read out in its natural order.

Indeed a fixed missing source mask $K$ of size $a$ corresponds
to symmetrizing the sources in $K$ by the orthogonal projector
$P_K$. The target names assigned there can be replaced by
blanks. The compression is isometric on that range. Thus
$E_a^\dagger E_a=\sum_K P_K$, central on the source action,
and normalized trace gives (1). The only possible internal
type is $\omega$ by Pieri and size. Both axes have multiplicity
one above it. Consequently the image of (1) is exactly the
entire channel with the two prescribed types and $a$ holes.
Also $1\le C_\gamma\le\exp(t/(a-\omega_1+1))$.

This addresses a physical operation suggested by the
[determinant](merge-determinant.md) when one wants to isolate
a long row. It does not implement the entire wide signed
replacement. For example, even a single application of that
unitary can couple many different lengths of the first row
of the internal permutation. The present construction needs
a dominant row **on the permutation being peeled**.

## 1. The merge problem

Recursively split the source set into halves of sizes $n_1,n_2$.
The target sets are the corresponding image masks, retained
in superposition. Suppose each child has already been encoded
by (1), with shape $\delta_i=(l_i,\omega_i)$ and excess
$$
             b=l_1+l_2,\qquad q=b-a .
$$
We first work under these local promises, with $n$ denoting
the size at the current node, $L$ still taken at the root and
$Q=O(L)$ a public integer.
* $0\le q\le Q$, $t\le 10^{-3}n$, and $n_i-l_i\le 10^{-3}n_i$.
* All three tails have width and height at most $W$, where
  $(Q+1)^2(W+Q+1)/n$ is sufficiently small. We take the latter
  at most $10^{-7}$ for definiteness.

Write $E_\mathrm c$ for the product of the two **unnormalized**
encodings at the given lengths, retaining the target partition.
For missing source sets $L_i$ of sizes $l_i$, the compressed
vector represents $P_{L_1}P_{L_2}\psi$ with blanks of different
colors in the two target sets. Call the union of these source
sets $D$. The composed child encoding is normalized by
$\sqrt{C_{\delta_1} C_{\delta_2}}$. By symmetry it intertwines
the two child source actions and the entire target action.

Consider the block $B$ from child to parent with matrix between
fixed masks
$$
      \mathbf1_{K\subseteq D}\,P_K P_{L_1}P_{L_2},             \tag{2}
$$
written between the compressed coordinates of the projectors.
An additional projection on the two-color space of the $b$
blanks selects its two-row shape $\zeta_q=(a,q)$. Equivalently
it selects that type of $S_D$ before compression since left
and right type projections on the blank permutation agree.
Denote this projection by $\Pi_q$.

Let $V,V_\mathrm c$ denote the normalized encodings. On the
input carrier of type $\gamma$ with the two child source types
$\delta_1,\delta_2$, the following is an operator identity,
also on the full Littlewood–Richardson multiplicity space.
$$
 V^\dagger B\Pi_q V_\mathrm c=
   \frac{\binom bq}{f^{(a,q)}}
   \sqrt{\frac{C_{\delta_1}C_{\delta_2}}{C_\gamma}}\,
                   V_\mathrm c^\dagger\Pi_q V_\mathrm c .       \tag{3}
$$
Indeed for fixed $D$ the sum of $P_K$ over its $a$-subsets
is central on $S_D$. On $(a,q)$ its value is the prefactor
$\binom bq/f^{(a,q)}$ by the unique trivial suffix of size $q$.
Insert the child mask blocks on both sides and sum. This proves
(3) with no choice of LR basis. The prefactor is bounded above
and below by constants. To make its polar give the exact merge,
we need a constant lower bound on the positive operator on the
right and a cheap block for (2) with $\Pi_q$.

## 2. A lower bound on the surviving two-row component

Fix $L_i$ and consider a child-projected vector $\phi$ before
compression. Each set $L_i$ is symmetric. For every remaining
source $v$ of child $i$,
$$
                       P_{L_i\cup\{v\}}\phi=0                  \tag{4}
$$
since its child type has width exactly $l_i$.
Write $\phi_d$ for its component of $S_D$ type
$\zeta_d=(b-d,d)$. The only possibilities satisfy $q\le d\le W$
by containment in $\gamma$. We claim
$\|\phi_{q+e}\|^2\le\tfrac12\|\phi_{q+e-1}\|^2$ for $e\ge1$.
In particular $\Pi_q$ has squared weight at least $1/2$.

Put $r=n-b=t-q$. For each of the $r$ outside letters $v$
use $J_v=\sum_{u\in D}(u,v)$. At type $\zeta_d$ let $A_{d,v}$
and $B_{d,v}$ project onto the extensions by a first and a
second row box respectively, using zero for unavailable branches.
The possible eigenvalues of $J_v$ are $b-d,d-1,-2$.
Thus writing $A_d,B_d$ for the sums of the corresponding
squared projected norms on $\phi_d$ gives
$$
 (b-d+2) A_d+(d+1) B_d
   =\langle\phi_d,(\sum_v J_v+2r)\phi_d\rangle.                 \tag{5}
$$
For $v$ in child $i$, condition (4) relates precisely the
two components going to the common extension $(b-d+1,d)$
from $\zeta_d$ and $\zeta_{d-1}$. In that two-dimensional
multiplicity space each $P_{L_i\cup\{v\}}$ is rank one by
Pieri, and their sum with respective weights $l_i+1$ is
$J_v+2$. Its two eigenvalues there are $b-d+2,d$.
Taking the expectation of this sum, or tracing its product
with the first weighted projector, gives the diagonal of
$(l_i+1)P_{L_i\cup\{v\}}$ on the high eigenvector as
$(b-d+2)(l_i+1-d)/(b-2d+2)$. The other diagonal follows by
trace. The kernel relation therefore gives
$$
 \|A_{d,v}\phi_d\|^2
 =\frac{d(l_{3-i}+1-d)}{(b-d+2)(l_i+1-d)}
                           \|B_{d-1,v}\phi_{d-1}\|^2 .
$$
All the relevant two-branch extensions here have both
$l_i>d$. Summing gives $A_d\le4d B_{d-1}/b$.

Here are complementary bounds within each component, with
$e=d-q$.
$$
 \begin{split}
 A_d&\ge(1-4r/b)^2 e\,\|\phi_d\|^2,\\
 (d+1)B_d&\le
    (r+8re+10d(W+1))\,\|\phi_d\|^2 .                           \tag{6}
 \end{split}
$$
For the first, take ordinary Young paths above $\zeta_d$
ending at $\gamma$. Exactly $e$ of the next $r$ boxes go
in the top row. Their contents are separated from every
other new content by at least $b/2$. Let $D_i$ indicate
a top step at position $i$ of this skew path. Moving step
$i$ to the front implements $A_{d,v_i}$ by pulling back
$D_1$. Replace every adjacent action on a mixed pair of
top and lower steps by the literal interchange. It is
always legal by separation. Leave other actions unchanged.
The approximate moves transport the indicators exactly.
The error on a mixed pair has norm at most $3/b$ by the
Young two-by-two matrix for these parameters.

In the telescoping comparison one can use a sharper bound
$2/b$ on each mixed pair since the content gap is actually
at least $b-2W-2$. Just before crossing an earlier step
$j<i$ in the approximate transport, the mixed support
has norm at most $\|D_i\phi_d\|+\|D_j\phi_d\|$.
Hence the norm error for the $i$th move-to-front unitary
on this input is at most
$2(r\|D_i\phi_d\|+\sum_j\|D_j\phi_d\|)/b$.
Taking the Euclidean norm over $i$ gives at most
$4r\sqrt e\|\phi_d\|/b$. The vector of projected norms in
the approximate transport has length $\sqrt e\|\phi_d\|$.
The triangle inequality proves the first bound.

For the second bound resolve the remaining $r$ letters into
type $\tau$. The skew diagram $\gamma/\zeta_d$ splits as a
separated top row of $e$ boxes and $\omega/(d)$. Thus
$\tau$ is obtained by adding $e$ boxes to a subshape of
$\omega$ of size $t-d$, by skew branching and Pieri. This
also follows by factoring the skew Schur function of the
disconnected diagram. In particular
$|c_\omega-c_\tau|\le 3d(W+1)$, writing $c$ for content sum.
The operator on the right of (5) acts by
$$
 c_\gamma-c_{\zeta_d}-c_\tau+2r
 =\binom a2-\binom{a-e}2-\binom d2+d-t+2r+c_\omega-c_\tau
 \le b e+r+4d(W+1).
$$
Subtract the first bound in (6) times $b-d+2$ to obtain the
second. Now for $e\ge1$ use $d=q+e\le (Q+1)e$ to get
$$
 \frac{\|\phi_d\|^2}{\|\phi_{d-1}\|^2}
 \le \frac{4(9r+10(Q+1)(W+1))}
             {b(1-4r/b)^2}<\tfrac12 .
$$
The inequality before division also deals with a zero
previous vector. Summing over the child masks proves the
promised lower bound in (3).

## 3. Turning the overlap into a small block

Fix the set of $b$ colored target blanks and identify the
red blanks with a subset $C$ of size $l_1$. A term in (2)
restores $q$ active names. Let $T$ be their target set and
$T_1$ the ones restored from red. Then $q_i=|T_i|$ with
$T_2=T\setminus T_1$, $q_1+q_2=q$. For each injection of
these slots into the corresponding missing source names,
the coefficient is
$$
 \sqrt{\frac{a!}{l_1!l_2!}}\ \mathbf1_{T\cap C=T_1}.           \tag{7}
$$
Indeed every assignment of the remaining $a$ blanks is
allowed in the uncolored projection, and the normalizations
are the square roots of factorials.

After $\Pi_q$, the indicator matrix from $C$ to $(T,T_1)$
has the following action.
1. Change the red count from $l_1$ to $q$ within the same
   two-row type by the normalized unsigned subset incidence.
   The result names $T$.
2. Split $T$ uniformly into $T_1,T_2$ of the chosen sizes.
3. Multiply by
   $(-1)^{q-q_1}\sqrt{\binom q{q_1}\binom{b-2q}{l_1-q}}$.

To see this, the output module has $a$ equivalent blanks.
At type $(a,q)$ its remaining $q$ slots are symmetric by
Pieri, so $T_1$ must be uniform. Projecting onto this
uniform state leaves $\mathbf1_{|C\cap T|=q_1}/\sqrt{\binom q{q_1}}$.
Its binomial expansion in $|C\cap T|$ has top coefficient
$(-1)^{q-q_1}\sqrt{\binom q{q_1}}$. Lower terms factor
through subsets of size less than $q$ and vanish on this
type. The incidence norm is $\sqrt{\binom{b-2q}{l_1-q}}$ by
the spin ladder. Explicitly the sum of single-site lowerings
applied $l_1-q$ times equals $(l_1-q)!$ times incidence.
On spin $b/2-q$ the successive factors are
$\sqrt{(u-q)(b-q-u+1)}$ on count $u$. A binary spin coupling
tree with successive spin-$1/2$ additions costs
$\widetilde O(b)$ gates by ordinary two-term rotations and
integer updates. Use the same coupling paths at both counts
with positive lowering coefficients. This also implements
the type test $\Pi_q$ without a carrier transformation on
the other target letters.

**Restoring the names.** For color $i$ first consider the
adjoint, which erases $q_i$ old active names, marking the
target slots, with coefficient one per unordered erasure.
During this process if $d$ erasures remain, there are
$h=l_i-d$ missing names and the active type $\nu$ lies
between $\omega_i$ and $\delta_i$, with $\nu/\omega_i$
horizontal of size $d$. This follows by interlacing with
$\delta_i$. Put $N=n_i$. Define $R$ to erase one name
summing over choices while recording the chosen target
position, with coefficient one. As in
[the target move calculation](merge-product.md#3-a-small-physical-block-for-the-target-moves),
$$
 R^\dagger R=(N-h)I+M,\qquad
 (N-h)+c_{\delta_i}-c_\nu-\binom h2
      =d l_i-\binom d2 - (c_\nu-c_{\omega_i}).                 \tag{8}
$$
The last expression follows from
$c_{\delta_i}=\binom{l_i}2+c_{\omega_i}-|\omega_i|$.
It differs from $d l_i$ by at most $d(W+2Q+1)$.

There is a direct block of $R/\sqrt{Nd}$. Regard the
target slots carrying this color as registers containing
distinct names from an alphabet of size $N$. Rotate the
uniform direction on that alphabet to a distinguished
symbol. Count its occurrences. On the current source type
there are at most $d$ of them. Indeed projection on any
$d+1$ specified slots onto this direction is invariant
under the permutations of the $h+d+1$ unused or projected
names in each surviving assignment, and the type has width
$l_i=h+d$. More explicitly, fix every surviving label and
sum over the names in those $d+1$ slots. The resulting
functional is invariant under an $S_{l_i+1}$ subgroup, hence
annihilates the type by branching. Select one distinguished
slot with amplitude $1/\sqrt d$ per occurrence (reject counts
above $d$), record it, and erase it. Undo the rotation on the
others and test validity. This implements the stated block
on the promise. Different symbols and all old target blanks
are kept separate. The count and routes use sorted scans.

One needs the scale $\sqrt{d l_i}$ up to $1+O(1/(Q+1))$.
Oblivious singular value amplification on the stated block
achieves scale
$$
 D_{i,d}=(1+1/(10(Q+1)))\sqrt{d(l_i+W+2Q+1)}
$$
to inverse-polynomial error. Indeed the desired linear
amplification has constant slope and margin
$\Omega(1/(Q+1))$ below saturation by (8), so a bounded
odd approximation costs $\mathrm{poly}(Q,L)$ by
[uniform singular value amplification](https://arxiv.org/abs/1806.01838).
If no amplification is needed, scale down directly.
The blocks intertwine the color-name permutations, and
different intermediate types in (8) are orthogonal. Thus
the approximation is needed only on these sectors.

Apply this step $q_i$ times, then unprepare the ordering of
the selected target slots. Each unordered erasure has $q_i!$
orders, giving a factor $\sqrt{q_i!}$ in amplitude. The
resulting scale is
$$
 \frac{\prod_{d=1}^{q_i}D_{i,d}}{\sqrt{q_i!}}
              \le C_0 l_i^{q_i/2}
$$
for an absolute constant. Reversing the block implements
the restorations in (7). These operations intertwine both
child source actions, so the same bounds apply on the
adjoint for the stated input types.

Multiply the two scales and the coefficients of (7) and
steps 1–3. The square of the resulting scale at a fixed
split is at most
$$
 C_0^4 \binom q{q_1}
 \frac{(a)_q\, l_1^{q_1}l_2^{q_2}}{(l_1)_q(l_2)_q}
 \le C_1 \binom q{q_1}
        (l_2/b)^{q_1}(l_1/b)^{q_2}.
$$
The last inequality uses $Q^2/\min l_i=O(1)$.
Thus summing the signed branches costs at most
$O(\sqrt{Q+1})$ by Cauchy–Schwarz. The different restored
colors need no history on output. Factorials and binomial
ratios use $O(n)$ logarithms with guard bits or their
short falling products. This gives a block of $B\Pi_q$
at polylogarithmic scale.

## 4. Range tests and polar normalization

The tests required here also use only free uniform occupations.
For $h$ missing names with $h\ge .9N$, a type of width $h+d$
has at most $d$ uniform occupations by the argument of §3.
Equation (8) with $l_i=h+d$ gives a mean at least $0.7d$,
since the surplus contents have magnitude at most $N-h$.
Thus a zero count is certain for $d=0$, and has probability
at most $0.3$ for $d>0$. This is a uniform operator bound
on the latter subspace. Repeated clean zero tests, using fresh
work, give the width-equals-hole-count projector in the clean
block. Each compressed count test commutes with the name
action. This test works on either axis by switching between
the two injection representations. Use it on the child
source sides at input. On parent output use it on both sides
with $h=a$. All counts here can be supplied by rank controls.

After the input tests, fixing the type labels of the two
source children and global target gives exactly the child
encoded space. Indeed the only possible internal type in
child $i$ is $\omega_i$ when its marked source width is
$l_i$. The target subsets are retained freely, as in the
original restriction to the two source groups. Thus the
whole space with these labels, even on entangled multiplicities,
is the image of $V_\mathrm c$. Likewise on output the two
minimal-width tests force both marked types equal to
$(a,\omega)$ when the target type is $(a,\omega)$, since
both must have the same internal type. The child source
labels on output can still be used for the analysis because
every full block intertwines both source subgroups.

Implement all $0\le q\le Q$ in a signed sum, keeping their
different output ranks $a=b-q$. For branches on which $a$
or $l_i$ do not meet the required size cutoffs simply use
zero. The ideal tests leave only the correct $q$ on each
promised sector. Keep $l_i$ until the end. Equation (3) gives
a positive operator with a constant lower bound after the
two encodings are canceled. Hence the polar of the assembled
block on the promised sector is exactly $V V_\mathrm c^\dagger$.
The scale cost of including all $q$ is polynomial in $Q+1$.
Use singular value transformation with an inverse-polylogarithmic
threshold. For precision, compare ideal blocked operations on
the reducing subspace of fixed two child source types and
global target type, retaining the classical $l_i$ registers.
The input width tests and output target test are global-gap
tests even on unwanted branches. In a correct branch the
restoration blocks and their adjoints need the bounds of
(8) only at the fixed child types. Their intermediate
active diagrams automatically satisfy the stated containment.
All ideal projections and the amplified steps reduce these
symmetries. Approximate each to sufficiently small inverse
polynomial error and telescope over the polynomially many
calls. The polar takes only polylogarithmically many calls
at this threshold. No recursive invocation of a child circuit
appears in these tests.

**Erase the child widths.** In the parent encoded vector let
$h_i$ count its missing source names in child $i$. On the fixed
child types $h_i\le l_i$, and $d_i=l_i-h_i$ lies in $[0,Q]$
by the sum of the two counts. Apply (8) to this color class
on the parent word. The free occupation count has support at
most $Q$, and its compression has spectrum within $1/10$ of
$d_i h_i/n_i$ by (8) and the local bounds. Here $h_i$ is
known and adjacent estimates differ by at least $0.9$.
Encode the truncated count as an observable at scale $Q+1$
and use ordinary coherent phase estimation with median
amplification and reversal, to read the integer $d_i$ with
inverse polynomial error. This works without distinguishing
its active types, since the readout is constant across them.
Clear $l_i$ against $h_i+d_i$ and undo the readout on the
parent register alone. This operation is needed only on the
ideal parent image. It also removes the need for any separate
LR basis convention.

## 5. Getting the local promises on a whole tree

Take a uniformly shuffled source alphabet, keeping the
permutation in superposition, and a public tree of halves.
At the end undo the permutation using the natural action
on the source masks and the remaining permutation. The
desired map (1) intertwines this action, so the randomization
can be unprepared. The nested source shape projectors commute
because each is central on its group. By averaging the
random source relabeling, failure of any of the required
tree conditions on a given global type has squared operator
norm after preparation equal to its normalized trace on
that type. A union bound suffices. In the following estimates
write $n_0$ for the root size.

To bound this trace, enlarge $[\gamma]$ to
$\operatorname{Ind}_{S_a\times S_t}^{S_{n_0}}
(\mathbf1\boxtimes[\omega])$, where $a,t$ are the root values.
The dimension ratio is $C_\gamma=O(1)$ and the former is
an invariant summand. In the larger representation a block
of size $m$ sees a uniform sample of $b$ symmetric letters
and $u=m-b$ tail letters. Conditional on these counts, its
normalized type law is obtained by restricting $\omega$ to
the $u$ letters with normalized trace, then inducing the
result $\mu$ with a row of size $b$. This is the ordinary
decomposition of the mask basis by the number of mask entries
in the block. The count estimates can be coupled on a split
of a parent into two children because the **total** mask
count on each child commutes with the child type projectors.
For the parent type one only needs its width at least the
total $b$ in the parent block. This lower bound holds on
the entire sector of a given parent mask count, so it does
not require simultaneously reading child mask counts and
the parent type.

For all blocks above a sufficiently large polylogarithmic
leaf threshold, $u\le 10^{-3}m$ except with probability
$\exp(-\Omega(m))$ by hypergeometric sampling. If the block
type is $(b+d,\rho)$ then $\rho\subseteq\mu$ by interlacing
and the probability of a particular $d$ is at most
$$
 \frac{\binom m{b+d}}{\binom mb}
       \sum_{\rho\subseteq\mu,\ |\rho|=u-d}\frac{f^\rho}{f^\mu}
 \le (u/b)^d .
$$
Indeed the induction dimension is $\binom mb f^\mu$, the
top shape has dimension at most $\binom m{b+d} f^\rho$,
and the last sum is bounded by one by ordinary branching.
At a split the two child widths sum to at least the parent
width by LR containment in the dominant sum. An excess
larger than $Q$ requires child width sum larger than the
parent mask count by more than $Q$, controlled by these
two tails. Thus $Q=C_2 L$ with a sufficiently large constant
bounds all excesses with the required error.

Here is a width and height estimate for $\rho$ valid even
on smaller blocks. For $v\le u$, a type $\mu$ of width
at least $v$ has normalized trace of symmetrization on $v$
letters at least $1/\binom uv$. Indeed remove any horizontal
$v$-strip and compare dimensions by induction and Pieri.
Taking traces on $\omega$ bounds the probability of
$\mu_1\ge v$ by $\binom uv z_v$, where $z_v$ is the chance
of a symmetric prefix of length $v$ on $\omega$. Use the
[positive hook sum](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
at any integer $p\ge\omega_1$, valid below $t$ by the rational
identity there. It gives
$$
             z_v\le\frac{(p)_v}{(t)_v}
                       \prod_i\frac{p+i}{p+i-\omega_i}.
$$
With $p=\lceil2\omega_1+2t/v\rceil$ the product is at most
$e^v$ by summing logs. Also $(t)_v\ge(t/e)^v$.
Transposition gives the identical height estimate.
If $t=0$ no estimate is needed. For $t>0$ a union bound on
subsets in sampling gives
$u\le C_3(mt/n_0+L)$ with exponentially small exception.
If $mt/n_0<L$, cap both tail dimensions by $O(L)$ directly.
Otherwise the bound above using $\binom uv\le(eu/v)^v$ makes
the failure probability at most $2^{-v}$ on each axis for
$$
  v=\left\lceil C_4\left(L+\sqrt m+
                        m L^C/\sqrt{n_0}\right)\right\rceil ,
$$
with sufficiently large constants. When $v>u$ the failure
event is empty. This proves the required bounds with
$W=O(L+\sqrt m(1+L^C))$ at a node of size $m$ and its
children. Choose the leaf threshold a sufficiently large
fixed power of $L$ times a constant to ensure the smallness
condition in §1 at every merge.

At polylogarithmic leaves use the ordinary polynomial
Young transform, then the positive Pieri embeddings on both
axes with the tail inverse Young transform to implement (1).
The sign is fixed by the positive symmetric suffix on the
two sides. These operations may use the
[strip stream](../induction/batched-induction.md) and ordinary
one-letter induction on polynomially small blocks. The sum
of padded sizes on a level is $O(n_0)$ and there are logarithmically
many levels. Each merge costs $\widetilde O(m)$, including
the masks and sorted target routing. Since the ideal encoders
retain the source subgroup actions, the promises proved on
the original nested type projectors apply to the successive
ideal inputs. Telescope the clean errors there and bound
the discarded part by twice its norm. This gives the proposed
$\widetilde O(n_0)$ gate bound.

## 6. Physical replacement on near-maximal hole columns

There is a direct application to the [signed gate](merge-flow.md)
at $p=k=n$. After parity twist let $h$ be the input hole
count, $\lambda$ the internal permutation type, and $\alpha,\beta$
the two marked types. Suppose
$$
 \begin{aligned}
  t=n-h&\le 10^{-5}n,\qquad
  \lambda_1,\lambda'_1\le\sqrt n\,L^C,\\
  \max(\alpha_1,\beta_1)&\le h+Q_*,\qquad
  Q_*\ge1,\quad Q_*=\mathrm{poly}(L).
 \end{aligned}                                                  \tag{9}
$$
These assumptions imply both marked widths are between $h$ and
$h+Q_*$. The range of $h$ itself can be linear in $n$. The
following proposed circuit is quasilinear on all these columns,
including superpositions of the input ranks. The output has
**no** rank restriction.

For $u\ge n$ pad the matching with $u$ unused names on each
side. Denote this isometry by $J_u$. Keep $t$ active edges
and let $P_u$ impose first row exactly $u+h$ on both axes
of the enlarged alphabet. Its block costs $\widetilde O(n+u)$
gates by the zero occupation tests in §4. Let $W_u$ be the
polar of $P_u J_u$. On the given channel,
$$
 J_u^\dagger P_u J_u=g_\alpha(u) g_\beta(u) I,\qquad
 g_\alpha(u)=\frac{\prod_{x\in\alpha/\lambda}(u+h-c_x)}
                        {(u+h)_h C_{(u+h,\lambda)}}.             \tag{10}
$$
This is exactly the [mask Gram](merge-fixed.md#2-gram-of-the-mask-intertwiner).
For clarity, in the induced module at a fixed internal $\lambda$
on one axis, the first-row projector selects $(u+h,\lambda)$
with symmetric prefix $u+h$. There is only the single compatible
shape by horizontal interlacing and size. To compress to the
original masks, take two masks that differ by exchanging $d$
old slots with $d$ holes. If $J$ is the isometric insertion
of the fixed-mask $[\lambda]$ after that symmetric prefix into
$[(u+h,\lambda)]$, the overlaps of its permuted copies are
the mask Gram of the cited calculation. There is an additional
normalization when projecting from the induced module: the
fixed-mask coefficient in the normalized Pieri embedding has
square
$$
      \frac{f^{(u+h,\lambda)}}{\binom{n+u}{t} f^\lambda}
      =\frac1{C_{(u+h,\lambda)}} .
$$
This gives (10). There is a simpler way to evaluate the
single-axis ratio. Write $\alpha=(h+q,\eta)$ so that
$\eta\subseteq\lambda$ with $|\lambda/\eta|=q$. Cancel the
first row in the content product and shift each lower box
content by one. The result is
$$
   g_\alpha(u)=
    \frac{(u)_q}{\prod_{x\in\lambda/\eta}(u+h+1-c_x)} .         \tag{11}
$$
In particular only the excess over the supplied symmetric
row length matters, even when the tail has linear size.

For $u=n$, follow $W_n$ by the inverse of the peel (1) on
$2n$ letters with first row $n+h$. This gives exactly the
desired physical output before undoing parity. Indeed
$E_{n+h}^\dagger J_n$ in physical permutations sends a
matching to the uniform completion on its remaining letters.
In the compressed ordinary orbits this is a positive scalar
times the [forward incidence column](merge-flow.md#2-orthogonalize-by-degree).
Projection onto total shape $(n+h,\lambda)$ keeps precisely
its highest degree. The same projection is implemented before
the inverse peel by the two minimal-width tests. The factors
from (1) and (11) are positive scalars on each channel, so
the polar has precisely the required signs.

For the maximal case $\alpha_1=\beta_1=h$ no projections
are needed. The zero uniform annihilation equations on the
old alphabet remain zero when unused names are added. For
growing $Q_*$ direct projection from $J_n$ can lose too
much amplitude. Use the following path instead.

Embed all intermediate registers by further padding to a common
largest size $n+U$, with $U=4nQ_*$. The ranges of $P_u$ with
this embedding are nested as $u$ increases: the kernel of
erasing one name with uniform coefficients on each side is
preserved by extension by zero. By (8) this kernel is exactly
the minimal-width condition when the hole count dominates.
Hence for $n\le v\le u$,
$$
 W_v^\dagger W_u=
 \sqrt{\frac{g_\alpha(v)g_\beta(v)}
             {g_\alpha(u)g_\beta(u)}}\,I .                     \tag{12}
$$
The required range projectors for $W_u$ cost a scan up to
logarithms, independently of earlier transitions. Require
names outside $n+u$ unused, impose $P_u$, and impose the
trivial representation on both ordinary $u$-sets by uniform
averages of their actions. On a chosen triple
$\alpha,\beta,\lambda$ this gives exactly the image of $W_u$:
the two marked carriers each occur once in the ordinary
invariants of $(u+h,\lambda)$ by Pieri. The operators preserve
the marked actions and the internal type, since the latter is
the central projector on the ordered active slots, commuting
with axis relabelings. Padding also preserves that type.

For a lower bound compare the $q$ factors in (11) at $u=U$.
Each is at least $(U+1-Q_*)/(U+n)$, so their product
is bounded below by a constant. Also (11) gives
$$
 \frac{d}{du}\log g_\alpha(u)\le
 \frac{Q_*}{u+1-Q_*}.
$$
Take steps down from $U$ to $n$ of size at most $n/(4Q_*)$.
All singular values in (12) and those of the initial $P_U J_U$
are bounded below by absolute constants. If $n<8Q_*$ use
polynomial simulation instead. There are $O(Q_*^2)$ steps.
For each use the polar of the product of the two successive
range projectors. By (12) this sends $W_u$ to $W_v$ with
positive phase exactly. Each range test is built directly,
so the costs add. The final $W_n$ has the same rank label
as the input in its number of missing names. Erase $h$ there,
then use the inverse peel coherently over its promised range.
Standard clean-error telescoping gives the proposed bound.

## 7. Finite checks and scope

The [reference calculations](../../../experiments/merge_peel.py)
and [tests](../../../tests/test_merge_peel.py) compare both
sides of (3) on actual Young representations, including two
copies of the $(2,1),(2,1)$ restriction of $(3,2,1)$.
The two eigenvalues of the projected weight in this case
are $1/2$ and $5/6$, each on four dimensions. Thus the
polar is useful even in this small example. Further tests
check the mixed-color projection ratio, the signed spin
transfer, all one-name erasure eigenvalues on small
injections, and the padded Gram and overlap directly on
ordered pairs of injections. The small examples test
identities outside the conservative asymptotic thresholds.
They do not simulate the full recursive circuit.

The small tail fraction in §2, both tail dimension bounds
in §3, and the polylogarithmic excess in §6 are substantive
limitations of these estimates. The thresholds have large
constants. An unrestricted physical signed replacement at
balance still needs a way through the intermediate ranks.
