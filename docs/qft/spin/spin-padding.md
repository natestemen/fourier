# Spin padding, a regular realization, and the cost of one leaf

The [joint readout follow-up](blade-correction.md) reduces the
accuracy requirement to constant average error, even with a
single vacuum weight bit as the only report. See also the
[point-degree bound](blade-joint.md) and the
[rectangular induction route](blade-group.md).

15 December 2026. Consider the covariant Majoranas and complementary
projective map of [the staircase factorization](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls).
There are three different conclusions.

* The staircase width bound for that map is necessary. The longest
  hook of the ordinary input already forces it, without any spin
  multiplicity calculation.
* One can remove the staircase **entirely**. On the ordinary Fourier
  register and a body spin, the complementary projective embedding
  and the whole one-sided hook coupling each use **three** coherent
  Clifford mask calls plus $\widetilde O(n)$ gates. This construction
  works on every Young input using a single fixed second tableau.
* The new mask call is an unresolved primitive. Each generator has
  a candidate quasilinear circuit, but a literal replication of the
  staircase packet recursion on this representation has a linear
  packet-size obstruction. Sections 4 and 5 specify the models.

## 1. Exact necessity of the longest hook

For $\lambda\vdash n$ put $h=\lambda_1+\ell(\lambda)-1$.
Suppose the projective embedding of (12) in the staircase note
exists for the first $n$ letters in $[\Delta_k]$ with arbitrary
trivial workspace. Here $n$ is even. Tensoring it by the basic
spin and swapping as in that note gives an ordinary embedding of
$$
   [\lambda]\otimes\bigoplus_{r=0}^n \bigwedge^r\mathbb C^n
    \quad\text{into}\quad [\Delta_k]\downarrow S_n\otimes I .
$$
Restrict to $S_h$. Both factors of the source contain the longest
hook $(\lambda_1,1^{\ell(\lambda)-1})$. For the first this is
ordinary branching. For the second, take the exterior power of
degree $\ell(\lambda)-1$ of the zero-sum space of the first
$h$ letters. The matched real modules have an invariant Bell line.
The target can contain the trivial $S_h$ type only if $k\ge h$.
Together with [the sufficient fit condition](spin-phase.md#the-exact-weighting-that-would-repair-the-gram)
this identifies the exact threshold within the size and parity
conventions there, with trivial workspace allowed. In particular
the single row forces quadratic staircase area.

Even a coupling for just $H_r=(n-r,1^r)$, without a projective
embedding, needs
$$
   k\ \ge\ \max\{|\lambda\cap H_r|,|\lambda'\cap H_r|\},
  \qquad |\lambda\cap H_r|=\min(\lambda_1,n-r)+
                                  \min(\ell(\lambda)-1,r).
$$
For the first intersection restrict to its size and match the
common subdiagram to obtain trivial type. For the second, tensor
the first input with the sign character and use the sign type
of the original output, which requires that many rows. For
a single row and a balanced hook the bound is still linear in
$n$ on the width. A circuit aiming at a clean isometry into this
support cannot approximate a missing invariant direction to
error below one. This is a support test on the stated interface,
not a general space lower bound.

## 2. Replace the staircase by a regular carrier

Take $n=2m$, $d=2^m$, and standard Hermitian Jordan–Wigner
Majoranas $\gamma_j$ on $m$ qubits. Write $S(g)$ for a unitary
lift permuting the axes, and $\widehat h=F_n|h\rangle$ in the
real Young basis. The group label in $\widehat h$ is **hidden**.
Use the left action $R(g)|\widehat h\rangle=|\widehat{gh}\rangle$,
trivial on a body spin $A$. Define on this physical space
$$
    C_i|\widehat h\rangle|a\rangle=
          |\widehat h\rangle\,\gamma_{h^{-1}(i)}|a\rangle .
                                                               \tag{1}
$$
These are Clifford generators and $R(g)C_iR(g)^\dagger=C_{g(i)}$.
On the $h$ block the implicit axes equal
$S(h)^\dagger\gamma_i S(h)$. Thus the implicit spin lift
$S_A(g)$ acts there by $S(h)^\dagger S(g)S(h)$.
The notation $T_{\rm phys}(g)=S_A(g)^\dagger R(g)$ includes
the identity on this implicit spin factor.

The one new primitive is the following selected product, for a
coherent mask $L$ and in increasing order of indices:
$$
 {\cal M}:\ |L,\widehat h,a\rangle\ \longmapsto\
            |L,\widehat h\rangle\, C_L(h)|a\rangle,\quad
 C_L(h)=\prod_{i\in L}\gamma_{h^{-1}(i)} .
                                                               \tag{2}
$$
One $C_i$ costs $\widetilde O(n)$ by swapping the two Young
indices, using the [single point split](../reductions/point-hook.md#1-one-hidden-image-in-full)
to read $h^{-1}(i)$, applying the corresponding body Majorana
and reversing the split and swap. A scan or prefix
parity over the body suffices for that Majorana. This uses
the single-induction proposal. Applying all leaves separately
can cost $\widetilde O(n^2)$. A mask of bounded weight $s$
costs $\widetilde O(n(1+s))$ by sorting. The full volume is
permutation sign times $\gamma_{[n]}$, so signed tableau
transposition gives the same bound for masks missing at most
$s$ positions, including the computable exterior reordering sign.

### Three calls consume a mask

Prepare a Bell pair $\Phi_d$ in two fresh spins. The first
call writes
$$
   |L\rangle\longmapsto |L\rangle\,|B_L(h)\rangle,\qquad
   |B_L(h)\rangle=\operatorname{vec}(C_L(h))/\sqrt d ,
$$
where vectorization uses the row index first. To erase $L$,
apply the following operation in a Walsh sandwich on the original
label register. On the Walsh variable $q$ use the two remaining
calls, one on each spin, to apply $C_q(h)\otimes\overline{C_q(h)}$.
Conjugation has eigenvalue
$$
  (-1)^{|q||L|+q\cdot L}=(-1)^{q\cdot b(L)},\qquad
            b(L)=L+(|L|\bmod 2)\mathbf1
$$
on $B_L(h)$. Before the Walsh sandwich replace the original $L$
by $b(L)$, an involution at even $n$. The sandwich XORs exactly
$b(L)$ and clears that register. There is no copy of the unknown
permutation or of the address left over.

The conjugate selector also costs one ordinary call. Complex
conjugation negates the even axes and fixes the odd ones. Conjugate
the target by the known blade $\gamma_{b(E)}$ for $E$ the even
axes. Its signs on the generators give precisely this pattern,
including when their order is permuted by $h$.

Let $B|L\rangle=\operatorname{vec}(\gamma_L)/\sqrt d$.
The [explicit Bell conversion](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls)
implements $B$ and $B^\dagger$ in quasilinear cost. On each
hidden block our three-call isometry is
$$
        |L\rangle\mapsto |B_L(h)\rangle
         =(S(h)^\dagger\otimes\overline{S(h)}^\dagger)B|L\rangle.
                                                               \tag{3}
$$
Precompose with $B^\dagger$ to implement the simultaneous
inverse spin actions, or postcompose with $B^\dagger$ to obtain
the signed exterior action of $h^{-1}$ on every grade.

## 3. The complementary embedding and the ordinary coupling

Embed $v\in[\lambda]$ by $Jv=|\lambda,v,Q_0\rangle$ using a
fixed row-reading right tableau. It obeys $J\rho_\lambda(g)=R(g)J$.
Write $Jv=\sum_h f_v(h)|\widehat h\rangle$, so that
$f_{\rho_\lambda(g)v}(gh)=f_v(h)$. Keep any fixed unit spinor
$c$ and an arbitrary conjugate spin input $w$. Use (3) with
$B^\dagger$ on the input pair $c,w$ to give
$$
 E_\lambda(v\otimes w)=
  \sum_h f_v(h)|\widehat h\rangle\,
           S(h)^\dagger c\otimes \overline{S(h)}^\dagger w .
                                                               \tag{4}
$$
The first spin is physical, the other is work. This is isometric
because it is a controlled unitary after a fixed isometry.
To see the projective law, set $S(g)S(h)=zS(gh)$ with $|z|=1$.
On the block translated to $gh$, the physical factor of
$T_{\rm phys}(g)$ sends $S(h)^\dagger c$ to
$\overline z\, S(gh)^\dagger c$. On the input side
$\overline{S(gh)}^\dagger\overline{S(g)}w
=\overline z\,\overline{S(h)}^\dagger w$. Thus
$$
 E_\lambda(\rho_\lambda(g)\otimes\overline{S(g)})=
        (T_{\rm phys}(g)\otimes I_{\rm work})E_\lambda .
$$
This proves the requested complementary relation without
enumerating a shifted type or preparing skew multiplicities.

For the ordinary coupling one can skip the subsequent spin
swap entirely. Given $v$ and an exterior vector $u$, use the
same $J$ and (3), now directly on $u$ in the subset basis.
The result is
$$
     \sum_h f_v(h)|\widehat h\rangle\,
                 B\left(\bigoplus_r\bigwedge^r P_{h^{-1}}\right)u .
                                                               \tag{5}
$$
A simultaneous $g$ on $v,u$ just left-translates the Fourier
register. Its shape and first tableau are already the output
carrier. The right index and two spins are the copy encoding.
This consumes $u$ and works for every shape. The harmonic
padding of a family to one large fixed pair is unnecessary.

Each of (4) and (5) uses three mask calls, their adjoints on
reversal and $\widetilde O(n)$ other gates. If $M(n,\delta)$
charges (2), the [signed orbit reduction](../reductions/phase-branches.md#5-one-signed-wedge-per-bit-with-no-tableau-sampler)
gives the full transform through
$12(\lceil\log_2 n\rceil-1)M(n,\delta)+\widetilde O(n)$
at even size, and by padding to the next even size for odd
inputs. Use $\delta$ a sufficiently small constant times
$\epsilon/\log(2n)$ and budget the other operations by a gate
hybrid. The three-call reduction is an exact identity. It does
not yield a quasilinear mask circuit. In fact (2) with just
$L=E$ and its inverse gives the alternating parity via the
Clifford commutator with the explicit $\gamma_E$.

## 4. Why a fixed small body packet cannot implement even one leaf

Allow **any fixed isometric encoding** $V$ of the body spin into
an active packet $R$ of $p$ qubits and an arbitrary idle system
$B'$. A leaf for $C_n$ may act arbitrarily on $R$, the Fourier
register and fresh work. It must leave $B'$ untouched and return
the same encoding with clean error $\epsilon$ on the entire leaf
domain. For $0\le\epsilon<1$ this requires
$$
       2p \ \ge\ n[1-H_2(\epsilon^2/4)] ,                     \tag{6}
$$
where $H_2$ is the binary entropy in bits. The same bound holds
for the packet chosen in any immutable Fourier sector containing
the trivial label that is invariant under the ideal leaf.
This allows arbitrary redundancy in the body embedding. It
excludes joint encodings of the Fourier and body data.

Test the trivial Fourier label and a body maximally entangled
with an inaccessible reference. Before encoding the output is
$$
      \frac1{\sqrt n}\sum_{i=1}^n |\xi_i\rangle\,
                   \operatorname{vec}(\gamma_i)/\sqrt d,\qquad
 |\xi_i\rangle=\frac1{\sqrt{(n-1)!}}
             \sum_{h:\ h(i)=n}|\widehat h\rangle .              \tag{7}
$$
The $\xi_i$ are orthonormal. The vectorized generators are
also orthogonal, so every $\xi_i$ belongs to the trivial
input's sector when it is invariant. Crucially, on the entire
subspace $|\xi_i\rangle\otimes A$ the leaf just acts by
$\gamma_i$ on $A$.

Let $U$ be the physical encoded leaf. In the active packet
take the block $K_i=\langle\xi_i,0|U|\xi_i,0\rangle$ with zero
fresh scratch on both sides. It is a contraction. Put
$D_i=(K_i+K_i^\dagger)/2$ and omit tensor identities on $B'$.
Comparing on a maximally entangled body input, the real overlap
with the ideal output gives
$$
         u_i=\frac1d\operatorname{Tr}(V^\dagger D_i V\gamma_i)
                    \ge 1-\epsilon^2/2 .
$$
Now encode uniform independent bits $y=b(L)$ as
$\operatorname{vec}(V\gamma_L)/\sqrt d$, discarding $B'$.
Give the decoder $R$ and the entire reference. The Hermitian
contraction $D_i\otimes\overline{\gamma_i}$ has expectation
$(-1)^{y_i}u_i$, since conjugating $\gamma_i$ by $\gamma_L$
gives exactly this sign. Its two effects $(I\pm
D_i\otimes\overline{\gamma_i})/2$ recover bit $i$ with error
$(1-u_i)/2$.

Apply the entropy argument for [quantum random access codes](https://arxiv.org/abs/quant-ph/9904093).
Independence and the mutual information chain rule bound the
information in the retained systems from below by the sum of
the per-bit informations, hence at least
$\sum_i[1-H_2((1-u_i)/2)]$ by data processing and binary decoding.
The reference is maximally mixed independently of the message.
Adding $R$ increases information by at most $2p$ bits, since
both conditional entropies of $R$ in the chain rule lie
between $-p$ and $p$. This proves (6).

If a Fourier sector projector $P$ containing the trivial input
is preserved only by the implementing circuit, (7) still gives
$\sum_i\|(I-P)\xi_i\|^2/n\le\epsilon^2$. In the preceding argument
use the packet in that sector and the block of $PUP$ on $\xi_i$.
The two sectors are orthogonal and the omitted real overlap
is at most $\|(I-P)\xi_i\|^2$ in absolute value. Equivalently
take overlaps in the decoded body coordinates if each sector
uses its own fixed encoding. Thus the average bit error is
at most $3\epsilon^2/4$. Concavity gives (6) with $3\epsilon^2/4$
in place of $\epsilon^2/4$ for $\epsilon<\sqrt{2/3}$.

## 5. A bound even for the trivial input alone

Now require the same isometrically encoded leaf only on the
trivial Fourier input. Require that it be repeatable, returning
the same encoding to error $\epsilon$ with arbitrary references.
No other pre-shared work with the idle subsystem is available.
The entropy argument of §4 used a full basis change. For this
more general interface, for every positive integer $t$ with
$t\epsilon<1$ one has
$$
  2p\ \ge\ n-1-n\log_2(1+e^{-2t/n})
                          +\log_2(1-t^2\epsilon^2).            \tag{8}
$$
For example $t=\lceil n\log n\rceil$ and $t\epsilon\le1/2$
give $p\ge n/2-O(1)$. For $t=n$ and $n\epsilon\le1/2$ the
bound is already linear.

Use $t$ fresh trivial Fourier registers, each once, on the same
encoded half of a Bell pair. The encoded ideal output is within
$t\epsilon$ of the actual one by telescoping. Across all
Fourier registers and leaf scratch versus the encoded body
and reference, the actual vector has Schmidt rank at most
$2^{2p}$. Indeed the total circuit on $R$ and the fresh
registers expands in just $(\dim R)^2$ matrix units on $R$.
The initial body and reference are independent of the fresh
registers.

By (7), the ideal squared Schmidt coefficients are the endpoint
probabilities of the $t$-step walk on binary words starting at
zero and toggling a uniform coordinate at each step. Different
sequences of $i$ give orthogonal Fourier records. Their Clifford
products agree up to sign when the parity words agree and are
Hilbert–Schmidt orthogonal otherwise. Encoding the body preserves
this orthogonality. Walsh inversion bounds the largest probability by
$$
 2^{-n}\sum_{j=0}^n\binom nj|1-2j/n|^t
       \ \le\ 2^{1-n}(1+e^{-2t/n})^n ,
$$
by symmetry about $n/2$ and $1-x\le e^{-x}$. The support of
the actual Schmidt vectors must capture at least
$1-t^2\epsilon^2$ ideal mass. Multiplying the rank cap by the
largest probability proves (8).

Consequently a strategy that implements each leaf cleanly in
this fixed reusable body encoding must spend linear body
access per leaf at high accuracy. A bounded-arity circuit for
a standalone leaf must touch that many encoded qubits since
the others would be an idle subsystem. These arguments permit
joint algorithms for an entire mask, changes of encoding that
depend on the quantum Fourier data, and different representations
of the complementary projective action. They do not imply a
superlinear gate lower bound for (2) or the full QFT.

[Dense checks](../../../tests/test_spin_padding.py) use the
[regular reference](../../../experiments/spin_padding.py) to verify the
point leaf by induction, the signed mask conversion including
Walsh cleanup, both intertwiners in arbitrary input shapes at
sizes two and four, the hook intersections, and the random-walk
bound. Dense matrices only check the algebra.

## 6. A single fixed blade and its relation to the alternating phase

There is a shorter full-transform reduction when only the fixed
regular blade $C_E$ is available. At even $n$ put
$b=\lceil\log_2 n\rceil$. Then, in addition to quasilinear gates,

* reading the whole hidden permutation takes $b$ fixed blade calls,
  optimal up to a constant in the shape model below,
* the full Young QFT takes $8b$ fixed blade calls, and
* synthesizing that fixed blade from the alternating phase $D$
  takes $\Theta(\log n)$ phase calls in the shape model below,
  although $D$ itself takes just two blade calls.

The full variable mask (2) also reduces to **two fixed blade
calls and one terminal point leaf**. For arbitrary $L$ remove
its parity by toggling point $n$ when odd. Express the resulting
even mask as $P_0 E\oplus P_1 E$ by the path construction below.
Both $P_i$ are adjacent matchings and preserve the order of
the selected even points. Two conjugated fixed calls therefore
apply the blades of those two sets. For any masks $X,Y$,
$$
 C_X C_Y=(-1)^{\#\{(x,y)\in X\times Y:x>y\}} C_{X\oplus Y}.
$$
Compute this sign by prefix counts on the known masks.
Right-multiply by $C_n$ on the odd branch to undo the toggle.
No further sign occurs since the toggled entry is last. A
controlled terminal leaf uses one point split and its inverse,
controlling only the addressed Majorana. This constant-call
conversion uses the candidate single-induction cost bound.

For the first claim, give adjacent pair $2i+1,2i+2$ the
complementary binary codes $i,2^b-1-i$, $0\le i<n/2$.
Each column $A_j$ is a matching-layer translate of $E$.
The matching preserves the order of the selected points, so
conjugation by that left action implements $C_{A_j}$ with
no extra permutation sign. Apply it to half a fresh Bell pair
and use $B^\dagger$. The result is the sorted set $h^{-1} A_j$
times the sorting sign of its preimages. Do this for every
column. At position $x$ the resulting bits give the code of
$h(x)$. Decode $h$ and uncompute the sorted sets, then remove
the product of the sorting signs by inversion counts using
the now explicit $h$. Everything is reversible. Thus one obtains
$|\widehat h\rangle|0\rangle\mapsto|\widehat h\rangle|h\rangle$,
with no residual phase.

Start the hidden register at the trivial Young label. Read $h$,
use it to change the input $x$ to $h^{-1}x$, and erase $h$ by
the inverse read. This is the [one-sided regular isometry](../reductions/exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase).
The four-use decoder takes $8b$ calls in all. For odd input size
append a fixed point, use the next even size and undo the
[Fourier extension](../growth/fourier-extension.md) on its image.
In both reductions an error budget of order $\epsilon/b$
per blade suffices. No controlled fixed blade is needed.

### The full QFT can forget the blade phase

There is a weaker target with the **same** $8b$ call count.
Suppose a unitary on fresh auxiliary data implements just
$$
       |\widehat h,0\rangle\ \longmapsto\
           |\widehat h\rangle |h^{-1}E\rangle |z_h\rangle
                                                               \tag{9}
$$
for arbitrary unit vectors $z_h$, including arbitrary phases.
Keep all these records. Conjugating the call by each matching
and decoding the $b$ columns gives a map $A$ with output
$|\widehat h,h\rangle|Z_h\rangle$. If $T$ uses the explicit
$h$ only to replace $x$ by $h^{-1}x$, then
$$
 A^\dagger T A\,|\widehat h,0,x\rangle
             =|\widehat h,0,h^{-1}x\rangle.
$$
Thus the one-sided isometry and its four-use decoder have
exactly the previous cost. The calls and inverses need only be
accurate on the input and image promises, respectively. In
particular a fixed blade on one half of a Bell pair suffices
up to an arbitrary $h$-dependent phase. A channel that discards
its environment would not provide the required inverse.

The distinction matters for the projective embedding. In (3)
the original mask is consumed in a coherent superposition.
Uncontrolled phases depending on the mask and $h$ need not
cancel there. The phase-insensitive target (9) avoids that
stronger requirement for the full QFT.

### Average accuracy can suffice if the hidden label is preserved

There is a further relaxation for this decoder. Assume the
candidate call is exactly block diagonal in $|\widehat h\rangle$,
acting by an arbitrary unitary on fresh records in each block.
Let $p_h$ be the probability that the decoded subset is wrong
on a fresh call, and let $\bar p$ be its uniform average over
$h$. No measurement is made. Then the four-use decoder has
clean error at most
$$
                        8\sqrt{b\bar p}
$$
in addition to implementation errors. In particular this
criterion allows a small set of permutations to fail completely.

Each matched translate sees a uniform hidden label on average.
For given $h$ let $q_h$ be the probability of at least one
wrong column. Since all work is retained, the union bound gives
$\mathbb E_h q_h\le b\bar p$. On correct records $T$ is the
desired $h^{-1}$ action. On the remaining orthogonal part
its difference from that action has norm at most two. After
unreading, the error in block $h$ is at most $2\sqrt{q_h}$
uniformly over the input and any reference. The initial hidden
register of each forward one-sided pass is the trivial label,
so orthogonality of the preserved blocks gives the root mean
square bound $2\sqrt{b\bar p}$. Unitarity gives the same bound
for the inverse on the ideal image. Four passes prove the claim.

For a block diagonal candidate spin unitary $U_h$ on the body,
the relevant success probability using a Bell input is just
$$
 1-p_h=\left|d^{-1}\operatorname{Tr}
                      (\gamma_{h^{-1}E}^\dagger U_h)\right|^2 ,
$$
with the subset sorted. This gives a concrete phase-independent
trace criterion. Exact preservation of the hidden label by the
comparison operation matters. Mere average column accuracy of
an arbitrary circuit is insufficient. A reflection negating
one uniform superposition changes each individual column by
only $2/\sqrt{n!}$ while changing that superposition by two.

### Upper bound in the reverse direction, at the same even size

Take $n\ge6$ even. Keep the same code. For a fixed column $A_j$
read a relative binary word with entries
$$
     y_{j,x}=\mathbf1_{h(x)\in A_j}+\mathbf1_{h(1)\in A_j}
                          \pmod 2 .
$$
In a Walsh sandwich on slots $2,\ldots,n$, form the mask $J$
on those slots and put its parity in slot one. Then $|J|$ is
even. Its phase $(-1)^{|A_j\cap hJ|}$ supplies exactly the Walsh
character of the wanted word. Every even $J$ is the XOR of two
adjacent-matching translates of $E$. Indeed expand $J$ in the
edge indicators of a path by prefix parity, and separate the
edges into the even and odd matchings. Each selected swap toggles
its two endpoints in $E$. The two base copies of $E$ cancel.
Thus two conjugates of $D$ suffice per relative word.

The top bit is already the relative word for $E$. Also read
the relative words for $(12)E$ and $(23)E$. XOR each with
the top bit to get the indicators of $h^{-1}\{1,2\}$ and
$h^{-1}\{2,3\}$, each up to complementation. Select weight
two in each case, unambiguous since $n>4$. Their intersection
is the singleton $h^{-1}(2)$. At this position the code of
the image is known, fixing the complement choice in every
original column. Now compute $h$, apply any requested blade by
a sorted address permutation and a signed Pauli product, and
undo the reads. The count is $4b+8$ fixed phase calls including
erasure, with quasilinear other work. This works even for (2).
Using just the first half as the read in the preceding decoder
also gives a direct $(16b+32)$-call QFT reduction at the same
even size without adjoining a point.

For (9) alone, use only the three relative words for $E$,
$(12)E$ and $(23)E$. The same intersection fixes the complement
of the first word. **Six** calls to $D$ suffice, keeping the
relative words as reversible work. Conversely (9), a phase
on the parity of the returned set's intersection with $E$,
and its inverse give $D$ in **two** calls. This constant-cost
equivalence concerns the unsigned operation. The signed blade
itself has logarithmic cost below. The unsigned query can also
be made clean by copying the answer and reversing the six calls.

### Lower bound on converting a phase into a blade

Allow arbitrary shape-preserving operations on the physical
Fourier register and workspace, transposition by the sign
character, and queries to $D$ or arbitrary coherent mask parities.
A query has shape transitions supported by tensoring with the
unsigned binary word space. Indeed each mask function is a
linear combination of coefficients of the subset permutation
representation. As in the [hook-support argument](../reductions/point-hook.md#3-why-a-single-large-hook-cannot-finish-the-phase),
any reachable shape from trivial after $t$ queries lies,
up to transpose, in $t$ binary word factors. Their joint alphabet
has $2^t$ letters. Therefore the shape has height or width
at most $2^t$.

Apply the desired $C_E$ to the trivial Young label and one half
of a Bell pair. Its hidden coefficients are entries of the
signed $n/2$-subset action of $h^{-1}$, in the orthonormal
blade basis. Its entire Fourier support is on the two balanced
hooks, each with both height and width at least $n/2$.
For clean error below one, disjoint support is impossible.
Thus $t\ge\lceil\log_2(n/2)\rceil$. Conversely $C_E$ and its
inverse, interleaved with the explicit body blade $\gamma_E$
and its inverse, implement $D$ up to $(-1)^{|E|^2}$ by (1).
The asymmetric query costs do not impose a lower bound on
unrestricted gate counts.

The [additional tests](../../../tests/test_spin_padding.py) exercise the
fixed-product Bell read including signed cleanup and the
same-size even-mask anchor decoding.

### How many blades does readout need?

Keep the same free operations on a distinguished physical Fourier
register, now allowing even the variable mask (2) or its adjoint
as a query. For clean readout error $\epsilon<1$ the query count
satisfies
$$
 t\ \ge\ \frac{\log_2(n!)+\log_2(1-\epsilon^2)-2}{2n}
      =\tfrac12\log_2 n-O_\epsilon(1).                         \tag{10}
$$
Indeed every entry on the workspace of a selected blade is a
linear combination of matrix coefficients of
$W=\bigoplus_{r=0}^n\bigwedge^r\mathbb C^n$. For a fixed mask
the coefficients of the body blades are exactly the signed
subset entries of $h^{-1}$. Inversion just transposes the real
orthogonal matrices. The same support holds for adjoints and
coherent controls. Thus from the trivial shape, all reachable
shapes occur in $W^{\otimes t}$ or its sign twist by the
[tensor support argument](../reductions/point-hook.md#3-why-a-single-large-hook-cannot-finish-the-phase).
The sum of their distinct dimensions is at most $2\cdot 2^{nt}$.

On that input ideal readout produces
$\sum_h|\widehat h\rangle|h\rangle/\sqrt{n!}$. Its physical
Fourier marginal is maximally mixed, hence the squared mass on
the reachable shapes is $\sum_{\lambda\ {\rm reachable}}
d_\lambda^2/n!\le 4\cdot 2^{2nt}/n!$. It must be at least
$1-\epsilon^2$, proving (10). Together with the $b$-call
construction this gives $\Theta(\log n)$ queries for fixed error.
The restriction on free shape changes is essential. This does
not lower-bound the number of elementary gates for the QFT.
