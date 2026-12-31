# A sufficient merge on blocks of five positions

The [lower bound](../reductions/young-lookup.md) uses the freedom to
reorder positions without paying for a Young matrix. For an upper
bound there is an asymmetric use of the same freedom. We need the
standard Young index on **values**. We can choose the state on the
extra **positions** to constrain every large merge in a tree.

**Conditional reduction.** For the [one-tree construction](frame-tree.md)
it suffices to implement the two-list merge at the following cuts.
Use $m$ packets of five consecutive positions, each consisting of
four auxiliary slots followed by one data slot. Split the packets
as evenly as possible. On each group of four auxiliary slots fix the
right Young index $D$ of shape $\tau=(2,2)$, with $D$ column reading.
The left index, the alphabet of each group, the data and their joint
superposition are unrestricted. This is a promise on a subspace of
physical permutation inputs. No shape register or test is provided.

A clean $\widetilde O(m)$ implementation of this merge, with the
parameter and precision dependence in the one-tree construction, gives
a clean $\widetilde O(n)$ two-index Young transform on arbitrary inputs.
In particular **only child shapes of width and height at most $3/5$
of their size are needed** above the packets. Sections 1–3 give an
alternative sufficient condition independent of the scattering identity.
The synthesis of the promised merge is open.

## 1. Two subspaces of the same permutation register

Use labels starting at one. Write $b^\tau_{pD}=F_4^\dagger|\tau,p,D\rangle$.
For each allocation of the $5m$ letters to the $m$ singletons and
$m$ four-element sets, use increasing standardization within each set.
Take direct sums over all allocations.

* In the **physical space** $H_m$, the four-letter states are spanned
  by $b^\tau_{pD}$ over both choices of $p$.
* In the **word space** $K_m$, each four-letter subword has
  Robinson–Schensted recording tableau $D$, with either insertion
  tableau. This condition concerns just the four consecutive positions.

The dimensions agree and equal $(5m)!\,(2/4!)^m$. On physical
permutations let $L_s$ relabel the values by $s$. On RSK words put
$$
 A_s |w(P,Q)\rangle=\sum_T \rho_\lambda(s)_{T,P}|w(T,Q)\rangle ,
 \qquad
 A_s^d=D_d^\dagger A_s D_d .
$$
Here $w(P,Q)$ is inverse RSK and $D_d$ multiplies this word by
$d(P)$. Use either $d=1$ or the
[computable phase](frame-geometric.md#1-a-two-pulse-target) $d_g$
with a common parameter $g$ for one call. It is a product of phases
along a path of shapes.

$H_m$ is invariant under $L_s$, since value relabeling gives local
left actions and a new allocation. $K_m$ is invariant under $A_s^d$
because the recording of any interval of positions is determined by
$Q$. In the inverse word this is restriction to an interval of values,
which preserves Knuth equivalence. See the
[column-pair argument](../reductions/endpoint-pair.md#1-a-word-to-word-target)
and [Knuth equivalence](https://math.berkeley.edu/~corteel/MATH249/08.0_pp_286_560_Symmetric_Functions.pdf#page=132).

**Abstract sufficient gate.** Suppose there is a clean quasilinear
unitary $U_m:K_m\to H_m$ onto $H_m$ with
$$
                   L_s U_m=U_m A_s^d                         \tag{1}
$$
for all $s\in S_{5m}$. Any multiplicity convention is allowed.
Approximation in operator norm on $K_m$ suffices. Section 4 handles
the slightly different finite-coupling guarantee of the tree.

## 2. Obtain the insertion action on arbitrary words

To act on a word $w$ of size $m$, put its letters in the data slots.
In each group of four put a fixed word with recording $D$, using
disjoint consecutive alphabets above $m$. For example the permutation
$2143$ has this recording. Write $J$ for this insertion of high letters.
Then for $s\in S_m$ extended by the identity,
$$
                 U_m^\dagger L_s U_m J=J A_s^d .             \tag{2}
$$
On the right the action is on $m$ letters. Every auxiliary letter
returns to its original slot, so they can all be erased.

Indeed, the first $m$ labels of the large insertion tableau are
$P(w)$. Replacing $P(w)$ by any same-shape tableau at fixed $Q(w)$
leaves the large recording tableau and the high insertion suffix
unchanged. In the inverse permutation this replaces the first $m$
letters by a sequence with the same insertion tableau on the same
alphabet. Inserting the unchanged suffix therefore makes the same
subsequent additions. This is the [low-value restriction](../reductions/endpoint-pair.md#2-two-restrictions-that-keep-the-input-legal).
Young restriction acts on exactly this prefix. The suffix factors
in $d$ cancel since the shape at the cut and the whole suffix path
agree. The phase in the small action uses the same $g$ as in the
large gate.

Now the [rectangle procedure](../reductions/hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau)
gives reversible RSK at arbitrary size $l$ using $O(\log(2l))$
actions of size $2l$ and sorted scans. In each round a block exchange
exposes columns of the insertion tableau against a known rectangle.
After their replacement the inverse exchange clears the opaque suffix.
The [phase argument](frame-geometric.md#6-extracting-an-ordinary-young-carrier)
applies because the phase ratio is independent of that suffix.
A classical injection up to phase is made clean by copying the answer,
reversing, and doing the same for the inverse injection to erase the
source. Use (2) afresh on each action. In particular there is no
assumption that gathering a subword preserves the four-letter promise.

## 3. Extract the first index and clean up

This time encode a permutation $x\in S_n$ in the data slots and put
$b^\tau_{R,D}$ on each auxiliary alphabet above $n$, with $R$ row
reading. These are constant-size states. This physical embedding
$E$ into $H_n$ intertwines left multiplication by $S_n$ with
relabeling just the low values.

Apply $U_n^\dagger$, compute RSK on the **entire** word of length
$5n$ by §2, and multiply by $d(P)$ to undo the phase in (1).
Display the first $n$ labels of the insertion tableau and the shape
they fill. Keep everything else. By (1) and Young restriction this
is an isometric intertwiner for the left regular action of $S_n$
with the ordinary Young action on the display. By Schur's lemma
it has the form
$$
       b^\lambda_{ij}\ \longmapsto\
                     |\lambda,i\rangle |z_{\lambda,j}\rangle .
$$
The other registers may include the large shape, the suffix and the
recording index. Their joint state is independent of $i$.

Use the [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
Save $i$, insert the column-reading index in its place and reverse.
Invert the permutation by sorting, then extract again to obtain $j$.
The remaining state has fixed second index and is cleared with the
[signed orbit seed](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
The largest gate needs $10n$ packets, or $50n$ positions, because
RSK at size $5n$ uses actions of size $10n$. There is no recursive
call to RSK inside (2).

## 4. Why the promised physical merges suffice

Use the [tree identity](frame-tree.md#2-what-the-tree-computes).
In each packet use a left comb on five positions. Above the packets
use a balanced tree. Write $W$ for the exact finite-coupling product
on $5m$ letters. Two facts control the errors.

**Local invariance.** A merge commutes with all permutations of
positions within either child. In its definition the membership
projectors are invariant and the summands of the cross-swap
generators are permuted. In particular the merge commutes with
the projection onto the fixed right copy on each auxiliary group
inside a child. This projection is a matrix unit in the group algebra
of the four positions. Thus after the four-slot combs, every ideal
gate above them preserves $H_m$, as does its adjoint. Restriction to
a local alphabet preserves this claim by increasing standardization.

**Switching to the endpoint on four letters.** Replace just the
initial four-letter combs by their signed RSK endpoints
$F_4^\dagger\Delta_g C_4$, with $C_4$ the signed RSK bijection.
These map the required words exactly onto the indicated physical
copies, on every alphabet. Write $W'$ for the ideal product with
these replacements, retaining the actual five-letter joins. Thus
$W'K_m=H_m$ exactly. On the entire space,
$$
   \|W'-W\|\le m e_4,\qquad
   \|W-W_*\|\le e_{5m},\qquad e_j=8\binom{j+1}2e^{-\pi g},
$$
where $W_*$ is the full ideal endpoint with the tree's right
rotation. These follow from the [crystal estimate](../reductions/hecke-crystal.md)
and the tree identity. $W_*$ intertwines the phased insertion action
and value relabeling exactly, with an arbitrary rotation on the other
index. The large tree's right rotation need not preserve $H_m$.

For synthesis one can simply implement the entire five-letter
comb by $F_5^\dagger\Delta_g C_5$ on its own alphabet. This differs
from the modified packet circuit by at most $e_5+e_4$ on all inputs,
by comparison with the actual five-letter comb. Compare with $W'$
in a hybrid that replaces operations from last to first. Thus each
implemented large merge is compared on its **ideal promised input**.
The physical adjoint has the same error on the ideal image.

In (2) compare the two whole products $W'$ with $W_*$, for error
at most $2(m e_4+e_{5m})$ per conjugation before synthesis errors.
For the decoder in §3 use $W_*^\dagger E$ as the ideal trial. It is
an exact one-sided extractor after RSK and phase correction, even if
its word output is outside $K_n$, since §2 gave RSK on **all** words.
The implemented reverse on this ideal image has the same error
by unitarity. No approximation claim for the restricted circuits
outside their promises is used.

There are $O(m)$ merge calls in a tree. Use inverse-polynomial shares
of the desired error for synthesis and choose $g=O(\log(2m/\epsilon))$
sufficiently large. At each depth the packet counts sum to $m$, giving
the claimed quasilinear cost including sorting, phases, RSK recovery
and cleanup.

## 5. What this removes and what is still missing

Take any union of $k$ packets. On the physical space each auxiliary
group has type $(2,2)$. Symmetrization on any $3k+1$ positions in
the union vanishes, because it includes at least three slots of
one auxiliary group. Restriction of $(2,2)$ to three slots has
type $(2,1)$, with no trivial component. Antisymmetrization vanishes
for the same reason. By branching, an irreducible with first row
of length at least $3k+1$ has a nonzero vector symmetric on that
many positions. The ranges of all conjugate symmetrizers span its
carrier by irreducibility. Transpose gives the column bound. Hence
every occurring type $\lambda$ on those $5k$ positions satisfies
$$
                      \lambda_1,\lambda'_1\le 3k .
$$
With any fixed $s\times s$ square in place of $(2,2)$ the same proof
gives fraction $(s+1)/(s^2+1)$, as small a fixed constant as desired.

**Why it matters to implement the product.** In a merge on $m$ packets
place just the lowest $m$ values in the data slots, with an arbitrary
state on those slots. Fill the other slots with a fixed product of
the four-letter physical states on disjoint higher alphabets. Call
this embedding $E_m$. Use the zero-based stage labels of
[the merge definition](frame-tree.md#1-the-target-on-two-lists).
Then the early part of the merge satisfies the exact identity
$$
     T^{(5m)}_{m-1}\cdots T^{(5m)}_1 E_m
             = E_m M_m(g).
$$
Here the cut on $5m$ letters is between packets and the cut on $m$
letters is the corresponding ordinary midpoint. For $j<m$ the
membership test for $j$ only sees data slots, and both ends of every
swap in $X_j$ have values at most $j$. Hence the generators **and**
their two reference evolutions intertwine under $E_m$. This proves
the identity even with a reference entangled with the data.

Thus the whole-child restriction supplies no uniform gap on the
intermediate value prefixes. It also does not give the special sign
spectator required by the [signed replacement circuit](merge-cone.md).
A useful target is a synthesis of the complete product that can
combine early and late stages before charging gates. The alternative
in (1) allows any choice of the transformations on multiplicities.

The [small checks](../../../tests/test_frame_packets.py) exercise
the padding and shape restrictions. This is a reduction of the
required input domain, without an improvement to the unrestricted
gate bound.
