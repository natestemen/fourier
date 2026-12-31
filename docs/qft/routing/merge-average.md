# Physical column tests for a grid with arbitrary arrow phases

The [cancellation identity](merge-telescope.md) permits a different
choice of physical objective. The internal LR rotations still have
to match in this argument, but **each classical arrow can have its
own arbitrary phase**. Even the five-letter mismatch that invalidated
the subword identity will work here.

There are two further relaxations. The physical circuit can break
all four child symmetries and can have large operator error. It
suffices to pass a scalar test for each classical channel, averaged
over its carriers. Moreover, independent errors in one parallel
layer have a bound in terms of their **sum of infidelities**. These
are sufficient conditions, with no circuit for the general physical
cell asserted.

## 1. The local score

Use midpoint trees with the same value subtree on both halves at
the power-of-two sizes used for extraction. Denote a nondegenerate
cell by $z$, its four margins by $\mu$, and its incoming classical
channel by $x$. Let $P$ denote the signed classical crossed arrow
on this direct sum. Keep the consistent copy unitaries $M$ of
[the grid](merge-telescope.md#3-which-unitaries-can-be-dropped).
Use two isometries out of the same tensor product of four ordinary
carrier spaces, of dimension $d_\mu$,
$$
 \begin{aligned}
 I_x v &= \Phi_{\rm in}^\dagger(v\otimes M_{\rm in}|x\rangle),\\
 O_x v &= \Phi_{\rm out}^\dagger(v\otimes M_{\rm out} P|x\rangle).
 \end{aligned}
$$
All couplings, including occurrences of a repeated irrep, use the
order and orientations of the cancellation identity. The frames
are for the analysis alone. The proposed trial is a reversible
circuit on the actual standardized permutation with blank work.
Write $B_z$ for its block with valid permutation output and blank
work. Use the scalar
$$
                c_z(x)=d_\mu^{-1}\operatorname{Tr}
                            (O_x^\dagger B_z I_x).               \tag{1}
$$
In particular $|c_z(x)|\le1$. This is a normalized coherent
overlap, so a probability of landing at the right shape alone
does not test it.

For any phases $\eta_z(x)$ of modulus one, the chosen exact
physical comparison sends $I_xv$ to $\eta_z(x)O_xv$. In compact
coordinates use $K_z=M_{\rm out}P\operatorname{diag}(\eta_z)
M_{\rm in}^\dagger$. Use exact identity on empty cuts. The
product of physical comparisons is
$$
           W_\eta=W D_\zeta,\qquad
           D_\zeta|w\rangle=\zeta_w|w\rangle,\qquad
           \zeta_w=\prod_z \eta_z(x_z(w)),                       \tag{2}
$$
where $W=F^\dagger(Y_{\mathcal V}\otimes Y_{\mathcal P})F^*$
is the matched grid. The classical label $x_z(w)$ is the one
seen when running the permutation arrows on $w$. In particular
these phases never have to be selected using a quantum measurement.
To prove (2), apply the cancellation identity for general $K$.
In the compact product every $M$ on a consumed join cancels
against its inverse before the diagonal phase is applied there.
The remaining network is a permutation with phases, followed by
two independent products of boundary unitaries. The same proof
works for every downward closed prefix. For such a prefix the
$M$ factors that survive are those on the live joins.

## 2. Independent translations make (1) sufficient

In each slot, coherently prepare uniform independent permutations of
its two position and two value children. Translate the input by these
four permutations, apply the trial, undo the translations on its valid
output and unprepare the keys. Do this once with fresh work for each
slot. Neither a test for success nor a repetition is used inside the
grid. Reserve a reversible fallback producing a valid permutation
and a nonblank failure flag for invalid output. All trial work,
including keys, is retained until the circuit is reversed.

The clean block of this circuit is the four-child twirl
$\bar B_z=\mathbb E_g L_g^\dagger B_z L_g$ with $L_g$ denoting
the combined translations. On a fixed active permutation and cuts
this is an equivariant contraction. Schur's lemma gives
$$
                    O_x^\dagger \bar B_z I_x=c_z(x)I .
$$
Between any two channels its matrix has identity on the carrier
factor, with no cross terms between distinct margins. In particular
the tested scalar controls error on *any* carrier state on this
one input channel. The uniformly translated states and all
compositions use reversible sorting on the physical lists. The
ideal key preparation may be approximated to inverse-polynomial
precision in grid size and requested inverse error.

For a parallel layer $\mathcal L$ at a pair of depths, compare
the actual layer to the exact layer on the exact prefix from
a **single basis word** $w$. Their inner product, exact bra and
trial ket, is
$$
      \prod_{z\in\mathcal L}
                \overline{\eta_z(x_z(w))}\,c_z(x_z(w)).           \tag{3}
$$
Here the product is over the active cells, with empty cuts omitted.
To check the identity including changing physical masks, let $R_D$
be the compact ordinary network through the preceding downset.
Conjugation by $R_D$ carries each ready physical gate to its
compact operation on incoming coordinates by
[the ready-cell identity](merge-telescope.md#2-proof-on-moving-masks).
It also carries its twirled trial block to the corresponding
compact contraction. The identity extends by linearity, since each
equivariant contraction is a linear combination of equivariant
unitaries. For example if its polar extension is $U$ and its
positive factor is $H$, average $U(H\pm i\sqrt{1-H^2})$.
This also respects identity on degenerate cuts.

Independent fresh work means that the clean block of the layer
is the product of those twirled blocks. Sorting arbitrary-size
slots and their inverse agree in this clean component because each
block preserves its standardized positions, alphabet and cuts.
In the $R_D$ coordinates the ideal prefix, by (2), has deterministic
shapes and a product of rotated copies on all live joins.
The channels being consumed at the current depth pair are disjoint,
with fixed shape controls. Hence the expectation of the product
of the ideal adjoints and the twirled blocks factorizes, yielding
(3). This argument does not condition the trial on a fixed
physical mask throughout the grid.

Define
$$
 \begin{aligned}
 e(w)&=\sum_{\mathcal L}
 \sqrt{2-2\Re\prod_{z\in\mathcal L}
                      \overline{\eta_z(x_z(w))}c_z(x_z(w))},\\
 \|\widetilde W|w,0\rangle-W_\eta|w\rangle|0\rangle\|
    &\le e(w).
 \end{aligned}                                                   \tag{4}
$$
The inequality follows from (3), isometry of both computations,
and a hybrid over the layers. If the phases are the arguments
of the scores, taking any phase at zero, then
$$
 e(w)\le
   \sum_{\mathcal L}\sqrt{2\sum_{z\in\mathcal L}
                                  (1-|c_z(x_z(w))|)} .          \tag{5}
$$
For example, at total size $N$ with $L=\lceil\log_2 N\rceil^2$
layers, infidelity at most $\gamma^2 m/(2NL^2)$ on a cell of
mass $m$ gives $e(w)\le\gamma$ by the layer mass bound.
Uniform per-cell bounds can be replaced by the actual sum in (4).
No computation of the scores or choice of phases is needed to
obtain the trial $\widetilde W$.

## 3. Even an inconsistent phase grid recovers RSK

Use the [equal-half rectangle construction](merge-fusion.md#3-why-both-rotations-still-allow-rsk)
on $2N$ letters with $N$ a power of two. Let $h$ exchange the
value halves. For a tableau $I$ of a rectangle $B$ of size $N$
and a word $w(P,Q)$ of size $N$ and shape $\lambda$ of height
at most the rectangle height, put
$$
        u=w(I,D_B)\oplus w(P,Q).
$$
As in the [rectangle proof](../reductions/hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau)
its RSK pair is $(I\mid P,D_B\mid Q)$ of shape $T=B+\lambda$.

In this particular grid the ideal half exchange
$W^\dagger L_h W$ sends $u$ to **one** basis word $u'$ up to
phase. Indeed the insertion tableau has first-half label $I$ and
second-half rectification $P$. The LR coefficients for $B,\lambda$
and $\lambda,B$ at $T$ are both one by the maximal-weight rule.
The ordinary permutation of the halves thus exchanges the two
child carriers up to a single scalar, since it intertwines the
ordered product actions and the reversed pair occurs once.
The child rotations in $Y_{\mathcal V}$ are identical for the
two equal subtrees, and cancel after exchange. The limiting
classical restriction is a permutation. Hence $u'$ has insertion
$PS$ with the unique skew suffix of shape $T/\lambda$ rectifying
to $I$, and recording $D_B\mid Q$. The suffix is independent
of $P$ at fixed $\lambda,I$. Conjugating this motion by $D_\zeta$
preserves the basis map, regardless of any phase mismatch in (2).

Suppose $e(u),e(u')\le1/32$ for every such test word and its
exchanged partner. Apply $\widetilde W^\dagger L_h\widetilde W$
to $u$ with work initialized. Its distance to the phased $u'$
with blank work is at most $e(u)+e(u')$ since the second estimate
compares the forward trial at $u'$ and uses unitarity. In
particular this argument uses no inverse error on unrelated
superpositions. The [display and replacement](../reductions/hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
works because the suffix is independent of the replaced entries.
For the new input word after replacement the same bound holds.
Thus the trial round and its adjoint are each within $1/8$ on
the respective basis inputs, up to a phase. The
[reversible majority construction](../reductions/hecke-accuracy.md#2-removing-all-errors-and-phases-from-the-classical-map)
then realizes the classical round to arbitrary clean operator
accuracy, including all superpositions. Its controlled copying
and reversal remove all phases. Column doubling gives RSK and
its inverse with polylogarithmically many calls.

This proof bypasses the subword identity at the faulty grid.
It relies on a monomial exchange on the test words at the
matched grid. Conjugating a general dense action by arbitrary
diagonal phases could change even its basis outputs up to phase.

## 4. Two ways to handle the remaining phases

Write $Z_\lambda(P,Q)=\zeta_{w(P,Q)}$, $d=d_\lambda$.
The following two options are independent.

**Computable phases.** If each $\eta_z(x)$ can be evaluated in
$\widetilde O(m)$ gates on classical arrow labels, correct
$\zeta_w$ on the input of the trial. Use the RSK just obtained
on every active standardized subword of the *original* word,
batched by level pairs and dyadic sizes. This supplies all
shapes. To obtain the copy at an ordered binary cut in the
[fixed recording convention](merge-six.md#3-making-all-the-deformed-labels-classical-at-once),
take the relevant tableau as a recording tableau, complete
with any insertion tableau of its shape and invert RSK.
Split the resulting word in two, retaining the mask and the
children's insertion tableaux. Replace the two child recording
tableaux by their prescribed references and put the words back
together using the same mask. The new parent recording is the
copy label in the fixed convention by the binary crystal identity.
Swap insertion and recording for the other axis. This takes a
constant number of RSK routines per channel. Compute and remove
the phases, then uncompute using the unchanged word. This option
requires the test in §3 for the smaller RSK sizes as well. After
correction take $Z_\lambda$ to be the all-ones matrix below.

**Unknown phases.** No phase oracle is needed if, for each
shape, the following scalar is at least a known $\beta>0$,
$$
 \begin{aligned}
 \mathcal B_\lambda
 &=d^{-4}\operatorname{Tr}\!\big((Z_\lambda Z_\lambda^\dagger)^2\big)\\
 &=\mathbb E_{P,Q,P',Q'}\,
     Z_\lambda(P,Q) Z_\lambda(P',Q')
     \overline{Z_\lambda(P',Q)Z_\lambda(P,Q')}.                  \tag{6}
 \end{aligned}
$$
The four tableaux are independent and uniform at that shape.
All rank-$r$ phase matrices give $\mathcal B_\lambda\ge1/r$
because the squared singular values of $Z_\lambda/d$ sum to one.

At the target size the only additional error hypothesis is
$$
    \left(\mathbb E_{P,Q}e(w(P,Q))^2\right)^{1/2}
                      \le \beta^{1/4}/4                         \tag{7}
$$
at each shape, with $\beta=1$ permitted in the corrected case.
Consider the encoder applying the adjoint of the trial and
then ordinary RSK. Use the insertion display as one bank and
put the rest in the other bank. For the ideal encoder the two
banks implement the rotated Fourier transform followed by
entrywise phases $\overline{Z_\lambda(P,Q)}$ and a common sign.
In the [two-bank purity test](frame-resource.md#4-an-encoder-with-no-tableau-readout),
group the insertion display with the hidden first-index reference
and the recording display with the second-index reference.
The Schmidt coefficients are exactly the singular values of
$Z_\lambda/d$. Indeed the two unitary rotations on the hidden
indices can each be transferred by transpose to their own
reference. The remaining matrix in the paired basis is just
$\overline{Z_\lambda}/d$ up to a common phase.

The norm error of the encoder vector on the normalized test is
bounded by the left side of (7) plus RSK, optional phase evaluation
and arithmetic errors. To see this, use the orthonormal input basis
$W_\eta|w(P,Q)\rangle$ in the sector (use $W$ after phase correction).
The adjoint comparison for each vector is (4) by unitarity.
The test error is the normalized Frobenius error on that sector,
which is basis independent. Choose other errors to total at most
$\beta^{1/4}/4$. The Schatten four-norm of the reshaped test
vector can decrease by at most its Frobenius error. Consequently
the implemented encoder has purity at least $\beta/16$ on every
shape.

By [four translations and the sign of the clean block](frame-resource.md#4-an-encoder-with-no-tableau-readout),
the trial and its inverse give the **clean hidden left-index
exchange** with $O(\beta^{-1}\log(2/\epsilon))$ encoder calls.
[Character preparation and the independent calibration](word-roof.md#6-a-different-pair-of-targets-for-the-full-transform)
then suffice for the ordinary Young QFT. Equivalently use a
controlled Young action from [maximal-shape loading](merge-gauge.md#3-the-only-high-precision-subproblems)
for calibration. The character and calibration hypotheses enter
only after the exchange. In particular, (7) with constant
$\beta$ is an average over **both** tableaux and does not need
to hold to the final transform accuracy.

### Example where the old subword test fails

Use the single unmatched sign of
[the five-letter counterexample](merge-telescope.md#5-one-unmatched-scalar-already-breaks-the-conclusion).
At any size with that initial two-by-two pair the sign is negative
precisely for words starting with $1,2$. These are the direct sums
$12\oplus w'$. At fixed $\lambda$ they occupy a Cartesian square
of tableau labels. In fact inserting the direct sum appends the
two initial cells to the start of the first row and shifts all
remaining entries up by two, in both tableaux. For the general
direct sum, each row of the new insertion tableau is the corresponding
row of the first factor followed by the shifted row of the second.
All new letters exceed the old ones, and insertion within the
second rows proceeds unchanged. Recording behaves the same way.
Conversely inverse RSK recovers every pair arising by this rowwise
concatenation. If deleting two cells from row one would violate
the partition condition, the square is empty.

Let $s$ be the fraction of individual tableaux in this square's
side. Thus $s=d_{(\lambda_1-2,\lambda_2,\ldots)}/d_\lambda$ when
legal and zero otherwise. The sign matrix has rank at most two,
and the two-dimensional compression of $Z_\lambda/d$ on the
normalized subset and complement is
$$
             \begin{pmatrix}
                 -s & \sqrt{s(1-s)}\\
                 \sqrt{s(1-s)} & 1-s
             \end{pmatrix}.
$$
It follows that $\mathcal B_\lambda=1-8s^2(1-s)^2\ge1/2$,
including the one-dimensional cases. The norm-$\sqrt3$ failure
of subword consistency therefore still permits this route to
RSK and clean exchange, even if no phase correction is attempted.

## 5. Scope and checks

With $\widetilde O(m)$ physical trials on a cap $m$ including
coherent lengths and cuts, deterministic clean work bounds,
and the slot packing of [the physical grid](merge-fusion.md#2-the-two-trees),
the extra gates in §2 cost $\widetilde O(n)$ in total.
For $\beta^{-1}=\operatorname{polylog}(n)$ the reductions above
preserve that scaling including the precision overhead. This
uses no Fourier conversion to compute (1) in the circuit.
One still needs physical trials satisfying the estimates.
In particular a constant error on each of linearly many
independent small cells is not covered by (5) in general.

The [small reference](../../../experiments/merge_average.py)
and [tests](../../../tests/test_merge_average.py) compare a
non-equivariant trial's four-child average with (1), check
the layer product in moving masks, verify the Cartan half
exchange up to independent column phases, and compute (6)
for the unmatched sign. These dense checks cover the reduction.
Constructing fast physical cells remains open.
