# Carry the words through the tree and read a tableau only at the root

The [last-band transfer (15)](color-flag.md#an-explicit-final-gate-for-a-band-of-height-one)
is part of a route to a power saving. A fast implementation of that
transfer alone gives no quasilinear bound by the current accounting.
Here is a different **conditional reduction** preserving the full
exponent down to one. It separates getting a common physical copy of
each carrier from converting that copy to ordinary Young coordinates.

* At a merge of $m$ letters, use **one** reset on signed words with
  $O(\sqrt m)$ names of each sign. Each input name occurs at most
  $\lceil\sqrt m\rceil$ times. The output carries a physical copy of
  the parent representation. Its choice of basis on the multiplicity
  space is immaterial.
* Only at the root use an embedding of one public Young shape into
  signed words. The shape has $O(n\log n)$ boxes and $O(\log n)$
  distinct positive row lengths. One more reset, a swap and the two
  inverse operations turn the physical copy into an ordinary tableau.
  There is no call to a smaller Young QFT inside a reset or a merge
  in the proposed ledger.

These are sufficient targets. Neither a quasilinear reset nor a
quasilinear embedding for the public shape is proved here.

## 1. The two operations

Write $W_d(m)$ for words on $d$ positive and $d$ negative names.
An adjacent position transposition exchanges the two names and has
sign $-1$ exactly on an equal negative pair, as in the
[signed word convention](../growth/hook-recursion.md#1-the-signed-word-transform).
Let $W_{d,h}(m)$ impose at most $h$ occurrences of each name.
All spaces have their ordinary word inner product. Let
$d_m=\lceil\sqrt m\rceil$.

**Copy reset.** On $W_{4d_m,d_m}(m)$, decompose the position action
abstractly as $\bigoplus_\lambda[\lambda]\otimes M_\lambda$.
Require a clean isometry of the form
$$
 R_m:\quad |P\rangle_\lambda |a\rangle
     \longmapsto
      E_\lambda |P\rangle\otimes |\lambda\rangle H_\lambda|a\rangle,
 \qquad E_\lambda:[\lambda]\hookrightarrow W_{2d_m,d_m}(m).
 \tag{1}
$$
The input is a **physical word**, with no decomposition supplied.
Here $E_\lambda$ is an isometric intertwiner, the same for every
copy of $\lambda$, and $H_\lambda$ is any isometry of the copy space.
In particular the history may depend on the input copy, but it is
independent of the standard index $P$. Both can be unknown. It is
essential to use the same $E_\lambda$ on two different root inputs,
including across different input histograms. The output word
may have a histogram depending on $\lambda$.

There is room for every desired carrier. For $\lambda\vdash m$
the rows below the first $d_m$ have width at most $d_m$.
Use the first $d_m$ rows as positive strips and the columns of
the remainder as negative strips. This is a legal signed chain
and so defines one copy by the word formula. To meet the frequency
cap, split a name with $u>0$ occurrences into
$\lceil u/d_m\rceil$ names of the same sign. Prepare the uniform
multiset of fixed subcounts at its occurrences, with the
subword's inversion parity for a negative name. The coarse word
is recoverable, and under an exchange of two equal negative
coarse letters either the new labels agree or that parity
changes. This is an equivariant isometry. The number of names
of either sign is at most $d_m+m/d_m\le 2d_m$. See
[bounded frequencies](uniform-words.md#2-preparing-a-copy-for-every-child-shape)
for the sorted implementation. This dimension argument gives
no circuit to reset an arbitrary input to that copy.

**One public embedding.** For $n\ge2$ let $s=2^{\lceil\log_2 n\rceil}$,
$L=\log_2 s$, and set
$$
 \Gamma_i=\frac{s}{2^{\lfloor\log_2 i\rfloor}}\quad(1\le i\le s),
 \qquad N=|\Gamma|=sL+1 .
 \tag{2}
$$
There are $L+1$ constant bands. The first $L$ each have area $s$.
Every $\lambda\vdash n$ fits since $i\lambda_i\le n$.
Take $p=2^{\lceil L/2\rceil}$, so $p\le 2d_n$ and the width
below row $p$ is at most $s/p\le p$.
Require one clean isometric intertwiner
$$
        J_\Gamma:[\Gamma]\longrightarrow W_p(N).
 \tag{3}
$$
Any one fixed copy works. In particular one may use the physical
word copy of the signed chain formed from the first $p$ rows and
the columns of the remaining rows. In this convention (3) is a restricted
inverse word transform on a **single** prescribed chain and arbitrary
standard tableau. It has no frequency cap. No knowledge of any
other column of the inverse word transform is needed. The proof
works for any covering shape with a signed copy on at most $2d_n$
names per sign.

## 2. How to avoid reading either child tableau

Use the [binary split of a permutation](../spin/blade-group.md#1-what-the-binary-subset-sees).
At $m=a+b$ with balanced children, keep the subset of output
positions belonging to the second child and the two rank
permutations. Left multiplication permutes the subset and acts
by the rank changes on the child permutations. The split and
its inverse cost $\widetilde O(m)$ by sorting.

Suppose each child has already produced its physical word and
spectators, with the position action on the word alone. One
letter starts with a fixed positive name. Assign disjoint names
to the two children, preserving signs. There are at most
$2d_a+2d_b\le4d_m$ names per sign and each occurs at most $d_m$
times. Interleave the two words according to the subset. The
name ranges recover the subset and the two subwords. Clear the
input and all routing work reversibly.

This interleaving intertwines the parent action. Across children
the two names are distinct, so an adjacent transposition just
changes the subset. Within a child its adjacent rule is exactly
the signed rule at the corresponding rank. Apply (1) and leave
the history and child spectators untouched. This proves by
induction that at the root the map $B_n$ from permutations is
an isometric intertwiner of the left regular action. For each
inverse Fourier basis vector it has the form
$$
 B_n F_n^\dagger|\lambda,P,Q\rangle
     = E_\lambda|P\rangle\,|\lambda\rangle\, Z_\lambda|Q\rangle .
 \tag{4}
$$
The $Z_\lambda$ are isometries by Schur orthogonality and the
isometry of $B_n$. In fact, at every **nonroot** node we may
weaken (1) to any equivariant compression from the indicated
input alphabet to the indicated output alphabet and passive
spectators. Only the root needs a common physical copy.

## 3. Calibrating the root with one fixed shape

Choose any computable standard $P_0(\lambda)$ and a fixed
row-order suffix $S_\lambda$ filling $\Gamma/\lambda$.
For any tableau $P$ of $\lambda$, $P S_\lambda$ is standard.
Use $J_\Gamma$ on it. The first $n$ positions transform as
$[\lambda]$ by the ordinary Young generator rule. The last
$N-n$ letters can be entangled with them.

Before calling $R_n$ on the prefix, apply the frequency refinement
of §1 to **that prefix alone**. At most $p+n/d_n\le 3d_n$
names per sign are needed. For varying histograms, retain the
old histogram as an additional spectator, use the subcounts
and contiguous ranges determined by it, and reverse the
refinement with this control. The histogram commutes with
the prefix action. The procedure uses $\widetilde O(n)$ gates
by stable sorts and independent uniform permutations on the
occurrences, with a signed phase for negative names.

Call the resulting isometry $D_\lambda$ from the standard
index through the prefix reset. Then
$$
                D_\lambda|P\rangle
        = E_\lambda|P\rangle\,|w_\lambda\rangle .              \tag{5}
$$
Indeed before the reset the map intertwines a single copy of
$[\lambda]$ into the prefix times spectators, hence in abstract
carrier coordinates it has form $|P\rangle\otimes|v_\lambda\rangle$.
All possible prefix copies have the same output $E_\lambda$ in (1).
The remaining state $w_\lambda$ includes the calibration suffix,
refinement controls and reset history. It is independent of $P$.

On (4), prepare (5) at $P_0(\lambda)$, swap the two physical
words and run $D_\lambda^\dagger$ on the calibration side.
The latter sees **exactly** (5) at $P$ and therefore emits
the requested standard tableau. The full state now is
$$
       |\lambda,P\rangle\, E_\lambda|P_0(\lambda)\rangle\,
                                    Z_\lambda|Q\rangle .
$$
All remaining wires are valid one-sided spectators. The
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
removes them and supplies the second index, using the explicit
signed permutation orbit once. There is no need to prepare
$E_\lambda|P_0\rangle$ in isolation. In particular a phase of
$J_\Gamma$ or an unknown choice of the reset copy cancels in
the swap.

## 4. What cost would count as quasilinear

Let $C(m)$ price (1) and $A(N)$ price (3), including their
adjoints to clean error $\epsilon/\mathrm{poly}(n)$.
The full bounded-arity gate count is at most
$$
 4\left(\sum_{v\text{ internal}} C(m_v)
                 +2C(n)+2A(N)\right)+\widetilde O(n).
 \tag{6}
$$
Every depth has total input size $n$. The root calibration uses
the additional two resets and two embeddings. All adjoints are
on ideal images, so the usual hybrid bound includes arbitrary
reference systems, superposed shapes, and work leakage.
Consequently $C(m)=\widetilde O(m^\rho)$ and
$A(N)=\widetilde O(N^\rho)$ give
$\widetilde O(n^\rho)$ for any fixed $\rho\ge1$, including one.

Conversely, a quasilinear Young QFT implements both targets.
Use the [signed orbit embedding](../growth/hook-recursion.md#1-the-signed-word-transform)
at the supplied histogram and retain the histogram. Its
permutation and sign arithmetic use sorted joins. The Fourier
transform separates the standard position index from the old
copy, including the histogram. To implement (1), keep that
copy as history. Supply the new fixed row-then-column seed
of §1, run the inverse Fourier transform, undo the orbit
embedding and apply frequency refinement. At this seed every
strip is a single row or column with forced internal order,
so its standard index and sign are explicit. For (3) use only
the inverse direction at the public seed. This establishes
an equivalence of cost targets, without an independent fast
construction of either.

## 5. How this changes the test for a normalized rotation

The [current band budget](color-flag.md#5-a-sufficient-gate-target-and-the-physical-decoder)
allows $K^{3-4\gamma/3}$ up to logs for carrier conversions
per determinant seed, repeated at order $K^\gamma$ blocks.
That allowance alone totals $K^{3-\gamma/3}$, far above the
$K^2$ scale of the input. Making just the final rotation free
leaves this proof of cost too large. This is a statement about
the bound, with no gate lower bound implied.

Equation (6) would allow $O(\operatorname{polylog} n)$ scans of
the $N$ records for (3), for example a constant number of
quasilinear operations per **whole band** in (2). In (1) the
alphabet has square-root scale. Charging one full scan of the
word separately for each destination already budgets order
$m^{3/2}$. A useful extension of (15) here would transfer all
destination counts together and leave the previous copy in
history, with a common output copy across histograms. Its
phases need only be consistent across the standard index.

The [quasilinear harmonic reset](color-harmonic.md) for (15)
has one fresh coordinate in an ordinary tensor action. It leaves
the reset for mixed signs and the lift of a complete standard
tableau in (3) open. Even the
[physical array reset](collective-reset.md) has a different
domain and a larger gate allowance.
These distinctions are the two open interfaces in (6).

## Checks

The [small reference](../../../tests/test_color_quasilinear.py)
constructs the whole three-letter word tree, with a physical
signed reset at the two-letter child and arbitrary complex copy
gauges at the root. It uses the smaller covering shape $(3,1,1)$
and actual inverse word columns for calibration. It contracts the
swap and the adjoint with the entangled suffix still present, then
checks the complete four-use decoder against the Fourier matrix.
The tests also check the dyadic shape and alphabet caps through
$n=1000$. The dense eigenspaces used in the tests carry no
claim of efficient synthesis.
