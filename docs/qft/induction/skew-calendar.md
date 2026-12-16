# A dyadic schedule for signed skew preparation

This is a separate proposed refinement of
[the one-level batch construction](skew-batching.md).
The target is a signed skew **basis conversion** of length cap $H$
and chain cap $1\le m\le H$ in $\widetilde O(H\sqrt m)$ gates.
For $m\le1+\lceil\sqrt{2n}\rceil$ this would charge
$\widetilde O(H n^{1/4})$ to the conversion. The mixed crossings
and their composition are separate problems. No improved full-QFT
exponent follows from this lemma alone.

Use the first-box law, legality tests and phases of the one-level
construction. Directional contents are $z=\sigma c$. For a remaining
set $U$ of disjoint chains write $a_q(U)$ for the first weight
with a possible zero predecessor factor omitted. A chain starting
at $l$ has head weight $w_l(U)=a_l(U)$ and
$a_q(U)\le2w_l(U)$ throughout the chain. Each legal deletion
shortens a chain from the left. Its identity stays fixed until it
disappears.

## 1. Which snapshot supplies a proposal?

At the beginning of a batch the remaining set $D$ has size $k$.
Bypass $k=0$. Take $T$ to be the largest power of two at most
$\sqrt m$ and put $d=1+\log_2 T$. Prepare
$t=\min(T,\max(1,\lfloor k/2\rfloor))$ entries on the first $t$
of $T$ time slots, indexed from zero. Let $L\ge1$ bound the bit
length of every positive difference in $D$.

Take all aligned dyadic intervals $I=[a,a+s)$ in $[0,T)$.
The history before time $j$ is $S_j=(q_0,\ldots,q_{j-1})$ and
$D_j=D\setminus S_j$. Intervals starting at $a\ge t$ are inactive.
Open intervals beginning at the same time from longest to shortest.

* The root inherits the original chains. Each child inherits the
  same passed list from its parent, independently of its sibling.
  At the child's opening, update **all inherited chains** to
  their heads in $D_a$, discarding empty ones. In particular the
  right child reconsiders chains assigned to its left sibling's
  baseline, even if the left sibling advanced their heads.
* At $s>1$ put $C_s=k/(64LdTs)$. Pass a surviving inherited
  chain to both children if its head-weight estimate in $D_a$
  is at least $C_s/4$. Keep others in the baseline of $I$.
  A deterministic estimate within a factor of two suffices.
  Use its actual classification also in the ideal arithmetic
  comparison. Each baseline chain satisfies $a_q(D_a)\le C_s$
  at every site. The passed list has at most
  $8k/C_s=512LdTs$ chains, since the true head weights sum to
  $k-a$ over the whole remaining set. At $s=1$ all inherited
  survivors belong to the baseline and nothing is passed.
* Freeze the baseline $B_I$ at its opening. It assigns
  $w_l(D_a)$ to each retained head $l$ and zero elsewhere,
  including later sites of that chain. The snapshot uses all
  chains in $D_a$ for its weights, even those classified at
  other scales. Only the set of stored heads is restricted.

For each $j<t$, the baselines of the intervals containing $j$
partition the surviving chains by their identities. Each surviving
chain is retained at the first interval on that path which does
not pass it. A frozen baseline can additionally contain stale
labels of since-advanced or exhausted chains.

## 2. One proposal across all scales

For $I=[a,a+s)$ containing $j$, set $Z_{I,j}=S_j\setminus S_a$,
the labels selected in $[a,j)$. Use **every** such label, including
those from other levels. Set
$$
 b_p(Z)=\prod_{v\in Z\setminus\{p\}}\frac{p-v+1}{p-v},
 \qquad f(x)=
 \begin{cases}
 2^{-\lfloor\log_2 x\rfloor}&1\le x<2^L,\\
 0&\text{otherwise}.
 \end{cases}
$$
The nonnegative residues sum to $|Z|$, and $\sum_x f(x)=L$.
For $s>1$ use the envelope
$$
 E_{I,j}(q)=B_I(q)+2 C_s\sum_{p\in Z_{I,j}} b_p(Z_{I,j})f(q-p).
$$
For $s=1$ take just $B_I$. Sum these envelopes over the path to
obtain $E_j$ with total
$$
 W_j=\sum_{I\ni j}\|B_I\|_1+
      \sum_{I\ni j,\ s>1}2C_s(j-a)L .
$$
These sums include off-strip and illegal proposals.

To check domination, assign the current true weights $A_j(q)$ to
their unique baseline by chain identity. Write $A_{I,j}$ for that
portion, zero on all other labels. From the snapshot at $a$ to time
$j$ the multiplier on a surviving original head $q$ is
$$
 \prod_{p\in Z_{I,j}}\left(1+\frac1{q-1-p}\right)
 =1+\sum_{p\in Z_{I,j}}\frac{b_p(Z_{I,j})}{q-1-p}.
$$
If the head advanced to $q$, the true weight instead equals
$a_q(D_a)b_{q-1}(Z_{I,j})$ by cancellation at the predecessor.
The [single-level estimate](skew-batching.md) now applies
to this restricted set of chains with the entire recent history.
For a surviving original head discard negative terms and use
$1/(q-1-p)\le2f(q-p)$ on positive ones. For an advanced head the
offset from $q-1$ suffices. Lost baseline mass is at most
$C_s(j-a)$ from deletions plus $C_s(j-a)L$ from decreasing factors,
by summing inverse distances over original heads. Consequently
$$
 E_{I,j}\ge A_{I,j},\qquad
 \sum_q(E_{I,j}-A_{I,j})(q)\le4 C_s(j-a)L.
$$
Singleton intervals have no excess. As $j-a<s$, summing over at
most $d$ intervals yields
$$
 0\le W_j-(k-j)\le k/(16T),\qquad
 \log\prod_{j<t}\frac{W_j}{k-j}\le 1/8 .
$$
This uses $k-j\ge k/2$ on active steps, including $k=1$.
The ratio of true word probability $P$ to proposal probability
$Q=\prod_{j<t} E_j(q_j)/W_j$ is therefore at most $e^{1/8}$ on
every legal path. The calendar is a classical schedule of
conditional preparations. There is **one** amplification per batch.

## 3. Refresh without revisiting the original table at every node

The [chain-local weight summaries](chain-oracle.md) are computed
once for $D$. Each passed record carries its original chain and
its local summary. Allocate public capacity
$M_s=\min(m,\lceil1024LdTs\rceil)$ per interval. This covers
the inherited list by the parent bound and $m<4T^2$ at the root.
Copy the passed headers to fixed child slots by stable compaction.
Keep the controls for reversal.

An opening at $a$ can read the earlier $T$-slot history with the
prefix mask $i<a$. Join those labels against the inherited original
intervals by sorting endpoints and requests. Counting deletions
per chain gives every current head. For such a head $q$ compute
$$
 a_q(D_a)=a_q(D)
   \prod_{p\in S_a\setminus\{q-1\}}\frac{p-q}{p-q+1}.
$$
The first factor uses the resident local summary. Obtain all
remaining multipliers at once as signed log potentials with charge
$+1$ at $p$ and $-1$ at $p+1$. Omit zero distances. At $p=q-1$
the numerator has log one and the denominator is omitted, exactly
the required predecessor rule. The current head itself is absent
from $S_a$. The resulting opening costs
$\widetilde O(M_s+T)$, including sorting and all arithmetic.

The same potential subroutine gives all $b_p(Z)$ in
$\widetilde O(|Z|+1)$ gates. Use charge $+1$ at $v-1$ and $-1$
at $v$ for $v\in Z$, queried at $p\in Z$. Test membership of
$p+1$ in $Z$ separately by a sorted join and set that residue
exactly to zero. The self denominator is omitted and the associated
numerator contributes log one. Coincident charges may cancel.
Both uses are ordinary batched queries with explicit target lists.
The moment and precision calculation in [the local lemma](chain-oracle.md)
applies directly by requesting the four offsets of each target
at each scale. No chain boundary restriction is needed for these
explicit targets. Extend the signed coordinate range by one on
both sides before translating. On legal prefixes nonzero residues
and refresh multipliers lie between $1/(T+1)$ and $T+1$ by the
closest-distances product bound.

## 4. Coherence and gating

At an interval opening prepare $s$ independent baseline candidates
conditional on the frozen snapshot. Each tree level is one batched
lookup, and ranks are erased by an inverse sorted join. An empty
baseline uses a fixed dummy with zero category weight. At time $j$
choose a baseline or offset category over all active ancestors,
weighted by the summands of $W_j$. For a baseline swap its candidate
for this slot into the zero output. For an offset sample the
parent with probabilities $b_p/(j-a)$ and draw the offset from
$f/L$. Retain the category, including the interval, and the parent
index when relevant. Erase the offset and dyadic bin against the
label difference. Suppress empty offset categories exactly.

All later routing, refresh, classification and sampling controls
read earlier **labels** and original data. They never inspect the
source of an earlier draw. In particular a baseline must be updated
at its next refresh even when the corresponding deletion was
proposed by an ancestor offset. Deterministic tapes can be retained
throughout the batch. Allocate enough signed bits for at most $T$
successive offsets and use fixed defaults, masks and bounded
compaction on malformed branches. The exact legality test at the
end rejects them. It suffices to join the selected labels against
the original chains and check that each equals its chain start plus
the number of earlier selections from that chain.

Once the labels are available, undo each interval's unused
candidates by one batched inverse under the frozen controls.
The used candidate registers are already zero. Mask each slot's
rotations and rank transfers according to its source tag, while
still issuing a fixed number of batched table queries. Suppress
every unused time slot coherently. Conditional on a legal label
word the source-tag amplitudes now factor over times, since every
interval opening was a function of a prefix of that word. Deliver
$B_I(q_j)$ to all its slots by one batched join per interval.
Using the retained residue and total tables, invert the short
conditional source vector at each $j$. Its squared amplitudes are
the baseline and individual offset-parent summands divided by
$E_j(q_j)$. There can be several tags for the same parent at
different levels.

Compute $P$ through the original head summaries and prefix product
updates after a single batch join. Rotate a success flag by the
amplitude $\sqrt{P/(4Q)}$, computed via the product of the
conditional ratios. Uncompute all deterministic tables and tapes
from the labels, in reverse chronological order, keeping those
labels through cleanup. The good component has the desired
amplitudes divided by two. One success phase flip and one reflection
about the whole launch suffice. The prefix-dependent openings are
inside that launch and its adjoint. No nested amplification or
independent erasure of an ancestor branch is used. Apply the same
physical inversion signs and reversible chain shortening as in
[the one-level construction](skew-batching.md).

The precision argument there also applies. Each refresh recomputes
its numerical weights from the original summary and prior labels,
so no rounded mass is propagated down the tree. For fixed accuracy
$\eta$ the positive arithmetic of the sums and ratios has relative
error bounded by a polynomial in $n$ times $\eta$ on legal histories.
All nonzero baseline and residue masses are inverse polynomial.
Keep exact integer and zero masks, form the potentially tiny
acceptance probability with a binary exponent and round down
on a mesh at most $\eta^2$ before the flag rotation. The success
ratio has constant slack. A conservative uniform choice
$\eta=c\epsilon/(n+2)^{12}$ with sufficiently small $c$ absorbs
the at most logarithmically many levels per slot in the same
successful-component hybrid. Exact decisions made from approximate
threshold comparisons define the partition in both circuits.
Include both the controlled unused-candidate inverses and the
conditional tag rotations in the hybrid, then charge public gate
synthesis separately over all occurrences.

## 5. Total gate count

For a level of width $s$ there are $T/s$ openings and cost
$\widetilde O((T/s)(M_s+T+s))=\widetilde O(T^2)$, including
construction, sampling and erasure of the baseline candidates.
At a draw the total length of its ancestor histories is less
than $2T$. Computing their residues, sampling a parent, evaluating
the source vector and its inverse all cost $\widetilde O(T)$.
The direct prefix products for all final $A_j(q_j)$ together use
$O(T^2)$ scalar operations. Reversals, the batch zero test and
one amplification give $\widetilde O(m+T^2)=\widetilde O(m)$
per batch. With $O(H/T+\log(T+1))$ padded batches this is
$\widetilde O(H\sqrt m)$ gates. The bound uses public capacities,
even when many intervals contain only masked slots.

The [exact small tests](../../../tests/test_skew_calendar.py) check the
conditional envelopes and source erasure, including stale ancestor
labels, sibling refreshes, offsets from other levels and partial
last batches. They are reference calculations. The dyadic circuit
and its resulting exponent remain a research proposal.
