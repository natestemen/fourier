# Batching the preparation of a signed skew word

15 December 2026. This is a proposed gate bound for the conversion at
the ends of a [band rectangle](../routing/band-grid.md) or oriented
[panel stage](../routing/band-routing.md). A run of length cap $H$ and
chain cap $m\le H$ can be expanded or compressed in
$$
                   \widetilde O(Hm^{2/3})
$$
bounded-arity gates. With $m=\min(H,1+\lceil\sqrt{2n}\rceil)$
this replaces the $H\sqrt n$ charge by $Hn^{1/3}$. Summed over
the harmonic run capacities of a length-$b$ panel the conversion
cost is $\widetilde O(bn^{1/3})$. This improves the conversion
term only. The mixed run crossings in the interior are a separate
cost.

The idea is to propose several first boxes from a common table and
correct the *joint* distribution. A small table of high-weight
chains is updated sequentially. For every other chain, extra draws
at positive offsets from earlier choices cover newly legal boxes
and increases in weight. These proposals overlap. The circuit erases
which source proposed a box before applying a success rotation.

This is a research derivation with an [exact arithmetic
witness](../../../experiments/skew_batch.py) and [small tests](../../../tests/test_skew_batch.py).
The full gate sequence has not been compiled.

The [dyadic refinement](skew-calendar.md) reuses the same
weight and residue identities at multiple timescales and proposes
the stronger bound $\widetilde O(H\sqrt m)$.

## 1. Input and a telescoping estimate

Use the signed vector and conventions of [batched induction,
§2](batched-induction.md). For sign $\sigma\in\{+1,-1\}$
and physical content $c$ set $z=\sigma c$. A legal strip has
distinct directional contents. Its maximal consecutive chains
$[l_i,u_i]$ are forced in increasing $z$ order, with a missing
integer between successive chains. In a horizontal strip the
chains grow by rows, with a gap at a change of row. Transposition
gives the vertical case. Removing a legal prefix only shortens
chains from the left. Coordinates of the actual boxes travel with
the compact chain records of [the routing argument](routing.md).

Let $D$ be the remaining set of $k$ directional contents at the
start of a batch. Use $L\ge1$ public bits so that all positive
differences are at most $2^L-1$, for instance
$L=\lceil\log_2(2n+1)\rceil$. The first-box law on a remaining
set $U$ assigns probability
$$
  \frac{1}{|U|}\prod_{p\in U\setminus\{q\}}\frac{p-q+1}{p-q}
$$
to $q\in U$. Consecutive predecessor pairs force illegal choices to
zero. The normalization also follows by partial fractions of
$\prod_{p\in U}(1-1/(z-p))$ at infinity.

Omit a possible zero predecessor factor in the original batch and put
$$
 a_q=\prod_{p\in D\setminus\{q,q-1\}}\frac{p-q+1}{p-q}
     =\frac{\prod_i|u_i+1-q|}{\prod_{i:l_i\ne q}|l_i-q|},
 \qquad w_{l_i}=a_{l_i}.
$$
The initial first weights $w_{l_i}$ sum to $k$. For $q=l+h$
in a chain of length $s$, $1\le h<s$, its internal contribution
to $a_q$ is $(s-h)/h$, versus $s$ at $l$. On external positions
below $l$, the ratio to the factors at $l$ is at most $h+1$.
Indeed each ratio is greater than one and including all integer
positions from $-\infty$ to $l-2$ gives $h+1$ by telescoping.
On positions above the chain the ratio is at most $s/(s-h)$,
by including all positions starting at $l+s+1$. Thus
$$
                   a_q\le (1+1/h)w_l\le 2w_l.              \tag{1}
$$
Every $a_q$ lies between $1/k$ and $2k$. For the lower bound,
including at most $k-1$ factors below one, at distances
$2,3,\ldots,k$, gives $1/k$.

Write $S$ for the ordered prefix already selected in this batch,
$j=|S|$. A legal next box $q$ has updated weight
$$
 A_q(S)=a_q\prod_{p\in S\setminus\{q-1\}}\frac{p-q}{p-q+1}.
                                                               \tag{2}
$$
Set it to zero on absent, already selected or still blocked labels.
It sums to $k-j$. Products of the positive boosts with $p<q-1$
are at most $j+1$, by taking the closest distinct distances.
Factors with $p>q$ only decrease the product. Together the nonzero
update factors in (2) have product between $1/(j+1)$ and $j+1$.

## 2. A proposal whose total correction stays bounded

Take the public batch capacity
$$
 T=\max\{1,\lfloor(m/(8L))^{1/3}\rfloor\}.
$$
For $k=0$ do nothing. Otherwise select
$t=\min(T,\max(1,\lfloor k/2\rfloor))$ boxes in this batch.
Set $C=T k/m$. Classify a chain as heavy if its computed start
weight is at least $C/4$. It suffices that this preliminary estimate
is within a factor two of its true weight. Fix the partition made
by this deterministic bit computation even in the ideal comparison.
There are at most $8m/T$ heavy chains. Every light chain has
$w_l<C/2$, hence $a_q\le C$ by (1).

For a legal prefix define
$$
 D_S(z)=\prod_{p\in S}\left(1+\frac1{z-p}\right)
       =1+\sum_{p\in S}\frac{b_p}{z-p},
 \qquad b_p=\prod_{v\in S\setminus\{p\}}\frac{p-v+1}{p-v}.
$$
All $b_p\ge0$ by integer spacing, and $\sum b_p=j$ by expansion at
infinity. A zero residue at a cancelled pole contributes zero.

Let $B_q=w_q$ at light starts, zero elsewhere. Define a dyadic
offset weight
$$
 f(d)=2^{-\lfloor\log_2 d\rfloor}\quad(1\le d<2^L),
 \qquad f(d)=0\quad\text{otherwise}.
$$
Each dyadic bin has total one, so $\sum f=L$ and
$f(d)\ge1/d$ on the positive range. Use the following envelope
on **all integer candidate labels**, including misses,
$$
 E_q(S)=[q\text{ heavy}]A_q(S)+B_q+
                    2C\sum_{p\in S} b_p f(q-p),\qquad
 W(S)=\sum_q E_q(S).                                         \tag{3}
$$
The first term uses just the current first site of each nonempty
heavy chain.

For a light label originally blocked, a legal choice requires
$q-1\in S$. In this case (2) is exactly $a_q b_{q-1}$, bounded
by the corresponding summand of (3). At a light start the
multiplier of $w_q$ in (2) is $D_S(q-1)$. Drop all negative
partial-fraction terms and use $1/(q-1-p)\le 2/(q-p)$ for
$p<q-1$. Multiplying by $B_q\le C$ proves $E_q(S)\ge A_q(S)$
in every case. Using the sum of the residues is what saves a factor of $T$.

To bound the excess, a deleted light start loses at most $C$.
For any other start, dropping the positive boosts bounds its loss
by $C\sum_{p\in S,p>q}1/(p-q+1)$. Summing over starts costs
at most $CjL$ by the dyadic bins. Newly available light labels
can only decrease this excess. Therefore
$$
 0\le W(S)-(k-j)\le Cj(1+L)+2CjL\le 4CjL .               \tag{4}
$$
For $T>1,k\ge2$, the ratio along **every** legal history obeys
$$
 \log\prod_{j<t}\frac{W(S_j)}{k-j}
 \le \frac{8CL}{k}\sum_{j<t}j
 \le 4T^3 L/m\le 1/2 .                                      \tag{5}
$$
Here $S_j$ is its first $j$ choices and $t\le k/2$.
With $T=1$ or $k=1$ the ratio is one. For an ordered word $x$ of
$t$ entries, write $P(x)$ for the product of true conditional
probabilities $A_q(S)/(k-j)$, and $Q(x)$ for the product of the
proposed probabilities $E_q(S)/W(S)$. In particular
$P(x)/Q(x)\le e^{1/2}<4$ whenever $P(x)>0$. The public proposal
need not discover an illegal history at the instant it is proposed.

## 3. Coherent preparation and erasure

Use the following implementation with reversible arithmetic and
fixed public wiring. All distribution preparations have nonnegative
real amplitudes. At each stage use the specified zero-mass defaults,
and never let a later proposal overwrite an earlier selected label.

1. Compute the $m$ initial weights, classify chains and stably gather
   the $O(m/T)$ heavy chain headers into a padded table. Attach the
   [chain evaluation data](chain-oracle.md) for each heavy
   chain. A large light table stores
   just the starting labels with mass $B_q$.
2. Prepare $T$ independent light candidates in one joint tree
   preparation. Each level issues all requests simultaneously via
   [reversible batched XOR lookup](../../../experiments/audit_lookup.py).
   Use a balanced tree on the public row ranks, then convert the
   chosen ranks to labels and erase ranks by the inverse sorted
   join. An empty light table has a fixed dummy candidate. Unused
   slots have zero probability of choosing the baseline source.
3. At step $j<t$ choose among the heavy, baseline and offset sources
   with weights $\sum_{q\text{ heavy}} A_q(S_j)$, $\sum B_q$ and
   $2CjL$. On the heavy branch use its small table to sample a
   label and erase its rank. On the baseline branch swap in the
   fresh candidate of this step. On the third branch choose
   parent $p$ with probability $b_p/j$ and one of the $L$ dyadic
   bins uniformly. Compute the $j$ residues by direct products
   over the $j$ known labels with exact zero tests. Choose the
   lower bits of the offset uniformly within its bin,
   add the offset to the earlier label and clear bin and offset
   against the difference. Retain the parent index as part of the
   source tag. Offsets can propose out-of-range labels. Allocate
   signed wires for the initial range plus $T(2^L-1)$ so even
   repeated rejected offsets cannot wrap.
4. Scan the small table once per step. Every heavy head other than
   the selected one gets just the new factor in (2). If the label
   equals a heavy head, that chain either ends or advances. This
   is determined by the coordinate even if an offset supplied the
   label. For the one advancing head, obtain its original $a_q$
   from the moving chain's cached data. Use a scan to gather and
   scatter the cache, never a free indexed read. Recompute (2)
   for this **one** new head from the $j+1$ known choices, omitting
   the predecessor factor. Keep the reversible update tapes.
   Everything used to choose future source masses depends on $D$
   and the selected coordinate history alone. Thus these tapes can
   be cleared without inspecting the source tags. Use deterministic
   defaults on malformed prefixes, including repeated offsets
   causing duplicate labels. The validity check at the end rejects
   them.
5. Use one simultaneous inverse of the light sampler on all unused
   candidates, controlled by the source tags. The used candidate
   registers are already zero. This step works coherently since
   no later proposal used the value of an unused candidate.
6. For the selected labels do a single batched interval join with
   the original table. This determines membership, missing
   predecessors, heavy and light flags and $B_q$. Evaluate $a_q$
   at all present labels. Check the prefix rule and uniqueness,
   compute (2) and (3), and keep the step totals $W(S_j)$ or
   recompute them by the same small-table scan. Invalid histories
   are marked as failures. For a valid word the conditional source
   state factors over $j$. The squared coefficients of the $j$th
   tag are the individual summands in (3) divided by $E_q(S_j)$,
   including an entry for each earlier parent. Apply the inverse
   of this short distribution preparation separately at each step.
   This clears the source registers on all legal histories. Projecting
   onto a single source would lose interference where the baseline
   and multiple parents can generate the same label.
7. On legal histories rotate a success flag with amplitude
   $\sqrt{P(x)/(4Q(x))}$. Compute the ratio as a product of
   $A_q(S_j)W(S_j)/((k-j)E_q(S_j))$ with an overall factor $1/4$.
   No tiny history probability needs to be stored. Reverse the
   deterministic work, including heavy and light tables. Check
   validity in the flag calculation before reversing the test.

The resulting clean success component is exactly
$\tfrac12\sum_x\sqrt{P(x)}|x\rangle$ in the ideal arithmetic model.
A phase flip on success followed by reflection about this launch
implements one exact amplitude amplification step. The latter
reflection uses the whole preparation, its physical inverse and a
zero-work test including the **current batch** outputs. The retained
strip and earlier completed batches are control data, excluded from
that test. Thus the reflections act separately on each history and
geometry. No postselection or measurement is involved. An inactive
$k=0$ batch bypasses the entire walk.

After amplification, for each selected physical content $c$ apply
the sign $\sigma^{\#\{c'<c\}}$ counting the then remaining
physical contents. These counts use interval prefixes and earlier
selected labels. The product gives the inversion gauge in physical
contents, including for vertical strips. Group the selected prefixes
by chain, shorten the records, and convert selected contents to the
actual box coordinates. The update inverts by joining the removed
prefixes back to the remaining records. In a statement of the
isometry with the original chain list retained, erase any duplicate
list by XOR. In the reverse conversion recover the original chain
list from the word by stable grouping.

For successive batches the next $t$ slots depend on the retained
total length and the public batch number. Equivalently store the
chronological word in padded $T$-slot blocks and perform one final
sorted gather against the deterministic block lengths. The inverse
uses the same lengths. No scan of the $H$-slot output is needed
per batch.

## 4. Arithmetic and coherent error

All input-dependent work can use fixed-width reversible arithmetic.
The [chain oracle](chain-oracle.md) supplies $a_q$ to prescribed
relative accuracy with polylogarithmically many bits per chain.
Its initial construction uses $\widetilde O(m)$ gates over the
whole strip. For the $T$ final label queries, route copies of the
relevant chain data by a batched sorted join, including duplicate
requests. Only the $O(m/T)$ heavy headers are searched sequentially.
No adaptive light-table lookup is needed in a proposal step.

Here are sufficient precision rules for the implementation argument.
They concern legal prefixes. The masks for integers, empty children,
chain eligibility, cancelled residues, invalid histories and inactive
slots are exact. Round multiplication and division to relative
accuracy $\eta$ on positive inputs, keeping zero exact. Values can
use a signed binary exponent and $O(\log(1/\eta))$ mantissa bits.
For products of at most $O(n)$ positive polynomial-sized ratios,
even the conservative exponent range $O(n\log(n+2))$ requires only
$O(\log(n+2))$ exponent bits. Addition of nonnegative numbers
preserves the larger relative error of its operands before rounding.
Skip negligible aligned mantissas at a relative cost at most $\eta$.
The relevant sums can also be accumulated on a common fixed-point
grid since every nonzero source weight is inverse polynomial on the
legal support.

* Products in (2) and the analogous residue calculation use only
  positive ratios and exact zero masks. A maintained heavy head has
  one chain evaluation and at most $O(T)$ multiplicative updates
  from that evaluation. At a move, recompute from the original
  chain oracle, avoiding any division by a zero predecessor.
  Relative errors are $O((T+1)\eta)$ by multiplication of
  $1\pm\eta$ factors. The same estimate applies to direct products
  for the $b_p$. In particular a coherent threshold branch requires
  no separation hypothesis about the distance to $C/4$.
* Form probability splits from two nonnegative sums, never by
  subtracting nearly equal probabilities. Balanced trees for
  $B_q$, the small table, the residue distribution, the category
  choice and the inverse tag distribution accumulate relative
  error $O((T+\log(n+2))\eta)$. The derivative of the half-angle
  $\arctan\sqrt{v/u}$ in the log ratio is at most $1/4$.
  A zero child has an exact endpoint rotation. Hence these state
  preparations can use the [probability rotation circuit](../compiler/exterior-angle-compiler.md)
  with $O(\log(n+2)+\log(1/\eta))$ bits. The ideal residue sum
  used for the category weight is $j$. Re-normalizing rounded
  positive residues to their own sum perturbs each nonzero
  probability by the same order.
* On a legal history, all conditional products used in step 7
  are positive. The ratio accumulated there has relative error
  $O((T+1)(T+\log(n+2))\eta)$ by the same product bound.
  Every partial product is at most $e^{1/2}$ before the factor
  $1/4$ by (5). Hence there is constant slack in the success
  rotation. Its half-angle error is bounded by a constant times
  this relative error. Before the probability rotation, round
  the final probability down to a fixed-point mesh at most
  $\eta^2$. A smaller probability can be set to zero. Since
  $|\sqrt{x}-\sqrt{y}|\le\sqrt{|x-y|}$ and the complementary
  probability has constant slack, this adds $O(\eta)$ angle error
  even for exponentially small ratios. Conditioning the flag on
  the exact validity test prevents success on every illegal history.

For example put $N=n+2$ and target per-strip error $\epsilon\le1$.
Taking $\eta=c\epsilon/N^{10}$ with sufficiently small universal
$c$ suffices for these arithmetic estimates. There are $O(N)$
batches, each with $O(N)$ conditional distribution preparations
of depth $O(\log N)$, each layer a direct sum of rotations, with
at most $O(N^2\eta)$ error per layer. This leaves slack for
a constant number of whole-launch uses and endpoint conversions.
Choose elementary rotation arithmetic error at most $\eta$ and
share an additional $O(\epsilon)$ among all synthesized occurrences
by an ordinary unitary hybrid. Public rotations admit phase-safe
synthesis with polylogarithmic overhead as in the
[exterior compiler](../compiler/exterior-compiler.md). These asymptotic
estimates use precision-parametric arithmetic.

One can restrict the comparison to **successful amplitudes**.
For this argument take public rotations ideal first. At every
step the future update depends on the selected prefix alone.
All arithmetic decisions are deterministic functions of those
labels and the retained control tables. No later proposal changes
earlier coordinates. Thus paths that have already left the
legal-prefix tree cannot return to it. Project onto still-legal
prefixes after each proposal in the analysis only. The projections
are contractions and the estimates above telescope on this
subspace. Include the inverse light sampler and inverse tag
distribution in the comparison, so any residual source record
is charged even on success. For an ideal output $|v\rangle$,
a physical launch $|\psi\rangle$ and its good component
$g=\Pi_{\rm good}|\psi\rangle$, this bounds
$\|g-|v\rangle/2\|$ including workspace. No quantitative
approximation of the rejected part is required. A single
physical amplification iteration returns exactly
$$
  (1-4\|g\|^2)|\psi\rangle+2g .
$$
Its distance to $|v\rangle$ is at most
$8\|g-|v\rangle/2\|$, using $\|g\|\le1$.
This includes every unclean branch. The circuit and the reference
preserve their input geometry through the batch, so the bound
on each geometry gives a direct-sum bound with arbitrary
entanglement. Apply a unitary hybrid over the reversible batch
updates. The adjoint gives the same clean error on the ideal
signed-vector image.

## 5. Cost and checks

Computing all initial weights and the chain data, jointly preparing
the light draws, reversing unused draws and performing the final
interval joins take $\widetilde O(m+T)$ gates per batch.
At a proposal step the heavy table costs $\widetilde O(m/T)$,
including the distribution, rank erasure, update and access to
the one moving head. The $j$ residues can be computed from scratch
in $\widetilde O(T^2)$ gates. Directly using the earlier $T$
labels to refresh a moving head costs $\widetilde O(T)$ more.
The $T$ source inverses and success ratios can use the same
arithmetic again. Keeping and reversing these tapes, the current
batch's zero test and the constant number of amplification calls
therefore cost
$$
       \widetilde O(m+T(m/T+T^2))=\widetilde O(m).
$$
The input word need only be gathered once at its external interface.

Use $\lfloor H/T\rfloor+\operatorname{bitlength}(T)+2$ public
batch calls. While $k\ge2T$ each call consumes $T$ boxes.
Below $2T$ the remaining length is at most $\lceil k/2\rceil$
after each call until the last singleton. Empty calls have a
coherently masked action. This gives
$\widetilde O(Hm^{2/3})$ including the case of small $m$ for
which $T=1$. The same estimate applies to the inverse.
The bound uses $m\le H$, and a zero-capacity run has no calls.

Run the checks in the configured environment.

    .venv/bin/python -m pytest -q tests/test_skew_batch.py

The tests exhaust all sets of one to seven contents from an
eight-point grid and all true histories at the tested batch width.
They compare rational updates with the raw one-box law, including
blocked and newly legal labels, and check the incremental heavy-head
updates against full recomputation. Small tests may force larger widths
to exercise multiple steps. They check the local inequalities
independently of the public constant-amplification bound.
The sign test uses all permutations of selected examples through
six boxes with both signs and compares the concatenated amplitudes
to the independent pair product.

A separate example uses the actual public choice $m=8192,L=27$,
$T=3$ and $D=\{0,1,\ldots,126,128\}$. The cap allows a much
larger coherent strip than this input. The long chain is heavy,
and the singleton has weight $1/128<C/4$. After choosing zero,
the singleton can arise from either the baseline or an offset.
The check applies an explicit inverse source rotation on every
legal history, followed by the two reflections with all rejected
amplitudes collected into their orthogonal direction. The proposal
mass on legal histories is approximately $0.94471329$. The simulated
output error including the rejected direction is below $3\times10^{-15}$.
Counting only the valid trials and renormalizing them would not
test this procedure.
