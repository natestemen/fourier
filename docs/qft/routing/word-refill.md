# Filling unused letter capacity without changing a Young tableau

A binary merge on $m\ge2$ letters can use **one fixed histogram**
of $p$ positive and $p$ negative names, each repeated $t$ times,
where
$$
 d=\lfloor\sqrt m\rfloor,\qquad p=d+2,\qquad t=d+3,\qquad
 N=2pt=2m+O(\sqrt m).
$$
This combines the leading constants of the two separate
[prefix and alphabet bounds](uniform-words.md#4-approaching-twice-the-active-size).
It also keeps the $O(m)$ retained bits per merge in the physical
signed-chain convention. There are still at most nine one-sided
word calls per node and four passes of the tree. All other gates
are quasilinear. The word extractor is still a hypothesis.

The improvement over [private subletters](uniform-words.md#7-the-smallest-alphabet-by-choosing-both-cuts-together)
is a circuit for reusing partially filled letters. It prepares a
known tableau in a bounded histogram without measuring a rare
weight. There are two independent issues. The new state must
have the prescribed tableau, and its transfer history must be
erasable even when a name gets letters from several donors.

## 1. Refilling a positive seed

For any diagram $\gamma$ of size $s$ and any frequency cap $t$,
the number of positive names needed for its column-reading seed is
$$
                q=\max\{\ell(\gamma),\lceil s/t\rceil\}.
$$
These two lower bounds follow from horizontal Pieri and capacity.
The empty diagram uses no names. The circuit below has a gate
bound $\widetilde O(m)$ in the regime $s\le m$, $q\le p$,
$t=d+3$ of the theorem. We use the ordinary action on positions.

Start with $a_i=\gamma_i$, padded with zeros to $q$. In each
column $c$ take the normalized alternating sum of the row names
with $a_i\ge c$, in increasing row order as the positive reference.
The product of these column wedges is the
[positive seed](uniform-words.md#2-preparing-a-copy-for-every-child-shape).

Process all donors $a_i>t$ in **decreasing row index**, hence
nondecreasing length. Fill receivers $a_j<t$ in **increasing
row index**, hence nonincreasing length. Move as many letters
as possible from the current donor down to its target $t$ or
until the current receiver reaches $t$. Advance whichever is
finished. Total spare capacity suffices. This gives a list of
at most $q$ transfers $(i,j,r)$ with deterministic amounts $r$.
It can be obtained by intersecting the cumulative intervals of
surpluses and deficits.

For a transfer let $I,J$ be the columns currently containing
$i,j$. On every branch $J\subseteq I$ before this transfer.
At the start of donor $i$, all earlier transfers to any receiver
used columns within the original length $a_i$. Each receiving
row also started shorter than $a_i$. Within this donor, only
the first receiver can have been partially filled before.
Every later receiver has its original initial interval contained
in all preceding receivers' original intervals. A transfer to a
preceding receiver avoids that entire interval. This proves the
inclusion at every step.

Choose uniformly $r$ columns of $I\setminus J$ and replace
$i$ by $j$ in its original wedge slot in each chosen column.
Never sort the slots without accounting for the wedge sign.
The count $\binom{|I|-|J|}{r}$ is independent of prior choices.
It is nonzero since a donor finishes with at least $t$ letters
and a receiver with at most $t$.

### The tableau is unchanged

On the full ordinary tensor space put
$$
             E_{ji}=\sum_{b=1}^s (|j\rangle\langle i|)_b.
$$
It commutes with position permutations. On a column wedge the
action is zero if $j$ is present or $i$ absent, and otherwise
replaces $i$ by $j$ in its slot. Hence $E_{ji}^r/r!$ is precisely
the sum over these unordered column choices. There is no hidden
Young matrix coefficient. The product of the divided powers
commutes with every position generator. It preserves the type
and column-reading tableau provided the vector is nonzero.

In each column compare the final set of names with its initial
set. List missing donors in donor order and new receivers in
receiver order. **Match the two lists by rank.** Each has no
repeated name there and every transfer is monotone in both
orders. Thus the matching recovers every transfer in that column.
The same argument works at any intermediate step. Distinct
histories have disjoint supports on the column sets. The sum is
therefore nonzero, and uniform local choices give exactly the
normalized product of divided powers. This proves the seed
identity without implementing a nonunitary operator.

### The sampler and erasure

We give the cost argument because a scan of a large donor for
each of its receivers could be superlinear. Process donors one
at a time. For a donor of initial length $a_i$, list receiver
requests $1,\ldots,L$ with repeats according to their transfer
amounts. At the start of this donor let $S_l$ be the columns
where the requested receiver is absent among $1,\ldots,a_i$.
Then $S_1\subseteq\cdots\subseteq S_L$. At most the first
distinct receiver has any prior additions. They fit on a
carry of $t$ records between donors.

Order the $a_i$ columns by first eligibility, ties by column,
putting never eligible columns last. Now $S_l$ is an initial
segment of length $b_l$. Choose independent uniform ranks
$$
                     z_l\in[1,b_l-l+1].
$$
Take the $z_l$-th unused column at draw $l$. All earlier draws
belong to that initial segment. This produces exactly the ordered
draws without replacement. Convert all ranks together by the
[insertion decoder](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
in reverse position order, appending rank-one draws for the unused
suffix and public padding. The inverse recomputes the ranks.
Sort draws to each receiver by column. Conditional on the chosen
subset the order is an independent uniform permutation, so extract
its ranks and reverse uniform permutation preparation to erase it.
The subset form determines all data needed by the next donor.

More explicitly, assign public capacity $\lfloor m/i\rfloor$
to donor $i$ for $1\le i\le p$. Use zero active length for
non-donors. A sorted join on the requests and initial receiver
lengths locates the first eligible group at each column. Correct
membership for the first group with the carried column list.
If membership fails only because of this correction, the next
group is eligible whenever it exists. The same lists give $b_l$
by prefix counts. Update the carry for the last unfinished
receiver by a sorted union. The total capacity for donor arrays
and carry updates is
$$
            O\left(\sum_{i=1}^p\lfloor m/i\rfloor+pt\right)
                  =O(m\log(2m)).
$$
All schedule data, eligibility lists and carries can be computed
from the input shape and the transfer subsets. Uncompute them
in reverse order after writing the subsets. No quantum memory
lookup is required.

Finally prepare independent uniform permutations with parity
on the resulting column slots, retaining the original order for
signs. Column $c$ has public capacity $\lfloor m/c\rfloor$,
again summing to $O(m\log(2m))$. The produced word recovers
the transfer subsets by the
rank matching above and then recovers every column permutation.
Sorted joins therefore erase the histories and permutations
coherently. Including reversible arithmetic and ordinary
synthesis with polynomially divided error gives the claimed
$\widetilde O(m)$ gates and temporary space. Conditional on
the shape the output histogram is deterministic.

### Negative letters

For the lower part $B$ use this construction on $\gamma=B'$.
Relabel the names as negative and give the whole word a phase
equal to the inversion parity of its absolute names. An adjacent
exchange toggles this parity exactly for unequal names. Thus the
signed action after relabeling equals the original action twisted
by sign. Its type is $B$ and the column-reading tableau of $B'$
becomes the row-reading tableau of $B$ up to phase, by the
transposed contents. This is exactly the input needed for
[tableau substitution](uniform-words.md#1-two-operations-on-an-opaque-output).
The same calibration removes the phase.

## 2. Paying for the two children

Use the [joint cut](uniform-words.md#7-the-smallest-alphabet-by-choosing-both-cuts-together)
with the new price from §1. Put $h=p+1=t$. For each child
$\lambda$ and $0\le u<h$ take the largest number $r$ of
initial rows satisfying
$$
            r\le u,\qquad \sum_{i\le r}\lambda_i\le hu .
$$
The price of the lower part in negative names, capped at failure,
is
$$
   f_\lambda(u)=\min\left(h,\max\left(\lambda_{r+1},
               \left\lceil\sum_{i>r}\lambda_i/h\right\rceil\right)\right),
$$
with missing rows zero. Both prices are monotone in the cut,
in opposite directions. The full price lists are obtained by
prefix sums and sorted predecessor queries. We claim
$$
       \sum_{u=0}^{h-1} f_\lambda(u)\le|\lambda|+2(h-1).       \tag{1}
$$

Take the first $l$ rows of length at least $h$, of total area
$A$. Write $w=\lceil A/h\rceil\ge l$ and let $b_i$ be the
remaining lengths. Charge $h$ per budget below $w$, at most
$A+h-1$ total. For $u=w+e<h$ one can take these $l$ rows
and the next $e$ rows when present. If $E=\sum_{i>h} b_i$,
the remaining area is at most $h b_{e+1}+E$. Thus
$f_\lambda(u)\le b_{e+1}+\lceil E/h\rceil$. Summing the latter
charges costs at most $\sum_{i\le h} b_i+E+h-1$. This proves
(1), also when $w\ge h$.

Across both children $\lambda,\mu$ this gives
$$
   \sum_{u=0}^{h-1}\big(f_\lambda(u)+f_\mu(h-1-u)\big)
     \le m+4(h-1)\le (d+3)^2-1=h^2-1 .
$$
Thus some split needs at most $p=h-1$ names of either sign.
Use disjoint names for the children and the seed of §1 for
each part. Apply the same column shuffles, tableau substitutions
and prefix padding as in the [nine-call construction](uniform-words.md#3-the-whole-binary-merge).
This proves the stated size and gate overhead. There are $2p$
runs of length $t$ in the full histogram. The signed-chain
implementation still stores $O(p)$ boundaries of $O(\sqrt m)$
bits apiece, separate from temporary scratch.

[Exact seed checks](../../../tests/test_word_refill.py) compare
ordered rank draws with all unordered choices, reconstruct the
histories and verify every Jucys–Murphy eigenvalue directly
on signed and unsigned words through nine positions in selected
examples. [Cut checks](../../../tests/test_uniform_words.py)
enumerate the price inequality on small shapes. They verify
the algebra and choices, without synthesizing the remaining
one-sided word transform.
