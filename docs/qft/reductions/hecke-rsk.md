# Reversible RSK and its inverse in three-halves gate cost

Let $P,Q$ denote the insertion and recording tableaux of the
one-line word $g$. For public $a,b\ge0$ and the promise
$\lambda_{a+1}\le b$ on their common shape, the map
$$
               |g\rangle\longmapsto |P,Q\rangle
$$
and its inverse have **exact clean** circuits with
$$
       \widetilde O\big(n(1+a+b)\big)\ \text{gates},\qquad
       \widetilde O(n)\ \text{workspace}.
$$
Take $a=b=\lfloor\sqrt n\rfloor$ to cover every permutation,
since $(a+1)(b+1)>n$. This gives an unconditional
$\widetilde O(n^{3/2})$ reversible conversion for the
[signed Hecke endpoint](hecke-crystal.md) by adding the phase
$(-1)^{\sum_i(i-1)\lambda_i}$. It gives quasilinear cost on
polylogarithmic fat hooks. It leaves open a quasilinear
classical reversible circuit on all inputs.

The row description, reversal symmetries and strategy of taking
only the first few rows and columns are classical. See
[Tiskin, ESA 2022, Definition 7, Theorem 12 and §3](https://drops.dagstuhl.de/storage/00lipics/lipics-vol244-esa2022/LIPIcs.ESA.2022.86/LIPIcs.ESA.2022.86.pdf#page=4).
The circuit details here are a fixed-wiring row algorithm, a way
to invert **one row by a forward row**, and a way to reconstruct
the still narrow instance when inverting the entire correspondence.
These avoid charging random access to a search tree or retaining
the history of all rows.

## 1. One row by sorted scans

At any stage keep points $(x,y)$ with distinct times $x$ and
distinct values $y$. The initial points are $(i,g(i))$.
Treat the values in increasing time order as a word, with
their original time labels used for recording. Define
$$
     d(x,y)=1+\max_{u<x,\ v<y}d(u,v)
$$
where the maximum of the empty set is zero. This is the length
of the longest increasing subsequence ending at $(x,y)$.

Process a row by the usual insertion rule. Replace the least
current value larger than $y$ by $y$, sending the displaced
value to the next row at time $x$. If none is larger, append
$y$ and put $x$ in the recording row. The affected slot is
exactly $d(x,y)$. Indeed after each prefix, slot $i$ holds
the smallest possible final value of an increasing subsequence
of length $i$. The longest length extendable by $y$ is the
number of slots with values less than $y$. Only the next slot
can improve or be created. This proves the invariant.

Group the points by $d$ and order each group by time.
Its first time is the corresponding recording entry, its
last value is the insertion entry. Each noninitial point
in the group sends a new point to the next row, with its
own time and its immediate predecessor's value. Thus one
row outputs two increasing lists $T,H$ of final values and
append times, and a new point set $B$ of bumps. Repeating
this computes ordinary RSK since each row receives the
bumps from the preceding row in their original time order.

Here is a circuit for all the $d$ values. Sort by increasing
value and initialize each score to 1. In a recursive interval
assume each incoming score already incorporates all predecessors
strictly to the left of that interval in value order.

1. Solve the lower half recursively, obtaining its final scores.
2. Sort the two halves together by time with a half bit on
   each record. Take prefix maxima of scores from the lower
   half only, starting at zero. At each upper record raise
   its score to at least one plus that maximum.
3. Restore value order and solve the upper half recursively.

The lower scores cannot depend on the upper half. Step 2
therefore supplies exactly the missing earlier contributions
to the upper half. Singleton intervals finish the calculation.
The halves have fixed public sizes, with unused records padded
after real ones and ignored in the scans. Each recursion level
costs $\widetilde O(n)$ gates by sorting networks and scans on
logarithmic words. The two calls are sequential. No small depth
is assumed. Grouping by $(d,x)$ and taking neighbors uses one
more sort. The complete out-of-place calculation of a row
can be reversed after copying its answer, using
$\widetilde O(n)$ gates and space including its temporary tape.

## 2. Inverting a row by changing signs

Given $(T,H,B)$, undo the steps in decreasing time, starting
from the sorted active row $T$. At a bump $(x,z)\in B$ take
the largest active value $y<z$, output $(x,y)$ and replace
$y$ by $z$. Indeed when $z$ was bumped, its replacement was
smaller and every later slot was larger than $z$. At $x\in H$
output and remove the maximum. The two sets of times are disjoint.

Negate the active values. Both operations can now be implemented
as insertions into one ordinary forward row.

* Prepend the negated elements of $T$ in increasing order, so
  their effect is to initialize that row.
* Process the reverse-time requests in order. For a bump request
  use input $-z$. For a removal request use a fresh dummy strictly
  below every negated real value, with all dummies used in
  **increasing** order.

On a bump request the displaced value is $-y$ by the successor
rule of §1. On a removal request it is the least negated real
value, again $-y$, since all earlier dummies lie below the new
dummy. Dummies occupy an initial segment and are never displaced.
On valid data every request produces a bump. The resulting
point set, with the request times restored and the values negated,
is the desired input. Use distinct synthetic times for the
concatenated sequence and a sorted join to the original labels.
At most $2n$ points and $O(\log(2n))$ bits per coordinate
suffice.

In particular **each** row update can erase its own input.
Compute $(T,H,B)$ into clean registers, then XOR away the
old points using the inverse just described on a fresh tape
and undo the tape. This is a clean reversible update on the
valid subspace. The opposite update is its literal inverse.

## 3. A width cap for the remaining rows

Peel $a$ rows. The residual point set has a pair of tableaux
obtained by deleting those rows from $P,Q$. Its width is at
most $b$, even if its height is linear. The coordinate sets
remaining on the two axes may have gaps. Standardize each by
rank and retain the two sorted alphabets, or use reversals
within those ordered alphabets. RSK respects both relabelings.

Write $r$ for reversal of the positions of a word, $c$ for
complementing its values in their sorted alphabet, and $*$ for
Schützenberger evacuation. For a word with pair $(U,V)$ the
[reversal symmetries](https://drops.dagstuhl.de/storage/00lipics/lipics-vol244-esa2022/LIPIcs.ESA.2022.86/LIPIcs.ESA.2022.86.pdf#page=4)
are
$$
        r:\ (U,V)\mapsto(U^\top,(V^*)^\top),
       \qquad
        c:\ (U,V)\mapsto((U^*)^\top,V^\top).
$$
For **forward** computation, peel at most $b$ rows separately
on the reversal and the complement of the residual word. Both
finish because the shape is transposed. Retain the first
tableau from the reversal and the second from the complement,
and transpose each back. This supplies the original remaining
rows.

For the **inverse**, suppose the residual target tableaux are
$(U,V)$. We need a word with the transposed pair
$(U^\top,(V^*)^\top)$, after which reversing positions finishes
the residual task. No evacuation subroutine is needed.

1. Form the word $w(V)$ reading rows from bottom to top, in
   increasing order within each row. Its insertion tableau is
   $V$. Indeed inserting a new upper row sends the former
   entries of each column down by one, as its successive entries
   bump at that same column by row and column strictness.
2. Complement the values of $w(V)$ within the alphabet of $V$.
   Run at most $b$ forward rows and keep the insertion tableau.
   By the second symmetry this is $(V^*)^\top$ with the
   original time alphabet as labels.
3. Start with the empty point set. Apply §2 from the last row
   to the first of $(U^\top,(V^*)^\top)$, using at most $b$
   slots. Reverse positions of the result within the sorted
   time alphabet. Finally attach the original first $a$ rows
   in reverse order by §2.

The same rules give the empty residual word if all points have
already been consumed. In particular $a=0$ or $b=0$ needs
no exceptional nonempty case.

## 4. Registers and cleanup

Store each tableau as a packed list of cell coordinates and
labels, or convert to a row word by sorting. Only $n$ entries
per tableau are ever needed since each row removes from the
point list exactly the number of entries it outputs in that
tableau. Appending a row to a packed list and separating it
again both use prefix counts and fixed sorting networks.
Transposition, gaps in the alphabets, and restoration of the
standardized labels are also handled by sorting and scans.
Use public padded lists of length $O(n)$ and ignore inactive
records. Use empty rows beyond the actual height and truncate
any public cap above $n$.

With the row cleanup of §2, every consecutive sequence of rows
fits in $\widetilde O(n)$ space, even when the number of rows
grows. Only constantly many sequences or copies of their endpoints
are simultaneously needed. The forward and inverse algorithms
each compute their answers out of place by keeping their input,
running these reversible operations, copying the requested output
and reversing the operations. Combine the two out-of-place circuits
to erase the input in either direction. All copying here is basis
XOR. This works coherently by linearity without measuring any
shape or address. The phase for the signed endpoint uses the
parity sum over the cells. No rotation synthesis is needed.

The [classical reference](../../../experiments/reversible_rsk.py)
implements the recursive ranks, both row operations and the
two residual conversions. The [tests](../../../tests/test_reversible_rsk.py)
compare with direct insertion on every permutation through
size seven, try all row cutoffs on larger samples, and check
thin, square and gapped inputs. These verify the combinatorial
maps, separately from the reversible cost argument.
