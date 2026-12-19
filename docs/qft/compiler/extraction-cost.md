# Extraction and supported-action wiring at one grid

The [counter](../../../experiments/extraction_cost.py) supplies an additive
Clifford+$T$ ceiling for the exact controls of the
[finite one-grid layout](../routing/slab-free.md#7-finite-sizes).
It includes the two regular actions on the initial permutation, changes
of seed at the cut, both final unsorts, right and left carrier restoration,
rank encoding, live masks and ordinary input and output. It excludes
the direct Fourier children, each adjacent Young generator, uniform
digit preparation, ordinary-to-compressed interfaces and the cells.
Use [the direct gate conventions](direct-clifford-cost.md), including
15 gates per CCX. This is a finite-size implementation using fixed
quadratic scans. The asymptotic recursion uses faster sorting routines.

Take balanced consecutive chunks of lengths $\lfloor n/m\rfloor$ or
$w=\lceil n/m\rceil$, $2\le m\le n$, on each axis. Let $s$ be at
least $\operatorname{bitlength}(n)+2$. A position, coordinate, count,
band or offset fits $s$ bits, including offsets through $2n$. Use
$a_r$ from the existing [ranked caps](../../../experiments/slab_crossover.py).
For $v\le n$ let
$$
 A(n,v)=2000snv+5000sv^2,\qquad B=m\operatorname{bitlength}(w).
$$

| Component | Upper bound |
| --- | ---: |
| Ordinary input and output | $1000sn^2$ |
| Saved shapes, seeds and band records | $2m\cdot 10000sw^2$ |
| Grouping maps and initial relabelings | $2\cdot5000s(n^2+B^2)+2A(n,n)$ |
| Chunk extraction and restoration | $8m A(n,w)$ |
| Changes at the cut | $4m\sum_r A(n,a_r)$ |
| Final unsort controls | $2A(n,n)$ |

There are two axes. Each chunk uses an extraction and adjoint to
save its index, and another such pair to restore it. Each rank uses
one extraction and adjoint on each chunk, including empty slots. The
two initial relabelings and two final actions are charged at full
width. In particular, $A$ covers all classical wiring of **one**
extraction in either direction, with a further allowance for transfers
between a pair of them.

## Register contract

Use the [ordinary singleton frontier](../routing/band-grid.md#2-the-uncompressed-boundary-of-a-partial-transform).
At each position on each axis store its opposite partner, zero for a
nonflat step, and the absolute row and column of the added or removed
box, both zero for a flat step. Initially the domain array contains
the one-line permutation. Compute the reciprocal partner array by
comparing every image with every public position, XORing the unique
domain label on equality. Each initial action is a literal relabeling
of the matching. At the cut the two ordinary arrays contain the new
matching and boxes, with no saved copy of the input. At the end both
partner arrays are zero. The label order on each axis is increasing,
including the axis with reversed boundary traversal. Keep the
absolute coordinates through the final unsorts and restorations.

On output, each column coordinate can be erased by XORing the number
of preceding or equal labels in its row. Compute each final row length
by counting matching row labels on one tableau. Equality and a
one-bit increment use at most $(19+25)s$ on a fresh sum. Computing
each of the three arrays, copying and reversing is at most $90sn^2$
per array. The reciprocal input array costs at most $40sn^2$.
Together these fit the interface charge.

Every word scan below may use fresh intermediate bits, copy the
desired output and reverse. Pairs of records need no random access.
A conditional XOR costs $15s$, a conditional swap $17s$. The fresh
costs of equality, mux, comparison and addition are at most
$19s,19s,60s,25s$ as in the direct counter. A comparison on a key
of $h$ words costs at most $60hs$ using concatenation. The implementations
can erase a comparison after each hit, or a running sum after each
destination, avoiding quadratic saved history.

## One supported action

The selected length $a\le v$, zero-based offset $p$ and the group
element $g$ on $[a]$ are coherent. Extend $g$ by fixed points to $v$.
Run the following steps for every slot, even if $a=0$.

1. Compute $x_i=p+i$, $z_i=p+g(i)$ and $[i\le a]$. Gather the three
   fields of slot $x_i$ into local slot $i$ by scanning all $n$
   axis positions and doing a controlled swap on live equality.
   The local tail stays zero.
2. Write $U$ for the active local slots, detected by live slots with
   zero partner. Fill the bits of $gU$ by comparing $g(i)$ with
   every public destination. Compute prefix counts $r_i$ of $U$ and
   $r'_j$ of $gU$. Gather the word $r'_{g(i)}$ for each $i$ and
   write it at position $r_i$ for $i\in U$. The resulting permutation
   on the live prefix is
   $\operatorname{rank}_{gU}g\operatorname{rank}_U^{-1}$.
   Extend it by fixed points. Only partner fields and $g$ control
   these computations.
3. Gather the active boxes in order by controlled swaps into packed
   slots $r_i$. Apply the [whole-band representation](../routing/band-grid.md#action-of-a-whole-band-at-a-cut)
   on these absolute coordinates, then scatter in order to the slots
   of $gU$ using $r'_j$. No pre-action copy of the boxes survives.
   Clear the ranks and all subset controls before changing the
   partner fields. The [executable helper](../../../experiments/extraction_cost.py)
   `supported_action` emits these gates around a supplied action.
4. Move the local partner field at $i$ to $g(i)$ by XOR into a fresh
   array, swap and erase via the inverse map. On the opposite axis
   replace every partner $x_i$ by $z_i$ when live. To do this XOR a
   copy of the old array into fresh words, then XOR $x_i$ and $z_i$
   there on each live equality. Swap and clear the old array using
   the reverse substitution. Scatter the three fields back by the
   same offset comparisons as in step 1. Clear the offsets and masks.

For a regular action there are no active boxes. For a completed
tableau there are no pending edges. The same schedule works in these
cases and the corresponding empty operations can be omitted. Updating
both arrays at each call allows the next axis to recompute ranks from
the transported matching.

### Fixed-point padding and rank conversion

Prepare the independent factorial digits of $g$ with inactive slots
zero. If generated as zero-based labels, increment each live digit
once into its $s$-bit slot, including the deterministic first digit.
Supply the public digit $i$ in each inactive slot by masked XOR.
Decode to one-line form by the inverse of the
[direct input conversion](direct-clifford-cost.md#gate-ceilings).
After the supported action, restore the digits by reversing this
operation. They are ready for a direct Fourier child on encoded
input. The adjoint follows the inverse schedule. The same conversion
encodes the rank permutation inside step 3 and is reversed afterward.
Each encode or decode costs at most $500s\binom v2$.

For rank digits $d_i$ apply in increasing $i$ the generators
$s_{i-1},\ldots,s_1$ masked by $d_i\le j$ at $s_j$. This is the
direct transversal convention. For $i>|U|$ the rank digit equals
$i$, disabling the entire group of gates. Every other gate operates
within the actual prefix. Thus the fixed $v$-slot implementation may
leave the unused coordinate wires blank. It never reads an endpoint
to construct fictitious boxes. The enabled generators already have
the correct coordinates. Disabled ones use safe total arithmetic
and clear their controls. This simplification relies on using the
adjacent schedule at the child. It would require a separate proof
for a recursive action. The [tests](../../../tests/test_extraction_cost.py)
check every permutation and every tail length through size seven.
They also execute the inner matching and rank gates on all subsets,
group elements and sizes through capacity five, in both directions.

### Costs inside $A(n,v)$

* Offset sums, masks and their inverses take at most $240sv$.
  Gathering and scattering each use at most $110snv$, from one
  equality, a live conjunction, their reversals and three controlled
  word swaps. Opposite-axis substitutions cost at most $210snv$ for
  both directions, including copies and swaps.
* Local flags, the two prefix counts and the identity tail with
  reversals take at most $550sv$. Each of the moves of active bits,
  destination ranks, packed permutation entries and local partner
  words needs at most $100sv^2$ in each direction for equality,
  conjunction, conditional XOR and control erasure. The gather and
  scatter of boxes cost at most $110sv^2$ each. Four rank
  conversions cost at most $1000sv^2$ total. The extra live masks,
  loading and erasing the identity tail of $g$, swaps of arrays and
  digit corrections fit $500sv$. These fit $5000sv^2$ in total.
* The remaining $snv$ allowance pays for selecting offsets and
  seeds, data transfers and cleaning them as described below.

## Saved shapes and schedule

Use the [real carrier extraction](../routing/carrier-resources.md#2-what-is-called-by-an-extraction).
At initial exposure copy the shape, swap the exposed last index into
its saved register and XOR in the initial seed computed from that
shape. Reverse the extraction. At restoration erase the known final
seed against the same saved shape, return the saved index and erase
the saved shape against the exposed one. At the cut XOR the difference
of the two known seed row words into the exposed last index. It
interchanges the desired pair and acts as identity when they agree.
Only its action on the known seed is needed. This is coherent in
the shape and all multiplicity labels.

For each saved chunk, compute the interval of each complete-row band
by row-length prefix sums. Generate one record per original label
in row-reading order. Compare the label with every row interval to
obtain the row, within-row column and band (the latter is public for
each candidate row). Compute each record's rank in the order
(band, column, row) by pairwise comparison and counting. Scatter
by these ranks to obtain the column-reading seed within each band.
The image seed starts in column order and finishes in row order.
The domain seed does the reverse. The run labels and positions in
either order are now available for the ordinary interfaces. Pass
band delimiters, the two orders and actual lengths to each region
conversion. Its own compression and cell calendars are separate.

For every band with at least two nonempty rows and two columns,
count how many other such bands in that chunk precede it by
decreasing size, breaking ties by original index. A band outside
this selection has identical seeds. For each public rank slot look
up the selected start and length by equality scans. Use size zero
if absent. There are at most $w$ bands per chunk. Counts, keys
and the H and V seeds can be built within $10000sw^2$ per chunk,
including erasure. One explicit budget per ordered pair in each
direction is $500s$ for interval assignment and row prefixes,
$500s$ for comparison and ranking, $500s$ for scattering and run
labels, $1000s$ for lengths, nontriviality and band ranks, and
$1000s$ for the selected offsets and their records. The keys have
at most three words, each scatter has at most four fields and
each counting step adds a single bit or a length.

On each axis compute grouped band offsets by comparing all $B$
band records and summing earlier lengths. Use decreasing band keys
on the image axis and increasing keys on the domain, stable by
chunk. Compute the grouping permutation of the $n$ positions by
the corresponding stable rank count. Materialize its inverse by
equality scans. Each of the two ranks uses at most three key words
and one addition per pair. Even with the inverse lookup, copies,
padding and complete erasure these fit $5000s(n^2+B^2)$ per axis.
These controls depend solely on saved shapes. Keep them through
the two output unsorts and erase them before releasing the shapes.

For an extraction, select its grouped and original offsets by
comparing the rank with each of at most $w$ bands in its chunk.
Read both seed rows for each of the $v$ slots by scanning the $w$
chunk positions with the original offset. Subtract the band's
initial row minus one for translated band indices. Use the live
mask to keep padding zero. In each direction $200sw$ suffices
for record selection with up to four controlled copies, $200swv$
for the two seed lookups and $150sv$ for offsets, translation,
masks and transfers. Their sum, doubled, fits $1100snv$.
Together with the global gathers and substitutions this is below
$2000snv$. In particular all controls that depended on the old
matching or the extracted indices are cleared before they cease
to be recoverable.
