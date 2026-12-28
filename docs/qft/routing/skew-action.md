# Signed colors for the skew symmetric-group action

**Research derivation, conditional on the signed-grid primitives.**
This note develops the algebraic reduction and shows where a width
estimate fails. The tile formulas and their reversible implementations
need independent verification. All groups use real Young orthogonal matrices, and
all resource estimates use bounded-arity gates, with no free indexed
memory. A tilde hides a polynomial in the logarithms of the problem
size and inverse error.

The [finite color-word reference](../../../experiments/skew_action.py)
constructs the one-sided induction with its nonempty initial chain
and compares the resulting conjugated adjacent generators with direct
Young matrices. Its explicit enumeration serves as an algebraic check.

Let $n$ be a public cap on the ambient size for one entire skew-action
recursion, $M\le n$ the actual ambient size, and $B\le M$ the length
of the skew interval. Put $a=M-B$. The endpoints of the interval are
$\kappa\vdash a$ and $\mu\vdash M$ with $\kappa\subseteq\mu$. The task
is the coherent action
$$
 |g,T\rangle\longmapsto |g\rangle\,\rho_{\mu/\kappa}(g)|T\rangle,
 \qquad g\in S_B,
$$
on a word of the $B$ added box contents. A surrounding tableau and
any multiplicity registers are spectators. This is precisely the
representation action needed in the extraction operation of
[the batched-induction note, §4](../induction/batched-induction.md).
The expensive action in that operation can be reduced to actions on
shorter skew subintervals, using a *virtual* left tableau with a
freely chosen sequence of signed runs. No measurement of the shape,
choice of path within a multiplicity space, or postselection is needed.

## 1. Primitives and conventions

A horizontal run has sign $+1$, a vertical run sign $-1$. A signed
chain stores the shapes between consecutive runs, representing the
normalized skew eigenvectors of [the signed stream](../induction/batched-induction.md)
in their fixed increasing-content gauge. Empty runs act as identities.

The following are the costing assumptions for this reduction.

* An opposite-sign tile with strip lengths at most $h,k$ costs
  $\widetilde O(\sqrt n+h+k)$, including valid shape conversion and
  all phases. See the [exterior-power lemma](../induction/exterior-lemma.md).
* A same-sign tile may stream **either** side. If the side streamed
  has public length cap $w$, and every intermediate shape in that
  tile has at most $D$ rows (or at most $D$ columns), the cost is
  $\widetilde O(\sqrt n+(1+w)(1+D))$. The first term permits a full
  compact boundary conversion once. The inner steps use only the
  smaller representation. In the row case store row lengths directly,
  and in the column case use the transpose with the appropriate phases.
  A prefix of a valid skew order stays inside its endpoint. Thus the
  endpoint bound also holds during skew preparation and its inverse.
  The individual interlacing operations use the near-linear bound of
  [the one-box overlap calculation](../../../NEW_METHODS.md#10-general-balanced-overlap-encoding-why-the-total-can-be-near-linear). In particular a
  claim only for a fixed orientation of the tile would be insufficient.
* Interchanging two neighboring opposite-sign runs in a signed
  chain implements the corresponding **group block permutation** on
  the path, with its full matrix and phases. A bound
  $\widetilde O(\sqrt n+h+k)$ suffices here. This is stronger than
  relabeling the two run lengths. The [exchange reference](../../../experiments/strip_exchange.py)
  checks the relevant formula on small cases.

The signed grid acts between normalized orbit states and signed
chains. The gauge in each image run assigns its old positions first,
then the positions of the new domain runs in their current order.
Each domain run is increasing across image runs and within each cell.
This gives the stars-last convention, including in the presence of
an old prefix. The corresponding ordinary-grid reference is
[double_pieri.py](../../../experiments/double_pieri.py).

## 2. Replace a skew action by a permutation of colors

Let $U$ be the full induction from $S_a$ to $S_M$ at fixed $\kappa$.
An input is an ordered injection $f:[B]\hookrightarrow[M]$ together
with a tableau $P$ of $\kappa$. The representative $t_f$ sends the
last $B$ points to those images and the first $a$ points increasingly
to the complement. In the output basis $(\omega,Q,T)$ its coefficient is
$$
 \sqrt{\frac{d_\omega\,a!}{d_\kappa\,M!}}\,
 \langle Q|\rho_\omega(t_f)|P,T\rangle.
$$
Here $T$ is a path from $\kappa$ to $\omega$ and $Q$ a full tableau
of $\omega$. Define $R(g)|f,P\rangle=|f\circ g^{-1},P\rangle$.
The complement is unchanged, so $t_{f\circ g^{-1}}=t_f(1_a\oplus g^{-1})$.
Orthogonality in the real convention gives
$$
 U R(g) U^\dagger
  =\bigoplus_{\omega\supseteq\kappa}
      I_{Q}\otimes \rho_{\omega/\kappa}(g).
$$
In particular the transpose or inverse of the desired action must
not be inserted a second time.

Choose a tableau $Q_0$ of the supplied endpoint $\mu$ by filling its
long rows first and then the remaining columns, as specified in §5.
Let its consecutive run lengths and signs be $(h_i,\epsilon_i)$.
It is an eigenvector of the left Young subgroup
$A=\prod_i S_{h_i}$ with character
$\chi_A=\prod_i\operatorname{sgn}^{(1-\epsilon_i)/2}$. Each run is
a single straight row or column in this tableau, so its signed-chain
basis vector equals $Q_0$ up to a fixed phase. That phase cancels
between preparation and removal. Use the same order and phases in
both directions.

The right action commutes with the left action. Consequently one may
implement the following conjugation entirely inside the left
$\chi_A$ sector, writing $U_A$ for the restriction of $U$.

1. Supply the virtual signed chain for $Q_0$ and the actual right tail
   $T$ at endpoint $\mu$.
2. Apply $U_A^\dagger$, retaining the whole resulting left-sector
   input, including its old signed chain.
3. Apply the representation of $R(g)$ on the compressed input.
4. Apply $U_A$ and erase the recovered virtual chain. Only the actual
   right tail has changed.

Here $\mu$ and its run layout remain as external, fixed controls.
$U_A$ ranges over **all** output shapes $\omega$ compatible with that
layout and $\kappa$, even though steps 1 and 4 have shape $\mu$.
Projecting onto $\mu$ in the middle or discarding the old signed chain
would invalidate the conjugation.

### Exact compressed input

Partition the images into consecutive runs $A_i$ of lengths $h_i$.
The color word $c_1,\ldots,c_B$ records which $A_i$ contains each
$f(j)$. Let $m_i$ count color $i$. The old chain ends at $\kappa$
and has run lengths $h_i-m_i$ and signs $\epsilon_i$. Negative
lengths or unavailable strips are excluded.

For fixed colors, use the canonical injection assigning the last
$m_i$ slots of each $A_i$ in order of occurrence of that color,
leaving the initial slots to the old positions. An arbitrary injection
of those colors is specified uniquely, for each $i$, by a subset of
$m_i$ image slots and a permutation $\tau_i$ of the assigned points.
Let $\sigma_i$ be the stable shuffle mapping the old-first layout
onto this subset and its complement, preserving order in each.
The normalized sector state sums these choices with factor
$$
 \prod_i
 \frac{\epsilon_i^{\operatorname{inv}(\sigma_i)+
                       \operatorname{inv}(\tau_i)}}
      {\sqrt{\binom{h_i}{m_i}m_i!}}
$$
times the normalized old chain. This follows by averaging the left
character over the image subgroup. The stabilizer of the canonical
injection acts on the old positions within each run, precisely imposing
the old signed chain condition. In particular the old tableau does
not acquire a permutation when switching to another subset by the
stable shuffle.

Applying $R(g)$ permutes the color word by $g$ and changes only the
order of the assigned points within each color. Multiply by the parity
of the induced reordering for each **negative** color. Equivalently,
carry the original occurrence numbers through the permutation and
compute their inversion parity after grouping stably by color. This
uses a fixed sorting network with comparator parity within each color
(or compare the parity of the two stable grouping permutations with
the permutation on the negative sublist). To avoid attributing swaps
of different colors to a single color, one explicit implementation
sorts the records twice by the **same grouped color order**, first
with new position as tie-breaker and then with original position as
tie-breaker, on the compacted negative sublist. The parity of the
second sort is the product of the required signs. Unsort all scratch
after the phase. A fixed permutation network with the inverse routing
calculation updates the word in place. The $m_i$ and old chain are
unchanged. This takes $\widetilde O(B+\#A)$ gates, with $\#A$ the
number of run slots.

## 3. A signed grid for $U_A$ with arbitrary right labels

Divide the $B$ consecutive new domain points into chunks of public
size $B'$ with a possibly shorter final chunk. First perform coherent
irrep extraction on each chunk of the color representation. For any
real representation $D$ of $S_d$ the extraction is
$$
 E_D|\psi\rangle=(F_d\otimes I)
 \frac1{\sqrt{d!}}\sum_{u\in S_d}|u\rangle D(u)|\psi\rangle.
$$
If $J_t$ embeds a copy of $\rho_\nu$, real matrix-coefficient
orthogonality gives
$$
 E_D J_t|j\rangle
  =d_\nu^{-1/2}\sum_i|\nu,i,j\rangle\,J_t|i\rangle.
$$
Thus one can save $j$ and a coherent copy of $\nu$, put a prescribed
seed index in its place, and apply $E_D^\dagger$. The seed is a
tableau filling long columns first, then the remaining rows. It
selects a product character on consecutive domain runs. At the other
side of the grid use extraction for the same chunk in its **right
skew representation**, undo the seed replacement, and reverse that
extraction. The extracted shape erases the saved shape. The formula
holds for every multiplicity and intertwines with $U_A$, so the
multiplicity labels need never be computed. Disjoint chunk actions
commute. The action on the color input uses the cheap permutation
above. The action on the output is the shorter skew-action problem.

For a selected right layout let $C_{ij}$ count occurrences of color
$i$ in domain run $j$. Writing $\eta_j$ for its sign, a nonzero
character orbit requires $\epsilon_i=\eta_j$ whenever $C_{ij}\ge2$.
In the compatible case sort each domain run stably by color. The
within-color occurrence order is preserved, including relative to
other runs. Its canonical orbit coefficient has the sign $\eta_j$
raised to the inversion number of this stable sort. Its magnitude
is the reciprocal square root of the multinomial orbit size. This
follows directly by applying the signed color action to the grouped
word. Permuting equal colors gives the same result precisely under
the stated compatibility condition.

Erase the shuffle in this known state coherently. For example, tensor
in uniform permutations inside the equal-color cells. Combining these
with the stable representative of the shuffle gives a uniform
permutation within each domain run after removing the known sign.
The conversion is bijective by sorting back. Undo uniform permutation
preparation with factorial digits. One can use the near-linear
order-statistic algorithm in [§14.6](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding)
in parallel on variable segments. A concrete padding rule assigns a
segment of length $s>0$ to capacity $2^{\lceil\log_2 s\rceil}$,
allocating $O(B/2^j)$ segments at size $2^j$ and sorting by size and
offset. Extend the permutation by fixed points and the uniform digit
preparation by trivial digits, keeping the segment length available.
Use the inverse permutation conversion to erase the old encoding.
The same padding applies to the equal-color permutations. Counts
expand to the $B$ positions by a sorted join of prefix offsets with
position records. All of this costs $\widetilde O(B+\#\text{cells})$,
including erasure, with no allocation per possible tableau.

The resulting basis consists of the old signed chain and the table
$C$. Sweep right runs in domain order. Before the first run the grid
frontier is that old chain, **not** the empty chain unless $a=0$.
At cell $(i,j)$ the length of the image window including the current
stars and the length of the insertion strip through this cell are
$$
 h=h_i-\sum_{\ell>j} C_{i\ell},
 \qquad k=\sum_{r\le i} C_{rj}.
$$
The other boundary shapes are the old endpoint $R$ and already
emitted prefix $S$ of the local tile. In particular
$k=|S|+h-|R|$. Hold only the suffix counts of each table row.
Before a cell, subtract the current count from the current suffix
sum or recover the count by differencing consecutive suffix entries.
The next suffix is unchanged and determines $h$. The tile consumes
the old corner and the current count, replacing them by the new
corner. Neither the old count nor the old corner is retained.
Maintaining suffix entries in place by a reversible triangular sum
makes the last suffix implicitly zero. The inverse sweep recovers
both. There is no permanent copy of the color word, of its histogram,
or of the interior prefix shapes.

The signed stream identity applies because the projection onto each
image character after adding the new domain run is its previous
signed strip interleaved with a normalized stars-last shuffle.
The per-cell factorial normalizations follow by grouping old positions
and successive new subsets in order. Their product is the normalized
image shuffle, since the binomial factors telescope to a multinomial.
Permuting within a cell has the unique compatible character. This
is also obtained by expanding the normalized color orbit just described,
then applying ordinary signed induction in stages. The output of the
grid is the final left chain and the right chain of added strips
beginning at $\kappa$.

The right seed runs must be globally ordered before applying the
cost bounds below. Use a stable partition putting the long vertical
runs first while preserving the order within each kind. On the color
side implement the corresponding block permutation **with its equal-color
signs** before orbit compression. Equivalently convert the table and
include the sign of each crossed pair of negative-color sublists.
On the path side undo the same permutation by opposite-sign run
exchanges before restoring the chunk carriers. Sorting the path
slots without the representation action would be incorrect. Use
public arrays of heavy and light slots, retaining masked empty slots,
so the sequence of interchanges depends only on capacities.

## 4. Local data, endpoint handling and recursion

A recursive call needs its two shapes and the contiguous tail contents.
Obtain all chunk endpoints when expanding the signed chain. They are
already chain boundaries after undoing the run reorder. In the inverse
direction compute them once from the tail and its initial endpoint.
For example aggregate content charges in each chunk using the one-box
update of the Young boundary, then apply the sorted boundary merge to
the successive compact endpoints. The work is
$\widetilde O(B+\sqrt n\lceil B/B'\rceil)$ for all chunk endpoints.
A child action preserves these endpoints, so they erase against the
returning word. There is no repeated scan of the preceding ambient
word of length $M-B$.

The total cost of expanding or absorbing the signed right chains by
last-box recursion is $\widetilde O(B\sqrt n)$ plus the cost of the
boundary conversions. Such preparation and its inverse use the same
gauge and the signed endpoint formula of the batch note. The old
chain on the color side and the fixed left chain on the path side
never need expansion into all their individual letters. The latter
is computed from the supplied $\mu$ by sorted merges of the seed
runs at cost at most $\widetilde O(n+\sqrt n\,\#A)$ and uncomputed
after returning to the same seed. Its possible phase cancels.
Keep the original $\kappa,\mu$ controls and any data outside the
interval as spectators. At the root of the full transform, where
both final chains must be expanded, their combined cost is
$\widetilde O(n^{3/2})$.

A useful caution for variable layouts is that chunk-local color
actions need only the color, occurrence order within the chunk and
the sign of each color. That sign is given by the **public slot
type** after padding. Neither full-chain data nor the outside
occurrences of that color are needed. The ordering inside a contiguous
chunk cannot cross any occurrence outside it. Store a public segment
for the contents of each chunk. Conversion to this layout is by
sorted joins on offsets, not a separate scan of the entire $B$-letter
word for each run. The grouped circuits operate on disjoint intervals
and have fixed schedules.

## 5. What the nonempty initial chain changes

Let $L$ be the threshold for the virtual left seed and $L'$ the
threshold for each right chunk. Fill all rows of $\mu$ longer than
$L$ horizontally, then the remaining columns vertically. Within
each right chunk use columns longer than $L'$ vertically, then
the remaining rows horizontally. After the right reordering of §3
there are four lists. Denote their public capacities by
$A_H,A_V,D_V,D_H$ respectively. One may take, for $1\le B'\le B$,

$$
 A_H=\lfloor n/L\rfloor,\qquad A_V=L,\qquad
 D_V=\lceil B/B'\rceil\lfloor B'/L'\rfloor,\qquad
 D_H=\lceil B/B'\rceil L'.
$$

At run index $i$ in each part of a seed of size $d$ use individual
length capacity $\lfloor d/i\rfloor$ by monotonicity. These bounds
also apply to the remaining lengths after the first runs are removed.
The sum of capacities over the left runs is $\widetilde O(n)$ and
over the right runs $\widetilde O(B)$. Use masked identities on empty
slots. This padding matters for a circuit on a superposition of
layouts, since using the maximum length at every slot can give larger
complexity.

For horizontal × horizontal crossings the shapes in the top $i$
rows of the grid have at most $i$ rows as partitions. Indeed the
chain along those grid rows starts at the empty shape, and each
horizontal strip increases the height by at most one. This argument
works also for the initial old chain. One may pay
$\widetilde O(A_H^2 B)$ beyond boundary costs by streaming the
right length and using the height bound at each step.

**The analogous vertical estimate need not hold.** At the left edge
of a vertical × vertical tile, the initial chain includes old boxes,
irrespective of the number of right runs already processed. For
example let $\kappa=(r)$, $\mu=(r,1,1)$ and $B=B'=2$. Choose
$L\ge r$, $L'=1$ and the right sector $(1,1)$.
The entire left seed then consists of vertical runs. Its first
column has three boxes and the others have one each. With both
new domain points assigned to the first image run, the old prefixes
are successive rows of lengths $1,\ldots,r$. A single vertical right
run already encounters a shape of width $r$. More generally the
initial chain may carry an arbitrarily complicated old boundary.
The example refutes a width bound. It does not establish a gate
lower bound.

A safe costing expression for the grid part alone, using full
compact boundaries on the vertical crossings and streaming the
left length there, is

$$
 \widetilde O\left(
   \sqrt n\,(A_H+A_V)(D_V+D_H)
   +n(D_V+D_H)+B(A_H+A_V)
   + A_H^2 B + n\sqrt n\,D_V
 \right).
$$

Here the first term pays for boundary conversions on every cell,
the next two cover the additive length costs on opposite signs, and
the last two cover the two equal-sign regions. In particular
$nD_V^2$ in place of the last term would require another argument.
Right-side exchanges of neighboring runs, assuming the cost in §1,
add at most
$\widetilde O(\sqrt n\,D_VD_H+B(D_V+D_H))$.
These costs exclude the smaller QFTs and skew actions in the chunk
extractions. In a generic skew action those operations, the choice of
the initial chain, and the count of all calls must be included before
drawing any conclusion about a full QFT exponent.

## 6. Error and cleanup obligations

The conjugation and the carrier replacements are identities of clean
isometries on their stated sectors. With approximate implementations
one may compare complete outputs by telescoping with ideal prefixes
and physical suffixes. The virtual shape, table counts, sign and
permutation work, extracted indices, and all failure components must
be included. A tolerance divided by a polynomial upper bound on the
number of primitive calls suffices whenever that count is polynomial.
This is a composition rule, not a certification of the arithmetic
or the synthesis of each primitive.

For a direct baseline for the skew representation, compute an
adjacent sorting schedule of the controlled permutation on $B$
slots, retain swap bits, and apply the Young generators in the
appropriate order. Each uses only the two current contents. The
classical work reverses from the preserved permutation. This uses
$\widetilde O(B^2)$ ordinary gates. It avoids any claim about the
width of a partially filled grid.
