# Linear multiplicity registers in a padded induction tree

A merge of two children of size at most $s$ can use the same two
fixed carriers for all child shapes. These carriers have
$\Theta(s\log(2s))$ boxes each. **All newly retained copy data
together can use $O(s)$ qubits**, including both padding tails
and the physical Littlewood–Richardson (LR) multiplicity.
At the scale of a whole tree this is $O(n\log(2n))$ retained
qubits. No enumeration of LR tableaux or dimensions is needed.

The underlying one-sided [binary induction and padding](../spin/blade-group.md#1-what-the-binary-subset-sees)
and [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
are existing reductions. We give a physical copy convention, a
bounded-arity compressor and a pair of fixed-histogram word
transforms sufficient to implement this convention. The separate
[single-histogram reduction](uniform-words.md) allows opaque
copies. The packing and unpadding overhead here is quasilinear
under [signed strip preparation](../induction/strip-fast.md).
The fast word transforms are hypotheses. The register bound
does not prove that the merge takes quasilinear gates.

## 1. Two word transforms of fixed types

Let $s\ge1$, $k=\lfloor\sqrt s\rfloor$ and
$$
       \Lambda_i=\lfloor s/i\rfloor\quad (1\le i\le s),
       \qquad N=|\Lambda| .
$$
Every diagram of size at most $s$ fits in $\Lambda$. Use the
mixed seed of [the hook recursion](../growth/hook-recursion.md#2-save-the-child-indices-on-the-fourier-side).
Take its first $k$ rows in order, then the remaining boxes of
the first $k$ columns in order. Since $\Lambda_{k+1}\le k$,
this fills the diagram. The signed histogram $r$ consists of
these $k$ positive and $k$ negative lengths, allowing zeros.
Write $Z$ for this chain and $z$ for its normalized ordinary
expansion. It is the standard seed times the known sign
$(-1)^{\sum_{i>k}\binom{r_i}2}$. Use the same sign throughout.

Let $W_r$ send a signed word of histogram $r$ to the corresponding
chain on the first Young index and ordinary tableau on the second.
Use the [signed orbit convention](../growth/hook-recursion.md#1-the-signed-word-transform),
so the second index carries the action on positions. Use $W_{r,r}$
for the concatenated alphabet with **disjoint names** in the two
copies. We need only the following parts of the two transforms.

1. Map $|Z,u\rangle$ by $W_r^\dagger$ for any tableau $u$ of
   $\Lambda$. Do this independently for the two children. These
   calls use a single prescribed copy.
2. Given an $N$-subset $X$ of $[2N]$, put the second word in
   $X$ and the first in $X^c$, preserving order within each.
   The word recovers $X$ from the two alphabets, so clear the
   subset. There is no equal-letter crossing between alphabets.
   Apply $W_{r,r}$ to this word.

Require adjoints on the corresponding images. In particular the
second transform is only required on the span of the specified
shuffled copies. Neither histogram depends on the child shapes.

### The copy left by the merge

Fix a real orthonormal family of embeddings
$J_e:[\Lambda]\otimes[\Lambda]\to[T]$ at each $T\vdash2N$.
In ordinary coordinates they fix the prefix index and act on
the suffix by $j_e:[\Lambda]\to[T/\Lambda]$. The shuffle
$\pi_X$ takes the first half increasingly to $X^c$ and the
second to $X$. The two steps above produce
$$
 \sum_{T,P,e}
       \sqrt{\frac{d_T}{\binom{2N}N d_\Lambda^2}}\,
       \langle P|\rho_T(\pi_X)J_e|u,v\rangle
       \ |T,P\rangle\, |j_e z\rangle .                         \tag{1}
$$
The last factor is a skew word in signed strip coordinates.
The fixed chain $Z$ on its left can be cleared. The expression
is invariant under real orthogonal mixing of the embeddings.
At fixed $T$ the vectors $j_e z$ are orthonormal, even if they
are superpositions of many chains.

To verify (1), expand both inverse word calls into the normalized
signed orbits on permutations. Each is precisely
$F_N^\dagger|z,u\rangle$ or $F_N^\dagger|z,v\rangle$ since the
first coordinate has the prescribed character. Interleaving now
gives permutations $(g_1\oplus g_2)\pi_X^{-1}$. In the final
Fourier transform, sum over $g_1,g_2$ by Schur orthogonality.
The subgroup operator is
$$
     \frac{N!}{d_\Lambda}\sum_e
           J_e|z,z\rangle\langle u,v|J_e^\dagger .
$$
Here each inverse Fourier amplitude already supplies a factor
$\sqrt{d_\Lambda/N!}$. Multiplication by
$\sqrt{d_T/(2N)!}$ and transposition on the second index give
(1) after removing the first, fixed $z$. The two-step circuit
therefore intertwines the entire induced action on $X,u,v$.
This proof also works in reverse on the image. A matrix entry
of an individual embedding is never postselected.

## 2. A short code for all intermediate shapes

Whenever $T$ occurs in (1),
$$
          T_i\le 2\Lambda_{\lceil i/2\rceil}\le 4s/i .
                                                               \tag{2}
$$
This is the [LR row bound](../spin/blade-group.md#why-the-running-carrier-still-fits).
For any subshape $\tau$ it follows that $ij\le4s$ at each
cell $(i,j)\in\tau$. Thus the same estimate holds after
transposition. We give a fixed-length $O(\sqrt s)$-bit code for
**each** such $\tau$, including diagrams with much more than
$s$ cells.

Let $D$ be the next power of two at least $\lfloor\sqrt{4s}\rfloor$.
Store the first $D$ row lengths and first $D$ column heights,
padded by zeros. They recover the entire diagram since
$(D+1)^2>4s$. For example below row $D$ the heights are
$(\tau'_j-D)_+$. Each axis is encoded as follows.

* At ranks $t\le i<2t$ through $D$, for $t=1,2,4,\ldots,D$,
  divide each value by $a_t=\lceil 4s/t^2\rceil$. The
  quotients are nonincreasing integers between zero and $t$.
* Starting at $t$, write a zero for each unit drop and a one at
  each quotient. Append zeros until the total number of zeros
  is $t$. This is at most $2t$ bits, with a fixed length.
  Store each remainder in $\lceil\log_2 a_t\rceil$ bits.
* The number of bits is bounded by a constant times
  $\sum_t t(1+\log_2(D/t))=O(D)$. The positions of the ones
  recover the quotients by prefix counts.

Sorted joins, prefix scans and ordinary integer arithmetic suffice
in both directions at cost $\widetilde O(\sqrt s)$ per shape.
For example the list of top row lengths already describes those
plateaus, and successive differences of the remaining heights
describe all plateaus in the lower part. Coalesce the common
boundary when necessary. These reversible changes of description
can clear their sources because the code determines every part.
There is no enumeration of shapes.

The LR record of (1) thus fits in $2k$ such codes, one at the end
of each signed run. The endpoint $T$ can also be shared with
other fields. Starting from an expanded skew word one may form
all these shapes by taking occurrence ranks and prefix counts
on the cells. In more detail, in each strip sort its added
boxes by row or column and compute their coordinate intervals.
Keep a compact current shape and update it by that strip. There
are $O(\sqrt s)$ plateaus in each orientation by the code just
given. The $i$th row or column strip has public capacity
$\lfloor s/i\rfloor$, for $1\le i\le k$. Thus even a separate
scan of the current shape at every run and a scan of each run's
cells cost $\widetilde O(s)$ in total. After the boundary
shapes have been computed, use the adjoint signed preparations
to erase the internal order on each signed line. Reversing this
procedure restores the physical skew word, with the strip signs
included. If the primitive already gives signed chain labels,
only the Boolean conversions are required.

## 3. The two tails fit as well

Suppose the children have shapes $A,B$ of sizes $a,b\le s$.
Their exposed tableaux are arbitrary. The merge input is the
subset $Y$ of $b$ positions in $[m]$ for the second child,
$m=a+b$, together with the two tableaux. Pad the binary word
by $N-a$ first-child positions followed by $N-b$ second-child
positions. This specifies $X$ in (1). Extend the tableau of
$A$ to $\Lambda$ by the missing cells in the first $k$ rows,
in row order, then all remaining cells in column order.
Inside each column use top to bottom order. Use the same rule
for $B$. Each is a legal extension because the original shape
is an order ideal. The $2k$ run lengths per tail are functions
of the child shape, and each is capped by its corresponding
entry of $r$.

On the first $m$ letters the action agrees with the original
induction from $[A]\otimes[B]$, by the adjacent rules on the
binary word. In (1) keep just $P_{\le m}$ and its shape
$\sigma$ as the exposed carrier. This is an ordinary Young
carrier. The large suffix of $P$ is now copy data.

To compress it, consider the group of permutations within the
$4k$ padding runs. They act on positions after $m$. At the input
they preserve $X$ and act on the two extension words by their
prescribed row and column characters. Consequently their
action on $P$ after the intertwiner has exactly these characters.
They do not act on the LR code $j_e z$. For a fixed sequence
of shapes at the padding cuts, the eigenspace is the product
of normalized signed strip lines, by Pieri. Thus the suffix
can be packed by §2 into $4k$ shape codes, even when it is
entangled with the LR copy and with the exposed prefix. The
inverse recreates that entanglement. Keep the child shapes as
controls through this compression. They are spectators already
at the active subgroup.

For a coherent implementation use sorted joins to route positions
of the variable-length suffix to the fixed harmonic capacities
of its runs. The controls are the child shapes. They recover the
placement in either direction. The only large uncompressed lists
are the current node's arrays of $O(N)$ cell or symbol records.
No child transform is called during padding or compression.

## 4. Tree and workspace ledger

Split each permutation of size $m$ by the image of its second
domain half and by its two rank permutations. Assign each node
the least power-of-two cap $s$ covering the larger child. At
each leaf the one-sided carrier is trivial. On the way up, merge
the two exposed carriers by §3, using (1) once. The old copies
are passive. Equivariance under left multiplication gives a
one-sided regular intertwiner at the root. Apply the four-use
decoder **once at the root** to obtain the full two-index Young
transform with all work cleared. The changed carrier remains in
the image because the image of an intertwiner is a sum of
whole irreducible copies. This argument allows phases depending
on every copy, provided they do not depend on the carrier index.

For clarity, suppose a clean call of either word primitive or its
adjoint costs at most $C(s,\delta)$ gates and $W(s,\delta)$ extra
qubits, on the indicated subspaces. All calls include the cost of
their output conventions. The one-sided recursion costs
$$
 T(m)\ \le\ T(a)+T(b)+3C(s,\delta)+\widetilde O(s).
$$
The two recursive calls have total input size $m$. Thus
$C(s,\delta)=\widetilde O(s^\rho)$, $\rho\ge1$, is sufficient
for a full $\widetilde O(n^\rho)$ bound. Tildes include fixed
powers of $\log((n+2)/\epsilon)$. Take
$\delta=\epsilon/\operatorname{poly}(n)$ with a sufficiently
large fixed polynomial for all local calls, including signed
preparations, their inverses and the decoder. The clean
isometry hybrid bound applies to entangled ideal inputs with
arbitrary references. No attempt to detect leaked branches is
part of the cost.

| Records | Space |
| --- | --- |
| LR copy at a node | $2k$ short shape codes |
| Padded carrier suffix | $4k$ short shape codes |
| Child shapes, large endpoint and control fields | $O(\sqrt s+\log(2n))$ bits per node |
| Newly retained copies over the tree | $O(n\log(2n))$ qubits |
| Active ordinary tableaux and unmerged binary words | $O(n\log(2n))$ qubits |
| Reusable local scratch and expanded arrays | $\max_{s\le n} W(s,\delta)+\widetilde O(n)$ qubits |

Indeed the caps sum to $O(n)$ per depth. Store a rank permutation
only until it is split. The split and join are inverse sorted
relabelings. A depth-first execution can keep the as-yet unused
child rank lists and the already exposed sibling tableaux at
disjoint sets of letters. The pending split words themselves
cost $O(n)$ bits per depth. One may also execute layer by layer,
using compact tableaux between layers and handling one local
node's scratch at a time. Every invocation of the root decoder
can use the same workspace up to a constant factor. This
separates the saved records from the qubits occupied by calls
to a proposed fast word algorithm. An arbitrary one-sided
primitive with unknown extra output encoding would not
automatically give this space bound.

## 5. The LR part can already require linearly many bits

For the fixed unpadded merge in (1), some $T$ have
$c_{\Lambda,\Lambda}^T=\exp(\Omega(s))$. Thus the physical
LR code is optimal in order for this whole module, regardless
of additional savings possible on its padded input subspaces.

To see this take $l=\lfloor\sqrt{s}/2\rfloor$ and the staircase
$\alpha=(l,l-1,\ldots,1)$ of size $a=l(l+1)/2$. For large $s$,
$\Lambda=\alpha+\gamma$ rowwise for a partition $\gamma$ since
$\lfloor s/i\rfloor-\lfloor s/(i+1)\rfloor\ge1$ for $i\le l$.
The hook product of $\alpha$ is
$\prod_{j=1}^l (2j-1)^{l+1-j}$. In natural logarithms
$$
 \frac1a\log\frac{d_\alpha^2}{a!}
       = 2-3\log 2+o(1).
$$
Indeed the log hook product divided by $a$ is
$\log(2l)+2\int_0^1(1-x)\log x\,dx+o(1)
=\log(2l)-3/2+o(1)$ by Riemann sums, with the integrable
endpoint controlled by monotonicity. Apply Stirling to $a!$.

The dimension of induction and Cauchy–Schwarz, using
$\sum_{|\theta|=2a}d_\theta^2=(2a)!$, give
$$
 \sum_{\theta}(c_{\alpha,\alpha}^\theta)^2
 \ \ge\ \binom{2a}{a}\left(\frac{d_\alpha^2}{a!}\right)^2
 \ =\ \exp((4-4\log 2+o(1))a).
$$
There are only $\exp(o(a))$ diagrams, for example by recording
$O(\sqrt a)$ plateau lengths and widths. Hence some $\theta$
has exponentially many copies. Each such LR tableau injects
into one for $c_{\Lambda,\Lambda}^{\theta+2\gamma}$ by adding
the row counts of the unique LR filling for
$c_{\gamma,\gamma}^{2\gamma}$. Explicitly add $\gamma_i$ letters
$i$ in row $i$ and sort that row. The inner shape grows by
$\gamma_i$ in that row. The lattice inequalities compare the
number of $j$'s before a row with the number of $j+1$'s through
that row. Column strictness compares the inner length plus
entries $<j$ in a row with the next inner length plus entries
$\le j$ below it. Both sets of inequalities add under this
operation, and the original row counts are recoverable.
This proves the lower estimate without requiring any algorithm
for computing LR coefficients.

[Small checks](../../../tests/test_tree_intertwiner.py) compare
the two word transforms with (1) and with every adjacent generator,
including the two copies at $T=(3,2,1)$ and a negative seed
phase. They check the isometry after projecting both padded tails
onto signed chains, and the bit code on harmonic profiles and
their subshapes. They do not compile the missing word transforms.
