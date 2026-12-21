# One equal-frequency word representation suffices

Here is a sufficient circuit target for the **unrestricted** Young
QFT. At a binary merge of size $m\ge2$ set $k=\lceil\sqrt m\rceil$.
Use a single representation on words of length $N=6k^2$ with

* $3k$ positive and $3k$ negative letters,
* exactly $k$ occurrences of **each** letter.

This simple schedule explains the circuit. [Joint choice of
cuts](#7-the-smallest-alphabet-by-choosing-both-cuts-together)
reduces the alphabet to the minimum $\lfloor\sqrt m\rfloor$
names of each sign with $2\lfloor\sqrt m\rfloor+1$ copies each.
By [filling unused capacity](word-refill.md), two extra names
per sign give length $2m+O(\sqrt m)$, still with nine calls.

Adjacent position transpositions exchange the two letters, paying a
minus sign just when they are equal and negative. Write $D$ for this
action. The only primitive needed is an isometry $U_k$ with
$$
 U_k D(g)=\left(\bigoplus_{\theta\vdash N}
                   \rho_\theta(g)\otimes I\right) U_k .
$$
Output the shape and **one** standard Young tableau. The other wires
can have any coherent encoding or complex phases consistent with this
identity. Require the adjoint on the image. Neither a prescribed
inverse copy nor a way to interpret the multiplicity is assumed.

**Reduction.** A merge uses at most nine calls to $U_k$ or its
adjoint and $\widetilde O(m)$ other bounded-arity gates. If the
primitive costs $C(N,\delta)$, the whole two-index QFT costs at most
$$
 4\sum_{\text{internal nodes }v}
       9 C(6\lceil\sqrt{m_v}\rceil^2,\delta)
                         +\widetilde O(n),                       \tag{1}
$$
where $m_v$ are the balanced binary subtree sizes and
$\delta=\epsilon/\operatorname{poly}(n)$ is sufficiently small.
In particular $\widetilde O(N^\rho)$ transfers to
$\widetilde O(n^\rho)$ for any $\rho\ge1$, including one.
The converse uses one full $F_N$ with quasilinear overhead.

This sharpens the [variable-histogram word reduction](../growth/hook-recursion.md#5-an-equivalence-for-the-unrestricted-young-transform).
There is one sign order, one histogram per size and no second
output convention. In particular the input count is
$(6k^2)!/(k!)^{6k}$ and the output copy spaces need never be
enumerated. The [harmonic tree](tree-intertwiner.md) is a
different interface keeping an explicit short physical copy code.
The new step here is to **prepare a usable copy in an unknown
gauge** using the same equal-frequency primitive. This is a
reduction. We still lack a quasilinear circuit for $U_k$.

## 1. Two operations on an opaque output

**Use a prefix.** For any fixed subhistogram bounded by $k$ per
letter, append the missing letters in sorted order. Under the
symmetric group on the occupied prefix the appended word is fixed.
Apply $U_k$ and read off the prefix of its tableau and its shape.
All remaining entries, the large shape, and the opaque registers
are copies for this smaller group. This follows directly from the
Young adjacent matrices. Compute the smaller shape from the
prefix before moving that prefix. Keep all other records. This
is a one-sided extractor $V$ for the subhistogram. In the inverse,
reassemble the full tableau and undo the padding on the image.
We can use a coherent choice of subhistogram when its controls
are retained. Unused suffix letters may share names with the
active prefix.

**Change a known tableau.** Suppose a prepared word state $v$ in
this subhistogram is known to satisfy
$$
                Vv=|\lambda,T_0\rangle\,|z\rangle
$$
for a unit vector $z$ unknown to us. Supply any tableau $P$ of
$\lambda$, exchange it with $T_0$, clear the latter by its known
description, and run $V^\dagger$. The resulting word
$$
                J|P\rangle=V^\dagger(|\lambda,P\rangle|z\rangle)
                                                                    \tag{2}
$$
has clean work and intertwines $[\lambda]$ with $D$ on the prefix.
Indeed the range of $V$ is invariant under the standard carrier
action and contains the full irreducible copy through $T_0,z$.
Thus (2) never uses an adjoint on a guessed copy. A phase common
to the copy is harmless. Each such change costs two calls.

## 2. Preparing a copy for every child shape

Let $\lambda$ have size at most $m$. Write $A$ for its first
$k$ rows, $B$ for all remaining rows. The width of $B$ is at most
$k$ since $(k+1)^2>m$. We use positive row names for $A$ and
negative column names for $B$. First describe the construction
without splitting names of excessive length.

**Upper rows.** In column-reading order of $A$, put one independent
alternating sum of permutations of the distinct row names in each
column. Normalize each sum. This is a word state of type $A$ with
the column-reading tableau. In fact the positive row histogram
allows only types dominating $A$ by horizontal Pieri. The sign
under permutations within the consecutive columns requires the
transpose type to dominate $A'$, so only $A$ survives. Equality
forces each added column and its standard internal order. This
argument uses the action on *positions*.

**Lower rows.** In row-reading order of $B$, put one independent
positive uniform sum of permutations of the distinct column names
in each row. These letters have negative character on repeats.
The negative column histogram gives the opposite dominance
inequality, and invariance within each row forces type $B$ and
the row-reading tableau. Use (2) once to change that tableau to
column reading. Skip an empty part. This preparation is the
only extra calibration needed before joining the two pieces.

**Join the pieces.** In column $j$ of $\lambda$ pick a uniform
shuffle of $A'_j$ upper positions with $B'_j$ lower positions,
preserving order within each group. Give it the sign of that
binary shuffle with upper positions first. Use independent
shuffles in all columns. Interleave the two prepared words
accordingly. The signs of the letters identify the pieces, so
erase the shuffles from the joined word. There is no ambiguity
from crossing identical letters between pieces.

The normalized state is alternating on the consecutive positions
of each column. Within either piece this follows from its
column-reading carrier. Across pieces, swapping distinct colors
reverses the binary shuffle sign. Its group orbit lies in the
outer induction of $[A]\boxtimes[B]$, since all interleavings of
the two fixed copies transform by the induced rank permutations.
Every constituent dominates the sorted union of rows, here
$\lambda$. This follows by transposing the maximal-shape bound
for [outer induction](../spin/blade-group.md#2-two-exact-operations-with-opaque-copies),
as $\lambda'=A'+B'$. Column alternation forces the opposite
inequality. The state therefore has type $\lambda$ and the
column-reading tableau. Using (2) a second time encodes an
arbitrary child tableau as a word. The unknown copy never has
to cross between two *different* oracle calls with incompatible
basis choices. It is made by the same circuit whose adjoint
will consume it.

**Bounded frequencies.** For a name used $r$ times allocate
$\lceil r/k\rceil$ distinct subletters of the same sign, each
used at most $k$ times. At its occurrences in order, prepare
the uniform multiset of these subletters, with inversion parity
of that subword as phase for a negative name. This refinement
is an isometry because the coarse word is recoverable. It
intertwines the two actions. An exchange of equal coarse letters
either meets equal subletters or toggles the subword inversion
parity. An exchange of different coarse letters leaves all
occurrence orders intact. This verifies the action including the
negative sign. Use refinement before either invocation of (2).
The two seed arguments apply unchanged on these images.

For child size $s$, the number of required names of either sign
is at most $k+\lfloor s/k\rfloor$. Assign disjoint names to the
two children. Their sizes sum to $m$, so at most $2k+\lfloor
m/k\rfloor\le3k$ of either sign suffice. Name assignments can
depend on the retained child shapes. Prepare all shuffles by
uniform permutations of segments followed by sorted grouping,
erasing within-group permutations in their independent uniform
states. Compute parity by sorting and undo all deterministic
scratch. This and all changes of list layout take
$\widetilde O(m)$ gates with public capacities. Empty pieces can
bypass the corresponding calls, with the same public schedule.

## 3. The whole binary merge

After recursively extracting the two one-sided child carriers,
a node holds their two standard indices, the subset of image
positions of the second child, and spectator data. Keep both
child shapes. Encode each index by §2, with at most four calls
per child. Interleave the two words according to the subset.
Disjoint name sets recover the subset and both subwords, so
clear the input records. This interleaving implements the
binary induced action exactly. In particular swapping two
positions from different children contributes no sign. Apply
the prefix operation of §1 to the combined histogram and keep
the parent carrier. This is the ninth call.

For the induction, split a permutation into the two image
subsets and their increasing rank permutations as in the
[one-sided tree](../spin/blade-group.md#1-what-the-binary-subset-sees).
Left multiplication permutes the subset and acts on each child
by its rank change. The intertwinings prove that one forward pass
of the tree is a one-sided regular extractor. The children are
never called backwards inside a parent merge. All spectator
records, including retained shapes, may be left in place and
need no access at higher nodes. Apply the
[four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
at the root. It uses a known signed permutation orbit to remove
the final copy and expose both standard indices. This step is
why no coherent choice of copy basis across nodes is needed.

Every depth has total mass $n$ and $N=O(m)$. All inverse calls
are on ideal images. Divide the error over all calls and elementary
preparations, and telescope with ideal prefixes and physical
unitary suffixes, including references and work. A coherently
skipped call uses a controlled circuit with the same ideal phases.
For gates counted to precision $\delta$ this changes (1) by
at most a constant factor. The tilde hides fixed powers of
$\log((n+2)/\epsilon)$. With a quasilinear-space primitive, even
retaining one output tape per node takes $\widetilde O(n)$ space.

For the ordinary signed-chain implementation, the retained copy
can use just $O(m)$ qubits per node. The first chain has $6k$
strips. The sorted padding suffix of the other tableau has
at most $6k$ runs, each on its prescribed signed line because
the input padding is a character vector. Compress the suffix
by [strip preparation](../induction/strip-fast.md) in reverse.
The [short shape code](tree-intertwiner.md) uses $O(k)$ bits per
boundary at area $O(k^2)$, including zero runs. The active prefix
is the new parent carrier. This memory estimate uses a physical
output convention and does not require an arbitrary opaque
extractor to have short output.

Conversely the [signed orbit isometry](../growth/hook-recursion.md#1-the-signed-word-transform)
embeds this one histogram in the group algebra at quasilinear
cost. Apply $F_N$ and use its position index as the exposed
tableau. A quasilinear implementation of the word extractor and
a quasilinear full Young QFT are thus equivalent up to the
precision overhead.

## 4. Approaching twice the active size

The constant six can be reduced. Keep the split after $k$ rows
but let each letter occur $t$ times, $1\le t\le k$. The number
of names needed for either sign is now bounded by
$$
                 p=2k+\lfloor m/t\rfloor .
$$
Indeed a piece of length $l$ uses $\lceil l/t\rceil$ subletters.
Charge one to each unrefined name and at most $l/t$ additional
names. This works even if one child contributes almost exclusively
to a single sign. Use $p$ names of each sign in the fixed word.
The same nine calls at size $2pt\le 2m+4kt$ suffice.

* With $t=\max(1,\lfloor c m/(4k)\rfloor)$ for any fixed $0<c<1$,
  this gives size at most $(2+c)m$ for large $m$, with both
  frequency and number of names still $\Theta_c(\sqrt m)$.
* With $t=\max(1,\lfloor k/\log_2(2m)\rfloor)$ the size is
  $2m+O(m/\log(2m))$. The longer strip lists in the optional
  physical code add at most a logarithmic factor to the retained
  bits. All non-oracle gates remain quasilinear.

This leading constant is necessary for extracting every type
from a **prefix** of one signed histogram of length $N$ on
$o(m)$ names. Write $N_\pm$ for its two total populations and
$p_\pm$ for the numbers of names of each sign. At fixed suffix
the prefix representation is the signed word module of the
remaining counts. A trivial vector requires that each negative
name occur at most once there, by the stabilizer character.
An alternating vector requires the same for positive names.
The two types may use different suffixes. Nevertheless both
must occur if the prefix is to contain the regular action with
arbitrary passive copies. Thus
$$
             m\le N_++p_-,\qquad m\le N_-+p_+,\qquad
             N\ge2m-p_+-p_- .
$$
This restriction applies to the prefix interface only. It is
neither a gate bound nor a limit on a different encoding.

## 5. What this leaves to compile

The remaining unitary has a completely specified action on a
single multiset. It must extract the full position representation
coherently. Learning a shape, sampling a tableau, or obtaining
the carrier while leaving another register transforming with
it would not suffice. The recursive construction eliminates the
need for LR basis conversion and for variable-frequency circuit
families. It does not make a fast circuit for this position
action automatic. In particular, a sequential implementation
still sees intermediate diagrams with many corners.

The [direct extraction program](content-pulses.md) uses
simultaneous exchange Hamiltonians to read the index and
return its physical carrier to row reading. The operator
identity allows unrestricted copies. The time bound assumes
collective interactions whose gate cost is unknown.

[Finite checks](../../../tests/test_uniform_words.py) construct
small intertwiners with complex copy gauges, verify the column
and row seeds and their interleaving, check an actual equal-count
padded oracle, and reconstruct a merge with LR multiplicity two.
The full decoder tests through $S_5$ use independently gauged
smaller active word modules for tractability. A separate $S_3$
test uses the same six-position equal-frequency oracle at every
node, including both possible shapes of the size-two child.
The public uniform cap is checked separately. No fast synthesis
of the word intertwiner is assumed in these numerical checks.

## 6. A bounded-height first factor and two kinds of binary mask

The equal frequencies give a second formulation in terms of
**diagonal** Kronecker coupling. For the basic histogram take
$p=3k$, $t=k$, $N=2pt$. The following two families together
suffice. For both, the first factor $[\alpha]$ has **at most
$p$ rows**. Allow arbitrary coherent superpositions of these
shapes, and require an ordinary one-sided extractor with its
adjoint on the image. The second factor is either

* a two-row representation $[N-j,j]$, $0\le j\le N/2$, or
* the one balanced hook $[N/2+1,1^{N/2-1}]$.

There is no height promise on the final output. The generic
[two-row](../reductions/one-sided.md#4-binary-labels-and-a-fixed-kronecker-pair)
and [hook](../reductions/phase-branches.md#5-one-signed-wedge-per-bit-with-no-tableau-sampler)
reductions each use a single kind of mask with arbitrary first
shape. Using both lets us cap that height throughout. The tree
is essential to this proof. One direct word on $p$ ordinary
letters would miss the alternating representation at $N>p$.

**Separating the sign.** Write $a_i=|w_i|$ and let $X$ list
the positions of negative letters. The isometry is
$$
 |w\rangle \longmapsto
 (-1)^{\#\{i<j:\ i,j\in X,\ a_i>a_j\}} |a\rangle|X\rangle.
$$
The first factor is a positive word with $2t$ copies of each
name. The second transforms as $\bigwedge^{N/2}\mathbb C^N$.
Indeed for two adjacent negative letters the wedge contributes
a minus sign. Exactly when their names differ, the inversion
phase also changes. In all other cases the order of the
negative subsequence is unchanged. Thus the original signed
action is exactly the diagonal action on this image. The map
is computed and inverted by sorting, parity and bit operations.

**Extract the ordinary word first.** Encode its names by distinct
binary strings of length $b=\lceil\log_2 p\rceil$. Each bit is
one subset of fixed cardinality. Use the
[two-letter transform](../growth/hook-recursion.md#1-the-signed-word-transform)
on each subset, then couple into the running carrier, leaving
all copies and old shape flags untouched. The first bit supplies
the initial carrier directly. Every partial bit string takes
at most $p$ values. The representation on the processed bits
therefore embeds in $(\mathbb C^p)^{\otimes N}$, and horizontal
Pieri gives at most $p$ rows. This holds for every superposition
entangled with the unprocessed bits and mask. In particular
branches outside the height bound have zero ideal amplitude.
Applying the bound to the *full tensor product* of independent
subset registers could give an incorrect promise.

**Use the wedge last.** The [adjacent-mode converter](../reductions/phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle)
splits the exterior register into a hook and its transpose in
$\widetilde O(N)$ gates. One hook call suffices by the signed
tableau transpose on the other branch, transposing the resulting
output back. This is the only step allowed to produce a tall
carrier. The whole extractor takes $b-1$ two-row calls and one
hook call. Its adjoint reverses the same circuit. One may set
$b=1$ and use a constant bit for $p=1$.

### Just one padded pair

At a given size all the preceding diagonal calls can use the
same pair. Put
$$
 a_i=\left\lfloor N/2^{\lfloor\log_2 i\rfloor}\right\rfloor
 \quad(1\le i\le p),\qquad
 M=\max\left(\sum_i a_i,5N/2\right),
$$
$$
 A=(a_1+M-\textstyle\sum_i a_i,a_2,\ldots,a_p),
 \qquad B=(N,N,1^{M-2N}).
$$
The first has $p$ rows and at most $1+\lfloor\log_2 p\rfloor$
corners. The second has two corners. The size is $M=O(N\log(2p))$
since every dyadic block costs at most $N$. Indeed
$\alpha_i\le\lfloor N/i\rfloor\le a_i$ and $B$ contains every
required two-row shape and **both** hooks. Thus one can also
skip the transpose trick. Pad both tableaux in row order, couple
once, then expose the $N$-prefix of the output, keeping all
other registers as copies, exactly as in the
[fixed-pair padding argument](../reductions/one-sided.md#4-binary-labels-and-a-fixed-kronecker-pair).
All prefix and suffix conversions cost $\widetilde O(N)$.

If that fixed coupling costs $G(M,\delta)$, substitute
$b G(M,\delta)+\widetilde O(N)$ for $C$ in (1), with the
error divided over the additional calls. The converse follows
by [coherent group extraction](../reductions/one-sided.md#5-converse-and-exact-remaining-task).
The few corners describe the two input diagrams only. For
example $A$ contains every size-$N$ shape of height at most
$p$, including staircases with $\Theta(\sqrt N)$ corners
after adjusting the first row to reach $N$. Thus an algorithm
charging for each corner of every intermediate tableau has
no new worst-case gate bound from this padding alone.

The [tests](../../../tests/test_uniform_words.py) check the
inversion phase including repeated negative letters, dyadic
padding, and a complete $S_4$ decoder using one ordinary subset
and one exterior mask. The latter uses four distinct signed
names. Its running tableau has at most two rows until the last
coupling, when the four-row alternating representation appears.

## 7. The smallest alphabet by choosing both cuts together

We can replace $3k$ by exactly $d=\lfloor\sqrt m\rfloor$ names
of each sign, with $t=2d+1$ occurrences per name. The oracle now
has length $2d(2d+1)$. In §6 take $p=d$, using a constant bit
for $d=1$. In particular the height required on the first factor
in the two coupling families is at most $d$.

### An area bound for the two cuts

Write $h=d+1$. For each child $\lambda$ and each budget
$0\le u\le d$ take as many initial rows as possible subject to
$$
              P(r)=\sum_{i\le r}\lceil\lambda_i/t\rceil\le u .
$$
Name those rows with positive letters and the columns below
them with negative letters, refining as in §2. The remaining
cost in negative names, capped at the failure value $h$, is
$$
        f_\lambda(u)=\min\left(h,
              \sum_j\left\lceil(\lambda'_j-r)_+/t\right\rceil\right).
$$
Empty upper or lower parts are allowed, using just the seed
on the other piece. We claim
$$
                   \sum_{u=0}^{h-1} f_\lambda(u)\le|\lambda|.     \tag{3}
$$

Charge first for the next row $i=r+1$ whenever it exists.
It has $i\le h$. A row of length $L>t$ can be next at most
$\lceil L/t\rceil$ times. Charge $h$ for each such occurrence,
which fits in that row because $L\ge t(q-1)+1\ge hq$ for
$q=\lceil L/t\rceil\ge2$. A row of length at most $t$ can
be next only once. Charge it the first name in every remaining
column, exactly its length before capping.

The extra names on these short-row steps come only from columns
of height $l>t$. Each such column incurs at most
$h\lfloor(l-1)/t\rfloor\le l-h$ extra names over all budgets,
by the same inequality for $q=\lceil l/t\rceil$. Pay these
from the cells below row $h$, disjoint from every earlier
charge. This proves (3).

For the two shapes $\lambda,\mu$ we have
$$
 \sum_{u=0}^{d}\big(f_\lambda(u)+f_\mu(d-u)\big)
                     \le m < h^2 .
$$
Some split therefore costs at most $h-1=d$ negative names.
Choose the first such split under control of the child shapes.
All the budgets and cuts can be computed together by prefix
sums, sorted predecessor queries and a scan of $h$ columns per
budget. If a remaining width exceeds $h$, return $h$ immediately.
This uses $\widetilde O(m)$ gates. Retain the two shapes for
uncomputation. The rest of the nine-call proof is unchanged.

### Sharpness and scope

For any signed alphabet with $p$ names of each sign, each prefix
type $\sigma$ satisfies $\sigma_{p+1}\le p$. Indeed at a fixed
suffix we can induce the positive letters first, giving at most
$p$ rows, then add $p$ vertical strips. A size-$m$ diagram
containing the $d$-by-$d$ square forces $p\ge d$. The same
restriction persists with arbitrary spectator space.

Even the diagonal version has a corresponding height limitation.
For a first factor of height at most $p$, coupling to a single
exterior mask of weight $j$ gives
$$
 [\alpha]\otimes\bigwedge^j\mathbb C^N
  \simeq \operatorname{Ind}_{S_{N-j}\times S_j}^{S_N}
       \left(\operatorname{Res}[\alpha]\otimes(1\boxtimes\mathrm{sgn})\right).
$$
This is the tensor identity for induction, since the mask is
the induced character. In each restriction term both diagrams
have height at most $p$. Twisting the second makes its width
at most $p$. Its outer induction therefore adds at most $p$
vertical strips, by embedding that second diagram in the
induction of the signs of its columns. Again $\sigma_{p+1}\le p$,
also on every prefix. A single final wedge after a height cap
$o(\sqrt m)$ cannot expose all size-$m$ types in this way.
This is a support restriction. It gives no lower bound on gates.

For the **separate refinement of each row and column in §2**,
the frequency $2d+1$ is also sharp uniformly over sizes at this
$d\ge3$. Put $m=h^2-1$. Take a first child consisting of a
row of length $2h-1$ above any diagram $\tau$ of size
$\lfloor m/2\rfloor-(2h-1)$ inside the $h$-wide, $(h-2)$-high
rectangle. Use its rotated rectangle complement as the other
child. These sizes are balanced. At $t=2d$ the two cost lists
with zeros appended are
$$
     (h,h,\tau_1,\ldots,\tau_{h-2}),\qquad
     (h-\tau_{h-2},\ldots,h-\tau_1,0,0).
$$
Every opposite pair sums to $h$. Smaller frequencies can only
increase costs. This second obstruction is specific to the rule
that each long name splits into its own private subletters.

The [checks](../../../tests/test_uniform_words.py) enumerate
(3) on small diagrams and test the failing and succeeding
frequencies on balanced child pairs through $d=24$.
