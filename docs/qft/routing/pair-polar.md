# Changing the split of two signed runs on a dense grid

Consider a closed $K$-by-$K$ grid with **every margin $K/2$**,
$K$ even. Pair consecutive V runs. On each pair the $S_K$ action
on the underlying letters has possible types
$$
                    (2^{e_i},1^{K-2e_i}),\quad 0\le e_i\le K/2.
$$
These are the isotypic components seen on restricting to the two
signed runs. The type projectors commute across pairs and the grid
intertwines them. Suppose the input is supported on their joint
sectors with $\sum_i e_i\le E$, a public bound. No list of the
$e_i$ or multiplicity indices is supplied.

**Proposed circuit.** In either direction use
$$
 \boxed{\quad \widetilde O(K^2+KE)\ \text{Clifford+T gates},
             \qquad \widetilde O(K^2)\ \text{live qubits}.\quad}    \tag{1}
$$
This is quasilinear in area when $E=O(K)$, including one unit of
defect in **every** pair. The logarithms are in $(K+2)/\epsilon$
at clean operator error $\epsilon$, with arbitrary references.
The proof uses [signed strip preparation](../induction/strip-fast.md)
and the [two-ended frontier circuit](two-ends.md), including its
[batched queries](dense-flow.md#3-querying-large-interlacing-lists-without-expanding-them).
These are research bounds. The dense matrix checks below do not
constitute a compiled circuit.

The point is to change the **basis**, since no reordering or
complement of the margins themselves helps here. For each pair
with $e_i=1$ we can replace its two run lengths by $K-1,1$.
Its first run then has only a single hole and its second a single
particle. The change is a coherent sum over allocations of letters
to the two runs. Even $e_i=0$ can require a superposition over
$\binom K{K/2}$ original row pairs.

## 1. Overlap on a fixed group module

Use $L$ letters, a unitary $S_L$ module $D$, and two negative
runs of lengths $k,L-k$. Twist $D$ by sign so the desired space
$W_k$ consists of the invariants of
$H_k=S_{[1,k]}\times S_{[k+1,L]}$. Write $P_k$ for its projector.
In the twisted module, Pieri gives one invariant line per copy of
$(L-e,e)$ if $e\le\min(k,L-k)$, and zero otherwise. Undoing the
twist gives the types in the statement. Multiplicity spaces are
left intact throughout.

For $k\le l$ the overlap $P_l|_{W_k}$ on any common line has
singular value
$$
 s_e(k,l)=\sqrt{\frac{\binom{k}{e}\binom{L-l}{e}}
                         {\binom{l}{e}\binom{L-k}{e}}}.            \tag{2}
$$
Indeed the [binary subset embedding](square-batch.md#1-a-single-spin-rotation-exchanges-both-runs)
identifies the raising operator from weight $k$ to $k+1$ with
$\sqrt{(k+1)(L-k)}P_{k+1}|_{W_k}$. The spin $L/2-e$ ladder has
coefficient $\sqrt{(k+1-e)(L-k-e)}$, giving the adjacent case.
For $k\le j\le l$,
$$
                         P_lP_jP_k=P_lP_k.
$$
Each element of $H_j$ factors as a prefix permutation in $H_l$
times a suffix permutation in $H_k$. Average and telescope. This
proves (2), as well as composition of the polar partial isometries
on common lines. There is no choice of relative phases between
copies. Decreasing the first length uses the same argument with
the two ends relabeled.

## 2. The physical overlap costs only one pair

More generally take the [open grid](band-grid.md#3-crossing-a-rectangle-with-an-open-boundary)
with $p,q\le K$, $Q\ge\ell(R)$, $Q+q=L=O(K)$ and polynomial
coordinates. Choose disjoint adjacent V pairs, each of total
length $L$. For a single pair, refine just these V runs to
singleton slots. Write $J_k^{\rm in},J_k^{\rm out}$ for the
normalized changes from the split-$k$ bases to this common
refinement. Their images are precisely the respective signed
subspaces. With all other runs held in their current conventions,
the grid $\widehat G$ on the refinement satisfies
$$
       \widehat G J_k^{\rm in}=J_k^{\rm out}G_k .
$$
It intertwines the full pair action by the
[boundary rank action](band-grid.md#2-the-uncompressed-boundary-of-a-partial-transform).
Consequently $A_{lk}=J_l^\dagger J_k$ satisfies
$$
       G_l A_{lk}^{\rm in}=A_{lk}^{\rm out} G_k                 \tag{3}
$$
and likewise for the polar factors, type projectors and their
products. This also follows by taking the adjoint of the split-$l$
identity. It applies to the entire grid with no measurement of
old word lengths.

Here is the local block encoding of $A_{lk}$.

* At the output expand the two signed strips into ordinary words.
  The endpoints of the interval are unchanged. The intermediate
  shape can be erased by reading the prefix of the ordinary word.
* At the input expand the two **old** signed strips and interleave
  each with the names of the H runs it hits. In each V run take
  a uniform signed shuffle of the old slots in their fixed relative
  order and the distinct partner names, starting with old slots
  first, partners increasing. If there are $u$ old slots among
  $v$, each shuffle has magnitude $\sqrt{u!/v!}$. Include its
  permutation parity. A name appearing in both runs is permitted.
  H runs have positive character, so reordering their pending
  partner slots contributes no sign. This gives precisely the
  partially refined basis by factorization of the signed shuffles.
  In the closed case each row is simply a normalized antisymmetric
  word on its set of partner names. The two old lengths, pending
  masks and old middle shape can all be recovered from the refined
  slots for a given split and erased.
* Apply the adjoint expansion for the other split. Compress the
  corner to clean **legal** split labels on both sides, by checking
  the vertical strips, lengths, masks and local endpoints. The
  overlap is zero onto a missing target sector. There is no promise
  that the adjoint expansion succeeds on an arbitrary refined word.

Store the two endpoint shapes in $O(K)$ rows each, or recover all
pair endpoints once by a batched prefix scan. An unchanged endpoint
can be shared by neighbors. No other V run is accessed. H lengths
and the H path remain valid since the pair's total in each column
is unchanged. Thus the isometries, validity tests and reflections
cost $\widetilde O(K)$ per pair. Computing all unchanged data once
and clearing it before the grid costs $\widetilde O(K^2)$.

## 3. Moving far without paying an exponentially small overlap

Let $r$ be the smaller length, so $k=L-r$ after choosing the
orientation. For a public threshold $T<r$ we want to move to
lengths $L-T,T$ on $e\le T$, and recognize whether we can.
For $T=0$ use the direct projection. Its sole nonzero singular
value is one. For $T>0$ repeatedly replace $r$ by $r-d$ down to
$T$, with
$$
 d=\begin{cases}
 \lfloor r/(4T)\rfloor & r\ge4T,\\
 1 & T<r<4T.
 \end{cases}
$$
Use [singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
on each adjacent pair of **splits** with the positive polar phase.

For $r\ge4T$, (2) squared is a product for $0\le a<e$ of
$(1-d/(k+d-a))(1-d/(r-a))$. On $e\le T$ both factors are at
least $1-1/(3T)$. Thus $s_e\ge2/3$. There are $O(T\log L)$
such steps because $d\ge r/(8T)$. For the unit decrements,
$$
 s_e^2=\frac{(k+1-e)(r-e)}{(k+1)r}
            \ \ge\ ((r-T)/r)^2 .
$$
The sum of inverse cutoffs for the latter steps is at most
$\sum_{j=1}^{3T}(1+T/j)=O(T\log(2T))$. Use the identity for
$T\ge r$. Thus both the move and a threshold test cost
$\widetilde O(K(1+T))$. Coherent starting lengths use a fixed
padded geometric phase and then the public descending list of
$j=r-T$ from $3T$ to $1$, bypassing steps outside their range.

**Why the test works.** For exact isometries the successful block
of each singular transformation is an odd singular-value polynomial
in the overlap. It maps only between copies of the same type, even
below the chosen cutoff. The product of successful blocks therefore
vanishes on every $e>T$, since the last space contains no such
line. On $e\le T$ every step is above cutoff and the product is
close to the desired isometry. A single final success event suffices.

For a reversible implementation use one reusable work tape and a
first-failure register initially zero. Run step $j$ only with this
register zero. On its failure subspace swap register values zero
and $j$. A step's success predicate includes its legal target and
clean scratch. Failure records persist through later steps. Reverse
these gates literally for the adjoint. This realizes the product
corner in $\widetilde O(K)$ workspace per pair. To test, XOR final
success into a flag and run the adjoint. A bad sector is restored
exactly in the ideal block model. On a good sector the error of
this flag operation is bounded by twice the failed amplitude.

For accuracy, compare each actual strip preparation to an ideal
unitary completion with the exact clean columns. This costs
$O(\eta)$ in operator norm for clean isometry error $\eta$.
Indeed for nearby isometries $V,W$, polarize
$WV^\dagger+(I-WW^\dagger)(I-VV^\dagger)$, which differs from
identity by $O(\eta)$ and maps $V$ to $W$ even after polarization.
This allows calls on nonclean signals and on adjoints. Use
compressed polar error $O(\tau^2)$ per step for $O(\tau)$ error
including leakage on the good subspace. Keep a common positive
phase across controlled calls. Synthesize elementary phases and
prepare strips to inverse polynomial multiples of $\epsilon$,
using the polynomial upper bound on the number of calls to
telescope, including both directions of the tests. This argument
does not require a lower bound on singular values below cutoff.

## 4. Coherent routing of the total budget

On the original split of every pair test $T=0,1,2,4,\ldots$ up
to the first power covering $L/2$, skipping pairs already accepted.
Store the first successful bin. On the ideal joint eigenspace
its upper edge $T_i$ satisfies $e_i\le T_i<2e_i$ for $e_i>0$
and $T_i=0$ for $e_i=0$. For $T\ge2$ there are at most
$\lfloor 2E/T\rfloor$ still active pairs. Pack them by sorting
with public capacity $\min(K,\lfloor 2E/T\rfloor)$ and restore
their locations using earlier flags. Bypass impossible overflow
on the ideal promise by fixed defaults elsewhere. Even a full
$O(K^2)$-record sort per bin fits (1). The first two tests cost
$\widetilde O(K^2)$ and each later bin costs at most
$\widetilde O(KE)$ for its tests. Repeat the same packing to
perform the moves on accepted bins. Keep the original margins
as controls. No bin is measured.

Now each pair has lengths $L-r_i',r_i'$ in the chosen orientation,
where $r_i'=\min(r_i,T_i)$. Give its longer member color one
and its shorter member color zero. Their combined contribution to
the [two-ended cost](two-ends.md) is $2r_i'\le4e_i$.
The number of color-one runs is fixed. For closed grids with
$L=q$ and all runs paired, the endpoint term is zero.
Run the new grid with these margins. By (3) its image is in the
correct output polar ranges. Undo the moves there and erase the
bin flags by running the test circuit backwards on the original
output splits. This proves (1), including coherent superpositions
of costs and both adjoints.

In an open grid add to the cap $4E$ the quantities
$$
 \sum_{i\ {\rm unpaired}} |h_i-La_i|
       +\max(0,\Phi_{0q}(S)-\Phi_{p0}(R))
$$
with the baselines of the two-ended construction. The same proof
applies, pairing any disjoint adjacent runs of total length $L$.
The bound is useful only when these other terms are also small.

## 5. Size and limitations of the sector

Write $K=2m$. In a pair with $c$ common H names the spectrum
satisfies $e_i\ge c$. The multiset of names is invariant under
the pair group. A signed run cannot contain a repeated name, so
the split $K-e_i,e_i$ must put at least $c$ names in the shorter
run. That split occurs in every copy of type $e_i$, proving the
bound.

For $m\ge2$ choose any ordered list of $m$ distinct columns.
In pair $i$ repeat the $i$th name, omit the next cyclic name,
and use every other name once. All column margins are $m$.
At split $K-1,1$ there is exactly one basis label for this
multiset and it has $e_i=1$. Pull back each pair by its polar
adjoint. The resulting vectors at the **original** margins are
orthogonal for distinct lists, since the multisets distinguish
them. This gives at least $K!/(K-m)!$ dimensions with every
$e_i=1$. Within one multiset the $K-2$ singly occurring names
are permuted transitively on balanced allocations, and the line
is invariant up to phase, so its support has
$\binom{K-2}{m-1}$ terms per pair. At zero pair defect the analogous
choice of all names singly recovers the
[flat inverse row](open-window.md#4-why-sparse-active-transforms-alone-stop-at-middle-density).

There is also a sufficient condition visible on individual output
paths. If the skew interval of a pair contains a column of height
$c_i$, every constituent has first column of height at least $c_i$.
For example, in the Littlewood–Richardson rule strict increase down
that column requires at least $c_i$ distinct labels. Thus one may
take $E=\sum_i(K-c_i)$ for a single path, or a public upper bound
on this quantity for superpositions. Neither the intermediate
split of a pair nor the H path has to be fixed.

**Counterexample to re-pairing.** At size eight take the circulant
binary matrix whose first row has support $\{0,1,2,4\}$ modulo
eight. Every difference occurs, so every two rows intersect,
as do every two columns. Replace each entry by a constant
$t$-by-$t$ block. All margins are $K/2$ for $K=8t$. Any pairing
on the V axis has $\sum e_i\ge K^2/16$ on this basis input.
The reflected argument on the other axis uses the opposite
character of the partner runs, with the same ban on repeated
names within a run. Thus even choosing the best permutation of
the runs and axis cannot give an unrestricted low-cost encoding
by this rule.

**How much of a basis input is cheap?** In fact every individual
table has exponentially small squared projection onto the good
sectors for any fixed fractional saving in the pair budget. Fix
each pair's multiset. Write $c_i$ for its number of repeated names
and $s_i=K-2c_i$ for its number of singletons. The pair block
at the original split has dimension $\binom{s_i}{s_i/2}$. The
projection onto $e_i\le t$ for $c_i\le t\le m$ has rank
$\binom{s_i}{t-c_i}$, the entire dimension at split $K-t,t$
by (2). Permuting the singleton names within this pair commutes
with its slot action and permutes all allocations transitively
up to signs. Thus its diagonal is constant, equal to
$$
     \Pr_x(e_i\le t)=
          \binom{s_i}{t-c_i}\big/\binom{s_i}{s_i/2}.
$$
This is a squared projection on a table $x$, without sampling.
At fixed multisets the choices for different pairs are independent
tensor factors because every column total is already fixed.

Put $C=\sum_i c_i$ and $s=\sum_i s_i=mK-2C$. For $C>E$ the
desired projection vanishes. Otherwise bound each exact-type
probability by its cumulative probability and sum using the
binomial convolution. This gives
$$
       \Pr_x\left(\sum_i e_i\le E\right)
        \le (K+1)^m 2^{-s}\sum_{a=0}^{E-C}\binom{s}{a}.
$$
If $E\le K^2/4-\delta K^2$ for fixed $\delta>0$, the binomial
cutoff is at least $\delta K^2$ below $s/2$. The fair-coin tail
is at most $\exp(-2\delta^2 K^4/s)$, so the result is
$\exp(-\Omega_\delta(K^2))$ uniformly in the table and pairing.
The same conclusion holds in the reflected orientation.
Hence projecting a raw table into this subspace and amplifying
cannot provide an efficient general encoding. The positive
result requires prepared coherent sectors. This estimate on
basis vectors does not bound the projection on arbitrary
superpositions.

## 6. How far can a different choice of run lengths go?

For a fixed nonempty terminal shape $\lambda$ of height $h$ and
width $w$, the **minimum possible** closed two-ended charge on
the V side over all signed run lengths and numbers of runs is
$$
                D_{\min}(\lambda)=
                 \sum_{c=1}^w\min(\lambda'_c,h-\lambda'_c).
$$
Indeed $q\ge h$ H runs are necessary. In any V chain let $v_i$
be the lengths. Any $s$ of the strips occupy at most $s$ cells
in each row. Thus the sum of the $s$ largest $v_i$ is at most
$\sum_r\min(s,\lambda_r)=\sum_{c\le s}\lambda'_c$.
Both total sizes equal $|\lambda|$. Apply concavity of
$x\mapsto\min(x,h-x)$ to this majorization after padding by zeros.
Increasing the height cap from $h$ to $q$ only increases the
charge. Column and row reading attain equality. On the other axis
replace $\lambda$ by its transpose.

For $4\mid K$ take the self-conjugate terminal shape
$$
              \lambda=(K^{K/4},(K/2)^{K/4},(K/4)^{K/2}).
$$
Its area is $K^2/2$ and it occurs at the original uniform margins.
Indeed its row lengths majorize the uniform partition $((K/2)^K)$,
as do its column heights, so both strip chains exist by the
Kostka support criterion. Here $D_{\min}=K^2/4$ on **both** axes.
Even arbitrary recoupling into different signed runs cannot give
low two-ended charge for this shape in one closed grid. This is a
limitation on this particular representation, with no gate lower
bound. It leaves open a decomposition into several smaller grids
or the use of a different intermediate representation.

[Matrix checks](../../../tests/test_pair_polar.py) compare
intertwiners and their polar factors, including nonempty old
chains and active matching superpositions. They also reassemble
the full $90$-dimensional uniform $4$-by-$4$ transform from
its joint pair sectors. The full QFT still
requires a cheap treatment of large pair types or a representation
that moves those degrees of freedom elsewhere.
