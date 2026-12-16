# Fourier transformation with unknown crossings at every cut

15 December 2026. Let $B_b(j)=\{g\in S_j: |g(i)-i|\le b\}$.
For $1\le b\le n$ the proposed clean gate bound is
$$
 \boxed{\quad
 F_n\big|_{\mathbb C[B_b(n)]}:\qquad
 \widetilde O\big(n(b+1)^4\big).
 \quad}                                                        \tag{1}
$$
Here $F_n$ is the ordinary two-index real Young transform. The
error is at most $\epsilon$ in vector norm on the entire promised
subspace, including with a reference. Tildes hide powers of
$\log((n+2)/\epsilon)$ in the bounded-arity model. The inverse works
on its image. For $b=0$ use [identity preparation](plancherel-path.md).

This is quasilinear at polylogarithmic bandwidth and saves a fixed
power below $3/2$ for $b=O(n^{1/8-\delta})$, $\delta>0$.
No block memberships are given or retained. Even for $b=1$ the
space contains every adjacent transposition. No proper Young subgroup
contains them all. At $b=\lfloor n^\beta\rfloor$, $0<\beta<1$,
the log dimension is $\beta n\log n+O(n)$ by consecutive blocks of
length $b$ and the upper bound $(2b+1)^n$. All output shapes are
allowed. This is still a small fraction of the full space.

The proposal uses the project's [short time cuts](../matching/matching-marks.md#2-short-time-cuts-with-a-nonempty-base),
[compressed walks](fourier-extension.md) and
[batch amplification](tilted-blocks.md). The changes here are
a moving suffix in place of independent blocks, an estimate of
the full coherent shape density, and a proposal that pays for
Young rotations with a distribution of content differences.

## 1. Digits, isometry and moving support

Standardize each prefix of the image list of $g$ by its internal
ranks to get $\pi_k$. Write $i_k=\pi_k(k)$, so
$\pi_k=t_{i_k}(\pi_{k-1}\oplus 1)$ with $t_i=(i,\ldots,k)$.
Every prefix has bandwidth at most $b$. For $u\le k$ its new rank
is at most $g(u)\le u+b$, and all positive values at most $u-b$
occur by position $u$, giving the lower bound. Each insertion
therefore starts at $k$ and travels at most $b$ places left.
Digits can be obtained by counting earlier larger images within
the last $2b$ positions. Invert by inserting each new index at its
rank in the ordered list, then invert that list by sorting.
Both directions cost $\widetilde O(nb)$ and cleanly replace the input.

Start a batch at $m\ge b$, with left and right tableaux $P,Q$ of
shape $\mu$. For $j\le h$ let
$$
  \tau_j=\pi_{m+j}(\pi_m^{-1}\oplus 1_j).
$$
It fixes positions through $m-b$ and is increasing on the first $m$
positions. The old rank $k$ goes to a position in $[k,k+b]$ since
the old ranks are increasing and occupy positions at most $m+b$.
The new ranks have the prefix bound. Test **total** bandwidth of
$\tau_h$ in the batch source, using the insertion list initialized
in sorted order. Its standardized prefixes are the $\tau_j$, so
this one test suffices. Short individual insertions alone would
allow an old letter to migrate arbitrarily far.

Let $T=(x_1,\ldots,x_h)$ range over legal paths from $\mu$, using
physical cells. Write $q_j(x)$ for the growth probability
$d_{\sigma+x}/((m+j)d_\sigma)$ at $\sigma=\mu+T_{<j}$.
The ideal batch map is
$$
 V|P,Q,i_{m+1},\ldots,i_{m+h}\rangle =
 \sum_T\sqrt{\prod_j q_j(x_j)}
 \big(\rho_{\mu+T}(\tau_h)|P T\rangle\big)|Q T\rangle .          \tag{2}
$$
This follows by restricting the Young matrix to the old group
and telescoping the Fourier normalizations. It is isometric even
with all ranks allowed, since in the group basis the ordered old
images and the ranks are distinct coset coordinates, followed by
the full transform. Later extensions preserve the earlier right
tableau as an exact control.

For the initial $b$-cell left tail keep its unordered set $A$.
Every left word in the partial action before step $j$ has its last
$b$ cells in
$$
 L_j=A\ \cup\ \{x_k:\max(1,j-2b)\le k<j\}.                    \tag{3}
$$
Indeed tag all slots up through some addition time $u$. During a
later insertion at rank $i$, a tagged slot $v$ can move right at
most to $v+\mathbf1_{v\ge i}$. This holds even on paths skipping
swaps, since the generators run right to left. This bound is
monotone and attained by classical insertion. Thus the rightmost
tag stays at most $\tau_{j-1}(u)\le u+b$, with absolute slot
numbers and $u\ge m$. Take $u=m+j-1-2b$ when this is at least
$m$. Earlier left slots through $m-b$ never move. This proves
(3) on every path and in particular through all interference.
The set $A$ can be erased by subtracting the right path's new
cells from the final left window of length $b+h$.

## 2. A local block with a path-dependent scale

At a fixed path step append $x=x_j$ to the current left word,
apply the Young action of $t_i$, and consume the rank $i$. Denote
this linear map by $E_x$, with a projector on (3) at its input.
We need a clean successful block $E_x/s_j$ with a scalar depending
only on $(A,T_{\le j})$. Define
$$
 d_z=|\operatorname{ct}(x)-\operatorname{ct}(z)|,\quad
 D_j=\sum_{z\in L_j}\frac1{1+d_z},\qquad
 s_j^2=1+32(b+1)D_j.                                          \tag{4}
$$
If any $d_z\le1$, apply the actual controlled generators then
project the rank on its uniform state, at scale $\sqrt{b+1}\le s_j$.
Use an extra attenuation for the difference. This includes repeated
diagonals.

Otherwise $x$ can swap left across every active cell. Indeed a
comparable predecessor in this suffix would force an immediate
predecessor of $x$ there, at distance one. Split the product by
the first diagonal term as $x$ moves left.

* All swaps give an injective basis map with amplitude
  $\prod_{l\ge i}\sqrt{1-d_{z_l}^{-2}}$, over old slots through
  $m+j-1$. The output position of $x$ recovers $i$. Implement
  this branch at scale one.
* For the first diagonal at slot $k\ge i$, prepare a selector
  with signed amplitude
  $$
     \frac{\prod_{l>k}\sqrt{1-d_{z_l}^{-2}}}
       {a_j(\operatorname{ct}(x)-\operatorname{ct}(z_k))},
   \qquad a_j=\sqrt{2\sum_{z\in L_j}d_z^{-2}}.
  $$
  Its total squared norm is at most $1/2$. Provide a flagged
  remainder. Compute and clear this preparation's arithmetic
  from the unchanged input. Perform the earlier pure swaps,
  omit the diagonal step and apply the remaining actual Young
  generators from $k-1$ down to $i$. They never touch $x$.
  Its final position $k+1$ clears the selector on success. Now
  project the rank onto the uniform state. The scale for this
  entire branch is $\sqrt{b+1}\,a_j$.

Combine these blocks by positive linear combination and pad to
$s_j$. Indeed $a_j\le 3D_j$ and $a_j^2\le 2D_j$ in this case,
so $(1+\sqrt{b+1}\,a_j)^2\le s_j^2$. Crucially neither the scale
nor any auxiliary success record retains the moving word or rank.
Independent flags compose the successful blocks without intermediate
amplification. The product equals the fixed-path left operation
in (2) divided by $\prod_j s_j$ by (3).

Each step costs at most $\widetilde O((b+1)^2)$ by direct scans.
One can use suffix products for the selector and a binary tree
for preparation, putting the unused mass on the rejecting leaf.
Nonempty signed leaves in this case have polynomially bounded
inverse magnitude. In fact
$\sum_{l\text{ in tail}} d_{z_l}^{-2}$ need not be small with
repeated contents, so for this last assertion use the following
geometric bound. All predecessors are incomparable to $x$, hence
lie strictly northeast or southwest. At content distance $d$
there are at most $2(d-1)$ such cells, by counting the two
positive coordinate differences summing to $d$. The sum is thus
$O(\log(2n))$, so every product of the displayed off-diagonal
factors is at least $n^{-O(1)}$.

## 3. Shape control on a coherent input

For any density matrix $\omega$ supported on $B_b(k)$ let $r_\lambda$
be its Fourier shape probability divided by
$\pi_k(\lambda)=d_\lambda^2/k!$. The central projector formula gives
$$
 r_\lambda=\sum_{v\in S_k}\frac{\chi_\lambda(v)}{d_\lambda}
                  \operatorname{Tr}(\omega L_v),
 \qquad
 \mathbb E_{\pi_k}r_\lambda^2
 \le\sum_{\mathcal C}\frac{|\mathcal C\cap B_{2b}(k)|^2}{|\mathcal C|}
 \le\exp(C b^2).                                               \tag{5}
$$
Here $L_v$ denotes left translation. The correlations have modulus
at most one and vanish outside $B_{2b}$ by composition. The first
inequality is column orthogonality, grouping by conjugacy class.

For the second, let $m_l$ count cycles of size $l\ge2$, let
$t=\sum l m_l$, $c=\sum m_l$, and $d=4b$. Choose the cycle minima
and assign their lengths, then traverse every nonclosing edge.
There are at most $k^c d^{t-c}/\prod m_l!$ choices. Divide its
square by the class size $(k)_t/\prod l^{m_l}m_l!$ using falling
factorials and $(k)_t\ge(k/e)^t$. Each contribution is at most
$$
 \prod_{l\ge2}\frac{[l e^l d^2 (d^2/k)^{l-2}]^{m_l}}{m_l!}.
$$
Use $l e^l\le C 2^{-l}(4e)^{l-2}$. The common factor
$(4e d^2/k)^{t-2c}$ is at most $\max(1,(4e d^2/k)^k)\le e^{4d^2}$.
Summing the remaining exponential series proves (5) for every
$k\ge1$. Size zero is deterministic. This order is sharp for the
moment method. For $k$ a sufficiently large multiple of $b$, the
uniform state on $(S_b)^{k/b}$ has autocorrelation its indicator.
Use $a$ disjoint transpositions in distinct blocks. There are
$\binom{k/b}{a}\binom b2^a$ such elements in a class of size
at most $k^{2a}/(2^a a!)$. For $a\le k/(2b)$ this term alone is
at least $((b-1)^2/8)^a/a!$. Take $a$ near $(b-1)^2/16$ and
$k\gg b^3$.

At every ideal right prefix the same bound applies. Condition on
the unread digits. The processed input is supported on standardized
prefixes of bandwidth $b$. Tracing out the digits gives a mixture
and future isometries preserve the right prefix measurement. This
argument does not assert that the whole path has the ordinary
growth law.

### A sharper ordinary atom tail

Let $Y\ge1$ be integral. Under ordinary Plancherel measure at size
$k\le n$, for any fixed $c>0$,
$$
 \Pr\left(q_* > C_c Y\log(2n+2)/\sqrt{k+1}\right)
       \le C(k+1)^{3/2}e^{-cY}.                               \tag{6}
$$
Here $q_*$ is the largest addable probability. In
[the determinant proof](plancherel-path.md#1-forward-probabilities-and-their-concentration)
evaluate the growth Cauchy transform $F$ at $z=x+\mathrm iY$.
The first-moment estimate there still holds by the same triangle
bound, since each absolute kernel decreased. In the finite square
projection law the log-modulus coefficient at particle $a$ is
$$
 c_a=\tfrac12\log\frac{Y^2+u^2}{Y^2+(u-1)^2},
 \qquad u=x+p-a.
$$
Hence $|c_a|\le C/(Y+|u|)$ and $\sum c_a^2\le C/Y$.
For the orthonormal frame $U$ of that projection,
$\log\det U^\dagger e^{Yc}U-\operatorname{tr}U^\dagger YcU
\le C Y^2\sum c_a^2=O(Y)$ using diagonal $c$ and the scalar
exponential remainder. Jensen and the same finite-square limit
give $\mathbb E |F|^Y\le (\mathbb E |F|)^Y e^{O(Y)}$ at Poisson
mean $k$. Use $q(x)\le Y|F|$, Markov, condition back on size $k$
at cost $O(\sqrt{k+1})$ and union over contents. Size zero is
immediate.

Set $L=C_0\lceil\log((n+2)/\epsilon)\rceil$,
$Y=\lceil C_1(b^2+L^2)\rceil$ and $H=C_2Y\log(2n+2)$.
By (5), (6) and Cauchy–Schwarz, except with probability at most
$e^{-\Omega(L^2)}$ on the ideal path, every needed prefix satisfies
$q_*\le H/\sqrt{k+1}$. Constants can absorb all polynomial union
bounds and the likelihood change in §4.

## 4. A proposal paying for every normalization

Use a distribution $p(e)$ obtained by choosing an integer $l$
uniformly from zero through $\lceil\log_2(2n+2)\rceil$, then an
integer uniformly in $[-2^l,2^l]$. For $|e|\le 2n$,
$p(e)\ge c/[(1+|e|)\log(2n+2)]$. At size $m$ take a batch of
length $h$ up to
$$
 h_{\max}=\left\lfloor\frac{\sqrt{m+1}}
       {C_3(b+1)^2 H\log(2n+2)}\right\rfloor,\qquad
 \theta=1/(16h).                                              \tag{7}
$$
At step $j$ make an ordinary draw with probability $1-\theta$.
Otherwise choose $z\in L_j$ uniformly, then offset $e$ from $p$.
Use the addable cell at content $\operatorname{ct}(z)+e$.
If absent, add to the first row and flag failure. The total
successful subprobability at $x$ is
$$
 R_j(x)=(1-\theta)q_j(x)+\frac{\theta}{|L_j|}
  \sum_{z\in L_j}p(\operatorname{ct}(x)-\operatorname{ct}(z)).
$$
Since $|L_j|\le 3b$, (4) and (7) imply
$R_j(x)\ge(1-\theta)q_j(x)s_j^2$ on every good prefix for
sufficiently large $C_3$.

Use **all** successful codes. Conditional on the path, first
clear the ordinary walk tapes by [conditional preparation](plancherel-path.md#4-removing-the-extra-rejection-bits).
Unused tapes have the free law. For forced codes the offset
is determined by $z,x$. Reverse a positive preparation with
probabilities proportional to $(1-\theta)q_j(x)$ and
$\theta/(|L_j|(1+\lceil\log_2(2n+2)\rceil)(2^{l+1}+1))$
for each admissible $(z,l)$. This erases the remaining choice
without measuring it. Conditioned on this path the successive
choices factor, as later laws depend only on the earlier cells.
Keep every failure on a separate flag.

Attenuate on the path with positive amplitude
$$
 \frac{1}{2(1-\theta)^{h/2}}\prod_j
 \min\!\left\{1,\sqrt{(1-\theta)q_j(x_j)s_j^2/R_j(x_j)}\right\}.
$$
The prefactor is at most one by Bernoulli's inequality.
Together with §2 the ideal sequential success block is exactly
$$
 K_0=Z V/2,\qquad
 Z(T,A)=\prod_j\min\!\left\{1,
       \sqrt{R_j(x_j)/[(1-\theta)q_j(x_j)s_j^2]}\right\}.       \tag{8}
$$
The right path and recovered set determine $Z$ on the output.
Clipping loss on the ideal input is bounded by §3.

The atom estimate is also needed on the actual sequential proposal
from an ideal batch start, before any left-word operations. The
probability of more than $C_4 L$ forced coins is at most $e^{-2L}$
by the binomial tail. For each fixed pattern with fewer forced
steps the likelihood ratio against ordinary growth, including
fallbacks, is at most $(n+1)^{C_4 L}$ because every legal transition
has probability at least $1/(n+1)$ by branching. This holds uniformly
in $A$. Under ordinary continuation from the initial distribution
the second moment of the path density equals that at the start
in (5). Apply Cauchy–Schwarz and (6) before multiplying by this
likelihood bound. By increasing $C_1,C_2$ the bad probability is
$O(e^{-2L})$. This argument averages over the initial diagram and
set and gives no assumption on the conditional left word.

## 5. Circuit cost, amplification and cleanup

Use the [parallel corrected walk](fourier-extension.md#3-an-auxiliary-square-of-quadratic-area-with-short-records)
inside a square of side $8(n+1)$. Each slot uses the same fresh
tape on successive sweeps and the clipped and sorted guesses
from the preceding sweep. Store physical cells, including their
columns, for the forced reference test. Arbitrary illegal guesses
are given defaults. When $e$ earlier guesses are wrong the
repaired shape differs by at most $2e$ boxes. On a good true
prefix the common-tape disagreement probability for an ordinary
draw is at most $CeH/\sqrt{m+1}$ by
[the exit coupling](plancherel-path.md#3-scheduling-many-growth-steps-together).
A forced slot contributes at most $e\theta$, since at $e=0$
all earlier records agree. Compare the entire exit cell and
failure bit. Condition only on earlier tapes, so the slot's
own tape is independent. The sum over $h$ slots contracts the
expected total error count by at least a factor two by (7),
plus $h$ times the bad-prefix probability. Thus $O(L)$ sweeps
suffice for exponentially small disagreement, averaged on ideal
batch starts. Walk, retry and discrete threshold caps can use the
uniform error bounds of the path construction.

Run the proposal first, controlled by $(\mu,A)$, before reading
rank or changing the left word. Keep these controls through one
round of oblivious amplification. The source predicate checks
zero work, a legal ordering of $A$ above $\mu\setminus A$, and
the digit and total permutation conditions in §1. Only valid
$(\mu,A)$ occur on the ideal input. Inactive registers, including
both earlier frozen words, are spectators. The success predicate
checks the clean block, flags and output format. Read the new
left and right slots as physical cells. Legality uses consecutive
row increments and column increments from the starting shapes,
which are testable by sorted joins. Update the compressed shape
from the right path. Keep boundary shapes until the end, then
reverse those updates from the retained right tableau. Clear $A$
at the end of its batch by (3)'s window subtraction. There is no
reflection about the earlier input state.

For the ideal sequential block (8), writing $z=\|(I-Z)V\psi\|$,
$$
 \|(3K_0-4K_0K_0^\dagger K_0)\psi-V\psi\|\le 3z .
$$
Expand the cubic using $V^\dagger V=I$ and
$\|(I-Z^2)V\psi\|\le2z$. Here $z^2$ is bounded by ideal clipping
probability. At fixed controls, sequential and parallel raw
preparations differing on tape mass $\delta_{\mu,A}$ are within
$\sqrt{2\delta_{\mu,A}}$ as vectors, hence also as blocks uniformly
over all other inputs. Apply the same subsequent operations to
both. The compressed cubic is 15-Lipschitz on contractions, so
squared errors average over the retained controls, exactly where
§4 applies. As in [the amplification argument](tilted-blocks.md#5-one-amplification-round-and-why-average-bounds-suffice),
a good-block error $\xi$ against a unit vector gives total clean
error at most $\sqrt{2\xi}$ by overlap. A hybrid uses the ideal
input to each changed batch. Choose constants in $L$ for these
roots and polynomially many terms. No amplification is nested
across batches.


The per-batch gate cost is $\widetilde O(\sqrt n+h(b+1)^2)$.

* The starting diagram has $O(\sqrt n)$ constant-row runs.
  The compressed joins implement each parallel walk query and
  binary search for an addable forced content on $O(\sqrt n+h)$
  records. Recent cell lists require $O(hb)$ copies, each by
  fixed wires. Clear all guessed sweeps after copying the result.
  Evaluate all $q_j$ on legal paths by
  [batched log residues](tilted-blocks.md#evaluating-all-requested-growth-probabilities)
  on the starting corners and $h$ updates. The proposal branch
  inverses need $O(b\log n)$ weights per slot.
* The tilt, local blocks and source checks fit by §2 and direct
  short-list insertion. All nonzero $q_j$ and $R_j$ are at least
  $1/(2(n+1))$ on legal paths. Use per-step flags for attenuation
  and a single batch coin. No exponentially small product has
  to be inverted. Sum and multiply to inverse-polynomial absolute
  accuracy, with polynomial guard factors in divisions and squared
  accuracy for square roots. The integer legality, distance and
  support tests are exact. Reversible arithmetic, conditional
  preparation and synthesized rotations at these tolerances have
  polylogarithmic overhead. Allocate inverse-polynomial shares
  of $\epsilon$ to elementary errors, allowing the roots above.

Before the unfloored value in (7) reaches two, perform individual
induction steps. For size $k$ keep the first
$\max(0,k-1-b)$ left letters fixed. Start the
[short time-cut product](../matching/matching-marks.md#2-short-time-cuts-with-a-nonempty-base)
at the corresponding base shape, recovered by removing the old
tail from the compressed endpoint. Use its star sources only,
one per possible insertion rank. The additional removable sources
complete the unitary at a nonempty base and need no initialization.
The final word and added right letter are precisely the ordinary
one-point output, since the star is launched only after the
frozen prefix. The root sees $O(\sqrt{k}+b)$ corners and letters,
so each step costs $\widetilde O(\sqrt{k}+b)$. Keep and clear its
boundary shape as above. The early sizes obey
$\sqrt{k}=\widetilde O((b+1)^4)$ even if they cover all $n$.
Equivalently, convert the first $k$ digits into their standardized
permutation at the end of this early segment, and apply the
[full transform](../routing/three-halves.md) once at that size.
Its $\widetilde O(k^{3/2})$ charge fits the same budget.
Thereafter use maximal batches, truncating the last. In a dyadic
size range $[u,2u)$ the number starting there is at most
$1+O(\sqrt u (b+1)^2 H\log(2n+2))$. Summation and $\sum h\le n$
give (1), including output conversion by a single final scan.

## 6. Scope and checks

The [dense model](../../../experiments/bandwidth_qft.py) and
[tests](../../../tests/test_bandwidth_qft.py) check support, signs, both
indices, the proposal weights and the character estimate on small
instances. They do not synthesize the circuit. The cost argument
is conditional on the cited local compilations. Relative to
[fixed consecutive blocks](tilted-blocks.md) the new operation
erases the choices of how neighboring blocks exchange labels.
Applying such circuits in sequence does not give the Fourier
transform of a product of unknown permutations. In particular
(5) and (7) do not yield an unrestricted power saving.
