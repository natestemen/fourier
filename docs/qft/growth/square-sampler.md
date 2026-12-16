# Clean quasilinear preparation of a uniform rectangular Young tableau

15 December 2026. Let $A=(r^p)$ and $N=pr$. Write $f^\lambda$
for the number of standard tableaux of $\lambda$.

**Circuit claim.** There is a bounded-arity circuit for
$$
       |0\rangle\longmapsto
       (f^A)^{-1/2}\sum_{T\in{\rm SYT}(A)} |T\rangle |0_{\rm work}\rangle
                                                               \tag{1}
$$
of cost $\widetilde O(N)$, to clean vector error $\epsilon$. The
tilde hides fixed powers of $\log(2N/\epsilon)$. A basis copy of the
result gives the paired state $\Phi_A$. Controls on the rectangle
and inverse calls are allowed. Equation (1) is state preparation.
It does not rank tableaux or implement a Fourier transform by itself.

The proof uses the Greene–Nijenhuis–Wilf hook walk, applied to many
deletions in parallel by iteration. The crucial estimates are a
**one-sided** stability bound that only needs exit probabilities
on the true shapes, and a tail bound for those probabilities along
a uniform rectangular tableau. The discarded random bits are
prepared backwards conditional on the output, then erased coherently.
All accesses to a changing diagram are charged as reversible sorted
joins. There is no random-access memory assumption.

Transpose at the start if necessary so $p\le r$. Use $N>0$ and
$0<\epsilon<1/2$. Put $L$ equal to a sufficiently large constant
times $\lceil\log(2(N+1)/\epsilon)\rceil$. In the estimates below
a failure of probability $O(e^{-L})$ per trial, or its product with
any fixed polynomial in $N,L$, can be made smaller than a specified
constant times $\epsilon^2$. All public caps below are conservative.

## 1. A walk and its conditional law

For a partition $\lambda\subseteq A$ of size $m$, start at a uniform
cell. Move to a uniform cell strictly to its right in the same row
or strictly below in the same column, using the union of these two
sets. Stop at a removable corner, assign it label $m$, delete it
and repeat with a fresh tape. Coordinates start at one. For a
specified final corner $(u,v)$ define
$$
 a_i=\lambda_i-v+u-i\quad(i<u),\qquad
 b_j=\lambda'_j-u+v-j\quad(j<v),\qquad a_u=b_v=0.
$$
At a visited cell $(i,j)$ the number of next choices is $a_i+b_j$.
Fix the earlier visited rows $I\subseteq[1,u-1]$ and columns
$J\subseteq[1,v-1]$. Each path interleaves two increasing lists,
with $u,v$ appended. Its probability is $1/m$ times the product
of $1/(a_i+b_j)$ over nonterminal cells. Summing over interleavings
gives
$$
             \frac1m\prod_{i\in I}a_i^{-1}
                       \prod_{j\in J}b_j^{-1}.
$$
Indeed each path has the displayed weight times the probability
of the following normalized choice rule. Move to the next row
with probability $a_i/(a_i+b_j)$ and otherwise to the next column.
The numerators cancel all the inverse factors.

Summing over the two subsets gives
$m^{-1}\prod_{i<u}(1+1/a_i)\prod_{j<v}(1+1/b_j)$.
This is $f^{\lambda-(u,v)}/f^\lambda$ by the hook formula, since
exactly the preceding hooks on that row and column lose one.
Hence the complete deletion sequence is uniform on standard tableaux.
Conditional on the corner, the row and column subsets are
independent Bernoulli selections with **odds** $1/a_i,1/b_j$,
followed by the interleaving rule above. Conditional on a full
tableau the walks are independent with these laws, because the
successive shapes are then fixed.

## 2. Bounding the maximum exit rate on the true process

Write $M=p+r$, $x_i=\lambda_i+p-i$ and $X=\{x_i\}$, a $p$-subset
of $[0,M-1]$. If deletion at the particle $x$ is allowed write
$q_\lambda(x)=f^{\lambda-\square}/f^\lambda$, otherwise use zero.
For $\lambda=\varnothing$ set all rates to zero. The dimension
formula $f^\lambda=m!\,\Delta(X)/\prod_i x_i!$ with positive
Vandermonde gives
$$
 R_X(z)=z\prod_{a\in X}\frac{z-a-1}{z-a}
       = z-p-\sum_x \frac{m q_\lambda(x)}{z-x}.                \tag{2}
$$
At a removable site $x$, the imaginary part at $x+\mathrm i$
is $1+\sum_y m q_\lambda(y)/(1+(x-y)^2)$, in particular at
least $m q_\lambda(x)$. The complex shift avoids zero residues
and singularities in the logarithm.

**Tail estimate.** For the shape at step $m$ of (1), $1\le m\le N$,
except with probability $\operatorname{poly}(N)e^{-L}$,
$$
  q_*(\lambda)=\max_x q_\lambda(x)
        \le H\sqrt{\frac{r}{p\,\min(m,N-m+1)}},
       \qquad H=\operatorname{poly}(L).                       \tag{3}
$$
The aspect factor is affordable. It allows $O(r\,\operatorname{poly}(L))$
batches with $O(p)$ entries each. We give the proof for every aspect
ratio.

### A regularized first moment

The law at size $m$ is $\pi_m(\lambda)=f^\lambda f^{\lambda^c}/f^A$,
where $\lambda^c$ is the rotated complement. For an allowed deletion
to $\mu$ at $x$ the reverse rate is $q_{\mu^c}(M-x)$. The two
dimension ratios cancel all other particle factors, giving
$$
 q_\lambda(x)q_{\mu^c}(M-x)=
             \frac{x(M-x)}{m(N-m+1)},\qquad
 \pi_m(\lambda)q_\lambda(x)=\pi_{m-1}(\mu)q_{\mu^c}(M-x).     \tag{4}
$$
Mix the size $s$ by $\operatorname{Bin}(N,t)$ for $0<t<1$.
Multiplying (4) and summing the states after deleting at a fixed
site gives
$$
  \mathbb E[(s q_\lambda(x))^2]\le x(M-x)t/(1-t).
$$
Indeed the ratio of consecutive binomial weights is
$(N-s+1)t/(s(1-t))$ and the resulting sum is over a subset of
all states. Thus for all integer $0\le x<M$, by (2),
$$
   \mathbb E|R_X(x+\mathrm i)|
     \le 1+|x-p|+C M\log(2M)\sqrt{t/(1-t)}.                   \tag{5}
$$
Here and below an absolute constant can be increased uniformly.
For the target size $1\le m<N$ take $t=m/N$. Conditioning this
mixture back to $m$ costs a probability factor at most $N+1$
because $m$ is a mode.

### A uniform upper tail from a determinant

Under the mixture the particle law is proportional to
$$
       \Delta(X)^2\prod_{a\in X}
             \binom{M-1}{a} t^a(1-t)^{M-1-a}.
$$
This follows by multiplying the two dimension formulas with
the binomial probability. It is a projection determinantal
process. In detail, orthonormalize the columns of the Vandermonde
matrix with rows multiplied by square roots of these weights to
obtain $U$. Each subset has probability $|\det U_X|^2$ by
Cauchy–Binet, with kernel $K=UU^\dagger$. Vacancies have the
complementary kernel by complementary minors. For nonnegative
$b_a$ the moment generating function of $\sum b_a 1_{a\in X}$
is $\det(I+\sqrt D K\sqrt D)$ with $D_{aa}=e^{b_a}-1$. This
follows from the same determinant expansion. Hadamard's inequality
bounds it by $\prod_a(1+K_{aa}(e^{b_a}-1))$. The bound applies
to vacancies as well.

For each fixed $x$ the random part of $Z=\log|R_X(x+\mathrm i)|$
is a linear statistic with coefficients
$$
       c_a=\frac12\log\frac{1+(x-a-1)^2}{1+(x-a)^2},
       \qquad |c_a|\le 2/(1+|x-a|).
$$
The centered sum on $|x-a|\le 4L$ is at most $C\log(2L)$
deterministically. Off this window replace negative coefficients
by positive coefficients on vacancies with the corresponding
centering. Apply Cauchy–Schwarz to these two parts and use the
preceding determinant bound at $2L|c_a|\le1$. The centered log
moment for each part is at most
$\sum_a(2L|c_a|)^2\le 8L$, using $e^b-1-b\le b^2$ on $[0,1]$
and $\sum_{d>4L}d^{-2}\le1/(4L)$ for integer $L$.
Consequently
$$
       \log\mathbb E e^{L(Z-\mathbb E Z)}\le C L\log(2L).
$$
Markov's inequality and $\mathbb E Z\le\log\mathbb E e^Z$ give
$|R_X(x+\mathrm i)|\le (2L)^{C+2}\mathbb E |R_X(x+\mathrm i)|$
except with probability $e^{-L}$. For example, the near contribution
to the centered sum is at most $2+4\log(4L+1)$, so an exponent
of 24 in this last probability bound suffices for $L\ge2$.
This estimate is unconditional
on the occupancy at $x$. Take a union bound over $x$ and condition
back to the desired size.

### Localizing the sites for early prefixes

For $h\le r$ the probability that the first $h$ boxes of a uniform
tableau of $A$ form one row is
$$
 \frac{f^{A/(h)}}{f^A}
   =\frac{\prod_{i=0}^{h-1}(p+i)(r-i)}{h!\,N^{\underline h}}
   \le \frac{(4er/p)^h}{h!}.                                  \tag{6}
$$
Rotate the complement to use the straight dimension formula, and
bound the falling factorial by $(N/e)^h$ from below. The same
bound holds for a first column by transposing. If the time-$m$
shape contains that row, its conditional probability to have
begun with it is at least $\binom m h^{-1}$. Indeed recording the
positions of those row boxes in a tableau of $\lambda$ and the
remaining standardized skew tableau is injective. Hence
$$
  \Pr(\lambda_1\ge h)\le
       \left(\frac{4e^3 m r}{p h^2}\right)^h ,
$$
and likewise for height, treating an impossible event as zero.
With failure $O(e^{-L})$, all removable sites satisfy
$|x-p|=O(\sqrt{mr/p}+L)$. Substitute in (5), apply the tail estimate
and divide by $m$. For $m\le N/2$ use $M\le2r$ and $t/(1-t)\le2m/N$.
For $m>N/2$ use $M/m=O(1/p)$ and
$\sqrt{t/(1-t)}\le\sqrt{N/(N-m)}$. The result is (3), enlarging
$H$ by a polynomial in $L$. For explicit conservative choices one
can use $h=\lceil32\sqrt{mr/p}+L\rceil$ in the localization bound,
$C=4$ in (5) by summing the harmonic series, and $H=(20L)^{40}$
in (3). At $m=N$ it follows directly from
$q_*\le1$. Neither binomial mixing nor the determinant is a circuit
operation.

## 3. Coupling the random tapes of two different shapes

A batch begins at a known (possibly coherent) shape $\Lambda$ of
size $m_0$. Except for a final one-box batch, all shapes used in
a batch are contained in $\Lambda$ and have size at least $m_0/2$.
Use the following classical randomized walk, driven by a common
tape when comparing two such shapes.

* For the starting cell draw a uniform integer below the next power
  of two at least $m_0$. Interpret codes $0,\ldots,m_0-1$ in row-major
  order in $\Lambda$. Repeat until the cell is present.
* At a nonterminal cell with $h$ legal moves let $b=2^{\lceil\log_2 h\rceil}$.
  Pick capacity $U=2b$ with probability $2h/b-1$, otherwise $U=b$,
  by comparing a common uniform binary fraction with this dyadic
  threshold. Use a fixed number of bits sufficient for all thresholds.
  Thus $h\le U\le4h$. Draw an independent fair axis and an offset
  uniform in $1,\ldots,U$, rejecting pairs leaving the shape.
  Use fixed-size uniform binary words and their low bits for the
  offset. The first legal pair is the next hop.
* Each hop has its own tape, with independent subblocks for capacity
  and successive attempts. A walk choosing from a smaller shape does
  not shift the tape for later hops. One can analyze infinite lists
  before imposing finite caps.

The random capacity lets two nearby hook sizes share a capacity
with high probability. For $1\le h'\le h$ the probability of
different capacities is at most $C(h-h')/h$. Within a dyadic bin
the two thresholds differ by $2(h-h')/b$. Across one boundary
compare both choices with the deterministic value at the boundary
and use the triangle inequality. With boundary $b$ the resulting
bound is $[2(b-h')+(h-b)]/b\le4(h-h')/h$.
For $h'\le h/2$ a constant bound
suffices. This smooth choice avoids a constant jump at powers of two.

For nested shapes $\lambda\subseteq\nu$, starting cells agree
unless the larger walk starts outside $\lambda$. From an agreed cell
with sizes $h'\le h$ the mismatch probability for the next hop
is at most $C(h-h')/h$. If capacities coincide the first accepted
choice of the larger walk is uniform and the two walks agree if it
is legal for the smaller one. If $h'=0<h$, count the whole step as
a mismatch. The ratio $(h-h')/h$ is exactly the larger walk's chance
to enter the difference at that step. Summing over agreed histories
bounds mismatch by $C$ times the larger walk's probability to end
outside $\lambda$. The first entries into the difference are
disjoint and no later move can leave it. This uses independence of
the next hop's tape from all earlier comparisons.

For arbitrary true shape $\lambda$ and guessed shape $\mu$, couple
both to $\nu=\lambda\cup\mu$ using the same tape. We claim that
$$
 \Pr(\text{different exit rows})
       \le C_0 |\lambda\triangle\mu|\,q_*(\lambda).             \tag{7}
$$
Indeed the two nested estimates cost at most $2C$ times the mass
on the symmetric difference under $\nu$. Put $b=|\nu|-|\lambda|$.
Existing corners of $\lambda$ that survive in $\nu$ have
nonincreasing mass. To see this, adding a cell at particle position
$z$ (the move $z-1\to z$) multiplies (2) by
$1-1/(w-z)^2$ at argument $w$. Thus at an old pole
$x$, the unnormalized residue is multiplied by
$1-1/(x-z)^2$, with the equality of $x$ and $z$ impossible
for an allowed addition. Normalization gives another factor
$m/(m+1)$. A vanished corner carries zero retained mass. Each step
loses at most $1/(m+1)+q_*(\lambda)\sum_{j\ne0}1/j^2$ from the
remaining **original** corners, using the initial bound throughout.
Since $1/m\le q_*(\lambda)$, final mass on new corners is
$O(b q_*(\lambda))$. A corner in the original diagram which is
removable in $\nu$ was already removable there. The other cells of
$\lambda\triangle\mu$ can thus contribute at most
$|\lambda\setminus\mu|q_*(\lambda)$ more. This proves (7).
In particular one can take $C=5$ in the nested estimate and
$C_0=64$ in (7), since $1+\sum_{j\ne0}1/j^2<5$.
The bound needs no smoothness or probability estimate for the guess.

## 4. A parallel batch with deterministic wiring

Let $\tau_0=\min(m_0,N-m_0+1)$. Use the public schedule
$$
 B=\max\left(1,\left\lfloor
            \frac{\sqrt{\tau_0 p/r}}{16(C_0+1)H}
                          \right\rfloor\right),               \tag{8}
$$
or any value within a factor two below the unfloored expression,
keeping the minimum one. In a batch of length greater than one,
$m\ge m_0/2$ and $\min(m,N-m+1)\ge\tau_0/2$ at every trial.
Consequently $2 C_0 B q_*\le1/2$ on the true shapes satisfying
(3). Each slot has its own independent tape. For $B=1$ simply
compute the walk on $\Lambda$.

For larger batches initialize an arbitrary sequence of $B$ guessed
row indices. From an old guess make a new one by the following
parallel operation. For slot $s$ subtract the counts of the
guessed rows in slots strictly before $s$ from the initial row
lengths. Clip at zero and sort the lengths in decreasing order.
Walk on this guessed shape using slot $s$'s own tape, and use its
exit row as the new guess there. Reuse exactly these tapes in every
iteration. The repaired shape stays inside $\Lambda$ and retains
at least $m_0-B$ cells. If $e$ earlier indices disagree with the
true sequential result, the repaired shape differs by at most $2e$
cells. Clipping contracts $\ell_1$ distance, and sorted matching
minimizes that distance. The true prefix is already sorted.

Inductively the guessed shape at $s$ depends only on tapes before
$s$. This remains true after any number of iterations. Hence
conditional on these earlier tapes the coupling (7) applies. If
$E_\ell$ is the expected number of wrong slots after $\ell$ sweeps
in the infinite-tape comparison, then
$$
       E_{\ell+1}\le \tfrac12 E_\ell+
            \sum_{s=1}^B\Pr(\text{the true shape at }s
                                  \text{ violates (3)}).
$$
Use unconditional probabilities along the true trajectory, with
the batch entered at its true initial shape. There is no conditioning
on the whole trajectory being typical. After $O(L)$ sweeps the chance
of even one wrong slot is $\operatorname{poly}(N,L)e^{-L}$ by (3)
and Markov's inequality. Union bound over batches, considering the
first discrepancy from the true process. This also avoids assuming
anything about a later batch entered incorrectly.

All draws can be truncated. A start attempt succeeds with probability
at least $1/4$ and a hop attempt at least $1/8$. At each nonterminal
hop, the probability of taking an offset at least $h/4$ is bounded
below by a positive constant from the longer arm. The new hook size
then falls to at most $3h/4$. Starting at $h\le p+r$, $O(L)$ hops
suffice except with probability $e^{-L}$ by a binomial tail bound,
increasing the constant as necessary. Reserve $O(L)$ attempts per
draw and $O(L)$ hops per walk. The infinite-tape estimates apply
also to each speculative walk separately because its guessed shape
is independent of its own tape. Union bound over them, including the
true walks. Truncated failures may use deterministic defaults.

### Cost of evaluating all prefixes

Do not materialize one copy of the shape for every slot. Each slot
has a fixed index $s$, each guessed row has a physical register, and
all queries in any one layer are available together.

1. For each guessed decrement compute its occurrence rank among
   guesses of that row by a stable sort. With the batch-start row
   length this gives the column $z$ crossed at that occurrence,
   ignoring decrements after zero. For any queried $z>0$ at prefix
   $s$ the repaired diagram's column height is the initial height
   less the number of earlier events at $z$. Sorting by column and
   time and using prefix counts supplies all such answers in
   $\widetilde O(p+B)$ gates for $O(B)$ queries. The initial height
   itself is a rank among the $p$ starting lengths.
2. To query row $i$, use parallel binary search on the largest
   $z$ whose column height is at least $i$. The initial row-major
   start codes are decoded by rank among the $p$ prefix sums.
   At each hop the current cell needs one row and one column length.
   Thus all speculative walks in one iteration, including all
   rejection attempts, take $\widetilde O(p+B)$ gates. Extra
   polynomial factors in $L$ are included in the tilde.
3. Store the old guesses for reversal. Copy the last guess into
   the output slots and reverse the temporary calculations.
   The batch-end shape can be computed in one pass of prefix counts.
   Store a fresh shape per batch, or undo the update from the new
   shape and the accepted word on legal inputs. The total size of
   all such records fits the bound below. Invalid outputs may keep
   flagged garbage in the physical circuit.

For batching itself partition each half of the schedule into dyadic
ranges of $\tau_0$. On a range $T\le\tau_0<2T$ there are at most
$O(1+H\sqrt{Tr/p})$ starts by (8), including the range where
$B=1$. Summing gives $O(r\,\operatorname{poly}(L))$ batches.
Also $B\le p$ since $\tau_0\le N$. The total work is
$\widetilde O(pr)=\widetilde O(N)$. The fully reversible
calculation so far retains uniform random tapes, which must be
removed before claiming (1).

## 5. Coherent erasure of all random tapes

Use Hadamards for the original fair bits. The reverse preparation
takes the recorded tableau as an unchanged control and constructs,
on zero registers, the positive square-root state of all walks and
bits conditional on this tableau. Only the **true** shape before each
recorded step is needed. Given that trajectory, these conditional
draws factor over slots. Interleave equal stages of all the slot
circuits within a batch, including controlled calls and inverses.

### Recovering a path with only a few shape lookups

For the rows preceding the corner, partition distances $u-i$ into
dyadic shells $s\le u-i<2s$. There are at most $s$ rows in such
a shell. The odds in §1 are at most $1/s$. Generate a proposal with
independent odds $1/s$, truncated to at most $K=O(L)$ selected
indices. For a shell of $a\le s$ rows, the count law is proportional
to $\binom a j s^{-j}$ for $0\le j\le\min(K,a)$, followed by a
uniform $j$-subset. These rational weights have polynomially many
bits in $L$. A uniform subset can be prepared by rank and unrank of
its sorted elements. Use sequential binary searches for the next
element, summing the counts of completions by differences of
binomial coefficients. Each binomial coefficient has lower index
at most $K$ and uses $O(K\log(2N))$ bits. The rank is erased by
the inverse computation. A uniform state of an arbitrary positive
integer size can use binary conditional rotations on its rank bits.

Given the subset $I$ in that shell, accept with amplitude
$\prod_{i\in I}\sqrt{s/a_i}$. Only the selected rows are queried.
The successful state has the desired independent odds conditioned
on the truncation. Success probability is at least the proposal's
empty-set probability, at least $(1+1/s)^{-s}\ge e^{-1}$. Apply
[positive singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
to the rank-one preparation block, with fixed cutoff below $e^{-1/2}$.
This gives normalized positive preparation to accuracy $\eta$
using $O(\log(1/\eta))$ calls, including inverses. It needs neither
the unknown normalization nor a measurement. The same construction
works for columns. The omitted probability per shell is at most
$1/K!$ by the $K$th factorial moment and the mean bound one.
One may allocate $O(L^2)$ slots per walk for the path and its tape
even though the probability of needing more than $O(L)$ hops is
already small.

Concatenate the sorted lists with the corner and interleave by the
conditional probabilities in §1. The resulting path recovers the
two lists and every decision, so those records erase reversibly.
In superposition this gives the path with its positive conditional
amplitude. The acceptance reflections above are separate per shell
and per walk. They never demand that **all** unnormalized proposals
succeed in one trial.

Here is the implementation detail behind simultaneous calls.
Keep the tableau and all prefix data read-only across the entire
conditional preparation. In one layer each active slot contributes
its own padded set of addresses, including a bit for inactivity.
Compute the answers into that slot's fresh destination bits via
the sorted prefix joins of §4, reverse the sorting tape using the
unchanged addresses, then do the local controlled operations. To
uncompute a query use the same layer in reverse. The net query at
fixed trajectory is a tensor product of lookup operations with
no common scratch. Thus a product of the individual polar circuits
can run in lockstep, using the same public degree and cutoff. Each
of its query layers is one batched sorted computation. The per-batch
cost remains $\widetilde O(p+B)$ even for different guessed addresses
in the inverse trajectories of amplitude amplification.

### Restoring the actual bits

For a rejection draw take raw uniform integers in a power-of-two
set of size $C$. Let $g$ raw codes be valid. Conditional on the
specified accepted item, the number $j$ of rejected attempts before
success has law
$$
         (1-g/C)^j\,g/C,\qquad j\ge0,
$$
when valid items have equal numbers of preimages. Given $j$, prepare
independent uniform invalid codes for the first $j$ attempts, then
a uniform preimage of the accepted item, then independent uniform
unrestricted codes for all unused attempts. Use $O(L)$ attempts
and normalize the finite count law. Its tail is exponentially small
since $g/C\ge1/8$. The raw bits identify the first accepted attempt,
so erase the geometric count and all temporary ranks. If $g=C$,
the first attempt always succeeds and there is no invalid-code draw.

* For the **initial cell**, $C$ is the power-of-two start code
  range of §3 and $g$ is the number of surviving cells at that
  slot. Invalid codes are exactly the padding interval and the
  batch-start codes of earlier deleted cells. Compute the $B$
  deletion codes by sorting the row labels and taking occurrence
  ranks against the batch-start shape. For each requested invalid
  rank, select from its own earlier code prefix by binary search on
  code value. To count codes up to a threshold in a time prefix,
  decompose the prefix into $O(\log(2B))$ dyadic time intervals.
  Sorted joins by interval and code give all counts at that layer,
  with each deletion present in at most one interval per depth.
  Inverse ranking uses the same queries. Thus many simultaneous
  conditional start tapes require $\widetilde O(p+B)$ gates, with
  no scan per slot.
* For any **specified hop**, each capacity in §3 produces that hop
  with probability exactly $1/h$. Therefore its selecting threshold
  bits are still independent and uniform given the hop. For the
  selected capacity $U$ the invalid pairs comprise two explicit
  offset suffixes, and the accepted pair is fixed. The higher
  unused bits remain free. The geometric count uses $g/C=h/(2U)$.
  Query the row and column lengths along all paths by the same
  read-only batched joins. Unused later hops have completely free
  tapes.

The restored tapes and true trajectory determine the walk paths
again. Re-run one walker per slot on the supplied true prefixes to
clear the path records. A cutoff failure can go to a flagged default.
The speculative iterates do not appear in the conditional law.
They were deterministic work on the same random bits and were
uncomputed in the forward circuit.

### Why this gives clean error

For a formal comparison, first allow exact rotations and arbitrary
independent extensions of all random lists. On the event that
the walks, shells and attempts fit the caps and the parallel scheme
returns the sequential tableau, a finite bit string determines that
tableau and all visited paths uniquely. The forward circuit has
amplitude $2^{-b/2}$ on the resulting basis records for $b$ fair
bits. In the conditional construction supplied with the positive
uniform tableau (1), the squared amplitude is at least $2^{-b}$
on each such record. Before truncation it is exactly the joint
probability of the bit string and its tableau, and conditioning
the individual proposals on their caps can only increase these
probabilities. No extra phase occurs in the ideal polar block.
Equivalently one can compare the two vectors on the good records
alone. The squared norm of the good part is at least $1-\delta$
in both, and the remaining parts have norms at most $\sqrt\delta$,
where $\delta=\operatorname{poly}(N,L)e^{-L}$. The real overlap is
at least $1-2\delta$ even with arbitrary unitary completion on
the discarded records. Bad paths can be routed to distinct flags
before any register that would otherwise lose information is reused.
Consequently the forward preparation followed by inverse conditional
preparation has clean norm error at most $2\sqrt\delta$.
All known batch-start shapes and unused masks can be removed from
the reference state by recomputing the same prefix counts from its
tableau and reversing the encodings.

One can use positive real rotations and reversible arithmetic at
polynomial precision in $L$ throughout. Exact products and sums for
a shell or a capped count law have polynomially many bits in $L$.
For binary conditional probabilities a square-root or angle error
of order the square root of an absolute probability error suffices.
Use zero defaults on empty branches and compute nonzero ratios
before rounding. Give all primitive operations an inverse-polynomial
share of $\epsilon$ in the padded circuit length, using squared
tolerances in the compressed polar blocks to account for leakage.
The positive amplification circuits have fixed nesting depth and
polylogarithmic degree. Errors then telescope through the physical
gates, including controls, synthesized rotations and inverses.
This requires only polynomial factors in $L$.

## 6. Registers, controls and checks

For a coherent rectangle with public cap $N_*$, transpose when
$p>r$ and sort back at the end. Bin $p,r$ independently by powers
of two. In a bin with caps $P,R$ that occurs for $pr\le N_*$ we
have $P R\le4N_*$. Run padded slots for $O(R\,\operatorname{poly}(L))$
batches of capacity $P$. The sizes and masks in (8) follow from
the retained rectangle. Store one shape and one output segment
per round, and compact the segments only once at the end by
sorting with prefix lengths. The resulting label list recovers
all stored prefix shapes via sorted occurrence counts (or by
replaying the updates once). Thus the per-batch cost does not
include moving the accumulated tableau. There are only
$O(\log^2(2N_*))$ bins and the control records are unchanged.
Each size uses fixed raw bit allocations, with unused fair bits
prepared and removed in the same way on both sides. The resulting
isometry bound is uniform on superpositions and reference systems.
Converting row labels to cell records, transposing, and preparing
a second copy by copying **basis labels** costs $\widetilde O(N_*)$.

The [small reference](../../../experiments/square_sampler.py) and
[tests](../../../tests/test_square_sampler.py) check the walk decompositions,
the mixed particle law and the probabilities used in the analysis.
[Additional comparisons](../../../tests/test_square_coupling.py) enumerate
pairs of small shapes, the first disagreement under shared threshold
bits, and the exact row and column prefix probabilities.
These are finite algebraic checks. The estimate is an analytic
bounded-arity construction, without a compiled gate listing for
the complete sampler.
