# A clean quasilinear circuit for the identity column of the Young QFT

15 December 2026. Use the [real Young convention](../reductions/one-sided.md).
For $n\ge1$ and $0<\epsilon<1/2$, the following state has a candidate
bounded-arity preparation of cost $n\,\operatorname{polylog}(2n/\epsilon)$
with clean vector error $\epsilon$:
$$
        F_n|e\rangle =
          \sum_{\lambda\vdash n}\sqrt{\frac{d_\lambda}{n!}}
          \sum_{T\in{\rm SYT}(\lambda)}|\lambda,T,T\rangle .    \tag{1}
$$
There is no restriction on the shape. The procedure also gives a
single positive tableau with the Plancherel path law, by omitting
the last basis copy. This is a state preparation bound. In particular,
it does not specify how a superposition of permutations loses its
input label. Section 5 quantifies that issue.

[Fourier extension](fourier-extension.md) generalizes this
result to every initial Young label and uses a different probability
estimate valid for deterministic starting diagrams.

The circuit reuses the [rectangular preparation](square-sampler.md),
including its shared-tape coupling and its *conditional* walk circuit.
Simply stopping a random square tableau at time $n$ would give a
different distribution. Here a separate rejection step corrects
each transition, with constant success independent of its starting
partition on the relevant trajectories.

## 1. Forward probabilities and their concentration

Let $m=|\mu|$, $d_\mu=f^\mu$, and for integer content $x$ write
$$
 q_\mu(x)=\frac{d_{\mu+\square_x}}{(m+1)d_\mu}
$$
for an addable cell and zero otherwise. There is at most one such
cell at any content. Branching gives total mass one. Starting at
the empty shape, every path to $\lambda$ has probability $d_\lambda/n!$
by telescoping. Thus at size $m$ the shape law is
$\pi_m(\mu)=d_\mu^2/m!$.

Put $L$ equal to a sufficiently large constant times
$\lceil\log(2(n+1)/\epsilon)\rceil$. We need the following estimates
on all prefixes simultaneously, with failure probability at most
$\operatorname{poly}(n,L)e^{-L}$:
$$
  \max(\mu_1,\mu'_1)\le D/4,\qquad
  q_*(\mu):=\max_x q_\mu(x)\le H/\sqrt{m+1},\qquad
  D=32\lceil\sqrt n+L\rceil,\quad H=\operatorname{poly}(L).    \tag{2}
$$
For width, the normalized trace on the regular representation of
the trivial $S_h$ projector is $1/h!$. The same trace on $[\mu]$
is $f^{\mu/(h)}/d_\mu$, at least $1/\binom mh$ when $\mu_1\ge h$.
Indeed a tableau is determined by its standardized skew remainder
and the positions of those $h$ first-row boxes. Hence the probability
is at most $\binom mh/h!\le(e^2m/h^2)^h$. Transpose for height.

For the atom bound, at fixed $x$, inclusion of an addable box
is a bijection onto diagrams with a removable cell there. Therefore
$$
  \mathbb E_{\pi_m} q_\mu(x)^2
     =\frac{\Pr_{\pi_{m+1}}(x\text{ removable})}{m+1}.
                                                               \tag{3}
$$
Mix sizes by a Poisson variable of mean $s\ge1$. Then
$\mathbb E q_\mu(x)^2\le(1-e^{-s})/s$. Use the rational function
$$
 F_\mu(z)=\sum_y\frac{q_\mu(y)}{z-y}
    =\frac{1}{z+p}\prod_{a\in X}\frac{z+p-a}{z+p-1-a},
 \qquad X=\{\mu_i+p-i:1\le i\le p\},\quad p\ge\ell(\mu).
                                                               \tag{4}
$$
The residues are the dimension ratios by the Vandermonde formula
for $d_\mu$, with $-p$ accounting for a possible extra row.
Equivalently, cancel consecutive factors to get removable contents
in the numerator and addable contents in the denominator. At
$z=x+\mathrm i$ the negative imaginary part is at least $q_\mu(x)$.
The harmonic sum on $|x-y|\le s$, (3), and the unit total mass
outside that interval give
$$
       \mathbb E |F_\mu(x+\mathrm i)|
          \le C\log(2+s)/\sqrt s .                            \tag{5}
$$

### Passing a finite determinant estimate to the Poisson mixture

For fixed $s$ take a uniform tableau of a $p$-square at an independent
$\operatorname{Bin}(p^2,s/p^2)$ time, with $p^2>s$. At any fixed size
$k$ its shape probability is
$$
 \frac{d_\mu^2}{k!}
   \frac{\prod_{u\in\mu}(p^2-\operatorname{ct}(u)^2)}
        {(p^2)^{\underline{k}}},
$$
by the [complement dimension identity](../reductions/square-mask.md#3-tail-after-adjoining-an-arbitrary-representation).
The ratio goes to one. The size laws converge to Poisson and have
bounded mean, so these finite diagram laws converge in total variation.
This auxiliary square has no role in the circuit.

At every finite $p$ the particle set in (4) has the projection
determinantal law proved in [§2 of the rectangular argument](square-sampler.md#2-bounding-the-maximum-exit-rate-on-the-true-process).
For $Z=\log|F_\mu(x+\mathrm i)|$ the coefficient of occupation at
$a$ is
$$
 c_a=\tfrac12\log\frac{1+(x+p-a)^2}{1+(x+p-1-a)^2},
 \qquad |c_a|\le C/(1+|x+p-a|).
$$
For clarity, the centered sum within distance $4CL$ is bounded by
$O(\log(2L))$ deterministically. On the rest, let $U$ have orthonormal
columns giving the projection $UU^\dagger$. Write $c$ for the
diagonal matrix of the remaining coefficients, with zeros elsewhere.
The log moment of the uncentered part at $L$ is
$\log\det(U^\dagger e^{Lc}U)$ by Cauchy–Binet. Subtract its linear
term and use $\log b\le b-1$ on positive eigenvalues. The result
is at most
$$
 \operatorname{tr} U^\dagger(e^{Lc}-I-Lc)U
       \le C' L^2\sum_{\rm far} c_a^2=O(L).
$$
Thus Jensen gives
$\mathbb E|F|^L\le(\mathbb E|F|)^L\exp(O(L\log(2L)))$
with absolute constants. Since $|F|\le1$, the same inequality holds
in the limit, without any uniform integrability assumption on $Z$.
Apply Markov at $s=m$ and use (5). Conditioning the Poisson variable
back to $m$ costs $O(\sqrt{m+1})$ in probability by Stirling's
formula. The union over $|x|\le m$ and the $n$ times proves (2),
with $m=0$ deterministic. A sufficiently large fixed power of $2L$
absorbs all constants in $H$.

## 2. Correcting a reflected hook walk

Work inside the physical $D$-square. A growth step at $\mu$ deletes
a corner of its rotated complement $\rho$. If the corresponding
addable content is $x$, the removed content is $-x$. Dividing the
two complement dimension formulas gives the proposal probability
$$
      R_\mu(x)=q_\mu(x)\frac{D^2-x^2}{D^2-m}.                 \tag{6}
$$
Additions outside the square have zero proposal mass. Generate this
proposal by a uniform-cell hook walk on $\rho$. Accept with probability
$$
      a_m(x)=\min\left(1,\frac{D^2-m}{2(D^2-x^2)}\right)       \tag{7}
$$
and retry with fresh independent bits after a failure. All proposals
have $|x|<D$. At a true prefix satisfying (2), every possible
addition has $|x|\le D/2$. The accepted mass at $x$ in one try is
exactly $q_\mu(x)/2$, so success is $1/2$. Couple the sequential
circuit to the ideal growth law up to the first exceptional prefix.
On this part of the process the maximum complementary deletion
probability is at most $2q_*(\mu)$. Everywhere on the physical
square (7) is at least $(1-n/D^2)/2$.

## 3. Scheduling many growth steps together

At time $m_0$ take
$$
 B=\min\left(n-m_0,\ \max\left(1,
       \left\lfloor\frac{\sqrt{m_0+1}}{C_1 H}\right\rfloor\right)\right)
$$
with $C_1$ a sufficiently large absolute constant. Apply the
[parallel deletion scheme](square-sampler.md#4-a-parallel-batch-with-deterministic-wiring)
to the complement at batch start. Guess **rows of deletions**.
Each slot uses the clipped, sorted prefix obtained by subtracting
the earlier guessed row counts. It runs a fresh sequence of walks
until (7) accepts. Use the scheduled $m=m_0+j-1$ in slot $j$,
even if the repaired diagram has a different number of cells.
Reuse every slot's own tapes over all sweeps. The initial complement
has at least $D^2-n$ cells and $B\le\sqrt n$, so all guessed
complements have at least half its size.

With $e$ incorrect earlier guesses the symmetric difference has
size at most $2e$. The proof of [the common-tape bound](square-sampler.md#3-coupling-the-random-tapes-of-two-different-shapes)
actually bounds disagreement of the **exit cells**, before taking
their row indices. Thus on a good true prefix one trial disagrees
with probability at most $4C_0 e q_*(\mu)$. If the cells agree,
(7) uses identical thresholds and the same independent uniform
on both sides. A union bound over trials reached by the true
process costs a factor of two, by independence of the next tape
and the geometric mean. No lower bound on conditional agreement
given acceptance is needed.

Each guessed prefix and the true prefix depend only on earlier
slots' tapes. As a result the expected number of wrong slots
contracts by at least a factor of two per sweep, up to the sum
of true exceptional-prefix probabilities, since
$8C_0 B H/\sqrt{m_0+1}\le1/2$ for $B>1$. For a single slot use
the exact batch-start diagram. As in the rectangular proof, compare
each batch starting at its true initial shape and union bound
the first error. The comparison may be stopped as soon as (2)
fails. In particular it never conditions a slot's tape on the
future trajectory. Use $O(L)$ sweeps and $O(L)$ outer attempts,
with the same finite hop and inner rejection caps as for a rectangle.
A union bound also covers speculative runs, since for each one
its prefix is independent of the current tape.

Each sweep costs $\widetilde O(D+B)$ gates by simultaneous sorted
queries on the row lengths and decrements. The number of batches
is $O(H\sqrt n)$ by summing over dyadic ranges of $m_0+1$, including
the initial range of one-slot batches. This costs
$\widetilde O(n)$ even when $L>\sqrt n$. After copying the output
and reversing scratch, the registers still include the random tapes.

## 4. Removing the extra rejection bits

Fix a true trajectory as a read-only control. The tapes conditioned
on this trajectory factor over time slots. At each good prefix their
conditional law given the accepted cell is as follows.

1. Prepare the number of failed outer attempts before the accepted
   one, with probabilities $2^{-j-1}$ for $j\ge0$. Use the normalized
   capped version. The count is independent of the accepted cell.
2. For every earlier attempt prepare its uniform raw bits conditional
   on **failure**. The predicate runs one walk and (7) on the known
   prefix and reverses the scratch. Its probability is $1/2$ in
   the ideal law. A constant-cutoff positive polar preparation gives
   the normalized state with positive phase using a logarithmic
   number of calls. This also works for the finite predicates below.
3. For the successful attempt prepare the walk bits conditional on
   the prescribed cell by [the conditional hook-walk circuit](square-sampler.md#5-coherent-erasure-of-all-random-tapes).
   Conditional on this cell its law is unchanged by acceptance.
   Prepare the independent comparison word uniformly in its accepting
   interval. Give all unused attempts their original uniform bits.
4. Re-evaluate the predicates on the restored bits. The first
   successful attempt identifies the count, so erase the count
   and all ancillary path records. The trajectory and its batch
   boundaries determine the prefix diagrams and allow their erasure.

Every failure preparation acts on its own bits. For fixed prefixes
one query layer of these circuits is a tensor product of independent
queries. Use the read-only sorted joins and reverse the common
sorting scratch within **each** layer, including on inverse calls.
This performs all predicates in a batch for $\widetilde O(D+B)$
gates per layer. The zero-source reflections and good-bit phases
are individual, with no amplification of a product of success
probabilities. The successful conditional walks use the same
schedule. Polar preparation here uses the fixed-cutoff construction
of [Gilyén et al., Theorem 26](https://arxiv.org/pdf/1806.01838#page=27).

For the finite comparison word take $b=O(L)$ bits and round the
threshold down, using exact integer division. A discrepancy with
an infinite uniform comparison has probability at most $2^{-b}$
per reached attempt. One can append a free uniform fractional tail
for this comparison. On good prefixes the failure event changes
in probability mass by at most $2^{-b}$ plus the uniform inner
walk cutoff bound. The normalized failure vectors therefore change
in norm by at most a constant times the square root of this sum,
because their ideal probability is $1/2$. Similarly the conditional
accepting interval has length bounded below by a constant. The
geometric cutoff has exponentially small mass. The conditional
walk comparison is the one in the rectangular argument, applied
to the true corners. Truncation of path and subset lists can be
charged on the joint forward distribution. An accepted trial
biases unconditional bad walk events by a factor at most two.
On exceptional trajectories use arbitrary unitary completions.
Their ideal norm is at most the square root of the failure bound
in (2). Comparing the positive joint tape states before inverse
conditional preparation thus costs at most
$\operatorname{poly}(n,L)e^{-\Omega(L)}$ in norm.

All remaining arithmetic, normalization of capped laws, controlled
rotations, polar leakage and synthesis admit the same allocation
of polynomially many bits in $L$ as in the rectangular proof.
Choose squared compressed tolerances for clean errors and telescope
over the padded physical operations. Shape and endpoint labels
are computed by sorting the row word with occurrence ranks.
Copy the word in its basis and erase all other calculated fields.
This proves the claimed cost for (1) at the level of a circuit
construction. The [reference calculations](../../../experiments/plancherel_path.py)
and [tests](../../../tests/test_plancherel_path.py) check (3), (4), (6),
(7), conditional laws and dense identity columns. They do not
synthesize a complete finite gate list.

## 5. Why this does not yet transform an unknown input

Even given a fast controlled $\rho_\lambda(g)$, acting on the
first tableau of (1) produces $|g\rangle F_n|g\rangle$. Tracing
out the first register dephases the input. Projecting it onto a
uniform permutation gives the right transform with amplitude
$1/\sqrt{n!}$ on **every** vector, since the Fourier columns are
orthonormal. Ordinary amplification of this block costs
$\Theta(\sqrt{n!})$ uses. This is a limitation of that particular
erasure. The [one-sided reduction](../reductions/one-sided.md) instead
requires an intertwining isometry on the whole input and removes
its spectators without any rare projection.
