# From a symmetric reservoir to a quasilinear physical determinant

Let $k$ be the number of marks and $p$ the size of the sign
spectator. Use the physical [degree polar](merge-flow.md) after
twisting parity. Write $L=2+\lceil\log((k+2)/\epsilon)\rceil$,
and $0<\delta\le1/2$ with $\delta^{-1}\le L^C$ for any fixed $C$.

**Proposed bound.** There is a clean $\widetilde O_C(k)$
bounded-arity gate circuit on matching registers under either
of the following conditions.

* At **$p=k$**, and also at every $p\ge k$, at least one
  marked first row satisfies $\min(\alpha_1,\beta_1)\le(1-\delta)k$.
* With **all** marked types, $p\ge k(1+\delta)$.

The first condition allows a superposition with no flag for
which axis meets the bound. Both results allow all ranks,
all heights, unbounded Durfee sizes and both carriers. No
Fourier labels are supplied. The orbit conversions add
$\widetilde O(p+k)$ once. The statements use the
[shared partition simulation](../reductions/shared-partition.md)
in this workspace and the [determinant connection](merge-product.md).
They concern the signed spectator, a special case of the
unrestricted four-margin problem.

In particular **the half-width obstruction is inside the
quasilinear range**, including its growing-tail variants.
Certain nested brackets still have norm linear in $k$ at
every fixed order by [the rectangle calculation](merge-auxiliary.md#8-a-fixed-depth-obstruction-at-linear-width).
We keep the full extensive motion. The small quantity used
in the simulation is the change in an averaged evolution when
a bounded list of records is moved between groups.

There are three ideas.

1. Give unused targets actual symmetric storage slots with
   a surplus of blanks. A creation or deletion becomes a
   mean-field transfer between two records.
2. Evaluate a whole expression in averages on the **same
   small sample** of records. Extrapolation in reciprocal
   sample size recovers noncommuting products in their exact
   order, even when the monomial coefficients are huge.
3. Regularize the step norm on empirical samples before
   multiplying the steps. This handles the true ordered
   deletion products, including their length-dependent
   weights. No logarithm approximation or residual evolution
   is needed.

## 1. Physical slots

Use $k$ records, each with one source slot and two reserve
slots. Each slot holds a target name or a blank. To encode
a matching, store its occupied values in the corresponding
source slots. If $j$ targets are missing, put them in the
$2k$ reserve slots in the uniform superposition of all
injections, filling other slots with blanks. There are
$(2k)_j$ injections, using falling products. This is an
isometry $V$. Sorting, preparing a uniform $j$-subset and
a uniform permutation and erasing their descriptions from
the filled slots costs $\widetilde O(k)$ gates, also in
reverse. For the subset one can recursively split the
ordered positions with the hypergeometric count law using
the [binary word circuit](../growth/hook-recursion.md#1-the-signed-word-transform),
or randomly permute distinct names and unprepare the
remaining blank ordering. All names occur exactly once.

For source $i$ and reserve slot $r$ write $T_{ir}$ for the
partial isometry moving the target from $i$ to $r$, zero
unless $i$ is occupied and $r$ blank. Let $N$ count source
blanks. For $E$ the deletion matrix at weight $1/\sqrt k$,
$$
       V E/k=\left[\frac1{k^2}\sum_{i,r} T_{ir}
           (2-N/k)^{-1/2}\right] V .                           \tag{1}
$$
To check the normalization, for a specified erased value,
each output injection has one predecessor and one choice
of $r$. The norm gain is
$\sqrt{(2k)_{j+1}/(2k)_j}=\sqrt{2k-j}$.
There is no factor of $\sqrt{j+1}$ because the missing names
are distinct. The extra blank slots keep the denominator
away from zero at both ends. The reverse gain is identical
by counting the $2k-j$ choices on the smaller side. The
sum preserves the reserve symmetry and the one-copy rule
for names in both directions. Thus the range reduces the
lifted step. The bracketed expression is a sum of just
two uniform double averages followed on the input by a
function of a one-record average.

## 2. A sampling rule for smooth expressions in averages

Here is the simulation rule used for the rest of the proof.
Let $z$ be a probability vector on $k$ named records. A
record average is $\sum_i z_i A_i$ where $A_i$ may depend
on previously chosen indices. In particular inside a
double average one can compare the two names and act on
the records at both indices. **Do not change $k$ or any
coefficient** on changing $z$. Only the averaging measure
changes. A repeated index acts on the same record again.

Suppose $F_s(z)$ is skew and satisfies the following.

* For every empirical measure on $r=\mathrm{poly}(L)$
  records, a block of $F_s(z)$ at a common
  $\mathrm{poly}(L)$ scale uses $\mathrm{poly}(L)$ gates
  on just those records, their names and local work.
  A block of scale $B$ has clean corner $F_s(z)/B$.
* Uniformly on all probability vectors, $F_s(z)$ is within
  $\xi$ in operator norm of a polynomial in $z$ of total
  degree $D=\mathrm{poly}(L)$. Matrix coefficients need
  not commute. We take $\xi$ polynomially small in
  $\epsilon/(k+2)$, and allow any fixed polynomial precision
  in $L$ bits in the local blocks. Functions have time
  Lipschitz constants at most $2^{\mathrm{poly}(L)}$.

Then $k F_s(\mathbf u)$, with $\mathbf u$ the uniform law,
has quasilinear ordered evolution to error $O(k\xi)$ plus
the chosen simulation accuracy. This is an operator statement.

**Interpolation.** For $r$ independent draws from $\mathbf u$
write $\widehat z_r$ for their histogram divided by $r$.
For every matrix polynomial $P$ of degree $D$,
$\mathbb E P(\widehat z_r)$ is polynomial in $1/r$ of degree
at most $D$ with constant term $P(\mathbf u)$. For a monomial
of degree $d$, group its $d$ draw indices by equality.
A partition with $b$ parts has factor $(r)_b/r^d$. Only the
all-distinct partition contributes to the constant term.
The order of the matrix factors is unchanged. This proof
also covers a fixed external index inside an average.

Take $M=D+1$, $R=\lceil32 M^4(1+\lceil\log_2 M\rceil)\rceil$,
$r_i=\lceil R/i^3\rceil$. The [cubic interpolation weights](merge-fixed.md#7-stable-interpolation-even-with-growing-h)
$\theta_i$ at zero for the points $1/r_i$ have total absolute
value less than seven. Thus
$$
 \left\|F_s(\mathbf u)-
        \sum_i\theta_i\,\mathbb E F_s(\widehat z_{r_i})\right\|
                 \le 8\xi .                                   \tag{2}
$$
In particular we **evaluate the bounded expression** on the
samples. No circuit is charged the sum of absolute monomial
coefficients of $P$. Samples can be longer than $k$.

**Local normalization.** Given $r_i$, condition on the number
$a$ of distinct names. Their support $e$ is a uniform
$a$-subset. The conditional assignment to these names is a
uniform onto word of length $r_i$. Its law uses a table with
recursion $C(t,b)=b C(t-1,b)+(a-b)C(t-1,b+1)$ for $b$
already seen, with $C(0,b)=\mathbf1_{b=a}$. Hence
$\Pr(a\mid r_i)=\binom ka C(r_i,0)/k^{r_i}$ and both the
probability and coherent conditional sampler cost
$\mathrm{poly}(L)$ gates. Zero populations are omitted.
For each $a$ the exterior coefficient in $k$ times (2) is
$$
 \frac{k}{\binom ka}=\frac{a}{\binom{k-1}{a-1}} .
$$
With $a\le R$ the signed weights, probabilities and local
scale fit a common $\gamma=\mathrm{poly}(L)$ in
[the shared partition theorem](../reductions/shared-partition.md).
The local matrix is the signed average over sample sizes
and onto words, realized by preparing, selecting and undoing
the local choices, with rejection to pad the scale. All
coefficients, names and local record widths have polynomial
bit cost in $L$. This verifies the local hypotheses, including
a legitimate skew extension on arbitrary records. Duhamel
gives the accumulated error asserted above. For $U'=U A(s)$
use the reversed schedule, or take the adjoint of the left
evolution with generator $-A(s)$.

## 3. Which smooth functions may be used?

The following implementation details also specify the behavior
away from the legal matching subspace.

Start from bounded local operations, sums of polynomially
many in $L$ terms with polylogarithmic total weight, record
averages, adjoints, Hermitian parts and fixed products.
For Hermitian arguments of polylogarithmic norm use smooth
scalar functions on the whole enclosing interval. We take
functions with derivative bounds $A B^d(d!)^q$ at order $d$,
where $A,B=\mathrm{poly}(L)$ and $q$ is fixed. A fixed
number of nested functional levels is allowed. Use the
[explicit smooth cutoffs and Fourier construction](merge-echo.md#5-scalar-phases-at-extensive-scale)
to extend an analytic formula across an inverse polylogarithmic
margin. The functions used below require only elementary
arithmetic at polynomial bit precision. In particular formulas
involving $p$ are evaluated in $1/p=s^2/k$.

On an empirical sample, implement the averages by selecting
draws with replacement from the stored list. A Hermitian
block of polylogarithmic scale gives a block of its smooth
function at polylogarithmic scale by Fourier expansion.
For each frequency use bounded-block simulation for a
polylogarithmic time. The truncated Taylor construction
described in the linked note suffices. Each level costs
$\mathrm{poly}(L)$, including controlled operations on the
records. Exact polynomial dependence on $z$ is unnecessary
for this implementation.

For the degree bound in §2, Fourier frequencies and absolute
weight are polylogarithmic to inverse polynomial error by
integration by parts. Approximate each scalar exponential
on the entire spectral interval by its Taylor polynomial of
polylogarithmic degree, using the usual real-time remainder.
This gives a polynomial in the Hermitian input by spectral
calculus. Propagate lower-level errors by the **Fourier**
Lipschitz bound $\sum_\omega |\omega c_\omega|$, using
Duhamel on the exponentials of Hermitian arguments. Preserve
Hermiticity by taking Hermitian parts. Increasing the
accuracy by polynomial factors therefore suffices through
fixed depth. Degrees multiply only a fixed number of times.
This gives the required uniform polynomial approximation,
including for operators that do not commute with other
arguments. Norm bounds on averages use total probability
one. Smooth empirical extensions have polynomial time
derivative bounds up to the permitted precision, since the
elementary denominators are cut off with a margin.

**A product of a growing number of steps.** Suppose an
operator $W$ constructed this way has norm $\le 1-\rho$
on the desired reducing space at $\mathbf u$, with inverse
polylogarithmic $\rho$. On samples it may have a polynomial
in $L$ norm. Form the Hermitian dilation with lower-left
block $W$ and upper-right $W^\dagger$. Choose a real odd
function $g$ equal to $\arcsin x$ on $|x|\le1-\rho$, vanishing
smoothly past $1-\rho/2$. Let $\mathcal C(W)$ be the
lower-left block of $\sin g$ of the dilation. Then
$\mathcal C(W)=W$ on the specified space and is a contraction
on **every** sample. For local evaluation the two opposite
unitary phases of $g$ give this sine block at scale one by
a signed average. The degree bound follows from the same
smooth calculus. Now a product of $\mathrm{poly}(L)$ such
operators, and at most one unscaled polylogarithmic block,
has polylogarithmic scale and degree. For the approximation,
degrees add and the product error is bounded by telescoping
with scales at most $1+o(1/\mathrm{poly}(L))$ on the
contractive factors. The contracting extension is done
before evaluating on the sample and interpolating. Taking
a polar of the final interpolated answer would give no
such scale guarantee.

## 4. Three lists of transpositions

We realize the hidden weights using three lists, with their
original ordering retained when the averaging law changes.
Define $z(v)$ to be $z_i$ for any slot $v$ of record $i$.
Write $P_v$ for the nonblank indicator, $S_{uv}$ for the
swap of two slot values, and
$$
 q=\sum_i z_i(1-P_i)
$$
using source slots only in this last sum. At $\mathbf u$,
$q=N/k$. Order the three kinds of slots in separate runs
and use the natural order within each run. The lists are

* $A$, all source positions, blanks included, with $R_v=I$,
* $B$, occupied positions of all three runs, with $R_v=P_v$,
* $O$, occupied source positions, with $R_v=P_v$.

In the last two cases keep the whole indicated runs and
mask by $R_v$ in formulas. For each list use
$$
 J_v(z)=\sum_{u<v} z(u)R_u R_v S_{uv}.
$$
These are Hermitian, since $R_uR_v$ commutes with the swap.
Their norms are at most three for arbitrary $z$. The
transposition of two occupied positions exchanges their
targets and leaves their occupation indicators unchanged.
At $\mathbf u$, on each active list these are the JM
elements divided by $k$, skipping excluded positions.

Define, for $i=0,1$,
$$
 \begin{split}
  f_i(y)&=k\log\left(1+\frac{s^2/k}{1+s^2(i/k+y)}\right),\\
  C_i(\mathcal I)&=\sum_{v\in\mathcal I} z(v)
     R_v f_i(q-J_v(z))R_v .
 \end{split}                                                     \tag{3}
$$
Use a smooth extension where the denominator is small.
At uniform weights $q$ commutes with all listed stars. For
nonuniform weights the single Hermitian difference in (3)
is intentional. In particular source swaps can move blanks
between positions of different weights.

At uniform weights the three sums are sums of the log over
boxes of the marked source type $\alpha$, marked target type
$\beta$ and occupied type $\nu$, respectively. For $A$ this
is the source action on the encoding. For $B$, at fixed
occupation pattern exactly $k$ slots carry all distinct
targets. In this regular permutation representation central
slot and central value functions with the same eigenvalues
agree. In particular the prefix order of the occupied
positions does not matter for the sum. For $O$ fix the
source mask and the set of occupied targets. This gives
the occupied permutation center. These sums preserve the
symmetric reserve code and both marked types. Individual
empirical terms need not do so.

In particular the exact scalar in
[formula (10)](merge-product.md#5-factoring-the-physical-generator)
is given on the code by
$$
 H=\tfrac12\big[-\log(1+s^2(q+1/k))
       +C_0(A)+C_0(B)-C_0(O)-C_1(O)\big].                       \tag{4}
$$
On the promise the value is bounded by an absolute constant
because each of the two strip products lies in $[1,2]$ and the
occupied log difference is $O(1/(k\delta^2))$. Exponentiate
(4) using an extension equal to the exponential on a fixed
interval containing those values. This prevents large
empirical values of $H$ from costing an exponential.

## 5. The ordered determinant connection

On the occupied source list use also the last-slot star
$J_i^*(z)=\sum_{v\ne i} z(v)P_vP_i S_{iv}$, with source
indices only. On deleting $i$ its uniform eigenvalue is the
removed content $c_x/k$, since the star is the difference
of the occupied transposition sums before and after
deletion. More explicitly, for a fixed erased position the
remaining transposition sum intertwines with the erasure,
and it commutes with the full sum. This applies also when
the distinguished target goes into a reserve slot. The
content function acts before the distinction is forgotten.

For length $m$, step $u=0,\ldots,m-1$, put
$$
 a=1+s^2(1/k+y),\quad
 a_-=a-u s^2/k,\quad a_+=a+(m-u-1)s^2/k,\quad
 b_{m,u}(y)=\sqrt{1+\frac{s^2}{ka}}\,\frac{a}{a_-a_+}.
$$
Use smooth extensions with the margins below. Define the
dimensionless operator
$$
 B_{m,u}(z)=\sum_{i,r} z_i z(r)\ T_{ir}\,
       b_{m,u}(q-J_i^*(z))\,(2-q)^{-1/2}\exp(H).              \tag{5}
$$
Here $i$ ranges over source slots, $r$ over both reserve runs.
Equations (1), (3) and (4) give exactly $D_{m,u}/k$ on the
code at uniform weights, where $D_{m,u}$ is the true weighted
step in [the product connection](merge-product.md#5-factoring-the-physical-generator).
In particular the first count is the current one, and both
the previous and future steps affect the denominators.
The adjoint has the same compression property. The full sum
without sampling is equivariant, preserves the one-copy
rule and is symmetric in the reserve positions, since all
central sums at uniform weights have the indicated invariance.
All formulas use at most a fixed number of nested levels
in §3 and polylogarithmic scales.

We recall the bounds that allow the truncation. Below,
$k$ exceeds a sufficiently large fixed polynomial in $L$.
For the excluded sizes use [polynomial simulation](merge-shift.md)
or stop the path at a smaller endpoint. At either promise
of this note, writing $s=\sqrt{k/p'}$ at the current parameter,
we have $p'\ge p$. Every relevant $1+(j-c_x)/p'$ exceeds
a constant times $\delta$. For the first promise use
$\nu_1\le(1-\delta)k$ and $\gamma_1\le\nu_1+j$ on each
marked axis. For the second use $p'\ge k(1+\delta)$.
For $m\le M=\lceil C_0 L/\delta\rceil$ this leaves a margin
$\Omega(\delta)$ even in $a_-$. Use these intervals for the
cutoffs of (3) and (5), retaining the exact functions there.

Let $D$ denote the positive single deletion in compact
coordinates. The [resolvent estimate](merge-vacuum.md#2-a-sharper-norm-from-two-resolvents)
and its [off-balance version](merge-batch-shift.md#2-uniform-use-of-the-collective-construction-up-to-a-gap)
give $\|s^3 D/k\|\le1-c\delta$ for absolute $c>0$. The
[positive strip comparison](merge-vacuum.md#1-a-comparison-for-every-deletion-length)
bounds the absolute $m$-deletion matrix entrywise by
$(s^3/k)^{m-1}D^m/m$. Thus the norm tail after $M$ is at
most $\|D\|(1-c\delta)^M/(c\delta)$ per direction, uniformly
including at zero. The norm of $D/k$ is polylogarithmic.
The ratio of the length-dependent step to $D$ on supported
entries is $a^2/(a_-a_+)=1+O(M/(k\delta))$. By positivity
in the compact basis this gives
$\|s^3 B_{m,u}(\mathbf u)\|\le1-c\delta/2$ on the promise.
No supplied basis change is needed for any of these bounds.

Apply §3 with $\rho=c\delta/2$ to each scaled step. Set
$$
 Z(z)=\sum_{m=1}^{M}\frac{(-1)^m}{m}
   \mathcal C(s^3 B_{m,m-1})\cdots
   \mathcal C(s^3 B_{m,1})\,B_{m,0},\qquad
 F_s(z)=Z(z)-Z(z)^\dagger ,                                    \tag{6}
$$
where the product before $B_{1,0}$ is empty. The rightmost
factor is left unscaled, avoiding division by $s^3$ at zero.
The exact $k F_s(\mathbf u)$ is the truncated determinant
generator on the promise by the [ordered product formula](merge-product.md#2-compact-proposal-weights).
The sampled terms may act outside the promise, but (2) is
an approximation on the **entire** lifted register. Its ideal
uniform generator reduces the code and marked promise, so
Duhamel comparison on that promise is sufficient after (2).
The ordered simulation followed by $V^\dagger$ proves the
stated cost.

The same lift gives unrestricted quasilinear evolution of the
bare edge rotation for polylogarithmic times by (1) alone.
Its commutators on rectangles need no perturbative smallness.
At $p=k$ when both marked widths approach $k$ within a
sub-inverse-polylogarithmic relative distance, the reciprocal
extensions and contraction margin above can deteriorate.
The sampling argument alone does not bound that cost.

The [finite checks](../../../tests/test_merge_reservoir.py)
use explicit reserve injections, physical transpositions
and an independent degree polar. They check the sampling
rule on ordered matrix products. They do not implement the
full recursive mean-field simulation.
