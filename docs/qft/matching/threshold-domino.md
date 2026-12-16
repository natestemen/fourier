# Collective preparation and padding for the matching threshold

15 December 2026. In the [perfect matching reduction](threshold-geometry.md)
the hidden matching lives on a single Young register with even row
lengths. The two operations below cost $\widetilde O(n)$ gates on
**every** such shape up to size $2n$.

1. Append any number of fixed terminal pairs in the matching Fourier
   basis, coherently on arbitrary input tableaux.
2. Prepare and remove the hyperoctahedral fixed vector for a prescribed
   ambient shape. Thus the one-tableau register is interchangeable
   with the corresponding right-invariant subspace of the ordinary
   two-index Fourier register. The reflection about this subspace acts
   on unrestricted two-index inputs.

The gates implement two different laws on horizontal dominoes. One
uses forward ordinary branching once per pair, the other uses reverse
ordinary branching once per pair. Neither uses the ordinary Fourier
transform. The cost analysis is an extension of the project's
[reflected-walk](../growth/fourier-extension.md) and
[sparse deletion](../growth/sparse-tableau.md) proposals. The upper bounds
are analytic circuit proposals with small exact checks.

These operations remove the need to assume a free change of gauge,
a preloaded invariant vector or a small number of dummy pairs.
They do not yet compare the number of monochromatic edges of an
unknown matching.

## 1. Exact formulas in both directions

Let $\mu=2\lambda$ be an even-row shape of size $2j$ and let
$d_\mu$ be its ordinary tableau count. Use the positive matching
convention of [the branching proof](threshold-geometry.md#1-coordinates-signs-and-adjoining-an-edge).
The module of perfect matchings is $\bigoplus_{\lambda\vdash j}[2\lambda]$
with one copy of each summand. For the consecutive matching $M_0$,
$H_j=S_2\wr S_j$ is its stabilizer. Write $v_\mu$ for the positive
unit $H_j$-fixed line and $D_j=(2j-1)!!$, $D_0=1$.
Then
$$
 |\widehat{gM_0}\rangle=\bigoplus_\mu\sqrt{d_\mu/D_j}\,
                                  \rho_\mu(g)v_\mu .
$$
Here $gM_0$ denotes relabeling both ends of every edge.
For a row $i$, let $e_i$ mean one box added in that row.
The fixed-pair extension sends
$$
 |\mu,P\rangle\longmapsto
 \sum_i\sqrt{u_\mu(i)}\,|\mu+2e_i,Pii\rangle,\qquad
 u_\mu(i)=\frac{d_{\mu+e_i}}{(2j+1)d_\mu}.                    \tag{1}
$$
Every addable row is allowed since all gaps between distinct lengths
are at least two. In particular the first box is a genuine
Plancherel addition and the second is deterministic. This is the
identity-mate fiber in the point induction to $S_{2j+1}$, followed by
the unique even completion. All signs are positive in this gauge.

Conversely, given $\nu=2\kappa$ of size $2j+2$, the last domino
of $v_\nu$ is in removable row $i$ with probability
$$
 d_\nu^\downarrow(i)=\frac{d_{\nu-e_i}}{d_\nu},\qquad
 v_\nu=\sum_i\sqrt{d_\nu^\downarrow(i)}\,|v_{\nu-2e_i},ii\rangle.
                                                               \tag{2}
$$
To prove this, compare consecutive matchings before and after (1).
The corresponding squared coefficient at $\mu=\nu-2e_i$ satisfies
$$
         \frac{d_\mu}{D_j}u_\mu(i)
       = \frac{d_\nu}{D_{j+1}}d_\nu^\downarrow(i).
$$
The supports from distinct predecessors are orthogonal. Equation (2)
follows including its phase. These probabilities sum to one by
ordinary branching. For example, at $(4,2)$ the two removable rows
have probabilities $5/9$ and $4/9$. The fixed line is generally **not**
the uniform superposition of horizontal-domino tableaux.

## 2. Concentration for double moves

We give the changes to the two estimates underlying the gate counts.
All sizes in asymptotic estimates are at most $2n$. Set
$L=C\lceil\log((2n+2)/\epsilon)\rceil$ and $Y=C' L^3$.
At height $y=\operatorname{Im}z\ge Y/2$ define
$$
 R(z)=(z+h)\prod_{i=1}^h\frac{z-(\mu_i-i)-1}{z-(\mu_i-i)},
 \qquad G(z)=1/R(z),
$$
padding the ordinary diagram by empty rows as needed.
The partial fractions are
$$
 G(z)=\sum_x\frac{u_x}{z-x},\qquad
 R(z)=z-\sum_x\frac{r_x}{z-x},\qquad r_x=|\mu|\,d_\mu^\downarrow(i).
$$
Here $x$ is the first added or first removed content respectively.
They follow by taking residues of the ordinary hook product. For
growth $G$ and deletion $R$, the log jump of the indicated function
is exactly
$$
 b_x^\pm(z)=-\log(1-(z-x)^{-2})
             -\log(1-(z-x\mp1)^{-2})
           =2(z-x)^{-2}+O(|z-x|^{-3}),                       \tag{3}
$$
where the plus choice is for growth. This follows by multiplying
the two single-box updates. The cubic remainder is important.

**Growth.** Run a rate-one Poisson process with choices $u_x$ and
$\dot z=2G(z)$. The continuous derivative of $\log G(z)$ is
$-2\sum_x u_x/(z-x)^2$, canceling the leading drift. Up to the
height stop, the integrated remaining drift is at most a constant
times
$$
 \int\sum_x u_x|z-x|^{-3}\,dt
        \le \int(-\operatorname{Im}G)/y^2\,dt=O(1/Y).
$$
The analogous fourth-power integral is $O(1/Y^2)$, bounding the
predictable squared jumps. The individual jumps are $O(Y^{-2})$.
Thus the stopped exponential martingale with parameter $Y$ for both
signed real and imaginary parts gives log change $O(L/Y)$ outside
probability $O(e^{-L})$.

The [deterministic mesh argument](../growth/fourier-extension.md#2-a-bound-independent-of-the-initial-shape)
is unchanged up to doubling the time interval. In particular the
velocity bound and the negative height derivative both acquire
the factor two, so the same square-root height-ratio bound controls
separation of forward curves. Use a mesh in a box enlarged by a
constant factor to include all backward endpoints.
At the integer $x$ maximizing $A=-\operatorname{Im}G(x+iY)$ after
$k$ jumps conditioned at time $k$, the harmonic sum gives
$|G|\le O(\log(2n+2))A$.
The logarithmic estimate keeps $-\operatorname{Im}G$ above $A/2$
on this curve, so $y_0\ge Y+kA$ and $A/2\le 1/y_0$.
Poisson conditioning costs $O(\sqrt{k+1})$ in probability.
Consequently from **any** starting shape, except with probability
$\operatorname{poly}(n,L)e^{-L}$ simultaneously over elapsed steps,
$$
                 \max_x u_x \le H/\sqrt{k+1},
                   \qquad H=\operatorname{poly}(L).           \tag{4}
$$

**Deletion.** Within an epoch starting with $M$ dominoes use rates
$r_x/2$ and $\dot z=-R(z)$. The total rate is the current number
$m$ of dominoes. The continuous log derivative $-R'(z)$ together
with (3) gives drift $-1+O(\sum_x r_x|z-x|^{-3})$.
Now $-\dot y=\operatorname{Im}R=y(1+\sum_x r_x/|z-x|^2)$,
so the same cubic and quartic integral bounds hold. This proves
the stopped estimate for $\log R_t(z_t)-\log R_0(z_0)+t$ with the
same precision and failure bounds. The velocity and rational form
are exactly those of the [ordinary mesh estimate](../growth/tableau-characteristics.md#choosing-an-endpoint-after-seeing-the-shape),
with twice the mass cap.

For clarity the [local argument](../growth/sparse-tableau.md#1-a-local-bound-for-deletion-rates)
takes $B=Y+\sqrt{2M/t}$ and maximizes
$\operatorname{Im}R_t(x+iY)/(|x|+B)$. If this ratio is large, the
harmonic sum within distance $B$ and the far bound $2M/B\le B$
put the modulus within a logarithmic factor of the imaginary part
$I$ at the maximum. On the backward curve that imaginary part then
stays within $5\%$ of $e^{t-u} I$ at time $u\le t\le\log 2$.
Consequently $y_0\ge .95t I$ and
$I/2\le\operatorname{Im}R_0-y_0\le 2M/y_0$ for a sufficiently large
ratio, bounding the ratio by a constant after all.
Condition on $m$ remaining at $t=\log(M/m)$, a mode of
$\operatorname{Bin}(M,e^{-t})$, at cost at most $M+1$ in failure
probability. Each pole contributes $r_x/Y$ to the imaginary part.
With $s=M-m$ deletions, including $s=0$ by the trivial bound,
$$
         r_x/2\le H\left(|x|+\frac M{\sqrt{s+1}}\right).       \tag{5}
$$
If $Y>2M$ this is immediate after increasing $H$. Union bound over
the steps of an epoch, and restart at the next half size.

## 3. Implementing the two growth directions

**Forward.** Use (4) with [the compressed reflected walk](../growth/fourier-extension.md#3-an-auxiliary-square-of-quadratic-area-with-short-records)
on the complement in a square of even side $D=16(n+1)$.
In each time slot sample just the first box by a hook walk from a
uniform complementary cell. At current ordinary size $2m$ its
proposal probability is $u_x(D^2-x^2)/(D^2-2m)$.
Accept with probability $(D^2-2m)/(2(D^2-x^2))$, capped at one
on repaired inputs. The true mean acceptance is exactly $1/2$.
Record the row twice in the output, and remove **two** cells from
that complementary row. The second deletion needs no new randomness.

After $k$ new dominoes take a batch of
$\max(1,\lfloor\sqrt{k+1}/(C_1 H)\rfloor)$ slots truncated at the
end. Guess one row per slot and apply the common-tape iterations
of [the ordinary path algorithm](../growth/plancherel-path.md#3-scheduling-many-growth-steps-together).
Subtract twice the guessed row counts, clip and sort. With $e$
incorrect earlier guesses the symmetric difference is at most $4e$
cells. Use the scheduled size in the acceptance threshold. The
ordinary common-tape bound for exit cells applies before the extra
deterministic deletion and is now $O(eH/\sqrt{k+1})$ per slot,
including the mean two attempts. Increasing $C_1$ absorbs the doubled
sensitivity. Each slot's tape is independent of earlier guesses.
The same first-error union bound and $O(L)$ sweeps suffice.

A guessed row contributes at most two crossed-column records.
Both row-major indexing and the compressed row and column probes
therefore use $\widetilde O(\sqrt n+B)$ gates per layer for batch
length $B$, by the same sorted joins. The complement has
$O(\sqrt n)$ distinct row lengths. Every true first box is known
from the trajectory, so [the conditional erasure](../growth/plancherel-path.md#4-removing-the-extra-rejection-bits)
works with the same successful walk and failure predicates.
The extra box introduces no posterior dependence. There are
$\widetilde O(1+\sqrt n)$ batches, so the total is $\widetilde O(n)$.

**Backward.** Use (5) in the [fixed-name deletion algorithm](../growth/sparse-tableau.md#2-independent-attempts-with-fixed-target-names).
Use rows and columns of the **half shape** $\lambda$, with two names
per $1\le i\le\sqrt M$.

* Row $i$ is active when $\lambda_i\ge i$, at ordinary content
  $x=2\lambda_i-i$, with step $-2$.
* Column $i$ is active when $\lambda'_i>i$, at ordinary content
  $x=2i-\lambda'_i$, with step $+1$.

These two cases partition the removable corners. In the column
case positive $x$ is possible, so the half-shape activity check
must replace the old sign-of-content check. While a name remains
active its coordinate only changes on its own accepted events.
Indeed a deletion at $(a,b)$ with $b\ge a$ shortens a column of
height $a\le b$ which is already inactive. For $b<a$ it shortens
an already inactive row. Activity cannot return. At a noncorner,
an active name cannot accidentally address another row's removable
content. For a row this follows by strict decrease of row-end
contents. For a column, higher rows end strictly to the right in
content order and lower rows have length less than $2i$.
The bottom row of that column has the requested right edge precisely
when that candidate is removable.

In either case $|x|\le 2M/i$. Give each name a dyadic envelope
$w_{s,i}$ within a constant factor above
$H(2M/i+M/\sqrt{s+1})$ for the rate $r_x/2$. As in the cited
algorithm take a power of two $W_s$ between twice and four times the
sum of the weights, select a name with probability $w_{s,i}/W_s$,
and accept active poles with probability $\min(1,r_x/(2w_{s,i}))$.
On good prefixes the success probability is $m/W_s$. Pad to
$O(L W_s/m)$ attempts per step. The sum over $s<M/2$ up to rounding
is $\widetilde O(M)$ by the harmonic sum and the sum of
$\sqrt{M/(s+1)}$.

In [the time recursion](../growth/sparse-tableau.md#3-a-reversible-time-recursion)
keep the arithmetic progression of candidate coordinates with the
new step for each name. Its length is one plus the number of
occurrences of that name in the interval. A deletion at ordinary
content $x$ contributes charges $+1$ at $x,x-1$ and $-1$ at
$x+1,x-2$ by (3). Count coincidences exactly and sum the remaining
log distances by the same sorted dyadic moments. A pole has rate
$r_x$ equal to the exponential of the resulting log potential.
The half-shape deletion row is the row name or the recorded column
height. Thus each accepted event writes that row twice and all
successful names are recoverable from the path. The [inverse
conditional preparation](../growth/sparse-tableau.md#4-restoring-the-raw-bits)
uses the same $m/W_s$ and the two altered candidate rules.
Every failure predicate still has probability at least $1/2$.
The minimum positive conditional corner mass is at least $1/(2m)$
by the hook product. The separate polar preparations for failure
work, the geometric first-success law and the inverse tape erasure
therefore retain their polynomial condition bounds. Summing the
geometric epochs gives $\widetilde O(n)$.

**Precision and coherent control.** Both procedures allow fixed
public maxima and branch-dependent sizes. Keep the start size and
irrelevant prefix fields through the circuit. For (1) the input
tableau and shape are recovered from the output prefix. For (2) the
shape is retained. Thus the ideal comparison is an orthogonal direct
sum over inputs, including when these labels are entangled. For (1)
one can copy the prefix to an untouched output area and append the
prepared suffix, uncomputing the starting shape from the prefix.
Give the exceptional paths, failed caps and rounded comparisons
total probability $O(\epsilon^2)$ by increasing $L$. The rounded
binary thresholds and logarithmic potentials need $O(L)$ bits of
precision with a sufficiently large constant. The number of comparisons
is polynomial, the minimum nonzero one-step mass is inverse polynomial,
and noncorners are identified exactly. Use the same rounded predicates
on the recorded trajectories for inverse tape preparation. As in the
underlying samplers, couple finite and continuous comparison words,
discard the discrepant probability, and charge twice its square root
in vector error. Distribute another $O(\epsilon)$ over all synthesized
gates and constant-cutoff polar steps. This does not use postselection
on any specified endpoint or an indexed memory oracle.

## 4. Two independent projectors

The first application is to the ordinary two-index Young register at
size $2n$. Define the isometry
$$
    J|2\lambda,P\rangle=|2\lambda,P,v_{2\lambda}\rangle .
$$
By (2), $J$ and its adjoint on the image cost $\widetilde O(n)$.
The corresponding hidden column is exactly
$$
 J|\widehat{gM_0}\rangle
       = |H_n|^{-1/2}\sum_{h\in H_n}|\widehat{gh}\rangle .
$$
Indeed group averaging projects onto the fixed line on the right,
and $D_n=(2n)!/|H_n|$. Hence $JJ^\dagger$ averages over the
**whole** right wreath product. To reflect about it, test even
rows, undo the controlled fixed-line preparation on the right,
phase its legal zero source including clean work and restore.
Set the test to false for all other shapes. Swap the two tableaux
for the left version. No promise on the input of either reflection
is required. These operations include the permutation of the $n$
pairs amongst themselves.

The other application is within the one-tableau matching space.
For the composition $V$ of (1) from $m$ to $n$ pairs,
$VV^\dagger$ is the diagonal test that the last $n-m$ prescribed
edges are **all present**. Phase the complete clean source between
the inverse and forward preparations. The same test is valid for a
controlled $m$ with a padded circuit. For either projector a clean
isometry error $\delta$ changes its projector by at most $2\delta$
and the reflection by at most $4\delta$, including leakage.
In particular binary search recovers the last absent consecutive
edge, with a sentinel when all are present. The filtered suffix is
still a conjunction, which leaves the threshold problem open.

For the [bipartite construction](threshold-geometry.md#3-using-just-the-comparison)
append as many dummy pairs as active edges by (1), and use the
linear-size layer of middle swaps. This supplies every shift in the
binary search **on any active matching input**. A physical signed
test close to the desired diagonal after compression by each such
isometry yields the corresponding logical test, since one can
include the extension in the binary experiment and simulate its
signed block as in [the observable construction](../spin/blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment).
This statement requires accuracy on the whole logical matching
space for that simulation. It is separate from assuming a clean
comparison only on the bipartite span.

The [finite calculations](../../../experiments/threshold_domino.py) and
[tests](../../../tests/test_threshold_domino.py) check the two laws, the
invariant line against generators and the matching columns, the
pole updates and the compressed candidate names. They test exact
algebra and small matrices, not the asymptotic precision estimates.
