# A power saving on the moving part of restricted preparation

Research note, 29 December 2026. In the [restricted preparation
problem](collective-reset.md#5-a-sufficient-block-preparation), the aim is
to beat $K^2 b$ by a fixed power of $K$, for $b=\lceil K^{1-\gamma}\rceil$
with a sufficiently small fixed $\gamma>0$. This note gives a reduction.
The conversion left in (3) is open.

Let $1\le b\le K$, $a+s\le K$, $s\le b$, $q\le K$. Use $G_{p,q}$
for the signed closed grid, with V steps down and H steps across.
Write $h_V(\mu)$ for the chain adding whole columns of $\mu$ and
$h_H(\lambda)$ for the one adding whole rows of $\lambda$, padded
with empty steps as needed. The input includes the coherent controls
$\mu,\lambda$ and an arbitrary V chain $u:\mu\to\lambda$ of $s$ steps.
The desired output consumes $u$ and produces
$$
             G_{a+s,q}^\dagger |h_V(\mu)u,h_H(\lambda)\rangle .  \tag{1}
$$
The bounds count bounded-arity gates including reversible layout and
erasure. Tildes suppress powers of $\log((K+2)/\epsilon)$ for norm
error on the promised input with arbitrary references.

## 1. Two passes through the rows

Choose a public integer $L\asymp b(K/b)^{1/8}$ in $[b,K]$. For each
$i\le q$ let $\theta_i=L\lfloor\lambda_i/L\rfloor$. Define an H path
$P=P(\lambda)$ of length $2q$ with shapes $P_j$ as follows.

1. In $q$ steps add rows of lengths $\theta_1,\ldots,\theta_q$.
2. In $q$ more steps extend row $i$ from $\theta_i$ to $\lambda_i$,
   in increasing order of $i$.

Every step is horizontal. Extending a row is legal because the preceding
row is already at its final width. This is a different vector in the
column representation. Its installation and removal must be paid for.

With $P$ supplied, invert just the last $s$ V rows of the grid with
output chains $u,P$. Its southwest and northeast endpoints are empty
and $\mu$, respectively. The resulting registers are an $s\times 2q$
table $C$ and an H path $J$ from empty to $\mu$. They may be entangled.
Write $J_j$ for its shape at column $j$. The cost of this operation,
using the [boxed open-grid bound](boxed.md#3-a-quarter-power-for-the-open-grid)
and the [compact cell circuit](../hexagon/circuits.tex), is
$$
       \widetilde O\left(K^2+K^2 b\,(b/K)^{1/8}\right).           \tag{2}
$$

**Right half.** Undo the second pass first. Its southwest and northeast
endpoints are $\theta,\mu$ and the output peak is $\lambda$. The V
and H capacities are $Kb$ and $KL$, respectively. The H bound
counts full run lengths before any hit is removed. All true endpoints
fit the $K$ square. Thus the cost from the boxed result is
$$
 \widetilde O\left(K^2+K^{1/2}(KL)(Kb)^{1/4}\right)
  =\widetilde O\left(K^2+K^2 b\,(L/b)(b/K)^{1/4}\right).
$$
The V lengths for the next half are the ones just returned, with
the hits in the right half subtracted. Their new endpoint depends
coherently on those hits and on the restored path.

**Left half.** At any column $j\le q$ the bottom vertex is the
truncation $(\theta_1,\ldots,\theta_j)$. Every vertex exposed above
it differs by at most $s$ deletions in **each** row. Indeed each V
edge deletes at most one box per row when read backwards. In the
inverse sweep undo one V row at a time, right to left. Each newly
exposed vertex is related by just such a V step to the vertex
below it. This argument applies to the support after each cell,
including the first V edge supplied by the right half.

There are at most $\lfloor K/L\rfloor$ distinct positive values in
the reference truncation. A plateau of value $t$ gives at most
$s+1$ different values in $[t-s,t]$. Thus a uniform cap for the
number of corners plus one is $O(1+Kb/L)$. No square-root loss
from a bound on total deletions is needed. The
[moving vertex schedule](grid-fuse.md#2-corner-costs-along-the-virtual-chain)
implements each inverse mixed cell with this many records up to
logarithms. Store the horizontal vertices in an array, carry the
northeast vertex along the moving V run and replace the southeast
vertex by the inverse output. The signed cofactor phases use the
same compressed intervals. Boundary conversions and joins fit
$\widetilde O(K^2)$, including any transition to the wider records of
the right half. Use fixed capacities on the ideal trajectory and
extend the circuit off that subspace as in the compact construction.
The $s q$ cells therefore cost
$$
      \widetilde O\left(K^2+K^2 b\,(b/L)\right).
$$
Balancing $b/L$ with $(L/b)(b/K)^{1/4}$ gives (2). Both halves
are exact ideal inverse sweeps with the same star-last convention.
The hit bits are concatenated in their original column order. No
table permutation phase appears.

## 2. One remaining conversion

Here is a single sufficient circuit target with a promise on **every**
prefix. Keep $\lambda$ and the endpoint $\nu$ of $J$ as controls.
Allow any $a'\le K$ with $\nu_1\le a'$. Require a clean isometry
with its adjoint on the image
$$
 |J\rangle\ \longmapsto\
    G_{a',2q}^\dagger|h_V(\nu),J\rangle,\qquad
 0\le (P_j)_i-(J_j)_i\le b
       \quad(0\le j\le2q,\ 1\le i\le q).                      \tag{3}
$$
Parts are zero padded. Require the actual signed amplitudes, with
no copy of $J$ left in work registers. Denote its cost by $B(K,b)$.
Only the actual outputs of §1 and the single reference path $P$ are
needed, so the displayed promise can also be narrowed to their span.

The outputs of §1 satisfy (3) with $\nu=\mu$ and $a'=a$. The same
vertical deletion argument works on the right half, since each
restored shape is at the top of the vertical column below the
specified bottom vertex. Equivalently, expand the inverse ideal
product over all internal vertices. Every nonzero term has a legal
V chain at every column, irrespective of cancellation between terms.
Also $J=P$ satisfies (3) with $\nu=\lambda$ and $a'=a+s$.
In both cases the H path is close to its earliest possible filling
in a specific sense. At most $L-1+b$ boxes of row $i$ are added after
step $i$, since
$$
      0\le\nu_i-(J_i)_i\le\lambda_i-\theta_i+b .
$$
This bounds the number of delayed boxes by $K(L+b)$.

**Assembly.** Apply (3) to the residual chain of §1. Concatenating the
returned top array and $C$ gives precisely
$G_{a+s,2q}^\dagger |h_V(\mu)u,P\rangle$. This follows by processing
the upper rectangle first in the forward grid. The lower sweep never
acts on the upper V path. The subcall consumes $J$ even when its
margins are entangled with $C$.

To replace $P$ by the desired highest H path, reset all $a+s$ V
modes with the [collective row reset](collective-reset.md#2-paying-for-one-controlled-block).
In the ideal highest subspace the state of the array is now
$G_{a+s,2q}^\dagger |h_V(\lambda),P\rangle$. The original V index
is in the reset registers. Use (3) backwards at $\nu=\lambda$,
erase $P$ by its known description and prepare the joint highest
Ferrers table with phase $(-1)^{\sum_i\binom{\lambda_i^\top}{2}}$.
Undo the reset. The replacement of the H vector commutes with the
row action, so the intertwiner argument of the reset applies with
error at most twice the leakage plus the component errors. The last
$q$ H slots now have zero weight. They are empty in the physical
array and can be dropped. Omit them at the end, after the inverse
reset. This proves the cost bound for (1)
$$
 \widetilde O\left(
  K^2+ K^2 b\,(b/K)^{1/8}+K^{3-\eta}+2B(K,b)\right),           \tag{4}
$$
where $\eta>0$ is the reset saving. Use component errors at most
$\epsilon$ divided by a sufficiently large polynomial in $K$.
All auxiliary margins are computed from the current description
and erased using the equivalent description on the other side.

For $b=\lceil K^{1-\gamma}\rceil$ with $0<\gamma<\eta$, a bound
$B(K,b)=\widetilde O(K^{2-\sigma}b)$ for some fixed $\sigma>0$
would give closed-grid saving $\min(\gamma/8,\eta-\gamma,\sigma)$
after the $O(K/b)$ calls in [the original reduction](collective-reset.md#5-a-sufficient-block-preparation).
The [four-rectangle identity](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains)
would then transfer this to arbitrary Young diagrams under the
remaining short-interval hypotheses. The savings in (2) apply to
the lower rectangle only. The cost of (3) is still outstanding.

## 3. For the full transform a relative change suffices

There is a weaker target if the goal is the full transform. Keep a
particular physical H state throughout the V growth. Its absolute
preparation is needed only once per whole axis. To avoid jumps in
the rounded path when a row length passes a multiple of $L$, round
the **row index** instead. For any diagram $\rho$ set
$$
 D_i(\rho)=\rho_{L\lceil i/L\rceil}
$$
using zero parts past the last row. Write $P(\rho)$ in this section
for the path that fills $D(\rho)$ in row order and then extends each
row to $\rho$, again in row order.

The proof of (2) still applies. There are at most $\lceil K/L\rceil$
plateaus. The number of boxes in the second pass is at most $KL$,
since on each group it is bounded by $L$ times the drop of the row
length and the drops telescope. Individual second-pass lengths
can be as large as $K$. Only their sum was used in the open-grid
bound. Since $0\le\lambda_i-\mu_i\le b$, we also have
$0\le D_i(\lambda)-D_i(\mu)\le b$. For every prefix $j$ and row $i$,
both $P_j(\mu)$ and $J_j$ are within $b$ deletions of $P_j(\lambda)$.
In particular
$$
          |(J_j)_i-(P_j(\mu))_i|\le b .
$$
The reference $P(\lambda)$ adds boxes of row $i$ only at steps
$i,q+i$. Outside those two steps a new addition to row $i$ in $J$
reduces its deficit relative to $P(\lambda)$. The deficit is at most
$b$ just after either scheduled step and there are no additions before
step $i$. Thus **at most $2b$ boxes per row**, or $2Kb$ in total,
are added at other steps. This bound also holds with length rounding
in §2.

Write $X(v,H)=G^\dagger(v,H)$ for a physical array state. It suffices
to implement the relative isometry
$$
      X(h_V(\mu),P(\mu))\otimes|J\rangle
        \longmapsto X(h_V(\mu),J)                             \tag{5}
$$
on the above promise with $\mu,\lambda$ available. The input reference
is consumed. This differs from a map retaining a copy of $J$ or
using a freely supplied catalyst.

To prove sufficiency, maintain $X(v,P(\mu))$ after each completed
block. The next block has input tail $u$ and new endpoint $\lambda$.
Reset the old V rows to obtain the left reference in (5), keeping
the history. Compute $P(\lambda)$ and run the lower inverse of §1
on $u,P(\lambda)$ to obtain $C,J$. Use (5), append $C$ and clear
$\mu$ against the highest counts of the old rows. Undo the old V
reset. This gives $X(vu,P(\lambda))$ by the same intertwining
argument as the [original growth step](collective-reset.md#5-a-sufficient-block-preparation).
The empty initial array is the starting reference.

At the very end change $P(\lambda)$ to $h_H(\lambda)$ as in §2.
Now the one absolute preparation of $X(h_V(\lambda),P(\lambda))$
can use the [moving-reference closed circuit](dense-flow.md).
For $l\le q$ the slack is
$\sum_{i\le l}(\lambda_i-D_i(\lambda))$. For $l>q$ it is the mass
of the remaining second-pass steps. Thus every slack is at most
$KL$ and their sum is $O(K^2L)$. The cost is
$\widetilde O(K^2+K^{5/2}\sqrt L)$, paid once. Install the opposite
axis by the [signed transpose and outer reset](collective-reset.md#5-a-sufficient-block-preparation).
This needs a constant number of whole growth procedures.

If $T(K,b)$ is the price of (5), a sufficient cost for the closed
transform is therefore
$$
 \widetilde O\left[
  K^{5/2}\sqrt L+
  (1+K/b)\left(K^2+K^{3-\eta}+K^2 b(b/K)^{1/8}+T(K,b)\right)
 \right].                                                     \tag{6}
$$
Here $K^{5/2}\sqrt L=O(K^3(b/K)^{7/16})$. The same threshold as
in §2 suffices for $T(K,b)$. The current absolute sparse circuit
does not supply that threshold. Running it afresh on every block
would spend a budget of order $K^3(K/b)^{9/16}$ up to logarithms.
For the residual path too, each slack is bounded by $O(KL)$ by
the prefix promise. That estimate alone gives no speedup for (5).

## 4. Scope and checks

The [fixed-margin lower bound](seed-cell-obstruction.md) concerns
a reverse sweep exposing separate V subset registers on the original
highest H path. The two-pass path changes the intermediate states,
and the fine rectangle uses the boxed open circuit. The lower bound
therefore does not contradict (2), and it gives no lower bound on
the cost of (5).

The [signed checks](../../../tests/test_seed_split.py) compare a
single inverse against the two component rectangles, then compare
the upper conversion followed by concatenation against the full
inverse on the altered path. They include signs, variable hit
counts, and empty halves. They use dense finite matrices to supply
the upper conversion. No implementation of (5) at the target cost
is assumed in those checks.
