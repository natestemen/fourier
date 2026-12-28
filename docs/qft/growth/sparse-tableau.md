# Uniform tableau and Bell preparation at the number of boxes

15 December 2026. Write $d_\lambda=f^\lambda$. The following is a
candidate clean bounded-arity isometry, controlled by any partition
$\lambda$ of size $N\le n$:
$$
 |\lambda,0\rangle\ \longmapsto\
 |\lambda\rangle\,\frac1{\sqrt{d_\lambda}}
              \sum_{T\in{\rm SYT}(\lambda)} |T\rangle ,
 \qquad \widetilde O(n)\text{ gates}.                         \tag{1}
$$
Copying tableau basis fields gives the real paired state $\Phi_\lambda$.
The tilde hides fixed powers of $\log(2n/\epsilon)$ for clean vector
error $\epsilon$. There is no bound on the area of the enclosing
rectangle. This matters for converting between reciprocal
Clebsch–Gordan multiplicity spaces in
[the phase factorization](../reductions/phase-branches.md).

The new ingredients over [the bounding-box proof](tableau-characteristics.md)
are a local rate estimate at content $x$, proposals indexed by
Frobenius arms and legs, and a deterministic time recursion.
Sequential decisions can use tightly bounded tables of possible
future addresses. No step assumes coherent random-access memory.

## 1. A local bound for deletion rates

At size $m$ the down probability of a removable cell of content
$x$ is $q_x=d_{\lambda-\square_x}/d_\lambda$. Set $r_x=m q_x$,
using zero at other sites. This chain deletes the entries of a
uniform standard tableau in descending order by telescoping.

Start one epoch at size $M$ and end at $\lfloor M/2\rfloor$.
For $L$ a large integer multiple of
$\lceil\log(2(n+2)/\epsilon)\rceil$, except with probability
$\operatorname{poly}(n,L)e^{-L}$, throughout the epoch, with
$s=M-m$ deletions completed,
$$
       r_x\le H\left(|x|+\frac{M}{\sqrt{s+1}}\right),
                   \qquad H=\operatorname{poly}(L).           \tag{2}
$$
The constants are uniform in the starting shape. The use of
$|x|$ in place of maximum row or column length is important.

Here are the details extending [the characteristic estimate, §§2–3](tableau-characteristics.md#2-continuous-deletion-and-concentration-along-a-characteristic).
Run the continuous-time chain with rates $r_x$ for $0<t\le\log2$.
Put $Y=C L^3$ and
$$
 R_t(z)=z-\sum_x r_x(t)/(z-x),\quad
 B=Y+\sqrt{M/t},\quad
 A=\max_{|x|\le M,\ x\in\mathbb Z}
             \frac{\operatorname{Im} R_t(x+\mathrm iY)}{|x|+B}.
$$
For $Y>M$ the needed bound is automatic. Otherwise, at
a maximizing $x$ we have
$$
 |R_t(x+\mathrm iY)|
       \le C_1(1+A\log(2M+2))(|x|+B).                        \tag{3}
$$
On $|u-x|\le B$ split the support into intervals of
$\lceil Y\rceil$ sites. Each contains rate mass at most
$C_2 YA(|x|+B)$ by testing the imaginary part at a site in
that interval. The reciprocal distances give a harmonic sum.
Farther sites together cost at most $M/B\le B$.

For $A$ larger than an absolute constant, (3) makes the ratio
of modulus to imaginary part at most $O(\log(2M+2))$. The uniform
logarithmic estimate (5) in the cited proof applies to the backward
characteristic ending at this maximizing point. Its deterministic
mesh already includes every such endpoint. If
$I=A(|x|+B)$, the imaginary part along that curve at time
$u$ therefore lies between $0.95e^{t-u} I$ and $1.05e^{t-u} I$.
Writing $y_0$ for its initial height, integration gives
$Y+0.95(e^t-1)I\le y_0\le Y+1.05(e^t-1)I$. As $Y\le I/4$
in this case, $I/2\le\operatorname{Im}R_0(z_0)-y_0\le M/y_0$
and $y_0\ge0.95 t I$. This bounds $I$ by $O(\sqrt{M/t})$ and
therefore $A$ by an absolute constant in every case.
A pole's own contribution is $r_x/Y$. We obtain
$r_x(t)\le C_3 Y(|x|+Y+\sqrt{M/t})$.

For $M/2\le m<M$ condition on the size at $t=\log(M/m)$ being
$m$. This is a mode of $\operatorname{Bin}(M,e^{-t})$, costing
at most $M+1$ in failure probability. Use $t\ge s/M$,
$r_x\le M$ for $s=0$, and union bound over steps. This proves
(2), for instance with $H=C_4(1+Y)^2$.

## 2. Independent attempts with fixed target names

Use two names per diagonal index $1\le i\le\lfloor\sqrt M\rfloor$.

* The row name proposes the last box of row $i$ at content
  $x=\lambda_i-i$ if $x\ge0$. Charge diagonal cells to this name.
* The column name proposes the bottom box of column $i$ at
  $x=i-\lambda'_i$ if $x<0$.

A name outside its half-line is inactive. Every removable cell
has exactly one name. Its absolute content is at most $M/i$ by
containment of the rectangle ending there. An active row candidate
moves by $-1$ only after a successful attempt of that same name.
An active column candidate similarly moves by $+1$. A perpendicular
line shortened by an off-diagonal deletion is already inactive.
A diagonal deletion affects a column already inactive at zero.
Ignore such changes forever, since inactive names cannot reactivate.
Thus the initial content, a fixed direction and the count of
accepted attempts of that name suffice.

Give each name at step $s$ an integer envelope $w_{s,i}$ between
$H(M/i+M/\sqrt{s+1})$ and a constant times this quantity.
Use dyadic bins $2^a\le i<2^{a+1}$ and round the bound at the first
index up to a power of two. Take a power of two $W_s$ between twice
and four times the sum of all weights, including both orientations.
Assign each name an interval of $w_{s,i}$ codes and leave the
rest dummy. Decode a uniform code below $W_s$ using the logarithmic
list of bin totals. A valid proposal passes if an independent
uniform fraction is below $\min(1,r_x/w_{s,i})$. Padding,
inactive names and noncorners fail. Without clipping the success
probability is $m/W_s$ and the conditional choice is exactly $q_x$.
The failure probability is always at least $1/2$.

Give this step $T_s=\lceil C_5 L W_s/m\rceil$ attempts.
Take the first success and ignore the rest. A timeout is flagged.
Couple to ideal deletion up to the first violation of (2) or a
timeout. Their disagreement probability is
$\operatorname{poly}(n,L)e^{-\Omega(L)}$. All candidate names
are specified by the initial independent bits, even after success.
Because $m>M/2$, the total tape length in attempts satisfies
$$
 \sum_{\rm epoch}T_s
  \le C_6 LH\sum_{s<\lceil M/2\rceil}
         \left(\log(2M)+\sqrt{M/(s+1)}\right)
  =\widetilde O(M).
$$
Restart at sizes $M=N,\lfloor N/2\rfloor,\ldots$. The bound (2)
holds uniformly conditional on the starting shape in each epoch.
For coherent $N$ use the $j$th capacity $\lfloor n/2^j\rfloor$,
compute actual step intervals by prefix sums, and fill public slots
by sorted joins with the corresponding step records. Round by
integer comparisons with a sufficiently large integer $H$. Empty
epochs are masked. All caps sum to quasilinear cost.

## 3. A reversible time recursion

Let $T$ be the padded epoch length in trials. Its leaves run
chronologically. The complexity here is gate count, including
the reverse computation.

Represent $R(z)$ by integer charges, initially +1 at addable
contents and $-1$ at removable contents. Indeed $R$ is the product
of the corresponding powers of $z-x$. Deleting at $y$ multiplies
it by $(1-(z-y)^{-2})^{-1}$, so each deletion contributes $+2$
at $y$ and $-1$ at each of $y-1,y+1$. For a target $x$ keep
$$
   e(x)=\text{net charge at }x,\qquad
   l(x)=\sum_{z\ne x}e(z)\log|x-z|.                           \tag{4}
$$
At a pole $e(x)=-1$ the rate is $\exp(l(x))$. Otherwise reject.
With the half-line test this enforces legality exactly.
Only a legal pole needs exponentiation. Clamp its log to
$[0,\log m]$ before that operation, since $1\le r_x\le m$
at a removable cell by the hook product. Away from poles the
log itself is all that is stored. The absolute charge sum is
$O(M+T)$ even before cancellation, and all trial coordinates
have magnitude $O(M+T)$, so a logarithmic number of integer
bits suffices for the signed log accumulators.

For a node $I$ of a balanced time tree let $a_i(I)$ be the
occurrences of name $i$ including orientation. For each name
present keep its entry candidate $x_i$ and the values (4) at
$$
         x_i,\ x_i+\delta_i,\ldots,x_i+a_i(I)\delta_i ,
                   \qquad \delta_i\in\{-1,1\}.                \tag{5}
$$
These tables have at most $2|I|$ records. Root tables use the
initial charges and name counts obtained by sorting the trial list.

* At a leaf use its entry candidate and comparison word. Carry
  one bit indicating prior success in this step, resetting on a
  new deletion step. Stop making changes after a flagged timeout.
* Restrict the parent tables to the left half and evaluate it.
  Count accepted left events by name and shift the right entry
  candidates by those counts. The full range (5) for the right
  lies in the parent table. Copy the subranges by sorted joins
  on name and offset. Add to (4) the charges of the successful
  left events, evaluated at those right targets. Evaluate the
  right half, also passing the left boundary success bit.
* For the simultaneous sums use the [dyadic potential calculation](../compiler/exterior-resources.md#3-integer-moments-for-the-residue-masses).
  Group each pair at the coarsest dyadic scale with box separation
  at least two. Each target box sees a constant number of source
  boxes there. Sorted signed moments of logarithmic degree suffice
  by the Taylor ratio at most $1/2$. Unit distances cost zero
  and coincident sites are counted separately and exactly.

At any depth the lengths sum to $T$. The tables, shifts, carried
bits and queries therefore cost $\widetilde O(T+M)$ gates.
Store all intermediate work, copy selected cells and reverse
the whole recursion once. Form the next epoch's shape by sorted
counts of the recorded deletions. The names, cells and actual
order of deletions are recoverable from the tableau.

## 4. Restoring the raw bits

Prepare uniform code and comparison words. For a good output
tableau the shape before every deletion is known and the
conditional tapes factor over steps. The ideal law is as follows.

1. The first success index is geometric with parameter $m/W_s$,
   independent of the chosen cell. Prepare $T_s$ independent
   bits with this probability, find the first success by a
   scan and remove all later free bits by inverse rotations.
   Earlier bits and the successful bit are determined by the
   index. Retain a special index for no success, charging its
   exponentially small amplitude to the error.
2. Each earlier attempt has the uniform raw state conditioned
   on failure. Use a constant-cutoff positive polar circuit for
   this predicate, whose probability is at least $1/2$, via
   [singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27).
   The successful slot has a uniform code in the specified
   name's interval and a uniform comparison word restricted to
   the accepting interval. Later slots have free bits. The raw
   words identify the first success, so recompute it reversibly
   to erase the index.
3. Run all slot predicates in lockstep. A requested candidate
   uses its initial content and the count of earlier recorded
   successes of its name, obtained by a sorted join on name and
   **deletion step**. Evaluate (4) by decomposing each preceding
   time prefix into dyadic intervals, with the signed moment
   calculation in each interval. Each event and query has
   logarithmically many records. This gives the whole query layer
   in $\widetilde O(M+T)$ gates. Reverse the sorting scratch
   within each layer. At fixed trajectory these are independent
   read-only queries, with separate local amplification flags.
   In particular the polar circuit reflects about a single
   slot's zero input and tests that slot's failure flag. A
   reflection about simultaneous success in every slot would
   have no constant success guarantee.

Use the same deterministic step-based thresholds for preparing
conditional tapes and decoding their first-success indices.
The forward trial recursion can have slightly different rounding.
Couple both to the ideal continuous comparisons by appending free
uniform tails to the comparison words. For $b'=O(L)$ fractional
bits with sufficiently large constant, the thresholds have
absolute error $O(2^{-b'})$. Exact signed counts identify zeros.
Every positive down probability is at least $1/m$ by
[the hook product](square-sampler.md#1-a-walk-and-its-conditional-law).
Hence a positive accepting interval has length at least
$1/w_{s,i}$ on good trajectories. In particular its relative
error is negligible too.

The union of threshold discrepancies on the true forward path
has probability $O(\sum_s T_s 2^{-b'})$, since the current
comparison word is fresh conditional on all earlier attempts
and the current name. A normalized failure vector or conditional
acceptance vector changes in norm by at most a constant times the
square root of the relative symmetric-difference bound. Compare
these vectors before clearing their success indices, or retain
a copy of the computed indices on both sides of the comparison.
The step-based decoder returns the same indices on the finite
conditional support, and disagreements with the ideal indices
on the true forward trajectory have the same union bound.

On the common good records, exact reverse preparation given the
ideal tableau restores the positive joint vector of the original
tapes and the recorded deletions. This follows by conditioning
each draw as above. Timeouts, clipping on the true process and
exceptional tableaux cost at most their square-root probability
on each side. Inverse conditional preparation therefore clears
the forward tapes with error $\operatorname{poly}(n,L)e^{-\Omega(L)}$.
Remaining epoch records uncompute by the tableau.

Use exact integer counts, guard bits for log sums, squared
tolerances for small probabilities and polar leakage, and
inverse-polynomial shares of the target error per physical gate.
All scalar arithmetic and rotation synthesis cost polynomial
work in $L$. The input shape remains an orthogonal control, so
the error bound holds on superpositions and references.

[The reference](../../../experiments/sparse_tableau.py) and
[tests](../../../tests/test_sparse_tableau.py) check the rate tables
against hook dimensions, replay the time recursion, and check
the conditional laws. These are component checks of (1).
