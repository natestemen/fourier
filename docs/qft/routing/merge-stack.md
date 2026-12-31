# Beyond the strip: a Burge growth diagram and a failed induction

Keep the [third-margin conventions](merge-strip.md), now with
$A+\nu$ on the right, $|\nu|=f$ and at most $p$ parts.
We have a reversible candidate on compact paths. Its agreement
with the physical crossed RSK permutation is **conjectural**
for general $\nu$. The horizontal case has a
[proof of both output indices](merge-strip-edge.md).

## 1. Two small failures

Even when $b/c$ happens to be horizontal, collapsing $\nu$
to one row loses information. Take $p=2,r=1$, $a=d=c=(1)$,
$b=(2,1)$, $\theta=(2)$ and $\eta=\varnothing$. For $\nu=(2)$
the upper parts above width $r$ are $(3,0)$. For $\nu=(1,1)$
they are $(2,1)$. The same corner quadruple gives both results.

On 15 letters even fixing the entire margin shape leaves a
choice that affects $T$. Take
$$
 p=3,\quad r=2,\quad a=d=(2,1),\quad b=(3,2,1),\quad c=(2,1),
 \quad \theta=(3),\quad\eta=\varnothing,\quad\nu=(2,1).
$$
Hold the top companion $B=((1,2,3))$ fixed. The two right copies
in the convention below give these ordinary RSK results.

| Right companion | Total | Output top companion |
|---|---|---|
| $(1,2),(3)$ | $(6,3,3,2,1)$ | $(1,1,3)$ |
| $(1,3),(2)$ | $(6,4,2,2,1)$ | $(1,1,2)$ |

## 2. A symmetric candidate

Write $d'=D(b)$. The top and left companions are still $B,L$.
For the right coupling $b,d\to A+\nu$, first reverse positions
and values together to exchange the children. This is the
[RSK reversal](merge-marked.md#2-three-facts-about-changing-a-fork)
on a two-block representative. For the reversed coupling $d,b$
use the usual companion $C$ of shape $\nu$ for an LR filling of
$d/d'$. Translating by a determinant handles negative parts.
The tests implement this convention by rotating a permutation
and identifying its ordinary LR copy.

Pass the rows of $C$ through $B$ one after another. Each row
is a horizontal step of the inner shape from $d'$ toward $d$.
Apply [the strip calculation](merge-strip.md#1-shared-capacity-and-the-first-failed-shortcut)
using the current outer shape and current top companion.
Keep the updated top companion for the next step. The outer
steps from $a$ to $\gamma$ give the rows of a new companion $C'$.
The prediction is

* $T=(r+\gamma,D(d))$ with updated top copy $B'$.
* In the right carrier consisting of the rectangle followed by
  row-reading $\nu$, the other output copy has the unmarked
  prefix $(a,L)$ followed by the rows of $C'$ from top to bottom,
  each read right to left.

**Symmetry of the candidate.** A local square with common
predecessor $\lambda$ and horizontal successors $\mu,\xi$
outputs $\rho$. Start $z_{p+1}=0$. In decreasing row order set
$$
 w_i=\mu_i+\xi_i-\lambda_i+z_{i+1},\qquad
 \rho_i=\min(w_i,\lambda_{i-1}),\qquad z_i=w_i-\rho_i,
 \qquad \lambda_0=+\infty .
$$
This is exactly the transfer in the strip calculation, since
the incoming distribution is $\xi-\lambda$. It is symmetric
in the two successors. It also identifies the construction as
the zero-entry Burge rule. In the transposed version of
[Krattenthaler's rules F40–F42, §4.4](https://arxiv.org/pdf/math/0510676#page=22),
group the columns of $\lambda$ of height $i-1$. Each successor
marks a prefix of that group. Double marks add to the carry,
and unused columns absorb as much as possible. There are
$\min(\mu_i,\xi_i)-\lambda_i$ double marks and
$\lambda_{i-1}-\max(\mu_i,\xi_i)$ unused columns. This gives
the displayed rule, including the unbounded final group.

Transposing the whole grid exchanges the two boundary problems.
Both output chains are therefore valid LR companions by the
single-strip argument applied in the two orientations. For
inversion, the last row of $C'$ recovers the previous outer
shape. The strip inverse recovers the previous inner shape
and top companion. Repeat in reverse order.

For the **candidate** and inverse, using either orientation
with public height bounds gives
$$
 \widetilde O\left(p+k+\min\{
        \ell(\nu)(p+k),\ \ell(\theta)(p+f)\}\right).
$$
This is quasilinear for polylogarithmic height on either side.
The bound does not resolve the cost of two tall boundaries.

## 3. The first failed proof step

For a single added row the actual diagram coincides with the
unmarked $\gamma,d,B'$ array throughout the positive upper
triangle. For a taller addition, even after the last added row
has entered the alphabet this equality can fail.

Take $p=3,r=2$, $\theta=(3,1)$, $\eta=(2)$, $\nu=(1,1)$
and the zero-based permutation
$$
 (0,1,11,14,15,8,12,13,6,9,\ 7,10,4,5,2,3).
$$
The position cut is after ten letters and the value cut after
eight. The second position groups have lengths $(2,2,2)$ and
the second value groups $(3,3,2)$, using highest carriers.
The relevant data are $a=(3)$, $d=(1)$, $d'=(1,-1,-1)$,
$B=B'=((1,1,2),(3))$ and $\gamma=(3,1,1)$.
The actual and unmarked shapes satisfy

| Vertex | Actual | Unmarked upper formula |
|---|---|---|
| $(2,2)$ | $(5,3,2,2)$ | $(5,3,3,1)$ |
| $(2,3)$ | $(5,3,3,2,1)$ | $(5,3,3,2,1)$ |
| $(3,3)$ | $(5,3,3,2,2,1)$ | $(5,3,3,2,2,1)$ |

At $(2,3)$ the north neighbor $(5,3,3,1)$ coincides with
the predicted west neighbor. In the actual west neighbor
one unit moved from row three to four. The maximum gains a
unit at four and the minimum loses a unit at three, so the
growth carry cancels the discrepancy exactly. A useful next
target is a proof that all such discrepancies cancel by the
final edge, with control of the two output labels.

The [independent calculation and candidate](../../../experiments/merge_strip_stack.py)
and [checks](../../../tests/test_merge_strip_stack.py) compare
2,849 arrows in seven size choices. The two orientations,
inverse and both outgoing copy predictions agree in every case.
The failure above rules out the stronger intermediate equality.
