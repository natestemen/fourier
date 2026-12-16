# Four nonrectangular margins with a single box on each second factor

15 December 2026. Keep $A=(r^p)$, $L=p+r$, $c=r-p$ and let
$\rho=A+(1)$. For $\eta,\theta\vdash k-1$ with at most $p$ rows,
consider the [crossed transform](../recoupling/square-recoupling.md) with
$$
           (S,\alpha)=(A+\eta,\rho),\qquad
           (R,\beta)=(A+\theta,\rho),\qquad m=2pr+k .
$$
The [arbitrary-mark construction](mark-transport.md) extends to
these **entire blocks**, including all totals and LR copies, with
the same proposed cost
$$
     \widetilde O\big((k+1)^{O(1)}p(L+k)+\exp(O(k\log(k+1)))\big).
$$
This is quasilinear at $p=O(r)$ and $k=o(\log m/\log\log m)$.
The reducible transform again needs only the first term. At $k=2$
these are exactly the four [one-box margins](box-balanced.md).
For $k>2$ the first diagram in each pair can grow arbitrarily within
the size budget. One can also use the unmarked second factor on one
side and give its first factor all $k$ marks. Then only the regular
totals below occur in common. The argument is a circuit derivation,
with component tests and no general QFT exponent implied.

Call the two rectangles $A,B=A$. A distinguished letter $y$ is
attached to $B$. The other letters are attached to $A$. On each
side the source in the invariant-tensor construction now has
$k-1$ external defining factors of colour zero and one of colour one.

## 1. Which letters have to be added?

Put $\delta_i=T_{p+i}$, $\gamma_i=T_i-r$,
$\lambda_i=r-\delta_{p+1-i}$ as before. Require at most $2p$ rows
and $\gamma\ge0$. The two cases below exhaust the allowed totals.

* **Regular.** For $\delta_1\le r$ require $\lambda\subseteq\gamma$.
  The dimension before resolving the $k-1$ marks is
  $f^{\gamma/\lambda}$. Indeed the coefficient of $\rho$ in the
  two separated pieces of $T/(A+\eta)$ is
  $\sum_{\mu:\lambda\nearrow\mu} c^\gamma_{\mu,\eta}$ by the
  determinant twist and one defining letter. Summing against
  $f^\eta$ gives exactly the stated number. Use all top paths,
  with the **first** singleton attached to $B$.
* **Central boundary.** Here $\delta_1=r+1$ and $\delta_2\le r$
  (missing parts are zero). Let $\mu$ be $\lambda$ with its last
  entry changed from $-1$ to zero. Require $\mu\subseteq\gamma$.
  The coefficient is $c^\gamma_{\mu,\eta}$ and the dimension is
  $f^{\gamma/\mu}$. Use the top paths from $\nu_\mu$ to the shape
  just before adding the bottom box in row $p+1$. Attach $y$
  **last**, at shifted content zero.

To prove the second assertion, first separate the upper and lower
parts by dropping their column comparisons. A nonzero coefficient
requires $\delta\subseteq\rho$ and the unique polynomial correction
$\lambda\nearrow\mu$. There is at most one comparison to restore,
in column $r+1$. Let $h$ be the number of nonzero rows of $\mu$.
The upper piece contains only entries at most $h$. For $h>0$, if
the first row of the lower piece contained only such entries, the
lattice word rule would allow at most
$$
        (r+1-\mu_1)+\sum_{i=2}^h(\mu_{i-1}-\mu_i)
                          =r+1-\mu_h
$$
entries. Indeed that row is read right to left, so the preceding
letter count bounding a new letter is still its old count. But
the row has length $r+1$. Its rightmost entry therefore exceeds
$h$, so the comparison holds. For $h=0$ the top piece is empty.
This proves the count. Also $\gamma_p\ge1$ by the partition
condition, so the last bottom addition is legal.

## 2. The regular-sector matrix gap

Use [the same full-alphabet cup](mark-transport.md#3-a-scalar-spectral-law-in-every-multiplicity-space).
The first letter is just the old one-step construction with the
colours exchanged. At step $j\ge2$ the new letter $x$ attaches to
$A$ with $j-2$ older marks. Work at fixed total and restrict the
old factors to at most $p$ rows, with $B+y$ fixed to $\rho$.
Define
$$
 H=p+J_{A,\text{ earlier colour-zero marks}}(x),\quad
 Q=p+J_{B,y}(x),\quad Z=H+Q-LI .
$$
The spectra satisfy
$$
 H^2-LH\succeq-(j-2)H,\qquad Q^2-LQ\preceq(L+1)P ,
$$
where $P$ is the projector for $Q=L+1$. Indeed $Q$ has possible
eigenvalues $0,L-1,L+1$. The top one adds a second box to the
first row of $B$, so $P$ lies in the $+1$ space of $(y\,x)$.
A direct use of $P\preceq I$ would give no gap at $Z=1$.

Let $E$ project onto $Z=1$. On this space $x$ adds the first
box past $r$ in row $p$. To analyze $(y\,x)$ put $y$ immediately
before $x$ by recoupling the older letters, keeping $x$ last.
The intermediate shape $U$ before $x$ has $U_p=r$ and
$U_{p+1}\le r$. Before $y$ the remaining factors contain both
rectangles. A previous shifted content zero would remove the
last base box of row $p$, violating containment of $A$. Lower
rows have shifted contents at most $-1$, and the previous content
cannot equal that of $x$. Thus on each allowed path the diagonal
of the Young swap is $1/(1-d')\le1/2$ for previous shifted
content $d'$. The off-diagonal changes the last content and
vanishes under $E$. In particular
$$
        E P E\preceq \tfrac34 E .
$$
Extend $Z_+^{-1}$ by zero outside the positive summands. Then
$Z_+^{-1}\preceq (I+E)/2$, so
$\|PZ_+^{-1}P\|\le7/8$. Equivalently $P_{++}\preceq(7/8)Z_+$.

The exact identity is now
$$
 ZH+HZ=Z^2+LZ+H^2-LH-(Q^2-LQ).
$$
After compression, use $Z_+\succeq I$ and the preceding bound
to obtain
$$
 \{Z_+,H_{++}\}+(j-2)H_{++}
       \succeq \tfrac18 Z_+(Z_++LI).
$$
Positive Lyapunov inversion as in the [one-factor proof](mark-transport.md#2-a-matrix-lower-bound-at-each-new-letter)
gives
$$
  \boxed{\displaystyle
   \frac{1}{8j}I\preceq
    (L+Z_+)^{-1/2} H_{++}(L+Z_+)^{-1/2}\preceq I .}
$$
The upper estimate follows from $Q\succeq0$. The source sum
over the last top boxes has the correct dimension by §1, also
at every nonempty prefix. The changed gap costs only a constant
factor in the local polar.

## 3. The central boundary and a clean implementation

When $\delta_1=r+1$, first grow the $k-1$ marks on $A$ by the
original algorithm. Just before adding $y$, the total must be
$U=T-\square_c$ since $B$ is still rectangular and the only
removal restoring $\delta_1\le r$ is that bottom box. In the
other coupling, $B+y$ could a priori have a new row. That shape
has width $r$, so cannot contain $\delta$ even after separating
the skew diagram as in §1. Only the first-row addition survives.
Thus $p+J_B(y)$ has value $L$ on the entire old space at this
total. Its denominator in the full cup is $2p+c=L$. The local
map has **unit singular values** without a projection loss.

Use the same order on the two sides. In the central case the
physical canonical path is the canonical all-top prefix followed
by $c$. In the regular case the whole path is canonicalized as
before. Keep the order choice derived from this word, then remove
it before erasing the word. The temporary analysis peel for
cleanup uses a **fixed** colour order, for example undo $y$ first
on both sectors. Its singular-value proof permits every order.
A read-out history contains shifted zero exactly in the central
case, once. Omit it, reverse and reflect the negative subsequence,
then append the positive subsequence and canonicalize. In the
central case this recovers the top word of $\gamma/\mu$, since
the other lower additions stop at the truncated lower boundary.
Restore the terminal $c$ exactly when zero occurred. Subtract this
recovered record and undo the analysis. Thus there is no residual
flag distinguishing the cases.

For fixed types use the same auxiliary Specht model with the
following changes. In the regular case the first letter uses
$p+J_B=2p+u-H_1$ rather than $H_1$. Subsequent steps use the
usual $H_j$ less the transposition $(1\,j)$, because the first
letter belongs to $B$. At the central last step use
$2p+u-H_k$. Include all physical paths for this calculation,
with a possible shifted zero inserted in any legal position.
Check legality using just the changed row intervals and row $p$
at the central boundary. The number of paths stays at most
$\exp(O(k\log(k+1)))$. The first-letter flip signs are still
the rectangular signs, since the first addition can never be
at zero. Resolve the $S_{k-1}$ action **only** on the positions
of the colour-zero marks in the computed frame. If the ordering
of stored external factors changes, use the literal permutation
between the two distinct colours, keeping the relative order of
colour-zero factors. There is no phase on that flip.

The [numerical reference](../../../experiments/mark_companion.py) and
[tests](../../../tests/test_mark_companion.py) compare the full legal
projector with a direct permutation in the skew module, test
the singular-value bounds and ordered cleanup on both sectors,
and compare individual tableau-projector ranks with independent
LR subductions. The companion restriction enters in the estimate
$EPE\preceq3E/4$ and the single forced zero. More marks on the
second factor require further analysis.
