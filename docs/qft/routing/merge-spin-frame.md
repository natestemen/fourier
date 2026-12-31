# Reverse spin coordinates for the two long rows

This gives a local representation of the high steps in
[the separated output](merge-exit.md#4-what-survives-when-the-two-tails-grow-independently).
Write
$$
 r=l+m,\quad a=k-r,\quad A=k+h,\quad b=k-h-l,\quad
 B=(A,b),\qquad t=2h+l,\quad \mu=r/2 .
$$
Here $m\le h$, and $h,r,l$ are small compared with $k$.
The first two runs $X,P$ are symmetric of lengths $a,k$.
The $r$ active positions include $l$ low steps and $m$ high
steps. Low indices remain in their physical permutation.
The reference spin register uses $t$ symmetric qubits.
Each high position has a qubit of its own. Together they
have magnetic weight $\mu$, equivalently exactly $h$ downs.

There are three useful properties.

* The entire high space is the stated weight space. The
  ideal high exchanges are ordinary swaps, and the
  content of a high box is a constant minus a sum of
  swaps on its suffix and the reference register.
* The test $P_1$ symmetrizing $X$ and the first active letter
  is zero for a low first letter. Otherwise it is a single
  up-spin projector conjugated by the rotation in (4).
  This formula includes the dependence on the two large
  rows and on the other high spins.
* In these coordinates the high seed $e$ of
  [the triangular map](merge-exit.md#6-repair-for-unequal-tails-by-a-triangular-map)
  tends to the **positive** all-down string on the $m$
  positions with a symmetric state of $h-m$ downs on the
  reference qubits as $k$ increases at fixed $h,l,m$.

The entire change of coordinates costs $\widetilde O(k)$
including controls. This note concerns the high frame and
the first-letter test. The mixed exchanges must still be
included in a simultaneous transport.

## 1. Reverse the high path

Read the $m$ high steps from the end of $B$, keeping the
low subsequence separate. If a box in row $j$ is removed,
append a box in row $3-j$ to a new path starting at $(t)$.
After removing $u$ boxes from row one and $v$ from row two
the two shapes are
$$
         (A-u,b-v),\qquad (t+v,u).
$$
The gaps between row lengths are equal. All $2^m$ choices
are legal since $h\ge m$ and $k$ is sufficiently large.
Indeed the original shape at the start of the high steps
has first row at least $k$, second row at most $a$, hence
has the required positive $P$ strip after $X$. The new
endpoint has spin at least $(t-m)/2\ge\mu$. Thus every
reverse path occurs at weight $\mu$. Conversely in the
symmetric first-$t$ subspace the total number of downs
on those $t$ qubits is determined by the active string
and lies between $h-m$ and $h$. There is one state per
active string.

The two corresponding contents add to $A-2$. The reversal
of both the order and the contents leaves the signed
adjacent axial distance unchanged. Thus the real Young
matrices, including positive off-diagonal entries, agree.
In spin coordinates write $\Pi_{ij}$ for a swap. For high
slot $i$ the content observable is
$$
 C_i=k+h-2-\sum_{w\ \mathrm{reference}}\Pi_{iw}
                   -\sum_{j>i,\ j\ \mathrm{high}}\Pi_{ij}.      \tag{1}
$$
These are the complementary Jucys–Murphy eigenvalues in
the reversed path. The high-high transpositions act by
ordinary qubit swaps. In mixed operations the low label
and high qubit move with their respective slot types.
A sum over later high positions uses eligibility controlled
on the local slots. The reference sum is invariant under
all permutations of its $t$ positions.

Here are the phase and cost details of the spin transform.
At a reverse step let the spin before the step be $d-1/2$,
and let $z$ be the magnetic weight *after* the step.
The columns for reverse rows one and two, expressed in
rows for the newly appended up and down qubit with the
corresponding earlier weight $z\mp1/2$, are
$$
            \begin{pmatrix}
               \sqrt{p}&-\sqrt{q}\\
               \sqrt{q}& \sqrt{p}
            \end{pmatrix},
       \qquad p=\frac{d+z}{2d},\quad q=\frac{d-z}{2d}.           \tag{2}
$$
These coefficients can be obtained by lowering the
highest-weight vectors. For upper coupling the highest
vector is the previous highest vector times up, and for
lower coupling the component with new qubit down is
positive. Equivalently substitution gives eigenvalues
$(d\pm1/2+1/2)(d\pm1/2-1/2)$ for the spin Casimir of
the combined system. In the two paths adding opposite
rows and ending at the initial spin $j$, (2) gives the
neighbor swap with diagonal $-1/(2j+1),1/(2j+1)$ in the
order $(1,2),(2,1)$, and positive off-diagonal
$\sqrt{1-(2j+1)^{-2}}$. One can check at final weight $j$
since the swap commutes with lowering. On like rows the
swap is $+1$. This verifies the Young convention.

Compute prefix spins by a scan and undo the couplings
backwards from the prescribed final weight using (2).
At each step the prior spin is the prefix control and
the row bit is converted to the emitted spin bit. Update
the residual magnetic weight, consuming the current spin
label before changing that bit. Prepare the positive
normalized Dicke state of the remaining weight on $t$
qubits by the successive hypergeometric binary choices.
The inverse removes that register. Packing and unpacking
the high positions given the mask uses reversible sorting.
All angles use polylogarithmic precision for the total
clean error by telescoping. This proves the claimed cost.

## 2. The first-letter projector

If the first active position is low, the shape immediately
after that position has three rows. Symmetrizing it with
$X$ would permit only two rows together with $P$, so $P_1$
vanishes there. Suppose it is high and denote it by $v$.
Use $\mathbf S$ for the collective spin of the $t$ reference
qubits and all **other** high positions, and write
$$
 d=(\mathbf S^2+1/4)^{1/2},\qquad
 \lambda=(d^2-\mu^2)^{1/2},\qquad
 J=s_v^+ S^- - s_v^- S^+ .
$$
Here $\mathbf S^2$ denotes the sum of the squares of its
three components, and the single-spin raising and lowering
operators have unit transition amplitude. On the weight
space $d\ge \mu+1$ and $J^2=-\lambda^2$. The two-dimensional
block at fixed remaining reverse path has ordered basis
up, down for $v$ as in (2). In that basis
$J=\lambda\left(\begin{smallmatrix}0&1\\-1&0\end{smallmatrix}\right)$.

The original prefix ending immediately after $v$ has shape
$(u,w)$ where $u=k-\mu+d$, $w=k-\mu+1-d$.
The two possibilities before $v$ remove row one or row
two of this shape. In that order the normalized kernel
vector of $P_1$ has entries
$$
   \sqrt{\frac{d+\mu}{2d}\left(1-\frac{d-\mu}{a+1}\right)},\qquad
   \sqrt{\frac{d-\mu}{2d}\left(1+\frac{d+\mu}{a+1}\right)} .   \tag{3}
$$
Indeed the kernel uses $(a,1)$ before appending the positive
$P$ strip, so the old one-box content is $-1$. The two
new contents after moving the strip first are $u-1$ and
$w-2$, both greater than $-1$. Hence both coefficients
are positive by the [one-box exchange](../induction/batched-induction.md#proof-of-the-local-rule).
For the first entry its square telescopes to
$$
 \frac1{u^2}
 \prod_{c\in [a,u-2]\cup[0,w-2]}
            (1+1/(c+1))(1+1/(u-1-c))
      =\frac{w(u-a)}{(a+1)(u-w+1)} .
$$
This is (3) and normalization gives the other entry.
The low path and all later high steps are spectators in
this calculation.

Reverse row order in (3) before applying (2) at $z=\mu$.
The resulting unit vector has positive down component
and up component
$$
  \sqrt{pq}\left(
        \sqrt{1+(d+\mu)/(a+1)}-\sqrt{1-(d-\mu)/(a+1)}
  \right)=\lambda\xi,
$$
where
$$
 \xi=\frac1{(a+1)\left(\sqrt{1+(d+\mu)/(a+1)}
                          +\sqrt{1-(d-\mu)/(a+1)}\right)}.
$$
Consequently with $n_v^\uparrow$ the up projector the exact
test on this branch is
$$
      P_1=W n_v^\uparrow W^\dagger,\qquad
      W=\exp\left(\frac{\arcsin(\lambda\xi)}{\lambda}J\right).
                                                                    \tag{4}
$$
In particular $W$ rotates down *toward* up. The projector
has leading correction
$-(s_v^+S^-+s_v^-S^+)/(2k)$ at fixed $h,r,l$.
No division by a small spectral gap will be needed.

## 3. A local analytic extension

Take an integer public cap $M\ge8(h+r+l+1)$, pad with
unused records, and write $s=M/k$. We can use a fixed
sufficiently small positive upper bound on $s$. The
following is a full-register extension of (4), including
for arbitrary total magnetization or reference symmetry.
Let $S^\alpha$ on such inputs sum the indicated component
over the reference positions and the other eligible high
positions, excluding $v$. Eligibility is a classical
indicator on each slot commuting with its spin. Empty
or excluded slots have zero contribution. Use
$$
 \begin{split}
   G &=1-(r-1)s/M,\qquad Y=G+\mu s/M,\\
   D &=(\mathbf S^2+1/4)/M^2,\qquad Z=D-\mu^2/M^2,\\
   U &=\left[2 G Y\left(1+\sqrt{1-s^2 D/Y^2}\right)\right]^{-1/2},
       \qquad f(x)=\frac{\arcsin\sqrt{x}}{\sqrt{x}},\\
   W &=\exp\left(s U f(s^2 U^2 Z)J/M\right).                  \tag{5}
 \end{split}
$$
Use the real power series at zero for $f$, including the
value one at zero. Squaring the denominator of $\xi$
gives $\xi=sU/M$. This proves agreement with (4) on
the desired space. All functions of $D$ commute with
$J$ by the spin relations. Thus (5) is orthogonal
everywhere for sufficiently small real $s$. Use the
high indicator at $v$ times $W n_v^\uparrow W^\dagger$
as the test, with the low case zero. This extension
also preserves total spin weight and reference symmetry.
For a moving high test one may use the same formula with
any anchor $v$. Transport to the actual $P_i$ additionally
requires the true mixed exchanges.

**List size and cost.** At order $s^n$ the test is an
average over $n$ independent records besides $v$, with
a local block of scale at most $C^n$ for an absolute
constant $C$ (scale one at zero). Repeated names act
on the same slot. To check this use the
[positive coefficient tables](merge-peel-wide.md#10-a-common-local-expansion-for-the-two-derivatives).
Each $S^\alpha/M$ is a one-record average. Thus $J/M$
uses one free name with an absolute constant scale,
and $D,Z$ use two, allowing dummy names for constants.
Every appearance of these three averaged expressions
in (5) is accompanied by at least as many powers of
$s$ as its number of free names. Terms such as $(r-1)/M$
are bounded public scalars. The property is preserved
by multiplication, binomial expansions around nonzero
constants, and powers of zero-constant series. Pad to
exactly $n$ names.

For an explicit majorant replace the scales of $J/M,D,Z$
by $2,1,2$, respectively. The three Pauli components
of $\mathbf S/M$ have scale at most $1/2$ each. Bound
$G-1,Y-1$ in absolute coefficient sum at radius $x$ by
$2x$. Expand $G^{-1/2},Y^{-1/2},Y^{-2}$ by the binomial
series, and the factor
$(1+\sqrt{1-s^2D/Y^2})^{-1/2}$ about the value of its
argument at zero. At a small fixed $x>0$ all the inner
zero-constant series have absolute sums below $1/2$
at each expansion, including $s^2U^2Z$ in $f$. The
exponential and the two products with $n_v^\uparrow$
therefore have bounded absolute sum at this radius.
The bound $C^n$ follows, also with a larger $C$ for
a derivative at order $n-1$ using $n$ free names.

Use positive tables up to order $n$ and sample a term
or split of the order by its table weight at each sum
or product. Each series power consumes at least its
order in the zero-constant argument. Coefficients of
$f$ are $\binom{2j}{j}/(4^j(2j+1))$. The other scalar
series use the binomial and exponential recursions.
Thus preparing these choices, selecting the ordered
spin terms and unpreparing uses polynomial cost in
$n,\log M$ and the working precision. The single-slot
operations are Pauli terms, raising and lowering partial
isometries, projectors and eligibility comparisons.
This requires no Fourier transform on the low labels.

## 4. The exact seed and its orientation at infinite separation

In the high space alone let $e$ be the positive seed
defined by putting the $m$ extras in the second row after
$X$, adding the $P$ strip, and moving $P$ before the extras.
It is symmetric in the extras. It is in the kernel
of (4) for its first extra, hence also of every high-slot
conjugate by ordinary permutations. The intersection of
these kernels within the symmetric sector is a single line.
Indeed in the old order $X,$ extras, $P$, any box added
to the first row by the extras makes the sum of these
projectors positive by the [content estimate](merge-exit.md#the-two-tests-on-a-single-axis).
With all extras in the second row, the remaining positive
strip has a unique line.

There is an exact finite-$k$ expression. Write $z_0$ for
the all-down string on the extras and the positive Dicke
state of $h-m$ downs on the reference register. Write $j$
for total spin of all $t+m$ qubits. Then
$$
         e=\frac{w(j)z_0}{\|w(j)z_0\|},\qquad
         w(j)^2=
          \frac{(k-\mu+j+1)!\,(k-\mu-j)!}{(k+1)!\,(k-r)!}.
                                                                  \tag{6}
$$
Here $w$ is a positive spectral function. The factorial
arguments are integers. Indeed $w(\mu)=1$ and
$$
         \frac{w(d-1)}{w(d)}
         =\sqrt{\frac{a+1+\mu-d}{a+1+\mu+d}} .
$$
Condition on the path before the final reverse addition.
By (2), $z_0$ then has coefficients proportional to
$(\sqrt p,\sqrt q)$ in original removed-row order, with
total spins $d-1,d$ respectively. Multiplication by
$w$ gives exactly the ratio in (3). Since $w$ preserves
permutation symmetry of the extras, this proves (6) up to
the real sign. The weights continue to the real ray
by the displayed finite ratio recurrence.

The sign can be seen on the path whose $m$ final high
steps all lie in row one. The initial extra contents
are at most $m-2$. In moving the positive strip across
the extras, from the last extra to the first, the
new contents are at least $A-m$. Every intermediate
strip is horizontal since $b\le a$ and $b\ge m$, and
the exchange coefficients are all strictly positive.
No additional path is summed for this specified input
and output. The reverse path consists of $m$ additions
to row two. Its overlap with $z_0$ is a product of strictly
positive down coefficients in (2), so both sides of (6)
have this sign. At fixed $h,l,m$ every weight tends to
one as $k$ increases. Hence $e$ approaches $+z_0$.
The zero-length case uses the positive symmetric register
alone. Direct postselection using (6) could cost too much
when $h,m$ grow. The formula is not needed as a circuit.

The [finite reference](../../../experiments/merge_spin_frame.py)
and [tests](../../../tests/test_merge_spin_frame.py) compare
(1)–(6) with the uncompressed Young action of a positive
$P$ strip crossing the first high letter. They test the
high-neighbor signs, the seed and the leading derivative
of the projector, including four interacting high slots.
They do not compile the full many-letter transport.
