# One extremal orbit, from a sign column to a large rectangle

Consider the [replacement cell](merge-telescope.md) with identical
cuts on positions and values. Use $M$ ordinary letters first, $k$ marks
last, and choose conjugate copy gauges on the two axes (in particular,
identity is allowed). We analyze the input orbit in which the $k$
marks are all matched to marks. Here the classical arrow always chooses
the maximal total. In this note $M$ denotes an integer size.

* For the alternating representation on the $M$ ordinary letters,
  **the physical cell on this entire input orbit sector costs
  $\widetilde O(M+k)$ gates for every $M\ge k$**, with arbitrary
  superpositions of the marked permutations. This includes balanced
  cuts $M=k$. The circuit in §§3–4 uses no ordinary Fourier labels.
  A dyadic estimate obtained with averages of permutations lets us
  normalize the output even at the critical aspect ratio.
* This extends to **every fixed rectangle width** in §5, including
  all ordinary carrier indices. For a spectator $(m^p)$, $p\ge k$,
  the cost is $\widetilde O_m(pm+k)$ for fixed $m$. This relies
  on the promised fat-hook QFT and paired tableau constructions.
* For **unbounded width** and $p\ge16km$, a direct rewiring in §6
  achieves $\widetilde O(pm+k)$ with no Fourier calls. It uses only
  swaps, uniform choices and a short inverse series.
* A larger spectator behaves differently. Let $R=(m^p)$ and $M=pm$.
  At $p=k$ and $m=4k^2$, the block into the opposite orbit with **no**
  marked matches is the full $S_k$ QFT times a positive diagonal with
  least entry bounded below by a constant. This uses explicit orbit
  coordinates for the receiver. An implicit rectangle circuit costing
  $\widetilde O(k)$ for just this block would suffice for the unrestricted
  QFT. The physical register at this choice of parameters has cubic
  length. A cost linear in that length would not give this conclusion.

For the sign spectator a [different construction](merge-flow.md)
and its [local refinement](merge-local-flow.md) cover all marked
hit counts at quasilinear physical cost for $p\ge k^{5/3}$.

The extremal orbit results have a common subset formula. It identifies the small
Fourier transform that appears when the easiest physical procedure
for a single column is extended to wider spectators.

## 1. A rectangular input and its opposite orbit

Write $d_x$ for the number of standard tableaux, $\Delta_x=d_x/|x|!$,
$D_x=\dim Q_x(\mathbb C^p)$ and $c$ for column minus row. Put
$R=(m^p)$, $p\ge k$ and $m\ge1$. On the ordinary letters use the
normalized matrix coefficient $b^R_{i,j}$ with any fixed ordinary
indices. All formulas hold upon adjoining arbitrary superpositions
of $i,j$. On the marks use an unknown permutation vector $\psi$.
Let $I$ be the physical direct-sum placement of the two permutations.

The replacement gate $A$ gives the following exact map on Fourier
vectors of the marks:
$$
       A I b^\lambda_{X,Y}
          = b^{R+\lambda}_{iX,jY}.                               \tag{1}
$$
We suppress $b^R_{i,j}$ in $I$. The appended boxes on the right
are shifted by $m$ columns. Indeed concatenating permutations with
all second values larger appends the successive row lengths in RSK.
The ordered joins $R,\lambda\to R+\lambda$ have multiplicity one.
The two copy phases cancel for conjugate gauges. The signed-arrow
factor is positive by additivity of the row statistic $N$, and the
unsigned arrow has the same effect. In the ordinary restriction the
suffix is straight $\lambda$ shifted by $m$, so consecutive axial
distances give the literal tableau embedding. Its common real sign
occurs twice. Empty joins use identity. These facts give (1) in
the two ordinary physical frames.

**Orbit coordinates.** Fix $h$ marked sources and $h$ marked targets
that are unmatched to each other, called holes. The remaining
$r=k-h$ matched edges carry a permutation $y$ in increasing order.
Start with the first $h$ marks as holes on both sides. Use the
representative $w$ exchanging each such mark numbered $a$ with
ordinary slot $M+1-a$, leaving the other ordinary slots fixed
and implementing $y$ on the remaining marks. For other hole sets
compose on the left and right by their stable shuffles.
The orbit under the ordinary groups has size
$\mathcal O=(M!)^2/(M-h)!$ since its stabilizer is the diagonal
$S_{M-h}$.

For $\mu\vdash h$ fitting in $R$, put
$\nu=(m-\mu_p,\ldots,m-\mu_1)$. Let $C_U:[\nu]\to[R]$
append the reversed row path of the tableau $U$ of shape $\mu$,
with each row $a$ changed to $p+1-a$. This is an ordinary isometry.
Under the **reverse order** on the last $h$ slots of $R$, the
suffix action is exactly the Young action on $U$ by preservation
of the adjacent content gaps. The normalized orbit vector at
$g=lwr^{-1}$ with $l,r\in S_M$ has value
$$
  \frac{d_R}{\sqrt{\mathcal O\,d_\nu}}
   \left(\rho_R(l) C_U C_V^\dagger \rho_R(r)^\dagger\right)_{i,j},
                                                                  \tag{2}
$$
and zero off this orbit. Here $r$ in $lwr^{-1}$ denotes a group
element only. The stabilizer makes this well defined.
Double Schur orthogonality proves orthonormality. Completeness in the
specified ordinary sector follows by restricting $[R]$ to $S_{M-h}$
and taking the commutant. We output the two tableaux as $(V,U)$.
The placement of the two indices is important because the
representative swaps the holes and the last ordinary slots.

**No-match block.** Take $h=k$ and $m\ge k$. Express the projection
of $A I$ in (2), keeping the ordinary indices unchanged. It is
$$
 \boxed{\displaystyle
   B=\bigoplus_{\lambda\vdash k}\sqrt{w_\lambda}\,I_\lambda
          \ \cdot F_k,\qquad
   w_\lambda=\prod_{x\in\lambda}
                  \frac{m-c(x)}{m+p+c(x)}.}                      \tag{3}
$$
Here $I_\lambda$ is identity on both tableau coordinates.

To see this, pair (1) with (2). Double Schur orthogonality gives
the scalar $\sqrt{\Delta_{R+\lambda}\Delta_\nu}/\Delta_R$
times the exchange entry on the shortened skew path $[R+\lambda\,/\,\nu]$,
with row $(U,X)$ and column $(V,Y)$ through intermediate $R$.
The exchange reverses the $2k$ slots. The compressed matrix is
$$
            {\bf1}_{\mu=\lambda}\,
               \delta_{U,Y}\delta_{V,X}/D_\lambda.              \tag{4}
$$
Indeed it interchanges the two $S_k$ actions, so only equal
types occur and the entry is a scalar times flip. For its scalar
use Schur–Weyl on the path from $\nu$ through $R$. In $p$
dimensions the first coupling is the normalized determinant cup
between $Q_\nu=\det^m\otimes Q_\lambda^*$ and $Q_\lambda$,
and the second is the tautological identification
$\det^m\otimes Q_\lambda=Q_{R+\lambda}$. Swapping the two
$Q_\lambda$ legs and contracting the cup again gives
$I/D_\lambda$. The reversed ordering in the first packet is
used on both sides, so there is no longest-permutation matrix
on the external tableau or a residual sign.

Use the dimension identities
$$
 \frac{\Delta_{R+\lambda}}{\Delta_R}
    =D_\lambda\prod_{x\in\lambda}(m+p+c(x))^{-1},\quad
 \frac{\Delta_{\nu}}{\Delta_R}
    =D_\mu\prod_{x\in\mu}(m-c(x)),\quad
 D_\mu=\Delta_\mu\prod_{x\in\mu}(p+c(x)).
$$
They follow from the hook-content formula, with the removed
contents reflected in the rectangle in the middle identity.
This proves (3). For $p=k,m=4k^2$ the squared least singular
value is at least $(1-3/(4k))^k\ge1/4$.
A constant-cutoff [polar transformation](https://arxiv.org/abs/1806.01838)
therefore gives $F_k$ if (3) and its adjoint are available as
a constant-normalization block on short registers.
The receiver (2) and the implicit size cost are part of this
hypothesis. Equation (3) does not turn a long physical input into
those registers for free.

## 2. All output orbits at once

The exact operator in (1) has a useful second description in
the coordinates (2). Let $B_h$ choose a uniform $h$-subset of
the marked sources, record its image set, retain the complement
permutation $y$ and Fourier transform the selected permutation on
$h$ letters. Keep both masks. The selected tableau order is $(V,U)$
as above. Define a positive central input multiplier on Fourier
type $\lambda$ and a nonnegative receiver weight by
$$
 f_\lambda=\prod_{x\in\lambda}\frac{p+c(x)}{m+p+c(x)},\qquad
 g_\mu=\prod_{x\in\mu}\frac{m-c(x)}{p+c(x)} .
$$
Use weight zero outside the rectangle. Then
$$
       A I=\left(\bigoplus_{h=0}^k
            \sqrt{\binom kh}\,g^{1/2} B_h\right) f^{1/2},       \tag{5}
$$
where the direct sum means stacking the output rows on the
same input. To verify it take the first $h$ slots as holes.
In (1) keep the remaining $k-h$ slots as skew paths after
$R+\mu$. The calculation of (4) on the first $h$ slots
forces the prefix of both mark tableaux to have shape $\mu$.
The rest contributes the skew Young matrix of $y$ on
$[\lambda/\mu]$. Its coefficient is
$\sqrt{\Delta_{R+\lambda}\Delta_\nu}/(\Delta_R D_\mu)$.
In $B_h$ the same matrix has coefficient
$\sqrt{\Delta_\lambda/(\binom kh\Delta_\mu)}$ by orthogonality
on the selected permutation. Their positive ratio gives (5).
The remaining mask pairs follow by translations on the marks.

As $m$ increases with $p,k$ fixed, (3) tends to the entire
transform. At the opposite end $m=1$ the only allowed $\mu$
is a column. The active part of $F_h$ is only the signed uniform
sum, permitting a direct physical construction.

## 3. A balanced physical circuit with one sign spectator

Set $m=1$, so $M=p\ge k$ and $R=(1^p)$. On the ordinary
permutation take the signed uniform unit vector. Multiply the
input and output by the sign of the entire permutation.
This turns the ordinary spectator into the uniform unit vector,
twists $\lambda$ into $\alpha=\lambda^\top$ and changes the
total to $(p,\alpha)$. In orbit coordinates the target becomes
the normalized harmonic extension
$$
 (E\psi)(y)=\frac{(-1)^h}{\sqrt{(p)_h}}\sum_{v\supseteq y}\psi(v),
 \qquad W=E(E^\dagger E)^{-1/2},                                \tag{6}
$$
where $(p)_h=p(p-1)\cdots(p-h+1)$ and the partial matching $y$
has $k-h$ edges. One can see the orientation without choosing
a sign-twist tableau convention. The image in (1) after twisting
is exactly the spectral top sector $\alpha\mapsto(p,\alpha)$.
The block returning to the complete orbit is positive, by the
$h=0$ term of (5). These properties characterize (6) by
[the harmonic kernel result](frame-algebraic.md#1-the-highest-rank-is-a-joint-kernel).
That argument holds at $p=k$, including $\alpha_1=p$.

Write $E_H$ for the restriction to $h\le H$ with zero on other
rows, and $P_S$ for averaging right multiplication over the
subgroup supported on $S\subseteq[k]$. Define
$$
 a_h=\frac{(k)_h}{(p)_h},\qquad Z_h=a_h\,\mathbb E_{|S|=h}P_S.
$$
The $Z_h$ are positive central contractions. Pairing completions
in (6) gives
$$
 E_H^\dagger E_H=\sum_{h=0}^H Z_h .
$$
Write $z_h=z_h(\alpha)$ for their scalars and $C=\sum_{h=0}^k z_h$.
When $p=k$ and $\alpha=(k)$ every $z_h=1$. A uniform block
over all $h$ normalized at this shape would have singular value
of order $k^{-1/2}$ on the column. This is the failure of the
uniform normalization at the balanced point.

### A scale test using no shapes

Set $s=p/(p+1-\alpha_1)$, which lies in $[1,k]$. We only use
this number in the proof. Uniformly in the shape,
$$
 \begin{split}
  s\le C&=\prod_{i\ge1}\frac{p+i}{p+i-\alpha_i}\le e^2s,\\
  1-h/s&\le z_h\le \min(1,e^2s/(h+1)),\\
  \sum_{h\ge H}z_h&\le 200s\exp(-H/(4s)).
 \end{split}                                                     \tag{7}
$$
For the first line use the reciprocal hook ratio
$\Delta_{(p)}\Delta_\alpha/\Delta_{(p,\alpha)}$ of
[the complete orbit](frame-algebraic.md#1-the-highest-rank-is-a-joint-kernel).
The factor at $i=1$ is $(1+1/p)s$. For $i\ge2$ the log of the
product is at most $2(k-\alpha_1)/p$ since $\alpha_i\le p/2$.

The normalized trace of $P_S$ on $\alpha$ is the chance that
the first $h$ entries of a uniform tableau lie in the first row.
Indeed the symmetric part for the first $h$ slots requires
prefix shape $(h)$. Thus $z_h$ is decreasing and its upper
bound follows by summation. For the lower bound, fix the order
of the lower tableau and shuffle it with the top row. Among
uniform shuffles, requiring a valid diagram path only favors
earlier top entries. More explicitly, conditioning the first
$h$ steps to be top entries can be coupled by moving uniform
top entries forward to fill any missing positions, exchanging
with uniform top slots after $h$. This gives the uniform
conditional law by symmetry of the remaining positions. Every
valid string stays valid. Thus for $h\le\alpha_1$ the chance
after conditioning on validity is at least
$(\alpha_1)_h/(k)_h$. Multiplying by $a_h$ gives at least
$1-h(p-\alpha_1)/p$ by a union bound on draws without replacement.
For $h>\alpha_1$ the stated lower bound is automatic.

For the tail use the first equality of (7) as a rational identity
in $p$, since it holds at every integer $p\ge k$. Terms $h>\alpha_1$
are identically zero. Evaluate at
$p'=p-(p+1-\alpha_1)/4$, where $p'>\alpha_1-1$.
Every retained term is positive and
$z_h(p)\le e^{-h/(4s)}z_h(p')$ by comparing the falling products.
The first factor of $C(p')$ is at most $8s/3$ and the rest
have total log at most $4(k-\alpha_1)/p$, since
$p'\ge3p/4$. This proves (7).

### Coherently estimating the scale

For $h=1,2,4,\ldots\le k$, use a controlled
$\exp(i\pi Z_h)$ and a Hadamard test with success probability
$\sin^2(\pi z_h/2)$. The uniform subset and uniform permutation
on it give a unit-scale block of $Z_h$ by preparation, controlled
action and inverse preparation, with a scalar amplitude $a_h$.
Each uses $\widetilde O(k)$ gates by sorted routing. The scalar
can be computed by a sum of at most $k$ logarithms. Constant-time
evolution uses logarithmically many such blocks up to log factors
by [Hamiltonian simulation](https://arxiv.org/abs/1806.01838).
Only this scalar evolution, and no branch of the block encoding,
is retained by the test.

Take a coherent majority on $O(\log((k+1)/\delta))$ fresh
qubits per $h$, retaining all the qubits. Write $D$ for the
largest passing $h$, or one if none passes. By (7) every
$h\le s/4$ has $z_h\ge3/4$ and every $h\ge32s$ has $z_h\le1/4$.
Thus except for squared norm at most $\delta^2$,
$$
                      s/8\le D\le32s .
$$
On a fixed shape the ideal tests only prepare a shape-dependent
state of the test registers, independently of all carrier indices.

## 4. Use the scale and erase it on the other side

For a given $D$ take
$H=\min(k,\lceil 32D\log(200/\delta^2)\rceil)$.
For a passing scale the tail beyond $H$ is at most $\delta^2 C$
by (7). A unitary with zero block $E_H/\sqrt{H+1}$ uses these steps.

1. Choose $h=0,\ldots,H$ uniformly in superposition. Choose a
   uniform subset of $h$ sources, and delete these edges from $v$.
   Keep the removed permutation in sorted source and target
   coordinates. The partial matching recovers the missing sets,
   the size and all routing data.
2. Project the removed permutation onto its uniform unit vector
   by inverse preparation. Flag the amplitude
   $(-1)^h\sqrt{a_h}$. For each deletion the resulting amplitude
   apart from $1/\sqrt{H+1}$ is
   $(-1)^h\sqrt{a_h/(\binom kh h!)}=(-1)^h/\sqrt{(p)_h}$.

All tests and routing use $\widetilde O(k)$ gates. On good scales
the singular value is
$\sqrt{\sum_{h\le H}z_h/(H+1)}=\Omega(1/\sqrt{\log(200/\delta^2)})$.
Take the isometric polar on this band by
[singular vector transformation](https://arxiv.org/abs/1806.01838),
using a public cutoff below the displayed bound. On the ideal
good input its action differs from $W$ by at most
$\sqrt{2}\delta$ from truncation, since the normalized full and
truncated columns have positive overlap at least $\sqrt{1-\delta^2}$.
The same bound holds in operator norm on good sectors by
centrality of the two Gram matrices. On the other branches use
the trivial norm error two, weighted by their amplitude. Thus
the output is close to $W$ tensored with the entire old test state.

Now undo the test circuit **on partial matchings**. Right actions
on the $k$ marked sources just relabel sources, including unmatched
ones. Equation (6) intertwines these actions exactly and the same
central evolutions can be implemented here by permuting the labels.
The inverse clears the test state, even in superposition over
shapes and even where a test is near its threshold. A measured
estimate discarded at the input would not justify this step.

The physical orbit conversion prepares uniform permutations on
the two ordinary groups, attaches holes to the corresponding
marked slots, and clears the common permutation on the remaining
$p-h$ ordinary slots. This is the
[partial matching encoding](frame-algebraic.md) and costs
$\widetilde O(p+k)$ gates by reversible sorting. Restore the two
sign twists in (6) by permutation parity. Choose $\delta$ a
sufficiently small constant times the target error, use squared
tolerances for block-to-clean polar error and share the error
among the implemented unitaries. This proves the claimed cost
for the physical isometry and its inverse on the image. In
compressed matching coordinates (6) itself costs only
$\widetilde O(k)$, with logarithmic dependence on $p$.

## 5. Repair for more than one column

Keep $m$ fixed and $p\ge k$. The sector now allows **every**
ordinary carrier pair $i,j$ of the rectangle.
An attempt using only the signed subset test fails. Already at
$m=2,h=2$ the row $\mu=(2)$ has strictly positive weight, and
there is no room for it in the sign projection. We keep all the
receiver shapes of width at most $m$.

Let $Q$ denote the stacked operator in parentheses in (5).
By symmetry the Gram matrix on any collection of its $h$ levels
is scalar on each input type $\lambda$. More explicitly put
$$
 z_h^{(m)}(p)=\binom kh\sum_{\mu\vdash h}
       \frac{d_\mu d_{\lambda/\mu}}{d_\lambda}\,g_\mu,\qquad
 C^{(m)}(p)=\sum_h z_h^{(m)}(p)=1/f_\lambda.
$$
Here $d_{\lambda/\mu}$ counts skew standard tableaux, zero
unless $\mu\subseteq\lambda$. For a fixed source set the
Fourier shape of the selected permutation is the type under
permutations of that subset, with the other edges fixed.
Averaging over source sets is central. Taking normalized trace
on $\lambda$ gives the stated prefix probabilities. The last
identity follows from the isometry (5).

Set $\alpha=\lambda^\top$, $a=p+1-\alpha_1$ and $s=p/a$.
Use the scale estimate from §3 on $\alpha$ by replacing the
uniform subgroup average by its signed version on $\lambda$.
All their central eigenvalues agree under the twist. The full
normalization satisfies
$$
 C^{(m)}(p)=
 \prod_{j=0}^{m-1}\prod_{i\ge1}
        \frac{p+j+i}{p+j+i-\alpha_i}
 \ \ge\ \frac{s^m}{m!}.                                         \tag{8}
$$
The identity telescopes over contents. For the inequality keep
only the first row factors and use $a+j\le a(j+1)$.

Just as before use $p'=p-a/4$. The identities are rational
in $p$, since (5) holds on all larger integer heights. The
weights stay nonnegative because only $\mu\subseteq\lambda$
occur. For each nonzero term the denominator change in $g_\mu$
gives
$$
 z_h^{(m)}(p)\le\exp\left(-\frac{ha}{4(p+m)}\right) z_h^{(m)}(p').
$$
Indeed $p+c(x)\le p+m$ for every allowed box. At $p'$ each
factor indexed by $j$ in (8) is at most $200s$, by monotonicity
in $j$ and the estimate of §3. Thus
$$
 \frac{\sum_{h>H} z_h^{(m)}(p)}{C^{(m)}(p)}
 \le 200^m m!\exp\left(-\frac{H}{4(1+m)s}\right).
$$
For good scales choose $H=\min(k,\lceil 32(1+m)D
\log(200^m m!/\delta^2)\rceil)$. The norm loss after taking
the polar on those levels is at most $\sqrt 2\delta$.

For any $\mu$ one has
$$
       \binom kh\, g_\mu
          \le \frac{(k)_h}{(p)_h}\binom{m+h-1}h
          \le \binom{m+H-1}H \qquad(h\le H).
$$
The largest allowed product at fixed $h$ is at the single
column, since the $j$th box added has content at least $1-j$
and the ratio decreases with content. In a uniform superposition
over $h=0,\ldots,H$ implement $B_h$ with a success flag for
width at most $m$. The required block on an arbitrary selected
permutation is the adjoint of the
[fat-hook inverse QFT](../growth/hook-recursion.md) from valid
labels of width at most $m$. Specifically, test the clean work
and the full valid input label code of the inverse circuit
after applying its adjoint. The resulting block is accurate
in operator norm because taking adjoints preserves that norm
bound. No behavior of the circuit on an invalid inverse
label is used. Insert the weight by a controlled amplitude,
setting it to zero off the allowed shapes. The product can be
evaluated by sums of logarithms of positive integers.

The resulting normalization squared is
$(H+1)\binom{m+H-1}H=O_m((H+1)^m)$. Relative to (8)
this costs at most $O_m(\log^{m/2}(2/\delta))$ in singular
value amplification on every good scale. The target polar
of $Q$ is exactly (5). Dyadic length bins for the selected
permutation avoid any indexed-memory assumption. As in §4,
use a public cutoff and bound the bad scale error by twice
its amplitude.

**Return to physical coordinates.** On input use the promised
ordinary inverse circuit in reverse to obtain $i,j$ from the
first permutation. On output in (2) prepare a
[uniform real tableau pair](../growth/sparse-tableau.md) on
$\nu$ and append the two reversed complements of $U,V$.
The resulting pairs of tableaux give two ordinary Fourier
labels of shape $R$, with the other indices $i,j$.
The input labels are recoverable by cutting the constructed
paths at $M-h$, so no extra copies of the tableau labels
are retained. Apply the width-$m$ inverse transforms on the
two sides. This gives the coefficient
$$
 \frac{d_R}{M!\sqrt{d_\nu}}\,
   \left(\rho_R(l) C_U C_V^\dagger
                  \rho_R(r)^\dagger\right)_{i,j}
$$
on $(l,r)$. Compose the representative to obtain $lwr^{-1}$.
For a fixed output permutation, the only redundancy is the
common ordering of the $M-h$ surviving ordinary edges. In
particular sorting their source set gives a canonical order,
and the old order recovers $l,r$ from that permutation.
The amplitude is independent of this ordering by the stabilizer.
Erase the uniform permutation by inverse preparation. This
multiplies the coefficient by $\sqrt{(M-h)!}$, exactly (2).
All masks and surviving marked edges are recovered from the
physical output. Undo the scale tests there by relabeling
the marked sources.

Consequently the cost is $\widetilde O_m(pm+k)$ at each
fixed $m$. The power of the logarithm and the constants depend
on $m$. Growing $m$ is an open problem for this normalization.

## 6. A physical formula without Fourier calls

There is another way to absorb the Fourier transforms in (5).
Fix $h$ and a set of $h$ marked sources. On their internal
permutation apply
$$
         G_{p,h}=\prod_{j=1}^h(p+J_j)^{-1},
$$
where $J_j$ is the right sum of swaps of $j$ with earlier selected
slots. Next choose an **ordered** list of $h$ distinct ordinary
sources. Exchange the targets of each selected marked source
with its corresponding ordinary one. Sum with coefficient one
over the selected source sets and the ordered lists, forgetting
the choices. Denote this unnormalized physical operator by $L_h$.
The choice of ordinary list may be made after $G_{p,h}$.

Then on the rectangular sector the physical operator
$L=\sum_{h=0}^k L_h$ has polar exactly $AI$.
More precisely its orbit coordinates are $Q$ of §5. To check
this, fix the orbit representative and write the previously
selected marked permutation as $z$. For each $z$, the two sets
of holes in the output fix the selected source and target sets.
The original routing on ordinary slots is recovered uniquely,
by replacing the crossed pairs by the old connections. If the
output is $lwr^{-1}$ as in (2), this gives ordinary permutation
$l\tilde z^{-1}r^{-1}$ where $\tilde z$ acts in reversed order
on the last $h$ ordinary slots. Consequently before inserting
$G_{p,h}$ the physical amplitude for this $z$ has the factor
$$
 \sqrt{\Delta_R}
 \left(\rho_R(l)
 \sum_{\mu,U,V} C_U C_V^\dagger\,\rho_\mu(z)_{V,U}
 \rho_R(r)^\dagger\right)_{i,j}.
$$
Only $\mu$ fitting in $R$ occur. Inserting $G_{p,h}$ multiplies
each term by $\prod_{x\in\mu}(p+c(x))^{-1}$.
The resulting coefficient of the matrix term is exactly
$$
 \sqrt{\Delta_R}\prod_{x\in\mu}(p+c(x))^{-1}
     =\sqrt{\Delta_\mu g_\mu}\frac{d_R}{\sqrt{\mathcal O d_\nu}},
$$
which is (5) without $f^{1/2}$. All steps commute with both
ordinary actions, since the ordered lists are summed uniformly.

**Circuit in a tall rectangle.** Before inserting the inverse,
each physical input has $\binom kh(M)_h$ possible rewirings,
each physical output has $h!$ predecessors distinguished by $z$.
Uniform preparations of these neighbors on the two sides give
a block with normalization $\sqrt{\binom kh(M)_h h!}$.
More explicitly, prepare the source set and list, then apply the
inverse series using that set, rewire, and replace the set and
list by the old $z$ recoverable across this reversible change of
variables. Project $z$ onto its uniform unit vector. With
$p\ge16km$, each inverse uses the geometric series in $-J_j/p$,
with absolute normalization at most $1/(p-k)$ by a uniform
ordinal and a swap. Thus the normalization at level $h$ is at most
$$
           \left(\frac{\sqrt{kpm}}{p-k}\right)^h
                        \le (4/15)^h .
$$
Both the sum over $h$ and each series can be truncated to
logarithmic length for operator error $\delta$. Each chosen swap
or route costs at most a scan or sort. Hence a constant-scale
block costs $\widetilde O(pm+k)$ gates. All singular values of
$L$ on the direct-sum input sector are at least one by the
orthogonal $h=0$ component. This also holds for other ordinary
types, and the rectangular sector reduces $L^\dagger L$ by
equivariance. A constant-cutoff polar therefore suffices on
the promised sector without testing the ordinary type.
The scale estimate fails near $p=k$ for growing $m$.

## 7. Scope and checks

The [dense reference](../../../experiments/merge_limit.py) and
[tests](../../../tests/test_merge_limit.py) compare (4) to Young
swaps through four exchanged letters, (3) to the full no-match
compression through $k=3$, the normalized extension to actual
partial-matching Fourier matrices through $k=4$, and the estimates
in (7) on several sizes including every shape at $k=25$.
They also compare the rewiring kernel with (2) and (5), using
the inverse of the matrix $p^{\#\mathrm{cycles}(z^{-1}z')}$ in
place of the JM product. These agree because insertion of $j$
as a fixed point contributes $p$, and insertion after each
earlier letter gives the corresponding term of $J_j$.

The physical constructions use an ordinary rectangular sector
and a fully matched input orbit. They accept arbitrary
superpositions on the other $k$ letters. Their unitary completions
are not specified on the other input orbits.
Even implementing every opposite-orbit coefficient
at low cost per entry would not supply the normalized block in (3).
