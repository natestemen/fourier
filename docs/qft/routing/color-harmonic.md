# A quasilinear physical transfer for a plateau and one new coordinate

**Proposed gate bound.** Take $q=p+1\ge2$, $m=qt$ and
$\theta=((c+d)^p,c)$ with $d\ge1$. On the incoming space of
[the last count gate (15)](color-flag.md#an-explicit-final-gate-for-a-band-of-height-one),
the whole signed isometry in ordinary tensor words with arbitrary
slot multiplicities costs $\widetilde O(qt)$ bounded-arity gates.
The tilde hides powers of $\log((q+t+c+d+2)/\epsilon)$. Error is
in norm with references. Both $p$ and $t$ can grow and $d<t$ is
allowed on the prescribed support. This is an analytic circuit
proposal with small matrix checks.

The [count law](color-spherical.md) normalizes the spin multiplet
from one integer $u$. We give its output vectors with phases and a
quasilinear highest-weight reset for
$\det^t\otimes V_{(u,0,\ldots,0,-u)}$. This moves only the unitary
representation index into a pair of symmetric powers. It works
on arbitrary vectors of these types. No general symmetric-group
Fourier circuit or growing-rank unitary-group transform is called.

**Stronger result for the actual seed.** [Section 5](#5-consuming-the-actual-column-reading-path)
also consumes the prescribed signed column-reading input and produces
the full joint output in $\widetilde O(q(t+c+d))$ gates, including
the old array. That circuit bypasses the reset and the continuous
decoder. The entrance operation $M_0^{1/2}A$ of
[(13)](color-flag.md#fixed-normalization-matrices) is still open
for arbitrary skew indices. The one-plateau restriction is essential
in the proofs here. [Two old plateaus](color-mixing.md) already
produce nearly parallel raw columns from orthogonal inputs even
inside this same oscillator model.

## 1. A single phase convention in two realizations

Remove $\det^t$ from the action for analysis, so weights $d_i$
are letter counts minus $t$. Use $z_1,\ldots,z_q$ for the
defining representation and $w_1,\ldots,w_q$ for the dual.
Monomials $z^a w^b/\sqrt{a!\,b!}$ are orthonormal. At bidegree
$(u,u)$ put
$$
  \mathcal H_u=\ker\sum_i\partial_{z_i}\partial_{w_i},\qquad
  E_{ij}=z_i\partial_{z_j}-w_j\partial_{w_i}.
$$
This is the irrep with highest weight $(u,0,\ldots,0,-u)$ and
highest monomial $z_1^u w_q^u$. The trace onto bidegree
$(u-1,u-1)$ is surjective by injectivity of its adjoint, multiplication
by $\sum_i z_iw_i$. The dimension difference
$\binom{u+q-1}u^2-\binom{u+q-2}{u-1}^2$ is the Weyl dimension
of that highest weight. For $u=0$ use the constants.

For each $\mathbf r\in\mathbb N^p$, $R=|\mathbf r|\le u$,
write $L=u-R$, $P=\sum_{i\le p}z_i w_i$ and $Q=z_q w_q$.
Use positive normalization to unit norm in
$$
 H_{\mathbf r}\ \propto\
 z_{1:p}^{\mathbf r} w_q^R \sum_{\ell=0}^L c_\ell P^\ell Q^{L-\ell},
 \qquad c_0=1,\qquad
 \frac{c_{\ell+1}}{c_\ell}=
 -\frac{(L-\ell)(u-\ell)}{(\ell+1)(p+R+\ell)} .                 \tag{1}
$$
Taking the trace gives exactly the recurrence. $H_{\mathbf0}$
is the line fixed by the first $U(p)$ and the last $U(1)$ after
removing the determinant. Applying $E_{iq}$ factors out $z_iw_q$
and differentiates in $P,Q$ by $\partial_Q-\partial_P$. The
new leading coefficient $L c_0-c_1$ is positive for $L>0$.
Consequently $H_{\mathbf r}$ is exactly
$C_{\mathbf r} H_{\mathbf 0}/\|C_{\mathbf r} H_{\mathbf 0}\|$.
The only additional sign in the count gate is $(-1)^R$.

### Direct preparation in occupations

First choose $\ell$ coherently. The ratio of consecutive squared
masses is
$$
    \frac{\Pr(\ell+1)}{\Pr(\ell)}
       =\frac{(L-\ell)(u-\ell)}{(\ell+1)(p+R+\ell)} .           \tag{2}
$$
Conditioned on $\ell$, prepare $\mathbf b$ of total $\ell$ with law
$$
 \frac{\prod_{i\le p}\binom{r_i+b_i}{b_i}}
      {\binom{p+R+\ell-1}{\ell}} .
$$
The occupations in the two symmetric powers are
$(\mathbf b+\mathbf r,L-\ell)$ and $(\mathbf b,u-\ell)$.
Apply $(-1)^\ell$ and clear the temporary labels from the occupations.
To verify the formulas expand $P^\ell$ and square in the normalized
basis. Each term has mass proportional to
$$
 |c_\ell|^2(\ell!)^2(L-\ell)!(u-\ell)!\,\mathbf r!
                  \prod_i\binom{r_i+b_i}{b_i}.
$$
The denominator follows by multiplying generating functions
$(1-x)^{-r_i-1}$. The same coefficients on the remaining suffix
give every conditional normalization for choosing successive $b_i$.
Scanning $0,\ldots,t$ per coordinate suffices. For (2), form logs
of the ratios, subtract the largest cumulative log and normalize.
Compute log factorials using Stirling expansion with logarithmically
many terms above a sufficiently large logarithmic cutoff and direct
sums below. Clip exponentially small probabilities at the requested
absolute accuracy. Polynomially many additions and subtractions
in log form need $O(\log((m+2)/\epsilon))$ bits up to constant
factors. Inverse-polynomial total variation gives its square-root
order in amplitude norm. Preparation and its inverse cost
$\widetilde O(qt)$, uniformly in the controls.

## 2. Revealing the positive and negative weights in parallel

This reset refines the [collective reset](collective-reset.md)
for the indicated family. We use the matrix-unit principle of
[Schmidhuber and Harrow, §3](https://arxiv.org/pdf/2612.37677#page=29).
All copied weights, random choices and reset records are coherent
history. They are kept until the matching inverse. A statement
in expectation below computes a squared norm in this history.

At weight $d_i=a_i-b_i$ set
$$
   s=\sum_i(d_i)_+=\tfrac12\sum_i|d_i|,\qquad D=u-s\ge0.
$$
For a disjoint pair $(i,j)$ reset its $SU(2)$ spin $J$ to highest
weight, storing the previous magnetic index and spin. Here $J$
denotes the spin operator with the usual nonnegative half-integer
eigenvalues. Put
$$
 B_{ij}=(|d_i|+|d_j|)/2,\qquad g_{ij}=J-B_{ij}.
$$
On a fixed weight this is positive semidefinite with integral
eigenvalues. Indeed in two modes the product of a symmetric
power of degree $A$ and a dual symmetric power of degree $B$
has highest weights $(A-h,h-B)$ for $0\le h\le\min(A,B)$ by
ordinary spin addition. The first entry is nonnegative and the
second is nonpositive. The old weight is between these extremes,
so $J\ge B_{ij}$. The increase in $s$ on reset is exactly $g_{ij}$.
For disjoint pairs the gains add. After an initial matching with
at most one unpaired mode there are at most $\lceil q/2\rceil$
strictly positive and at most that many strictly negative entries.

There is an exact sum rule on each weight, independent of basis
inside the weight space,
$$
 \boxed{\displaystyle\sum_{i<j}g_{ij}(g_{ij}+2 B_{ij}+1)
                = (u-s)(u+s+q-1) I .}                         \tag{3}
$$
Indeed the summand is $J(J+1)-B_{ij}(B_{ij}+1)$.
Subtracting $(d_i-d_j)^2/4$ from $J(J+1)$ gives half the
anticommutator of the two root operators. On summing this yields
$u(u+q-1)-\frac12\sum_i d_i^2$ by the quadratic Casimir.
The corresponding sum for $B_{ij}$ uses
$(d_i d_j)_++(|d_i|+|d_j|)/2$ and gives
$s^2-\frac12\sum_i d_i^2+(q-1)s$. This proves (3). In particular
when $D=0$ all gains vanish. Disjoint pair resets on like signs
then consolidate their two magnitudes into one, and a binary
tree followed by a permutation gives the global highest vector.

The crude estimate $J\le u$ loses a factor when $u$ grows with
$q$. The next step prevents large spins from dominating the sum.

### Spreading like signs without losing progress

Copy the current weight into history. Put the positive coordinates
in one group and the negative ones in another, filling with zeros
to get sizes $\lfloor q/2\rfloor,\lceil q/2\rceil$ in either order.
Apply a flat Fourier matrix separately within each group, acting
on the coordinate names. Copy the resulting weight too.
The total charge in the first group remains $s$, so every resulting
weight has $s'\ge s$. Follow with a uniformly random disjoint
matching, leaving one random coordinate out for odd $q$, and
reset all its pairs. The sign counts are now balanced enough to
repeat this procedure.

We bound the spin distribution before this last matching.
Work in $\mathcal H_u$, using the larger bidegree space for
occupation bounds. At a recorded weight the reduced state of the
$z$ modes is diagonal in occupations, since $a-b$ is fixed
and different $a$ imply different $b$. This also holds for $w$.
For any input occupation $n$ in a group of size $h$, the falling
factorial moment of the output occupation $N$ at any one mode is
$$
 {\mathbb E}(N)_{\underline k}
   =\frac{(k!)^2}{h^k}\sum_{|\ell|=k}
                  \prod_i\frac{\binom{n_i}{\ell_i}}{\ell_i!}
   \ \le\ k!(u/h)^k.                                         \tag{4}
$$
Expand the $k$th power of the output annihilation operator.
Different removals are orthogonal and every entry has modulus
$1/\sqrt h$. Dropping the factorial denominators gives the bound
by Vandermonde. Copying the new weight preserves these marginals.

Set $k=\lceil 8\log_2(2m+2)\rceil$ and
$H=4k(1+u/\lfloor q/2\rfloor)$. Each occupation has
$\Pr(N>H)\le 2^{-k}$ by (4). For every pair, $J$ is at most
half the total occupation of its four modes, which commutes with
the pair spin. Thus $\Pr(J>2H)\le4\cdot2^{-k}$. This argument
only uses a separate probability bound for each pair.

### Contraction

Write $D'=u-s'$ after the Fourier matrices. If
$\mathbb E D'\le D/2$, the round has already succeeded in halving
the expected deficit. Otherwise assume $D\ge1$. By (3) the expected
sum at the new weight is at least $D(u+q-1)/2$. The tail with
$J>2H$ contributes at most
$4\binom q2 u(u+1)2^{-k}\le 1/4$ to this sum because $J\le u$.
On the remainder $g_{ij}+2B_{ij}+1=J+B_{ij}+1\le4H+1$.
Every pair is matched with probability at least $1/q$.
Thus the expected gain in the matching alone is at least
$$
   \frac{D(u+q-1)}{4q(4H+1)}\ \ge\ \frac{D}{400 k}.
$$
The bound includes entanglement with the earlier records. At
$D=0$ there is no loss. Use $O(k\log((t+1)/\eta))$ rounds
to make the expected deficit at most $\eta^2$. Since every
nonzero deficit is at least one, the norm off $D=0$ is at
most $\eta$. Consolidate like signs as above on **all** branches
without knowing $u$. The norm outside highest is at most $\eta$
after consolidation. The stopping time is public.

## 3. Cost and clean conversion

For each realization implement exactly the same ideal operations
on the representation, retaining the same records. The ideal
two-mode reset on every copy is
$|J,M\rangle\mapsto|J,J\rangle|J,M\rangle$. It is a fixed
matrix unit on the spin factor for each recorded $J,M$. The
positive ladder convention makes it independent of how the copy
was reached. Choose the same pair orientations in both spaces.

* **Physical words.** Compute histograms and active pairs by sorting
  and sorted joins. Group the $m$ slots by pair and store a binary
  letter within the pair. The group identifier is unchanged by
  a pair reset, so all routing can be undone after the new binary
  word is in place. On each group couple one qubit at a time,
  change the magnetic index to highest while recording it and
  the final spin, and reverse the coupling. This uses the ordinary
  [two-branch spin coefficients](../spin/vacuum-radial.md#1-two-spherical-vectors-and-one-rotation).
  Coupling can sweep the sorted array once in each direction,
  starting a fresh accumulator at each group boundary. Equivalently
  sort groups by decreasing length, pad rank $i$ to $\lfloor m/i\rfloor$
  slots, then unsort the histories by pair. This takes
  $\widetilde O(m)$ gates and leaves no coupling path. The Fourier
  matrices act separately on each slot, using the same permutation
  of the alphabet, implemented by batched joins.
* **Symmetric powers.** Store the two occupations or two symmetric
  words of length $u$ padded to $t$. Convert by uniform permutations
  of the sorted words, erasing tie permutations within each repeated
  letter by inverse uniform preparation. The sorted word and
  placements recover the remaining registers by stable sorting.
  Alternatively for each of $u$ positions scan the $q$ remaining
  counts and choose with probability proportional to count,
  decrementing the selected count. This also costs $\widetilde O(qt)$
  and ends with zero counts. For a pair use the same qubit circuit
  with the dual bits identified with ordinary spin by
  $e_i^*\mapsto e_j,\ e_j^*\mapsto-e_i$ and undo that identification
  afterward. The determinant twist is invisible on $SU(2)$, and
  for a general coordinate unitary $G$ include $(\det G)^t$
  in the oscillator realization. This phase is known for Fourier
  matrices and permutations. Equivalently compensate $G$ to
  determinant one by a final diagonal phase on one output letter
  in both realizations. It changes no occupancy estimates.
* **Flat Fourier matrices.** Only the sizes $\lfloor q/2\rfloor$
  and $\lceil q/2\rceil$ occur. A Fourier transform of length $h$
  costs polylogarithmic gates at the required precision. For example
  write its $j$th column by uniform preparation on $[0,h)$ and
  the bilinear phase $2\pi jx/h$. Erase $j$ by coherent phase
  estimation of modular translation on this column, rounding to
  a multiple of $1/h$ and reversing the estimation. Translation
  powers are additions. A time register of length
  $O(\log(h/\zeta))$ bits suffices for error $\zeta$ by the
  geometric-series bound on the tails. Orthogonal eigenvectors
  keep the estimate uniform on superpositions. The determinant
  phase, if needed, follows from the Vandermonde product of the
  roots of unity. For positive Fourier sign each factor with
  indices $j>i$ has phase $\pi/2+\pi(i+j)/h$.
* A uniform random matching can use a uniform permutation or
  independent keys sorted with collision norm bounded by the
  error allowance. Record the permutation, or its generating keys.
  Copying the weights, compacting like signs and permuting their
  names all use $\widetilde O(m)$ gates per layer. All internal
  sorting records are erased or determined by the common history.
  In particular fixed-length records for missing or empty pairs
  must implement the same spin-zero record as a nonempty singlet.

For precision, take the gate error per elementary call below
$\epsilon/\mathrm{poly}(m)$ and the reset leakage $\eta$ a
sufficiently small constant times $\epsilon$. The number of
layers is polylogarithmic. With inverse-polynomial accuracy in
$m/\epsilon$ the extra logarithms of precision and the layer
count are absorbed in the tilde. All estimated errors telescope
on ideal inputs, also through reversals.

### Returning every multiplicity to physical words

On $\mathcal H_u$ let $W_u$ be the reset history map after
projection onto highest. Its singular values are between
$\sqrt{1-\eta^2}$ and one. Use its polar isometry in the
analysis, which changes the projected action by at most $\eta^2$.
No inverse root is implemented. By the matrix-unit description
this same history map occurs in both realizations and on every
slot copy. Fix any identification between the two that takes
the highest line to the highest line. Changing its phase has
no effect in the following circuit.

1. Reset the physical words. Read $u$ as the excess of the first
   letter count over $t$ at highest. Keep these physical words
   with their original slot multiplicity throughout the next steps.
2. Supply the simple oscillator highest vector from $u$.
   Run the oscillator reset backwards on it and the history.
   This yields the oscillator input with clean history. On the
   specified sector it is $H_{\mathbf0}$, so undo its preparation.
3. Prepare the [signed count law](color-spherical.md#1-input-and-output-conventions)
   and conditionally prepare $H_{\mathbf r}$ by (1)–(2). Reset
   these oscillators with fresh history and remove their highest
   monomial using $u$.
4. Erase $u$ against the physical highest word counts. Undo
   the physical reset with the new history. The count coordinates
   remain and the original copies carry the vectors of (15).

Use total reversible extensions of all controls, for instance
clipping an invalid $u$ on a leakage branch. Each inverse above
is used on an ideal image up to $O(\eta)$ in norm. For example,
the inverse on the polar history of a vector differs from the
true inverse on its forward image by at most $\eta+\eta^2$.
This proves clean error including on direct sums and with
spectators. No estimate assumes that a measured history could
identify the initial vector.

The simpler [determinant-twisted symmetric powers](color-symmetric.md)
also permit arbitrary slot copies if the determinant exponent is
supplied. After removing it, all weights have one sign. In a
symmetric power each pair has maximal spin at its combined
occupancy. Merge the magnitudes by a binary tree of resets and
perform the same transfer with one oscillator species. For the
dual use the opposite orientation. Converting a symmetric word
of length up to $m$ to occupations here uses the uniform
permutation method, so the cost is still $\widetilde O(m)$.

## 4. An output without continuous angles

For this family the **whole physical lift from the polar input**
can be performed without a coordinate change or a dense group
action. Write
$$
 V_\theta=\det^{c+d}\otimes\operatorname{Sym}^d((\mathbb C^q)^*).
$$
Give its last-coordinate dual monomial positive highest phase.
Let $v=v_{u,z}$ be the physical determinant-line input with
arbitrary slot copy $z$, and denote the unit output of (1)
on that copy by $e_{u,\mathbf r,z}$. Use the same total law
$P_R$ as for (15), but now use a **uniform** composition at
fixed $R$, with positive phases in the dual convention.
$$
 \boxed{\displaystyle
  \sum_{R=0}^u \sqrt{P_R/D_{p,R}}\sum_{|\mathbf r|=R}
        |\mathbf r,d-R\rangle_{\rm old}^*
        |e_{u,\mathbf r,z}\rangle,\qquad
           D_{p,R}=\binom{p+R-1}{R}.}                           \tag{5}
$$
The different conditional law is essential. This produces a
state of the old representation itself. The output of (15)
instead uses Fourier frequencies and beta functions in its chart.

For a proof, substitute [the ladder norms](color-spherical.md#2-the-ladder-and-its-normalization)
in (5). The coefficient multiplying $C_{\mathbf r}v$ becomes
$\sqrt{P_0\,\mathbf r!/d^{\underline R}}$.
At fixed total the old $U(p)$ index and its tail partner form
the normalized dual pairing, apart from determinant characters.
For $i\le p$, raising $E_{iq}$ on the tail multiplies
$C_{\mathbf r+\mathbf e_i}v$ by $r_i+1$.
On the old dual it takes the next term back with coefficient
$-\sqrt{(r_i+1)(d-R)}$. These cancel exactly, including the
boundary because the next tail transfer vanishes at $R=u$.
Each joint weight is $\theta+(t^q)$. The normalized vector is
jointly highest, with old-highest projection $\sqrt{P_0}\,v$.
By injectivity of that projection on the highest space and
the [two-tile Gram](color-tiles.md), it is precisely
$T\,u(A)^\dagger v$ for the polar isometry $u(A)$ of the
old-highest contraction.

Use the circuit of §3, replacing the count preparation with (5)
and leaving the count vector as the old occupation. Its total
is recoverable from the occupations. Uniform compositions use
the same suffix sums as in §1 with all initial counts zero.
The cost with the old index in occupations is $\widetilde O(qt)$.
For a physical old array, start with $c$ full wedges and $d$
wedges of size $q-1$, symmetrizing the missing names of the
latter according to the old occupations. Use the cofactor
identification of the dual basis with the wedge missing $i$,
with sign $(-1)^{q-i}$ so that missing $q$ is positive.
This has the correct determinant twist. Fix the common highest
phase by the [Ferrers convention](collective-reset.md#3-what-the-reset-gives-on-a-closed-grid).
This layout costs $\widetilde O(q(t+c+d))$ including the old
array. There is no claim that the old array always has $O(qt)$
sites.

## 5. Consuming the actual column-reading path

For the more specific [determinant seed](determinant-seed.md#1-sufficient-target)
the promised slot index is column reading. Here we can also supply
the entrance operation. In fact we can prepare the final joint state
directly, omitting the reset. This **solves that seed for these
endpoints** in $\widetilde O(q(t+c+d))$ including the physical
old array. The input and output use only nonempty rows, or padding
charged at its actual layout size.

Write $\beta=(t+u,t^{p-1},t-u)$ and $0\le u\le\min(d,t)$.
Its column lengths are
$$
                    q^{\,t-u},\quad p^{\,u},\quad 1^{\,u}.
$$
Exponents denote repetition. The promised space at fixed labels
is one-dimensional by [the plateau branching calculation](color-spherical.md#1-input-and-output-conventions).
Solving the signed basis and phase of this line is necessary even
though its dimension is one. Run lengths alone allow other inputs.

### Where the physical line lives

In (5) use $t-u$ full wedges. Realize the oscillator $w$ by $u$
symmetrized wedges missing one coordinate each, with the same
cofactor signs as for the old dual. Realize $z$ by $u$ symmetric
singletons. This embeds the harmonic component of bidegree $(u,u)$
with determinant twist $t$. Its slot index is column reading.
Indeed each partial product of the symmetric missing names has
rectangular type $(j^p)$ after $j$ such wedges, apart from full
columns. To reach the final $\beta$ the last $u$ individual steps
must all add to the first row. Within every wedge the sign character
fixes the standard column order. This gives all prefix types of
the column-reading tableau.

Undoing the signed grid on this vector in the direction **to paths**
gives a line annihilated by all adjacent row raisings. In physical
coordinates raising transfers one letter from a later wedge to its
predecessor with the exterior sign. The first full wedges are
saturated. Between two $p$ wedges it alternates two missing names
and kills their symmetric product. Between two singletons it
alternates two ordinary names. At the seam of a $p$ wedge and a
singleton it contracts a dual name against the singleton, which
vanishes by harmonicity and symmetry. Equivalently this is the
highest line on the row factor. We now solve the kernel equations
in the actual signed path basis.

### The two path pieces

The initial $t-u$ full strips are forced. Ignore the common
translation by $c+t-u$ for the rest of the path. Call the last
two rows $A,B$ in order. At the middle, after the $u$ strips
of size $p$, the diagram must be
$$
             ((d+u)^{q-2},d+u-h,h),\qquad 0\le h\le u .
$$
Indeed the final $u$ singletons are symmetric, so their union
is horizontal by Pieri. All rows above $A$ must already be
finished. They therefore participate in every size-$p$ strip.
The residual choices are two binary words, the first with
$u-h$ letters $A$ and $h$ letters $B$, the second with the
counts reversed. Both are horizontal additions on their two rows.
The initial gap of the first piece is $d\ge u$. The initial gap
of the second is $d+u-2h\ge u-h$. All orders are allowed.

For gap $g$, $a$ upper and $b$ lower additions, $g\ge b$, use
the positive horizontal-strip vector. Its first letter is $A$
with probability
$$
               \frac{a(g+1-b)}{(a+b)(g+1)} .                    \tag{6}
$$
Update the gap and counts and continue. For the second piece this
is the ordinary horizontal refinement. For the first piece it
also gives the right phases and magnitudes despite the larger
negative runs. Here is a direct verification.

Use the [signed two-run raising coefficients](paired-compression.md#2-the-output-representation).
For an adjacent $AB$ versus $BA$ in either piece, all higher
rows of the two size-$p$ strips are doubles and drop from the
magnitudes. The free sites have original content difference
$g+1$ at the start of this pair. Raising to put both in the
first strip has magnitudes $\sqrt{1+1/(g+1)}$ on $AB$ and
$\sqrt{1-1/(g+1)}$ on $BA$ in the transposed convention.
Their signs are opposite. The transferred lower box in $AB$
passes one more selected box in increasing original content
order than the upper box in $BA$. All common higher boxes give
the same parity in both cases. The same calculation applies to
two singletons. Hence the required amplitude ratio of $BA$ to
$AB$ is $\sqrt{(g+2)/g}$, which (6) gives by two steps.
Adjacent interchanges connect all orders at fixed $h$. Thus
conditional on $h$ the answer is the product of the two positive
vectors up to a common phase.

### The seam fixes the whole distribution

Let $W_h$ be the middle probability. Start with $W_0$ of
unnormalized weight one. For $0\le h<u$ put $x=d+u-2h$.
The ratio is
$$
 \boxed{\displaystyle
 \frac{W_{h+1}}{W_h}
 =\frac{x-1}{x+1}\,
   \frac{(u-h)^2(d+u-h+1)(d+u-h+p)}
        {(h+1)(h+p)(d-h)^2}.}                                 \tag{7}
$$
Normalize at the end. In particular these probabilities require
only a one-dimensional scan even when the path space is enormous.

To derive this, keep identical outside steps and compare a last
$A$ then first $B$ at middle $h$ with a last $B$ then first $A$
at middle $h+1$. Raising both to the full size-$q$ strip
gives the same target. Omitting any higher box from the first
strip would require adding it after the middle, already excluded.
The two possible sources have opposite signs as before. Their
squared raising coefficients in order are
$$
     F_B^2=(1+1/x)\frac{d+u-h+p}{d+u-h+1},\qquad
     F_A^2=(1-1/x)\frac{h+p}{h+1}.
$$
Indeed the original content difference between $A$ and $B$ is $x$.
The $q-2$ higher contents exceed that of $A$ by
$h+1,\ldots,h+q-2$, and exceed that of $B$ by those distances
plus $x$. Multiplication of the raising factors telescopes.

At middle $h$ both the probability of the last $A$ in the
first piece and of the first $B$ in the second are
$$
       l_h=\frac{(u-h)(d+u-h+1)}{u(x+1)} .
$$
At middle $h+1$ the two opposite boundary probabilities are
$l'_{h+1}=(h+1)(d-h)/(u(x-1))$. The first-letter probabilities
follow from (6). The last-letter values follow by turning the
horizontal strip and reversing its order, which preserves
successive content differences. Given these two letters, the
outside vectors agree by the same strip law. Cancellation
requires $\sqrt{W_h}l_h F_B=\sqrt{W_{h+1}}l'_{h+1} F_A$ with
equal phases. This is (7). For $u=0$ both words are empty.

### The absolute sign and the circuit

Choose the entrance state in (6)–(7) positive. Test the joint
output against the old Ferrers configuration, then full tail
wedges, then wedges missing $q$, then singletons equal to $q$.
At every prefix the physical weight reaches the highest weight
of the path with $h=0$. No other middle is possible since its
sum on the first $p$ coordinates would be too small. There is
just one such path. The [highest probe](physical-bell.md#the-phase-of-the-reversed-tensor)
and the old Ferrers sign give the total phase
$$
     (-1)^{(c+t-u)\binom q2+(d+u)\binom p2}.                    \tag{8}
$$
The raw cofactor construction with missing $q$ positive has
positive overlap here by $R=\ell=0$. Thus use (8) once if
starting with unsigned physical bit registers. It includes the
old Ferrers convention of §4.

Reverse the positive preparation of (6)–(7) on the promised input.
Produce (5) directly, using (1)–(2) and the missing-name layout
above, then apply (8). Clear $\mathbf r$ from the old occupations
and all auxiliary counts from the output or the retained labels.
The two paths use $O(u)$ elementary conditional choices. Compute
(7) using cumulative logs and maximum subtraction. Old, full and
missing-name rows take $O(q(c+d+t))$ sites, and symmetric
expansions use uniform permutations and reversible sorting.
The signed seed and its adjoint on the image therefore have the
claimed cost. No general carrier substitution is charged or used.

## Checks

The [reference](../../../experiments/color_harmonic.py) and
[tests](../../../tests/test_color_harmonic.py) check the trace
equations, the pair Casimir and gain on complete harmonic weight
spaces, flat occupation moments, the physical count map against
direct letter replacements, and the joint raising equations.
They also compare (5)–(8) against every entry of the independent
signed inverse on eleven small instances, with overlapping and
separated endpoints, full columns and nontrivial old determinant
twists. Dense computations are only for these checks. There is
no compiled large circuit benchmark.
