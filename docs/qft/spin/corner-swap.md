# A direct first Clifford swap from terminal corners

On a square $R=(p^p)$ with even $p$ and $m=p^2$, one can implement
the **first** [fixed swap](square-spin.md#4-transfer-all-the-copy-axes-at-once)
without any shifted terminal exchange or joint blade selector. Let
$F$ project onto the ordinary $R$ isotype of
$\overline A_m\otimes V_\beta$ before adjoining the spectator $W$,
where $\beta=(2p-1,2p-3,\ldots,1)$. The circuit needs a controlled
reflection about $F$. On the range of $F$ it implements the entire
unitary, for every copy state and every state of $W$.

| Resource at clean operator error $\epsilon$ | Bound |
|---|---|
| Calls to the controlled reflection | $\widetilde O(p)$ |
| Additional bounded-arity gates | $\widetilde O(p^2)$ |
| Additional clean qubits | $\widetilde O(p)$ |

Tildes hide powers of $\log(2p/\epsilon)$. The reflection is a
real cost. At price $C_F$ the bound is
$\widetilde O(m+\sqrt m\, C_F)$. One can use the staircase
converter and its inverse to implement the reflection by padding
as in [the square construction](square-spin.md#5-obtaining-the-square-converter)
and testing the ordinary prefix shape. This fallback at
$C_F=\widetilde O(m)$ would still cost $\widetilde O(m^{3/2})$.
A quasilinear implementation by this route would need amortized
$\widetilde O(p)$ reflection cost. The [two-row circuit](two-row-swap.md)
avoids the reflection in its sector.

The second use, inserting an arbitrary supplied spin, requires
a different argument. The odd frequencies describe only the
rectangular isotype. See the [prefix displacement](swap-words.md)
and [full-space degree calculation](swap-degrees.md).

## 1. Why changing the Hamiltonian helps

Write $K(v)$ for the hidden Clifford axes on the copy factor in
direction $v\in\mathbb R^p$ and $W(v)$ for the explicit ones.
The [terminal compression](square-spin.md#3-a-collective-hamiltonian-on-an-unknown-copy-space)
gives, for $0\le i<p$, $P_i$ the last-content $2i$ projector,
$a=\bar\gamma_m$ and $b_i$ the corresponding real unit vector,
$$
 F P_i F=\pi_i F,\qquad
 F a P_i F=\pi_i K(b_i)
$$
on the isotype. The $b_i$ have public Gram matrix $G$ from the
[shifted frame](square-frame.md). The $\pi_i$ are the terminal
probabilities. Put $u_j$ for the orthonormal eigenvectors of
$m\sum_i\pi_i b_i b_i^T$ in increasing order. The target there is
$$
 U=\exp(\mathrm i\pi P/4)\exp(\mathrm i\pi H/4),\qquad
 H=\sum_{j=1}^p(2j-1) Z_j,\quad
 P=\prod_j Z_j,\quad Z_j=K(u_j) W(u_j).
$$

A single terminal operation $\sum_i aP_i W(b_i)$ compresses
to $H/m$. Direct bounded polynomial processing of this scalar
signal needs degree $\Omega(m)$ at any fixed error below $1/2$.
Indeed the sign patterns with negative sets $\{2,\ldots,d+1\}$
and $\{1,\ldots,d+1\}$, for even $d$ near $p/2$, have energies
$m-2r$ and $m-2r-2$ with $r=d(d+2)$ even. The two target phases
are opposite. The normalized energies are in the interior of
$[-1,1]$, only $2/m$ apart. Apply the mean value theorem and
Bernstein's polynomial derivative bound to the real part after
a phase adjustment. This lower bound concerns functions of this
single signal only.

Instead we synthesize **unweighted** exchanges on small groups of
directions. They move hidden axes into ordinary scratch qubits.
The odd-frequency phases can then be applied on the public qubits,
before undoing the exchanges.

## 2. Band probabilities and the cost of dual directions

Group $i$ by dyadic ranges of the distance $p-i$ from the long
row, merging an incomplete last range with the preceding one.
For example use $[a,2a)$ starting at $a=1,2,4,\ldots$, taking
$[a,p]$ as the final range if $p<4a-1$. In a band $J$ of size
$d$ every $p-i=\Theta(d)$. Let $\pi_J=\sum_{i\in J}\pi_i$.
With $c_i=\binom{2i}i/4^i$ and $h_i=(4i+1)c_i^2$,
$$
 m\pi_i=h_i (p-i)c_{p-i}/c_{p+i},\qquad
 \pi_i=\Theta(\sqrt{p-i}/p^{3/2}),\qquad
 \pi_J=\Theta((d/p)^{3/2}).
$$
The first equality follows by cancelling even and odd factors
in the [shifted hook ratio](square-spin.md#6-action-uniformity-and-remaining-hypotheses).
Equivalently both expressions give $p$ at $i=0$ and consecutive
ratios $(h_{i+1}/h_i)\,4(p-i-1)(p+i+1)/((2p-2i-1)(2p+2i+1))$.
Use $c_i=\Theta((i+1)^{-1/2})$ and $1\le h_i<2$.

We need two estimates from the same quadratic form. Write
$v=\sum_i t_i b_i$, $t_i=h_i f_i$. With $w_{ij}=-G_{ij}$
for $i\ne j$, the [positive scaling](square-frame.md#1-a-positive-diagonal-scaling)
implies
$$
 \|v\|^2=t^T G t\ \ge\
 \frac1{4p}\sum_i f_i^2+
 \sum_{i<j}\frac{(f_i-f_j)^2}{4(i-j)^2}.                  \tag{1}
$$
Indeed the scaled edge weights are $h_i h_j w_{ij}$ and
$1/(4(i-j)^2)\le w_{ij}\le C/(i-j)^2$ by the partial fractions
there. For fixed $i$, telescope the means of $f$ on nested intervals
of sizes $1,2,4,\ldots,2^{\lfloor\log_2 p\rfloor}$ containing $i$.
At a doubling from $b$ to $2b$, the squared change of mean is at
most four times the energy in (1) between the old and new halves,
by Jensen and the distance bound $2b$. These pair sets are disjoint
across levels. The last squared mean is bounded by $8\|v\|^2$.
Cauchy–Schwarz therefore gives
$$
 \max_i |t_i|^2\le C\log(2p)\|v\|^2.                        \tag{2}
$$
In particular the dual vector to each $b_i$ inside its band has
norm $O(\sqrt{\log(2p)})$, by setting all other coefficients
outside the band to zero and taking the norm of the coordinate
functional.

Moreover write $v_J=\sum_{i\in J}t_i b_i$. Removing all cross-band
inner products costs at most twice the largest squared coefficient
times the sum of the corresponding $w_{ij}$. Across one cut the
latter sum is $O(\log(2p))$ by counting at most $r$ pairs of
distance $r$. There are $O(\log(2p))$ cuts. Thus
$$
 \sum_J\|v_J\|^2\le C\log^3(2p)\|v\|^2.                    \tag{3}
$$
This controls the overlap of the groups even though they are
not orthogonal.

## 3. A simultaneous exchange on one band

Use the row convention $B_J=(b_i^T)_{i\in J}=LQ$ with $L$ the
lower Cholesky factor of $G_{JJ}$ and $Q$ having orthonormal rows
$q_l^T$. Set $D=L^{-T}$. For each band supply $d$ fresh public
Majoranas $C_l$ on the same Clifford register as the target $W$,
ordered after its $p$ axes. They anticommute with the target axes
and commute with the hidden $K$. Let $C(z)=\sum_l z_l C_l$.

From the terminal compression an exact good-branch isometry on
$F$ is $P_J F/\sqrt{\pi_J}$ with $P_J=\sum_{i\in J} P_i$.
It costs $O(1/\sqrt{\pi_J})$ reflections about $F$ and terminal
membership tests. For an explicit amplitude adjustment, choose
the least nonnegative $r$ with
$\sin(\pi/(4r+2))\le\sqrt{\pi_J}$, thin the success amplitude
to this sine with a public flag, and use $r$ ordinary amplitude
amplification iterations. The success plane is identical on every
input direction by $F P_J F=\pi_J F$. Uncompute the flag on the
ideal image. The initial reflection includes the flag initialization.

Sandwich the following terminal contraction by this isometry and
its adjoint. For $r_i=\pi_i/\pi_J$ set
$$
 \alpha_J=\max_{i\in J}\|D_{i,:}\|/r_i,\qquad
 V_i=a\, C\!\left(\frac{D_{i,:}}{r_i\alpha_J}\right)
 \quad\text{on branch }i.
$$
An upper bound on $\alpha_J$ within a constant factor works too.
Use a success flag for the length and a unit Majorana for the
direction. Compressing the sandwich to $F$ with clean flags gives
$$
 \sum_{i\in J}r_i K(b_i) C\!\left(\frac{D_{i,:}}{r_i\alpha_J}\right)
   =\frac1{\alpha_J}\sum_{l=1}^d K(q_l) C_l ,
$$
since $B_J^T D=Q^T$. Each dual row norm is bounded by (2), so
$\alpha_J=O(d\sqrt{\log(2p)})$.

Simulate the exponential of the unnormalized sum times
$\mathrm i\pi/4$. This takes $\widetilde O(\alpha_J)$ block
calls and reflections about the signal subspace. For example
divide the time into $O(\alpha_J)$ segments of scaled length
at most $1/2$. Truncate the exponential series of each segment
at logarithmic degree. Products of the compressed block use
fresh success flags and a fresh recorded $F$ test at each
boundary, retaining failures until the inverse. The absolute
coefficient sum is below two. Pad to two with cancelling identity
terms, select the powers coherently and undo the coefficient
preparation. One oblivious amplification step about the joint
clean $F$ sector turns a half-unitary block $A$ into
$3A-4AA^\dagger A$. In the ideal limit this is the desired
unitary. With truncation error $\eta$ the successful block error
is $O(\eta)$ and leakage norm $O(\sqrt\eta)$ by unitarity.
Polynomially small shares of the squared target error suffice.
This implementation needs only the controlled reflection and
its use as a coherent membership test.

Consequently a pass through the bands costs, up to logarithms,
$$
 \sum_J \frac{d}{\sqrt{\pi_J}}
      = O\!\left(p^{3/4}\sum_J d^{1/4}\right)=O(p)
$$
reflection calls. Section 6 accounts for the public rotations
inside each block without a random-access assumption.

## 4. From overlapping groups to an exact transfer

Use the hidden parity $\Pi_K$ for analysis only. In one common
Clifford algebra write
$$
 \widehat K(v)=\mathrm i K(v)\Pi_K,\qquad
 \widehat C_l=\Pi_K C_l,\qquad \widehat W(v)=\Pi_K W(v).
$$
These families anticommute across registers, and
$K(v) C_l=-\mathrm i\widehat K(v)\widehat C_l$.
Every even product of public hatted axes is the literal public
product. Each exponential in §3 is a simultaneous quarter turn
of pairs of axes by conjugation, sending $\widehat K(q_l)$ to
$-\widehat C_l$. It leaves the orthogonal hidden complement and
all hatted axes outside the band unchanged. The rotations within
a band commute.

Always use new scratch directions. On an original hidden vector
$v$ the hidden part left after a band is $(I-Q_J)v$, where now
$Q_J$ denotes orthogonal projection onto the band's row space.
The displaced part stays in the scratch directions of that band.
For $s$ bands let $v_0=v$, $v_j=(I-Q_j)v_{j-1}$. The squared loss
in one pass is
$$
 D=\|v\|^2-\|v_s\|^2=\sum_j\|Q_j v_{j-1}\|^2.
$$
By (3) and $\|v\|^2=\sum_J\langle Q_J v,v_J\rangle$,
$\sum_j\|Q_j v\|^2\ge\|v\|^2/(C\log^3(2p))$.
Conversely $\|Q_j v\|\le\sum_{a\le j}\|Q_a v_{a-1}\|$,
so the sum is at most $s^2 D$. Therefore
$O(\log^5(2p))$ passes reduce the hidden operator norm to
at most $1/2$. Only constant accuracy is needed here.

Let $T$ denote this circuit. In real row coordinates the images
of the original hidden axes are an orthonormal frame
$X=[R_0,S,0]$ on hidden, used scratch and $p$ new spare axes,
respectively. All parameters are public. Since
$\|R_0\|\le1/2$, $SS^T\succeq3I/4$. Put
$$
 V=\tfrac12(SS^T)^{-1}S,\qquad
 Y=[0,V,(I-VV^T)^{1/2}].
$$
Then $YY^T=I$ and $XY^T=I/2$. The following two axis reflections
complete the transfer **exactly** in ideal arithmetic:
$$
 X\ \longmapsto\ X-2(XY^T)Y=X-Y\
   \longmapsto\ 2((X-Y)X^T)X-(X-Y)=Y .
$$
The first negates the $Y$ directions via their ordered public
product since $p$ is even. The second is reflection about $X$
within the hidden plus scratch space. Undo $T$, negate every
scratch axis by its full even volume and redo $T$. Both leave
the hatted target axes unchanged. Thus the combined extraction
$J$ maps every $\widehat K$ axis to a known hatted public axis.

Conjugate the target rotation of §1 by $J$. Each $Z_j$ becomes
$-\mathrm i\widehat C(Y^T u_j)\widehat W(u_j)$, using the
scratch coordinates of $Y$ only. These are **public** even
products in disjoint orthogonal planes. Rotate to paired standard
axes, phase their signs modulo eight with the odd weights and
the parity correction, then rotate back. Run $J^\dagger$. This
implements $U$ with its phase, on the full promised subspace,
and restores even arbitrary entangled scratch. No physical
access to $\Pi_K$ or to the basis of the copies has been used.

## 5. A query lower bound for the terminal interface

For comparison, restrict access to the hidden system to the
controlled reflection about $F$ and arbitrary operations in the
algebra of the commuting $P_i,a$ with arbitrary public work.
This model includes the band circuit. Between reflection queries,
a unitary has the form $\sum_i P_i(A_i+a B_i)$ with public
coefficient operators. Its compression is of Clifford degree at
most one on $K$ by §1. Expand each controlled reflection as a
sum of identity and a term with $F$. A circuit with $t$ queries,
compressed on both ends, has degree at most $t+1$ by multiplying
these blocks. The same bound applies with any fixed initial and
final work states.

Conjugating the public target volume by the desired swap gives
the hidden volume up to sign, by the
[odd-mode exchange](square-spin.md#4-transfer-all-the-copy-axes-at-once).
The compressed conjugation using an approximate circuit has
degree at most $2t+1$. If $2t+1<p$ it is orthogonal to the
desired unitary in normalized Hilbert–Schmidt inner product,
so its operator error is at least one. A circuit with clean error
$\epsilon$ on the entire isotype gives conjugation error at most
$2\epsilon$ by the triangle inequality. Hence
$t\ge(p-1)/2$ for $\epsilon<1/2$. This matches the query
exponent above. Other actions on the tableau or explicit spin
are outside the model.

## 6. Gate accounting and finite precision

A full classical table of $d$ dense dual vectors at each lookup
would be too expensive. The following construction costs
$\widetilde O(d)$ gates per controlled direction, using public
parameters only.

* Approximate $G_{JJ}$ by the truncated Gram matrix of the
  [positive dyadic expansion](square-frame.md#2-positive-low-rank-pieces),
  with degree $O(\log(2p/\delta))$ for operator error $\delta$.
  Across **any** contiguous cut the off-diagonal block has
  polylogarithmic rank. At each width only constantly many pairs
  of intervals cross the cut, each with logarithmic rank. The
  nearest-neighbor contribution has rank at most one.
* The same rank bound holds across the upper cuts of the
  approximate dual $L^{-T}$. For a lower Cholesky factor the
  lower cross block of the Gram matrix is $L_{21}L_{11}^T$.
  Inverting a block triangular matrix multiplies $L_{21}$ by
  invertible factors on the left and right. Transpose to finish.
  The approximation is stable. Along the segment between the
  two Grams the eigenvalues are at least $1/(4p-2)$ by the
  [scaling bound](square-frame.md#1-a-positive-diagonal-scaling).
  The derivative $L^{-1}\dot L$ is the lower triangular part
  with half diagonal of $L^{-1}\dot G L^{-T}$, bounded in
  Frobenius norm by $O(p\sqrt d\,\delta)$. Differentiating the
  inverse gives polynomial error amplification. Hence one may
  compare with the exact dual using inverse-polynomial shares of
  the target error. Use a factor of two slack in the block scale
  to avoid endpoint sensitivity.
* Bisect the $d$ coordinates recursively. For each ordered sibling
  pair $I,J'$ store a public orthonormal basis of the row space of
  the dual block $I\times J'$. Its dimension is polylogarithmic.
  For a selected row $i$, the sibling intervals on its path,
  together with the diagonal coordinate, partition the support.
  First prepare its unit direction on just the diagonal and the
  first few axes of each such sibling, with amplitudes equal to
  the coordinates in these public bases. A loop over $d$ possible
  rows of controlled plane rotations costs $\widetilde O(d)$.
  Then expand each sibling basis by fixed rotations conditional on
  $i\in I$. The active siblings are disjoint. A basis of $r$
  vectors on $b$ axes takes $O(br)$ Givens rotations by thin QR,
  so the total is still $\widetilde O(d)$. Any required orientation
  sign can be absorbed in the stored coordinates. Apply the
  selected Majorana by conjugating a fixed axis and undoing this
  network. All controls and Pauli strings use reversible scans or
  partial-parity coordinates. The length flag uses one scan of
  the $d$ public lengths. A singleton needs only a sign and length.
* The displayed precision choices are polynomial-time uniform
  classically. The truncated Gram entries are rational with
  polynomial bit size. Exact rational $LDL^T$ elimination expresses
  the inverse transpose as row-scaled rational entries, so row
  space ranks and independent vectors can be found over the
  rationals. Orthogonalization uses at most polynomially many bits
  by the minor bounds for these rational matrices. The exact band
  frames, the ideal real sweeps and the final public change of
  basis can be computed separately to the same tolerance.
  The final completion uses only matrices bounded away from
  singularity. Comparing implementations to the exact band
  operations commutes no approximate projectors through another
  operation. Telescope on ideal intermediate states, budgeting for
  every controlled call, inverse and rotation.

There are $\widetilde O(p)$ band block calls and reflection calls.
Each uses at most $\widetilde O(p)$ public gates excluding the
oracle. The final public changes of axes on $\widetilde O(p)$
modes cost $\widetilde O(p^2)$ once. Supply the explicit spin in
partial-parity coordinates or use a maintained total parity for
its last axis, converting once at entry and exit. The reflection
oracle must operate in this encoding, or its cost must include the
conversions. The terminal projector reads the last cell directly.
This proves the stated overhead without unit-time indexed memory.

The [reference](../../../experiments/corner_swap.py) and
[tests](../../../tests/test_corner_swap.py) check the exact masses,
dual normalizations, repeated transfers and two reflections, including
a physical Clifford check of the conjugation and scratch cleanup.
They use dense small matrices and do not implement the isotype oracle.
