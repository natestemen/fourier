# A cost of moving one box in the balanced hit count

In the [hybrid hit problem](ferrers-hits.md) put $n=2m+1$,
$I=\{2,4,\ldots,2m\}$, $J=[m]$. The generator $H$ counts
$|I\cap gJ|$ on permutations. Write $H$ also for its action on
the hybrid code with one Young display and one physical column
word. On that word measure
$$
             A=\#\{u\in J:B_u=1\}.
$$
Extend each test for color one to a projector on its slot even
for invalid labels. Work, the display and shape flags are free
in this observable.

Shapes with just two columns already impose costs on **the
whole sum** over the cut. All bounds below allow arbitrary display
operations. They require the indicated accuracy including leakage.

* On the entire code, every Hermitian extension of $H$ has
  $\|[A,H_{\rm ext}]\|=\Omega(n^2)$. In a sum of terms changing
  $A$ by at most $s$, the sum of norms is $\Omega(n^2/s)$.
  The terms can read all the registers and use arbitrary controls.
* With [one-sided RMS error](frame-bridge.md#1-the-two-encodings)
  on the generator, a sum of genuinely $s$-site terms still
  needs total normalization
  $\Omega(n^{3/2}/(s^{3/2}\sqrt{\log n}))$. This statement
  requires locality of the reads as well as of the writes.
  A block encoding of a Hermitian generator with RMS error
  $o(\sqrt n)$ requires $\Omega(n)$ physical slot touches per
  access and normalization $\Omega(\sqrt n)$, even allowing
  global read controls.
* Even under the one-sided criterion for **unitaries**, splitting
  the phase into separately accurate time steps of length at most
  $\Delta\le 1/(300\sqrt m)$ costs $\Omega(m/\Delta)$
  physical slot touches for summable errors. In particular it
  costs $\Omega(m^2)$ at step length $O(1/m)$. This counts
  touches on an explicit word at each segment boundary.
* Directly approximating the parity by a polynomial in $H$
  needs degree at least $m-O(\sqrt m)$ for any fixed error
  below one, even under the one-sided criterion. Together
  with the cost per independent access, this gives a quadratic
  obstruction for repeated polynomial use of an exact block.

A single direct parity circuit is outside the segmented bound.
A gate acting on a compressed representation of the whole word
can change many physical occupancies. The estimates give no
gate count for such a representation. They also leave open
simulation in a different frame maintained across the steps.
In fact §6 gives a quasilinear change of frame for the entire
display cut-sign sector used in the commutator bounds.

## 1. Two columns and an extensive transition

Use diagrams specified by their transposes
$$
        \lambda'=(m+1,m),\qquad \tau'=(m+2,m-1),
        \qquad\mu'=(m+1,m-1)
$$
with trailing zeros dropped. On either bank use the isometry
into alternating column words, followed by sorting parity. For
the display this just specifies two vectors to test. The action
in unsigned coordinates is permutation of the slots times
global sign. The two code spaces in these coordinates are the
highest lines in each copy of spin $1/2$ and $3/2$, respectively,
by two-color Schur–Weyl duality.

**Choice of vectors.** Split the bank into its $m$-site cut
and the $m+1$ remaining sites. On the display use symmetric
tensors on each part. On the word we allow any integer
$1\le L\le m$ with $m-L$ even. Take the partial spin spaces
$L/2,(L+1)/2$ on the two parts and fix a common pair $\omega$
of multiplicity indices. In two-color coordinates each part
is a symmetric power of length $L,L+1$, respectively, times
$h=(m-L)/2$ determinant factors. Thus both parts start with
$h$ letters of each color. The display corresponds to $L=m$.

Let $a$ denote the number of ones in the first symmetric power,
using normalized symmetric weight vectors. In the source the
second power has $L+1-a$ ones. The unit source and target are
$$
 S_a=\frac{(-1)^a\sqrt{L+1-a}}{\sqrt{(L+1)(L+2)/2}},\qquad
 T=F_{12}^{\rm cut}S/\|F_{12}^{\rm cut}S\|,\qquad 0\le a\le L .
$$
Indeed the sum of the two raising operators kills $S$, since
$S_a\sqrt{(L-a)(a+1)}+S_{a+1}\sqrt{(a+1)(L+1-a)}=0$.
The cut raising commutes with total raising, giving the
other highest vector. Their weight spaces of highest vectors
are one-dimensional for each $\omega$ by this recurrence or
the two-spin rule. The target probabilities are proportional
to $a(L+1-a)(L+2-a)$. Summing gives
$$
 \|F_{12}^{\rm cut}S\|^2=\frac{L(L+3)}6,\qquad
 \mathbb E_S a=\frac L3,\qquad
 \mathbb E_T a=\frac{2L+3}5.                                  \tag{1}
$$
In the following write $s_{L\omega},t_{L\omega}$ for the
**two-bank** vectors obtained by pairing these word lines
with their respective display lines at $L=m$. In particular
$A=h+a$ on their word components.

**Hit amplitude.** On the source-to-target block only the
common predecessor $\mu$ contributes. The hook dimension ratios
in [the edge test](ferrers-hits.md#1-the-two-realizations-and-the-edge-test)
are
$$
        p_x=\frac{2}{3m},\qquad p_y=\frac{4}{3(m+3)} .
$$
On either bank the sum of changes of the exposed last box
$\lambda/\mu\to\tau/\mu$ has matrix element
$(-1)^{m-1}\sqrt{3/2}\,\|F_{12}^{\rm cut}S\|$.
To see this, project the **bare** change of color two to
one onto the two code spaces. Extraction of the source color
two gives exactly the common prefix with factor $\sqrt{2/3}$
on the matching branch and zero on the other branch. Extraction
of target color one has factor one on the matching branch.
All other target prefixes are orthogonal to the common prefix
by branching. These factors are the endpoint probabilities
of [the word calculation](ferrers-hits.md#2-what-a-visible-word-color-says-about-the-last-box)
under square roots. In unsigned coordinates the two extra
last-letter signs multiply to $(-1)^{m-1}$. Moving a site to
last contributes the same permutation sign on both sides, so
summing the bare changes really gives $F_{12}^{\rm cut}$.

Multiply the two matrix elements by $\sqrt{p_xp_y}$. The
signs cancel. Hence
$$
      \langle t_{L\omega}|H|s_{L\omega}\rangle
                         = b_L=\frac{\sqrt{2L(L+3)}}6 .          \tag{2}
$$
Moreover the entire $\tau$ component of $Hs_{L\omega}$ is
$b_L t_{L\omega}$ and the reverse $\lambda$ component is
$b_L s_{L\omega}$. Indeed $H$ commutes with both cut
subgroups on each bank. In these fixed shapes the chosen partial
spins have just the one coupling line on each bank. Equivariance
acts as identity on the matched multiplicity indices. The same
argument explains why one must use both directions of the
extension in the next calculation.

## 2. Normalization for any bandwidth-limited lift

Let $K$ be Hermitian, with error at most $\eta$ on both
tested vectors as a map into the ambient space. Since $A$
preserves shape, (1)–(2) imply
$$
 \left|\langle t_{L\omega}|[A,K]|s_{L\omega}\rangle
           - b_L\frac{L+9}{15}\right|\le L\eta .               \tag{3}
$$
Here one can subtract $m/2$ from $A$, as its centered norm on
either tested vector is at most $L/2$. The large commutator
comes from two effects together. The box move has a large
matrix element, and its two coupled states have different
means for a physical color count.

Take $L=m$. For an operator $V$ whose matrix elements change
$A$ by at most an integer $s$, one has
$\|[A,V]\|\le s\|V\|$. For $s=0$ this is immediate.
Otherwise use
$$
       A=\sum_{r=0}^{s-1}\left\lfloor (A+r)/s\right\rfloor .
$$
Each summand $B$ changes by at most one under $V$. Thus
$[B,V]$ equals the difference of the two conjugations of $V$
by $e^{\pm i\pi B/2}$ divided by $2i$. Consequently any
decomposition $K=\sum_j V_j$ of respective bandwidths $s_j$
satisfies
$$
        \sum_j s_j\|V_j\|
        \ \ge\ \frac{\sqrt{2m(m+3)}(m+9)}{90}-m\eta .           \tag{4}
$$
This even allows shape-dependent controls reading the whole
word. A product of gates has bandwidth at most the sum of
their bandwidths, including paths through invalid registers.
For example a block encoding of a Hermitian extension of $H$ with
normalization $\alpha$ and gates touching $q$ word slots
in total has $\alpha q=\Omega(n^2)$. The work-zero matrix
element has norm at most one and bandwidth at most $q$.
This is a bound on the cost parameter of a simulation paying
order $\alpha$ calls, without a claim that this many calls
are necessary.

The same argument detects a short phase on the full code.
Suppose $V$ approximates $e^{itH}$ with operator error
$\epsilon$ there and is unitary including work. Its adjoint
has the same guarantee in reverse by invariance of the code.
Take the imaginary Hermitian part of $e^{-itm/2}V$.
The corresponding code operator is $\sin(t(H-m/2))$,
within $|t|^3m^3/48$ of $t(H-m/2)$. Applying (3) gives
$$
 \|[A,V]\|\ge m^2|t|\left(\frac{\sqrt2}{90}
                    -\frac{(mt)^2}{48}\right)-m\epsilon .       \tag{5}
$$
At $t=\pi/(6m)$ the right side exceeds $m/210-m\epsilon$.

In particular short paths of ordinary one-site changes cannot
give a small-norm Hermitian lift on the entire code. A collective
spectral cap can increase the physical bandwidth. Equation (4)
then charges that bandwidth instead of treating a clipped row
as one local change.

## 3. Typical sectors and a local sum under averaged error

Now suppose the generator error is at most $\eta$ in the
one-sided RMS sense. This means for every input shape and unit
display vector the mean squared norm of the error over an
orthonormal basis of its word carrier is at most $\eta^2$.
Use all pairs $(L,\omega)$ in the range
$\sqrt m\le L\le 2\sqrt m$ of the correct parity, for
sufficiently large $m$. Their number is
$$
 D=\sum_L f(m,L)f(m+1,L+1),\qquad
 f(k,l)=\frac{l+1}{(k+l)/2+1}\binom{k}{(k-l)/2}.
$$
The formula for $f$ is the two-row hook dimension. Stirling's
formula gives each factor $\Theta(2^k/k)$ uniformly in this
range, so $D=\Theta(2^n/n^{3/2})$. This is a constant fraction
of both $d_\lambda$ and $d_\tau$. An overline denotes the
uniform average over these $D$ indices. Both tested families
therefore have RMS error $O(\eta)$, since the corresponding
display vector is fixed across the family. The proof of (3)
and Cauchy–Schwarz give
$$
  \left|\overline{\langle t_{L\omega}|[A,K]|s_{L\omega}\rangle}\right|
   \ge \frac{\sqrt2}{90}m-O(\sqrt m\,\eta).                     \tag{6}
$$

**What a few sites see.** For the next bound, a local term
of cost $c$ acts on at most $s$ specified physical word sites
and arbitrarily on the other bank and flags, with norm at most
$c$ before any input and output histogram restrictions.
We can allow such restrictions for free because they commute
with $A$ and hold at the two endpoints. Equivalently the
display matrix element between the two fixed lines in this
block must come from a local word operator of that norm.
This assumption excludes arbitrary control by other word letters.
Switching between signed and unsigned coordinates preserves it
on our binary words. Sorting parity there is a product of
one-site signs $(-1)^{u[ B_u=1]}$ times a histogram-dependent
sign, by counting inversions.

In the common unsigned binary tensor space write $S_b,T_b$
for the word vectors with $b=(L,\omega)$, omitting display
labels. For $z\in\{1,-1,i,-i\}$ form the uniform mixture
$\rho_z$ of $(S_b+z T_b)/\sqrt2$ over the family. These states are
orthonormal across the family and $\rho_z$ is invariant
under permutations within both cuts. Indeed the vectors
$S_b,T_b$ have the same multiplicity action, with the matching
fixed by cut raising. Thus $\rho_z\le I/D$.

If $X$ is Hermitian, traceless, supported on at most $s\le m$
word sites and has norm at most one, take $r=\lfloor m/s\rfloor$
disjoint translates $X_j$ under these permutations. For $u>0$,
Jensen's inequality followed by the disjoint product trace gives
$$
 e^{ur\operatorname{tr}(\rho_z X)}
 \le \operatorname{tr}\big(\rho_z e^{u\sum_j X_j}\big)
 \le (2^n/D)(\cosh u)^r
 \le (2^n/D)e^{ru^2/2}.
$$
The normalized trace of each exponential is at most $\cosh u$
by the chord bound on $[-1,1]$ and tracelessness. Optimize $u$
and repeat with $-X$. Polarizing over $z$ and taking Hermitian
and imaginary parts gives for any traceless operator $X$ on
those sites
$$
       |\overline{\langle T_b|X|S_b\rangle}|
         \le 4\|X\|\sqrt{2\log(2^n/D)/r}.
$$
Apply this to the commutator of $A$ with each local display
matrix element **before** the histogram restrictions.
That commutator is traceless with norm at most $s c$.
Thus (6) forces, for $\eta=o(\sqrt n)$,
$$
          \boxed{\displaystyle\sum_j c_j
            =\Omega\!\left(\frac{n^{3/2}}
              {s^{3/2}\sqrt{\log n}}\right)} .                  \tag{7}
$$
This rules out the desired normalization for a sum of terms of
polylogarithmic physical support even on typical word indices.
It does not apply this locality assumption to the spectrally
clipped rows.

## 4. Typical sectors also obstruct short independent steps

Consider unitaries $V_j$ intended to implement $e^{it_jH}$
with clean work on return, with one-sided RMS errors $\eta_j$.
For each segment the input convention is the original hybrid
code with clean work. Assume
$$
     \sum_j t_j=\pi,\qquad
     |t_j|\le\Delta\le 1/(300\sqrt m),\qquad
     \sum_j\eta_j=o(\sqrt m).
$$
Then the total number of word slots touched, counted separately
in each segment, is $\Omega(m/\Delta)$. In particular bounded
arity gates on explicit word slots incur at least this cost.

**Two centered norms.** Fix $L$ from the typical family. Take
the subspace on which the display transforms by sign within
each part of the cut, and the word has the two chosen partial
types (including all their multiplicities). This code subspace
is invariant under $H$. There
$$
       \|(H-m/2)\|\le L/2,\qquad
       \|(A-m/2)\big|_{\rm subspace}\|\le L/2.                   \tag{8}
$$
For the first bound, in the original permutation model twist
by global sign. Left cut invariance gives the subset module
indexed by $g^{-1}I$. In the level $|J\cap g^{-1}I|=a'$
the first part is the module of $a'$-subsets of $m$.
To contain the first partial spin $L/2$ it must have
$|a'-m/2|\le L/2$ by the weights of that spin.
For the second bound, the whole subset module is the
weight-$m$ space on binary tensors, so after untwisting only
shapes with at most two columns occur. In their unsigned word
realizations the same weight bound holds on the first part.
The second bound includes the component outside the code.

Use $U=e^{itH}$, $Z=A-m/2$ and the test vectors of §3.
The initial matrix element $\langle t_{L\omega}|Z|s_{L\omega}\rangle$
vanishes by shape. The derivative of
$\langle U t_{L\omega}|Z|U s_{L\omega}\rangle$ at time zero
is $i b_L(L+9)/15$ by (3). Its second derivative has magnitude
at most $L^3/2$ by (8), centering the generator and compressing
$Z$ to the invariant subspace. Consequently
$$
 \left|\overline{\langle U t_{L\omega}|Z|U s_{L\omega}\rangle}\right|
 \ge \frac{\sqrt2}{90}m |t|-2m^{3/2}t^2
 \ge \frac{m|t|}{120}.                                         \tag{9}
$$

**Untouched slots.** Let $R\subseteq J$ consist of $k$ slots
whose color-one projectors commute with every gate of a
segment $V$. Allow arbitrary invalid labels and workspace
during it. Put $Z_R=\sum_{u\in R}([B_u=1]-1/2)$, where $B_u$
in the indicator denotes the word letter. In the ideal
averaged matrix element permutation symmetry within $J$
replaces $Z_R$ by $(k/m)Z$. In the actual one $V$ commutes
with $Z_R$, so the matrix element vanishes exactly.

For either family $s_{L\omega},U t_{L\omega}$ the average
squared norm after $Z_R$ is $O(k)$. Indeed the word-slot
count distribution is exchangeable within $J$ after averaging
the multiplicities, also after $U$ by equivariance.
Conditioned on its total, the count in $R$ is hypergeometric
with variance at most $k/4$ and centered mean bounded by
$kL/(2m)$ by (8). The same norm estimate holds for
$V s_{L\omega}$ since $V$ commutes with $Z_R$.
Subtract the actual and ideal matrix elements, putting
$Z_R$ on $V s_{L\omega}$ and $U t_{L\omega}$ in the
respective error terms. Cauchy–Schwarz and (9) give
$$
                  k|t|/120\le O(\sqrt k\,\eta).
$$
In particular segments touching fewer than half the slots
of $J$ contribute only $O(\sum_j\eta_j/\sqrt m)=o(1)$
total absolute time. The remaining ones number at least
$(\pi-o(1))/\Delta$ and each touches at least $m/2$ slots.

This proof needs no accuracy guarantee for the inverses.
It allows arbitrary controls on slots that retain their
occupancy projector. A global routing operation touching
many slots is charged for those slots. The argument does
not require segments of a general circuit to realize
independent pieces of the desired evolution. It only bounds
methods which actually do so.

**A single block encoding.** Suppose the work-zero block of
a circuit is $K/\alpha$ with $K$ Hermitian and generator
error $\eta=o(\sqrt n)$ in the one-sided RMS criterion.
If the circuit leaves $R$ untouched then $[Z_R,K]=0$.
On the other hand, the ideal commutator in (6) with $Z_R$
in place of $A$ has mean at least $k\sqrt2/90$ by the same
symmetry. The RMS estimate for $Z_R$ above, now used on both
families at time zero, bounds the difference of the two
commutator means by $O(\sqrt{k}\,\eta)$. Hence $k=O(\eta^2)$.
Moreover $\alpha\ge\|K\|=\Omega(\sqrt n)$ by averaging (2)
and applying the RMS error bound. This holds also for a scalar
shift of $H$, since (2) is off diagonal. A simulation paying
$\Omega(\alpha)$ calls to such an explicit word circuit thus
costs $\Omega(n^{3/2})$ slot touches, even with arbitrary
reads and no restriction to sums of local terms. This leaves
open using fewer calls or factoring a global change of basis
out of the repeated access.

## 5. Parity itself travels almost the maximum number of boxes

An approximation to $e^{i\pi H}$ need only work on a special
input distribution in the one-sided criterion. Even then it
cannot be a low-degree polynomial in the generator. Here a
single one-dimensional input shape suffices.

Start in the trivial irrep, the uniform state on permutations.
After the parity phase this is, in the subset module indexed
by $R=g^{-1}I$ on the word side, the unit vector
$$
         v=\binom{n}{m}^{-1/2}\sum_{|R|=m}(-1)^{|R\cap J|}|R\rangle .
$$
Only shapes $(n-r,r)$ for $0\le r\le m$ occur. Write $r$
also for the random second row length upon measuring this state.
There is an exact identity
$$
              \mathbb E_v (m+1-r)^2=\frac{(m+1)^2}{n}.           \tag{10}
$$
Indeed raise the subset size from $m$ to $m+1$ by adding
one element with coefficient one in all possible ways.
The squared singular value on shape $(n-r,r)$ is
$(m+1-r)^2$ by spin $n/2-r$ at weight $-1/2$.
On the other hand the new coefficient at $S$ is the old
normalization times
$(-1)^{|S\cap J|}\sum_{i\in S}(-1)^{[i\in J]}$.
The two middle binomial coefficients are equal, so the
squared norm is the expected square of that sum for a
uniform $(m+1)$-subset. The signs on the population sum to
one, hence two distinct samples have expected product
$(1-n)/(n(n-1))=-1/n$. This gives
$(m+1)-(m+1)m/n$, proving (10).

By the one-box action of $H$, a polynomial of degree $d$
applied to the trivial input leaves at most $d$ cells
outside the first row. More generally the same holds for
any sequence of shape-preserving operations and $d$ one-box
steps, provided the displacement restriction holds on every
reachable branch, including auxiliary states. Its squared
error on this input for $d\le m$ is therefore at least
$$
          \Pr_v(r>d)\ \ge\
             1-\frac{(m+1)^2}{n(m+1-d)^2}.                      \tag{11}
$$
The one-sided RMS condition tests this input with full weight.
No bound on polynomial values away from the spectrum was used.

In particular suppose the work-zero output is a polynomial
in an exact Hermitian block for a scalar shift and rescaling
of $H$, with degree at most the number of calls. Then fixed
error below one requires $\Omega(n)$ calls by (11).
If each call runs the standalone access circuit on physical
words, §4 gives $\Omega(n^2)$ total slot touches, independent
of the scale of the block. This combination requires exact
generator action for the polynomial argument. It makes no
claim about a different effective generator, combining the
calls before implementation, or a direct change of basis.

## 6. All the commutator witnesses admit a direct quasilinear phase

There is also a constructive escape from the lower bounds.
Restrict just the display to transform by sign under
$S_I\times S_{I^c}$. This is the whole invariant subspace
used for (8), now allowing **every** word type and multiplicity.
It includes the two shapes and every tested vector of §§1–4.
For any time $t$ the hit phase in this sector costs
$\widetilde O(n)$ bounded-arity gates, with polylogarithms
in $n$ and inverse error. A pair of qubit Schur transforms
lets the state stay in physical subset coordinates throughout
the evolution.

**The desired change of basis.** The isometry from $m$-subsets
to this sector sends a subset $R$ to
$$
      \frac1{\sqrt{m!(m+1)!}}\sum_{g:\,gR=I}
                       \operatorname{sgn}(g)|g\rangle .
$$
It takes the diagonal phase $e^{it|J\cap R|}$ to the desired
phase. Its inverse on the hybrid code can be implemented as follows.
Fix a transposed shape $\nu=\lambda'=(n-r,r)$.
Twist the display by sign, sending $P$ to $P^\top$ with
the parity of the entry permutation from column reading.
This conversion follows immediately from the Young adjacent
swap rule, since transposing reverses content differences.
On the word, undo sorting parity and apply the ordinary qubit
Schur transform. This yields the same transposition convention
on $Q$, with a spin label $n/2-r$ and highest magnetic weight.
Indeed the sorted word coefficient on column reading is
positive, fixing the intertwiner. We use the real coupling
convention with positive coefficient on adding a color two
to the second row. For a step from spin $j$ at weight $z$
the amplitudes into spins $j+1/2,j-1/2$ are
$$
 \frac{(\sqrt{j+z+1},-\sqrt{j-z})}{\sqrt{2j+1}}
 \quad\text{on color one},\qquad
 \frac{(\sqrt{j-z+1},\sqrt{j+z})}{\sqrt{2j+1}}
 \quad\text{on color two}.
$$
These give the positive Young swap off-diagonal by coupling
two successive letters, and positive sorted coefficients.
The Schur circuit iterates these two-dimensional rotations,
keeping the spin path and updating the magnetic weight.

Write $K_r$ for the corresponding embedding of the
$\nu$ tableau space into binary words of weight $m$ (ones
on the subset), by inverse Schur at magnetic weight $-1/2$.
Let $N=\binom nm$ and $d=d_\nu$. For a cut $C$ of size $m$
define the unit vector
$$
                 p_C=\sqrt{N/d}\,K_r^\dagger |C\rangle .
$$
Its norm follows from permutation symmetry and the trace of
the projector. The signed subset isometry above sends
$K_r q$ to $p_I\otimes q$ in the two transposed tableau
registers. To verify this, compare amplitudes on each $g$.
After removing $\operatorname{sgn}(g)$ from both sides,
the subset amplitude is
$\sqrt{N/n!}\langle I|K_r\rho_\nu(g)|q\rangle$.
This equals $\sqrt{d/n!}\langle p_I|\rho_\nu(g)|q\rangle$,
the Fourier normalization. In particular there is no unknown
relative phase between shapes.

**Erasing the display.** Prepare $p_I$ conditional on $r$.
For the contiguous cut $C=[m]$, start with the fixed
Schur input word $1^m2^{m+1}$. At prefix length $k\ge m$
the probability of its second row being $b$ is
$$
       w_k(b)=\frac{\binom{k}{b}-\binom{k}{b-1}}{\binom{k}{m}},
       \qquad 0\le b\le \min(k-m,m) ,
$$
by the same trace argument on that prefix. Use zero outside
the range and take the lower binomial to be zero at $b=0$.
All amplitudes along this sorted path are positive. Given
second row $b$ at length $k>m$, coherently choose the previous
second row $a=b$ or $b-1$ with probabilities
$$
      \frac{w_{k-1}(a)}{w_k(b)}
      \left|\mathrm{CG}_{a\to b}\right|^2 .
$$
Here the displayed color-two rotation has
$j=(k-1)/2-a$, $z=m-(k-1)/2$. Starting at $b=r$,
the ratios telescope to the conditional law of the entire
path. Ratios of neighboring binomials reduce to products of
a constant number of small integers, so every controlled
rotation uses only polylogarithmic arithmetic. The prefix of
length $m$ is forced. This prepares $p_C$.
To move the cut, apply inverse Schur at weight $m$, permute
the physical qubits by a fixed permutation taking $C$ to $I$,
and apply Schur again. Equivariance gives $p_I$.

Reverse that preparation to erase the display. Erase redundant
shape labels against the remaining tableau, replace the highest
magnetic weight by $-1/2$, and apply inverse Schur on the
word. This gives exactly the subset state. Count, phase, and
reverse the change of basis. All coherent labels can be
recomputed from the spin path when needed. The transpose
and parity on the display use reversible sorting, and every
Schur pass or path preparation uses $O(n)$ controlled rotations
on logarithmic-size data. Taking inverse-polynomial accuracy
in $n$ and the requested inverse error per step suffices by
the sum of gate errors. No generic preparation of a projected
display in the presence of additional coupling multiplicities
is implied by this single-line construction.

## 7. Checks

The [reference](../../../experiments/ferrers_norm.py) and
[tests](../../../tests/test_ferrers_norm.py) verify (1)
through $L=99$, build physical signed words with determinant
pairs, and compare (2) in both directions to common-prefix
tableau transfers at $(m,L)=(1,1),(2,2),(3,1),(3,3)$.
They independently use the permutation hit count at $n=3,5$
to check the commutator, short phase and parity shape moment,
and check partial spin multiplicity sums through $m=29$.
At $n=3,5$ the spin-path implementation of the signed subset
frame agrees with the direct permutation isometry on all
subsets, including relative phases across shapes.
