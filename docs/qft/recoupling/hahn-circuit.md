# A coherent circuit for the rectangular Hahn factor

15 December 2026. This note identifies the one-row
[crossed block](square-recoupling.md) including its sign, and
implements the one-particle matrix and its exterior powers. The
higher-rank identification requires the separate
[rectangular calculation](crossed-hahn.md).
The circuits here take sorted subsets as input and output. Any further
phases of the representation embeddings must be accounted for in the
boundary convention.

There are two gate bounds. A recent SU(2) transform gives a
polylogarithmic single-particle cost. An elementary construction below
gives a linear cost in the number of modes, up to logs. Even the latter
suffices for a near-linear gate count in the number of letters of
the rectangular sector. Neither result solves the general crossed
transform.

## 1. Converting the hypergeometric weight into an integer Hahn transform

Take nonnegative widths $r,s,a,b$ with $r+b=s+a$ and a common
height $p\ge1$. Define
$$
 \begin{aligned}
 A &= r+p-1,\quad B=s+p-1,\quad C=a-r,\quad F=b+p-1=B+C,\\
 h &= \min(r,s,a,b),\quad N=h+p-1,\quad u=\max(0,-C),\\
 D &= |C|,\qquad E=|r-s|.
 \end{aligned}
$$
The one-particle nodes are $x=u+t$ for $0\le t\le N$.
For the other geometry $R=S=(r^p)$, $\alpha=\beta=(b^{p+e})$
of [the rectangular calculation, §5](crossed-spectral.md),
use the effective widths $(r,r+e,b,b+e)$ in the present formula.
This gives $h=\min(r,b)$, $D=|r-b|$ and $E=e$. The bound using
$ph$ in §5 remains valid because $ph\le pr+(p+e)b$.

The weight, before normalizing, is
$$
 w_x=\binom Ax\binom F{B-x}
   =\frac{A!F!}{x!(A-x)!(B-x)!(C+x)!}.
$$
Write $H_{y,t}=\sqrt{w_{u+t}}\,P_y(t)$ for the orthonormal
polynomial of degree $y=0,\ldots,N$ with positive leading
coefficient. Thus $H_{0,t}>0$ and $H_{y,N}>0$.

The useful equality with the ordinary **nonnegative parameter**
Hahn polynomials is
$$
 \boxed{\displaystyle
 H_{y,t}=(-1)^{t+y}\widehat Q_{N-y}(t;D,E,N).}                \tag{1}
$$
Here $Q_\ell={}_3 F_2(-\ell,\ell+D+E+1,-t;D+1,-N;1)$, with
the finite orthonormal function $\widehat Q_\ell$ including
the square root of its own weight
$\binom{D+t}t\binom{E+N-t}{N-t}$. The two polynomial weights
are different. Reversing the degree and applying both signs
allows one to use positive integer parameters without any
continuation to negative ones.

For a direct proof let $v(t)$ be the Hahn weight just displayed.
The four factorials in $w_{u+t}$ have arguments
$t,D+t,N-t,E+N-t$ in some order. Hence
$\sqrt{w_{u+t}v(t)}$ is a positive constant times $\binom Nt$.
Taking the inner product of the proposed row $y$ with
$\sqrt{w_{u+t}}\,f(t)$ for $\deg f<y$ gives zero by the
alternating binomial sum, since $\deg(Q_{N-y} f)<N$.
The proposed rows are orthonormal. Starting at $y=N$ and
descending, each is therefore the required polynomial row up
to sign. At $t=0$ the sign is $(-1)^y$ since $Q_{N-y}(0)=1$,
as required for positive leading coefficient.

For the spin interpretation set $j_1=A/2$, $j_2=F/2$, $m_1=x-A/2$,
$m_2=B-x-F/2$ and $M=m_1+m_2=(s-a)/2$. Let
$J=(A+F)/2-y$. The Clebsch–Gordan coefficient in the
Condon–Shortley convention, with $m_1$ maximal giving positive
sign, is the right-hand side by
[Prakash, Sureshbabu, Buts and Chakrabarti, Proposition 7.8](https://arxiv.org/html/2612.17727v1#S7.SS3).
In fact $J_{\min}=(D+E)/2$, $J-J_{\min}=N-y$, the two endpoint
parameters are $D,E$ and the position is $t$. The same block
is obtained using
$$
 j'_1=(N+D+E)/2,\quad j'_2=N/2,\quad
 M'=(D-E)/2,\quad m'_2=N/2-t,\quad m'_1=M'-m'_2 .
                                                               \tag{2}
$$
These spins ensure that the second spin has exactly $N$ half-spin
constituents even when one of the outside widths is very large.

An elementary degree check is useful. Conjugate the matrix
of total spin squared minus $J_{\max}(J_{\max}+1)I$ by the
positive vector $\sqrt{w_x}$, dividing on the left. The result is
$$
 (A-x)(B-x)\,[f(x+1)-f(x)]
       +x(C+x)\,[f(x-1)-f(x)] .
$$
The off-diagonal factors follow by the spin raising and lowering
rules. The vector at maximal total spin is the uniform Dicke state
grouped by the two blocks, with exactly these positive amplitudes
after normalization, so the row sums vanish. Applied to $x^y$ the
display has degree at most $y$ and leading coefficient
$-y(A+F+1-y)$. These are the distinct spin eigenvalue differences.
Hence the CG functions divided by $\sqrt{w_x}$ are precisely the
orthogonal polynomials in increasing degree. Positivity at the
right endpoint fixes the same sign as positive leading coefficient,
since all their roots are inside the support interval for positive
degree. For $N=0$ the matrix is $(1)$.

## 2. One-row crossed block, including the phase

Let $p=1$, $m=r+b=s+a$. All four inner labels are rows of
lengths $x,r-x,s-x,a-r+x$ in the order
$\kappa,\xi,\eta,\omega$. The output is $T=(m-y,y)$.
Use the positive invariant vectors for row-by-row Pieri
restriction in the orthogonal Young gauge. The crossed block
(4) of [the recoupling note](square-recoupling.md) is
**exactly** $H_{y,x-u}$.

In the $m$-qubit weight space with $s$ up spins, the permutation
representation has one copy of each compatible $[T]$, by
Schur–Weyl duality. For $q=r,s$ let $v_q$ be the unit invariant
in $[T]$ for the first $q$ and last $m-q$ letters, positive
on all its allowed tableau orders. The word with its $s$ up
spins first has $[T]$ projection
$\sqrt{d_T/\binom ms}\,v_s$ up to phase, since all words
are permuted transitively and the squared projections sum to
$d_T$. Choose the overall phase positive.

A word with $x$ up spins in the first $r$ has overlap with
$v_r$ equal to
$$
       \sqrt{d_T/\binom ms}\,W ,
$$
where $W$ is the ordinary overlap in the recoupling note.
The direction of the canonical block permutation is inverted
when transporting $v_s$ to the word. In real coordinates the
transpose has the same scalar overlap with $v_r$. The result is
independent of the choice of word in that double coset.

The unit vector on the same line can be made by coupling the two
symmetric qubit powers of sizes $r$ and $b$ to spin $m/2-y$.
Its overlap with that word is
$$
        \frac{C^{m/2-y,M}_{r/2,x-r/2;\ b/2,s-x-b/2}}
             {\sqrt{\binom rx\binom b{s-x}}}.
$$
The two line vectors agree in sign. At $x=\min(r,s)$ one can
take the original word with its up spins first. Its projection
onto $v_r$ is positive since the two Pieri vectors have
nonnegative entries and both contain the row-reading tableau
($m-y\ge\max(r,s)$). The CG coefficient is positive at the
same endpoint. Equating the overlaps supplies exactly the
squared scale $d_T\binom rx\binom b{s-x}/\binom ms$ multiplying
$W^2$ in the crossed formula, with signs preserved.

## 3. The fast implementation from the SU(2) preprint

[Theorems 7.6 and 7.9](https://arxiv.org/html/2612.17727v1#S7.SS2)
of Prakash et al. give the Hahn and CG maps in
$\operatorname{poly}(\log(B_{\rm cap}+1),\log(1/\delta))$
gates for a common cutoff $B_{\rm cap}\ge A+F$ and clean
error $\delta$. In particular Algorithm 4 retains the three
integer parameters in registers. The error convention in
[§5, Eq. (5.1) and Lemma 5.2](https://arxiv.org/html/2612.17727v1#S5)
is operator norm with zero work on the ideal output, stable
under a reference. This is a result of the cited preprint.
The underlying oscillator and coordinate circuits have not
been independently compiled here.

Compute $t=x-u$ and $D,E,N$ in reversible integer arithmetic.
Phase by $(-1)^t$, run the Hahn analysis circuit taking $t$ to
$\ell$, replace $\ell$ by $y=N-\ell$, phase by $(-1)^y$, and
uncompute the parameters from the preserved widths. All offsets,
integer comparisons and phase parities cost polylogarithmically.
Equivalently use one CG transform with (2). The direct-sum
statement matters. Enumerating potential parameter values would
lose the bound. Synthesizing the elementary controlled rotations
to inverse-polynomially smaller tolerance preserves polylogarithmic
cost, including relative branch phases.

## 4. Independent linear-cost construction

This direct derivation uses the half-spin idea in
[Prakash et al., §3.2](https://arxiv.org/html/2610.03581v1#S3.SS2).
It avoids the oscillator circuit and needs no table of high-degree
polynomial values. Use (2) and write $j=j'_1$. Store doubled
spins and magnetic weights as integers.

1. Convert $t$ reversibly to $m'_1$ and a counter of $t$ down
   spins. Emit the $N$-spin Dicke state with $t$ down spins by
   consecutive qubits with down probability equal to remaining
   count divided by remaining slots. Decrement the count on a
   down spin. The counter ends at zero.
2. Couple the emitted half-spins in order to the running spin.
   With previous spin $K$ and **new** weight $m$, use rows
   $K+1/2,K-1/2$ and columns up, down. The two-level operation is
   $$
       \begin{pmatrix}c&s\\-s&c\end{pmatrix},\qquad
       c^2=\frac{K+m+1/2}{2K+1},\qquad s=\sqrt{1-c^2}.
   $$
   Compute $m$ by adding the half-spin weight before the rotation.
   The old qubit now gives the up or down step in the total spin.
   Update $K$ using that bit. The final weight is $M'$ and
   clears against the margins. Retain the endpoint $J$ and the
   path bits.
3. Given $J_N=J$, prepare a path backwards by drawing
   $J_{i-1}=J_i-1/2$ with probability
   $$
       P_i=\frac{(J_i+i/2-j)(J_i+i/2+j+1)}{i(2J_i+1)}
                                                               \tag{3}
   $$
   and $J_{i-1}=J_i+1/2$ with probability $1-P_i$, both
   amplitudes positive. The running endpoint always reaches
   $J_0=j$ and clears against the controls. Use the **inverse**
   of this preparation on the path from step 2, controlled on
   the retained $J$. Finally replace $J$ by $y=j+N/2-J$.

For (3), in the branch with the first $i$ qubits symmetric, their
joint spin is $i/2$. Adding the previous carrier gives spin $J_i$.
The projection of any one constituent spin vector onto the
symmetric subspace equals the total constituent vector divided by
$i$. Hence the expectation of $(\mathbf J_i-\mathbf s_i)^2$ is
$$
 J_i(J_i+1)+3/4-
 \frac{J_i(J_i+1)+(i/2)(i/2+1)-j(j+1)}i .
$$
The two possible eigenvalues are those of spins $J_i\pm1/2$.
Solving for the lower spin gives (3). The earlier $i-1$ qubits
remain symmetric, and Schur's lemma makes each amplitude
independent of the magnetic weight. This recursively determines
the entire normalized conditional path.

To check signs, test at highest weight $J_i$ with initial carrier
weight $j$. The conditioned symmetric-qubit coefficients are
positive for either possible last spin by the maximal-first-weight
CG convention and the Dicke amplitudes. For a down last spin,
the previous weight is $J_i+1/2$. Only the upper previous spin
can contribute and its last-step coefficient is positive. For an
up last spin, the upper previous spin's last-step coefficient is
negative and the lower previous spin's coefficient positive.
The lower channel must therefore also have positive amplitude
when present. The endpoint cases omit the forbidden term.
This proves the path erasure without a measurement or a
normalization depending on $J$.

Only $O(N)$ two-level operations and arithmetic updates are needed.
Each angle is determined by rational squared amplitudes in $[0,1]$
with $O(\log(B_{\rm cap}+1))$ bits in numerator and denominator.
For a target tolerance $\delta$, reserve
$O(\log((B_{\rm cap}+2)/\delta))$ bits of precision with a
sufficient constant factor. Compute the smaller amplitude by
integer square roots and the angle by the half-angle arctangent
series on a compact interval inside $(-1,1)$, swapping sine and
cosine as needed. The endpoint probabilities zero and one are
handled by exact signed permutations. Reverse the angle calculation
before changing its controls. Out-of-promise arguments have fixed
bounded defaults. Distribute error over the $3N$ rotations and
their syntheses by telescoping, using a common public cap for
variable $N$. Masks suppress inactive stages. Total bounded-arity
cost is $\widetilde O(N+1)$ at the public cap. There is no
amplification, postselection or division by a small success amplitude.

## 5. Exterior powers and aspect ratios

Let $L=N+1=p+h$. In increasing, zero-based site order the
target is $\det H[Y,X]$ on subsets of size $p$. Convert sorted
lists to antisymmetric registers by the
[reversible wedge circuit](../compiler/exterior-wedge-compiler.md), apply a
separate single-particle circuit to every active register, and
undo the antisymmetrizer. For ideal single-particle circuits the
state before decoding is exactly antisymmetric, so this is a
clean determinant transform. For a public capacity $P$ on the
particle count, give each call error $\epsilon/(4P)$ and assign
the remaining tolerance to the two wedge conversions and basis
relabelings. The total operator error, including leakage into work,
is at most $\epsilon$ by a hybrid bound. The gate count using
§3 is $\widetilde O(P)$ on list inputs, even if the lattice
itself is long. Reading an occupation bitmap costs
$\widetilde O(L)$ separately.

For §4 one can reduce the degree to $v=\min(p,h)$. Positive
leading coefficients and the Vandermonde determinant give
$\det H=+1$. Jacobi's complementary-minor identity then reads
$$
     \det H[Y,X]=(-1)^{\sum X+\sum Y}\det H[Y^c,X^c].
$$
The two parities can be applied on the two sides of the circuit.
Complementation costs $\widetilde O(L)$ by sorted joins.
When $h=0$ the entire exterior block is the scalar $+1$ in this
order. Otherwise $vL\le 2ph$ and $L\le ph+1$.
Consequently the elementary cascade, including the conversions,
uses $\widetilde O(ph+1)$ gates, at most near-linear in the
ambient number $p(r+b)$ of letters. Any row or column reversal
of a subset of size $p$ contributes the usual ordering parity.

For variable rectangle dimensions at a fixed public letter cap
$m$, one must avoid paying the product of independent worst-case
caps. Bin $L$ by powers of two $U$ with $U/2<L\le U$. In each
bin use a public capacity $\min(U,\lceil4m/U\rceil)$ for $v$
since $vL\le 2m$. Each masked bin therefore costs
$\widetilde O(m)$, with only logarithmically many bins for
nonempty widths. The $h=0$ branch bypasses the particle circuit.
The routing to and from the fixed slots can scan $O(m)$ bits
up to log factors. Compute the bin and choice of complement
from the unchanged margins, then erase them after the inverse
routing. When all widths vanish use the unique empty coupling.

## 6. Checks

The [reference](../../../experiments/hahn_circuit.py) evaluates (1) by
rational terminating sums. A separate calculation enumerates
the coherent Dicke paths, half-spin moves and conditional decoder.
It compares the entire pre-decoding isometry to the ideal output
encoded through the decoder, including with rounded rotations.
It does not simulate the high-dimensional oscillator circuit.

The [tests](../../../tests/test_hahn_circuit.py) cover all 285 one-row
margin choices through eight letters, comparison to the actual
symmetric-group recoupling, unbalanced and zero widths, large
parameter offsets, workspace leakage, and complementary minors
in every degree on seven sites. For $(r,s,a,b,p)=(5,4,3,2,3)$
the observed full isometry error is $2.82\cdot10^{-16}$ with
floating-point angles and $1.05\cdot10^{-6}$ with the reference
angle grid of spacing $2^{-20}$. The finite-precision calculation
tests the rotations, without Clifford+T synthesis.
