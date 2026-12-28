# Local transforms and permutation encoding

These notes collect calculations used in the [Young QFT project](docs/qft/README.md).
The section numbers preserve links from the circuit and routing notes.
For the full gate and qubit bounds see the [batched transform](docs/qft/hexagon/main.tex).
The [lower bounds](docs/qft/reductions/modular-lower.tex) are stated separately.

## 10. General balanced overlap encoding: why the total can be near-linear

### 10.1 A logarithmic bound from the sign pattern

Write x for descending addable contents, y for removable contents:

\[
x_0>y_0>x_1>\cdots>y_{k-2}>x_{k-1},\qquad
A_{i0}=\alpha_i,\quad A_{i,j+1}=\frac{\alpha_i\beta_j}{x_i-y_j},
\]

where α and β are positive. Set B=|A| entrywise, d=ceil(log₂ k), and
Q=A diag(−1,1,…,1). All strict-upper entries of Q are nonnegative; all
strict-lower entries are nonpositive. Pad to a power of two if necessary.
At each of d binary splitting levels, the signed off-diagonal part is a
direct sum of sibling blocks

\[
 \begin{pmatrix}0&Q_{LR}\\-Q_{RL}&0\end{pmatrix}.
\]

Each block has norm max(‖Q_LR‖,‖Q_RL‖)≤1, since Q is orthogonal. Every
off-diagonal position belongs to exactly one level. The absolute diagonal
has norm at most one. The triangle inequality therefore proves

\[
 \boxed{\|B\|_2\le d+1.}
\]

This bound is uniform over diagrams, not an empirical low-rank assumption.
It also holds for identity-padded matrices. It does not say that every
unweighted row sum is O(log k); row sums can be larger, which is why the
next balancing step matters.

### 10.2 Positive balancing without solving an eigenproblem

Set C=d+1, λ=2C, H=[[0,B],[Bᵀ,0]] and

\[
 v=\sum_{t=0}^{T}(H/\lambda)^t\mathbf1,
 \qquad T=\left\lceil\log_2(2\sqrt{2k})\right\rceil.
\]

All entries of v are at least one, and ‖v‖₂≤2√(2k). Since ‖H/λ‖≤1/2,
the omitted next term has every entry at most 1/2. Thus
Hv/λ=v−1+(H/λ)^(T+1)1≤v. Split v=(l,r). Then

\[
 Br\le\lambda l,\qquad B^T l\le\lambda r.
\]

Only O(log k) products by B and Bᵀ are required. They do **not** require
forming B: the tail is a positive inverse-distance kernel 1/|x−y| with
diagonal weights, plus the constant column.

### 10.3 Overlap, amplification, and clean output

Choose m=ceil(πλ/2) and μ=csc(π/(4m+2)). Then μ≥2λ=O(log k).
Prepare two isometries in a shared larger register:

\[
 P|i\rangle=\sum_j\sqrt{B_{ij}r_j/(\mu l_i)}|i,j,g\rangle
       +\text{row-private padding},
\]
\[
 Q|j\rangle=\sum_i\operatorname{sgn}(A_{ij})
       \sqrt{B_{ij}l_i/(\mu r_j)}|i,j,g\rangle
       +\text{column-private padding}.
\]

The padding probabilities are at least 1/2. The row-padding and
column-padding spaces must be orthogonal. The positive scaling ratios
cancel in each overlap, giving P†Q=A/μ. With R_P=2PP†−I and similarly R_Q,

\[
 (-R_QR_P)^m Q=P A.
\]

Apply inverse P preparation last. This implements A with clean auxiliary
registers in ideal arithmetic, with no measurement or postselection. Keep
the displayed minus sign: omitting a diagram-controlled global phase is
not harmless. The amplification identity is the standard oblivious
amplification mechanism, not a new claim about ordinary Grover search.

Each preparation costs O(k) bounded-precision scalar operations and tree
rotations: retrieve the source-index data with one O(k) scan, then traverse
the other k coefficient registers at fixed positions. Build a binary
probability-sum tree, perform its rotations, and reverse the tree
arithmetic. The source index is preserved, enabling this cleanup even
after the target index is in superposition. There is no O(1) QRAM lookup.
Repeating O(log k) times gives O(k log k) tree rotations; reversible
coefficient arithmetic, binary controls and gate synthesis add logarithmic
factors. These are rotations on an enlarged register, not k-coordinate
Givens rotations. Generating the angle associated with a *coherent*
source index does not mean materializing k different classical angle lists.

The weighted square-root-entry embedding has a clear antecedent in
[Childs, §2, equations (4)–(5)](https://arxiv.org/html/0810.0312v3#S2).
The clean amplification identity is supported by
[Berry et al., Lemma 3.6](https://arxiv.org/html/1312.1414v2#S3).
Here the finite positive Neumann sum supplies adequate scaling vectors
without assuming a Perron eigenvector oracle.

### 10.4 Computing the weights and balancing vectors

Place charges −1 at x nodes and +1 at y nodes. The self-excluded logarithmic
potential Σ_s q_s log|t−s| equals log α_i² at x_i and −log β_j² at y_j.
Use dyadic boxes of widths 1,2,4,… above span L. Interaction lists contain
at most three boxes per target per level, with radius/distance≤1/3.
For n=2k−1 nodes and p terms, log-series truncation is bounded by
3n·3^(−p−1)/(2(p+1)). Moments and evaluations cost O(kp log(2L)).
Integer nearest neighbors have log distance zero, and self terms are
excluded; no singular kernel is evaluated.

The same boxes evaluate Σ q_s/|t−s|. The inverse-distance expansion is a
geometric series; for positive charges its relative truncation error is
at most 3^(−p−1). Adjacent unit-distance contributions are included exactly.
Consequently the O(log k) balancing products are also near-linear. The
implementation uses a conservative absolute truncation budget instead.

The floating reference uses dictionaries for box lookup. A coherent
implementation instead uses fixed, padded records: compute segmented box
moments on sorted nodes, produce at most three queries per target, sort
source/query records by box ID with a fixed sorting network, broadcast
moments within equal-key runs, and reverse the sorting. Keep and eventually
erase comparison bits and scan history. O(k log² k) compare/exchange steps
per level add logarithmic overhead, not a QRAM assumption. Copying a
computed basis-encoded value is coherent copying of a classical function,
not cloning an arbitrary quantum state.

`experiments/reversible_join_probe.py` verifies this lookup schedule on
basis-encoded records: sort, scan, unsort, copy fixed original query slots,
sort, reverse scan, unsort. Its four fixed bitonic passes use O(k log² k)
comparators and restore all records, carry history and swap bits. Payload
width is explicit. This is reversible-logic verification, not a compiled
quantum implementation or independent proof of gate-synthesis phases.

All weights, scaling vectors and preprocessing history are functions of
the unchanged diagram register. Reverse preprocessing after applying A.
The input diagram can therefore remain in superposition throughout. For
varying k or L, use global maxima, validity flags, identity padding and
one common μ/m; never use branch-dependent classical circuit lengths.

### 10.5 Precision and current validation limits

For unit-separated integer contents, α_i≥1/L and 1≤β_j≤L. The first
bound follows by telescoping the interlaced product for α_i²; the second
follows from β_j^(−2)=Σ_i α_i²/(x_i−y_j)². Hence every nonzero matrix
entry is at least 1/L². Together with 1≤l_i,r_j≤2√(2k), this excludes
exponentially tiny nonzero probabilities at fixed input bit length.

Finite stored l,r cancel **exactly** in the overlap. They need only preserve
the padding inequalities. An absolute vector error ≤0.01/√k suffices with
the factor-two slack. A conservative coefficient target is relative error
η=O(min{1/k², ε/[k log(2k)]}); the first term controls balancing error.
Each positive subtree sum then has relative error O(η), and each angle
2 atan2(√right,√left) changes by O(η), even for unbalanced branches.
Telescoping O(k log k) such rotations bounds the full output/garbage error.
Exact zero leaves in padded sectors bypass 0/0. Budget scalar rounding and
rotation synthesis separately. Compare the approximate circuit with an
ideal one using exact A and the **same stored** l,r; do not claim that a
nonorthogonal approximation to A is amplified exactly.

The denominator count in [§13.5](#135-closing-the-finite-precision-core)
gives P=poly(log k,log L,log(1/ε)) working bits.
Including fixed sorting,
elementary-function evaluation and the retained reversible tape gives
k·poly(log k,log L,log(1/ε)) gates and work qubits. This is the derived
resource architecture; explicit fault-tolerant constants and a certified
finite-precision implementation remain to be supplied.

Implemented checks: `experiments/log_weight_multipole.py` tests both
potentials, positive matvecs, and balancing without constructing A;
`experiments/coherent_overlap_encoding.py` independently tests the dense
isometries, coherent amplification, relative phases, and failure norms.
Combined end-to-end tests compare against the independent content formula,
including random integer gaps and gaps spanning many scales. The dense
overlap test is O(k³) storage; it verifies the identity and is **not** the
claimed quantum implementation. Floating numerical agreement does not
certify the finite-arithmetic error bound.

## 13.2 A canonical compact shape register

For a public outer induction size M, let D=floor(sqrt(M)). If λ has d
diagonal boxes, store d and its Frobenius coordinates

\[
 a_i=\lambda_i-i,\qquad b_i=\lambda'_i-i,\qquad 1\le i\le d.
\]

They count boxes right of and below each diagonal box. Since d²≤|λ|≤M,
both arrays fit D slots. Active entries are strictly decreasing nonnegative
integers; inactive slots are zero. Each word has O(log(M+1)) bits.
This is canonical, not a history-dependent cache.

For any row r, a fixed scan gives

\[
 \lambda_r=\begin{cases}a_r+r,&r\le d,\\
 \sum_{i=1}^{d}[b_i+i\ge r],&r>d.
 \end{cases}
\]

Adding a valid box (r,s) increments a_r if s>r, increments b_s if s<r,
or appends (0,0) and increments d if s=r. All indexed changes are implemented
by scanning the D fixed positions and comparing their public index with
the coherent row/column. Removal reverses the change.

To make an in-place update clean, compute f_r(λ)=λ+box_r into a fresh
compact register, reverse the arithmetic scratch, swap old/new registers,
and XOR g_r(f_r(λ))=λ into the old register, where g_r removes row r.
Both directions cost O(D) word operations. The stable row label is retained
throughout. A corner ordinal cannot replace it without an inverse relabeling.

All corner candidates can be read from neighboring arm/leg differences.
Equivalently, with δ_t denoting a unit signed record at content t,

\[
 \nu_\lambda=\delta_0+\sum_{i=1}^{d}
   (\delta_{a_i+1}-\delta_{a_i}+\delta_{-b_i-1}-\delta_{-b_i})
 =\sum_{x\in AC}\delta_x-\sum_{y\in RC}\delta_y.
\]

Sorting/aggregating O(D) records yields all corners. The implemented version
constructs the already-cancelled candidates from neighboring differences
and uses fixed bitonic sort/copy/unsort. Comparator decisions are retained
and erased. Row↔corner conversion scans fixed slots, then uses the inverse
lookup to erase the previous label. These primitives use
O(D polylog M) gates and workspace, with no quantum RAM assumption.

One can also update corner records via
ν_(λ+box_c)−ν_λ=δ_(c−1)+δ_(c+1)−2δ_c. The implementation
recomputes weights from the current compact shape.
That avoids roundoff-dependent edit history becoming entangled with outputs.

## 13.5 Closing the finite-precision core

The following fills in the precision/access assumptions of §10 sufficiently
for a uniform circuit-existence bound. Let K be a public padded dimension
and L≥1 a public content-span bound. In an outer M induction take
K=2^ceil(log₂(2floor(sqrt M)+2)), L=2M+1; pad A with identity on inactive
indices. All loops, normalizations and bit widths depend on K,L,δ, not on a
measured diagram sector.

**Polynomial conditioning.** For integer strictly interlacing contents,
the products on each side of x_i telescope, giving
α_i²≥1/[(x_0−x_i)(x_i−x_last)] for interior nodes and α_i²≥1/L at
endpoints. Hence α_i≥1/L. Column normalization gives
β_j^(−2)=Σ_i α_i²/(x_i−y_j)²∈[L^(−2),1], so 1≤β_j≤L and every
nonzero |A_ij|≥L^(−2). The k=1 case is A=[1].

**Stable balancing.** Put C=ceil(log₂K)+1, λ=2C, and evaluate the finite
Neumann sum by the Horner recurrence v_0=1, v_(t+1)=1+Hv_t/λ. Use a fixed
T chosen as the least integer with 2^(2T)≥8K. If the approximate positive matrix has entrywise relative
error d≤1/(10000K), then ||Htilde−H||≤dC: this follows from
|Htilde−H|≤dH and monotonicity of the norm of a nonnegative matrix.
If each approximate matvec has component error at most τ≤λ/(10000K),
including subsequent division/addition roundoff in matvec units, contraction
gives

\[
 \|\widehat v-v\|_2\le4\sqrt{2K}(d+\tau/\lambda)<0.002/\sqrt K.
\]

For e=||vhat−v||_2, weighted sums using stored l,r are bounded by
λ+e(λ+1)/(1−e): every row and column of |A| has Euclidean norm one,
so each component of BΔr or B^TΔl is at most e. The distinction from
an infinity-norm-only error bound is important here.
Choose the public integer amplification count m=2λ and
μ=csc(π/(4m+2)); then 2λ≤μ≤4λ+1 and padding remains greater than 0.49.
The exact comparison isometries use exact A and these **same stored l,r**,
so the scaling vectors cancel exactly. The circuit does not need an exact
Perron vector and does not amplify a nonorthogonal approximation as if it
were unitary.

**Fixed-word potential computation: revised proof.** Use exact rational
evaluation of the finite multipole formulas and round only their final
outputs. At each of D=ceil(log₂(L+1)) dyadic levels, normalized source
coordinates have |z|≤1. With b-bit dyadic charges, the jth moment has a
common denominator dividing 2^(b+ℓj), so summing N sources increases its
numerator width by only O(log N). It does not multiply N unrelated
denominators. Six padded queries per target cover at most three active
far boxes; fixed sorting joins and retained reverse-sort history provide
the same coherent access as before. Two additional joins handle distance
one, and self terms are excluded.

Far-field ratios satisfy |r|≤1/3. The logarithmic tail is at most
3NQ·3^(−p−1)/(2(p+1)); the inverse tail is at most NQ·3^(−p−1).
Interactions partition the sources, so no extra factor D is needed here.
Range-reduced logarithms use an R-term rational atanh series, with total
error at most NQ(D+5)3^(−2R). Choose p,R to make each error at most ζ/4,
then round the final potential to dyadic error at most ζ/2.

Each far polynomial has a common denominator involving only dyadic moment
denominators, one distance raised to O(p), p!, and one logarithm-series
denominator of O(R(D+log R)) bits. Each target sums only O(D) interactions.
Multiplying the O(D) denominators adds their bit lengths. The
numerator of the sum needs at most that many bits plus the maximum
numerator length of a summand and O(log(D+1)) bits for addition.
Thus exact rational evaluation costs K·polylog(K,L,1/δ) bit operations.

Exponentials use exact rational Taylor polynomials on a small argument
followed by O(log log L) squarings. Their total rational word growth is
polynomial in log L and requested precision. Square roots use integer
square roots; tree angles use a bounded-ratio half-angle arctangent series.
Public π and μ have fixed-series constructions. Weights, every balancing
iterate, and every probability leaf are rounded back to common dyadics
before long sums or further iterations, preventing denominator growth
across K leaves or across iterations. None requires an exact-real oracle.

The existing `certified_multipole.py` is a separate directed-interval
reference implementation, not an implementation of this exact-rational
proof algorithm. `tests/test_theorem_precision_audit.py` checks rational
truncation, interaction partitioning, and common denominator bounds;
`precision_budget.py` supplies explicit downstream probability budgets.

**Preparation and amplification error.** Stored l,r can be bounded in
[1/2,4K]. A nonzero good leaf probability is therefore at least
1/[8K(4λ+1)L²]. Exact inactive leaves remain zero. Relative error η in
positive leaf masses induces O(η) error in every tree angle, even for very
unbalanced siblings: for θ=2atan(sqrt(R/L)), |dθ/dlog(R/L)|≤1/2.
Padding has constant slack. There are O(K) tree rotations per preparation.
Allocate arithmetic and rotation synthesis errors so each preparation
isometry differs by at most ξ=O(δ/log(K+1)).

Only isometry closeness is needed. If ||P−Ptilde||≤ξ then
||PP†−Ptilde Ptilde†||≤2ξ and the reflection error is ≤4ξ. The amplified
operation, including initial Q and final inverse P preparation, has error
at most (8m+2)ξ. This avoids assuming operator closeness of arbitrary
unitary extensions on dirty scratch states. Keep the minus sign in
(-R_QR_P)^m; diagram-controlled phases cannot be dropped.
Each reflection must check the entire preparation input-clean subspace,
including target, tags, angle words and retained arithmetic tape—not just
the good flag. Read-only preprocessing tables are external controls.

Every arithmetic block is totalized on invalid encodings: validity flags
select safe dummy denominators and fixed finite outputs. Quantum gates
remain unitary even on leakage states. The approximation guarantee is
needed only on the ideal promised path, not on every invalid bitstring.
The rational word bounds establish a constructive precision schedule;
the complete compiled reversible implementation remains future work.

**Reversibility and resources.** Fixed-word scalar computations can be
made reversible by retaining each operation's work, copying its answer,
and reversing the computation. This costs a constant number of forward/
backward runs and workspace proportional to the bounded-word running time.
All coefficient/balancing tables and tapes depend on the unchanged compact
shape. Source-dependent preparation arithmetic preserves its source index,
so its scratch can also be erased after the target is in superposition.
After amplification, reverse preprocessing while the shape still agrees.
Sorting, elementary-function evaluation, angle generation, controlled
rotation synthesis and all retained tape together cost
K·poly(log K,log L,log(1/δ)) gates and workspace.
Identity-padded indices use their analytic diagonal entries and scalar
Horner recurrence; zero-padded content slots are never passed to Cauchy
denominators. A quantum angle word controls a fixed sequence of elementary
binary-angle rotations, whose public angles can be compiled offline to a
finite gate set with polylogarithmic overhead, for example by the
[Solovay–Kitaev algorithm](https://arxiv.org/abs/quant-ph/0505030).

## 14.1 A one-box change has an exponentially accurate low-rank correction

Let λ′ be obtained from λ by adding the box of content c. Define the
boundary resolvent

\[
 f_\lambda(z)=\frac{\prod_{y\in RC(\lambda)}(z-y)}
                    {\prod_{x\in AC(\lambda)}(z-x)}.
\]

The exact boundary update gives

\[
 \frac{f_{\lambda'}(z)}{f_\lambda(z)}
   =\frac{(z-c)^2}{(z-c)^2-1}.
\]

Consequently, a one-box edit changes **every persistent residue**, not just
the few corner records that appear or disappear. Set
ρ(z)=sqrt(1−(z−c)^(−2)). On persistent nodes,
α′_x=α_x/ρ(x) and β′_y=β_yρ(y). Persistent nodes satisfy |z−c|≥2.

Pad both old and new A matrices by identity to K=max(k,k′). Independently
permute their rows so common addable contents come first, and their columns
so common removable contents come first. Call these aligned orthogonal
matrices A and B. The distinguished constant column, changed contents and
padding coordinates are exceptional. There are at most four exceptional
rows and columns in total. On the common block,

\[
 B-A=D_{1/\rho(x)}\left[A D_{\rho(y)}-D_{\rho(x)}A\right].
\]

**Constructive approximation lemma.** For every integer p≥0 there is an
explicit matrix E_p such that

\[
 \operatorname{rank}E_p\le 2p+4,\qquad
 \|B-A-E_p\|_2\le \eta_p,
 \qquad \eta_p=\frac{4}{3\sqrt3}\,4^{-p}.
\]

To construct it, keep the exceptional rows and columns exactly. On the
common block replace ρ(z) in the bracket by the degree-p binomial series
in (z−c)^(−2), while retaining the exact outer D_(1/ρ(x)). Its scalar tail
is at most 4^(−p)/3 and 1/ρ(x)≤2/√3. The common submatrix of A has norm
at most one, giving the stated dimension-independent operator bound.
For u=x−c and v=y−c, each divided difference

\[
 \frac{v^{-2j}-u^{-2j}}{u-v}
   =\sum_{a=1}^{2j}u^{-a}v^{-(2j+1-a)}
\]

uses row powers drawn from u^(−1),…,u^(−2p). Collecting equal row powers
therefore gives rank at most 2p, not p(p+1). The exceptional rows/columns
contribute at most four additional ranks. The p=0 case is included.

**A genuine orthogonal correction exists.** Put R_p=E_p A^T. Then
T=BA^T is orthogonal and ||T−(I+R_p)||≤η_p<1. Let V_p be the orthogonal
polar factor of I+R_p. Singular values lie within η_p of one, so

\[
 \|V_p-T\|_2\le2\eta_p.
\]

Moreover V_p is exactly the identity outside
S=range(R_p)+range(R_p^T), whose dimension is at most **4p+8**. Thus an
accuracy-δ correction acts nontrivially on only O(log(1/δ)) dimensions,
uniformly over all Young-diagram box additions. This is a structural
decomposition, not merely a numerical observation of small singular values.

**Not a constant-rank exact update.** For a staircase followed by a top-row
box addition, the common-block kernel, up to nonsingular diagonal factors,
is (ρ(y)−ρ(x))/(x−y). Choose r common rows and more than 2r common columns.
A row dependency would imply ρ(y)Q(y)=P(y) at all those columns, with
degrees at most r−1. Squaring and clearing the factor y² (after shifting
c to zero) makes y²P²−(y²−1)Q² a degree-at-most-2r polynomial with more
than 2r roots. It would vanish identically, impossible for nonzero P,Q
because of the odd zero multiplicity at y=1. Hence these r rows are
independent. In particular the exact update rank grows at least as
floor((k−3)/2). Approximation, rather than an exact constant-size edit, is
essential to this route.

**Coherent-cost gap.** Describing the small subspace S is not the same as
preparing its basis coherently. Its vectors are dense and depend on the
diagram. Generic preparation still reads Ω(k) parameters; a numerical SVD
or polar decomposition is not a free controlled circuit. The alignment
permutations also need coherent implementations. Further, successive
streaming A calls act on different path slots and are separated by token
copy/equality operations, so the A^T factors cannot simply be cancelled.
The outstanding task is to exploit this transport while sharing a clean,
reusable representation across those interfaces.

`experiments/prefix_amortization_probe.py` constructs E_p explicitly without
SVD; SVD is used only for numerical verification and the polar-factor
reference. Tests cover every addition edge through nine-box shapes,
increasing/unchanged/decreasing corner counts, and larger staircase and
rectangular-staircase examples. These checks accompany the analytic proof;
they are not the proof of its uniform bound.

## 14.6 An actual peripheral improvement: near-linear permutation encoding

Converting between a one-line permutation and its insertion ranks
in either direction costs **O(n log⁴(n+1))** ordinary gates and
O(n log³(n+1)) work bits, including cleanup.

For the canonical cycles t_i^(m)=(i,…,m), write
g=t_(i_n)^(n)⋯t_(i_1)^(1). The code is

\[
 i_m=1+\#\{j<m:g(j)<g(m)\}.
\]

Compute these prefix ranks using a public divide-by-index tree. At a node,
sort its records by value and scan the number of left-child records seen.
Add that count to each right-child record's rank, then reverse the sort.
Every earlier/smaller pair is counted once, at its lowest separating node.

For the inverse, a node represents a public value interval with s records
in descending original-index order. Let L=floor(s/2) be the number of
remaining lower-half values. For each record with current rank r, assign
it to the lower half and decrement L if r≤L; otherwise assign it to the
upper half and replace r by r−L. This splits the remaining order statistic
exactly. The child sizes are always the public floor/ceiling sizes, even
for odd s. Sort by (child, descending original index) and recurse to
singleton intervals, where the values are known. A final sort restores
original-index order.

All sorts are fixed sorting networks with retained comparator bits.
Decoder branch bits are retained at every tree depth. Copy the answer,
then reverse every operation and erase those bits by recomputing their
original comparisons. Clean XOR oracles for the two bijections give a
clean in-place conversion by forward-oracle, register swap, inverse-oracle.
There is no data-dependent circuit schedule or indexed-memory oracle.
The O(n log³ n) comparators over the public tree each handle O(log n)-bit
records, giving the advertised gate bound including cleanup.

`experiments/transversal_encoding_probe.py` explicitly simulates the
reversible tapes. Tests cover every permutation through n=7, agreement
with direct cycle multiplication, arbitrary XOR outputs, data-independent
operation counts, and random odd/even sizes through n=127. This is a
word-level reversible reference, not a compiled gate circuit.

## Primary references

- [Bruinsma–Grinko–Ozols, the symmetric-group QFT and induction recurrence](https://arxiv.org/abs/2608.28569)
- [Dawson–Nielsen, constructive finite-gate synthesis](https://arxiv.org/abs/quant-ph/0505030)
- [van Melkebeek–Watson, finite-precision bit-model synthesis, Theorem 4.5](https://theoryofcomputing.org/articles/v008a001/)

- [Childs, weighted quantum-walk embeddings](https://arxiv.org/abs/0810.0312)
- [Berry et al., oblivious amplitude amplification](https://arxiv.org/abs/1312.1414)
- [Gilyén et al., quantum singular-value transformation and amplification](https://arxiv.org/abs/1806.01838)
