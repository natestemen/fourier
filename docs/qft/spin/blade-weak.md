# A single vacuum weight bit suffices for a full Young QFT

15 December 2026. The [regular Clifford construction](spin-padding.md)
allows us to disregard phases in the blade output. In fact a weaker
joint target suffices. Use the blade on the **vacuum alone**, and
predict just its **output Hamming weight modulo four**. Its parity is
public, so this is one bit. The predictor may have arbitrary reversible
work, and inverse-polylogarithmic advantage over guessing suffices.
No individual output bit or position needs to be accurate.

This note gives a reduction to that predicate, an alternative using
one fixed two-row tableau, and a bound on the shape transitions
needed even for prediction. A quasilinear predictor is still missing.

The [average-error construction](blade-correction.md) relaxes
the worst-case bias condition below when the average error is
a sufficiently small constant. It also permits a destructive
experiment with a diagonal signed observable.

## 1. From the blade to a quadratic Boolean phase

Take $n=2k\ge8$. Use zero-based labels throughout, so $E$ is the
set of **odd** indices here. Use $\widehat h=F_n|h\rangle$ and
$M_0=(0\ 1)(2\ 3)\cdots(n-2\ n-1)$. Put $z_i=1_{h(i)\in E}$.
Each Jordan–Wigner generator flips just its own mode in the
computational basis. Thus, up to a phase depending on $h$,
$$
    C_E(h)|0^k\rangle=|p\rangle,\qquad
    p_a=z_{2a}\oplus z_{2a+1}.
$$
There are $(k-|p|)/2$ input pairs with both bits selected. Hence
the weight residue gives exactly the sign
$$
   f(h)=(-1)^{(k-|p|)/2}=(-1)^{q_{hM_0h^{-1}}(E)},\qquad
   q_M(y)=\sum_{i<M(i)} y_i y_{M(i)}\pmod 2 .                 \tag{1}
$$
Identify a set with its indicator. The sign is invariant under
independent reversals and permutations of all the matched pairs
on the right. On the left it is invariant under permutations
preserving $E$, and even under exchanging the two color classes.
The orientation information apparently lost in this quotient
will be restored by very few changes to the input matching.

Suppose a unitary preserves $\widehat h$ exactly and on fresh
work outputs the correct bit with probability at least
$1/2+\delta$ for **each** $h$. Use $O(\delta^{-2}\log(2/\eta))$
fresh records, reversible majority, the computed sign and the
inverse. The failure amplitude before the sign is at most
$\eta/2$ by the independent Bernoulli tail bound. The sign
changes that component by at most twice its norm relative to
the ideal. Thus we implement $f$ as a clean diagonal phase to
error $\eta$, uniformly on inputs with references by orthogonal
hidden blocks. If the available circuit is within clean error of
such a comparison unitary, distribute the synthesis error over
all uses by telescoping. Uncontrolled phases in the predictor
cancel in this calculation.

## 2. Reading an unknown matching from one fixed phase

Write $M=hM_0h^{-1}$, also denoting its permutation matrix by $M$.
For a matching $P$ of **edges of the public cycle**, let $B$ have
columns $e_i+e_{i+1}$ for $i\in P$, using cyclic indices.
Translate $h$ on the left by the swaps specified by a bit vector
$x$ on $P$. This changes the tested subset to $E+Bx$ over
$\mathbb F_2$. Undo the translation after (1). These controlled
Young actions cost $\widetilde O(n)$ by the
[adjacent matching construction](../reductions/mask-phase.md#1-moving-an-alternating-mask-by-local-swaps).
The boundary transposition $(n-1,0)$ can use a separate sweep
of $2n-3$ adjacent transpositions, even when controlled.

Two such calls evaluate the difference of the quadratic at $x$
and $x+u$ as a phase. Since its polar form is $M$, the result is
$$
    (-1)^{x^T B^T M B u + c(M,P,u)} .
$$
A Walsh sandwich on $x$ returns the whole vector $B^T M B u$
with certainty. The constant phase is harmless. The calculation
even tolerates an unknown extra affine binary polynomial of
$x$ in the phase for each fixed $h,P$, provided the same
polynomial is used in both calls.

**Sparse rows.** Every row of $B^T M B$ has at most two ones.
Label public edges by distinct nonzero elements of
$\mathbb F_{2^d}$ with $d=\lceil\log_2(n+1)\rceil$. Use as probes
the $2d$ coordinate bits of the labels and of their cubes. Each
row now gives $s=a+b$ and $t=a^3+b^3$ for its at most two labels,
padding with zeros. If $s=0$ the row is empty. Otherwise
$ab=(t+s^3)/s$, and the two labels are the roots of
$X^2+sX+ab$. Solve the binary linear system $X^2+sX=ab$
for one root and add $s$ for the other. Discard any zero label.
This works in $\operatorname{poly}(d)$ gates per row using a fixed
schedule for Gaussian elimination. The public field polynomial
can be chosen by scanning $O(2^d)$ monic candidates and excluding
factors of degree at most $d/2$ by gcd with $X^{2^i}-X$ for
$1\le i\le\lfloor d/2\rfloor$, computed by repeated modular
squaring. All probe data is public and all row decoders are local.

**A covering family.** Use both parity matchings of the cycle.
For each bit and value of the binary reflected Gray codes of
$0,\ldots,k-1$, choose those even edges $2a$ whose code has
that bit value, and add every odd edge disjoint from this choice.
For an odd edge other than the wrap edge, its two conflicting
even edges have consecutive codes differing in one bit. Every
other even edge differs from both in some common bit, so it
co-occurs with this odd edge in one of the chosen matchings.
Add the wrap edge together with every disjoint even edge as
one extra test. This gives at most $3+2\lceil\log_2 k\rceil$
matchings covering every disjoint pair of cycle edges.

**Undoing the compression.** For each cycle edge $i$ we have now
learned the changes of
$$
        b_j=M_{i,j}+M_{i+1,j}
$$
along the path of $n-2$ vertices outside $i,i+1$, starting at
$i+2$. The vector $b$ there is either zero, when the two vertices
are matched, or has exactly two ones at their mates. Thus the
changes determine the vector uniquely by taking the smaller of
the two complementary supports, since $n-2>4$. If either incident
edge of a vertex is matched, this gives its mate. Otherwise the
two incident supports intersect in exactly its mate.

There is no $n$-by-$n$ table in this last step. Retain only
the nonzero changes reported by the sparse row decoders. Sort
and deduplicate by edge and cyclic displacement. There are at
most four changes per edge after deduplication. Run lengths
between them give the two support sizes and at most two output
addresses. A final neighboring join gives all mates. Keep all
scratch until reversal. Even with sorting and field arithmetic
the nonoracle gate charge is $\widetilde O(n)$.

## 3. Breaking the remaining symmetry and cleaning the transform

Use the preceding algorithm on the conjugates by $h$ of the
following three fixed matchings.
* $M_0$ is the ordered adjacent matching of §1.
* $M_1$ shifts $M_0$ by one place around the cycle.
* $M_2$ replaces its first three pairs by $(0,2),(1,5),(3,4)$.

To change the input matching, multiply $h$ on the right by
a known permutation and undo that action. A single cycle sweep
or a permutation on the first six letters suffices. Denote
the three learned matchings by $A,B,C$. The set where $A,C$
differ is $h\{0,\ldots,5\}$. Its only vertices whose $B$ mate
lies outside are $h(0),h(5)$. Exactly $h(0)$ has $C(v)=B(A(v))$.
Starting there, alternate $A,B$ to list $h(0),h(1),\ldots$.
For a quasilinear implementation, $BA$ advances the even-index
cycle by two positions. Break this cycle at $h(0)$ and compute
distances to the marked point by pointer doubling with sorted
joins. Mark each vertex whose forward walk reaches the endpoint
within $k$ steps. These are precisely the even-index vertices.
Recover the odd entries by one $A$ join. Each of the logarithmically
many rounds takes $\widetilde O(n)$ gates and retains its inverse
tape. All arithmetic may use arbitrary total extensions on invalid
records, with in-range permutations checked before acting on data.

The forward read $R$ has therefore produced $h$ with reversible
scratch and possibly an unknown phase on every $\widehat h$.
Use $R$ from the trivial label, replace an input $x$ by
$h^{-1}x$, then use $R^\dagger$ to erase all read work.
The scratch and phases cancel because $h$ was not changed.
This is the [one-sided regular isometry](spin-padding.md#the-full-qft-can-forget-the-blade-phase).
The [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
gives both Young indices. With $L=3+2\lceil\log_2 k\rceil$
the total is at most
$$
       96dL\text{ fixed phases plus }\widetilde O(n)\text{ gates}.
$$
In particular $\eta=\Theta(\epsilon/(dL))$ with a sufficiently
small constant suffices. No controlled call to the fixed phase
is required. The noisy-prediction version costs
$O(dL\,\delta^{-2}\log(2dL/\epsilon))$ predictor uses and the
corresponding reversible work. For odd $n$ adjoin a fixed point
and undo [Fourier extension](../growth/fourier-extension.md) on the output.
The finitely many small sizes can be synthesized directly.

Conversely a full transform, a reversible classical evaluation
of (1), and an inverse transform suffice for this scalar oracle.
Thus at inverse-polylogarithmic bias the vacuum prediction problem
is equivalent to the full QFT up to logarithmic overhead.

## 4. High two-row support even for weak prediction

The predicate is global even in the restricted
[shape transition model](../reductions/point-hook.md#3-why-a-single-large-hook-cannot-finish-the-phase).
Normalize the sign function on uniform permutations. It is a
function of $h^{-1}E$, so only shapes $(n-j,j)$ occur by the
two-symbol Pieri rule. With their squared Fourier probabilities
and $r=k-j$ one has
$$
           \mathbb E[r(r+1)]
            =k-\frac{k^2}{(n-1)(n-3)} .                       \tag{2}
$$
Indeed multiply $h$ on the right by a uniform transposition.
With probability $(n-2)/(n-1)$ the swapped positions are in
different pairs. In that case the sign flips precisely if the
two tested bits differ **and** their mates differ, which has
probability $4\binom{n-4}{k-2}/\binom nk$. The normalized
correlation thus equals one minus twice the product of these
probabilities. On $(n-j,j)$ the transposition average has
eigenvalue $1-j(n+1-j)/\binom n2$ by summing contents.
Substitute $j(n+1-j)=k(k+1)-r(r+1)$ to get (2).

Suppose that the predictor uses $t$ transitions supported on
tensoring with the point representation, plus arbitrary gates
preserving the physical Fourier shape and free sign twists.
Its expectation sign $a(h)$ gives the amplitude in the zero-work
block of prediction, sign, then inverse prediction, since the
predictor preserves the hidden label. This block applied to
the trivial input has Fourier support up to transpose in first
rows of length at least $n-2t$. Indeed each point transition
removes and adds one box. If $2t<k$, only $j\le2t$ can overlap
the sign function above. Even **uniform-average** prediction
advantage $\delta$ implies
$$
  2\delta\le \mathbb E_h f(h)a(h)
       \le\sqrt{\Pr(j\le2t)}
       \le \frac{\sqrt{k}}{k-2t},
  \qquad
             t\ge n/4-\frac{\sqrt{k}}{4\delta}.
$$
The second inequality is Cauchy–Schwarz with $|a(h)|\le1$,
and the third is (2). For $2t\ge k$ the final bound is automatic.
This excludes a polylogarithmic number of point splits in that
model. It gives no superlinear lower bound for arbitrary gates.

## 5. A fixed rectangular tableau and two noisy alternatives

One can avoid quadratic interpolation if each call supplies
a bit string cut across a hidden matching. For the input matching
$M_0$ take the product of qubit singlets
$$
      \psi=2^{-k/2}(|01\rangle-|10\rangle)^{\otimes k}.
$$
The [binary word transform](../growth/hook-recursion.md#1-the-signed-word-transform)
identifies this up to a fixed phase with the **single** standard
column-reading tableau of $(k,k)$. Indeed on every adjacent
pair the swap eigenvalue is $-1$. Their full simultaneous
eigenspace on qubits has dimension one since each pair has
only its antisymmetric line. The indicated tableau has these
eigenvalues and the two-symbol chain of that shape is unique.

For the full transform it suffices to supply $\rho_{(k,k)}(h)$
on just this fixed vector, preserving $\widehat h$ and allowing
an arbitrary overall phase. Convert back to qubits. In the
computational basis the outputs are independent fair opposite
bits on the pairs of $hM_0h^{-1}$. In fact only this probability
law is needed, with arbitrary phases and retained work. Use $m$
fresh records per matching. With probability at least
$1-\binom k2 2^{1-m}$, the length-$m$ signatures on different
edges are distinct even up to complementation. Find each vertex's
mate by sorting against the complementary signatures. Apply this
to the three matchings of §3. With $m=O(\log(n/\epsilon))$ the
total failure probability is below $(\epsilon/16)^2$. Decode
reversibly without measuring and keep all records. The read,
controlled action and inverse read cost at most twice the square
root of this failure probability in clean error on any input,
since the good and bad records are orthogonal within each hidden
block. Four passes suffice as before.

Only **pairwise** statistics of the singlet law matter to this
decoder. It suffices that mates always
receive opposite bits and that any two vertices from different
edges have probability at least $\beta$ of receiving equal bits.
A union bound over all vertex pairs and independent repetitions
gives $m=O(\beta^{-1}\log(n/\epsilon))$. No independence between
vertices within a call is required. For the signed singlet vector
itself, the [reciprocal copy construction](../reductions/phase-branches.md#3-reversing-a-copy-space-without-knowing-its-basis)
realizes its hidden action by four one-sided couplings with
$[(k,k)]$ plus paired tableau preparations. This gives a
reduction to the **same fixed two-row rectangle** for all inputs
at order $2k$. Implementing that coupling is still open.

### A second-moment condition for records with actual bit errors

Another sufficient call preserves $\widehat h$ and outputs a
balanced sign vector of law $h^{-1}Y$, with arbitrary phases and
retained work. Assume $Y$ is exchangeable within $E$ and within
$E^c$ independently. Write $e_i=1$ on $E$, $-1$ otherwise.
It suffices to have
$$
         \alpha=\mathbb E\left[(n^{-1}\sum_i e_iY_i)^2\right]
                     \ge \alpha_0\ge2/k .
$$
For distinct positions in the same class the correlation is
$(k\alpha-1)/(k-1)\ge\alpha_0/2$. For positions in different
classes it is $-\alpha\le-\alpha_0$. This follows by squaring
the sum on $E$ and using that the sum on $E^c$ is its negative.
For each position correlate its bit with position zero over
$m=O(\alpha_0^{-2}\log(n/\epsilon))$ records. The sign of this
estimate recovers the requested preimage up to complementation
except with probability $O(\epsilon^2/\log(2n))$ for the whole
word, by the independent bounded-variable tail estimate and
a union bound. A global random sign of each sample is immaterial.

Repeat for the matched binary columns and the two additional
anchor words in the [even-size decoding](spin-padding.md#upper-bound-in-the-reverse-direction-at-the-same-even-size).
The same read and inverse argument turns the union bound into
clean error. The charge is quasilinear if $1/\alpha_0$ is
polylogarithmic. This criterion permits **zero** probability
of ever returning the exact set, for instance uniform $k$-sets
with precisely $3k/4$ hits in $E$ for $4\mid k$ and $k\ge8$, mixed with
their complements. This is a sufficient hypothesis on an unknown
circuit. It does not provide such a sampler in Fourier coordinates.

The [small reference](../../../experiments/blade_weak.py) and
[tests](../../../tests/test_blade_weak.py) check the vacuum parity with
explicit Majoranas, all pairs in the cycle covering, recovery
from the actual quadratic differences with spurious linear
terms, the character moment on balanced slices, and the two
record laws. These are algebraic and decoding checks.

## 6. A single two-row sector of adjustable width

There is a stronger single-sector result. Fix $1\le t\le k$
and $\theta=(2k-t,t)$. In the balanced-subset space let $w_t$
be the normalized projection of $|E\rangle$ to this one shape.
It spans its invariant line under $S_E\times S_{E^c}$. A call
on hidden $h$ need only supply the computational sampling law of
$h^{-1}w_t$ coherently, preserving $\widehat h$ and allowing
arbitrary extra records and phases. **There is no phase convention
between adjacent sectors.** We show that $\widetilde O(k/t)$
calls suffice for a full QFT at half the ambient size, for $t$
above an absolute constant. In particular any
$t\ge k/\operatorname{polylog}(k)$ suffices at quasilinear scale.
The hidden sampler itself remains open at this cost.

### Exact moments

For a balanced subset $Z$, write $x=2|Z\cap E|-k$. Its normalized
signed correlation is $x/k$. The uniform weights of the $k+1$
values are $\binom{k}{(k+x)/2}^2/\binom{2k}k$. The swap sum
over a selected and an unselected point, subtracting its degree,
acts on functions of $x$ by
$$
 Lp(x)=\tfrac14(k-x)^2[p(x+2)-p(x)]
            +\tfrac14(k+x)^2[p(x-2)-p(x)].
$$
This self-adjoint operator is the transposition class sum minus
$\binom{2k}2 I$, with eigenvalue $-t(2k+1-t)$ on $\theta$.
It is triangular in the monomials with the same eigenvalues in
increasing degree. Thus the invariant vectors are the orthogonal
polynomials for these weights, one per degree. Every projection
of $|E\rangle$ is nonzero by transitivity. The law for $w_t$
is the uniform law times the squared orthonormal polynomial
of degree $t$.

For monic polynomials $p_t=x^t+a_t x^{t-2}+\cdots$, comparing
the subleading coefficient of the eigenvalue equation gives
$$
 a_t=-\frac{2k^2\binom t2-8k\binom t3+8\binom t4}
               {2(2k+3-2t)} .
$$
Set $a_0=a_1=0$. At $t=k+1$ the same formula follows by
multiplying the linear factors for all grid points. By symmetry
and orthogonality $xp_t=p_{t+1}+b_t p_{t-1}$, with
$$
 b_t=a_t-a_{t+1}
  =\frac{(k+1-t)^2((k+1)^2-(k+1-t)^2)}
              {4(k+1-t)^2-1},\qquad b_0=b_{k+1}=0 .
$$
Use zero for out-of-range indices. In the normalized recurrence
the edge coefficients are $\sqrt{b_t}$. Consequently
$$
 \mathbb E_t x^2=b_t+b_{t+1}\ge tk/4,\qquad
 \mathbb E_t x^4=(b_t+b_{t+1})^2+b_tb_{t-1}+b_{t+1}b_{t+2}.
$$
Since $b_i\le (2k+2)i/3$ for $1\le i\le k$, the fourth
moment is $O(k^2 t^2)$. Interpolation of the first, second and
fourth moments gives $\mathbb E_t|x|/k\ge c\sqrt{t/k}$ for an
absolute $c>0$. In contrast, direct exact identification by
this one record has probability
$d_\theta/\binom{2k}k$, exponentially small when $t=o(k)$.

### A fixed half of the letters resolves the random orientation

Use a logical permutation $g$ on $k$ letters, rounding the
logical size up to even if necessary. Append $k$ fixed points
on the hidden register by [Fourier extension](../growth/fourier-extension.md).
All matching translates used for the binary code act only on
the first $k$ positions. Thus in every call the last $k$
positions are known anchors, exactly half of each color.
Conditional on $u=x/k$, the signs $e_iY_i$ within each color
are a random ordering of a fixed population of mean $u$.
This follows directly from the two-class symmetry. It holds
in the permuted coordinates too, using the true hidden colors.

Estimate $u$ by the average $v$ of the anchor products and orient
the whole record by $\operatorname{sgn}(v)$, breaking ties
positively. Let $v_0,v_1$ be the two individual anchor averages.
Each samples half its color without replacement and has
$\mathbb E|v_i-u|\le\sqrt{2/k}$ by the sample variance bound.
In particular the same estimate holds for $v$. Conditional on
$u$ and the anchor data, the expected product at an active
position of color $i$ is $2u-v_i$. Therefore its oriented
correlation with the truth is at least
$$
 \mathbb E |u|-2\mathbb E|v-u|-\mathbb E|v_i-u|
          \ge c\sqrt{t/k}-3\sqrt{2/k}.
$$
For $t$ above an absolute constant this is
$\Omega(\sqrt{t/k})$. Majority of $O((k/t)\log(2k/\epsilon))$
independent oriented records per bit column thus suffices by a
union bound. Keep the anchors and every record until the inverse
read. Reverse the extension at the end. The argument of §3
again gives clean error on every superposition. The call count
includes all columns and all four passes up to logarithms.

One way to supply this single sector uses the
[positive split line](blade-joint.md#preparing-the-truncated-starting-vector)
at fixed $j=t$, then the hidden action on $[\theta]$ followed
by the inverse positive binary word transform. The hidden
action can use four reciprocal one-sided couplings with this
same shape, swapping the Fourier indices for inversion.
Thus an extractor for arbitrary $[\lambda]$ with **this one**
$[(2k-t,t)]$ at quasilinear cost implies the full result for
$t\ge k/\operatorname{polylog}(k)$, under the paired preparation
proposal. The [checks](../../../tests/test_blade_weak.py) recover the
moments independently by diagonalizing the radial swap matrix.
