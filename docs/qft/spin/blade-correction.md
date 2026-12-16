# From one average vacuum test to a clean Young QFT

15 December 2026. The phase freedom in the
[regular Clifford product](spin-padding.md) lets us drop most
of its output. This note also drops **worst-case accuracy** of
the remaining bit. The construction uses the project's proposed
[paired tableau preparation](../growth/sparse-tableau.md) and
[Fourier extension](../growth/fourier-extension.md). The new reduction
does not implement its input predicate.

The [symmetric response reduction](vacuum-response.md) relaxes
the prediction requirement further when the score depends only on
the integer pair count. The [coherence estimates](vacuum-coherence.md)
give separate sufficient conditions for imperfect signed blocks.

Use zero-based letters, $n=2k$, $E=\{1,3,\ldots,n-1\}$ and
$|\widehat h\rangle=F_n|h\rangle$. Let $z=h^{-1}E$ be a binary
word. The [vacuum test](blade-weak.md#1-from-the-blade-to-a-quadratic-boolean-phase)
is
$$
 f(h)=(-1)^{\sum_{j=0}^{k-1}z_{2j}z_{2j+1}} .
$$
The Clifford product on the spin vacuum has output weight $w$
satisfying $f(h)=(-1)^{(k-w)/2}$. No orientation, individual spin
bit or blade phase is requested.

**Sufficient primitive.** A reversible binary experiment $U$ on
a Fourier register and fresh work has signed observable
$$
 A=\langle 0|U^\dagger Z_{\rm answer} U|0\rangle
   =\sum_h a_h |\widehat h\rangle\langle\widehat h|,\qquad
 \frac1{n!}\sum_h\frac{1-f(h)a_h}{2}\le 10^{-5}.             \tag{1}
$$
The constant is conservative. The circuit may fail with certainty
on some permutations. Only the **observable** has to be diagonal
in hidden coordinates. The experiment may destroy its input,
and its output work and phases are unconstrained. All work must
be available for reversal. Section 5 handles this generality.

For all sufficiently large multiples of 16, (1) gives a full
two-index QFT with clean operator error $\epsilon$ at cost
$\widetilde O(n+C(n,\delta))$ if $C$ charges the experiment
at inverse-polynomial precision $\delta$ in $n$ and $1/\epsilon$.
Round up to a multiple of 16 and append fixed points, undoing
Fourier extension on the output. A fixed finite range of sizes
can use a direct transform. The logarithms include $\log(2/\epsilon)$.
There is no unit-cost indexed memory. The converse follows by an
inverse transform and classical evaluation. Thus a **constant
average error** circuit for (1), including its diagonality
condition, would suffice at quasilinear scale.

## 1. A random factorization without a Fourier call

Let $G=S_n$. Use the isometry
$$
 J|\widehat g\rangle=\frac1{\sqrt{|G|}}
              \sum_{xy^{-1}=g}|\widehat x,\widehat y\rangle ,
 \qquad
 J|\lambda,P,Q\rangle=\frac1{\sqrt{d_\lambda}}
              \sum_i |\lambda,P,i\rangle |\lambda,Q,i\rangle .
                                                               \tag{2}
$$
The equality follows from
$\rho_\lambda(x y^{-1})_{P,Q}
=\sum_i\rho_\lambda(x)_{P,i}\rho_\lambda(y)_{Q,i}$
and orthogonality in the real convention. Thus a quasilinear
preparation of **one tableau Bell pair** implements the split
even when the input shape is in superposition. Neither factor
is exposed as a classical permutation by the split. In each fixed
product block both marginals are uniform in the hidden basis.
Independence of the two factors is unnecessary.

Suppose we can read a permutation into reversible work,
leaving its hidden label in place, with average whole-word
failure probability $q<1/4$. For each binary character indexed
by $u$ of a standard binary encoding of $g$, read the two factors,
compute the character of the reported $xy^{-1}$ by sorting,
apply it as a sign, and reverse everything. Invalid words have
a fixed fallback value. Compress this reflection to fresh work
and the image of $J$. In the initial coordinates its block is
diagonal with entries $b_{g,u}$ satisfying
$$
 (-1)^{u\cdot\operatorname{code}(g)} b_{g,u}\ge1-4q .         \tag{3}
$$
Indeed for fixed $g$ at most $2q$ probability is wrong by the
union bound. Different products have disjoint pairs $(x,y)$
and the record computation preserves those labels. Repeating
the noisy read on the same factors could give the same wrong
word every time.

### Coherent amplification of all characters at once

Write $P$ for the initial clean-work projector and $R$ for the
whole conjugated sign reflection including the split and its
inverse. Use $W=(2P-I)R$. On any eigenvector of $PRP$ in $P$,
with eigenvalue $b$, the Hermitian part of $W$ acts as $b$.
In fact it is $PRP-(I-P)R(I-P)$. In the spectral decomposition
of this vector for $W$, every occupied eigenphase has cosine
$b$. A Hadamard test of $W$ therefore has mean $b$ on the
$\pm1$ convention. Keep $l$ such test bits coherently using the
same system. On each eigenphase they have the independent
Bernoulli law. The wrong majority has probability at most
$\exp(-l(1-4q)^2/2)$. Phase the majority and reverse the tests.
The clean error is at most twice the square root of this
probability, uniformly on the legal space by spectral
orthogonality. Controlling the central sign of a conjugated
reflection controls the entire reflection. Include validity
of the initial shape and tableaux in $P$ by sorting and
checking row and column ranks.

A Walsh sandwich over $u$ gives a clean permutation read,
using $O((1-4q)^{-2}\log(2/\epsilon))$ read-and-reverse pairs,
with **no multiplier for the number of output bits**. From the
trivial Young label use the read, change an explicit input $v$
to $g^{-1}v$, and unread. This gives the
[one-sided regular isometry and four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
Indeed left-translating $v$ by $a$ reindexes the sum by $g=ag'$,
translating the hidden factor by $a$. A sufficiently small constant
share of the error per high-precision read suffices. All inverses
are charged on the ideal images.

## 2. A shorter correction for an unsigned blade

There is a direct version when the primitive reports $h^{-1}E$
up to **global complementation** with average failure $q<1/4$.
Even a destructive experiment suffices if each outcome effect
is diagonal in the hidden basis. For $4\mid n$ write
$X=x^{-1}E$, $Y=y^{-1}E$. Then
$$
             (-1)^{|E\cap gE|}=(-1)^{X\cdot Y}.
$$
Either set can be complemented without changing this sign, as
both weights are even. Run the experiment separately on the
two factors, phase the dot product of the reported words and
undo. The compressed sign on the two factors is a real linear
combination of tensor products of diagonal effects. Thus the
same proof as (3) gives the correct sign with gap $1-4q$ for
**every** $g$. The amplification above yields the fixed phase
$D$ to arbitrary precision. Use the
[even-size decoder](spin-padding.md#upper-bound-in-the-reverse-direction-at-the-same-even-size).
The gap can be any inverse polylogarithm.

For example a hidden-label-preserving candidate body unitary $U_h$
can be judged solely by its squared normalized traces against the
two complementary sorted blades. Their **sum** averaged over $h$
must exceed $3/4$ by the desired margin. This follows by applying
the unitary to half a Bell pair and measuring the orthonormal
blade basis. Equivalently the exact blade on a fixed parity
spinor space already identifies this quotient, since full volume
is scalar there and the restricted even blades are orthogonal
unless the masks agree up to complement. Indeed the parity
projection is half the identity plus or minus half the phased
volume, so its trace against any other monomial vanishes.
There is no requirement to synthesize the relative sorting signs.

The $3/4$ threshold is sharp for this particular dot-product
estimator. Take $g=(0\,1)$ and choose a bad set of density $q$
with at most one member of each pair $\{h,gh\}$. For bad $h$,
replace one selected position common to $h^{-1}E$ and
$(gh)^{-1}E$ by a position outside their union. Both choices
exist for $k\ge2$. This preserves the weight and flips the dot
product against the good partner. Exactly $2q$ of the ordered
factor pairs for $g$ now give the wrong sign. The signed gap
in (3) is $1-4q$, including zero at $q=1/4$. This does not
exclude a more powerful estimator using additional information.

A further example is a scalar predictor of $D$ that preserves the
hidden label on the entire workspace, with uniform-average error
$p<1/32$. A Walsh sandwich using the two adjacent matchings of
the [relative word construction](spin-padding.md#upper-bound-in-the-reverse-direction-at-the-same-even-size)
gives the subset up to complement. For each Walsh address compute
both noisy bits in fresh records, phase their XOR and undo.
Average over uniform hidden labels and addresses. Each conjugated
query sees a uniform permutation. The probability of wrong XOR
is at most $2p$, so squared vector error is at most $8p$ after
uncomputation, also after the Walsh transform. The average
probability of an incorrect word is bounded by this squared
error. Apply the preceding two-factor argument with $q\le 8p$.

## 3. A constant number of quadratic families for random permutations

We next reduce (1) to the whole-word experiment of §1. First
take a predictor preserving the hidden label on all workspace,
including wrong answers. Use the three public right matchings
$M_0,M_1,M_2$ of the [matching construction](blade-weak.md#3-breaking-the-remaining-symmetry-and-cleaning-the-transform).
They are the adjacent matching, its one-step cyclic shift, and
the adjacent matching with the first three pairs changed to
$(0,2),(1,5),(3,4)$. Each is obtained from $M_0$ by a fixed
permutation $Q$ of linear adjacent length. The hidden matching
$M=h M_i h^{-1}$ is uniform when $h$ is uniform.

Partition the letters into consecutive blocks of 16. For
$s=0,\ldots,7$ use in each block the same perfect matching $P_s$
pairing offset $2j$ to $2((j+s)\bmod8)+1$. These eight partners
are distinct at every vertex. Let $B_s$ have one binary column
per edge, with ones on its two endpoints. Swap edges according
to a word $u$ by a controlled permutation $P_s(u)$.
It has constant-size blocks, hence linear adjacent cost. The
true predictor on $P_s(u)hQ$ is the sign of the quadratic
$$
        q_M(E+B_s u),\qquad
        q_M(v)=\sum_{i<M(i)}v_i v_{M(i)}\pmod2 .                \tag{4}
$$
As in the [sparse derivative decoder](blade-weak.md#2-reading-an-unknown-matching-from-one-fixed-phase),
two evaluations and a Walsh sandwich give
$B_s^T M B_s t$ on a chosen probe $t$. The unknown constant
phase can be kept. Every row has weight at most two. Binary
probes for the edge labels and their cubes in a binary field
recover all row supports in $O(\log n)$ evaluations with
quasilinear work. This works for the block matchings since
only disjointness and opposite endpoint colors are used.

**Why eight families suffice on average.** Suppose no two
different blocks have more than two matching edges between
them and no block has two internal edges. Every block then
sends at most two vertices into any given block. For vertex
$v$ and each $s$ examine the row for $\{v,P_s v\}$.
Give one vote to each vertex in a bin in its decoded support,
where a bin is a pair in $P_s$. If $M(v)$ and $M(P_s v)$
lie in distinct bins, both bins occur. If they are in the same
bin they cancel. Cancellation is possible at most once, since
only one other vertex of the source block can land in the block
of $M(v)$. Thus $M(v)$ gets at least seven votes. Any other
candidate can be paired with $M(v)$ in at most one family,
and the bin of $M(P_s v)$ can reach the candidate's block for
at most two choices of $s$. It gets at most three votes.
This recovers every mate by local counts and sorted joins.

For $n=16b$ a union bound for a uniform perfect matching gives
failure probability at most
$$
 L_n=\binom b2\frac{6\binom{16}3^2}{(n-1)(n-3)(n-5)}
             +b\frac{3\binom{16}4}{(n-1)(n-3)}=O(1/n).
$$
The two terms count three disjoint cross edges and two internal
edges. Apply this to the three fixed right matchings separately,
without assuming independence. Their images determine $h$ by
the alternating cycle with the marked first three pairs. The
explicit cycle decoding and its reversible pointer doubling
are given in the matching construction. This replaces a cover
growing with $n$ by exactly **24** quadratic families at the
price of an $O(1/n)$ average exceptional set.

## 4. Correcting the quadratic on each family

Fix $h,s,Q$. Let $p_{h,s,Q}$ be the mean failure probability
over uniform $u$ for the question on $P_s(u)hQ$. If the
predictor's uniform mean error is $p$, then
$\mathbb E_h p_{h,s,Q}=p$ for every $s,Q$, since each translation
is a bijection. Except on a fraction at most $24\cdot28p$ of
permutations, all 24 means are at most $1/28$ by Markov's
inequality. This is why the constant family count matters.

On these good permutations, recover the answer at **every**
target $u$. Draw three independent uniform binary vectors
$a_1,a_2,a_3$ coherently. XOR the seven predicted bits at
$$
              u+\sum_{i\in S}a_i,\qquad
                 \varnothing\ne S\subseteq\{1,2,3\}.
$$
The sum over the eight vertices vanishes for a polynomial of
degree at most two, as each monomial misses one of the three
direction variables. The identity also holds for coincident
vertices. Each queried address is marginally uniform, so this
recovers (4) with error at most $7/28=1/4$. Keep the vectors
and answers as orthogonal records, use independent trials with
reversible majority, phase the majority and undo. With
$O(\log(2/\eta))$ trials the clean sign error is at most $\eta$.
All controlled translations are reversed immediately after
each prediction. Every operation leaves the hidden label in
place at the end of a query, even outside the good set.

There are $O(\log n)$ signs in §3. Choose a sufficiently small
constant divided by this count for $\eta$. On good permutations
with the required block property, a hybrid with the exact
derivatives then makes the probability of a wrong whole
permutation at most $1/100$. Use total reversible extensions on
invalid reports. Thus the uniform-average whole-word failure is
$$
                 q\le 3L_n+672p+1/100.                       \tag{5}
$$
For $p\le 2\cdot10^{-5}$ this is below $1/8$ for sufficiently
large $n$. Only **constant** accuracy is used in (5). The
amplification of §1 supplies arbitrary precision. The inner
depth is $O(\log n\log\log(4n))$ predictor calls per read,
and the outer step costs $O(\log(2/\epsilon))$ reads with
their adjoints. Reversible work, synthesis and the conversion
below have only polylogarithmic overhead.

## 5. From an observable to a label-preserving experiment

It suffices to have (1) on clean input even if the experiment
itself does not preserve the hidden permutation. Here is an
explicit conversion so that bad branches in §4 cannot change it.

On the full experiment space let $R=U^\dagger Z_{\rm answer} U$,
let $P$ check a valid input and zero work and put $S=2P-I$.
Then
$$
               H=(R+SRS)/2=PRP+(I-P)R(I-P).
$$
This Hermitian contraction preserves the clean space and acts
there by $A$. On a fresh bit use
$$
        e^{-i\pi/4\,Y}\, e^{i(\pi/4)H\otimes Y}.
$$
For $a_h=1$ the bit stays zero and for $a_h=-1$ it becomes one.
In general the wrong-answer probability is
$\sin^2(\pi p_h/2)\le 2p_h$ for $p_h=(1-f(h)a_h)/2$,
using $\sin^2 x\le x$ for $0\le x\le\pi/2$. The comparison
unitary on the clean sector is a rotation controlled by $h$
on **every** bit state. Its internal experiment work always
returns clean. The mean failure bound used in (5) follows.

For completeness split the second exponential in half. Truncate
the Taylor series at degree $r=O(\log(2/\xi))$ per half to
operator error $O(\xi^2)$ with a sufficiently small constant.
The absolute coefficient sum is at most $e^{\pi/8}<2$. Each
power of $H\otimes Y$ is an average of words in two unitaries
$R\otimes Y$ and $SRS\otimes Y$. Select the degree with weights
$(\pi/8)^j/(2j!)$, pad unused weight with an orthogonal failure
flag, select each letter by a Hadamard, apply $i^j$, and undo
the selectors. The zero-work block is the truncated polynomial
divided by two. A single round of oblivious amplification sends
a block $B$ to $3B-4BB^\dagger B$, which agrees with the
desired exponential for the ideal half-scaled block. The
compressed error is $O(\xi^2)$ by telescoping, hence clean error
$O(\xi)$ by real overlap. All words use at most $r$ controlled
reflection steps. The publicly specified scalar weights and
rotation angles need only polylogarithmic precision. The same
argument works if $PRP$ is within $\xi$ in operator norm of
the stated diagonal observable, with $O(\xi)$ additional error
by the integral identity for differences of unitary exponentials.

Compare the whole circuit to the exact label-controlled rotations.
Fresh simulation work may be used at every call. Even for
incorrect reports, the comparison work is clean when a call
begins or is inverted. The same holds at the outer reflections
if they are implemented by conjugating just their central sign.
More explicitly, with ancillary work for the read regarded as
part of the walk, implement each controlled rotation on arbitrary
bit data using its own clean **simulation** workspace outside
the walk. This gives a unitary approximation on the entire
walk space. Choose $\xi$ and the error of the Bell prep and
arithmetic to be sufficiently small inverse-polynomial shares
of $\epsilon$ and use a gate hybrid. Any arbitrary extension
on invalid Young labels can be taken block diagonal with
respect to validity. The clean projector of the outer walk is
implemented physically, with its reflections also valid on
failed branches.

The outer walk can query the Bell split away from its initially
clean domain. A physical unitary that is $\eta$-accurate on a
specified input subspace is within $O(\eta)$ in full norm of
**some** unitary agreeing exactly there, for $\eta$ small. The
two image projectors $P_1,P_2$ differ by at most $2\eta$.
The polar unitary of $P_2P_1+(I-P_2)(I-P_1)$ maps the first
image to the second and is $O(\eta)$ from identity, since its
argument differs from identity by $(P_2-P_1)(2P_1-I)$. Inside
the second image correct the residual isometry by a unitary
that is $O(\eta)$ from identity and extend by identity elsewhere.
Thus the walk admits a full gate hybrid against an exact extension
with no prescribed behavior on the other columns.

**Scope.** The diagonality of the comparison observable does
real work. A circuit that only performs well on individual
Fourier columns need not have it. For instance a reflection
negating the uniform hidden superposition changes each column
by only $2/\sqrt{n!}$ while changing that superposition by two.
No approximation in normalized trace norm alone is assumed
to control that error.

## 6. Recovering the joint Clifford product

The amplified read of §1 can also be used directly before the
regular decoder. Given the recovered $h$, make the list
$(h^{-1}(i): i\in E\text{ in order})$ by sorting. Its inversion
parity gives the blade reordering sign. For the sorted list
compute the Pauli product of all Jordan–Wigner strings jointly.
Each string has one local $X$ or $Y$ and a preceding $Z$ prefix.
On a mode, the local factors occur in axis order, followed by
one $Z$ for each selected higher mode. Thus the two local
selection bits and a suffix parity determine the entire local
matrix, including its scalar phase. Apply these controlled
one-qubit matrices, the inversion sign, and reverse the arithmetic
and read. This also works for a coherent input mask in place of
$E$. Sorting, inversion counting and scans cost $\widetilde O(n)$
gates outside the two reads. For the full QFT itself the phases
need never be recovered.

The [dense reference](../../../experiments/blade_correction.py) and
[checks](../../../tests/test_blade_correction.py) compare (2) with
literal product fibers, exercise systematic wrong masks,
compute the walk with coherent tests and their inverse, and
simulate a destructive binary experiment. They check the
seven-query correction with corrupted truth tables and the
eight matchings using direct quadratic differences and
maximal permitted block loads. These checks do not supply
the missing predictor in (1).
