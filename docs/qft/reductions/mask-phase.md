# A Young QFT from one fixed double-coset phase

Let $F_N$ be the real Young Fourier transform, with entries
$\sqrt{d_\lambda/N!}\,\rho_\lambda(g)_{P,Q}$. Write
$|\widehat g\rangle=F_N|g\rangle$ and $E=\{2,4,\ldots,2\lfloor N/2\rfloor\}$.
Consider a single fixed reflection specified in Young coordinates by
$$
 D|\widehat g\rangle=(-1)^{|E\cap gE|}|\widehat g\rangle .
                                                               \tag{1}
$$
The exponent is constant on double cosets of $S_E\times S_{E^c}$.
No subset or other parameter is provided to this circuit.

The [shorter decoder](exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase)
improves the original count below to $16\lceil\log_2 N\rceil$.
The [balanced-hook factorization](phase-branches.md) realizes
(1) through one-sided Kronecker couplings. The
[point split](point-hook.md) also recovers a whole hidden
image, strengthening the single equality test in §6.

**Reduction.** For $n\ge2$ take the least odd $N\ge n$. A circuit for
(1) of clean operator error $\delta$ and cost $C(N,\delta)$ gives a
circuit for the full $F_n$ at clean isometry error $\epsilon$ with cost
$$
 \boxed{72\lceil\log_2 N\rceil\, C(N,\delta)+\widetilde O(n),\qquad
           \delta=\Theta(\epsilon/\log(2n)).}                  \tag{2}
$$
One can instead use the least $N\ge n$ with $N\equiv2\bmod 4$. In
this version even the parity of the *relative ordering* of the
preimages of $E$ suffices, with twice as many calls. Both versions use
only the fixed gate and its adjoint, with no controlled version assumed.
Conversely, $F_N^\dagger$, a classical reversible phase, and $F_N$
implement (1). Thus compiling this one Boolean phase in Young coordinates
is equivalent to the unrestricted transform up to logarithmic factors.

The superposition that drives the reduction is just the unique trivial
Young label. In particular no preparation of individual columns
$|\widehat g\rangle$ is needed. Sections 5–8 give partial circuits and
quantify where their promises or local updates cease to suffice.

## 1. Moving an alternating mask by local swaps

For masks $I,J\subseteq[N]$ define
$$
 D_{I,J}|\widehat g\rangle=(-1)^{|I\cap gJ|}|\widehat g\rangle .
$$
We first implement this operation coherently with $I,J$ in ordinary
bit registers. All mask sums below are over $\mathbb F_2$.

For odd $N$, put $u=(|I|+|E|)\bmod2$, $I'=I\oplus u\mathbf1$.
Define $v,J'$ similarly. The two new masks have the parity of $E$ and
$$
       D_{I,J}=(-1)^{u|J|+v|I|+uv}D_{I',J'}.
                                                               \tag{3}
$$
Write $d=I'\oplus E$. Since $d$ has even weight,
$$
 d=\bigoplus_{i=1}^{N-1}t_i(e_i+e_{i+1}),\qquad
                  t_i=\sum_{h\le i}d_h\bmod2 .
$$
Separate the selected edges of this path into two matchings according
to the parity of $i$. Let $P_1,P_2$ be the respective products of
adjacent swaps. Every edge straddles $E$, so
$$
       I'=E\oplus P_1E\oplus P_2E .
$$
Use $P_0=1$ and define $Q_s$ for $J'$ in the same way. Bilinearity
now gives exactly nine factors
$$
 D_{I',J'}=\prod_{r,s=0}^2 D_{P_r E,Q_s E},\qquad
 D_{P E,Q E}=(L_P R_Q)D(L_P R_Q)^\dagger ,                    \tag{4}
$$
where $L_P R_Q|\widehat g\rangle=|\widehat{P g Q^{-1}}\rangle$.
Indeed the conjugated exponent is $|E\cap P^{-1}gQE|$.
In the real Young convention the two actions in (4) are
$\rho_\lambda(P)$ on the first index and $\rho_\lambda(Q)$ on the
second. This also fixes the direction for later use of the left action.

All swaps within one matching have disjoint label pairs. Using
tableaux stored by box coordinates for each label, the Young generator
has diagonal entry the reciprocal of the content difference and
positive off-diagonal entry equal to the complementary square root.
Same-row and same-column pairs give $+1$ and $-1$. The two orientations
of a swappable pair can be placed in a common order with one orientation
bit, rotated and decoded. This takes polylogarithmic work per pair.
Mask-controlled layers therefore cost $\widetilde O(N)$, including
prefix parities, (3), rotation synthesis and reversal of the controls.
No operation needs random access to a tableau.

For $N\equiv2\bmod4$ the size of $E$ is odd. Omit the complement
step and use two translated masks for even $I$ and three for odd $I$.
Explicitly take $d=I\oplus (|I|\bmod2)E$ and omit the $P_0 E$ summand
if $I$ is even. The same rule applies to $J$. To maintain the fixed
nine-call schedule, swap the data with a spare eigenstate for each
unused call, swap back and cancel its known phase. One eigenstate is
the Fourier transform of the uniform superposition on
$\{g:gE=[N/2]\}$, with eigenvalue $(-1)^{\lfloor N/4\rfloor}$.
Two uniform permutations of half size give this coset state. Its
Fourier support has at most two rows by left invariance under
$S_{[N/2]}\times S_{[N]\setminus[N/2]}$ and Pieri, so the
[promised hook transform](../growth/hook-recursion.md) prepares and erases
the spare in $\widetilde O(N)$ gates. The
[identity column](../growth/plancherel-path.md) would also work.

## 2. Reading a hidden permutation without measuring it

On $|\widehat g\rangle$, sandwich the variable-mask phase between
Hadamards on the $J$ register. Since the exponent is the binary inner
product of $g^{-1}I$ with $J$, this adds $g^{-1}I$ into $J$ by XOR.
The other Hadamard sandwich adds $gJ$ into $I$. In particular the
two operations in sequence give
$$
 |\widehat g\rangle|I\rangle|0\rangle
 \ \longmapsto\ |\widehat g\rangle|I\rangle|g^{-1}I\rangle
 \ \longmapsto\ |\widehat g\rangle|0\rangle|g^{-1}I\rangle .    \tag{5}
$$
This uses 18 calls. The argument holds on a basis and hence for
superpositions entangled with any reference.

Encode each point of $[N]$ by a distinct $b=\lceil\log_2 N\rceil$ bit
string, with $A_j$ the one-set of bit $j$. For an input $h\in S_n$ pad
by fixed points to $\bar h\in S_N$. Send $h$ to the $b$ masks
$\bar h A_j$, erasing $h$ since the bits at position $x$ identify
$\bar h^{-1}(x)$. This conversion in either direction costs
$\widetilde O(N)$ by reversible sorting. Prepare the trivial Fourier
label, equivalently $(N!)^{-1/2}\sum_g|\widehat g\rangle$.
Use the **same** Fourier register in (5) for every bit. Decode the
resulting words as a full permutation of $[N]$. This gives the isometry
$$
 U|h\rangle=\frac1{\sqrt{N!}}\sum_{g\in S_N}
                     |\widehat g\rangle\,|g^{-1}\bar h\rangle . \tag{6}
$$
There is no attempt to discard a readable copy of a hidden $g$.

## 3. Exposing the two Young indices

For $k\in S_n$, substituting $g=\bar k g'$ in (6) gives
$U L_k=(L_{\bar k}\otimes I)U$. Restrict the first Young tableau of the
Fourier register to its first $n$ entries. The adjacent generator rule
on these entries is exactly the Young action for their prefix shape
$\lambda$, with the suffix, terminal shape, other tableau and decoded
word all spectators. The prefix shape is computed by sorting.

Thus $U$ meets the [one-sided condition](one-sided.md#1-the-precise-one-sided-condition).
By Schur's lemma there are isometries $M_\lambda$ such that
$$
 U F_n^\dagger|\lambda,P,Q\rangle
    =|\lambda,P\rangle\, |M_\lambda(Q)\rangle .
$$
For completeness, save $P$, substitute the column-reading tableau $C$
in its place and apply $U^\dagger$. Invert the resulting permutation,
which exchanges the real Fourier indices, then apply $U$ again. The
visible index is now $Q$ and the spectator is $M_\lambda(C)$.
The [signed orbit seed](one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
prepares $F_n^\dagger|\lambda,R,C\rangle$ for row-reading $R$ in
$\widetilde O(n)$ gates controlled by $\lambda$. Follow this seed by $U$
and reverse the combined preparation on the fixed $R$ and the remaining
spectator, leaving $\lambda,P,Q$ clean. This is four uses of $U$ or
$U^\dagger$, each with $18b$ calls, giving (2).

Each inverse is applied to an ideal image in the hybrid argument.
In particular one needs the stated accuracy of a clean phase on
arbitrary Young inputs and its adjoint on their images. Taking the
constant in $\delta$ small enough and distributing the rest of the
error over the polynomially many elementary operations suffices.
All auxiliary sizes and synthesis precisions in this reduction are
polylogarithmic per record.

## 4. A single restricted ordering sign

For a subset $A$ let $\eta_A(g)$ be the sign of the sequence
$(g^{-1}(a):a\in A\text{ in increasing order})$. Stable gathering of
a sorted subset $A=\{a_1,\ldots,a_k\}$ to the front has sign
$(-1)^{\sum_i(a_i-i)}$. Gather $E$ in the domain of $g^{-1}$ and
$g^{-1}E$ in its range. The two diagonal blocks have signs
$\eta_E(g),\eta_{E^c}(g)$, hence
$$
 \operatorname{sgn}(g)
 =(-1)^{\sum_{i\in E}i+\sum_{j\in g^{-1}E}j}
                  \eta_E(g)\eta_{E^c}(g).
$$
The first sum is even and the second counts odd preimages modulo two.
Consequently
$$
 (-1)^{|E\cap gE|}
      =(-1)^{|E|}\operatorname{sgn}(g)\eta_E(g)\eta_{E^c}(g). \tag{7}
$$
For even $N$, the single adjacent layer $r=(1,2)(3,4)\cdots(N-1,N)$
exchanges $E$ and $E^c$ in increasing order. Thus $\eta_{E^c}(g)$
is $\eta_E(rg)$, implemented by conjugating the fixed $\eta_E$ gate
by $L_r$. The factor $\operatorname{sgn}(g)$ itself has a
$\widetilde O(N)$ circuit in Young coordinates. Transpose both
tableaux and multiply by the product of their row-reading permutation
signs. Indeed transposition reverses contents and the reading sign
changes across every permitted swap. The resulting signed transposition
intertwines each generator with the negative of its transpose-shape
generator. Applying it on both indices therefore gives exactly the
sign character, with any shape-dependent sign cancelling. Permutation
parity and transposition are obtained by sorting.

The scalar $\eta_E(g)$ also has the exterior-power expression
$$
 \eta_E(g)=\sum_{|X|=|E|}\langle E|\bigwedge^{|E|} P_g|X\rangle ,
$$
where $P_g$ permutes the point basis and wedges use increasing order.
Only $X=g^{-1}E$ contributes. This expression does not directly give a
unit-normalized preparation for the sum. Preparing a uniform wedge and
projecting onto $E$ would lose $\binom N{|E|}^{-1/2}$ in amplitude.

## 5. A partial circuit and a limit of truncation

Write $\mathcal H_{a,b}$ for the Young Fourier space of shapes with
$\lambda_{a+1}\le b$ and $\Pi_{a,b}$ for its projector. For every
fixed $I,J$,
$$
             D_{I,J}\,\mathcal H_{a,b}\subseteq\mathcal H_{2a,2b}.
                                                               \tag{8}
$$
To see this, let $\Pi(g)$ be the unsigned action on binary words by
permuting positions. The function multiplying a group coefficient is
$$
           \sum_X(-1)^{|I\cap X|}\langle X|\Pi(g)|J\rangle.
$$
Products of coefficients are coefficients of tensor products.
Every allowed carrier occurs in the
[signed word representation](../growth/hook-recursion.md#1-the-signed-word-transform)
on $a$ positive and $b$ negative letters. Its tensor product with the
binary words has a basis of pairs $(x_i,z_i)$ of old letter and bit.
Conjugate by the diagonal sign counting inversions of the bits within
each negative letter, namely
$$
 (-1)^{\#\{i<j:\ x_i=x_j\text{ negative},\ z_i>z_j\}} .
$$
Under an adjacent exchange this toggles the sign precisely for two
distinct bits of the same negative letter. The original action supplied
a sign for all equal negative letters. Their product is now the signed
word action for the doubled alphabet, with a sign only for equal
negative *pairs*. Its constituents lie in the doubled hook by signed
Pieri, proving (8).

Consequently the promised inverse hook QFT, a mask phase by a sorted
join, and the forward QFT on the doubled hook implement $D_{I,J}$
at cost $\widetilde O(N(a+b)^2)$ on $\mathcal H_{a,b}$. The promise
allows masks entangled with the data. The same argument works for the
whole in-place mask action (5), since each matrix entry in the mask
register is a coefficient of the binary position representation.
For $\eta_E$ the auxiliary action is the signed binary word
representation with one negative letter for points in the subset and
one positive letter for the others. The pairs again have $a+b$ letters
of each sign after a diagonal gauge change. Indeed, any two different
pair symbols exchanged by an adjacent swap acquire the same inherited
sign in either order. Count inversions for each unordered pair of
distinct symbols that has inherited sign $-1$ to cancel just these
signs. On equal symbols the signs multiply. Thus the same partial
circuit works with output hook $(a+b,a+b)$ for (7)'s restricted sign.

The obstruction to using only small hooks in (6) can be located
**before the last bit**. For fixed computational $h$ the final Fourier
register is maximally mixed, since $g\mapsto g^{-1}\bar h$ is a
bijection. If $\Psi$ is the joint state just before the last full mask
action $V$ in (5), inclusion (8) for $V$ implies, with identities on
all spectators understood,
$$
 \|\Pi_{a,b}\Psi\|^2
 \le \|\Pi_{2a,2b} V\Psi\|^2
 =\frac{1}{N!}\sum_{\lambda_{2a+1}\le2b}d_\lambda^2
 \le\frac{[2(a+b)]^{2N}}{N!}.                                 \tag{9}
$$
The inequality on the left follows by inclusion of the ranges of
orthogonal projectors after conjugation by $V$. The one on the right
uses the dimension of the doubled word space. It is exponentially
small for $a+b=o(\sqrt N)$, including any polylogarithmic alphabet.
Conversely the first $j$ bits need only height $2^j$ by (8) and
the trivial starting shape. The partial implementation therefore
gives a cheap initial segment, but replacing the last input by a state
supported on small hooks loses almost its entire norm. This bounds
one strategy for implementing (1) and leaves its general gate cost open.

## 6. Unrestricted point tests and the cost of composing them

One smaller phase has a quasilinear circuit with **no shape promise**.
For coherent $i,j$ one can implement
$$
         |\widehat g\rangle\longmapsto
                (-1)^{[g(j)=i]}|\widehat g\rangle
                                                               \tag{10}
$$
in $\widetilde O(N)$ gates. This is the one-box case of
[Fourier extension](../growth/fourier-extension.md), which also treats
prescribed terminal intervals. Here is a direct construction.

First take $i=j=N$. The negative eigenspace is the Fourier image of
the embedded $\mathbb C[S_{N-1}]$. An orthonormal basis is
$$
 \sum_{\lambda\searrow\mu}\sqrt{\frac{d_\lambda}{N d_\mu}}\,
       |\lambda,A+(\lambda/\mu),B+(\lambda/\mu)\rangle ,
                 \qquad \mu\vdash N-1,\quad A,B\in{\rm SYT}(\mu).
                                                               \tag{11}
$$
Here $+$ appends label $N$. Apply $F_{N-1}^\dagger$ to a basis vector,
embed and apply $F_N$ to obtain (11) directly by the Young restriction
rule and orthogonality. This argument only identifies the projector.
Its implementation requires no call to those transforms.

Compare the penultimate shapes of the two tableaux. If they differ,
act trivially. Otherwise retain their common shape and both prefixes,
and regard the last box as a single register. Reflect about the
addable-box state (11) by inverse preparation, a minus on zero and
forward preparation. All addable and removable contents are extracted by
sorting the shape data. There are at most $1+\sqrt{2N}$ of each kind.
For addable $x$ its probability is
$$
 \frac{\prod_{y\ {\rm removable}} |x-y|}
      {\prod_{z\ {\rm addable},\,z\ne x}|x-z|}
$$
by the hook dimension formula. All pairs cost $O(N)$ evaluations.
Summing logarithms to $O(\log(N/\epsilon))$ fractional bits with a
sufficient constant gives inverse-polynomial relative precision even
after summing the terms and exponentiating. Each legal probability
is at least $1/N$ by branching. Conditional prefix sums and rotations
on the padded list prepare its positive square roots with the required
vector error, avoiding divisions on empty branches. The lists can be
uncomputed against the prefixes. Moving $N$ to $i$ on the left and
to $j$ on the right needs just two adjacent sweeps, each of length
at most $N-1$, by the same conjugation as (4).

**Lower bound in a specified circuit model.** Let free gates preserve
the Young shape of the Fourier register. They may mix all its other
indices and arbitrary ancillary systems, including by controlled left
and right actions. Charge $m$ for a gate diagonal in the hidden
$|\widehat g\rangle$ basis if every matrix entry on the auxiliary
registers is a linear combination of products of at most $m$ point
indicators $[g(j)=i]$. This includes (10) and coherent lookups of
images or preimages, with charge one. If such a circuit implements
(1) to clean error $\epsilon<1$, its total charge $t$ satisfies
$$
              \boxed{t\ \ge\ \lfloor N/2\rfloor
                       -\frac12\sqrt{N/(1-\epsilon^2)}.}        \tag{12}
$$

Indeed each point indicator is a coefficient of the point permutation
module. Tensoring a Young carrier with that module is restriction
to $S_{N-1}$ followed by induction to $S_N$, by the coset tensor
identity. Concretely $g\otimes v$ in the induced space maps to
$|g(N)\rangle\otimes \rho_\lambda(g)v$. Each tensoring can shorten
the first row by at most one by ordinary branching. Starting at the
trivial label, the circuit therefore has support only where
$\lambda_1\ge N-t$, regardless of the work registers.

Set $k=\lfloor N/2\rfloor$. The ideal output on this input has
coefficients $f(g)/\sqrt{N!}$ in the hidden basis, with
$f(g)=(-1)^{|E\cap gE|}$. It lies on shapes $(N-j,j)$, $0\le j\le k$,
by invariance under the subgroup preserving $E$ on the right and Pieri.
Let $J$ denote this random second-row length on measurement. The
central operator $\sum_{p<q}(1-L_{(p,q)})$ has eigenvalue
$j(N+1-j)$ by summing Young contents. Of all transpositions, exactly
$k(N-k)$ straddle $E$. Each of these flips $f$ precisely when the two
points also straddle the uniform subset $gE$, an event of probability
$2k(N-k)/(N(N-1))$. All other transpositions preserve $f$. It follows
that
$$
 \mathbb E[J(N+1-J)]=\frac{4k^2(N-k)^2}{N(N-1)} .
$$
Subtracting from the largest eigenvalue $k(N+1-k)$ yields
$$
 \mathbb E[(k-J)^2]\le
 \mathbb E[(k-J)(N+1-k-J)]
 =\begin{cases}
 k(k-1)/(2k-1)&N=2k,\\
 k^2/(2k+1)&N=2k+1
 \end{cases}
 \le N/4 .
$$
For $t<k$, the squared mass in the circuit's allowed support is thus
at most $N/[4(k-t)^2]$. The omitted probability is at most
$\epsilon^2$ if the circuit succeeds, proving (12).

This explains why a sequence of cheap, small point updates still
needs linear total degree even with unlimited within-shape work.
It does not bound the cost of a gate that changes many boxes at once,
or prove a superlinear gate lower bound.

## 7. Linear calls even for arbitrarily long simultaneous equality tests

[Fourier extension](../growth/fourier-extension.md) can test a conjunction
of many prescribed point equalities at once. Counting its full degree
in (12) leaves open whether a few such tests can suffice. In fact,
there is a linear **call** lower bound even if each conjunction costs one.

Keep arbitrary shape-preserving gates free as in §6. A query reflects
about all permutations satisfying $g(j_s)=i_s$ simultaneously for any
list of distinct inputs and distinct outputs. Empty lists are allowed.
Allow a coherent direct sum of queries controlled by work registers,
even with different list lengths. This includes writing the predicate
into a bit by the Hadamard sandwich with a controlled query. The bound
for $T$ queries implementing (1) to clean error $\epsilon$ is
$$
 \boxed{\displaystyle T\ge
       \frac{(1-\epsilon)\lfloor N/4\rfloor-\sqrt N/2}{2\sqrt 6}.} \tag{13}
$$
In particular $T=\Omega(N)$ at any fixed error less than one. This
model allows unrestricted processing *within* each shape between
queries, including arbitrary changes of the tableau and ancillary
registers. It does not allow arbitrary other changes of shape for free.

Write $a=\lceil3N/4\rceil$, $b=N-a$, and define the diagonal observable
$A(\lambda)=(\lambda_1-a)_+$, also on smaller shapes with the **same**
threshold $a$. A query specifying $N-m$ assignments is conjugate by
left and right actions to
$$
 R_m=I-2P_m,\qquad P_m=W_{m,N}W_{m,N}^\dagger,\qquad
 W_{m,N}=F_N\iota_{m,N} F_m^\dagger ,
$$
where $\iota_{m,N}$ fixes the last $N-m$ points. The conjugating
actions preserve $A$. A column of $W_{m,N}$ appends the same box
sequence to both initial tableaux. Its squared amplitudes follow
ordinary Plancherel growth from the given shape, by iterating (11).
Distinct columns have disjoint label supports since the two initial
tableaux are still their prefixes.

At a stage with shape $\sigma$, the first row can increase $A$ only
if $\sigma_1\ge a$. There are then at least $N/2$ boxes in the
uncovered tail of the first row since
$\sigma_1-\sigma_2\ge 2\sigma_1-N$. The probability of adding to
this row is the product of $h/(h+1)$ over all its old hook lengths
$h$, by the hook formula. The uncovered tail alone gives
$$
    \Pr(\Delta A=1\mid\sigma)
       \le \frac{1}{\sigma_1-\sigma_2+1}\le \frac2N .
$$
When $\sigma_1<a$, the increment vanishes. For the full increase
$X$ over at most $N$ steps we get $\mathbb E X^2\le 2+4=6$.
Indeed the diagonal terms sum to at most two and each distinct pair
has joint probability at most $(2/N)^2$ by conditioning at the
later step. No independence assumption is required.

Use $A_m$ for the input observable. Disjoint column supports make
the operator norm of $A W_{m,N}-W_{m,N} A_m$ the maximum column
norm, hence at most $\sqrt 6$. For any orthogonal projector $P$,
$\|[A,P]\|=\|(I-P)AP\|$ by the off-diagonal block form. Consequently
$$
 \|[A,R_m]\|=2\|(I-P_m) A W_{m,N}\|\le 2\sqrt6 .
$$
The bound holds on controlled direct sums by taking the maximum
over controls. This uniform bound is the reason a very long
conjunction cannot evade the argument. A [second-moment
extension](../growth/tilted-blocks.md#a-lower-bound-for-using-the-new-subgroups-only-as-reflection-tests)
also allows testing membership in a translated product of small
groups and one arbitrarily large factor.

Finally put $B=bI-A$. It annihilates the trivial input and has norm
at most $b$. By the commutator bound, $\|B\psi\|$ grows by at most
$2\sqrt6$ per call and is unchanged by a free unitary. On the ideal
target $\phi=D|\mathrm{triv}\rangle$, $A=(b-J)_+\le k-J$ on its
two-row support. Section 6 gives $\|A\phi\|\le\sqrt N/2$, so
$\|B\phi\|\ge b-\sqrt N/2$. An output within $\epsilon$ of this
target loses at most $b\epsilon$ in the last norm. This proves (13)
already on one input. The conclusion is a restriction on circuits
composed from the specified queries and free gates, independent of
the detailed cost of an individual query.

### Including the global sign for free

For $N\ge3$ both (12) and (13) still hold if free gates mix the
entire pair of shapes $\{\lambda,\lambda'\}$ with arbitrary work,
where $\lambda'$ denotes transposition. In particular the explicit
global sign gate of §4 is free. Replace $\lambda_1$ in the two
proofs by $\max(\lambda_1,\lambda'_1)$. Each restriction and
reinduction still decreases this maximum by at most one. In the
drift argument at most one side of a diagram of size at most $N$
can reach $a$, since $2a-1>N$. Only that side can increase the
potential and the same hook estimate applies after transposition.
On every two-row target shape at $N\ge3$ the maximum is its first
row, so neither final estimate changes.

## 8. Giving away every small-hook unitary

There is a way to evade the previous *witness*. On the trivial
input alone, (8) gives a fast circuit reaching all required shapes.
To account for this, take an integer $d\ge1$ with $128d^2\le N$.
Grant **every unitary on the combined Durfee-size-at-most-$d$ sector**
for free, including arbitrary mixing between all its shapes with work
registers. On the rest, keep arbitrary mixing within transposed pairs
as in §7. Still count each coherent prescribed-list equality query
as one, independent of length. In this model the number of queries
for (1) at any fixed clean error $\epsilon<1$ satisfies
$$
                   \boxed{T=\Omega_\epsilon(N/d^2).}           \tag{14}
$$
For polylogarithmic $d$ this remains nearly linear. The free sector
covers every hook $\lambda_{a+1}\le b$ with $a,b\le d$.
This statement concerns operations preserving the whole free sector.
It does not prescribe the extension of a promised isometry outside
its promise, or charge an arbitrary circuit by its number of subroutines.

### The phase moves a wide class of inputs away from very long rows and columns

Let the input be maximally mixed on any fixed shape $\lambda$, with
both tableau indices included. It can be purified by an untouched
reference. Write $S=\sum_\tau L_\tau$ for the sum over transpositions,
$M=\binom N2$, and let $H=M-k(N-k)$ count the transpositions internal
to $E$ or $E^c$. Set $r_\pi=\chi_\lambda(\pi)/d_\lambda$ and denote
by $r$ and $r_{22}$ the values on a transposition and on two disjoint
transpositions. All are bounded by one in absolute value.

For the **output** of $D$ on this input, tracing in the hidden basis gives
$$
 \mathbb E L_\pi
 =r_\pi\,\frac{1}{N!}\sum_g f(g)f(\pi g)
 =r_\pi\,\frac{[z^u]\,(1-z)^k(1+z)^{N-k}}{\binom Nu},
 \qquad u=|E\mathbin{\triangle}\pi^{-1}E|.                   \tag{15}
$$
Indeed the input density entry between $g$ and $\pi g$ is
$r_\pi/N!$ by matrix orthogonality. The sign product counts the
intersection of a fixed $u$-set with a uniform $k$-set. One can
equivalently sample a uniform $u$-set against a fixed $k$-set, giving
the displayed coefficient. At $u=0$ the ratio equals one. At $u=2,4$
its numerator is respectively $-k,\binom k2$, hence it is $O(1/N)$.

In $S^2$ there are $O(N^3)$ ordered pairs with overlapping supports.
For disjoint pairs, $u=0$ precisely when both swaps are internal.
All other pairs of disjoint swaps have $u=2$ or $4$. Thus
$$
 \mathbb E S=Hr+O(N),\qquad
 \mathbb E S^2=H^2r_{22}+O(N^3).
$$
On the input $S$ is the scalar $Mr$. The same disjoint-pair count
without the sign product gives $M^2r^2=M^2r_{22}+O(N^3)$.
Consequently the output variance is $O(N^3)$ uniformly in the input
shape, and $|\mathbb E S|\le N^2/4+O(N)$.

On a shape $\nu$ with first row $w$, the eigenvalue of $S$ is the
sum of contents, at least $\binom w2-\binom{N-w+1}2$. The latter
is attained by putting all other boxes in the first column.
Transposition negates the sum. Chebyshev's inequality therefore gives
$$
       \Pr\big[\max(\nu_1,\nu'_1)>7N/8\big]=O(1/N) .            \tag{16}
$$
Indeed the event forces absolute content sum at least
$3N^2/8-O(N)$.

### A potential that ignores all small hooks

Set $c=\lfloor N/(64d)\rfloor\ge2d$, $a=\lceil7N/8\rceil$ and $b=dc$.
For any diagram of size at most $N$, define
$$
 U(\sigma)=\sum_{i>d}(\sigma_i-c)_+,\qquad
 A(\sigma)=\max_{\gamma\in\{\sigma,\sigma'\}}
             \min\{b,(\gamma_1-a)_+,U(\gamma)\}.
$$
This vanishes on Durfee size at most $d$, is invariant under
transposition and is nondecreasing in every addition, with increments
at most one. Start on the fixed shape
$$
               \lambda=(N-4dc,(2c)^{2d}).
$$
It has first row at least $15N/16$ and at least $dc$ boxes below row
$d$ and to the right of column $c$, so $A(\lambda)=b$. On the output
of $D$, (16) gives $A=0$ with probability $1-O(1/N)$.

It remains to bound the drift of $A$ in one equality query. Here is a
useful simultaneous estimate. In Plancherel growth from any $\sigma$
of size at most $N$, the probability of adding to **any** row of
current length at least $c$ is at most $4N/c^2$. Write
$\ell=\ell(\sigma)$, $x_i=\sigma_i+\ell-i$, and let $L$ be the number
of rows of length at least $c/2$. For a row of length at least $c$
the dimension ratio is
$$
 q_i=\frac1{x_i+1}\prod_{j\ne i} \left(1+\frac1{x_i-x_j}\right).
$$
A blocked row gives zero. For $j>L$ the distance is at least
$c/2+j-i$, so
$$
 \frac1{x_i+1}\prod_{j>L}\left(1+\frac1{x_i-x_j}\right)
 \le\frac1{x_i+1}\frac{c/2+\ell-i+1}{c/2+L-i+1}\le\frac2c .
$$
The remaining products are nonnegative and sum over all $i\le L$
to $L$. They are the residues of
$\prod_{j\le L}(z-x_j+1)/(z-x_j)$, whose coefficient at $1/z$ is $L$.
Since $L\le2N/c$, this proves the estimate. It applies equally to
columns.

A growth step can increase $A$ only by increasing the long-row term
or the count $U$ in one of the two orientations. The former has
conditional probability at most $2/N$ as in §7, and the latter
requires a row of length at least $c$. Taking a union bound over
both orientations gives probability $O(d^2/N)$ per step. Thus the
increase over a full extension has second moment $O(d^2+d^4)=O(d^4)$
by the same conditioning argument as in §7. Disjoint column supports
give $\|[A,R_m]\|=O(d^2)$, uniformly over all lengths, conjugations
and coherent controls.

On the purified input, $bI-A$ has norm zero when applied to the
state. On the ideal output its norm on the state is at least
$b\sqrt{1-O(1/N)}$. The error can cost at most $b\epsilon$.
Every free gate commutes with $A$, and $b=\Theta(N)$, proving (14).

The same free-sector enlargement also admits a linear **total point
degree** bound in the model of §6. A single restriction and
reinduction connects two shapes extending a common parent. Both
increments of $A$ from that parent are zero or one, so this changes
$A$ by at most one. Total degree $t<b$ leaves the state supported
on $A>0$. By (16) it misses squared mass $1-O(1/N)$ of the ideal
output on the purified input. Thus $t\ge b$ for fixed $\epsilon<1$
and sufficiently large $N$.

## Finite checks

[The reference code](../../../experiments/mask_phase.py) and
[tests](../../../tests/test_mask_phase.py) check the two matching layers, the
nine conjugations using actual Young generators, both Walsh queries,
restriction with padding and the four-use cleanup against dense Fourier
matrices. They also test (7), signed tableau transposition, the spare
eigenstate, the forbidden matrix blocks in (8), the projector (11),
the second-row moment in (12), the commutator estimate of §7, the
mixed-shape identity (15) and the wide-row estimate. The dense checks
validate conventions and identities at small sizes. They are not
circuit cost estimates.
