# A direct parity factorization using one balanced hook

Fix even $N=2k$, the even points $E=\{2,4,\ldots,N\}$ and
$|\widehat g\rangle=F_N|g\rangle$ in the real Young basis. Consider
$$
       D|\widehat g\rangle=(-1)^{|E\cap gE|}|\widehat g\rangle.
$$
This gives a direct representation-theoretic factorization of
[the fixed phase](mask-phase.md). Its only unspecified coupling
is the **one-sided Kronecker transform** of an arbitrary Young
carrier with the *one* hook
$$
                          H=(k+1,1^{k-1}).
$$
Let $C(N,\delta)$ be the cost of this coherent family, with its
adjoint, to clean isometry error $\delta$. Let $B(N,\delta)$ be the
cost of positive equal-tableau Bell states of arbitrary shape.
Then the direct circuit has cost
$$
               8 C(N,\delta)+4 B(N,\delta)+\widetilde O(N),
               \qquad \delta=\Theta(\epsilon).                \tag{1}
$$
The [sparse-shape preparation](../growth/sparse-tableau.md) is a proposed
way to make $B$ quasilinear. Section 5 gives a separate construction
of the **full transform** using $4(\lceil\log_2 N\rceil-1)$ hook
calls, bypassing the Bell preparation and the phase oracle. The
coupling is allowed **independent, complex, opaque output copy
encodings in the two directions**. No dimension ratio incurs an
amplification cost. An odd input uses one extra point via §4.

The factorization isolates a synthesis target. It does not establish
a quasilinear circuit for the required one-sided hook transform.
The [short-arm construction and selection rule](point-hook.md)
explain why one large transition and a few small ones do not
suffice in a shape-support model. An alternative
[spin embedding](../spin/spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls)
would suffice with efficient terminal exchanges and suitable padding.

## 1. An exterior action with exact phase cleanup

Let $\mathcal W=\bigwedge^k\mathbb C^N$, with increasing wedge basis
$|X\rangle$ on $k$-subsets. Let $B(g)=\bigwedge^k P_g$, where
$P_g e_i=e_{g(i)}$. Define
$$
 \mathcal C|\widehat g\rangle|X\rangle
       =|\widehat g\rangle B(g)|X\rangle,\qquad
 Z_E|X\rangle=(-1)^{|E\cap X|}|X\rangle.
$$
Then
$$
 \mathcal C^\dagger(I\otimes Z_E)\mathcal C
       |\widehat g\rangle|E\rangle
             =(-1)^{|E\cap gE|}|\widehat g\rangle|E\rangle.    \tag{2}
$$
Indeed $B(g)|E\rangle$ is a single basis vector $|gE\rangle$
times its ordering sign. The reciprocal ordering sign cancels
when returning the auxiliary register. This uses no sum projected
onto a rare subset. The only operation between the two actions
is the product of single-mode signs at even positions.

## 2. Coupling an exterior register with just one hook oracle

Put $v_1=N^{-1/2}\sum_i e_i$ and, for $2\le j\le N$, put
$$
      v_j=\frac{\sum_{i<j}e_i-(j-1)e_j}{\sqrt{j(j-1)}} .
$$
In the order of these modes the $k$th exterior power splits
according to whether the constant mode is occupied. For
$r=k-1$ with that mode, or $r=k$ without it, the resulting
Young shape is $(N-r,1^r)$. Its first column below the top
cell consists of exactly the occupied labels $j>1$ in order.

To verify the full Young convention, $s_i=(i,i+1)$ for $i>1$
acts on $v_i,v_{i+1}$ by
$$
  \begin{pmatrix}1/i&\sqrt{1-1/i^2}\\
          \sqrt{1-1/i^2}&-1/i\end{pmatrix}
$$
and fixes all other modes. The exterior action is $+1$ if
both sites are empty and $-1$ if both are occupied. For one
occupied site there is no intervening fermion sign. The content
difference $c_{i+1}-c_i$ is $i$ when $i$ alone is in the column,
and $-i$ in the reverse case. At $i=1$ the action simply negates
$v_2$. These are exactly the standard Young matrices.

The basis change is inexpensive. Accumulate the normalized sum
of the first $j-1$ point modes and mix it with the next point
using the adjacent two-mode matrix
$$
     \frac1{\sqrt j}\begin{pmatrix}1&-\sqrt{j-1}\\
                                \sqrt{j-1}&1\end{pmatrix}.
$$
This emits $v_j$ and leaves the new running sum on the next wire.
Move the last sum to the front by fermionic swaps. Each two-mode
matrix acts on the one-particle sector, by its determinant on
the two-particle sector and by identity on the vacuum. Both
the forward and reverse networks use $O(N)$ elementary rotations
and swaps before synthesis. Convert occupied labels to a tableau
and back by sorted prefix ranks.

The two shapes are $H$ and $H'$, its transpose. For any shape
$\eta$, signed tableau transposition $S_\eta$ satisfies
$$
      S_\eta\rho_\eta(g)=\operatorname{sgn}(g)
                                  \rho_{\eta'}(g) S_\eta.
$$
Use the sign of the row-reading permutation of the original
tableau. Each legal adjacent exchange reverses this sign and
transposition negates contents, proving the formula. On the
$H'$ branch apply $S_H^\dagger$ before the hook coupling, and
apply $S_\eta$ to its output carrier of shape $\eta$. The two
twists cancel. Keep that branch bit as part of the spectator.
Thus one unconditional hook coupling, with quasilinear basis
changes, implements a one-sided coupling $U_\lambda$ of
$[\lambda]\otimes\mathcal W$. There is no separate hook call
on the second branch.

## 3. Reversing a copy space without knowing its basis

This step works for *any* real orthogonal representation $B$.
For fixed input carrier $[\lambda]$, write the entries of its
one-sided extractor into shape $\mu$ as
$$
       A_{R a;P i}=
          \langle\mu,R,a|U_\lambda|P,i\rangle .
$$
Here $P$ ranges over $[\lambda]$, $R$ over $[\mu]$, $i$ over
$B$, and $a$ over an arbitrary ambient workspace. Let
$T_{P b;R i}$ be the entries of the other extractor $U_\mu$
into shape $\lambda$. Only the one-sided intertwining property
of [§1 of the general reduction](one-sided.md#1-the-precise-one-sided-condition)
is assumed. Write $L$ for the actual copy subspace of the
$a$ register. The range in shape $\mu$ is $[\mu]\otimes L$.
Define $L'$ similarly for $b$.

For any $z\in L$ implement this operation, coherently in
$\lambda,\mu$.

1. Prepare $\Phi_\mu=d_\mu^{-1/2}\sum_R|R,R\rangle$ and apply
   $U_\lambda^\dagger$ to one copy of the tableau and $z$,
   supplying the shape $\mu$. This gives a normalized invariant
   tensor in $[\mu]\otimes[\lambda]\otimes B$ for unit $z$.
2. Apply $U_\mu$ to the other $\mu$ tableau and the $B$
   register. Invariance forces its output shape to be $\lambda$
   and the two $\lambda$ indices to be exactly $\Phi_\lambda$.
   Erase that Bell pair. The remaining register belongs to $L'$.

This implements an isometry $G:L\to L'$. Reversing the construction
starts with any vector in $L'$ and produces the first invariant
tensor in the reverse orientation, so $G$ is onto. The reason
the intermediate inverse is legal is that $\Phi_\mu$ pairs
**all** standard indices with the same copy state. There is no
test for the coordinate encoding of $L$ or $L'$.

For normalization, uncompute the second coupling in the
invariant-tensor equality for this procedure. Componentwise,
for $z\in L$,
$$
  \sum_b\overline{T_{P b;R i}}(Gz)_b
       =\sqrt{d_\lambda/d_\mu}
                         \sum_a\overline{A_{R a;P i}}z_a .    \tag{3}
$$
This equality is of linear maps on the physical copy subspace,
including arbitrary complex copy phases. It need not hold on
unused workspace coordinates.

### The four calls for one signed action

Use $U_\lambda$ on the second Young index $Q$ and exterior
input $j$. For its output $(\mu,S,a)$, apply $G$ on $a$ and
then $U_\mu^\dagger$ on $(\lambda,P,b)$, with the first input
index $P$ in the reciprocal output slot. Keep $\mu$ as the new
shape. The two tableaux are now $R,S$, and $i$ is the exterior
output. Equation (3) gives its entries
$$
  \langle\mu,R,S,i|\mathcal C|\lambda,P,Q,j\rangle
    =\sqrt{\frac{d_\lambda}{d_\mu}}
       \sum_a\overline{A_{R a;P i}} A_{S a;Q j}.              \tag{4}
$$
To check (4) directly, multiply $\rho_\lambda(g)_{P,Q}$ by
$B(g)_{i,j}$ and insert $U_\lambda$ and its adjoint in the
tensor product representation. Expanding each resulting
$\rho_\mu(g)_{R,S}$ in Fourier coordinates gives precisely
(4), with the square root coming from the two Fourier
normalizations. Equivalently the physical construction maps
$|\widehat g\rangle|j\rangle$ to
$|\widehat g\rangle B(g)|j\rangle$ on every column. The
$U_\lambda$ output copy need never be measured.

Retain the old shape only until it is consumed by the last
inverse. A copied control for the two Bell preparations is
removed against the corresponding shape field while that field
is still present. Every other temporary field is computed from
persisting labels or is part of the work erased by an inverse.
Equation (4) uses four calls and the two Bell operations in $G$.
Together with (2) this proves (1). It is important to charge
the two calls within $G$ even if the two coupled shapes coincide.
When the two decompositions have different opaque gauges, simply
wiring $a$ into the $b$ input would generally be wrong.

## 4. One fixed pair and odd sizes

For odd $n$ set $N=n+1$ and extend a Fourier vector by the
[one-point embedding](mask-phase.md#6-unrestricted-point-tests-and-the-cost-of-composing-them)
$W=F_N\iota_{n,N}F_n^\dagger$. In hidden coordinates $N$ is
fixed and even, so $D_N W=-W D_n$. Apply $W$, the even circuit,
an overall minus sign and $W^\dagger$. The output lies in the
ideal image of $W$ and the extra cost is quasilinear.

The apparent family of hook couplings can itself be replaced by
one prescribed pair for each public cap. Take an even
$M\ge\sum_{i=1}^N\lfloor N/i\rfloor$ as small as possible.
Form $\Lambda$ from these row lengths, adding any spare cell to
row one. Then $\lambda\subseteq\Lambda$ for every input shape,
since $i\lambda_i\le N$. Also $H_N\subseteq H_M$, using the
balanced hook at each even size. Pad each tableau in row order
to its corresponding fixed shape. Apply one extractor for
$[\Lambda]\otimes[H_M]$ and take the prefix of its output at
size $N$ as the new carrier. The large shape, suffix and all
former work are copy space. The ordinary Young generator rule
on the first $N$ positions proves the one-sided intertwining
property. The old input shape is still available as a control
where needed. The adjoint clears the suffix and padding on the
image. This is the [fixed-pair padding](one-sided.md#4-binary-labels-and-a-fixed-kronecker-pair)
with a balanced hook in place of a two-row shape. It costs
$\widetilde O(N)$ since $M=O(N\log(2N))$.

In particular, take $m$ least odd with $m\ge n$, $N=m+1$, and
$b=\lceil\log_2 m\rceil$. The [shorter phase reduction](exchange-phase.md#2-fewer-calls-to-the-fixed-alternating-phase)
gives the unrestricted Young QFT through $16b$ odd phase calls,
hence $128b$ hook calls, $64b$ tableau Bell operations and
$\widetilde O(n)$ additional gates. Use $\delta$ a sufficiently
small constant times $\epsilon/b$ and budget the same order of
error per extension or elementary network. Conversely a full
Young QFT provides one-sided extraction by the regular-action
construction of [§5](one-sided.md#5-converse-and-exact-remaining-task).
There is no implication that the latter construction implements
a cheap hook oracle independently.

## 5. One signed wedge per bit, with no tableau sampler

A separate reduction eliminates the Bell assumption. Here take
$N$ least **even** with $N\ge n$, $b=\lceil\log_2 N\rceil$.
For $n=1$ no circuit is needed.

For even $N$ label the points by distinct binary codes in
complementary pairs, using $\lceil\log_2 N\rceil$ bits. At each
bit, its one-set $A_j$ has size $k$. For a subset $X$ write
$s(g,X)$ for the sorting sign of the images of its increasing
list. Before erasing the computational permutation, insert the
phase for sorting the images in **each** column. The encoding is
$$
    |g\rangle\ \longmapsto\
        \bigotimes_{j=1}^b s(g,A_j)|gA_j\rangle
        =B(g)^{\otimes b}\bigotimes_{j=1}^b|A_j\rangle .       \tag{5}
$$
The bits at position $x$ identify $g^{-1}(x)$, so the labels
are injective and the input clears by sorting. Inversion parity
can be computed by a merge count on each column. All of this
costs $\widetilde O(N)$. The cocycle
$s(h,gX)s(g,X)=s(hg,X)$ proves exact left equivariance.
One exterior register per bit suffices because the sorting sign
is inserted while $g$ is still available. Doing that with a
permutation hidden on the Fourier side would be circular.

Convert the first exterior register to the two hook summands
by §2, requiring no coupling. Combine each further register with
the running carrier by §2, leaving previous spectators untouched.
This gives a one-sided regular extractor $V$ with
$$
       V F_N^\dagger|\lambda,P,Q\rangle
                       =|\lambda,P\rangle|L_\lambda(Q)\rangle
$$
for an unknown isometry $L_\lambda$. The four-use decoder of
[the one-sided argument](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
therefore costs
$$
  \boxed{4(b-1)C(N,\delta)+\widetilde O(N)},\qquad
       \delta=c\epsilon/b
$$
for a sufficiently small absolute $c$. If $N=n+1$, start the
one-sided map on permutations fixing the last point, output the
$n$-prefix and retain everything else as spectator. Decode at
size $n$. This restriction intertwines because every generator
in $S_n$ only sees prefix cells. The fixed-pair padding in §4
can replace each call with one call at size $M$.

The number of columns in (5) is optimal for this basis-orbit
encoding. With fewer columns two points receive the same code.
Swapping them fixes all sorted sets and changes only an overall
sign. The two encoded permutations would be collinear. This
argument gives no lower bound on arbitrary coupling circuits.

For the Bell state specifically, fix the row-reading and
column-reading tableaux $R,C$ of the requested shape. Prepare
$|\psi\rangle=F_N^\dagger|\lambda,R,C\rangle$ by the [signed permutation
orbit](one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
Prepare an independent uniform $g$, multiply the seed register
on the left by $g$, and apply $V$ to both registers. By real
Schur orthogonality the resulting state, up to field order, is
$$
       \Phi_\lambda\,|L_\lambda(R)\rangle\,|L_\lambda(C)\rangle .
$$
Indeed the coefficient of $P$ from translating the seed is
$\rho_\lambda(g)_{P,R}$, so the $g$ register at that coefficient
is $F_N^\dagger|\lambda,P,R\rangle/\sqrt{d_\lambda}$. Reverse
the preparations $V|\psi\rangle$ and $V$ on the inverted seed to erase
the two opaque registers, supplying respectively the fixed
tableaux $R,C$ and reversing their deterministic preparation.
This uses four calls to $V$ total. It needs neither an explicit
copy basis nor a uniform skew-tableau sampler.

## 6. Precision and checks

Only exact isometries and their adjoints on their ideal images
were used in the algebra. For an implementing unitary within
$\delta$ of an isometry on a promised source, unitarity gives
the same bound for its inverse on that isometry's image. A hybrid
over the constant number of calls in (1), or logarithmically
many in §5, therefore includes leakage and all clean scratch.
The remaining sorting, parity, rotations and basis conversions
have quasilinear cost by reversible sorting and ordinary controlled
angle synthesis with inverse-polynomial shares of the tolerance.
No gate is called with a coherently varying size without a public
padding bound.

The [dense reference](../../../experiments/phase_branches.py) and
[tests](../../../tests/test_phase_branches.py) exercise the adjacent-mode
rotations and signs, both twisted hook summands, independent
complex gauges with extra unused coordinates, the Bell copy
identity, actual controlled action and parity including odd
padding, the single-wedge signed orbit with the four-use decoder,
and the signed-orbit Bell alternative. These checks
use dense small matrices, with repeated copies at $(3,2,1)$.
They provide no synthesis for the unimplemented balanced-hook
coupling.
