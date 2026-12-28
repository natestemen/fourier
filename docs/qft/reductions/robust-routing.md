# Robust routing and the approximate Young transform

Research note, 15 December 2026. All logarithms are base two.
Write $N=n\lceil\log(n+1)\rceil$. Use the [transversal tags, separate
tableau words and clean isometry error](routing-lower.md) of the inversion argument.
Count two-qubit gates $G$ with arbitrary connectivity, arbitrary
one-qubit gates and any number of initially clean work qubits.

**Main result.** For any fixed $0\le\epsilon<1/4$, the following
two hypotheses imply
$$
                 G=\Omega_\epsilon(n\log^{3/2}n)
$$
for the unrestricted approximate Young transform.

1. Variable-count Weak #ETH, through the spectral placement results
   used in [Dong and Fan, §2](https://arxiv.org/pdf/2612.20597).
2. Smoothing preserves a constant fraction of the sum of the individual
   entanglement values of disjoint Bell pairs, uniformly in the number
   of parties, for logarithms of complex tensor spectral points.
   This is an **open assumption**. A positive answer to the additivity
   question in [Bugár, §5](https://arxiv.org/pdf/2509.22152#page=19)
   would give fraction one.

There is a quantitative converse. Under the first hypothesis, a linear
size $O(N)$ approximate circuit would exhibit losses by factors
$\Omega(\sqrt{\log n})$ under smoothing, already on products of
disjoint Bell pairs. A slowly growing loss can still beat $\Omega(N)$.

There is also a separate coding result with **no smoothing assumption**.
At constant rate and linear additional tensor-network size we can reduce
constant error to $2^{-\Omega(N)}$ in operator norm. The same construction
gives exact shifts for certain errors with exponentially many Pauli
terms. It does not remove an arbitrary nonzero residual. Neither result
rules out quasilinear algorithms.

## 1. The input to the lower-bound argument

[The inversion reduction](routing-lower.md#2-a-single-topology-for-many-exact-shifts)
uses four calls to the transform or its adjoint. With $m$ a power of
two satisfying $3m\le n<6m$ it yields all cyclic shifts $P_s$ of $m$
packets of $b=\log m-1$ bits each. Put $r=mb=\Theta(N)$. The topology
has $O(G+N)$ vertices of bounded degree, independent of $s$. For a
given setting pin all clean output legs and let $A_s$ be the resulting
data matrix. Then
$$
               \|A_s-P_s\|_{\rm op}\le \eta=4\epsilon<1.
$$
All pinnings here and below are mathematical tensor contractions.
The starting algorithm needs no postselection.

Normalize the vectorizations to get unit tensors $X_s$ and $Y_s$,
respectively. The latter is a product of $r$ Bell pairs on the
prescribed input-output matching. Its squared overlap with $X_s$ obeys
$$
            F_s=|\langle Y_s,X_s\rangle|^2\ge 1-\eta^2 .
$$
Indeed $\|A_s-P_s\|_F\le\eta\|P_s\|_F$. The nearest point on the line
through $A_s$ does at least as well as $A_s$ itself. This step allows
all coherent errors, including errors entangling every packet.

## 2. What smoothing can and cannot change

A complex tensor spectral point $\varphi$ is monotone under product
linear maps, multiplicative under tensor product, additive on direct
sums and normalized on scalars. Use $H=D\log\varphi$ with $D>0$.
A binary wire between sites $u,v$ has price $d(u,v)=H(\mathrm{Bell}_{uv})$.
The common binary label on all sites has price $D$. Nonzero scalar
factors have no cost. For tensors on these sites,
$$
            H\left(\sum_{j=1}^L T_j\right)
               \le\max_j H(T_j)+D\log L.
$$
This follows by locally folding the direct sum. See the
[price rules](https://github.com/openai/math/blob/main/preprints/Circuit-lower-bounds-for-Hamiltonian-cycle-and-the-permanent-November-24-2026/build/prices.tex#L12-L78).
We use one party per graph vertex, even when sites coincide.
Grouping coincident parties before evaluating a price still gives a
spectral point on the party list. Grouping a direct sum introduces
unused mixed blocks, removable by local projections.

Following [Bugár, Definition 3.1](https://arxiv.org/pdf/2509.22152#page=6),
for a unit tensor $Y$ define
$$
 \Phi(H)(Y)=\lim_{\xi\downarrow0}\limsup_{t\to\infty}\frac1t
   \inf_{\|Z\|=1,\ |\langle Z,Y^{\otimes t}\rangle|^2\ge 1-\xi} H(Z).
$$
Copies are grouped at each party. The number of parties is held fixed
during these limits. $H/D$ satisfies the hypotheses of Bugár's
Definition 3.3. It is additive on tensor products, obeys the direct-sum
bound above, and each pure LOCC branch is a product linear map, so
even branchwise monotonicity holds. Local ancillas and isometries do
not change the value. For a single Bell pair the smoothed value is
exactly its wire distance. In its two nontrivial slots a tensor of
matrix rank $R$ has price $d(u,v)\log R$, and fidelity $1-\xi$ with
$t$ Bell copies requires $R\ge(1-\xi)2^t$. Trivial slots contribute
nothing. This also follows by projecting away any added local zeros.

Weak additivity for powers of **one** state does not imply additivity
for pairs with **different** endpoints. Define the loss
$$
 B(r)=\sup_{H,Y}\frac{\sum_{i=1}^r d(a_i,b_i)}{\Phi(H)(Y)},
 \qquad Y=\bigotimes_{i=1}^r\mathrm{Bell}_{a_i b_i}
$$
on $2r$ distinct terminal parties, allowing additional parties with
one-dimensional slots, and requiring a positive numerator. In particular
$1\le B(r)\le r$. For the latter bound, discard all but one pair
from an approximant. Measuring the discarded parties in product bases
leaves some pure branch whose fidelity with that pair's target is at
least the original global fidelity, by averaging. Its price is no
larger. Maximize over the retained pair.

### A variational identity

For any such matching, the following equality makes the needed
robustness precise. Let $F(Z,T)$ denote squared normalized overlap.
$$
 \boxed{\displaystyle
 \Phi(H)(Y)=\inf_{j\ge1,\ Z\ne0}
     \frac{H(Z)+D\log(1/F(Z,Y^{\otimes j}))}{j}.}
$$
Zero overlap has infinite penalty. To prove the upper bound, normalize
$Z$ and put $f=F(Z,Y^{\otimes j})>0$. On each target pair act by
$U\otimes\overline U$ with a uniform Pauli $U$, independently over
pairs and copies. The mean is the orthogonal projection onto the
target line. On a single pair the other three Bell vectors acquire
balanced signs. On $t$ grouped copies of $Z$, divide by the complex
target amplitude raised to $t$. Each sample has mean $Y^{\otimes jt}$
and squared norm $f^{-t}$. Averaging $\lceil t^2 f^{-t}\rceil$
independent samples gives some vector of Euclidean error at most
$1/t$. Its price is at most
$$
            tH(Z)+D(t\log(1/f)+O(\log t)).
$$
Normalization costs nothing. Pad fewer than $j$ leftover copies
exactly to cover all lengths in the limsup. This proves one direction.
For the reverse direction take nearly minimizing approximants in the
definition of $\Phi$. At each fixed $\xi<1$ the extra penalty divided
by the copy count tends to zero.

This uses the averaging idea from [Arithmetic tensor geometry, proof
of the correlation theorem](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/build/main.tex#L2205-L2239).
The conclusion here holds on arbitrary spectral placements because
the left side is the **smoothed** price. That paper's unsmoothed
correlation theorem assumes a modular Euclidean flat. Replacing the
left side here by $H(Y)$ for all matchings is precisely the missing
additivity statement.


## 3. A quantitative lower bound for unrestricted approximate circuits

Attach distinct terminal leaves to the tensor network and connect any
components by a path of auxiliary edges used only to measure distance.
Write $M=O(G+N)$ for the edge count. For a spectral placement let
$L=\sum_{uv\in E}d(u,v)$. The product of the edge wires supplies $X_s$
by local linear maps, hence $H(X_s)\le L$. A spanning tree can share
one binary selector among all vertices by copying along the tree.
Thus $D\le L$ as well. Internal vertices have one-dimensional slots
after contraction. If the terminal diameter is zero the demand bound
is trivial.

Apply §2 with $j=1$. For every supported shift,
$$
 \sum_i d(a_i,b_{P_s(i)})
 \le B(r)\,\Phi(H)(Y_s)
 \le B(r)\,[1+\log(1/(1-16\epsilon^2))]\,L .
$$
The proof needs no continuity modulus uniform in the number of sites.
All limiting arguments were for each fixed graph.

Under variable-count Weak #ETH, [Dong and Fan, Proposition 2.2 and
Lemma 2.3](https://arxiv.org/pdf/2612.20597#page=6) supply a single
placement with mean squared edge length at most one and mean distance
from each input to its $m$ possible destinations $\Omega(\sqrt{\log m})$.
The bounded-degree graph and the terminal sets are fixed before this
choice. Cauchy–Schwarz gives $L\le M$. Average over $s$ to obtain
$$
   G+N=\Omega_\epsilon\left(\frac{N\sqrt{\log n}}{B(r)}\right).
$$
Together with the unconditional $\Omega(N)$ bound for $G$, this gives
the same lower bound for $G$ alone. Equivalently, some shift at this
placement has a Bell product whose loss is at least
$\Omega_\epsilon(N\sqrt{\log n}/(G+N))$.

* If $B(r)=O(1)$, this beats the baseline by $\sqrt{\log n}$.
* Even $B(r)=o(\sqrt{\log r})$ gives $\omega(n\log n)$.
* Under Weak #ETH, $G=O(N)$ forces **unbounded nonadditivity** in
  Bugár's question, already for disjoint two-party resources.

The spectral input is conditional on the cited preprints and the
counting hypothesis used [in the exact note](routing-lower.md).
The Bell-product bound is a separate open hypothesis. Neither weak
additivity nor ordinary continuity proves it.

### Why ordinary cut tests are insufficient

If $c$ binary edges cross a cut and the target has $h$ crossing pairs,
the normalized approximant has Schmidt rank at most $2^c$ and squared
overlap at most $2^{c-h}$. Squared overlap above $1/2$ therefore
forces $c\ge h$ by integrality. Integrating these cuts gives all $L_1$
distance tests, including Euclidean distances by Gaussian projection.

A bounded-degree edge expander on the terminals with a sufficiently
large constant number of parallel copies of each edge passes every
one of these tests for every matching. Each cut has capacity at least
the size of its smaller side. Distinct leaves may be attached by unit
edges, since moving a terminal off its original side changes demand
by at most one. This is a barrier to the cut argument alone. It does
not construct a router.


## 4. An independent reduction to exponentially accurate routing

This section uses neither Weak #ETH nor additivity of smoothing.
Fix any constant $C>0$. From the networks of §1 one obtains a single
bounded-degree topology with $O(G+N)$ vertices for all cyclic shifts
of $q=\Theta(\sqrt n)$ rows of **logical** qubits. There are
$K=\Theta_C(N)$ logical qubits total, and after an allowed nonzero
scalar normalization the operator-norm error is at most $2^{-CK}$.
The constants may depend on the fixed tolerance. This is a statement
about tensor networks. Projecting back into the code is not a
deterministic error-reduction algorithm for the physical QFT.

### A code that respects shifts

Take $m=q^2$ the largest power of four with $3m\le n$. The same
construction of §1 works since $m=\Theta(n)$. Write a packet index
as $qx+y$ with $0\le x,y<q$. Keep the shifts by multiples of $q$.
They cyclically permute $q$ rows of $B=qb$ qubits each. Put $r=qB$.

Use the linear-size stabilizer encoders of [Wills, Lin, Zhang and
Hsieh, Theorem 1, §4.3 and the proof in §7](https://arxiv.org/pdf/2603.04543).
The CSS construction starts with a fixed stabilizer base code and
uses CNOTs and check qubits in stabilizer states. Equation (28) and
Proposition 4.1 give block lengths growing by a fixed ratio. Thus for
each large width we can take a length within a constant factor below
it and pad the unused physical coordinates with zeros. Rate and relative
distance stay bounded below. Freezing some logical inputs to zero
also preserves the distance lower bound.

Choose an inner encoder from $l=\Theta(B)$ qubits to $B$ with
distance $d_i=\Omega(B)$ and an outer encoder from $k=\Theta(l)$
to $l$ with distance $d_o=\Omega(l)$. Encode each logical row using
the same outer encoder. Interleave outer qubit $j$ of row $x$ into
slot $j$ of row $x+j\bmod q$, then encode every resulting row with
the same inner encoder. The isometry $V$ uses $O(r)$ gates and
satisfies $P_s V=V Q_s$ for each allowed physical row shift $P_s$
and its logical counterpart $Q_s$. The interleaver is fixed wiring.

The resulting stabilizer code has distance $d=\Omega(r)$. For a
Pauli of weight $u$, at most $u/d_i$ inner rows can
have weight at least $d_i$. Every other inner row compresses to a
scalar identity, possibly zero. After undoing the interleaver, each
outer row is affected on at most
$\lceil l/q\rceil u/d_i$ positions. If this is below $d_o$, the
outer compression is again scalar, by linearity even for errors
jointly supported on these positions. Since $l/q=\Theta(\log n)$,
the claim follows. We may lower the constant logical rate by freezing
the same slots in every row, preserving the shift relation.

### Random local rotations and projection

Write $E_s=P_s^\dagger A_s$ so $\|E_s-I\|_{\rm op}\le\eta$.
For a product $U$ of independent uniform single-qubit Cliffords use
$UV$ at the input and $V^\dagger(P_sU^\dagger P_s^\dagger)$ at
the output. The conjugated operator in parentheses is just a list
of single-qubit settings. No physical shift is inserted. The resulting
matrix is
$$
       Q_s\,V^\dagger U^\dagger E_s U V .
$$
Expand $E_s=\sum_P c_P P$ in the Hermitian Pauli basis. Then
$\sum_{P\ne I}|c_P|^2\le\eta^2$ by normalized Hilbert–Schmidt
orthogonality. A Pauli compressed to a stabilizer code is zero if
it anticommutes with a stabilizer, scalar for a stabilizer up to
phase, and a nonidentity logical Pauli otherwise if it commutes
with all stabilizers.

For any fixed $P$ of weight at least $d$, let $W$ be $d-1$ positions
in its support. Condition on the rotated letters outside $W$ and
ignore signs for now. The letters in $W$ are uniform among
$3^{d-1}$ possibilities. Any two choices commuting with every
stabilizer differ, up to phase, by a Pauli on $W$ also commuting
with every stabilizer. By distance it is a stabilizer up to phase.
There are at most $2^{d-1}$ stabilizers supported on $W$, since
their binary symplectic labels form an isotropic space of dimension
at most $|W|$. Consequently
$$
       \Pr[\text{nonidentity logical Pauli}]\le
                    p_d=(2/3)^{d-1}.
$$
Below weight $d$ the probability is zero.

Write the compressed matrix as $\alpha I+R$ with $\operatorname{tr}R=0$.
The extra independent Pauli signs in the random Cliffords cancel
cross terms between different physical Paulis. This holds even
when they compress to the same logical Pauli, since distinct labels
give distinct conjugation characters. For $K=qk$ retained logical
qubits,
$$
 \mathbb E\,2^{-K}\|R\|_F^2\le p_d\eta^2,\qquad
               |\alpha|\ge1-\eta .
$$
The second inequality holds for every choice by operator-norm
contraction and normalized trace. Hence for some settings
$$
       \|R/\alpha\|_{\rm op}\le
           \frac{\eta}{1-\eta}\,2^{K/2}(2/3)^{(d-1)/2}.
$$
Choose the constant rate small enough that
$(2C+1)K<(d-1)\log(3/2)$ with linear slack. Absorb the scalar
$\alpha^{-1}$ into one local table. This proves the claim. The
settings can be chosen separately for each shift, as allowed in
the fixed-topology tensor problem.

### A case with exact extraction

Suppose for each retained shift there are fewer than
$(3/2)^{d-1}$ distinct physical Pauli terms of weight at least $d$
with nonzero coefficients in $E_s$. There is no restriction on terms
of smaller weight. By a union bound, some choice of the rotations
leaves no nonscalar logical term. The compressed map is then exactly
$\alpha Q_s$ with $\alpha\ne0$. The exact uniform-destinations lemma
gives $G=\Omega(n\log^{3/2}n)$ under Weak #ETH alone for this class,
since $K=\Theta(N)$ and $\log q=\Theta(\log n)$. In particular it
suffices that the total support have size at most $2^{cN}$ for a
sufficiently small fixed $c>0$.

Small error in norm does not ensure this condition. For example,
$\bigotimes_{j=1}^r\exp(i\theta(X+Y+Z)/\sqrt3)$ is within
$r|\theta|$ of identity yet has all $4^r$ Pauli coefficients nonzero
for $0<|\theta|<\pi/2$. This example is easy to undo locally. It
shows why the support guarantee cannot be inferred just from norm.

## 5. What remains

A size lower bound for shifts with error $2^{-CK}$ for just **one**
fixed $C>0$ would suffice via §4. The reduction does not allow $C$
to grow without accounting for lost rate. Compactness for each fixed
topology gives no estimate at this scale. The smoothing approach gives
a different sufficient statement with a quantitative converse in §3.
Neither passage justifies using the exact routing theorem directly on
exponentially accurate matrices.

The [finite checks](../../../tests/test_robust_routing.py) verify the complex
Pauli average and its variance, the support and projection estimates
on the five-qubit code, cross-term cancellation for a dense coherent
rotation, and shift equivariance and erasure spread of the interleaver.
They do not test additivity of the smoothing limit.
