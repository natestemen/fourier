# A balanced tree of scattering operations on permutation words

Here is a way to use the path freedom in the
[scattering identity](frame-geometric.md). The whole circuit can be
reduced to **one family of balanced merges**. Each acts on an ordinary
permutation list and involves only membership in a half and swaps
across the cut. There are no tableau registers inside the tree.
The final homogeneous sweep is included in the identity.

The distinction from the original one-letter scan is exact. A balanced
tree gives a different unitary. Its discrepancy on the **output** is
a right convolution, so all actions on the first Young index agree.
The cost of implementing one whole merge remains open.

## 1. The target on two lists

Write a word of $m$ distinct values in two consecutive lists $A,B$
of lengths $\lfloor m/2\rfloor,\lceil m/2\rceil$. Here $A,B$ also
denote their sets of positions. Standardize the values increasingly
to $0,\ldots,m-1$. Write $R_{ab}$ for swapping positions $a,b$.
For $1\le j<m$ define
$$
 \begin{split}
 P_j|w\rangle&=[w^{-1}(j)\in B]|w\rangle,\\
 X_j|w\rangle&=\sum_{a\in A,\ b\in B}
    [\max(w(a),w(b))\le j] R_{ab}|w\rangle ,
       \qquad X_0=0 .
 \end{split}                                                     \tag{1}
$$
Fix $g>0$. Let $T_j$ take $v$ to $z$ via the finite-speed equation
$$
 i\tau\,\partial_\tau\psi=(\tau P_j+gX_j)\psi,\qquad
 \psi\sim\begin{cases}
  e^{-i\tau P_j}\tau^{-igX_{j-1}}v&\tau\to\infty,\\
  \tau^{-igX_j}z&\tau\downarrow0 .
 \end{cases}                                                     \tag{2}
$$
Here the asymptotic statements mean norm error tending to zero.
The **single gate sought** on words of length $m$ is
$$
                  M_m(g)=T_{m-1}\cdots T_1.                     \tag{3}
$$
Only the product is required. In particular no intermediate
Hamiltonian simulation or individual $T_j$ oracle is assumed.

The high reference is exact because retaining the equal-$P_j$
entries of $X_j$ leaves $X_{j-1}$. Every new edge exchanges $j$
with a smaller value across the cut. It therefore changes $P_j$
by one. The high-time primitive in the interaction frame of $P_j$
is $O_m(g/\tau)$ on the off-diagonal part. Integration by parts
against both propagators, whose remaining derivatives are
$O_m(g/\tau)$, gives convergence. The low error is at most $\tau$
by Duhamel in the frame of $X_j$. Every $X_j$ has integer spectrum.
Fix the positions and values of all letters above $j$. On the
remaining positions $X_j$ is the full transposition sum minus
the two within-child sums. These three commuting central sums for
their respective subgroups have integer spectra by the content
rule. Thus the logarithmic reference phases in (2) can be made
identity at the endpoints. This fact alone gives no fast simulation.

## 2. What the tree computes

Let $\mathcal T$ be any ordered binary tree on the positions,
preserving the left-to-right order of its leaves. Use the same rule
for unbalanced splits as well, with the actual child lengths.
Apply (3) at each node, children before parent, to obtain $W_{\mathcal T}$.
At a node retain the sorted alphabet and undo standardization after
the gate. The set of letters in the node never changes. This uses
$\widetilde O(m)$ bounded-arity gates by sorting and reversible joins,
including when the incoming alphabet is in superposition.

With $F=F_n(0)$ in the ordinary real basis, the proposed identity is
$$
   W_{\mathcal T}
       = Z_{\mathcal T} F^\dagger\Delta_g F_n(-\pi g),
       \qquad [Z_{\mathcal T},L_\sigma]=0\quad(\sigma\in S_n).    \tag{4}
$$
Here $L_\sigma$ permutes values, $\Delta_g$ is the explicit pair of
edge phases in [equation (3) of the scattering note](frame-geometric.md#1-a-two-pulse-target),
and $Z_{\mathcal T}$ is a unitary. The left comb, appending one
position at a time, has $Z=I$. For a general tree $Z$ can mix
recording tableaux. It requires no implementation.

In particular for **every** value permutation the conjugated
operation $W_{\mathcal T}^\dagger L_\sigma W_{\mathcal T}$ is
independent of the tree, even at finite coupling. Take
$g=\Theta(\log(n/\epsilon))$ sufficiently large. The
[crystal estimate](../reductions/hecke-crystal.md) and
[rectangle recovery with the edge phases](frame-geometric.md#6-extracting-an-ordinary-young-carrier)
then yield the ordinary two-index transform. Only the balanced
tree is needed, at sizes $n,2n$. The tree has fewer than $n$
merges and at most $n\lceil\log_2 n\rceil$ total positions at
its internal nodes. Thus a cost $\widetilde O(m)$ for (3), with
the dependence on $g$ polynomial and on inverse precision
polylogarithmic, suffices for a quasilinear unrestricted circuit.
Use inverse-polynomial shares of the target precision for all
calls, including the logarithmically many tree repetitions.
A bound with a fixed exponent greater than one transfers with
that exponent as well. The
[reference comparison](frame-anchor.md#6-a-target-for-the-scattering-circuit)
also permits certain coherent errors on the **whole** tree.

## 3. Separating position scales without changing the carrier

Assign a distinct number $h=1,\ldots,n-1$ to each internal node
in postorder. Let $B_h$ denote its right child. In the flat
[assignment problem](frame-geometric.md#2-why-one-can-move-the-sites)
use the following proof sites for a parameter $M$ tending to infinity
along $g\log M\in 2\pi\mathbb Z$,
$$
      x_i=\sum_{h:i\in B_h} M^{nh},\qquad y_a=M^a.
$$
The leading difference for two positions is at their least common
ancestor, so the $x_i$ are strictly increasing for large $M$. The
assignment cost is the sum of terms
$M^{nh+j}[w^{-1}(j)\in B_h]$. For each finite $M$ changing the
position sites from $M^{ni}$ to these $x_i$ multiplies the scattering
operator on the left by a unitary commuting with every value action.
By [the separated limit](frame-geometric.md#2-why-one-can-move-the-sites)
it now suffices to show that the new limit is exactly the product of
(3). The relative unitary then converges as well. This use of
flatness allows arbitrarily ill-scaled proof sites. They never occur
in (1)–(3).

In the interaction frame of the **entire** diagonal assignment,
a transposition edge has frequency $(x_b-x_a)(y_{w(b)}-y_{w(a)})$
up to sign. Its leading power is $r=nh+j$ for the least common
ancestor $h$ of $a,b$ and the larger exchanged value $j$.
As time decreases through the scale $\tau=M^r t$, only three
possibilities occur.

* Higher powers have rapidly oscillating phases. On
  $M^{-1/2}\le\tau\le M^{1/2}$ their frequencies in this clock
  are at least $M/2$ in magnitude. Integration by parts removes them
  with error $O_{n,g}((1+\log M)/\sqrt M)$, using the primitive
  bound $O(1/(M\tau))$ and remaining derivative $O_{n,g}(1/\tau)$.
* Lower powers have phases equal to one up to $O_{n,g}(\tau/M)$.
  They give the sum $C$ of all completed node contributions and
  the current $X_{j-1}$.
* At this power, the phase is the one generated by $P_j$ up to
  $O_{n,g}(\tau/M)$. Its edges give $X_j-X_{j-1}$. The latter
  two phase errors cost $O_{n,g}(M^{-1/2})$ after integration.

Here (1) uses global values temporarily. Within the current node
the completed contributions are exactly the full transposition
sums on its two children. All other completed contributions
combine into full sums on disjoint subtrees. In particular $C$
commutes with $P_j$ and $X_j$ because (1) is invariant under
permuting positions in each child. Its integer-spectrum evolution
drops out on this window. At both ends the logarithmic reference
phases of $X_j,X_{j-1}$ are identity if one takes the subsequence
$g\log M\in4\pi\mathbb Z$. The same holds for $C$.
These endpoints match the neighboring windows in the interaction
frame. Windows without a new edge contribute identity. The first
and last tails vanish by the same primitive and low-time estimates.
All limits here are at fixed $n,g$.

A value absent from the current node gives $P_j=0$ and
$X_{j-1}=X_j$ in its sector. The smallest present value adds no
edge and has trivial scattering. Every other window is (2) on
the rank of the value in the retained alphabet. This proves the
product claim. For the left comb the proof sites are $M^{ni}$
except that $x_0=0$ replaces $1$. The relative logarithmic gap
changes tend to zero, so its relative unitary tends to identity.

## 4. What is left to implement

This formulation removes all variable reciprocal swap weights.
The remaining interaction in (1) has unit coefficients. It is
essential that $X_{j-1}$ in the high reference is retained. It
can fail to commute with the new edges. Even though only $m-1$
values are visited, the norm of the last $X_j$ is $|A||B|$ by
the constant vector and the row-sum bound. Counting the occurrences
of labels in the tree does not price (3).

The [numerical implementation](../../../experiments/frame_tree.py)
integrates (2) after diagonalizing the two resonant blocks of the
high reference. The [tests](../../../tests/test_frame_tree.py)
verify the resonance, integrality and commutation through $S_5$.
They compare the full comb to the phased Hecke expression and the
balanced tree modulo the commutant through $S_4$. At $n=4,g=0.23$
the balanced and comb matrices differ by about $0.659$ in Frobenius
norm while the relative unitary commutes with every value
transposition to within $1.4\cdot10^{-10}$ in that norm.
These tests check the algebra and conventions. The uniform fast
circuit for (3) remains an open problem.
