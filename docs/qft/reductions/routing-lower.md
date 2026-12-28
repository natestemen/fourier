# Lower bounds from inversion in the Young Fourier basis

Research note, 15 December 2026. All logs are base two. Write
$w=\lceil\log(n+1)\rceil$ and $N=nw$. Encode the input by
binary transversal tags $i_j\in[j]$ and the output by two separate
tableau row words and a common shape. Measure the operator norm of
the isometry error on legal inputs, including all work registers
with ideal final value zero.
Count two-qubit gates $G$, allowing arbitrary one-qubit gates for free,
arbitrary static input and output layouts, and any number of clean
ancillas. Circuits are unitary. In the approximate rows below the error
can be any fixed $\epsilon<1/2$.

| Setting | Lower bound | Assumption |
|---|---:|---|
| Arbitrary connectivity, exact | $G=\Omega(n\log^{3/2}n)$ | Variable-count Weak #ETH and the cited preprint results |
| Arbitrary connectivity, approximate | $G=\Omega(N)$ and circuit graph treewidth $\Omega(N)$ | Unconditional |
| Planar circuit graph, approximate | $G=\Omega(N^2)$ | Unconditional |
| Nearest neighbors on a fixed $d$-dimensional grid, approximate | $G=\Omega_d(N^{1+1/d})$ | Unconditional |

The exact result concerns arbitrary exact gates, since the project's
finite gate set generally needs approximation. The unrestricted
approximate gate-count question remains open beyond $\Omega(N)$.
Both unrestricted bounds permit quasilinear algorithms. The planar
circuit graph and two-dimensional hardware grid are different
restrictions. A grid circuit unrolled through time can have a
nonplanar circuit graph.

The [follow-up on robust routing](robust-routing.md) gives a
conditional transfer to approximate circuits and a separate reduction
to exponentially small error.

## 1. Inversion costs two transforms

Write $X_j(g)$ for the one-based rank of $g(j)$ among $g(1),\ldots,g(j)$.
This equals the transversal tag $i_j$. Peeling off $t_{g(n)}^{(n)}$
deletes the final value and standardizes the others in order, so the
claim follows by induction. The digits range independently over $[j]$.

Let $S$ swap the two tableau words and leave the shape unchanged.
Reality and orthogonality give $R_\lambda(g^{-1})=R_\lambda(g)^T$, hence
$$
                  F^\dagger S F|g\rangle=|g^{-1}\rangle .
$$
If $U$ implements the clean isometry to error $\epsilon$, then
$\|U^\dagger F|\psi\rangle-|\psi\rangle\|\le\epsilon$ on valid
inputs, with the clean embeddings implicit. The ideal swapped vector
lies in the image of $F$. Thus $U^\dagger S U$ has error at most
$2\epsilon$, also with a reference.

## 2. A single topology for many exact shifts

Take $m$ a power of two with $3m\le n<6m$. Represent a permutation
$\pi$ on $[2m]$ and fix all remaining points. Set the first $m$
tags to 1. In each of the next $m$ tags independently choose
$$
                  X_{m+i}=m/2+z_i,\qquad 0\le z_i<m/2 .
$$
These are $r=m(\log m-1)=\Theta(N)$ independent physical bits.
The following uses four calls to $F$ or $F^\dagger$.

1. Invert. The first $2m$ tags now encode $\pi^{-1}$. All later
   tags are their own indices.
2. For a fixed $0\le s<m$, change the tags at $2m+l$ from $2m+l$
   to $l$ for $1\le l\le s$. Only fixed bit flips are required.
3. Invert again. The one-line output is
   $$
        (2m+1,\ldots,2m+s,\ \pi(1),\ldots,\pi(2m),\
          2m+s+1,\ldots,n).
   $$
   Indeed the new tags in step 2 insert the first $s$ new ranks at
   the bottom in increasing order. In the displayed permutation the
   preceding large values do not affect any rank of an original entry.
   Every original tag has moved right by $s$.
4. For $1\le i\le m$, switch the corresponding low bits of slots
   $m+i$ and $2m+i$, swapping just when $i\le s$. This folds the
   displaced data into the middle block with a cyclic shift by $s$.
   All other bits are known constants for this setting and can be
   returned to zero.

The shifts have the same connections. The switch settings, initial
constants and bit flips may depend on $s$. The switches cost $O(N)$
two-qubit gates. A uniform shift gives each data bit $m$ equiprobable
destinations even though all bits share a shift.

**Conditional consequence.** The [uniform destinations lemma,
Lemma 4.1](https://github.com/openai/math/blob/main/preprints/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026/build/list.tex#L49-L108)
gives $\Omega(r\sqrt{\log m})$ size for a fixed trivalent binary
tensor network realizing these exact permutation tensors over a field
without ports. [Dong and Fan, Proposition 2.2 and §2](https://arxiv.org/pdf/2612.20597)
explain why variable-count Weak #ETH excludes ports over the complex
numbers. This hypothesis rules out a deterministic exact count of
satisfying assignments of arbitrary 3-CNFs on $v$ variables and input
length $L$ in time $2^{O(v^{1-\eta})}\operatorname{poly}(L)$ for any
fixed $0<\eta<1$. Their Fourier transform is cyclic. The rank-tag
insertion above is the reduction for $S_n$.

To apply the lemma, pin all known inputs and cleaned outputs, absorb
one-qubit gates into wire segments and discard unused ancillas.
Each two-qubit table has a constant-size binary trivalent expansion,
for example by decomposing a fixed gate into a bounded number of
one-qubit gates and CNOTs and splitting each CNOT into copy and XOR.
The topology costs $O(G+N)$, independent of $s$.
Consequently
$$
       G+N=\Omega(r\sqrt{\log m}),\qquad
       G=\Omega(n\log^{3/2}n).
$$
Even an inexact $U$ that implements inversion *exactly* via
$U^\dagger S U$ satisfies this conditional bound.

**Where approximation enters.** The same physical circuits realize
each shift with clean error at most $4\epsilon$ by telescoping on
ideal intermediate states. Pinning clean outputs is contractive, so
the resulting data matrix $A_s$ satisfies
$\|A_s-P_s\|_{\rm op}\le4\epsilon$ for the shift $P_s$. This implies
relative Frobenius error at most $4\epsilon$. The cited lemma requires
equality. One sufficient open target is its size conclusion for
these approximate block shifts with small constant error, even just
for unitary circuits with fixed two-qubit connections and variable
one-qubit settings. A switch can use three CNOT-or-identity stages,
each implemented with two fixed CNOTs and variable single-qubit
rotations via a controlled rotation and a control phase. For example
use a controlled $R_y(0)$ or $R_y(\pi)$ and conjugate the target
axis from $Y$ to $X$, canceling the latter case's factor $-i$
with a phase on the control.

## 3. Inversion has large Schmidt rank across every balanced tag cut

Here is a separate, unconditional argument for the approximate model.
The cut can split individual words, including by significance.
Write $X=X(g)$ and $Y=X(g^{-1})$. Split the $w$ bits of tag $j$ by
a mask $A_j$ of $a_j$ bits on the left and its complement on the
right. Apply the same split to $X$ and $Y$. Shorter encodings can be
padded with virtual high zeros. There are only $O(n)$ missing bits
since $\log(n!)=N-O(n)$. Put $p=\sum_j a_j/N$.

**Claim.** For any fixed $\delta<1$, a vector within Euclidean
distance $\delta$ of
$$
           |\Psi\rangle=\frac{1}{\sqrt{n!}}\sum_{g\in S_n}
                         |X(g)\rangle |Y(g)\rangle
$$
has Schmidt rank at least $2^{2p(1-p)N-o(N)}$. The error term is
uniform over the cut. Product zeros may be appended. The approximating
vector need not be normalized.

### A weighted decoder for one side

View permutations as edges between their observed left and right
strings. Each pair determines at most one permutation. Let $d_A(g)$
be the number of permutations with the same left string as $g$.
We bound this degree for a uniformly random edge.

Given the left observations of both words, decode $g(n),g(n-1),\ldots$
in that order. Once the values at positions above $j$ are known,
write the remaining values as $k_1<\cdots<k_j$. The true choice
$g(j)=k_r$ has $X_j=r$ and $Y_{k_r}=r$. Indeed,
$Y_k=|\{v\le k:g^{-1}(v)\le g^{-1}(k)\}|$. For $k=k_r$ the values
counted are exactly $k_1,\ldots,k_r$.

Keep candidate $s$ when $s$ matches the observed bits of $X_j$
and of $Y_{k_s}$ in their respective masks. Give each surviving
candidate weight
$$
                    W_s=s\,2^{a_j+a_{k_s}}.
$$
Use the weights normalized over survivors as conditional guessing
probabilities. Branches that get stuck simply lose mass. The product
of the true probabilities is $2^{-L_A(g)}$ where
$$
             L_A(g)=\sum_{j=1}^n\log(1+B_j/W_r),\qquad
             B_j=\sum_{s\ne r,\ s\ \mathrm{survives}} W_s
$$
with $r$ and the weights understood at step $j$.

For the following expectation condition **only** on the values at
larger positions, without conditioning on the decoder's observations.
Then $r$ is uniform on $[j]$. For $s\ne r$,
given $r$, the rank $Y_{k_s}$ is uniform on $[s]$ if $s<r$ and
on $[s-1]$ if $s>r$. All smaller remaining values except possibly
$k_r$ are uniformly ordered with $k_s$. Removed values lie later and
cannot contribute. Thus the probability of the $Y$ test is at most
$2\cdot 2^{w-a_{k_s}}/s$. For each fixed $s$, at most $2^{w-a_j}$
choices of $r$ pass the $X$ test. Consequently
$$
 \mathbb E[B_j\mid g(j+1),\ldots,g(n)]
 \le\sum_{s=1}^j s2^{a_j+a_{k_s}}
        \frac{2^{w-a_j}}{j}\frac{2\cdot 2^{w-a_{k_s}}}{s}
 =2^{2w+1}.
$$
The weight $s$ cancels the larger false-match probability of small ranks.
Pointwise,
$$
 \log(1+B_j/W_r)
 \le (w-a_j-a_{g(j)})_+ + \log(2^w/r)
                       +\log(1+B_j/2^{2w}).
$$
The last two nonnegative terms have total expectation $O(n)$.
For the first of them use $\mathbb E\log(j/r)=O(1)$ for uniform $r$ and
$\sum_j\log(2^w/j)=O(n)$, and for the second use Jensen's inequality.
By Markov's inequality their sum is $o(N)$ with probability $1-o(1)$,
for example with cutoff $n\sqrt w$.

For each fixed left string the guessing probabilities across its
compatible permutations sum to at most one. A uniform edge conditional
on that string is uniform among $d_A$ choices. Thus
$\Pr(\log d_A>L_A+u)\le 2^{-u}$. Apply this on each side with $u=n$.
Adding the two complementary positive parts gives, with probability
$1-o(1)$,
$$
      \log(d_A d_B)
      \le \sum_j |w-a_j-a_{g(j)}|+o(N)
      \le (p^2+(1-p)^2)N+o(N).
$$
For the last inequality let $x_j=a_j/w$. Use
$|1-x-y|\le(1-x)(1-y)+xy$ for $x,y\in[0,1]$. The only random
term in the resulting sum is twice $\sum_j x_j x_{g(j)}$, with
mean before doubling $np^2$ and variance
$(\sum_j(x_j-p)^2)^2/(n-1)=O(n)$ by sampling without replacement.
Chebyshev gives the claimed uniform estimate.

### From degrees to robust rank

Delete the exceptional edges. The resulting unnormalized ket differs
from $|\Psi\rangle$ by $o(1)$ in norm. In its unscaled adjacency matrix
$M$ each surviving edge $ab$ satisfies
$d_A(a)d_B(b)\le D=2^{(p^2+(1-p)^2)N+o(N)}$, even using the original
degrees. Cauchy–Schwarz gives
$$
 \|Mz\|^2\le\sum_a d_A(a)\sum_{b\sim a}|z_b|^2\le D\|z\|^2.
$$
The squared largest Schmidt coefficient of the trimmed ket is at most
$D/n!$. Projecting onto any rank-$R$ left support captures squared
norm at most $RD/n!$. If a vector on that support is within $\delta$
of the original ket, the captured mass is at least
$1-o(1)-(\delta+o(1))^2$. This proves the claim.


## 4. Charging the tableau swap to the transform

We cannot assume a cheap geometric swap of the output words.
Work with the bounded-degree circuit graph, with one vertex per
two-qubit gate, edges for qubit segments, and individual terminal
leaves. Fuse one-qubit gates into segments and omit idle work wires.
For any vertex bipartition let $c$ count cut binary edges. Contracting
the network multiplies input Schmidt rank by at most $2^c$, by summing
over the cut indices. For a static hardware partition one may instead
use $c=2h$, where $h$ counts crossing two-qubit gates, by expanding
each such gate into at most four product operators.

Put $\ell=\min(w,\lceil(\log n)/2\rceil+3)$. Let $P$ project all row
bits above $\ell$ in both output tableaux to zero. It factors over
individual wires. For **every** group basis column of $F$ the squared
mass per shape is $d_\lambda^2/n!$ by orthogonality. The probability
$\tau$ of height at least $2^\ell$ is $o(1)$ by the
[Plancherel height estimate](../growth/plancherel-path.md), which bounds it
by $\binom{n}{2^\ell}/(2^\ell)!$ when $2^\ell\le n$.

Let $k$ count corresponding pairs of low row bits split by the cut.
Feed the product basis state $|e\rangle$ to the transform. The ideal
projected state is
$$
           PF|e\rangle=P\sum_{\lambda,T}
                 \sqrt{d_\lambda/n!}\ |\lambda,T,T\rangle .
$$
The $k$ split pairs give a common classical string on both sides.
Different strings form orthogonal blocks on both sides. A given
string allows at most $2^{n\ell-k}$ row words, each determining its
shape, and each has squared amplitude at most $1/\sqrt{n!}$.
The largest squared Schmidt coefficient is therefore at most
$2^{n\ell-k}/\sqrt{n!}$. The vector $PU|e\rangle$ has rank at most
$2^c$ and error at most $\epsilon$ from the projected ideal. Project
onto its left support to obtain
$$
           1-\tau-\epsilon^2
             \le 2^{c+n\ell-k}/\sqrt{n!},
       \qquad k\le c+O(n).
$$

Now feed the inversion circuit a uniform valid input entangled with
a reference copy of its tags. Place each reference bit on the same
side as its input bit. This input has Schmidt rank at most $(2w+1)^n$.
Indeed each tag is independently uniform on $[j]$, a disjoint union
of at most $2w+1$ dyadic intervals. Each interval gives a product
across the cut of fixed bits and local entangled pairs.

Use $U^\dagger S_{\rm low}PU$, where $S_{\rm low}$ swaps only low row
bits. This is a tensor contraction used for a rank bound. No physical
postselection is assumed. With the cut mirrored in the adjoint, the
result has log Schmidt rank at most
$$
              n\log(2w+1)+2c+2k\le 4c+o(N).
$$
On this particular input its distance from $|\Psi\rangle$ with clean
work is at most $2\epsilon+\sqrt{\tau}$. Replace the forward circuit
by the ideal one, then restore the full swap, then use the adjoint
bound on the ideal swapped state. The middle error uses the uniform
classical mixture on tracing out the reference. No worst-case shape
tail for coherent superpositions is needed.

Section 3 now proves the uniform cut inequality
$$
                4c\ \ge\ 2p(1-p)N-o(N).
$$
In particular every cut splitting the input bits in proportions
bounded away from zero and one costs $\Omega(N)$, with no restriction
on where the output leaves lie.

## 5. Consequences for layout and graph structure

* **Treewidth.** Weight the input tag leaves uniformly. A tree
  decomposition of width $t$ has a bag of size at most $t+1$ whose
  removal leaves components of weight at most one half. Assign each
  weighted vertex to a containing bag and take a weighted centroid of
  the tree. Unless the bag already has $\Omega(N)$ vertices, group
  components to put a constant fraction of the leaves on each side
  and assign the bag to one side. Bounded degree gives $O(t+1)$ cut
  edges, forcing $t=\Omega(N)$. The graph has $O(G+N)$ vertices.
  Also $G=\Omega(N)$ directly, since deleting gate vertices leaves
  just disjoint wire paths of treewidth at most one.
* **Planar circuit graphs.** The [weighted planar separator theorem
  of Lipton and Tarjan](https://doi.org/10.1137/0136016) gives a
  separator of size $O(\sqrt{G+N})$ with components of weight at
  most two thirds. The same argument forces $G=\Omega(N^2)$.
* **Local hardware.** Use one qubit per site on a fixed-dimensional
  integer grid, or any bounded occupancy. Partition into cubes of
  side $L=\Theta_d(N^{1/d})$ small enough for each to contain at most
  a quarter of the input bits. For every translation of the grid,
  a union of whole cubes contains between a quarter and a half of
  the input bits by greedy accumulation. The cut bound forces
  $\Omega(N)$ gates between cubes. For a uniformly random integer
  offset, each nearest-neighbor gate straddles cubes with probability
  $1/L$. Hence $G/L=\Omega(N)$. In particular the line costs
  $\Omega((n\log n)^2)$ and the square grid costs
  $\Omega((n\log n)^{3/2})$. This charges all physical movement and
  allows arbitrary placements of work qubits. In fact if arbitrary
  gates have Manhattan spans $b_i$, the union bound on the axes gives
  $$\sum_{i=1}^G \min(1,b_i/L)=\Omega(N).$$
  Thus even a circuit allowed long connections must pay total span
  $\Omega_d(N^{1+1/d})$ in every bounded-occupancy layout.

A bounded-degree expander can have linear size and linear balanced
cuts. Thus the separator argument alone cannot deliver a superlinear
unrestricted size bound. The specific remaining target from §2 is
a robust lower bound on the cost of realizing many different shifts
with the same connections.

## Verification scope

The [finite checks](../../../tests/test_routing_lower.py) compare the tableau
swap with inversion through $S_5$, test every shift setting for several
block sizes including unused tail positions, and enumerate permutations
through $S_7$ to check the decoder's conditional false weights and
probability sums for selected masks. These checks exercise the new
reductions. The asymptotic estimates and the external preprint results
are mathematical dependencies, outside the scope of the finite tests.
