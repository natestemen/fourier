# Can we turn the hidden swaps into binary periods?

Research checkpoint, 12 December 2026. The answer below rules out **one
way to build a detector**, not a polynomial-time detector in general.
Use the supplied-state model of [the main note, §1](gi-pgm-note.md#1-model-and-notation).

## Why try it?

A uniform superposition over a translate of a binary subspace has an easy
test: after bitwise Hadamards, every observed string is orthogonal to the
subspace. Suppose a single efficiently reversible relabeling of the basis
turned *every* coset for secret \(s\) into a translate of the same
nonzero binary subspace \(V_s\). The translate can vary with the input
coset, and \(V_s\) need not be known. Walsh samples from independent
hidden blocks would all lie in one proper subspace; null blocks, being
diagonal in the computational basis, would give uniform strings. On a
register of \(d\) bits, \(d+k\) null samples fail to span with
probability at most \(2^{-k}\) (union bound over nonzero orthogonal
vectors). Binary elimination would therefore give a one-bit detector.
This also works with an injective encoding into a larger bit register:
the Walsh measurement of *any* computational basis string is uniform.
This is a sufficient construction in the exact case; small measurement
bias alone is not an algorithm for finding a noisy binary period.

## Why a single classical relabeling cannot do this

Write \(X=G^t\), where \(G=(S_m\times S_m)\rtimes C_2\), and
\(H_s=\{1,h_s\}\), \(h_s=(s,s^{-1},1)\). For \(x\in X\), let
\(K_s(x,\cdot)\) be the uniform probability distribution on
\(xH_s^t\). We use discrete Markov kernels as a way of describing the
*basis supports*, not as oracles available to a detector. As a matrix
\(K_s=P_s^{\otimes t}\), and the density operator is
\(K_s/\operatorname{rank}(K_s)\). For kernels define

\[
 d(P,Q)=\mathbb E_{x\sim\mathrm{Unif}(X)}
              \|P(x,\cdot)-Q(x,\cdot)\|_{\rm TV}.
\]

**Proposition.** Let \(C_s\) be pairwise commuting stochastic kernels
in one common labeling of the states. If \(h_s,h_u\) do not commute, then

\[
 d(K_s,C_s)+d(K_u,C_u)\;\ge\;\tfrac12[1-(3/4)^t].
\]

In particular, at most \(2^{\lfloor m/2\rfloor}\)
out of the \(m!\) candidates can have individual error strictly less than
\([1-(3/4)^t]/4\). The comparator includes uniform addition from
candidate-dependent binary subspaces, since all such kernels commute.
The distance compares the whole output distributions, so there is **no**
assumption that next states use matching branch or mask indices.

*Proof.* In one coordinate, starting at the identity, first move
according to \(K_s\), then \(K_u\). The result is uniform on
\(\{1,h_s,h_u,h_sh_u\}\). The reverse product is uniform on
\(\{1,h_s,h_u,h_uh_s\}\). Noncommutation ensures that the four
entries in each list are distinct and exactly three are shared.
Left translation by the starting coordinate changes neither the counts
nor the distance. With \(t\) independent coordinates both supports
have size \(4^t\) and intersection size \(3^t\). Thus
\(d(K_sK_u,K_uK_s)=1-(3/4)^t\), exactly.

Put \(e_s=d(K_s,C_s)\). In a two-step walk, replacing the second
true kernel by \(C_u\) changes the output by at most \(e_u\) on
average, since \(K_s\) preserves a uniform starting point. Replacing
the first kernel then costs at most \(e_s\) by contraction of total
variation under the *same* next step \(C_u\). The reverse ordering
has the same bound. The two comparator products agree; the triangle
inequality proves the claim. The argument is unchanged by a basis
permutation. In a larger encoding average only over valid starting states;
the **true** first kernel stays uniform on the valid image, and contraction
in the second comparison holds on the entire output alphabet.

Any two candidates below the stated strict threshold must therefore
commute. As shown in [§12.5](gi-pgm-note.md#125-scope-obstruction-and-next-target),
after setting one candidate to the identity parameter the others are
commuting involutions of \(S_m\); their elementary abelian subgroup has
rank at most \(\lfloor m/2\rfloor\). This proves the count. Even a
polynomial-size list of different encodings with commuting comparators can
cover only a negligible fraction of all candidates by this criterion.

The obstacle already occurs at \(m=3\): take \(s=e\) and \(u=(123)\).
The two single-copy walks have distance \(1/4\); for four copies it
is \(175/256\). These are statements about row-normalized coset
kernels, not trace-distance lower bounds for the normalized quantum
states. A single preserved binary period does not require the full
kernels to commute; it is worth testing this weaker target separately.

## Can just one hidden Walsh parity survive?

Suppose the classical basis is injectively encoded in \(d\) bits; identify
\(X\) with the valid image. For each candidate choose a nonzero string
\(z_s\) and let \(T_s\) be XOR by \(z_s\). Let \(e_s\) be the fraction
of uniform valid \(x\) for which \(T_s x\notin xH_s^t\), including an
invalid output as failure. In fact, the following counting arguments work
for *any* commuting fixed-point-free permutations \(T_s\) on the ambient
basis, not only XOR maps. For XOR, if \(w\) is the Walsh outcome on the
hidden block, then
\[
 \Pr[w\cdot z_s=1]=e_s/2.
\]
Indeed the Walsh expectation of \((-1)^{w\cdot z_s}\) is the expectation
of translation \(T_s\) before the transform, and in the computational basis
the density matrix is \(1/|X|\) precisely on the within-coset pairs.
For the null input the same parity is fair. A perfect or sufficiently
nearly perfect unknown parity for every \(s\) would give the previous
binary-rank test without requiring a whole hidden coset to be affine.

**Exact obstruction.** At most \(t\,2^{\lfloor m/2\rfloor}\) candidates
can have \(e_s=0\) under one encoding, even with a different \(z_s\)
for each candidate. To see why, take two noncommuting swaps \(h_s,h_u\),
and write \(h=h_s,\ k=h_u\). Suppose the first moves \(T_sx,T_ux\)
are valid within their respective cosets and both second moves are
also valid. In coordinate \(i\), equality
\(T_uT_sx=T_sT_ux\) forces
\[
                 h^a k^b=k^c h^d ,
\]
where \(a,c\) indicate the outgoing \(s,u\) moves at \(x\), and \(b,d\)
the two respective second moves. If \(a=c=1\), the left side is in
\(\{h,hk\}\), the right in \(\{k,kh\}\), and the two sets are disjoint.
Therefore these outgoing masks cannot share an active coordinate. Fix
one \(x\) and bucket the perfect candidates by their first active
coordinate there (the mask cannot be empty because \(T_s\) is
fixed-point-free). Each bucket must consist of commuting swaps; apply
the §12.5 bound to each.

**Near-period obstruction.** Consider **any** \(n\ge1\) candidates and
let \(\bar e\) be their average failure probability. Write \(I_m\) for
the number of permutations in \(S_m\) squaring to the identity, including
the identity itself. Then
\[
          n\big[(1-\bar e)^2-2t\bar e\big]\ \le\ t I_m .
\]
For a starting row \(x\), bucket only those \(B(x)\) candidates whose
outgoing move is valid. By Cauchy–Schwarz at least
\((B(x)^2/t-B(x))/2\) unordered pairs collide in one bucket. At most
\(n(I_m-1)/2\) unordered pairs in the entire family commute: for each
\(s\), \(h_sh_u=h_uh_s\) precisely when \((s^{-1}u)^2=1\).
For each noncommuting pair that collides, the square argument forces at
least one of its second moves to fail. The probability that \(T_sx\)
is valid and \(T_u\) fails there is at most \(e_u\): \(T_s\) is
injective and \(x\) is initially uniform on \(X\). The reverse event
costs at most \(e_s\). Summing over all pairs costs at most
\((n-1)n\bar e\) in expectation. Use
\(\mathbb{E}B=n(1-\bar e)\), \(\mathbb E B^2\ge(\mathbb E B)^2\)
and \(B\le n\) in the collision lower bound to obtain the displayed
inequality.

In particular the candidates with \(e_s\le 1/(8t)\) number at most
\(2t I_m\), a negligible fraction of \(m!\) for polynomial \(t\).
Indeed \(I_m/m!=\sum_{j=0}^{\lfloor m/2\rfloor}
1/(2^j j!(m-2j)!)\le(m+1)/\lfloor m/3\rfloor!\).
This holds even for the *best* nonzero parity chosen separately for each
candidate. A rank-test argument demanding that a single parity survive
all \(d+O(1)\) independent draws with constant probability would need
\(e_s=O(1/d)\); here \(d\ge t\log_2 |G|\). It cannot get that
near-perfect parity for all secrets by any classical joint relabeling.
This is **not** a limit on arbitrary joint unitaries, aggregate evidence
from weak Walsh biases, or general polynomial-time detectors.

The small exhaustive check in
[tests/test_gi_commuting_kernels.py](tests/test_gi_commuting_kernels.py)
constructs the ordered supports independently in the wreath product.
