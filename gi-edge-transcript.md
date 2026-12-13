# Conditional scalar point scores after all local Fourier labels are known

**Restricted-model result.** This strengthens the
common-cut obstruction in [the point-score analysis](gi-edge-learning.md).
It concerns only a restricted measurement architecture, not general
joint processing. No priority or polynomial-time hardness claim is made.

Keep \(G=S_m\wr C_2\), \(N=m!\), \(d=2N^2\), \(D=d^t\), and
\(K_{ij}=N^{-1}\sum_s(1_{s(i)=j}-1/m)(I+R_{h_s})^{\otimes t}\).
First observe the *entire tuple* \(\tau=(\pi_1,\ldots,\pi_t)\) of
local irreducible labels, with regular isotypic projector
\(Q_\tau=\bigotimes_a Q_{\pi_a}\). These projectors commute with every
candidate. In a block write \(K_{ij,\tau}\) for the restriction,
not a further pinching of its matrix indices.

Let \(\delta=\Pr[j=s(i)]-1/m\) for a uniformly random hidden permutation
and the measurement's own outputs. Each family of edge effects is a POVM:
\(\sum_{ij} E_{ij,\tau}=I_\tau\). A fixed hard-coded pair can be correct
for a particular permutation; no per-secret upper bound is asserted.

**Bound.** Suppose \(t=\mathrm{poly}(m)\). Conditional on
\(\tau\), suppose the edge effect is a real polynomial
\(p_{ij,\tau}(K_{ij,\tau}/\Lambda_{ij,\tau})\), bounded in \([0,1]\)
on the entire real interval \([-1,1]\), of degree at most \(L\), with
\(\Lambda_{ij,\tau}\ge\|K_{ij,\tau}\|\) (zero blocks need no scaling).
The normalizations and polynomials may be arbitrary functions of the
**full** transcript. For constants \(c,c'>0\), for sufficiently large
\(m\), the absolute excess over guessing satisfies
\[
 |\delta|\ \le\ O\!\left(t e^{-c\sqrt m}\right)
       + O\!\left(m^2(L+1)2^{-c'm}\right).
\]
Thus inverse-polynomial excess requires \(L=2^{\Omega(m)}\) in this
architecture. Arbitrary operations *inside* a block with access to
multiplicity indices, noncommuting axes, input-dependent flags or a
different encoding of the inputs are not claimed to have this form.

## A set of individually good labels

Let \(q_\pi=d_\pi^2/d\) be regular Plancherel weight. A wreath label
is indexed by an unordered pair of distinct diagrams \(\lambda,\mu\),
or by an equal pair with a sign. Under Plancherel it is sampled by
drawing two independent symmetric-group Plancherel diagrams, forgetting
their order and tossing a fair sign on equality: the representation
dimensions are respectively \(2d_\lambda d_\mu\) and \(d_\lambda^2\).
Fix absolute constants \(B,H\) sufficiently large. Call \(\pi\) good if
both diagrams have at most \(B\sqrt m\) rows and columns and
\(q_\pi\ge e^{-H\sqrt m}\). The exceptional mass is \(O(e^{-c\sqrt m})\).
For the shape cutoff use the Robinson–Schensted correspondence:
the longest increasing subsequence of a uniform permutation has the
first-row law, and reversal gives the first-column law. For length
\(a=\lceil B\sqrt m\rceil\) the expected number of such subsequences
is \(\binom ma/a!\le(e^2m/a^2)^a\). For the weight cutoff the number of
labels is at most \(2p(m)^2=e^{O(\sqrt m)}\), where \(p(m)\) counts
partitions: from Euler's product,
\(\log p(m)\le u m+\sum_{k\ge1}[k(e^{uk}-1)]^{-1}
\le u m+\pi^2/(6u)\) at \(u=m^{-1/2}\).

For a good label write \(c_\pi(g)=\chi_\pi(g)/d_\pi\). If
\(g=(v,w,0)\) has components with the same cycle type moving \(n\)
vertices each, there is an absolute \(C\) such that for \(n>0\)
\[
 |c_\pi(g)|\le(C/\sqrt m)^n. \tag{1}
\]
For \(n\le\sqrt m\), the wreath normalized character on this type is
the product of the two symmetric-group normalized characters (also for
equal diagrams). By the [Féray–Śniady character bound, Theorem 1](https://arxiv.org/abs/math/0701051),
each factor is bounded by
\([a_0\max(r(\lambda)/m,c(\lambda)/m,\ell/m)]^\ell\), where
\(\ell\) is transposition length. Here \(n/2\le\ell\le n\), so both
factors together give (1). For \(n>\sqrt m\) use column orthogonality:
\(|c_\pi(g)|\le(q_\pi |\mathrm{Cl}_G(g)|)^{-1/2}\). Conjugating the
two components independently gives a class at least
\(|\mathrm{Cl}_{S_m}(v)|^2\); the reciprocal component class size is
at most \(n^{n/2}/(m)_n\le(e/\sqrt m)^n\), by the elementary
centralizer count in the point-score note. Now absorb \(e^{H\sqrt m/2}\)
in the constant to the power \(n\). For **every** flip element (no
constraint on cycle type), class size at least \(N\) likewise gives
\[
 |c_\pi(g)|\le e^{H\sqrt m/2}/\sqrt N. \tag{2}
\]

## Uniform witnesses in every good transcript

Choose \(k=\lfloor\alpha m\rfloor\), where \(0<\alpha<1/3\) is a fixed
constant sufficiently small that \(e^{\alpha C^2}-1<1/4\). Fix a
vertex \(i\) and generate \(A\) by \(k\) disjoint transpositions
avoiding it. Let \(J=\{(u,u,f):u\in A,\ f=0,1\}\) and let \(P\) be
the average of the regular action over \(J\). For each good \(\pi\),
define the state uniform on the range of \(Q_\pi P\). This range is
nonempty: its dimension, divided by \(\operatorname{Tr}Q_\pi/|J|\), is
\(\sum_{g\in J}c_\pi(g)\). The total magnitude *apart from identity*
is bounded by
\[
 (1+C^2/m)^k-1 + 2^k e^{H\sqrt m/2}/\sqrt N <1/2 .
\]
The first term counts the number of designated swaps present, using
(1); the other term uses (2). Write this state as \(\omega_\pi\).

For every \(s\in A\), \(\operatorname{Tr}\omega_\pi R_{h_s}=1\).
For \(s\notin A\) its magnitude is \(O(m^{-1/2})\), uniformly in both
\(s\) and good \(\pi\). The numerator of the trace ratio is now the sum
of normalized characters over \(h_sJ\). Flip contributions again have
superpolynomially small total. For the no-flip terms, the components
\(su,s^{-1}u\) have the same cycle type because \(u=u^{-1}\) and
\(us\) is conjugate to \(su\). Put \(z=C/\sqrt m\). If \(s\) fails to
preserve \(b\) of the prescribed unordered pairs individually, the sum
over \(u\in A\) of \(z^{|\mathrm{supp}(su)|}\) is at most
\((2z)^b(1+z^2)^{k-b}\): at least one designated vertex moves on each
bad pair, and both, or neither, move on a good pair. For \(b>0\) this is
\(O(m^{-1/2})\). For \(b=0\) and \(s\notin A\) at least two points outside
the pairs move, giving a further \(z^2\) and the same bound. The
denominator of the trace ratio is at least \(1/2\) as just proved.

Consequently any \(\tau\) consisting entirely of good labels has the
product witness \(\bigotimes_a\omega_{\pi_a}\), irrespective of whether
its labels are distinct. On a wrong marked edge the \(2^k\) clustered
secrets contribute \(-2^{t+k}/(mN)\) to the score expectation, whereas
all positive terms together contribute at most \((1+C_1/\sqrt m)^t/m\).
If \(t\ge\log_2 N-k/2\), the ratio of the latter to the former is
at most \(2^{-k/2}\exp(O(\sqrt m\log m))=o(1)\) at the threshold
and decreases above it. Relabeling endpoints to treat every output edge
preserves each local central isotypic projector. Thus
\(\Lambda_{ij,\tau}\ge 2^{t+k}/(2mN)\) throughout all good transcripts.

## Adding up the transcript-conditioned scores

In every transcript the trace of \(K_{ij,\tau}\) is zero: its trace is
proportional to a centered edge average of
\(\prod_a(1+c_{\pi_a}(h_s))\), constant in \(s\) since swaps are conjugate.
On good transcripts remove the constant term from each polynomial and
apply \(|p(x)-p(0)|\le 2L|x|\) from Bernstein's inequality. Summing
the traces of the squared block scores costs no more than their full
Hilbert–Schmidt mass, namely \(D(2^t-1)(m-1)/N\) after summing over
edges. The absolute good-transcript bias is therefore bounded by
\(4Lm(m-1)2^{-k}\).

On an actual hidden input, each local label has probability
\(q_\pi(1+c_\pi(h_s))\le2q_\pi\), uniformly in \(s\). The probability
of *any* bad label is \(O(t e^{-c\sqrt m})\) by a union bound. Its
contribution to excess accuracy has magnitude at most that probability,
even if arbitrary processing is used on those exceptional transcripts.
Indeed this contribution is exactly the expectation of
\(1_{\rm bad}(1_{j=s(i)}-1/m)\) under the actual joint outcome law.
This proves the high-\(t\) claim. For \(t<\log_2 N-k/2\) the unrestricted
Gram/Cauchy–Schwarz bound \(|\delta|\le\sqrt{(2^t-1)(m-1)/N}\)
already gives \(O(\sqrt m\,2^{-k/4})\), which completes the estimate.
The [finite checks](tests/test_gi_edge_transcript.py) independently verify
the label laws, conditional witnesses and block-trace accounting.
