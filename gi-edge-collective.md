# A single spectral target for a matched-pair circuit

After restricting each input at a uniform trial edge, the child is either
null, or has an unknown swap in \(H=S_{m-1}\wr C_2\). Can we turn all the
subset tests into **one** yes/no measurement before outputting a pair?
Yes as a mathematical observable. It suffices to resolve a constant-sized
difference on the *typical input*, but the obvious circuit has a
factorial-dependent normalization. This is an alternative to the
[ordered tests](gi-edge-coupling.md), not a polynomial-time predictor.

### Which one-register filter to sum?

Let \(K=(m-1)!\), \(d=2K^2\), \(\tau=\operatorname{Tr}/\dim\),
\(C=K^{-1}\sum_u R_{h_u}\). Consider any Hermitian central group-algebra
element \(X\) supported only on flip-changing group elements.
Set \(b=\tau(CX)\), \(w=\tau(X^2)\).
Use the simultaneous lift \(X_J\) on a mask of copies \(J\) (not a tensor
product of the filter with itself), and let \(S=\sum_{J\in\mathcal M} X_J\)
where \(\mathcal M\) contains \(R\) distinct nonempty masks.

| State supplied to the spectral measurement of \(S\) | Mean | Variance |
|---|---:|---:|
| Null | \(0\) | \(Rw\) |
| Any fixed hidden child | \(Rb\) | \(R(w-b^2)\) |

The [two-mask factorization](gi-coherent-mask-detector.md) holds even for
crossing masks: tracing an ordered product \(X_J X_L\) against a fixed
hidden state forces each of the two odd group elements to be the hidden
involution. Indeed on a coordinate belonging to just one mask only the
identity and that involution are allowed by the input trace; on an
overlap the product is even and must be identity. At least two of the
three regions are nonempty for distinct masks. Thus the cross moment
is \(b^2\), since the coefficient at each hidden involution equals
\(b\) by centrality. On null the cross moment vanishes. The square of
a single filter preserves flip parity and has mean \(w\) under either
promise. These are moments of **one spectral measurement**, not a claim
that an ordered list of noncommuting measurements reports independent data.

Cauchy–Schwarz gives \(b^2/w\le\tau(C^2)=1/K\), with equality precisely
for nonzero real multiples of \(C\) among nonzero filters. In other words,
the plain class average is the best filter for this particular squared
mean versus null-variance objective; the sign filter serves a different
purpose in the first-hit algorithm. This optimization does not cover
nonlinear collective effects or adaptive information.

### The threshold works; at what gate cost?

Use \(X=C\), all \(R=2^t-1\) nonempty masks, and choose the least \(t\)
with \(\mu=R/K\ge256\). Then \(b=w=1/K\). Chebyshev's inequality shows
that on null the event \(S\ge\mu/4\) has probability at most \(16/\mu\),
and on any hidden child \(S\le3\mu/4\) also has probability at most
\(16/\mu\). Consequently even a *soft* threshold that rejects below
\(\mu/4\) and accepts above \(3\mu/4\), with constant implementation
error, distinguishes the child promises with a constant gap. On acceptance
keep the trial edge; on rejection replace its destination by a uniform
different vertex. If the two accept probabilities are \(a_h,a_0\),
the original edge advantage is exactly \((a_h-a_0)/m\).

Here \(S+I=d^t\,K^{-1}\sum_u \rho_u^{\otimes t}\): this is the ordinary
mixture likelihood, not a new optimal decision observable or a new
sample-complexity theorem. For prior context see
[Hayashi–Kawachi–Kobayashi](https://arxiv.org/abs/quant-ph/0604174).
The threshold above makes its required *absolute* resolution explicit.
The uniform tensor group vector has eigenvalue \(R\) for \(S\); simply
normalizing by that operator norm turns the constant gap into \(O(1/K)\).

There is a useful implementation baseline that does not enumerate masks.
Prepare a coherent **known candidate** \(u\) uniformly and flag whether
all \(t\) copies are in its \(+1\) eigenspace (use reversible sign flags
for \(R_{h_u}\)). This uses no oracle for the secret and never guesses
a block destination. The squared singular-value operator of this flag
map is \(K^{-1}\sum_u [(I+R_{h_u})/2]^{\otimes t}=(I+S)/2^t\).
The two known flag/subspace reflections give eigenangles with sine
equal to these singular values (up to the conventional factor of two).
The thresholds for sine are \(\sqrt{(1+\mu/4)/2^t}\) and
\(\sqrt{(1+3\mu/4)/2^t}\), separated by \(\Theta(1/\sqrt K)\).
Bounded-error phase estimation therefore implements the soft test with
\(O(\sqrt K)\) calls to polynomial-size circuits and \(O(m\log m)\)
supplied copies. This is also the familiar candidate-projector baseline,
**slower** than the existing \(\exp(O(m))\) recursive decoder for large
\(m\). To get a polynomial algorithm by this route, one needs direct
access at absolute resolution on the occupied spectrum, without paying
that square-root-factorial scale. The moment calculation alone does
not give that access. [Finite tests](tests/test_gi_edge_collective.py)
check the claims directly on small group actions.
