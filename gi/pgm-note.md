# Pretty good measurement for the graph isomorphism hidden subgroup family

Research checkpoint, 1 December 2026. This is a separate investigation from
the full-QFT theorem in [paper.tex](../paper.tex); that manuscript is unchanged.

**Current status, 11 December 2026.** Section 19 derives a single-exponential
upper bound for the specified supplied-state decision and recovery problem:
\((3\sqrt3/2)^{m+o(m)}\) gates with quasipolynomial copies and space.
The new converter erases an internally generated translation label using a
smaller decoder. This is an internally checked research result, not a
priority determination or a polynomial-time algorithm for graph isomorphism.

**Prior checkpoint, 2 December 2026 (§§15–16).** The strongest then-derived
constant-error bound was
\(\exp[\tfrac12m(\log\log m-\log\log\log m)+O(m)]\)
coherent gates, with \(\exp(O(\log^3m))\) supplied states and
retained qubits, for the specified order-two promise. A state-only
reduction extends decision to recovery of the hidden permutation.
At that checkpoint the local converter still cost \(b!\), and
\(\exp(O(m))\) remained open. Two fresh-context internal proof audits found no fatal or major
defect. The proof-presentation corrections and literature comparison are
recorded in §17. These are AI-assisted checks, not external human peer
review or a certificate of priority. The sample and space bounds are
quasipolynomial, not polynomial.

The following summaries record earlier checkpoints, not current best bounds.

Follow-up checkpoint: Sections 8–10 give an explicit decision circuit with
\(O(\sqrt{m!}\log(1/\epsilon))\) ideal candidate-stack calls, without
a minimum-positive-eigenvalue assumption. They also audit a different,
missing-harmonic subspace construction. Neither route is polynomial time.

Second follow-up, 2 December 2026: Section 11 constructs a polynomial-cost
anchor-coordinate symmetry reduction and an explicit near-isometry for
the remaining multiplicity-space test. It proves exact blockwise moment
identities and tests subgroup-by-subgroup anchor erasure. The combined
subspace measurement itself remains unimplemented in polynomial time.

Third follow-up, 2 December 2026: Section 12 constructs efficient reflections
for elementary-binary subgroup images and commuting candidate batches.
The new decision bound is
\(\sqrt{m!/2^{\lfloor m/2\rfloor}}\,\mathrm{poly}(m,\log(1/\epsilon))\).
This improves our previous construction but remains factorial-time; the
full nonabelian image reflection and polynomial-time decision remain open.

Fourth follow-up, 2 December 2026: Section 13 targets removal of the
factorial scale. It proves deterministic subgroup restriction and a
conditional lifting theorem for approximate, nonprojective batch decoders.
It also identifies a quantitative obstruction to the naive balanced-product
construction. **No non-factorial coset-state decoder has been established
in this checkpoint; the proved runtime remains that of Section 12.**

## Original PGM outcome

The pretty-good measurement (PGM) is informative with polynomially many
mixed coset states. However, the direct candidate-projector construction
has a factorial normalization overhead. The following three statements
make the separation precise, with \(N=m!\) candidates and \(t\) copies:

\[
 \frac{1}{1+(N-1)2^{-t}}
 \le P_{\rm PGM}\le P_{\rm opt}\le\min(1,2^t/N),
 \qquad
 p_{\rm stack}=\frac{1+(N-1)2^{-t}}{N}.
\]

In every regime allowing constant-probability identification, a bounded
odd-polynomial singular-value amplifier of this particular normalized
stack needs \(\Omega(\sqrt{m!})\) degree to obtain constant success.
This is a restricted implementation obstruction, not an HSP or graph
isomorphism lower bound. It does not establish that this overhead is
sufficient; smaller singular values can make a uniform implementation
more expensive.

There is also a positive structural observation: after discarding only
\(\delta\) spectral probability from each actual candidate state, the
unscaled frame operator has condition number at most
\(O(\delta^{-2})\) once \(2^t\ge N\). Thus worst-case conditioning alone
is not the right diagnosis. The unresolved operation is efficient access
to that useful spectral subspace, with an appropriate normalization and,
for identification, a circuit that produces the candidate label.

The PGM success inequality specializes the known rank/purity bound of
Beigi and König, Lemma A.3 [1]. The equations and implementation tradeoff
below are an explicit audit for this family, not a claim of priority for
a new general state-discrimination theorem. Generic PGM implementations
using polar decomposition, block encodings, and amplitude amplification
already exist [2,3].

In plain language, each possible matching between the two graphs predicts
a quantum state. The PGM is a joint measurement designed to tell these
overlapping states apart. Writing down that measurement is not the same
as building its circuit. Our Fourier methods supply efficient changes of
basis and coherent arithmetic; this investigation asks whether those
ingredients also supply the extra joint operation across many copies.
The answer so far is no for the direct construction, with a more specific
structural target left open below.

## 1. Model and notation

Let each graph have \(m\) vertices. Work in the known subgroup

\[
 G=(S_m\times S_m)\rtimes\mathbb Z_2\le S_{2m},
 \qquad N=m!,\qquad g=|G|=2N^2.
\]

The bit in \((a,b,c)\) exchanges the two factors. Thus
\((a,b,c)(d,e,f)=(a d_c,b e_c,c\mathbin\oplus f)\), with
\((d_c,e_c)=(d,e)\) when \(c=0\) and \((e,d)\) when \(c=1\).
The promised nontrivial hidden subgroups are

\[
 H_s=\{e,h_s\},\qquad h_s=(s,s^{-1},1),\qquad s\in S_m.
\]

Each \(h_s\) swaps the two halves using a bijection, and \(h_s^2=e\).
All candidates are conjugate: conjugation by \((u,v,0)\) sends \(s\)
to \(u s v^{-1}\). This is the cross-half family from the rigid-graph
isomorphism reduction, not a uniform prior over every perfect matching
on \(2m\) objects. Restricting the hiding oracle to the known subgroup
\(G\) is allowed. It is not a promise of access to the unknown \(s\).

There are two distinct tasks in this note:

* **Identification:** the subgroup is nontrivial and \(s\) has uniform
  prior \(1/N\); output \(s\).
* **Decision:** prior \(1/2\) on the trivial subgroup, and total prior
  \(1/2\) distributed uniformly over the nontrivial candidates.

The symmetry of the measurements considered here makes their conditional
performance identical for every nontrivial \(s\). A high-success
identification procedure also decides the promise problem by checking its
output with the oracle: \(f(h_s)=f(e)\) holds exactly for the correct
nontrivial candidate, and never holds for any candidate if the hidden
subgroup is trivial.

That last verification describes the usual oracle formulation only.
The algorithms in §§13–19 instead receive **independent supplied mixed
states with the same fixed unknown \(s\)**, or independent null states.
They have no hiding-function queries, unknown-state preparation unitary,
preparation inverse, or reflection about an unknown input. Their guarantees
hold for each fixed \(s\), not only after averaging over the prior.
The state-only recovery proof is §16.4; it does not use the oracle check.
All known group operations, ancilla preparations, controlled arithmetic,
and angle synthesis are charged to a uniform finite-gate implementation.
No free quantum random-access memory or exponentially precomputed circuit
table is assumed. Here “exact input model” means this precise access
promise, not a zero-error algorithm.

Use the right regular representation
\(R(x)|a\rangle=|a x^{-1}\rangle\). Ignoring the random coset label
gives the actual mixed state

\[
 \rho_s=\frac{I+R(h_s)}{g}=\frac{2}{g}P_s,
 \qquad P_s=\frac{I+R(h_s)}2.
\]

For \(t\ge1\), define

| Symbol | Meaning |
|---|---|
| \(q=2^t\) | Reciprocal occupied fraction for one candidate |
| \(D=g^t\) | Full Hilbert-space dimension |
| \(r=D/q\) | Rank of each candidate projector |
| \(Q_s=P_s^{\otimes t}\) | Candidate support projector |
| \(\rho_{s,t}=Q_s/r\) | The supplied \(t\)-copy mixed state |
| \(A=\sum_s Q_s\) | Unnormalized frame operator |
| \(\beta=1+(N-1)/q\) | Convenient second-moment parameter |

No purification identifying the random coset is supplied to the decoder.
Also, \(N^{-1}\sum_s\rho_s^{\otimes t}\) is **not**
\((N^{-1}\sum_s\rho_s)^{\otimes t}\): the same unknown \(s\)
occurs in every copy.

## 2. Exact moments and an informative PGM

For \(s\ne u\), the regular representation has zero trace on each of
\(h_s,h_u,h_sh_u\). Expanding the two projectors therefore gives

\[
 \operatorname{Tr}(P_sP_u)=g/4,
 \quad
 \operatorname{Tr}(Q_sQ_u)=r/q,
 \quad
 \operatorname{Tr}Q_s=r.
\]

Consequently

\[
 \operatorname{Tr}A=Nr,
 \qquad \operatorname{Tr}A^2=Nr\beta,
 \qquad \bar\rho:=\frac1N\sum_s\rho_{s,t}=\frac{A}{Nr}.
\]

The PGM effects for identification are

\[
 E_s=A^{-1/2}Q_sA^{-1/2}.
\]

Inverse square roots are taken only on the support of \(A\). The effects
sum to its support projector, so add the complementary projector as a
failure outcome. It has zero probability on every nontrivial candidate.

### Success bounds

For any identifying POVM \(\{F_s\}\),
\(\rho_{s,t}\le I/r\) and \(\sum_sF_s\le I\) imply

\[
 P_{\rm ident}=\frac1N\sum_s\operatorname{Tr}(F_s\rho_{s,t})
 \le\frac{D}{Nr}=\frac qN.
\]

For the PGM, put \(T_s=Q_sA^{-1/2}Q_s\). It has rank at most \(r\).
Cauchy--Schwarz twice gives

\[
 \begin{aligned}
 P_{\rm PGM}
 &=\frac1{Nr}\sum_s\operatorname{Tr}(T_s^2)\\
 &\ge\frac{1}{Nr^2}\sum_s(\operatorname{Tr}T_s)^2
 \ge\frac{(\operatorname{Tr}\sqrt A)^2}{N^2r^2}.
 \end{aligned}
\]

For the eigenvalues \(\lambda_j\) of \(A\), Hölder's inequality yields
\((\sum_j\sqrt{\lambda_j})^2\ge(\sum_j\lambda_j)^3/
\sum_j\lambda_j^2\). Substitution proves

\[
 P_{\rm PGM}\ge\frac1\beta.
\]

This is the equal-rank specialization of [1, Lemma A.3]. In particular,
\(q\ge(N-1)/\epsilon\) suffices for success at least \(1-\epsilon\),
with \(t=O(m\log m+\log(1/\epsilon))\). Covariance under the
conjugation action makes this an individual-candidate guarantee, not
only an average over an easy subset of candidates.

This does not assume that the multicopy PGM is optimal. The known
multicopy optimality theorem in [4] requires a Gelfand pair. Here that
condition fails for \(m\ge3\): the wreath-product irrep induced from
the standard and trivial \(S_m\) irreps has dimension \(2(m-1)\)
and an \(h_s\)-fixed space of dimension \(m-1>1\). The case \(m=2\)
is exceptional, so numerical success there cannot establish the general
structure.

## 3. A cheap candidate circuit with expensive normalization

Consider the rectangular analysis map

\[
 B=\frac1{\sqrt N}\sum_s |s\rangle\otimes Q_s,
 \qquad B^\dagger B=A/N.
\]

A unitary can expose \(B\) as a successful ancilla block: prepare a
uniform permutation label \(s\), and implement each projector
\((I+R(h_s))/2\) by a controlled involution and a Hadamard-test flag.
Keep the label and require all \(t\) flags to be zero. Uniform permutation
preparation and controlled permutation multiplication have polynomial
cost; an explicit table of \(m!\) candidates is unnecessary. The
success test checks known flag bits, not the unknown hidden subgroup.
This describes an ideal arithmetic circuit, not a finite-gate compiler
implemented by the numerical probe.

The polar factor on the support is

\[
 V=B(B^\dagger B)^{-1/2}
   =\sum_s |s\rangle\otimes Q_sA^{-1/2}.
\]

Measuring its label realizes the PGM. But, on **each actual mixed input**,

\[
 p_{\rm stack}
 =\operatorname{Tr}(\rho_{u,t}B^\dagger B)
 =\frac{1+(N-1)/q}{N}=\frac\beta N.
\]

The small acceptance is thus not an artifact of testing invalid inputs.
Nor does a well-behaved normalized state after postselection constitute
an efficient implementation: obtaining that branch must be paid for.

### A restricted polynomial-amplification lower bound

Suppose this block is converted to its polar isometry using a degree
\(\ell\) bounded odd singular-value polynomial \(p\), with
\(|p(x)|\le1\) on \([-1,1]\). Bernstein's inequality for
\(p(\sin\theta)\), together with \(p(0)=0\), gives

\[
 |p(x)|\le\ell\arcsin x\le(\pi/2)\ell x,
 \qquad 0\le x\le1.
\]

The probability in the successful output block on any \(\rho_{u,t}\)
is consequently bounded by

\[
 \operatorname{Tr}\!\left[
 \rho_{u,t}\,p\!\left(\sqrt{A/N}\right)^\dagger
                   p\!\left(\sqrt{A/N}\right)\right]
 \le\frac{\pi^2}{4}\ell^2\frac\beta N.
\]

To implement the PGM dilation with even constant good probability
\(\gamma'>0\), this architecture needs
\(\ell\ge(2/\pi)\sqrt{\gamma'N/\beta}\).
If identification with constant success \(\gamma>0\) is possible at
all, Section 2 requires \(q\ge\gamma N\), whence
\(\beta\le1+1/\gamma\). Therefore

\[
 \ell=\Omega(\sqrt N)=\Omega(\sqrt{m!}),
 \qquad\text{hence}\qquad \ell=\exp(\Omega(m\log m)).
\]

Changing the number of copies within the informative regime does not
remove this obstruction. This degree bound concerns only bounded
odd-polynomial amplification of the specified \(B\). It does **not**
cover arbitrary circuits using explicit group structure, alternative
encodings, other measurement dilations, or all binary decision tests.
The scalar-polynomial reasoning is the same restricted-access principle
audited for our direct-induction architecture; see
[the amplification probe](../experiments/amplification_lower_bound_probe.py) and [5].

## 4. Why worst-case conditioning is not the whole explanation

The uniform vector in the regular representation is fixed by every
\(R(h_s)\), so \(A\) has eigenvalue \(N\) for every \(t\).
Since \(A\le NI\), its norm is exactly \(N\). Moreover
\(\lambda_{\min}^+(A)\le\operatorname{Tr}A^2/\operatorname{Tr}A
=\beta\). Thus its support condition number is at least \(N/\beta\).
This worst-case statement does not describe which spectral sectors the
actual states occupy.

For \(0<a<b\), let \(\Pi_{[a,b]}\) project onto the corresponding
spectrum of \(A\). Since \(\operatorname{rank}A\le Nr\),

\[
 \operatorname{Tr}(\bar\rho\,1_{(0,a)}(A))\le a,
 \qquad
 \operatorname{Tr}(\bar\rho\,1_{(b,\infty)}(A))\le\beta/b.
\]

The first inequality uses the rank bound; the second uses the exact
second moment. Their sum bounds the discarded probability. Conjugation
permutes the candidates and fixes \(A\), so these spectral probabilities
are identical for every \(\rho_{s,t}\).

For \(0<\delta<1\), choosing \(a=\delta/2\), \(b=2\beta/\delta\) discards at most
\(\delta\) probability from each candidate, while the retained spectrum
has ratio \(b/a=4\beta/\delta^2\). For \(q\ge N\), this is at most
\(8/\delta^2\), independent of \(m!\). The resulting state disturbance
is bounded by the gentle-measurement estimate
\(\|\rho_{s,t}-\Pi_{[a,b]}\rho_{s,t}\Pi_{[a,b]}\|_1
\le2\sqrt\delta\); a probability budget \(\delta\) must not be
silently called an operator or diamond-norm error of \(\delta\).

This is the useful opening. However, the readily available block is
still \(A/N\), whose useful eigenvalues are of order \(1/N\), or
\(B\), whose useful singular values are of order \(1/\sqrt N\).
Simply renaming the matrix does not rescale a physical block encoding.
The full \(A\) also cannot have normalization smaller than its norm
\(N\). An improvement must efficiently isolate the useful part and
change the access construction, not merely quote its condition number.

For **identification**, even a cheap encoding of the truncated frame is
not sufficient by itself. One also needs an outcome-producing map, such as

\[
 C\Pi_{[a,b]},\qquad C=\sum_s|s\rangle\otimes Q_s,
\]

whose norm is at most \(\sqrt b\) and whose supported singular values
are at least \(\sqrt a\). An efficient encoding of
\(C\Pi_{[a,b]}/\sqrt b\), with all work and labels accounted for,
would permit a polynomial-overhead polar implementation at fixed error.
Our current circuits do not provide that encoding.

## 5. Keep binary decision separate

For the equal-prior decision task, the two states are
\(\rho_0=I/D\) and \(\rho_1=\bar\rho=A/(Nr)\).
They commute. Write \(L=qA/N=D\rho_1\). The exact binary PGM has

\[
 E_0=(I+L)^{-1},\qquad E_1=L(I+L)^{-1},
\]

and success probability

\[
 P_{\rm binary\,PGM}
 =1-\frac1D\operatorname{Tr}\frac{L}{I+L}.
\]

The optimal binary (Helstrom) success is
\(1/2+\operatorname{Tr}|L-I|/(4D)\), realized by thresholding
\(A\) at \(N/q\). These formulas define measurements, not efficient
circuits for them.

### Copy requirement for decision

Decision also needs sufficiently many copies in this coset-state model.
The same trace moments give, for \(\Delta=\rho_1-\rho_0\),

\[
 \operatorname{Tr}\Delta^2=\frac{q-1}{ND}.
\]

Indeed \(\operatorname{Tr}\rho_1^2=q\beta/(ND)\), and subtracting
\(1/D\) leaves the displayed expression. Cauchy--Schwarz yields
\(\|\Delta\|_1\le\sqrt{D\operatorname{Tr}\Delta^2}\), hence

\[
 P_{\rm binary\,opt}
 \le\min\!\left(1,\frac12+\frac14\sqrt{\frac{q-1}{N}}\right).
\]

A constant advantage \(\eta>0\) over random guessing therefore requires
\(q\ge1+16\eta^2N\). This is a total-copy statement for the specified
input states, not a lower bound on arbitrary oracle algorithms or a
separate theorem about how many registers each gate must entangle.

### A restricted obstruction for binary spectral filters

Suppose the accepting effect is \(g(M)\), where \(M=A/N\) and \(g\)
is a real degree-\(\ell\) polynomial satisfying \(0\le g(x)\le1\)
throughout \([0,1]\). The classical Markov polynomial inequality,
rescaled from \([-1,1]\), gives the conservative bound
\(\sup|g'|\le2\ell^2\). Consequently
\(|g(x)-g(0)|\le2\ell^2x\). Since \(\operatorname{Tr}\Delta=0\),

\[
 \begin{aligned}
 |\operatorname{Tr}(\Delta g(M))|
 &\le2\ell^2\left(\operatorname{Tr}(\rho_1M)
                         +\operatorname{Tr}(\rho_0M)\right)\\
 &=2\ell^2\left(\frac\beta N+\frac1q\right).
 \end{aligned}
\]

At \(q=\Omega(N)\), constant decision advantage requires
\(\ell=\Omega(\sqrt N)\) in this normalized-matrix polynomial model.
Unlike the stack argument, this permits a nonzero constant term in the
accepting effect. It still does not cover arbitrary decision circuits,
alternative access models, or a structural implementation of the next
projector. This is an access-model diagnosis, not a graph-isomorphism
hardness theorem.

### An alternative sufficient target

There is a simpler sufficient target than the full identifying PGM.
If \(\Pi_{[a,b]}\) from Section 4 were efficiently measurable,
label its successful outcome nontrivial. Nontrivial candidates are
accepted with probability at least \(1-\delta\); the trivial state is
accepted with probability at most

\[
 \frac{\operatorname{rank}A}{D}\le\frac Nq.
\]

The equal-prior decision success is therefore at least
\(1-(\delta+N/q)/2\). This route does not need to output a matching.
Our direct-stack lower bound must not be presented as ruling it out.
The missing ingredient is a cheap implementation of this bulk spectral
projector; accessing it through the existing normalized block has not
removed the costly scale.

## 6. What our representation machinery can already reach

Expanding the tensor product yields

\[
 \frac AN=2^{-t}\sum_{I\subseteq[t]}C_I,
 \qquad
 C_I=\frac1N\sum_s
       \left(\bigotimes_{j\in I}R_j(h_s)\right)\otimes I_{\bar I}.
\]

For a nonempty subset \(I\), this is a conjugacy-class average under
the diagonal \(G\)-action on those registers. On a diagonal irreducible
component it is scalar. For wreath-product irreps, the scalars are
\(0\) for unequal pairs \(\lambda\ne\mu\), and
\(\pm1/d_\lambda\) for equal-pair sign sectors. To see this, the scalar
is \(\chi_\tau(h_e)/d_\tau\): unequal-pair characters vanish, whereas
equal-pair extensions have character \(\pm d_\lambda\) and dimension
\(d_\lambda^2\). A QFT over \(G\) plus controlled group action can expose
the relevant irreducible label [6]; this does not resolve a basis within
its tensor-product multiplicity space. Coherently
controlling the subset requires only \(t\) bits, not explicit enumeration
of all \(2^t\) subsets.

This provides polynomial-cost access to individual terms and to the
normalized average, not to its informative spectral decomposition.
Overlapping subset operators need not commute. For example, at \(m=3\)
take three copies of the four-dimensional unequal-pair irrep labelled
by \(((3),(2,1))\). The probe finds
\(\|[C_{\{1,2\}},C_{\{2,3\}}]\|_2=1/2\), with a commutator entry
equal to \(1/4\); a regression test checks this concrete witness.
Thus the individual class averages cannot simply be diagonalized in
one common basis. One-box branching is
multiplicity-free, whereas the diagonal tensor-product decomposition
introduces repeated copies of irreducible components. The branching
weights in our paper do not already resolve those multiplicity spaces.
Related missing-harmonic measurements also distinguish between easy
individual subset projectors and the difficult projector onto their
combined span [7]. They are not simply identical to the PGM here.

The next concrete targets are therefore:

1. **Decision target:** construct the bulk spectral test for \(A\)
   without paying the \(1/N\) scale of the present block encoding.
2. **Identification target:** construct a locally factored bulk analysis
   map with polynomial normalization, including the candidate output.

Both need a genuinely different use of symmetry, recoupling, or
preconditioning. Faster angle evaluation alone cannot change the
normalized-stack lower bound. Conversely, structured PGM implementations
are not hopeless in principle: symmetry-adapted port-based-teleportation
measurements provide a precedent where generic recovery bounds are too
pessimistic [8]. That result does not supply the missing factorization
for graph isomorphism.

Resource accounting must include the coherent computations, not merely
the number of named rotations. A candidate label needs only
\(\lceil\log_2(m!)\rceil=\Theta(m\log m)\) qubits, so the direct
construction does not require an explicit factorial-size label register.
The \(t=\Theta(m\log m)\) group registers themselves occupy
\(\Theta(m^2\log^2m)\) qubits at constant target error, before decoder
workspace. The obstruction above concerns repeated coherent operations,
not a factorial storage requirement. Our QFT arithmetic improvements can
reduce polynomial costs of the available changes of basis; they do not
remove the normalization factor or give the missing tensor-product
multiplicity operations. Any proposed improvement must specify those
operations and their reversible parameter computations, without a
factorial-size precomputed table. The dense verifier deliberately does
not meet that requirement and is only a small-instance reference.

## 7. Verification and reproducibility

The companion `experiments/pgm_probe.py` is a dense small-instance
algebra verifier, **not** an efficient quantum implementation. It works
in full Fourier block decompositions, retaining their regular
multiplicities, rather than treating sampled blocks as the whole state.
Dimension limits must reject an incomplete calculation rather than
silently report it as a total success probability.
All matrix arithmetic is floating point; full sector coverage is not a
claim of exact arithmetic or a certified numerical spectral gap.

Tests in `tests/test_pgm_probe.py` check group conventions, projector
identities, trace moments, the analytic bounds, and agreement with an
independent regular-representation calculation at small sizes. Numerical
inverse square roots are restricted to their detected support; numerical
rank thresholds and residuals must accompany the output.

The archived run in [`data/pgm_audit.json`](data/pgm_audit.json)
covers 13 cases: \(m=2,t=1,\ldots,6\); \(m=3,t=1,\ldots,4\);
\(m=4,t=1,2\); and \(m=5,t=1\). Two complete executions produced
identical reported values. The largest recorded normalization or
moment-formula residual was \(8.9\times10^{-16}\). The artifact records
the exact reproduction command, numerical tolerances, library versions,
source-file hashes, full sector coverage, and the noncommutation witness.

For the six-candidate \(m=3\) ensemble:

| Copies | Identifying PGM | Proven lower bound | Direct-stack acceptance | Binary PGM | Optimal binary test |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.324074 | 0.285714 | 0.583333 | 0.524074 | 0.569444 |
| 2 | 0.544774 | 0.444444 | 0.375000 | 0.572972 | 0.633102 |
| 3 | 0.738210 | 0.615385 | 0.270833 | 0.655670 | 0.719147 |
| 4 | 0.862383 | 0.761905 | 0.218750 | 0.758718 | 0.836377 |

These columns have different meanings. For example, with four copies,
the ideal PGM outputs the correct one of six candidate matchings with
probability about 86.2%. Our easy candidate-stack circuit reaches its
unamplified flagged branch only 21.875% of the time; this branch alone
is not the PGM. The last two columns answer a different question, with
an extra trivial-subgroup hypothesis and equal total prior on each side.

Run these commands from the repository root to reproduce the table and check the results.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m gi.experiments.pgm_probe --m 3 --copies 1 2 3 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/pytest -q gi/tests/test_pgm_probe.py
```

All 28 focused tests passed at this checkpoint, including independent
regular-representation crosschecks at \(m=2,t\le2\) and \(m=3,t=1\).
The full repository regression suite also passed: **1,426 tests** in
69.68 seconds with the same single-thread numerical-library settings.

Small-size success, especially at the exceptional \(m=2\), is not an
asymptotic circuit result. No claim is made that multicopy PGM optimality
holds for \(m\ge3\), that all HSP algorithms face the stack bound, or
that bulk spectral access has been implemented.
These are group-state instances, not constructed pairs of rigid graphs
of those sizes.

AI-assisted algebra, source checking, and code development were used for
this checkpoint. The analytic conclusions have internal independent
checks, not external human peer review. Exact numerical run details are
recorded with the generated results.

## 8. A constructive decision circuit without a spectral-gap promise

The direct construction can be turned into a bounded-error decision
algorithm, although not an efficient one in \(m\). This section closes
the gap between a restricted lower bound and an achievable upper bound
for the actual input family. It does **not** claim a new general search
algorithm or a new graph-isomorphism runtime: the factorial time scale
matches ordinary search over the \(m!\) candidate matchings.

Let \(U\) expose the candidate stack \(B\) from Section 3. Let \(P\)
check the entire clean input-ancilla space, leaving the data unrestricted,
and let \(Q\) check the successful output flags. Thus \(QUP=B\),
up to the specified input/output embeddings. The two known reflections
give a Grover iterate

\[
 -U(2P-I)U^\dagger(2Q-I).
\]

On a squared singular value \(x\) of \(B\), write
\(x=\sin^2\theta\). After \(j\) iterations, the good-flag probability
is \(\sin^2((2j+1)\theta)\). The same statement holds on mixed inputs
by linearity and the two-projector decomposition. **No reflection about
an unknown coset state is used.**

### One trial

Set \(a=1/4\), \(J=\lceil2\sqrt N\rceil\). With probability one
half use the raw circuit; otherwise choose \(j\) uniformly from
\(\{0,\ldots,J-1\}\) and use \(j\) Grover iterations. The classical
random choice costs only \(O(\log J)\) bits; it does not require executing
all choices. Random iteration counts are the standard unknown-amplitude
search technique of Boyer, Brassard, Høyer, and Tapp [9].

The average in the randomized branch is

\[
 f_J(x)=\frac12-\frac{\sin(4J\theta)}{4J\sin(2\theta)},
 \qquad f_J(0)=0,\quad f_J(1)=1.
\]

For \(x\in[a/N,1/2]\), \(J\sin(2\theta)\ge1\), so
\(f_J(x)\ge1/4\). For \(x\ge1/2\), the raw half alone contributes
at least \(1/4\). The mixed trial therefore accepts with probability at
least \(1/8\) whenever \(A\ge a\). Section 4 bounds the hidden-state
mass below this threshold by \(a\), giving

\[
 \Pr[\mathrm{accept}\mid H_s]\ge3/32.
\]

Every trial's accepting effect vanishes on \(\ker A\) and is at most
the identity. On the trivial state it therefore satisfies

\[
 \Pr[\mathrm{accept}\mid H_0]\le\operatorname{rank}A/D\le N/2^t.
\]

The raw half of the schedule handles large singular values; omitting it
would leave an unnecessary endpoint issue in the elementary bound.

### Repetition and resources

For target error \(0<\epsilon<1/2\), choose

\[
 R=\left\lceil\frac{32}{3}\log(1/\epsilon)\right\rceil,
 \qquad t=\left\lceil\log_2(RN/\epsilon)\right\rceil.
\]

Run \(R\) trials on **fresh independent** \(t\)-copy blocks. Report
nontrivial if any trial accepts. Then

\[
 \Pr[\text{false negative}]\le(1-3/32)^R\le\epsilon,
 \qquad
 \Pr[\text{false positive}]\le RN/2^t\le\epsilon.
\]

This uses at most \(R(2J-1)\) calls to \(U\) or \(U^\dagger\),
and \(Rt\) coset states. In asymptotic form:

| Resource | Bound for the decision construction |
|---|---|
| Ideal candidate-stack calls | \(O(\sqrt{m!}\log(1/\epsilon))\) |
| Coset states supplied before/during decoding | \(O((m\log m+\log(1/\epsilon))\log(1/\epsilon))\) |
| Elementary gates, including coherent arithmetic | \(\sqrt{m!}\,\mathrm{poly}(m,\log(1/\epsilon))\) |
| Live qubits with fresh blocks processed in sequence | \(\mathrm{poly}(m,\log(1/\epsilon))\) |

The ideal error equations must be budgeted separately from finite-gate
error: for final error \(\epsilon\), use \(\epsilon/2\) in the ideal
schedule and allocate the remaining \(\epsilon/2\) over all implemented
operations. Per-call error \(O(\epsilon/(R\sqrt N))\) suffices by a
hybrid bound. Its logarithm is polynomial in \(m\) and
\(\log(1/\epsilon)\), so reversible parameter computation and synthesis
remain polynomial per call. The reference does not compile these gates.

The decoder uses a candidate-label workspace but never needs to output a
matching. It has polynomial oracle-sample complexity and factorial
postprocessing time. Direct Grover search can instead query the predicate
\(f(h_s)=f(e)\) during its \(O(\sqrt N)\) search; the comparison should
not be misrepresented as a new speedup over ordinary search.

This construction works in the regular group basis. It uses the coherent
column/flag accounting developed in our QFT investigation, not the faster
Young-basis QFT itself. It establishes an attainable benchmark for the
decision-only problem, not a solution to its polynomial-time barrier.

## 9. Testing a different subspace: all missing harmonics

Moore–Russell's missing-harmonic construction [7] suggests a different
decision observable: project onto subspaces that no nontrivial candidate
can occupy. In our group, for \(m\ge2\), the missing irreducible
representations are exactly the two one-dimensional characters

\[
 \chi_1(a,b,c)=(-1)^c,\qquad
 \chi_2(a,b,c)=\operatorname{sgn}(a)\operatorname{sgn}(b)(-1)^c.
\]

Both send \(h_s\) to \(-1\). For each nonempty subset \(I\), put
\(K_{I,\chi}=g^{-1}\sum_x\overline{\chi(x)}R_I(x)\) and
\(F_I=K_{I,\chi_1}+K_{I,\chi_2}\). The two character projectors are
orthogonal, so \(F_I\) is a projector. Because every candidate is fixed
by \(R_I(h_s)\), \(F_IQ_s=0\). Their combined span therefore lies in
\(\ker A\), but equality is not guaranteed. This specializes the
known construction; it is not a new general missing-harmonic algorithm.
For completeness, an unequal-pair irrep has a positive half-dimensional
fixed space; an equal-pair sign irrep has fixed-space dimension
\(d_\lambda(d_\lambda\pm1)/2\). This vanishes only in the minus
sector with \(d_\lambda=1\), giving precisely the two characters above.

### Cheap, clean individual reflections

For either character, prepare
\(|u\rangle=g^{-1/2}\sum_x|x\rangle\) and use
\(V_I=\sum_x|x\rangle\langle x|\otimes R_I(x)\).
Let \(|\chi\rangle=g^{-1/2}\sum_x\overline{\chi(x)}|x\rangle\);
our two characters are real. Direct substitution gives

\[
 V_I^\dagger(I-2|\chi\rangle\langle\chi|\otimes I)V_I
 (|u\rangle\otimes|\psi\rangle)
 =|u\rangle\otimes(I-2K_{I,\chi})|\psi\rangle.
\]

Thus uniform permutation preparation, character phases, controlled group
multiplication, and uncomputation suffice; no full QFT is necessary.
Multiply the two commuting reflections to reflect through \(F_I\).
A controlled reflection with a Hadamard flag measures \(F_I\) cleanly.
Straightforward reversible array arithmetic gives polynomial gate and
workspace costs, including the permutation signs and all work cleanup.
The subset can itself be a coherent bit string of length \(t\).

### Exact moments and the remaining cost

Here is an independent trace audit of that access route. Write
\(d_0=N^2=g/2\), \(L=2^t-1\), and \(T=\sum_{I\ne\varnothing}F_I\).
The regular character is zero away from identity. For distinct subsets,
a register in their symmetric difference forces one summed group element
to identity, and then nonemptiness forces the other to identity. Hence

\[
 \frac{\operatorname{Tr}F_I}{D}=\frac1{d_0},\quad
 \frac{\operatorname{Tr}F_IF_J}{D}=\frac1{d_0^2},\quad
 \mu=\frac{\operatorname{Tr}T}{D}=\frac L{d_0},\quad
 \operatorname{Var}_{I/D}(T)=\mu(1-1/d_0).
\]

Rank/second-moment comparison gives
\(\operatorname{rank}T/D\ge L/(d_0+L-1)\). Chebyshev also gives
\(\Pr_{I/D}[T<\mu/2]\le4(1-1/d_0)/\mu\), while every hidden
candidate has \(T=0\). Therefore an ideal threshold measurement works
with polynomially many copies. Implementing it is the unresolved step.

Three shortcuts fail within their specified architectures:

* Selecting \(J_0\) original subset projectors captures rank at most
  \(J_0D/d_0\). Arbitrary positive reweighting cannot enlarge this
  span. A polynomial-sized selection cannot give constant null detection.
* A sequence of \(s\) binary subset tests detects the null state with
  probability at most \(s/d_0\). Along the all-failure branch the
  sequence is fixed; each first-hit Kraus operator has rank at most
  \(D/d_0\) and operator norm at most one. This covers adaptive
  continue-until-hit binary tests, not arbitrary extra data unitaries or
  measurements revealing all representation labels.
* The uniform stack \(L^{-1/2}\sum_I|I\rangle F_I\) has null
  acceptance \(1/d_0\). The Section 3 argument then requires
  \(\Omega(\sqrt{d_0})=\Omega(m!)\) odd-polynomial amplification for
  constant detection. The corresponding uniform-incidence walk has useful
  eigenphase distances of order \(1/\sqrt{d_0}\), so ordinary phase
  estimation does not remove that cost.

Global rescaling is not free: a tensor product of \(\chi_1\) Fourier
vectors lies in \(F_I\) exactly for odd \(|I|\), so
\(\|T\|\ge2^{t-1}\). The useful null bulk near \(\mu=L/d_0\)
can coexist with very large outlying eigenvalues.

### Small-instance results

The new exhaustive probe includes both missing characters, all subset
weights, and the regular Fourier multiplicities. For \(m=3,t=3\):

| Allowed subset weights | Fraction of the trivial state detected |
|---|---:|
| At most 1 | 0.08103995 |
| At most 2 | 0.15742884 |
| All 1–3 | 0.18074846 |
| Entire \(\ker A\), for comparison | 0.43829304 |

Thus even the full missing-harmonic span captures only about **41.24%**
of the available kernel in this example. In contrast, it exhausts the
kernel at \(m=2,t\le4\), where subsets of size at most two suffice.
That special small case is misleading if extrapolated to general \(m\).

Grouping by subset size is not a simultaneous-diagonalization shortcut.
For \(T_w=\sum_{|I|=w}F_I\), the four-copy block with all labels
\(((3),(2,1))\) has a numerically checked commutator entry
\([T_2,T_3]_{0,85}=-3/8\) and Frobenius norm \(\sqrt{45}/2\).
Noncommutation alone does not prove a circuit lower bound; it invalidates
only the proposed common-basis shortcut.

## 10. Current implementation target and validation

The constructive benchmark is now the decision circuit in Section 8.
To become polynomial time, a different architecture must avoid its
\(\sqrt{m!}\) access cost. For the alternate kernel test, the target
is an implicit grouped constraint or a coherent factorization of the
useful part of \(T\), not a short list of the original subsets. Both
must account for parameter computation and ancillary cleanup.

Simply measuring the copy-permutation/Schur label is not a substitute:
the known weak-Schur rank test needs \(\Theta((m!)^2)\) copies here [10].
This does not rule out retaining and processing the internal group-aware
spaces coherently. Likewise, the noncommutation witnesses above do not
rule out a more sophisticated recoupling circuit.

`experiments/decision_amplification.py` and its tests verify the scalar
schedule, resource/error formulas, mixed-state probabilities, and an
explicit two-reflection unitary on arbitrary data with clean ancillas.
`experiments/decision_probe.py` and its tests verify the alternate
projectors, trace identities, complete-sector ranks, regular-representation
crosschecks, and a clean character-reflection dilation. These are dense
or scalar reference calculations, not scalable compiled circuits.
The accompanying `data/decision_audit.json` records versions, source
hashes, reproducible commands, numerical tolerances, and results.
Ten missing-harmonic cases (both characters at \(m=2,3\),
\(t=1,\ldots,4\), plus the single-character \(m=3,t=3,4\) cases)
were run twice with exactly matching outputs. The largest trace-moment
residual was \(1.2\times10^{-16}\), and the largest tested support
annihilation residual was \(1.2\times10^{-14}\). All 61 new tests pass.
The final full repository run passed **1,487 tests** in 71.18 seconds;
the saved result artifact's six source hashes match the committed sources.

The paper remains unchanged. These are internally checked, AI-assisted
research deductions and small-instance tests, not externally reviewed
proofs or a publication-priority claim.

## 11. Explicit anchor reduction and a structured erasure target

This checkpoint separates an efficiently implementable change of coordinates
from the unresolved measurement. It also makes the matrix to be compiled
explicit, so future proposals can be tested against its entries and norms.
The general principle of measuring multiplicity spaces after a symmetry
reduction has precedents, including the Heisenberg-group algorithm [11].
No novelty claim for that general principle is intended.

### 11.1 One anchor QFT replaces a general tensor-product decomposition

Let \(k_s=(s,e,0)\), \(U_s=R(k_s)^{\otimes t}\), and
\(h_e=(e,e,1)\). Then

\[
 h_s=k_sh_ek_s^{-1},\quad Q_s=U_sQ_eU_s^\dagger,\quad
 A=N\,\mathbb E_{s\in S_m}U_sQ_eU_s^\dagger.
\]

In register \((a_i,b_i,c_i)\), call \(a_i\) active and \(b_i\)
passive when \(c_i=0\), and exchange those roles when \(c_i=1\).
Write the active and passive permutations as \(x_i,y_i\). Then
\(U_s\) changes every \(x_i\) to \(x_i s^{-1}\), leaving
\(y_i,c_i\) fixed. Define

\[
 z=x_1,\qquad r_i=x_i x_1^{-1}\ (i\ge2).
\]

Only the anchor \(z\) changes under \(U_s\); all relative permutations
\(r_i\) stay fixed. The map is reversible: \(x_1=z\),
\(x_i=r_i z\), followed by the bit-controlled exchange back to \(a,b\).
Apply an ordinary \(S_m\) QFT to \(z\). The resulting transform \(W\)
satisfies

\[
 WU_sW^\dagger=\bigoplus_{\lambda\vdash m}
      \rho_\lambda(s)\otimes I_{M_\lambda},\qquad
 M_\lambda=Dd_\lambda/N.
\]

With convention \(F|z\rangle=\sum_{\lambda\vdash m}\sqrt{d_\lambda/N}
\sum_{ij}\rho_\lambda(z)_{ij}|\lambda,i,j\rangle\), the active
irrep index is \(j\). The untouched index \(i\), relative permutations,
passive permutations, and bits form a concrete multiplicity encoding.
There is no need to assume a canonical Clebsch--Gordan transform of
arbitrary fixed input irreps for this full-regular-representation step.

Straightforward reversible array arithmetic gives the conservative cost
\(O(tm^2\log m)+C_{\mathrm{QFT}}(m,\eta)\), with polynomial workspace;
the coordinate maps are exact, and the QFT carries approximation error
\(\eta\). This is not an optimized bound. Our QFT theorem supplies the
second term, including its coherent arithmetic. Nothing in this polynomial
preprocessing cost accounts for the as-yet unknown final measurement.

### 11.2 The remaining operator and exact per-label identities

Let \(\Pi_\lambda\) select the anchor Fourier label, and define

\[
 X_\lambda=\operatorname{Tr}_{V_\lambda}
      (\Pi_\lambda WQ_eW^\dagger\Pi_\lambda),\qquad
 H_\lambda=\frac N{d_\lambda}X_\lambda.
\]

Schur averaging gives the exact reduction

\[
 WAW^\dagger=\bigoplus_\lambda I_{d_\lambda}\otimes H_\lambda,
 \qquad
 W\Pi_{\operatorname{supp}A}W^\dagger
 =\bigoplus_\lambda I_{d_\lambda}\otimes
        \Pi_{\operatorname{supp}H_\lambda}.
\]

Every label obeys

\[
 \operatorname{Tr}H_\lambda=rd_\lambda,\quad
 \operatorname{Tr}H_\lambda^2=r\beta d_\lambda,\quad
 \operatorname{rank}H_\lambda\le rd_\lambda.
\]

For a short proof, regular characters give
\(\operatorname{Tr}(Q_sU_v)=r\,1_{v=e}\) and
\(\operatorname{Tr}(Q_sQ_uU_v)=1_{v=e}\operatorname{Tr}(Q_sQ_u)\).
In the two-projector expansion, the term \(h_sh_u\) can lie in
\(\{(v,e,0)\}\) only when \(s=u\), in which case it is identity.
Tensoring and character-projecting give the first two identities. The
rank bound follows by partially tracing a rank-at-most-\(r\) compression
of \(Q_e\) over a \(d_\lambda\)-dimensional space.

Consequently the anchor label is **exactly uninformative**:

\[
 \Pr(\lambda\mid H_0)=\Pr(\lambda\mid H_s)=d_\lambda^2/N.
\]

After measuring it and discarding its active irrep index, the remaining
states are

\[
 H_0:\ I_{M_\lambda}/M_\lambda,
 \qquad H_s:\ \sigma_\lambda=H_\lambda/(rd_\lambda).
\]

The second state is independent of \(s\), even before averaging over
candidates: conjugation acts only on the discarded irrep index. This is
sufficient for the covariant decision test, but deliberately loses
matching-identification information.

The useful rank-fraction upper bound \(N/q\), conditional mean eigenvalue \(\beta\),
and raw-stack acceptance \(\beta/N\) hold in **every** anchor label.
Selecting favorable labels by their occurrence probabilities therefore
does not remove the known normalization cost. Most importantly, a label
does not specify the support of the residual matrix.

### 11.3 An explicit near-isometry, not just a partial-trace formula

Let \(J\) embed the \(r=N^{2t}\)-dimensional permutation-pair register
\(\alpha=((a_1,b_1),\ldots,(a_t,b_t))\) into the range of \(Q_e\)
by preparing all \(t\) flip bits in \(|+\rangle\). Define

\[
 S_\lambda=\sqrt{N/d_\lambda}\,
 \bigl[\langle j|_{V_\lambda}\Pi_\lambda WJ\bigr]_{j=1}^{d_\lambda}.
\]

This has domain dimension \(rd_\lambda\) and output dimension
\(M_\lambda\); reorder its concatenated columns as \((\alpha,j)\).
Put \(w=(r_2,\ldots,r_t,y_1,\ldots,y_t,c)\).
Given \(\alpha,c\), compute \(z,w\) by the preceding coordinate map.
The nonzero entries are simply

\[
 (S_\lambda)_{(i,w),(\alpha,j)}
       =q^{-1/2}\rho_\lambda(z)_{ij}.
\]

The QFT's \(\sqrt{d_\lambda/N}\) coefficient has canceled. The matrices
\(\rho_\lambda(z)\) can be applied by the efficient Young-generator
machinery; this statement does not require enumerating their entries.
The exact identities are

\[
 S_\lambda S_\lambda^\dagger=H_\lambda,\qquad
 \frac{\|S_\lambda^\dagger S_\lambda-I\|_F^2}{rd_\lambda}
       =\frac{N-1}{q}.
\]

Every column has norm one, and every row has squared norm \(N/q\).
Individual column and normalized row states can be prepared efficiently
when their source indices are retained as controls. That access does not
implement the matrix as a coherent map: the source labels must ultimately
be removed, which is precisely where the normalization issue enters.
For \(q\ge N/\delta^2\), the root-mean-square Gram defect is at most
\(\delta\). This is an average/Frobenius statement, **not** a uniform
operator-norm approximation to an isometry. Nonetheless it gives a
well-defined, nearly orthogonal family to compile.

Preparing uniform \(c\), computing \((z,w)\), and applying
\(\rho_\lambda(z)\) gives an efficient tagged circuit. What is missing
is erasing the anchor \(z\) coherently. Projecting it onto a uniform
state produces \(S_\lambda/\sqrt N\), reproducing the old cost.
Erasing a register is not equivalent to discarding it: discarding destroys
the interference between its different values.

### 11.4 Two shortcuts fail, but a subgroup-chain route remains precise

The absolute-value balanced-overlap construction used elsewhere in this
repository does not remove the cost for this matrix. Let
\(|S_\lambda|\) mean entrywise absolute value, and let

\[
 L_\lambda=\frac1{Nd_\lambda}
                 \sum_{z,i,j}|\rho_\lambda(z)_{ij}|\ge1.
\]

Uniform row and column vectors give
\(\langle u_M|\,|S_\lambda|\,|u_{rd}\rangle
=\sqrt N L_\lambda\), hence
\(\||S_\lambda|\|\ge\sqrt N\). The inequality uses only that
each unit-norm representation column has \(\ell_1\)-norm at least one.
Thus nonnegative row/column overlap schemes constrained by this
absolute-value norm still pay at least \(\sqrt{m!}\). A fixed normalized
anchor-erasure bra also needs this normalization: matching the desired
coefficient for every anchor forces all its entries to equal \(1/\mu\),
so \(\mu\ge\sqrt N\). Neither statement rules out a different,
interference-based circuit.

One concrete way to seek such a circuit is to erase the anchor in stages.
For \(H\le S_m\), retain its left-coset label \(zH\) (the orbit of
right multiplication by \(H\)) and erase only
the within-coset coordinate. The resulting matrix \(S_H\) has

\[
 \text{column norm}^2=1,\quad
 \text{row norm}^2=|H|/q,\quad
 \frac{\|S_H^\dagger S_H-I\|_F^2}{rd_\lambda}
      =\frac{|H|-1}{q}.
\]

To verify the last identity, its Gram matrix is \(1/q\) times the sum
over bit strings \(c\) and \(h\in H\) of selected-coordinate right
actions tensored with \(\rho_\lambda(h)\). Equal bit strings in the
squared trace permit inverse pairs of group elements; distinct bit
strings force both elements to identity. The first moment is one and
the second is \(1+(|H|-1)/q\).

For the chain \(S_1\subset S_2\subset\cdots\subset S_m\), every
intermediate map therefore has favorable average conditioning. But an
additive \(\sum_j\sqrt j\) amplification cost would require independently
cheap reflections onto the intermediate image spaces. Constructing each
reflection by running the previous decoder and its inverse makes the
costs multiply instead. Ordinary Young-tableau validity checks do not
already recognize these many-copy encoded images. **An explicit
intermediate-image reflection or structured anchor-erasure circuit is
the next implementation target.**

### 11.5 Where the decision information survives: a worked example

The numerical probe first measures the local wreath-product labels and
then the diagonal \(S_m\) label. The latter adds exactly zero decision
information once the former are known. Indeed, for each local irrep \(R\),

\[
 \operatorname{Tr}(R(k_s)P_e)=c_R\operatorname{Tr}R(k_s),\qquad
 c_R=\begin{cases}1/2,&R\text{ unequal-pair},\\
 (1\pm1/d_\mu)/2,&R=(\mu,\mu,\pm).
 \end{cases}
\]

Tensoring this character identity shows that every diagonal isotypic
sector inside fixed local labels has the same frame mean
\(N\prod_i c_{R_i}\). Its internal matrix can still be non-scalar.

For \(m=3,t=2\), take two copies of the four-dimensional wreath irrep
\(((3),(2,1))\). Inside its five-dimensional trivial diagonal sector,
the frame eigenvalues are

\[
 0,\quad 3/2,\quad 3/2,\quad 3/2,\quad 3.
\]

Their mean \(3/2\) equals the decision threshold \(N/q\). Observing
the label therefore gives no advantage in that sector: success is 50%.
Resolving its multiplicity-space eigenvectors gives 60% conditional
success. The zero and the eigenvalue 3 carry opposite evidence; averaging
them hides it.

For the complete \(m=3,t=3\) ensemble, the optimal label-only success
is 0.64460091, unchanged by adding the diagonal label. The full Helstrom
success is 0.71914652. These are exact-sector numerical calculations,
not a claim that the optimal multiplicity measurement has been compiled.

The new `relative_coordinates.py` verifies the reversible coordinates,
anchor transform, conditional moments, explicit factor, and subgroup
erasure identities. `covariant_probe.py` independently tests the
isotypic blocks and quantifies the information lost by retaining only
labels. Both have allocation guards and numerical-reference disclaimers.
The reproducible checkpoint is `data/covariant_audit.json`.
It records nine exhaustive local-block comparisons and five dense anchor
checks, each run twice with identical results, plus nine subgroup-erasure
checks. The full suite passes **1,529 tests**, including 42 new tests.
The report separates analytic identities from floating-point checks and
unimplemented circuit primitives; none is external peer review.
At this pre-batching checkpoint the decision runtime was
\(\sqrt{m!}\,\mathrm{poly}(m,\log(1/\epsilon))\).
Section 12 improves that construction; no polynomial-time combined test
has been established.

## 12. Constructive intermediate reflections and commuting candidate batches

We can now implement image reflections for the subgroup generated by all
disjoint adjacent swaps:

\[
 E=\langle(12),(34),\ldots\rangle\cong\mathbb F_2^b,
 \qquad b=\lfloor m/2\rfloor,\quad h=|E|=2^b.
\]

This includes the first nontrivial subgroup-chain stage, but also a much
larger intermediate subgroup. A related direct reflection improves **our
constructed coset-state decision procedure** to

\[
 \boxed{\sqrt{m!/2^{\lfloor m/2\rfloor}}\,
                   \mathrm{poly}(m,\log(1/\epsilon)).}
\]

It remains factorial-time, with leading logarithm
\(\tfrac12m\log m-O(m)\). This is not polynomial-time GI, not a new
best general GI bound, and not a solution for arbitrary nonabelian images.
The tractability of the elementary-binary wreath-product HSP is known
[12]. Below we derive the particular clean reflections and batching bound;
no literature-wide novelty claim is intended.

### 12.1 Exact smaller-group normal form

Put \(K=S_m\). For \(H\le K\), choose a canonical representative \(k(C)\) of each
left coset \(C=zH\), so \(z=k(C)u\) with \(u\in H\).
Split the input permutations as
\(a_i=k(A_i)u_i,b_i=k(B_i)v_i\). The \(2t\) cosets are spectators.
They are recoverable from the output of \(S_H\), despite the erased
within-coset anchor: given \(Z=zH,r_i,y_i,c_i\), set \(r_1=e\) and

\[
 X_i=r_iZ,\quad Y_i=y_iH,\quad k_0=k(Z),\quad
 \widetilde r_i=k(X_i)^{-1}r_i k_0,\quad
 \widetilde y_i=k(Y_i)^{-1}y_i.
\]

Undo the bit-controlled active/passive swaps to recover \((A_i,B_i)\).
Apply \(\rho_\lambda(k_0)^\dagger\) to the output representation
index: its coefficient becomes \(\rho_\lambda(\omega_1)\), where
the internal active anchor is \(\omega_1=u_1\) if \(c_1=0\),
and \(\omega_1=v_1\) if \(c_1=1\).
The inverse coordinate map is explicit:
\(r_i=k(X_i)\widetilde r_i k_0^{-1}\),
\(y_i=k(Y_i)\widetilde y_i\). Hence input/output unitaries satisfy

\[
 L_HS_HC_H^\dagger
 =I_{(K/H)^{2t}}\otimes S_{H,\operatorname{Res}_H\rho_\lambda}.
\]

For \(H=S_j\), ordinary Young restriction splits the second factor
into \(\bigoplus_{\mu\vdash j}I_{f^{\lambda/\mu}}\otimes
S_{S_j,\mu}\), including repeated restriction paths. No general
tensor-product Clebsch--Gordan transform is needed. Nevertheless an
arbitrary \(S_j\) image is the same type of problem on a smaller group,
not a classical Young-validity predicate.

For \(E\), the canonical coset representative sorts the two images
within every pair of positions \((1,2),(3,4),\ldots\). The pair
orientations give the within-\(E\) bits. All these changes of coordinates
have polynomial coherent cost.

### 12.2 Encoded binary images are uniform affine fibers

Fix a character \(\ell\in\mathbb F_2^b\). Apply Hadamards to the
relative and passive output coordinates of \(S_{E,\ell}\), obtaining
labels \(u_2,\ldots,u_t,v_1,\ldots,v_t\), and set
\(u_1=\ell+\sum_{i=2}^t u_i\). Using \(c_i\), undo the
active/passive swaps to obtain \((p_i,s_i)\). Their encoding satisfies

\[
 \sum_i(p_i+s_i)c_i=\ell+\sum_i p_i.
 \tag{binary-fiber}
\]

For fixed \((p,s)\), the image is the **one-dimensional span of the
uniform state over the solutions** of this binary linear system. Different
\((p,s)\) blocks are orthogonal. To derive this, also Fourier-transform
the input pair coordinates. Summing the erased anchor makes its total
character vanish; this is exactly (binary-fiber). All surviving coefficients
are equal, with magnitude \(\sqrt{h/q}\).

For example, \(c_1+c_3=1,c_2+c_3=0\) gives the image vector
\((|100\rangle+|011\rangle)/\sqrt2\), **not** the full span of
those two basis states. Prepare it by choosing the free bit \(c_3\)
uniformly and computing \(c_1=1+c_3,c_2=c_3\). Unprepare, reflect
about the all-zero input, and prepare again to reflect about that line.

In general Gaussian elimination gives a particular solution and a kernel
basis. Free variables bijectively parametrize the fiber, so Hadamards and
controlled binary additions prepare its uniform state without postselection
or source-label erasure. Empty fibers are treated explicitly. For coherent
coefficients, use bounded scans, retain the pivot/elimination transcript,
and uncompute it; this has polynomial gates and workspace in \(t+b\).
A fixed-matrix Clifford circuit alone does not account for that computation.
The resulting block reflection preserves the valid constraint encoding,
so the extra labels introduced by the coordinate map also uncompute.

The disjoint-swap matrices in \(\rho_\lambda|_E\) commute, with
eigenvalues \(\pm1\). One-bit phase estimation for each generator
coherently exposes \(\ell\), keeping its multiplicity encoded. The
fiber reflection is identity on that multiplicity, allowing the character
ancillas to uncompute. The existing Young-generator circuits implement
the controlled matrices. Together with §12.1, this gives a polynomial-cost
reflection onto \(\operatorname{im}S_E\) without a previous decoder.
Its algebraic form is exact; a finite gate set approximates representation
rotations with polynomial logarithmic-precision overhead.

If the \(b\times t\) binary matrix has rank \(a\), every nonempty
fiber has size \(2^{t-a}\); the corresponding nonzero eigenvalue of
\(S_E^\dagger S_E\) is \(2^{b-a}\ge1\). This special spectrum
does not hold for general \(S_j\). Coherent uniform-fiber preparation
is a known PGM technique [13]; binary linearity makes it efficient here.

### 12.3 A direct reflection tests all candidates in a binary batch

The runtime improvement has a simpler implementation, requiring no anchor
QFT or representation matrices. Define
\(A_E=\sum_{e\in E}Q_e\) and
\(P_E=\Pi_{\operatorname{supp}A_E}\).
All \(h_e=(e,e,1)\) commute, and therefore all \(Q_e\) commute.
Split each data register's permutations into pair-sorted representatives
and orientation bits: \(a=k(A)u,b=k(B)v\). Right multiplication by
\(h_e\) sends \((u,v,c)\) to \((u+e,v+e,c+1)\).
After Hadamards on these bits, membership in \(Q_e\) is exactly

\[
 (p_i+s_i)\cdot e=z_i\qquad(i=1,\ldots,t),
\]

where \(p_i,s_i,z_i\) are their Fourier labels. Thus \(P_E\) is
the **consistency predicate** for these \(t\) equations in \(b\)
unknown bits. Reversible Gaussian elimination, a phase flip, uncomputation,
and reversal of the Hadamards/coset coordinates implement its clean
reflection with polynomial cost. Only classical reversible gates and
Hadamards are needed. The consistency predicate here and uniform-fiber
projector in §12.2 live in different encodings; they are not interchangeable.

### 12.4 Batch amplification and its error guarantee

Partition \(K\) into \(L=N/h\) left cosets \(gE\). Set

\[
 P_{gE}=U_gP_EU_g^\dagger,\qquad F=\sum_{gE}P_{gE},\qquad
 B_E=L^{-1/2}\sum_{gE}|gE\rangle P_{gE}.
\]

The projector is independent of the representative: elements of \(E\)
permute its candidates. Its reflection uses the preceding circuit conjugated
by reversible group arithmetic. Prepare the uniform coset label by preparing
a uniform permutation, splitting it reversibly into representative and
orientation bits, then Hadamard-erasing the **independent uniform orientation
register**. This works for the fresh label preparation, not arbitrary
entangled data. No exponential table of representatives is needed.
Controlled reflections produce the success flag of \(B_E\), with
\(B_E^\dagger B_E=F/L\) and clean arithmetic scratch.

We have \(0\le F\le A\), equal supports, and
\(\operatorname{rank}F\le Nr\). Indeed each batch sum has integer
eigenvalues, its support projector lies below that sum, and the ranges
of the batches span precisely the ranges of all candidates. More directly,
for every candidate in a batch,

\[
 Q_s\le P_{gE}\le F.
\]

This gives a useful **state-by-state low-tail bound** without covariance,
trace-defect assumptions, or a minimum spectral gap. If
\(Z_a=1_{[0,a)}(F)\), then

\[
 Z_aQ_sZ_a\le Z_aFZ_a\le aZ_a,
 \qquad\|Z_aQ_s\|^2\le a.
\]

Consequently \(\operatorname{Tr}(Z_a\rho)\le a\) for *every*
density matrix supported on \(Q_s\), including the actual mixed
coset state \(\rho_s\). There is no weight on \(\ker F\).

Choose \(a=1/4\), \(J=\lceil2\sqrt L\rceil\), and use §8's
half-raw, half-uniform-random-Grover trial on \(B_E\). At least
\(3/4\) of each hidden state's weight is on \(F\ge1/4\), where
the schedule succeeds with probability at least \(1/8\). Thus a
trial accepts with probability at least \(3/32\). With

\[
 R=\lceil(32/3)\ln(1/\epsilon)\rceil,\qquad
 q=2^t\ge RN/\epsilon,
\]

run \(R\) trials on fresh blocks and accept if any succeeds. The
false-negative bound is \((29/32)^R\le\epsilon\). The null state
has acceptance at most \(\operatorname{rank}F/D\le N/q\) per
trial because the response vanishes on the kernel, giving false positives
at most \(RN/q\le\epsilon\).

The total is at most \(R(2J-1)\) batch-stack unitary calls:

\[
 O\!\left(\sqrt{N/h}\log(1/\epsilon)\right),\qquad
 t=O(m\log m+\log(1/\epsilon)),\quad Rt\text{ coset states}.
\]

Each call includes polynomial-cost coherent elimination, coset preparation,
group arithmetic, and cleanup. Workspace is polynomial. Give approximate
uniform preparation error \(O(\epsilon/(RJ))\) per call so its total
error is \(O(\epsilon)\); the required logarithmic precision remains
polynomial. To retain a specified final error \(\epsilon\), allocate
constant fractions of that budget to ideal statistics and synthesis.
This is an analytic circuit bound, not a compiled fault-tolerant estimate.
The factor \(\sqrt h=2^{\lfloor m/2\rfloor/2}\) improves the leading
amplification scale; polynomial prefactors differ from a single-candidate
test. The old polynomial-access lower bound does not apply to this new
batch primitive, which is not asserted to be a scalar polynomial of \(A/N\).

As an additional check, the batch frame is close to the original frame
in normalized trace:

\[
 \frac{\operatorname{Tr}(A-F)}{Nr}\le\frac{h-1}{2q}.
\]

For the integer eigenvalues \(k\) of \(A_E\),
\(k-1\le k(k-1)/2\) when \(k\ge1\). Therefore
\(\operatorname{Tr}(A_E-P_E)\le
\operatorname{Tr}(A_E^2-A_E)/2=hr(h-1)/(2q)\);
sum over the \(L\) cosets. This estimate is not needed for the
stronger state-by-state decision proof above.

### 12.5 Scope, obstruction, and next target

The batch size is maximal **among pairwise-commuting candidate clusters**.
Conjugate one candidate to \(h_e\); commutation with it forces every
other parameter \(s\) to be an involution. Mutual commutation forces
the parameters to commute, so they generate an elementary abelian
2-subgroup. If its rank is \(d\), its faithful permutation action has
nontrivial orbits of sizes \(2^{d_i}\), and its orbit-quotient actions
jointly separate its elements. Hence
\(d\le\sum_i d_i\le\sum_i2^{d_i}/2\le m/2\).
Disjoint swaps attain this bound. It is not an optimality claim for
noncommuting batches or arbitrary quantum algorithms.

An easy erasure-flag reflection is still not a general image reflection.
Write a chain stage as \(S_j=D_jS_{j-1}\),
\(D_jD_j^\dagger=jI\), and let \(Z_j=D_j^\dagger D_j/j\).
For \(m=2,t=1\) and the trivial representation, \(S_1\) is an
exact isometry, yet \(I-2Z_2\) sends
\(S_1(|e,e\rangle-|\tau,\tau\rangle)/\sqrt2\) entirely outside
\(\operatorname{im}S_1\). Favorable Gram moments cannot justify
substituting that flag reflection. The binary construction succeeds by
explicitly recognizing the image instead.

The next target is a larger **noncommuting but tractable** batch, or a
direct full-image reflection that avoids grouping. An efficient subgroup
identification algorithm alone does not supply the required clean coherent
reflection on arbitrary inputs. General \(S_j\) images remain open.

The guarded dense probes `image_reflection_probe.py` and
`binary_fiber_reflection.py` independently check the coordinate changes,
binary image projectors, batch projectors, and actual mixed-state statistics.
`data/image_reflection_audit.json` records reproducible cases and source
fingerprints. All 38 cases (22 binary images, six batches, and ten subgroup
image audits) were run twice with identical results. The full suite passes
**1,607 tests**, including 78 new checks. Floating-point ranks use explicit
tolerances; the probes are
not polynomial quantum implementations. These are AI-assisted derivations
and internal checks, not external peer review or a novelty certificate.
The QFT manuscript is unchanged.

## 13. Removing factorial growth: a sharper decoder target

The target here is an algorithm on the **supplied mixed coset states**,
including all classical computation performed coherently. The current
\(\exp(\tfrac12m\log m-O(m))\) bound has not been replaced by
\(\exp(O(m))\), let alone polynomial time. For explicit graph inputs,
non-factorial algorithms are already known: Babai's bound is
\(\exp((\log m)^{O(1)})\) [16]. That is not an implementation of
the measurement studied here. Arbitrary hiding-function labels and coset
states do not provide the adjacency data his algorithm uses.

This checkpoint specializes a known access reduction and establishes a conditional algorithm
that make the missing step smaller and more precise. It also checks three
tempting ways to supply that step. None currently gives the desired bound.

### 13.1 Subgroup restriction is deterministic, not a rare projection

This is a specialization of the subgroup-state restriction in Imran and
Ivanyos [17, §2.4], not a new general restriction theorem. Their conversion
discards the coset coordinate and replaces the hidden subgroup by its
intersection with the retained subgroup. Here that intersection is either
the same order-two subgroup or the identity.

Let \(H\le K=S_m\) have efficient left-coset coordinates. In every
register split
\(a=k(A)u,b=k(B)v\), with \(u,v\in H\), and trace out only the
coset labels \(A,B\), keeping \(u,v,c\). Call this channel
\(\mathcal R_H\). Then exactly

\[
 \mathcal R_H(\rho_s^K)=
 \begin{cases}
   \rho_s^H,&s\in H,\\
   I/|H\wr\mathbb Z_2|,&s\notin H.
 \end{cases}
 \tag{subgroup-restriction}
\]

Indeed, the identity part becomes the correctly normalized smaller identity.
If \(s\in H\), right multiplication by \(h_s\) preserves both
coset labels and acts as the same hidden involution on the internal
coordinates. If \(s\notin H\), it changes the coset labels, so the
partial trace kills every off-diagonal hidden-involution term. This proof
works for the right-regular convention in §1, including both flip values.
The null state always maps to the smaller null state.

For \(q_g=(g,e,0)\), define the known basis permutation
\(U_g|x\rangle=|q_gxq_g^{-1}\rangle\). Then
\(U_g^\dagger\rho_s^K U_g=\rho_{g^{-1}s}^K\), since
\(q_g^{-1}h_s q_g=h_{g^{-1}s}\). Applying this conjugation
before \(\mathcal R_H\) therefore tests membership in \(gH\).
On \(t\) independent supplied states the
channel tensors: no postselection, extra oracle calls, or exponentially
unlikely sample preparation is needed. During coherent amplification,
**retain** the spectator labels as environment registers instead of
physically discarding them; reverse the coordinate circuit on uncomputation.
Its reduced acceptance effect is the same channel-based test.

For a balanced Young subgroup
\(H=S_a\times S_b\), \(a=\lfloor m/2\rfloor,b=m-a\),
sort the images within the first \(a\) and last \(b\) positions.
The coset label is the \(a\)-element image set, and

\[
 L=[S_m:H]=\binom ma\le2^m.
\]

Uniform coset labels can be prepared coherently in polynomial time, by
splitting a uniform permutation into its coset and independent uniform
internal permutations, then unpreparing the latter. Thus **a sufficiently
efficient decoder on the shared-flip product group** would remove the
factorial outer search. Restriction itself is not the bottleneck.

### 13.2 Approximate decision circuits suffice: a conditional lifting theorem

Exact support projectors are stronger than necessary. Suppose an \(H\)
coset-state decoder uses \(T\) supplied states and has a uniform coherent
unitary implementation with cost \(C\), retaining all measurement records,
random choices, and discarded work. Its acceptance effect after restriction
to coset \(gH\) is some \(0\le E_g\le I\), not necessarily a
projector. Assume

\[
 \operatorname{Tr}(\rho_{s,T}E_{g_*})\ge1-\delta
 \quad(s\in g_*H),\qquad
 \operatorname{Tr}(\rho_{0,T}E_g)\le\eta\quad\text{for every }g.
\]

Prepare a uniform batch label and run these circuits controlled on it.
The success block has squared singular-value operator
\(M=L^{-1}\sum_gE_g\).
Let \(Z=1_{[0,a/L)}(M)\). Because \(E_{g_*}\le LM\),
\(\|Z\sqrt{E_{g_*}}\|\le\sqrt a\). On a purification
\(|\psi\rangle\) of the actual input,

\[
 \|Z|\psi\rangle\|
 \le\|Z\sqrt{E_{g_*}}|\psi\rangle\|
    +\|(I-\sqrt{E_{g_*}})|\psi\rangle\|
 \le\sqrt a+\sqrt\delta.
\]

The last step uses \((I-\sqrt E)^2\le I-E\), so

\[
 \Pr_{\rho_{s,T}}[M<a/L]\le(\sqrt a+\sqrt\delta)^2.
 \tag{approximate-bulk}
\]

This is a state-specific completeness argument; it does not assert an
operator inequality \(\rho\le E\) or a uniform spectral gap.
Take \(a=\delta=1/16\) and \(J=\lceil4\sqrt L\rceil\).
The randomized amplification schedule has response at least \(1/8\)
on \(M\ge1/(16L)\), hence true-input acceptance at least \(3/32\).
For the null state, the exact scalar inequality

\[
 \sin^2((2j+1)\theta)\le(2j+1)^2\sin^2\theta
\]

instead gives acceptance at most
\((2J-1)^2\eta\le81L\eta\). Set

\[
 R=\lceil(32/3)\ln(1/\epsilon)\rceil,\qquad
 \eta=\frac{\epsilon}{81RL}.
\]

Repeating on \(R\) fresh blocks bounds both errors by \(\epsilon\).
The costs are \(RT(\eta)\) supplied coset states and
\(O(R\sqrt L\,C(\eta))\) coherent gates, plus the coordinate and
label-preparation overhead. The Grover iterations reuse the same block
coherently; they do not consume fresh samples on each invocation.
No reflection about an unknown input state is used.

The coherent use of an approximate decoder needs no additional
diamond-norm promise. For each fixed \(g\), let \(V_g\) be its
**actual** unitary dilation and \(Q\) its final acceptance projector.
Then \(E_g=\langle0|V_g^\dagger QV_g|0\rangle\). The batch
label is retained in an orthogonal register, so the controlled stack has
Gram operator exactly \(L^{-1}\sum_g E_g\), with no cross-label
terms. The inequalities above analyze this actual operator throughout
amplification. They never replace a converter by an ideal channel on
intermediate, potentially unpromised states. Retained environments make
\(V_g^\dagger\) available even though its reduced channel is irreversible.

A constant-error state-only decoder can reach the required soundness by
majority vote on \(O(\log(LR/\epsilon))\) fresh training blocks.
Purifying those votes makes this a valid controlled unitary, but can retain
a transcript as large as the full computation. **Polynomial workspace does
not follow merely from a small register count in the measured algorithm.**
Synthesis errors must also be budgeted across all invocations as in §12.

For balanced \(H\), this theorem would give \(\exp(O(m))\) gates
if both its supplied-state count and uniform coherent decoder cost, at
the required accuracy, were \(\exp(O(m))\). This also bounds the
polynomial-per-sample coordinate overhead. The proof supplies the lifting,
not that decoder.
In particular, it does not justify substituting two independent smaller
decoders for a product-group decoder.

### 13.3 Why copying the shared flip and combining child projectors fails

Let \(H=A\times B\), with \(N_A=|A|,N_B=|B|\), and use
\(t\) copies, \(q=2^t\). The \(H\)-wreath register has one flip
bit per copy, shared by both factors. Let \(V\) copy that computational
flip into two registers, producing the equality-code subspace of
\((A\wr\mathbb Z_2)^t\otimes(B\wr\mathbb Z_2)^t\).
This is an isometry, not a procedure for producing independent child coset
states. In fact

\[
 V^\dagger(Q_s^A\otimes Q_u^B)V=q^{-1}Q_{(s,u)}^{A\times B}.
\]

Write \(A_A=\sum_sQ_s^A,A_B=\sum_uQ_u^B\), and let \(P_A,P_B\)
be their support projectors. The compressed operator

\[
 C=V^\dagger(P_A\otimes P_B)V
\]

has the desired product-batch support: the kernels of
\(V^\dagger(A_A\otimes A_B)V\) and \(C\) agree. But \(C\)
is usually **not** that support projector. Under the embedded actual
coset state, both entire local marginals are maximally mixed. Tracing the
other copy of each flip destroys its off-diagonal coherence. Therefore

\[
 \operatorname{Tr}(\rho_{(s,u),t}C)
 \le\min\left\{\frac{\operatorname{rank}P_A}{D_A},
                 \frac{\operatorname{rank}P_B}{D_B}\right\}
 \le\frac{\min(N_A,N_B)}q.
 \tag{product-compression}
\]

The last bound uses \(\operatorname{rank}P_A\le N_A D_A/q\),
and similarly for \(B\). It concerns complete regular representations,
not arbitrary individual Fourier blocks with their own conditional weights.

Combining this with the bounded-odd-polynomial amplification inequality
from §3 shows that degree \(d\) succeeds with probability at most
\((\pi^2/4)d^2\min(N_A,N_B)/q\). Thus constant success requires
\(d=\Omega(\sqrt{q/\min(N_A,N_B)})\). Even at
\(q\ge N_A N_B\), balanced symmetric-group factors leave a cost
\(\Omega(\sqrt{\max(a!,b!)})\): factorial scale persists, **even
granting free child reflections**. This is an obstruction to this specific
compression/amplification construction, not all recursive decoders.

An independent full-space check for \(A=B=S_2\) gives the exact
raw acceptance
\(q^{-1}+q^{-2}-q^{-3}\). At \(t=3\) this is \(71/512\),
although §12 directly solves the same binary joint subgroup efficiently.
So the obstruction is an access choice, not intrinsic difficulty of that
group. In a noncommuting \(S_3\times S_2\) two-copy block, the
compressed operator is \(\tfrac12\) times its support projector.

One appealing but incorrect stronger argument would assume
\(P_A\le A_A\), as in the commuting case. Noncommuting frames can
have positive eigenvalues below one. A tested \(S_3\), two-copy block
has eigenvalue \(3/4\); in a product block,
\(\lambda_{\min}(A_{A\times B}/q-C)=-1/8\). We explicitly reject
that unjustified domination. The maximally-mixed-marginal argument above
does not require it.

### 13.4 Why two other enlargements do not yet remove the factorial

**Larger solvable batches.** Dixon's Theorem 3 gives
\(|H|\le24^{(m-1)/3}\) for every solvable subgroup of \(S_m\)
[14]. Hence the outer square-root search factor for such batches is still
at least \(\sqrt{m!}/24^{(m-1)/6}
=\exp(\tfrac12m\log m-O(m))\), even if their tests were free.
This rules out eliminating the factorial merely by replacing disjoint
swaps with larger abelian or solvable subgroups in this architecture.

**Growing-block sieves.** Under a missing-harmonic promise on the hidden
involution, known algorithms for order-two HSP on \(K^b\) are
subexponential in \(b\) for *fixed* base group \(K\) [15].
Their decision procedures process coset states; the sample-access restriction
is not the issue here. The promise holds for \(K=S_k\wr\mathbb Z_2\)
with conjugates of the swap involution and the one-dimensional flip character.
It is tempting to choose \(H=(S_k)^b\),
\(bk=m\), and enlarge \(k\) until the outer index becomes small.
Its shared-flip wreath group embeds in \((S_k\wr\mathbb Z_2)^b\).
Adding a uniformly mixed left-coset label and multiplying it into the group
register turns a subgroup coset state into the corresponding full-product
coset state; the extra coset labels are only \(b-1\) flip bits. This
supplies the decision sieve's input without assuming new oracle access.
The suppressed base-group constants must be restored first.

In the accessible preprint's null-state analysis, pairing
\(\rho\) with \(\rho^*\otimes\chi\) produces a specified
linear constituent with probability exactly \(1/d_\rho^2\).
Write \(D_J=\max_{\rho\in\widehat J}d_\rho\) for any finite group
\(J\). For \(K=S_k\wr\mathbb Z_2\), \(k\ge2\), there are four linear
characters, and

\[
 D_K\ge D_{S_k}^2\ge k!/p(k),
\]

where \(p(k)\) is the number of partitions of \(k\). Thus the
worst matched irrep's probability of *any* linear constituent is at most
\(4/D_K^2\), not a base-independent constant. The first inequality
uses equal-pair wreath irreps; the second follows from
\(\sum_{\lambda\vdash k}d_\lambda^2=k!\).
The preprint's progress constants depend on this small probability.
Its fixed-base runtime cannot simply be rewritten as
\(|K|^{O(\sqrt b)}\) and applied to growing \(k\).
The later published abstract improves the fixed-base exponent, but its
full proof was not accessible for a uniform-constant audit. We claim no
lower bound against all sieves from this observation, and no improved
runtime from the unverified growing-base extrapolation.

### 13.5 Precise next deliverable and verification status

The remaining target is a **uniform state-only decoder for the shared-flip
group \((S_a\times S_b)\wr\mathbb Z_2\)** with controlled gate,
sample, workspace and accuracy bounds. It may be approximate and may
retain garbage that uncomputes; it need not implement a perfect support
reflection. An additive combination of smaller decoders would be useful,
but must preserve the cross-factor coherence that the naive split loses.

The new product-batch probe checks full regular-representation statistics
by exhausting Fourier sectors, explicit shared-flip compressions, and
subgroup-restriction channels. The approximate-lifting probe checks general
noncommuting effects and their actual unitary dilations. These numerical
checks are not a construction of the missing decoder. The reproducibility
record is `data/nonfactorial_audit.json`. Its 22 numerical cases were
run twice with identical results; the full suite passes **1,656 tests**,
including 49 new checks. The previous image-reflection audit was also
regenerated to preserve exact large integer counts: its earlier serialization
rounded some \(m=50\) resource values. The formulas and bounds are unchanged,
and a regression test now checks the saved integers. This checkpoint is AI-assisted
research with internal independent checks, not external peer review.
The main QFT manuscript and its asymptotic claim are unchanged.

## 14. Joint decoding by quotient conversion: an optimal binary step

*Checkpoint note: §15 subsequently improves the unconditional runtime and
constructs an approximate nonabelian converter. The binary theorem and exact
obstructions below remain valid.*

The balanced target remains open: we have **not** constructed an
\(\exp(O(m))\) decoder for
\((S_a\times S_b)\wr\mathbb Z_2\). This pass does establish a
lossless way to combine correlated states when the factor being removed is
elementary binary. Unlike the projector compression in §13.3, it succeeds
deterministically, and its supplied-state count is optimal. The proof also
identifies a specific extension which would suffice for the desired runtime.

### 14.1 The right interface: remove a factor, but keep its coherence

Put \(G_{A,B}=(A\times B)\wr\mathbb Z_2\) and
\(G_A=A\wr\mathbb Z_2\). We seek a channel, independent of the
unknown \(s\in A,u\in B\), with the behavior

\[
 \rho_{(s,u)}^{\otimes T}\longmapsto\rho_s^A,
 \qquad \tau_{A,B}^{\otimes T}\longmapsto\tau_A,
 \quad \tau_J=I/|G_J|.
 \tag{quotient-interface}
\]

Both requirements matter: a procedure that always prepares some hidden
state would not solve the decision problem. The channel must use supplied
mixed states, not an oracle preparing their unknown purifications. Its
measurement records and discarded registers may be kept as environment
when implementing a coherent dilation.

Group-theoretically, this quotients the normal kernel \(B\times B\).
Ordinary partial trace is not this operation: it generally destroys the
shared-flip coherence. Known subgroup-state conversions distinguish
restriction from quotienting; Imran and Ivanyos give a constructive
zero-sum conversion for a *central elementary-abelian* kernel [17, Lemma 2].
Our kernel need not be central, and for \(B=S_b\) it is nonabelian.
Their theorem cannot simply be applied to it.

### 14.2 Exact binary-factor conversion in \(d+1\) copies

**Proposition (explicit binary quotient specialization).** For any finite group \(A\) with
efficient reversible multiplication and inversion, and
\(E=\mathbb F_2^d\), there is an exact channel satisfying
\((\mathrm{quotient\text{-}interface})\) with \(B=E\) and
\(T=d+1\). Its arithmetic and workspace are polynomial in
\(d\) and the register size of \(A\), including reversible
classical processing. It uses no nonabelian QFT.

Although the full kernel \(E\times E\) is not generally central,
its diagonal subgroup \(\{(u,u):u\in E\}\) **is central**.
Quotienting that subgroup gives \(G_A\times E\); the surviving
\(E\) coordinate is an irrelevant uniform spectator. Thus this
construction is an explicit specialization of the central conversion in
[17], followed by discarding that spectator, not a solution of the general
noncentral quotient problem. The diagonal subgroup of \(S_b\times S_b\)
is not central for \(b\ge3\).

Here is the construction, starting with the elementary operations.

1. **Read a phase label without reading the hidden parameter.** In ordinary
   wreath coordinates, write the two \(E\) registers as \(v,w\).
   Because \(u^{-1}=u\), the hidden involution translates both by
   \(u\), regardless of the flip. Change coordinates to
   \((v,v+w)\), apply Hadamards to \(v\), and measure its Fourier
   label \(\ell\in\mathbb F_2^d\). This label is uniform under
   both hypotheses. After ignoring the other \(E\) register, the
   remaining state on \(G_A\) is
   \[
     \rho_{h_s}^{\varepsilon}
       =\frac{I+\varepsilon R(h_s)}{|G_A|},
     \qquad \varepsilon=(-1)^{\ell\cdot u}.
   \]
   We know \(\ell\), not \(\varepsilon\). Under the null
   hypothesis the child is exactly \(\tau_A\), for every label.
   There is no rejected Fourier outcome.

2. **Find labels whose unknown signs cancel.** From \(d+1\) copies,
   form the \(d\)-by-\((d+1)\) binary matrix with columns
   \(\ell_i\). Gaussian elimination finds a nonempty set \(J\)
   with \(\sum_{i\in J}\ell_i=0\). Consequently
   \(\prod_{i\in J}\varepsilon_i=1\), for every unknown \(u\).

3. **Multiply signs by fusing states.** For a common nonidentity involution
   \(h\), apply the reversible coordinate change
   \[
     |x,y\rangle\longmapsto|x,yx^{-1}\rangle
   \]
   to two signed states and ignore the relative coordinate. Exactly,
   \[
     \rho_h^{\varepsilon_1}\otimes\rho_h^{\varepsilon_2}
       \longmapsto\rho_h^{\varepsilon_1\varepsilon_2}.
     \tag{signed-fusion}
   \]
   To verify this, expand each input in the terms \(I,R(h)\).
   Tracing the relative coordinate kills terms where only one original
   register is multiplied by \(h\). The identity term survives, and
   simultaneous multiplication becomes \(R(h)\) on the retained
   register. This also proves that a null input in either slot yields a
   null output. Fuse the states indexed by \(J\), leaving one unsigned
   \(\rho_s^A\).

Conditioned on all Fourier labels, the child states are a tensor product
of the indicated signed states. Thus choosing \(J\) from those labels
does not invalidate the fusion argument. Under the null, every conditional
child state is null, so the same nonempty fusion gives null. Disjoint input
blocks produce independent output copies.

**Worked example.** If \(d=2\) and the three labels are
\((1,0),(0,1),(1,1)\), choose all three. For hidden
\(u=(1,0)\), the signs are \(-,+,-\); for
\(u=(1,1)\), they are \(-,-,+\). Their product is \(+\)
in both cases, and in fact for all four possible \(u\). If a label is
zero, that one copy already has positive sign. If two labels coincide,
their pair suffices. Three copies guarantee a choice in every case.

For coherent use, replace reading the labels by storing them, compute
\(J\) reversibly, and condition the fusion circuit on it. Keep all
relative coordinates, unused inputs, and elimination records. They are not
automatically clean ancillas; the complete circuit and its inverse provide
the dilation needed by §13.2. There are at most \(d\) group fusions,
\(O(d^2)\) binary Fourier/coordinate operations, and polynomial
reversible elimination overhead. No factorial-size matrix is compiled.

### 14.3 A sample lower bound, and tightness of the binary construction

**Proposition (quotient sample bound).** Suppose a state-only channel on
\(T\) inputs approximates both outputs in
\((\mathrm{quotient\text{-}interface})\) within trace distance
\(\delta<1/4\), uniformly for all hidden parameters. Then

\[
  2^T\ \ge\ 1+|B|(1-4\delta)^2.
  \tag{quotient-samples}
\]

This is an information bound on this *conversion task*, not a time lower
bound for HSP. Fix \(s\), average the same unknown \(u\) over
all copies, and write
\(\sigma_{s,T}=|B|^{-1}\sum_u\rho_{(s,u)}^{\otimes T}\).
If \(D=|G_{A,B}|^T\), the regular-state overlaps give

\[
 D\operatorname{Tr}\sigma_{s,T}^2-1
   =\frac{2^T-1}{|B|},\qquad
 \tfrac12\|\sigma_{s,T}-I/D\|_1
   \le\tfrac12\sqrt{\frac{2^T-1}{|B|}}.
\]

The second inequality is Cauchy--Schwarz. The desired child hidden state
and child null state have trace distance exactly \(1/2\).
Convexity, the two approximation errors, and contractivity of trace distance
therefore require input distance at least \(1/2-2\delta\).
Squaring proves the claim. Crucially, this averages *after* tensoring;
averaging the parameter independently in each copy describes a different input.

For exact conversion of \(E=\mathbb F_2^d\), the bound is
\(T\ge\lceil\log_2(2^d+1)\rceil=d+1\). Thus §14.2 is
**copy-optimal among all exact channels with the stated null-preservation
requirement**, not just among linear-algebra constructions. We make no
claim of a new general zero-sum method; the specific construction and
optimality argument here are supplied explicitly for audit.

### 14.4 Why retaining all ordinary child syndromes still costs factorial time

Another attempted joint construction measures child syndromes and retains
their XOR. It is normalized and implementable, but has an exact cancellation
of the hoped-for gain. Let \(q=2^t\), let \(Z^x\) apply the phase
mask \(x\) to the \(t\) flips, and let
\(F_X=\sum_sQ_s^X\), \(N_X=|X|\). The canonical syndrome POVM is

\[
 E_X(x)=Z^xF_XZ^x/N_X,\qquad \sum_xE_X(x)=I.
\]

It can be implemented by choosing a uniform candidate and measuring its
\(t\) commuting signs. For the flip-copying isometry \(V\) of
§13.3, retaining the XOR \(y\) of both child outcomes gives exactly

\[
 \sum_xV^\dagger\bigl(E_A(x)\otimes E_B(x+y)\bigr)V
       =\frac{Z^yF_{A\times B}Z^y}{N_AN_B}.
 \tag{syndrome-composition}
\]

Indeed, compression of each signed candidate pair contributes
\(Q_{(s,u)}^{x+(x+y)}/q=Q_{(s,u)}^y/q\); the \(q\) choices
of \(x\) remove that factor but not \(N_AN_B\). We have
reconstructed the original global normalized measurement, not improved it.

For a full regular hidden input, with \(N=N_AN_B\), its entire
syndrome distribution is

\[
 p(y)=\frac1N\mathbf1_{y=0}+\frac{1-1/N}{q};
 \qquad p_0(y)=\frac1q\quad\text{under the null}.
\]

Conditioned on a nonzero result the distributions coincide, so only the bit
\(y=0\) carries decision information. Their total-variation distance
is \((q-1)/(Nq)\). For \(N,q\ge2\), the squared Hellinger
distance is \(\Theta(1/(N+N^2/q))\); product affinities give
\(\Theta(N+N^2/q)\) independent measurement outputs for constant
error. In particular \(q\ge N\) still needs \(\Theta(N)\)
outputs. Coherent amplification of the zero outcome is the original
normalized-frame access of §3, not a new faster primitive. These statements
concern this instrument with only its syndrome retained, not arbitrary joint
processing of its quantum remainder or candidate records.

Replacing frames by their supports does not make these outcomes ordinary
classical membership lists. In a specified three-copy \(S_3\) Fourier
block, a dense calculation gives commutator norm
\(\|[P_0,P_{001}]\|\approx0.31426968\), clearly nonzero.
Their sum over masks is nonscalar, with numerical eigenvalues matching
\(8/3,32/9,4,16/3,8\). Normalizing them as
\(S^{-1/2}P_xS^{-1/2}\), \(S=\sum_xP_x\), introduces a further
coherent operator to implement. This witness does not rule out that approach;
it rules out assuming a common nondemolition membership basis for free.

### 14.5 The recurrence that would actually give \(\exp(O(m))\)

Here is a sufficient, quantitatively checkable next theorem. Suppose for
every balanced split \(a=\lceil m/2\rceil,b=m-a\), a uniform
converter satisfying \((\mathrm{quotient\text{-}interface})\) for
\(A=S_a,B=S_b\) uses \(\exp(O(m))\) gates and supplied states.
Suppose it has a coherent dilation, with all retained workspace counted.
Then subgroup restriction, this converter, and the child decoder imply
an \(\exp(O(m))\) supplied-state decision algorithm for \(S_m\).

To see the resource accounting, let \(F(m),T(m)\) be the gates and
supplied states for constant decision error. The balanced index is
\(L=\binom ma\le2^m\). Boost the child decoder with
\(k=O(\log L)=O(m)\) independent runs to error
\(\eta/2\), where \(\eta=\Theta(1/L)\). Produce its
\(kT(a)\) child states from disjoint converter blocks. Apply §13.2.
Amplification repeats the coherent batch circuit \(O(\sqrt L)\)
times, but does **not** consume fresh input states at each invocation.
Including polynomial coordinate costs yields

\[
 T(m)\le e^{O(m)}T(a),\qquad
 F(m)\le e^{O(m)}\bigl(F(a)+T(a)\bigr).
\]

The sizes along a recursion path sum to \(O(m)\), so both costs
are \(e^{O(m)}\), not \(e^{O(m\log m)}\). Workspace is at
most exponential from this accounting; a polynomial bound is not implied.

An approximate converter also suffices if its costs are
\(e^{O(m)}\operatorname{poly}(\log(1/\delta))\): take
\(\delta\le\eta/[2kT(a)]\). The product-output error is then at
most \(\eta/2\), and inductively \(\log(1/\delta)=O(m)\).
The lifting theorem applies to the actual fixed unitary dilation; it does
not assume diamond-norm closeness of the channel inside every Grover step.
Gate-synthesis and inverse-circuit errors still need their own coherent
budget, with \(e^{-O(m)}\) accuracy sufficient at each level.

The binary theorem supplies this interface only for \(B=\mathbb F_2^d\).
It does not supply it for \(B=S_b\). Binary batches remove only an
\(e^{O(m)}\)-sized part of the candidate family, so the best
unconditional bound established here remains
\(\sqrt{m!/2^{\lfloor m/2\rfloor}}\operatorname{poly}(m,\log(1/\epsilon))\).
The next constructive target is therefore **nonabelian quotient conversion**,
not another independent combination of child support projectors.

A simple exact quotient construction illustrates the remaining cost.
For a normal subgroup \(N\triangleleft G\), project onto
\(P_N=|N|^{-1}\sum_{n\in N}R(n)\). If the hidden subgroup is
\(H\), the normalized successful output is the subgroup state for
\(HN\), with probability \(|H\cap N|/|N|\). This follows directly
by multiplying the two subgroup averages. For
\(N=S_b\times S_b\) and our order-two flip subgroup, that probability
is \(1/(b!)^2\). Nor does a single invariant projection on a fixed
\(t\)-copy batch improve this probability:

\[
 \operatorname{Tr}\!\left[
    \left(\frac1{|N|}\sum_{n\in N}R(n)^{\otimes t}\right)
       \rho_H^{\otimes t}\right]
 =\frac1{|N|}\sum_{n\in N}\mathbf1_H(n)^t
 =\frac{|H\cap N|}{|N|},\qquad t\ge1.
\]

This is only a baseline projection calculation; its accepted multicopy
output has not been claimed to be a single quotient state. It leaves open
adaptive selection or coherent combination of many subsets. The binary
algorithm succeeds precisely because it selects a cancelling subset from
known scalar labels. Nonabelian Fourier labels carry matrix-valued actions,
and we do not have an equally efficient cancellation procedure. A fast QFT
by itself does not perform that cancellation.

### 14.6 Verification scope

The binary conversion has an algebraic channel proof, a reversible-circuit
description, and bounded numerical checks. The separate joint-decoder audit
checks signed syndrome composition, full regular-space mixture moments,
large exact sample bounds, and the noncommuting support witness. These
classical references do not compile a balanced symmetric-group decoder.
The reproducibility record is `data/joint_decoder_audit.json`.
Its 16 numerical cases were run twice with identical results, including
2,113 conditional binary-conversion branches. The full suite passes
**1,730 tests**, with 74 new checks in this checkpoint. Saved source
fingerprints and large exact integer resource counts were verified separately.
This is AI-assisted exploratory research with independent internal checks,
not external peer review or a novelty certificate. The QFT paper is unchanged.

## 15. Approximate nonabelian conversion gives a subfactorial decision bound

**Main result of this pass.** For the supplied-state decision promise on
\(S_m\wr\mathbb Z_2\), distinguishing the identity subgroup from
\(\{e,(s,s^{-1},1)\}\), we derive a uniform coherent algorithm with
constant error and

\[
 \boxed{\quad F(m)\le
   \exp\!\left(\tfrac12m\log\log m+O(m)\right).\quad}
 \tag{subfactorial-decision}
\]

It uses \(\exp(O(\log^3 m))\) supplied coset states and at most
quasipolynomial quantum workspace. Logarithms in this asymptotic formula
are natural. This improves the previously constructed
\(\exp(\tfrac12m\log m-O(m))\) bound, but is **not**
\(\exp(O(m))\), polynomial time, or an algorithm for arbitrary HSP.
For explicit graph inputs, known classical graph-isomorphism algorithms
are much faster; our input is the supplied mixed-state family, not an
adjacency description. The main QFT manuscript remains unchanged.

The change is substantive: we now have an approximate converter for a
general symmetric factor, not just a conditional converter interface.
Its cost is still factorial in the *discarded factor's degree*. Using
small, unbalanced factors in the recursion turns that local cost into the
subfactorial total bound above. A balanced split alone does not do so.

### 15.1 Keep matrix-valued phases until the final approximate measurement

Let \(A\) be any finite group with efficient reversible arithmetic and
uniform group-state preparation (as holds for the \(S_a\) used below),
\(B=S_b\), \(N=|B|\), and \(D_B=N^2\). Swap the two
\(B\) coordinates conditional on the shared flip, leaving the \(A\)
coordinates in their ordinary group basis. This active/passive change gives

\[
 \rho_{s,u}
 =\frac{I+R_A(h_s)\otimes U_u}{|A\wr\mathbb Z_2|D_B},
 \qquad U_u|x,y\rangle=|yu^{-1},xu\rangle.
 \tag{matrix-phase-input}
\]

The \(A\) factor here includes the shared flip and is already in the
ordinary group basis used for fusion.
Every \(U_u\) is a Hermitian involution. The reduced state of the
\(B\)-pair register is exactly \(I/D_B\), under both hypotheses,
because \(\operatorname{Tr}R_A(h_s)=0\). For \(t\) independent
parent states this marginal is \(I/D_B^t\). We do not assume access
to a purification of the inputs.

For each nonempty subset \(J\subseteq[t]\), define
\(\Pi_{J,+}\) and \(\Pi_{J,-}\) as the common \(+1\) and
common \(-1\) eigenspaces, respectively, of all
\(U_u^{\otimes J}\); these act as identity on unselected registers.
Let \(\Pi_J=\Pi_{J,+}+\Pi_{J,-}\).

These projectors have efficient circuits, including their complete
multiplicity spaces. Choose the first selected pair as anchor. For the
other selected pairs set \(r_i=x_i x_1^{-1}\) and
\(q_i=y_i y_1^{-1}\). Simultaneous application of \(U_u\) becomes

\[
 U_u\text{ on the anchor}\ \otimes\ W_J,
\]

where \(W_J\) swaps the two relative tuples and is independent of
\(u\). For \(b\ge2\), the anchor's common positive space has
dimension two: the uniform states on the two parity-product fibers
\(\operatorname{sgn}(x)\operatorname{sgn}(y)=\pm1\). Its common
negative space is empty. Thus test that two-dimensional anchor space and
read the known swap eigenvalue of \(W_J\). The latter is the sign
label \(z\in\{+1,-1\}\).

Here is a clean implementation of the anchor test. Define

\[
 |\omega\rangle=N^{-1/2}\sum_{x\in S_b}|x\rangle,
 \qquad
 |\chi\rangle=N^{-1/2}\sum_{x\in S_b}\operatorname{sgn}(x)|x\rangle.
\]

For \(b\ge2\), these vectors are orthogonal, and the anchor projector is
\[
 P_{\rm anchor}
 =|\omega,\omega\rangle\langle\omega,\omega|
  +|\chi,\chi\rangle\langle\chi,\chi|.
\]
For either summand, unprepare its known vector, toggle a flag precisely on
the known preparation-source basis state (including zero preparation
workspace), and prepare again. Each such test restores its workspace.
The two rank-one projectors are orthogonal, so applying their tests to the
*same* flag implements the sum projector without recording which summand
occurred. A coherent controlled-swap test supplies the relative sign
\(z\); it commutes with the anchor test in these coordinates.

No permutation-state preparation oracle is required. Prepare independent
uniform Fisher--Yates digits \(d_k\in\{0,\ldots,k-1\}\),
\(2\le k\le b\), convert them reversibly to a one-line permutation,
and use the inverse bijection to erase the digit registers. Uniform integer
interval states use polynomially many known rotations and reversible
operations. This prepares \(|\omega\rangle\) with clean workspace;
computing inversion parity, applying its sign phase, and uncomputing parity
prepares \(|\chi\rangle\). All these procedures and their inverses
have cost polynomial in \(b\) and the chosen angle precision.

All state and trace formulas refer to the valid permutation-encoding
subspace, not unused binary strings. Reversible validity checks extend each
group-coordinate bijection by the identity when its participating registers
are invalid. The rank-one anchor tests above, including their workspace
checks, project only onto valid prepared vectors and reject invalid anchor
encodings.
Thus the ideal complete tests preserve the valid subspace; gate-synthesis
errors are budgeted below, rather than treating padding states as additional
group elements.

The first selected pair can be routed reversibly to the anchor position,
with the corresponding routing of subset bits. Compute the selected
relative coordinates, perform the two tests, and reverse the coordinate
and routing circuits. Their scratch space is reusable. The whole test costs
\(\operatorname{poly}(b,t,p)\) gates and workspace at \(p\)-bit
rotation precision, including the full relative-coordinate multiplicity
spaces. No list of all \(2^t-1\) subsets is compiled. The larger
four-dimensional space that allows unknown parity-dependent signs is
verified in the accompanying filter probe, but is not needed for this
converter.

### 15.2 The subset frame has exact moments

The products \(U_uU_v\) generate the freely acting group

\[
 L_B=\{(a,c)\in B^2:[a][c]=e\text{ in }B_{\rm ab}\}.
\]

To verify the generated group, direct multiplication gives
\(U_uU_v(x,y)=(xvu^{-1},yv^{-1}u)\). All these translation
pairs lie in \(L_B\), and taking \(u=e\) supplies every
\((a,a^{-1})\). Moreover,
\[
 (a,a^{-1})(b,b^{-1})((ab)^{-1},ab)
   =(e,a^{-1}b^{-1}ab).
\]
Together with the coordinate-swapped identity, these products generate
\([B,B]\times[B,B]\). Modulo that subgroup, the pairs
\((a,a^{-1})\) generate the full anti-diagonal in
\(B_{\rm ab}^2\), proving the claimed equality. The action is free,
and its orbits are exactly the fibers of \([x][y]\in B_{\rm ab}\).
Hence the \(B\)-pair representation is \(|B_{\rm ab}|\) copies
of the regular action. Each \(U_u\) preserves every orbit, so it acts
as the identity on their uniform vectors. This also proves the asserted
anchor common-positive space and absence of an anchor common-negative space.

On selected registers, invariance under all products
\(U_u^{\otimes J}U_v^{\otimes J}\) is diagonal
\(L_B\)-invariance. This subspace is preserved by
\(U_e^{\otimes J}\), which swaps the two coordinates of each
translation pair. On this invariant subspace all
\(U_u^{\otimes J}\) coincide with the same involution
\(U_e^{\otimes J}\); its positive and negative eigenspaces are
precisely the two common-sign spaces. Therefore \(\Pi_J\) is the
diagonal \(L_B\)-invariant projector on the selected registers. Put

\[
 M=|L_B|=\frac{N^2}{|B_{\rm ab}|},\quad
 q=2^t-1,\quad D=D_B^t,\quad
 F=\sum_{\varnothing\ne J\subseteq[t]}\Pi_J,\quad
 \alpha=q/M.
\]

For \(S_b\), \(|B_{\rm ab}|=2\) when \(b\ge2\), and
\(M=1\) when \(b=1\). Regular-action orthogonality gives

\[
 \frac{\operatorname{Tr}\Pi_J}{D}=\frac1M,
 \qquad
 \frac{\operatorname{Tr}(\Pi_J\Pi_K)}D=\frac1{M^2}
 \quad(J\ne K).
\]

For the second identity, expand the two group averages. A register in the
symmetric difference forces one averaging element to be the identity;
any register of the other nonempty subset forces the second to be identity.
The projectors need not commute. Consequently

\[
 \frac{\operatorname{Tr}F}D=\alpha,\qquad
 \frac1D\operatorname{Tr}\left(F/\alpha-I\right)^2
     =\frac{M-1}{q}=:v.
 \tag{subset-frame-variance}
\]

Thus the frame is close to a scalar on the actual maximally mixed marginal
once \(q\gg M\). This is an average statement, not a uniform
spectral gap or an assertion that all eigenvalues are close to \(\alpha\).

### 15.3 A formal exact conversion is enough to certify the actual circuit

Consider the comparison map

\[
 W=\frac1{\sqrt\alpha}
      \sum_{J\ne\varnothing,z=\pm1}|J,z\rangle\Pi_{J,z}.
 \tag{formal-converter}
\]

It is generally **not** a physical isometry: \(W^\dagger W=F/\alpha\).
We do not implement it or postselect it for free. Nevertheless its output
has norm one on a mathematical purification of every promised input,
because the \(B\) marginal is \(I/D\) and
\(\operatorname{Tr}(F/\alpha)/D=1\).

After its label \((J,z)\), fuse the selected \(A\) registers by
the group-coordinate procedure of §14, discard the others, and correct a
negative sign with a phase on the retained flip. This formal transformation
produces exactly \(\rho_s^A\) under the hidden hypothesis, and
exactly the child null state under the null hypothesis.

Here is a direct check that does not assume the matrix phases are scalar.
Expand the parent tensor product in terms indexed by subsets of hidden
involutions. Tracing unselected \(A\) registers and fusion relatives
leaves only the identity term and the term using every member of \(J\).
For a \(B\)-measurement effect \(E\), these terms have coefficients
\(\operatorname{Tr}E\) and
\(\operatorname{Tr}(E U_u^{\otimes J})\). When
\(E=\Pi_{J,z}\), the second is exactly \(z\operatorname{Tr}E\).
The known sign correction makes the child positive. The same calculation
with null inputs leaves only the identity term.

This identifies the correction to the earlier exact-selector concern:
normalizing the frame can rotate an effect out of its exact cancellation
space, but a sufficiently small *average* rotation is harmless for an
approximate converter. Exact support preservation is stronger than needed.

### 15.4 An explicit diluted-Grover implementation, with no gap promise

Prepare a uniform nonempty subset, perform its cancellation test, and keep
its sign label. The success block is

\[
 B_0=\frac1{\sqrt q}\sum_{J,z}|J,z\rangle\Pi_{J,z},
 \qquad B_0^\dagger B_0=F/q.
\]

For \(t\ge1\), a uniform nonempty subset can be prepared bit by bit.
Keep reversible prefix flags recording whether a one has already appeared.
After a nonzero prefix, prepare each following bit uniformly. If the prefix
is still zero and \(r\) bits remain, use a known rotation with
\[
 \Pr[1]=\frac{2^{r-1}}{2^r-1},\qquad
 \Pr[0]=\frac{2^{r-1}-1}{2^r-1}.
\]
At \(r=1\) this branch emits one deterministically. The resulting
amplitudes are equal on exactly the \(2^t-1\) nonzero strings.
Uncompute the prefix flags after preparing the bits. This uses polynomially
many gates and polynomial-bit angle evaluation, with no enumeration of the
\(q\) possibilities. Source and success flags are known ancilla
subspaces, so their reflections require no reflection about an unknown
input state.

Choose

\[
 j=\lceil\sqrt M\rceil,\quad d=2j+1,\quad
 c=\sqrt M\sin\frac{\pi}{2d}\le\frac\pi4<1.
\]

Add a known coin rotation of success amplitude \(c\), and count success
only when both the original test and this coin succeed. Perform \(j\)
ordinary two-projector Grover iterations. On a singular value \(\sigma\)
of \(B_0\), the resulting success amplitude is exactly

\[
 p(\sigma)=\sin\!\left(d\arcsin(c\sigma)\right),
 \qquad p(1/\sqrt M)=1.
\]

This is an explicit circuit, not a call to an unspecified inverse square
root. Its cost is \(2j+1=O(\sqrt M)\) uses of the test or its
inverse. The coin compensates for rounding the Grover count to an integer.
Standard amplitude-amplification ideas underlie the construction [9]; the
following promised-input error estimate is supplied here.

Because \(F\) is a sum of \(q\) projectors,
\(0\le F\le qI\). Thus every eigenvalue \(x\) of
\(F/\alpha\) lies in \([0,M]\), and the corresponding
\(\sigma=\sqrt{x/M}\) lies in \([0,1]\).
Compare the actual unitary output, including
its failure space, directly with \(W\)'s output. Its squared difference
on this eigenvector is

\[
 1+x-2\sqrt x\,p(\sqrt{x/M}).
\]

Let \(\Delta=d\arcsin(c\sqrt{x/M})-\pi/2\).
On \(0\le\sqrt x\le\sqrt M\), the derivative of
\(d\arcsin(c\sqrt{x/M})\) with respect to \(\sqrt x\)
is at most \(dc/(\sqrt M\sqrt{1-c^2})\).
Since \(dc\le(\pi/2)\sqrt M\), \(c\le\pi/4\), and
the phase is exactly \(\pi/2\) at \(x=1\),

\[
 |\Delta|\le C_0|\sqrt x-1|,
 \qquad C_0=\frac{\pi}{2\sqrt{1-\pi^2/16}}.
\]

Using \(p=\cos\Delta\), \(2(1-\cos\Delta)\le\Delta^2\),
and \(\sqrt x/(1+\sqrt x)^2\le1/4\), we obtain the global bound

\[
 1+x-2\sqrt x\,p
 \le(1+C_0^2/4)(x-1)^2
 <3(x-1)^2.
\]

It includes zero eigenvalues and every outlier in the full physical
interval \([0,M]\), without a positive-gap assumption. Averaging over
the actual \(B\) marginal and using
\((\mathrm{subset\text{-}frame\text{-}variance})\) proves

\[
 \bigl\|\,|\Psi_{\rm actual}\rangle
                 -|\Psi_{\rm formal}\rangle\,\bigr\|^2
 \le\frac{3(M-1)}q.
\]

Both vectors are normalized on the promised input. Pure-state trace
distance and partial-trace contractivity then bound the final child error
by \(\sqrt{3(M-1)/q}\). Apply selected fusion on successful branches;
on failures output a freshly prepared known null state, retaining the old
registers as environment. The comparison map has no failure branch.
No purification oracle is used in this argument.

**Converter theorem.** Taking
\(2^t-1\ge12(M-1)/\delta^2\), and allowing another \(\delta/2\)
for gate synthesis, gives a channel with trace-distance error at most
\(\delta\), using

\[
 t=O(\log M+\log(1/\delta)),\qquad
 O(\sqrt M)\operatorname{poly}(b,t,\log(1/\delta))
\]

coherent gates, plus polynomial-cost arithmetic on the selected \(A\)
registers. Its unitary dilation retains all input, syndrome, relative,
failure, and preparation registers, and can be reversed. In the ideal
arithmetic/rotation model the null output is exactly null; finite-gate
approximations are covered by the error budget. For \(B=S_b\) with
\(b\ge2\), the leading cost is \(b!/\sqrt2\), not
\((b!)^2\). For \(b=1\), bypass the construction: the parent
group already equals \(G_A\), so the identity channel on one supplied
state is an exact converter. In particular this case does not require, or
permit an interpretation using, an empty subset register with \(q=0\).
Classical evaluation and synthesis of the known rotation angles are
included at polynomial bit precision.

### 15.5 Unbalanced recursion removes factorial growth from the total bound

Use the established subgroup restriction and approximate lifting theorem
of §13, now with

\[
 b=\left\lfloor\frac n{\lceil\log_2 n\rceil}\right\rfloor,
 \quad a=n-b,\quad L=\binom nb,
\]

until \(n\le2\). These integer-defined choices avoid numerical
ambiguity in the recursion schedule. Restrict a candidate batch to
\((S_a\times S_b)\wr\mathbb Z_2\), convert its \(S_b\)
factor away, and run the child decision circuit on the resulting \(S_a\)
states. Wrong batches are null, so the converter's promise is respected.

**Base cases.** For \(n\le2\), there are at most two candidates.
Fix a constant error target \(\epsilon_0<1/16\). For each candidate
\(s\), take a fresh block of
\(\ell=\lceil\log_2(2/\epsilon_0)\rceil\) states and test
the \(+1\) eigenspace of \(R(h_s)\) on every state, using a
Hadamard--controlled-\(R(h_s)\)--Hadamard circuit. Accept if any
candidate passes all its tests. The true candidate passes with certainty.
On null input each candidate passes with probability \(2^{-\ell}\),
so false acceptance is at most \(2^{1-\ell}\le\epsilon_0\).
Retaining the flags gives a reversible constant-size circuit. For
\(n=1\), this is simply an \(X\)-basis test distinguishing
\(|+\rangle\langle+|\) from the maximally mixed qubit. These
base decoders are distinct from the \(b=1\) converter, which passes
through one supplied state.

Let \(T(n)\) and \(F(n)\) denote copies and gates at constant
decision error. Boost the child decoder with
\(k=O(\log L)\) independent runs to error \(\eta/2\), with
\(\eta=\Theta(1/L)\). To produce its \(kT(a)\) child states,
choose each converter's error at most
\(\eta/[2kT(a)]\) and use disjoint input blocks. Its input count is
\(O(b\log b+\log L+\log T(a))\). Therefore

\[
 T(n)\le\operatorname{poly}(n,\log T(a))\,T(a),\qquad
 F(n)\le\operatorname{poly}(n,\log T(a))\sqrt L
       \bigl(F(a)+T(a)b!\bigr).
 \tag{unbalanced-recurrence}
\]

The Grover calls inside lifting and conversion reuse the same supplied
states. They do not multiply the sample count. All discarded registers in
this description are retained in the controlled circuit and its inverse.

There are \(O(\log^2 m)\) levels. Summing the logarithms of the
polynomial sample multipliers, or inducting on
\(T(n)\le\exp(C\log^3(n+2))\), gives
\(T(m)=\exp(O(\log^3 m))\).
For the square-root indices, an exact identity is

\[
 \prod_i\sqrt{\binom{n_i}{b_i}}
   =\sqrt{\frac{m!}{n_{\rm end}!\prod_i b_i!}}.
\]

Alternatively the elementary estimate
\(\log\binom{n_i}{b_i}\le
b_i[\log\log m+O(1)]\), together with
\(\sum_i b_i\le m\), bounds every prefix product by
\(\exp(\tfrac12m\log\log m+O(m))\).
Each local converter has \(\log(b_i!)\le b_i\log b_i=O(m)\).
Unrolling \((\mathrm{unbalanced\text{-}recurrence})\) adds only
\(O(\log^3m)\) to the logarithm from polynomial, sample, and
depth overheads. Since \(\log^3m=o(m)\), this proves
\((\mathrm{subfactorial\text{-}decision})\).

**Retained-workspace lemma.** The recursion admits a unitary dilation with
\(W(m)\le T(m)\operatorname{poly}(m)\) retained qubits at fixed
error, including all supplied states, environments, and voting records.
To see the allocation explicitly, let \(R\) be the constant number
of outer repetitions, \(k_n\) the child repetition count, and
\(t_n\ge1\) the copies used by one converter. Pad unused registers
if necessary so that

\[
 T(n)=Rk_nt_nT(a).
\]

Let \(B_n=\operatorname{poly}(n,t_n,p)\) bound the registers for
one converter, its retained input and environment, and the local control
scratch at \(p\)-bit precision. Allocating \(Rk_n\) child workspaces
and retaining all \(Rk_nT(a)\) converter environments gives

\[
 W(n)\le Rk_nW(a)+Rk_nT(a)B_n+B_n,
 \qquad
 \frac{W(n)}{T(n)}\le\frac{W(a)}{T(a)}+2B_n.
 \tag{retained-workspace-recurrence}
\]

Here \(t_n=\operatorname{poly}(m)\), and the precision choice below
has \(p=\operatorname{poly}(m)\). Summing over
\(O(\log^2m)\) levels proves the lemma. Group arithmetic and
known-source reflections restore their scratch after each use. Randomized
Grover iteration counts require \(O(\log J)\) retained bits: run a
fixed loop of length \(J\), controlling each iteration on whether its
index is below the stored count. Reverse this same loop on uncomputation.
There is no separate history record for each of the \(J\) or \(b!\)
iterations. Thus neither amplification factor multiplies \(T\) or
\(W\). Polynomial total workspace is not established.

**Finite-gate and uniformity lemma.** The same asymptotic bound holds over
a fixed inverse-closed finite universal gate set (for example, Clifford+T
with adjoints), including classical circuit generation
and coherent angle arithmetic. First analyze the ideal controlled circuit
at a fixed error below \(1/6\). The displayed recurrences give a crude,
explicit upper envelope \(\overline G=\exp(Cm^2)\) on its elementary
operation count for a sufficiently large constant \(C\), including
polynomial-cost arithmetic at \(p=O(m^2)\) bits. This deliberately
loose envelope avoids defining precision through the as-yet uncompiled
gate count. Compute every required known angle to error
\(O(1/\overline G)\); for a coherently computed angle, use reversible
fixed-point arithmetic and binary-controlled elementary rotations, then
uncompute the arithmetic scratch. No table indexed by exponentially many
subsets, permutations, or amplitudes is required.

Compile each resulting constant-arity rotation to operator-norm error
at most \(1/(12\overline G)\), shrinking the constant also to cover
angle evaluation. Standard finite-gate synthesis [19] costs a polynomial
in \(\log\overline G=O(m^2)\) per ideal operation, including
classical compilation. Use the **exact reversed compiled sequence** for
each inverse call. The telescoping product inequality bounds the complete
unitary's error by the sum over at most \(\overline G\) occurrences;
it therefore changes any final outcome probability by at most \(1/12\).
The resulting decoder still has constant error below \(1/3\). Controlled
gates and reversible classical computation are included in this count.
Even charging the polynomial precision and control overhead at every
recursive level adds only \(O(\log^3m)=o(m)\) to the logarithm of
the total cost, preserving both the bound here and its §16 refinement.
The workspace lemma applies with this polynomial precision.
Final majority voting on fresh complete executions reduces error to
\(\epsilon\) using \(O(\log(1/\epsilon))\) repetitions; this
does not require the unknown-state preparation inverse.

### 15.6 What is—and is not—new progress here

| Constructed method | Constant-error coherent gates | Supplied states and retained qubits |
|---|---|---|
| Previous commuting batches | \(\exp(\tfrac12m\log m-O(m))\) | polynomial |
| Subset conversion with unbalanced recursion | \(\exp(\tfrac12m\log\log m+O(m))\) | \(\exp(O(\log^3m))\) |
| Requested target | \(\exp(O(m))\) | not established |

The conversion implements a useful joint operation even when both factors
are nonabelian. Its local \(b!\) cost remains the obstacle to the
fully exponential target. Substituting the new *decision* circuit for this
converter would be circular: decision does not automatically supply the
coherent cancellation instrument for arbitrary matrix-valued sign patterns.
That stronger interface is the next potential improvement.

Efficient individual subset projectors and their difficult combined span
are close predecessors in Moore and Russell [7, §§5–6]. The elementary
binary case fits the known central-subgroup framework [17]. The present
derivation combines an approximate subset instrument, a promised-input
moment bound, and a concrete coherent amplification circuit. A targeted
literature check did not locate this converter or this runtime bound.
The later independent review and qualified priority statement are in §17;
neither check is an exhaustive-search certificate or external peer review.

The numerical probes verify the individual nonabelian filters, full-space
or complete Fourier-sector moments, actual child-state errors, and the
diluted-Grover circuit on bounded instances. Exact integer arithmetic checks
the converter parameters and telescoping recurrence. The code is a
classical reference and resource audit, not a full compiled large-instance
quantum decoder. The new bound is supported by the algebraic and circuit
proof above, not inferred from a fitted numerical scaling curve. The
reproducibility record is `data/subfactorial_audit.json`. This remains
AI-assisted research with independent internal checks; external review is
needed before presenting the result as a settled new theorem in a paper.

Validation: the 25 recorded numerical cases were run twice with identical
results. The full suite passes **1,806 tests**, including 76 new checks
across the two checkpoints in this pass. All 11 saved source fingerprints,
large integer parameters, and exact telescoping products were checked
separately. The user's unrelated `tmp/` directory was not modified.

## 16. A sharper global bound and converter-cost barriers

**Status.** The local nonabelian converter still costs \(\Theta(b!)\)
uses of its cancellation test. This pass does **not** remove that cost or
establish \(\exp(O(m))\). It does sharpen the overall bound to

\[
 \boxed{F(m)\le
 \exp\!\left[\tfrac12m\bigl(\log\log m-\log\log\log m\bigr)
                  +O(m)\right].}
 \tag{optimized-subfactorial-decision}
\]

The input promise and constant-error convention are unchanged from §15.
Supplied states and retained qubits remain
\(\exp(O(\log^3m))\). The iterated-log expression is asymptotic;
small degrees are handled directly. We also identify precisely why two
natural attempts to accelerate the converter do not work. These are
restricted-interface results, not lower bounds for general quantum
algorithms or graph isomorphism.

### 16.1 Reweighting the cancellation subsets cannot remove the local factorial

This is a local-converter version of the normalization issue in §§6–8.
Allow **any fixed probability distribution** \(w_J\) over nonempty
subsets, rather than §15's uniform distribution. Its success block is

\[
 C=\sum_{J\ne\varnothing,z=\pm1}\sqrt{w_J}\,
                   |J,z\rangle\Pi_{J,z}.
\]

Every subset projector has the same normalized rank \(1/M\), where
\(M=(b!)^2/2\) for \(b\ge2\). Therefore

\[
 \frac1D\operatorname{Tr}(C^\dagger C)=\frac1M.
 \tag{weighted-stack-normalization}
\]

This identity holds for every copy count and every choice of weights.
It is the success probability on the actual maximally mixed \(B\)
marginal, not a worst-case input estimate.

Suppose the amplified success block is obtained by applying a bounded
odd polynomial \(p\) of degree \(d\) to the singular values of
\(C\), with \(|p(x)|\le1\) on \([-1,1]\). Bernstein's
inequality [5] gives

\[
 |p(\sigma)|\le d\arcsin\sigma\le\tfrac\pi2d\sigma,
 \qquad
 P_{\rm success}\le\frac{\pi^2d^2}{4M}.
\]

On failure the present converter emits the child null state. Its
expectation of the observable \(R_A(h_s)\) is zero; on successful
branches the expectation is at most one. The target child state has
expectation one. Consequently trace-distance error at most \(\delta\)
requires \(P_{\rm success}\ge1-2\delta\), and hence

\[
 d\ge\frac2\pi\sqrt{M(1-2\delta)}=\Omega(b!)
 \quad\text{for fixed }\delta<\tfrac12.
 \tag{local-converter-barrier}
\]

Thus §15's amplification cost is optimal up to a constant **within this
normalized-stack/scalar-polynomial/failure-to-null architecture**.
Adding copies, changing fixed subset weights, or optimizing the scalar
amplification polynomial cannot improve its factorial order. This does
not cover data-dependent instruments, new access to the combined image,
or converters that use other correlations on their failure branches.

### 16.2 The discarded registers contain correlations, not a readable shift

Two distinct observations prevent an unjustified decision-to-converter
shortcut.

First, the entire \(B\)-only marginal on any number of parent inputs
is maximally mixed, independently of \(s,u\). A procedure confined
to those registers cannot learn \(u\), even adaptively. This does not
prevent a converter from transferring correlations into \(A\).

Second, throwing away \(B\) does leave a weak signal in \(A\),
but it has a factorial sample penalty. There are exactly \(N\)
fixed basis pairs under \(U_u\): they satisfy \(x=yu^{-1}\).
Thus \(\operatorname{Tr}U_u=N\), **not zero**, and with
\(N=b!\), \(d_A=|A\wr\mathbb Z_2|\),

\[
 \omega_s=\operatorname{Tr}_B\rho_{s,u}
       =\frac{I+R_A(h_s)/N}{d_A}.
\]

Since \(R_A(h_s)\) is a traceless involution, its quantum
chi-squared divergence from the maximally mixed state obeys the exact
identity

\[
 \chi^2(\omega_s^{\otimes T}\Vert\tau_A^{\otimes T})
       =(1+N^{-2})^T-1.
\]

Cauchy–Schwarz bounds trace distance by half the square root of this
quantity. Any channel that sees only these weak \(A\) marginals
and approximates both the hidden and null target outputs to error
\(\delta<1/4\) must therefore satisfy

\[
 T\ge\frac{\log[1+(1-4\delta)^2]}{\log(1+N^{-2})}
       =\Omega((b!)^2).
 \tag{discarded-correlation-barrier}
\]

This uses contractivity and the target hidden/null distance \(1/2\).
If the null output is exact, replace \(1-4\delta\) by
\(1-2\delta\). The bound applies to arbitrary processing after
discarding \(B\), not just a particular distillation circuit.
It does not apply when the original \(A\)–\(B\) correlations
are retained, as in §15.

### 16.3 Choosing larger discarded factors improves the exponent

The schedule in §15 made every local factorial at most \(\exp(O(m))\).
That sufficient condition was stronger than necessary: a costly early
converter has accumulated fewer outer amplification factors. Accounting
for **prefix** costs permits larger discarded factors.

An exactly specified schedule, needing only integer arithmetic, is

\[
 k=\lceil\log_2 n\rceil,\qquad h=\lfloor\log_2 k\rfloor,
 \qquad b=\left\lfloor\frac{nh}{8k}\right\rfloor,
 \qquad a=n-b \quad(n\ge64).
\]

Below 64 use the earlier schedule down to degree two. For \(n\ge64\),

\[
 \frac{n\log\log n}{64\log n}\le b
       \le\frac{n\log\log n}{4\log n},\qquad b\le n/4.
 \tag{integer-split-window}
\]

For completeness, \(\log n/\log2\le k\le
(7/6)\log n/\log2\), and
\((\log k)/(2\log2)\le h\le(\log k)/\log2\).
The unfloored quantity is at least two. Rounding down loses at most a
factor two, giving the displayed conservative constants.

Write \(u=\log\log m\) and
\(D_m=u-\log u+1+\log64\). The function
\(\log\log n-\log\log\log n\) is increasing for
\(n\ge64\). The binomial estimate
\(\binom nb\le(en/b)^b\) yields

\[
 \tfrac12\log\binom nb\le\tfrac12bD_m.
\]

At a level with residual degree \(x\), preceding discarded factors
sum to \(m-x\). The logarithm of the term charging this level's
converter, **including this level's lifting factor**, is at most

\[
 \tfrac12(m-x+b)D_m+\log(b!)
 \le\tfrac12mD_m-\tfrac38xD_m+\tfrac14xu
 \le\tfrac12mD_m.
\]

The last inequality follows from \(3D_m\ge2u\); indeed
\(u-3\log u+3+3\log64>0\) for \(u>0\).
The terminal constant-size tail contributes only a constant. The schedule
has \(O(\log^2m)\) levels, and the same sample, precision, and gate
overhead accounting as §15 contributes \(O(\log^3m)=o(m)\)
to the logarithm. Unrolling the sum of level costs proves
\((\mathrm{optimized\text{-}subfactorial\text{-}decision})\).

**What can split optimization alone achieve?** Consider only the stripped
accounting recurrence

\[
 C(1)=C(2)=1,\qquad
 C(n)=\min_{1\le b\le n-2}
 \sqrt{\binom nb}\,[C(n-b)+b!].
 \tag{optimized-stripped-recurrence}
\]

For any path let \(B=\max_i b_i\), let \(\ell\le2\) be
its terminal degree, and let \(c\) be the logarithm of its cost.
All terms are positive, so

\[
 c\ge\log(B!),\qquad
 c\ge\tfrac12\left[\log(m!)-\sum_i\log(b_i!)-\log(\ell!)\right]
 \ge\tfrac12m[\log(m/B)-1]-O(1).
\]

If \(c>m\log\log m\) the desired lower estimate is immediate.
Otherwise \(\log(B!)\ge B(\log B-1)\) implies, for large \(m\),
\(B\le4m\log\log m/\log m\). For \(B\ge\sqrt m\)
use \(\log B-1\ge\tfrac14\log m\); the complementary case
already satisfies this bound. Substitution proves

\[
 \log C(m)=\tfrac12m(\log\log m-\log\log\log m)+O(m).
\]

This is a matching upper/lower result for the **specified cost recurrence**.
It is not a lower bound on quantum running time: it assumes the factorial
local charge and the multiplicative square-root-index lifting charge.
It tells us to change one of those operations, rather than continue tuning
the split schedule in hopes of reaching \(\exp(O(m))\).

The conservative integer schedule is a proof witness, not necessarily the
best finite-size choice. For example, at \(m=64\), the natural logarithms
of the stripped additive costs are approximately 71.64 for the old schedule,
72.05 for this witness, and 57.52 for a dynamic program optimizing all split
choices. These omit polynomial and implementation costs; they are **not
elementary gate estimates**. One can choose the cheaper of two complete
schedules without affecting the asymptotic upper bound.

### 16.4 Decision can recover the shift, but not at a spectator-independent cost

There is a useful positive reduction. For the **bare** \(S_m\) promise,
the current decision algorithm also recovers \(s\) with polynomial
overhead. At degree \(j\), use the \(j\) left cosets of the point
stabilizer \(S_{j-1}\). For each representative \(t\), the known
conjugation changes \(h_s\) to \(h_{t^{-1}s}\); the restriction
channel of §13 gives a hidden \(S_{j-1}\) state exactly when
\(t^{-1}s\in S_{j-1}\), and a null state otherwise.

Exactly one test is positive under the hidden promise. Retain its
representative and continue down the stabilizer chain, applying the known
accumulated conjugations to fresh original input blocks. Reconstruct the
permutation from those representatives. There are \(O(m^2)\) tests;
boosting their individual errors to \(O(\epsilon/m^2)\) controls the
total failure probability. The null case is detected when no coset accepts.
Fresh inputs, branch records, and discarded restriction labels can all be
retained in a reversible dilation. Thus the new asymptotic gate and
quasipolynomial sample bounds apply to recovering \(s\), not only
to decision.

The analogous decision/search reduction for hiding-function access is
known: Fenner and Zhang [18, Theorem 4.6] use a stabilizer chain. Here the
additional justification is that §13 supplies the needed restriction from
the **given mixed states**, without querying a hiding function. We are
not claiming a new general decision/search equivalence.

For a quotient converter, however, the same procedure must test cosets of
\(A\times S_{j-1}\). The unknown \(A\) factor remains present.
With \(A=S_a\), one may embed this subgroup into
\(S_{a+j-1}\), append fresh uniformly mixed coset coordinates, and
run the larger decision algorithm. Embedding a subgroup coset state this
way gives the corresponding ambient-group coset state; it is the reverse
of restriction on the in-subgroup promise.

Recovering \(u\) therefore gives a valid converter of cost at most
\(\operatorname{poly}(a,b,\log(1/\epsilon))F(a+b-1)\), using a
polynomial factor times the corresponding supplied-state count. Once a
guess for \(u\) has been obtained from training states, untwist it on
one **fresh** parent and trace the ordinary \(B\) coordinates. A correct
guess produces \(\rho_s^A\); a wrong guess produces \(\tau_A\);
null inputs remain null for every guess. Recovery error therefore bounds
conversion error. This is an actual reduction, but it calls a nearly
full-size decision problem, not a local \(S_b\) problem. Substituting
it for the \(b!\) term would not establish a faster closed recurrence.

### 16.5 A concrete stronger interface: predict an unknown sign parity

The needed operation can be stated without referring to a combined-span
inverse or a PGM. This equivalence applies to **B-only instruments followed
by selected A fusion and a known sign correction**; more general converters
may use other operations.

Take \(b\ge2\); the factor \(S_1\) needs no conversion.
Mathematically diagonalize the unknown involution \(R_A(h_s)\). We
do not assume the circuit can perform this diagonalization. In one parent
state its eigen-sign \(\varepsilon\in\{\pm1\}\) has probability
and conditional \(B\) state

\[
 \Pr(\varepsilon)=\frac{1+\varepsilon/N}{2},\qquad
 \sigma_u^\varepsilon=
       \frac{I+\varepsilon U_u}{N^2+\varepsilon N}.
 \tag{signed-parity-input}
\]

The signs of independent parents are independent with these probabilities.
The denominator and the small sign bias matter: the pair operator \(U_u\)
has trace \(N\), whereas the full wreath involution is traceless.

Give a \(B\)-only instrument these \(t\) signed states, without
revealing \(u\) or the signs. Ask it to return a nonempty subset
\(J\) and a sign \(z\) predicting
\(\prod_{i\in J}\varepsilon_i\). Conditional \(A\) states
are the normalized signed coset states
\((I+\varepsilon_iR_A(h_s))/d_A\). Selected fusion multiplies
their signs. Consequently the final child visibility is

\[
 v=\mathbb E\!\left[z\prod_{i\in J}\varepsilon_i\right],
 \qquad
 D_{\rm tr}(\rho_{\rm output},\rho_s^A)
       =\frac{1-v}{2}
       =\Pr\!\left[z\ne\prod_{i\in J}\varepsilon_i\right].
 \tag{parity-conversion-equivalence}
\]

This identity permits an adaptive, data-dependent choice of \(J\).
On null inputs the signs are unbiased and independent of every \(B\)
outcome, so any such nonempty-parity instrument preserves null exactly.
Failures can be made part of this interface by returning a fixed nonempty
subset and a fresh unbiased correction sign; this also outputs null.

Ordinary decision on the bare \(B\wr\mathbb Z_2\) family receives
the shared flip register as well. In the active coordinates its
\(X\)-basis outcome reveals the sign used in
\((\mathrm{signed\text{-}parity\text{-}input})\). A successful
distinguisher with that sign register does not automatically give parity
readout **without** it. Likewise, Fourier-transforming a decision circuit's
sign control does not justify replacing a linear Fourier coefficient by a
measurement effect. For a traceless involution \(V\), the ideal effects
\(E_\pm=(I\pm V)/2\) have Walsh coefficient \(K_1=V/2\),
so \(\operatorname{Tr}(K_1V)/d=1/2\). Measuring that coefficient's
branch instead gives \(K_1^\dagger K_1=I/4\), whose correlation
with \(V\) is zero. This counterexample invalidates that particular
shortcut, not every interference-based reduction.

**Next algorithmic target.** Implement this unknown-sign parity instrument
for \(B=S_b\) with \(\exp(O(b))\operatorname{poly}(\log(1/\delta))\)
gates and a controlled sample count. With polynomially many input states
in \(b,\log(1/\delta)\), the balanced recursion of §13 would give
\(\exp(O(m))\). Even an \(\exp(O(b))\) sample bound may be
compatible with that gate target, but must be included in the recurrence
and workspace accounting. No such instrument is constructed here.

### 16.6 Validation and limits of this checkpoint

The new reference programs independently compare weighted cancellation
stacks in complete Fourier blocks with full coordinate-space projectors;
verify actual signed-state probabilities and the linear-versus-quadratic
Walsh counterexample; exhaust point-stabilizer recovery on bounded degrees;
check correct and incorrect untwisting on dense parent states; and verify
the weak-marginal information identity. The split optimizer checks exact
telescoping products and compares its dynamic program against exhaustive
small split paths.

These are bounded classical checks of the algebra and resource accounting,
not a compiled large-instance converter or decision circuit. The new
asymptotic theorem and restricted obstructions have independent internal
proof checks; external review and a broader novelty review remain necessary.
This is AI-assisted exploratory research. The QFT manuscript is unchanged.

The reproducibility record is `data/converter_progress_audit.json`,
generated by `experiments/converter_progress_audit.py`. Its 33 numerical
cases were run twice with identical results. The full suite passes
**1,921 tests**, including 115 new tests across this pass's two checkpoints.
The record also includes 14 source fingerprints, exact large-integer
necessary bounds, and finite-size split comparisons. The user's unrelated
`tmp/` directory was not modified.

## 17. Proof review and qualified priority statement

This review concerns the supplied-state decoder in §§13–16, not an
independent re-proof of the QFT manuscript. On 2 December 2026, two
fresh-context AI proof reviews separately rederived the converter and
recursion from baseline commit `3eb6c72`. They were not shown the earlier
audit verdicts. Neither identified a fatal or major mathematical defect.
This is independent internal checking, not external human peer review or
machine-checked proof.

### 17.1 Corrections made after review

| Review item | Resolution |
|---|---|
| Conjugation used in subgroup restriction was implicit | §13.1 defines the known basis permutation \(U_g\) and verifies its action on the hidden shift. |
| Promised-input conversion might be mistaken for a diamond-norm guarantee | §13.2 analyzes the actual controlled dilation and its Gram operator throughout amplification. |
| Clean anchor projection and subset preparation were asserted too briefly | §§15.1–15.4 give explicit preparation, shared-flag projection, routing, validity, and nonempty-subset procedures. |
| Generated-group and common-sign arguments were compressed | §15.2 derives \(L_B\), its free orbits, and the invariant projector. |
| The derivative estimate lacked its spectral domain | §15.4 proves \(0\le x\le M\) before applying the derivative bound. |
| A “trivial” degree-one exception could suggest a zero-copy converter | §15.4 specifies the one-copy identity bypass; §15.5 separately supplies constant-degree decision tests. |
| Reversibility alone does not establish a small memory bound | §15.5 gives a retained-workspace recurrence and an explicit reusable-loop implementation. |
| Finite-gate precision and classical compilation needed a single budget | §15.5 compiles the complete specified unitary with a noncircular operation-count envelope and exact compiled inverses. |

These changes make the existing construction explicit; they do not remove
the local \(b!\) cost or improve the leading exponent. The construction
remains approximate on the promised family. It is not a clean quotient
unitary on arbitrary superpositions of hidden labels.

### 17.2 Comparable upper bounds and the resource tradeoff

Let \(N=m!\). All rows below concern constant-error decision on the
same supplied-iid-mixed-state promise. Polynomial overhead also gives
recovery by §16.4.

| Method | Elementary gates | Supplied copies | Attribution and scope |
|---|---|---|---|
| Sequential candidate-support tests | \(N\operatorname{poly}(m)\) | \(\operatorname{poly}(m)\) | Specialization of EHK's tests [20], not a literal runtime formula printed there. |
| Amplified candidate-support tests | \(\sqrt N\operatorname{poly}(m)\) | \(\operatorname{poly}(m)\) | Derived known-technique benchmark, explicitly constructed in §8; related known-subspace amplification appears in [21]. |
| This note, optimized recursion | \(\exp[\tfrac12m(\log\log m-\log\log\log m)+O(m)]\) | \(\exp(O(\log^3m))\) | §§15–16, with the same quasipolynomial retained-qubit bound. |

We do not identify the factorial scan as the previous best known algorithm.
The stronger square-root benchmark is available from established techniques,
although this review did not locate a publication stating that exact
specialized formula. The new runtime is \(N^{o(1)}\), but its copy
and workspace bounds are **quasipolynomial, not polynomial**. It does not
establish the same runtime when the available supply is restricted to
\(\operatorname{poly}(m)\) states. A single state register contains
\(\Theta(m\log m)\) qubits, so the bound is subexponential in
that encoding length; it is not subexponential in \(m\), nor is it
\(\exp(O(m))\), polynomial time, or zero error.

### 17.3 Attribution, AMR, and the remaining novelty qualification

The novelty candidate is the **explicit approximate nonabelian converter
with controlled resources, together with the recursive cost analysis**.
We do not claim the following ingredients as new: deterministic subgroup
restriction [17, §2.4], subset projectors and pairwise trace moments [7,
§§4–5], general amplitude amplification [9,21], or a general
decision/search equivalence [18]. Public informal notes also describe a
related supplied-state decision-to-identification reduction, without
constructing an efficient detector or the runtime claimed here [24].

AMR [15] must be compared using its **journal** fixed-base
\(2^{O(\sqrt r)}\) statement, rather than attributing the older
preprint's \(2^{O(\sqrt{r\log r})}\) statement to that version.
The shared-flip product group embeds efficiently into
\((S_b\wr\mathbb Z_2)^r\), and the required mixed coset states
can be supplied by adjoining uniform coset coordinates. Thus lack of
oracle access is not the reason to exclude this comparison. Dependence on
the growing base group must be restored: the accessible analysis has
dimension-dependent probabilities for producing linear constituents.
The journal abstract and metadata were verified, but the **full journal
proof remained inaccessible** after publisher, author, and institutional
retrieval attempts. Its complete growing-base specialization therefore
remains **unresolved**, not excluded. The exact versions, inspected
passages, and access log are recorded in
[`amr-journal-audit.md`](amr-journal-audit.md).
A fixed-base big-O statement alone is not a uniform growing-base upper
bound. Conversely, this observation is not a lower bound against every
possible adaptation of AMR.

The coset-state jointness lower bound [22] counts retained quantum memory.
Our complete decoder jointly retains and revisits its input block, even
when an elementary operation acts on few registers. The sieve lower bound
[23, §3 and Theorem 10] applies to initial weak Fourier sampling followed
by destructive isotypic combinations and a representation-label transcript.
Our coherent restrictions, overlapping-subset controls, and reversible
amplification lie outside that specified architecture. These observations
reconcile those lower bounds; they are not novelty evidence.

**Qualified claim as of 2 December 2026.** No earlier matching or faster
uniform finite-gate algorithm was identified in the checked literature for
the precise supplied-state promise and the stated sample/space resources.
The converter and recursive bound are therefore plausible new upper bounds.
This is not a verified “first” or an unqualified best-known claim. The
search covered a 40-record core corpus, additional targeted primary-source
checks, and recent StateHSP, hidden-shift, measurement, and sieve work.
Records were inspected at different depths; this does not mean every page
of all 40 sources was read. Citation-database failures and some incomplete
full-text access prevent an exhaustive priority certificate. External
expert review remains necessary.

This result does not improve the best explicit-input graph-isomorphism
algorithms [16], solve arbitrary symmetric-group HSP, or prove optimality
among all quantum decoders. The optimality statements in §16 concern only
the specified converter interface and stripped split-cost recurrence.

### 17.4 Revision validation

The follow-up review of the revised proof found no new substantive defect.
The full suite passed **1,935 tests in 85.25 seconds**, including 14 new
bounded checks in `tests/test_proof_presentation.py`: exact rational
nonempty-subset probabilities for \(t=1,\ldots,10\), the shared-flag
anchor projection for \(S_2,S_3\), invalid padding, preservation of
coherence between anchor sectors, and the degree-one exception. The dense
reference preparations used in these tests are not an efficient compiler.
They supplement, rather than prove, the general construction.

Fresh execution of `audit_report()` from
`experiments/converter_progress_audit.py` reproduced every substantive
field of the saved `data/converter_progress_audit.json`, including its
33 numerical cases, exact resource calculations, and 14 source fingerprints.
Historical checkpoint test counts above and in that JSON are preserved;
the new test count belongs to this revision. `git diff --check` passed.
The QFT manuscript `paper.tex` and the user's unrelated `tmp/` directory
were not modified. The unresolved AMR journal-proof access is documented,
not counted as a completed proof check.

## 18. Coherent binary prefilter (11 December 2026)

The factorial barrier in §16.1 assumes the subset is prepared independently
of the input. There is a cheaper circuit if the subset is chosen coherently
from a character kernel. Keep §15's notation: \(M=(b!)^2/2\),
\(q=2^t-1,\ \alpha=q/M\). Write \(d=\lfloor b/2\rfloor\). The disjoint
swaps in the two copies of \(S_b\), subject to even total parity, form
\(E\cong\mathbb F_2^{r}\le L_B\), \(r=2d-1\). Use §15's base cases for
\(b\le2\). The improvement for \(b\ge3\) is from \(O(b!)\) to
\(O(b!/2^d)\) full-test uses (polynomial overhead in degree, input count
and precision). This is an exponential factor, **not** by itself a
single-exponential converter.

Each data pair carries copies of the regular action of \(E\). Coherently
extract the \(r\) eigenbits of its commuting involutions by controlled
translations and Hadamards. Let \(X\) be the matrix of the \(t\) character
columns; they are iid uniform under the promised maximally mixed marginal.
Route deficient row rank to failure. On full row rank \(P\), reversibly
row-reduce \(X\), prepare uniform nonzero free bits and map them bijectively
to the \(h=2^{t-r}-1\) nonzero binary vectors \(J\) with \(XJ=0\).
Uncompute the free bits, elimination scratch and individual character labels
**before** the full \(\Pi_{J,z}\) test. The success block is exactly
\(C=h^{-1/2}\sum_{J,z}|J,z\rangle\Pi_{J,z}P\): the omitted character
compatibility projector is the diagonal \(E\)-invariant test, whose image
contains that of \(\Pi_{J,z}\). No commutation of \(P\) with \(F\) is
assumed. Measuring or retaining the eigenbits instead would not implement
this block.

In §15.4 use \(M'=h/\alpha\) in place of \(M\) for Grover calibration
(\(1\le M'\le M/|E|\) for \(b\ge3,\ t>r\)). On \(P\) the normalized
Gram operator is \(PFP/\alpha\), and its spectrum is in \([0,M']\)
since \(C\) is a contraction. Its squared Hilbert–Schmidt deviation from
\(P\), divided by \(D\), is at most \(v=(M-1)/q\): compressing
\(F/\alpha-I\) cannot increase that norm. Thus the actual-versus-formal
vector error on this part of a promised purification is at most
\(\sqrt{3v}\). On the complement the actual vector has norm \(\sqrt f\),
where \(f=\operatorname{Tr}(I-P)/D\le(2^r-1)2^{-t}\) by a union bound
over null row combinations. The formal vector there has squared norm at
most \(f+\sqrt{fv}\), by trace Cauchy–Schwarz applied to \(F/\alpha-I\).
Adding the three norm bounds and choosing \(q\ge c M/\delta^2\) for a
sufficiently large absolute constant gives trace error at most \(\delta\)
including a reserved synthesis margin. The signed fusion is unchanged.
This uses the same asymptotic copies and polynomial scratch as §15.

The bounded reference in `experiments/kernel_prefilter.py` checks the
compression, rejected weight and calibration; its dense matrices are not
the proposed large-instance implementation. This construction extends the
binary kernel idea of §§12,14; it does not establish historical priority.

## 19. Erasing a known translation label: a single-exponential recursion

**Theorem (11 December 2026, AI-assisted internal derivation).** In the
supplied-state model of §1 there is a uniform bounded-error decision and
recovery algorithm with at most
\[
 (3\sqrt3/2)^{m+o(m)}=\exp(O(m))
\]
elementary gates and \(\exp((\log(m+2))^{O(1)})\) supplied copies and
retained qubits. The base is an **upper** bound, not an optimality claim
or a hardware estimate. In particular, one can convert away a symmetric
factor \(S_b\) in \(\exp(O(b))\operatorname{poly}(a,\log(1/\delta))\)
gates, independent of any search over a spectator shift in \(S_a\).
This section uses the restriction, lifting, formal fusion, and recovery
lemmas of §§13,15,16. It does **not** assume the claimed runtime for a
same-size recursive call.

### 19.1 A different way to implement the subset stack

The expensive step in §15 was not testing a given subset. It was making
the coherent sum of all successful tests large enough. Here we produce
that sum by a group average instead. A second decoder is needed because
the summation index must be **erased without measuring it**. The index
is a translation introduced by our circuit, not either hidden shift in
the input.

Write \(K=S_b^2,\ L=L_B\le K,\ M=|L|\), and let
\(D_g|x\rangle=|xg\rangle\) for \(x\in K,\ g\in L\). For each
candidate \(g\), introduce one mask bit per input pair and set
\[
 V_g|x_1,\ldots,x_t\rangle
 =2^{-t/2}\sum_{J\subseteq[t]} |J\rangle D_g^J|x_1,\ldots,x_t\rangle ,
 \qquad D_g^J=\bigotimes_{i=1}^t D_g^{1[i\in J]} .
\]
Prepare a uniform tag \(g\in L\) and apply \(V_g\) controlled by the tag.
Both steps take polynomial cost in \(b,t\). For instance, uniform
equal-parity permutation pairs are bijective with an arbitrary first
permutation and a uniformly even second one, correcting the second
parity by a fixed transposition as needed. Uniform even permutations
can be prepared by multiplying a uniform permutation by the fixed
transposition precisely when odd, and erasing the independent fair parity bit
with a Hadamard. Use a reversible bijection, without a record of the
chosen pair. Degrees \(b\le2\) also have the direct earlier circuits.

If the tag could be reset to zero, the resulting **formal**, unsigned
sum would be
\[
 Z=M^{-1/2}\sum_{g\in L}V_g
   =\sqrt{M/2^t}\sum_{J\subseteq[t]} |J\rangle\Pi_J,\qquad
 \Pi_\varnothing=I .
\]
This follows by averaging right translations (§15.2); it is not an
identity asserting \(Z\) is an isometry. Let \(W_0\) denote the *nonempty*
unsigned stack with coefficient \(\sqrt{M/(2^t-1)}\). Its output has
unit norm on any purification \(\psi\) of a promised parent block,
since the \(K^t\) marginal is maximally mixed. Different masks are
orthogonal, so, writing \(p=2^{-t}\),
\[
 \|(Z-W_0)\psi\|^2=Mp+(1-\sqrt{1-p})^2\le(M+1)p.
\]
This accounts for the empty mask; it must not be assigned a free success.

### 19.2 How to erase the tag without knowing the input shifts

Condition on a **fixed** tag \(g\) for the purpose of analysis. On the
mask and \(K\)-data alone the state after \(V_g\) is a tensor product
of \(t\) standard mixed translation states, each a uniform mixture over
\(x\in K\) of \((|0,x\rangle+|1,xg\rangle)/\sqrt2\). This holds for
every original hidden shift and on null inputs, because their reduced
data were exactly \(I/|K|^t\). No true measurement of the tag, original
shift, or data is made. Standard hidden-shift states and their relation
to the wreath-product *oracle* model are discussed in Childs–Wocjan
[25, §§2–3]; we need the following explicit **state** reduction.

Embed \(K\) as the two-block subgroup of \(S_{2b}\). Append independent
uniform left-coset coordinates and reversibly relabel each group element
with its ambient permutation. For example, the image set of the first
block determines the coset; use the representative ordered within each
block. Coset label and subgroup element together biject onto the ambient
group. Thus the reduced state is a translation state with uniform
ambient \(x\). Purifications of the mixed coset coordinates may be
retained but **no which-branch copy of the subgroup element** may be left
behind. All changes of coordinates have polynomial reversible cost.

Take two independent such states and compute the XOR of their mask bits.
On odd parity, which has probability \(1/2\), eliminate the redundant
bit reversibly. Conditional on the original \(x,y\), the state is
\[
 (|0,x,yg\rangle+|1,xg,y\rangle)/\sqrt2 .
\]
The base pair \((x,yg)\) is uniform, and right multiplication by the
wreath involution \(h_g=(g,g^{-1},1)\) takes it, with flip zero, to the
second branch. This is **exactly** one supplied hidden wreath state for
degree \(2b\); even \(g=e\) corresponds to a nontrivial flip. If a
recovery circuit needs \(k\) copies, take \(O(k+\log(1/\eta))\)
independent pairs, compute their parity flags, and route the first \(k\)
odd pairs to the decoder, with a fallback on shortage. A binomial tail
makes the shortage probability at most \(\eta/2\). Conditioning on the
flag list leaves independent correct states in the selected registers.
Flags, unused pairs, and routing and decision records are all retained.
This is a fixed reversible circuit, not postselection of an event of
probability \(2^{-k}\).

Run §16.4 recovery at degree \(2b\) to error \(\eta/2\), including its
internal confidence boosts. Let \(D\) denote this entire unitary
preprocessing and recovery, with prediction in a known output register.
On each fixed branch it predicts \(g\) except with probability \(\eta\).
**It does not read the original tag.** Encode the predicted permutation
in the same binary code as the tag, XOR it into that tag, and apply
\(D^\dagger\) on the other registers. (Handle a nonmatching/invalid
prediction by any fixed code.) On the correctly predicted subspace this
acts just like XOR by \(g\). On the error subspace the difference of the
two unitaries has norm at most 2. Thus on a fixed branch of a promised
purification the vector error from erasure is at most \(2\sqrt\eta\).
This comparison holds even if all original \(A\) and reference registers
are retained: the error probability only uses the stated marginal.
By the triangle inequality over the \(M\) branches, the actual vector
differs from \(|0\rangle Z\psi\) (with restored reference ancillas) by
at most \(2\sqrt{M\eta}\). We explicitly pay this interference loss.

Take \(\eta\le\delta^2/(64M)\) and
\(2^t\ge16(M+1)/\delta^2\), increasing \(t\) also to supply all training
pairs. The two vector errors sum to at most \(\delta/2\). Compare with
the normalized \(W_0\psi\), **not** with a normalized version of \(Z\psi\).
On nonempty masks resolve the sign of \(U_e^{\otimes J}\) coherently;
on the image of \(\Pi_J\) this gives exactly the two projectors of §15.
Apply the same selected fusion and known sign correction as §15.3, using
a fresh known null output on the empty mask. Contractivity gives the
promised-output trace error, with a margin for compilation. Registers
not used by the subsequent decoder remain in the reversible dilation.
Nothing here learns the actual spectator or discarded shift. In contrast
to §16.4's circular suggestion to recover the original discarded shift,
the embedded search now has degree **\(2b\)** independent of the
spectator. No reflection about, or preparation inverse for, the original
mixed states is needed.

### 19.3 Closing the recursion without a hidden copy cost

Fix the original degree \(m\). Throughout this execution, including **all
recovery subcalls**, use the same cutoff
\[
 x_0=\max(6,\lfloor m/\lceil\log_2(m+1)\rceil^2\rfloor).
\]
Below or at \(x_0\), use the §8 candidate test, with polynomially many
copies and \(\sqrt{x_0!}\operatorname{poly}(m)=\exp(o(m))\) gates.
Above it take \(b=\lfloor n/3\rfloor,\ a=n-b,\ I_n=\binom nb\).
Restrict to each candidate batch in superposition (§13), run the
eraser to supply the decision circuit at degree \(a\), and lift its
acceptance effect using §13.2. Its other recursive need is the recovery
circuit at degree \(2b\). Both degrees are strictly smaller than \(n\).
Small degrees in the stabilizer chain may run cheaper decoders; the
estimates below use maxima over all degrees up to the relevant child
bound. Batch labels, candidate membership arithmetic and stabilizer
representatives are generated reversibly, not loaded from exponential
tables.

For clarity let \(T_j,F_j\) denote constant-error decision resource
envelopes for degrees at most \(j\), with the fixed cutoff. A call to
recovery at degree \(j\) and failure \(\eta\) uses at most
\(\operatorname{poly}(m,1+\log(1/\eta))\) constant-error decision
calls on disjoint inputs of degrees at most \(j\): §16.4 tries at
most \(O(j^2)\) cosets, and repeated decision with majority reduces each
error to \(O(\eta/j^2)\). Coherent classical control changes the tested
representative, not the size of the circuit at that step. If one wants
fixed-degree decision registers, embed each smaller stabilizer in
\(S_j\) and append independent mixed left-coset coordinates to its two
permutation registers, as in §16.4. This preserves both the hidden
and null promises and never calls a decision circuit above degree \(j\).

At an internal node, boost the child decision by \(k_n=O(1+\log I_n)\)
fresh runs. As in §15.5, set the local trace error
\(\delta=c/(I_n k_n T_a)\) for a sufficiently small constant \(c\).
On each fixed batch label the \(k_nT_a\) converter blocks are disjoint;
their errors add. The lifting proof uses the *actual* unitary and its
inverse thereafter. The eraser needs only
\(\log(1/\eta)=O(m\log(m+2)+\log T_a)\) bits of confidence in recovery.
For some fixed polynomial \(P=\operatorname{poly}(m,1+\log T_a,
1+\log T_{2b})\), a degree-\(n\) node therefore uses at most
\[
 T_{\rm node}\le P\,T_aT_{2b}.
\]
In particular there is **no** \(\sqrt{I_n}\) in the copy recurrence:
Grover reuses the input. There **is** a product of the two child copy
counts. Ignoring this product, or naively recursing to degree one, would
not prove the bound below.

Both children \(j\) obey \(j-2\le(2/3)(n-2)\). Thus the height
\(h\) above the cutoff is \(O(\log\log(m+2))\). For the maximum
log-copy count \(s_i\) on nodes of height at most \(i\), the displayed
recurrence gives \(s_0=O(\log(m+2))\) and
\(s_i\le 2s_{i-1}+O(\log(m+2)+\log(1+s_{i-1}))\).
In particular \(s_h=(\log(m+2))^{O(1)}\). This also bounds the log
of every local training-block length. Write \(Q_m=\exp(\log^{O(1)}(m+2))\)
for an upper envelope on copy counts and fixed polynomial overheads in
these lengths, including group arithmetic, sorting, and routing. It
does **not** absorb a child gate count.

One reversible batch verifier costs at most \(Q_m(1+F_a+F_{2b})\)
gates. In particular it pays for a recovery computation and its inverse
for each needed child state; it does not nest an execution of \(F_a\)
inside each gate of \(F_{2b}\), or conversely. Lifting pays the outer
\(O(\sqrt{I_n})\) multiplier. Consequently unrolling gates along a
maximum-cost path charges
\[
 \sqrt{x_0!}\;(3Q_m)^{O(h+1)}
 \prod_{n\ {\rm internal\ on\ path}}\sqrt{\binom n{\lfloor n/3\rfloor}} .
\]
The same bound applies to the monotone envelopes by allowing each
successive degree to be *at most* the relevant child degree.
The exact binomial bound \(\binom n{\lfloor n/3\rfloor}^3\le(27/4)^n\)
follows from one term of the binomial distribution with probability
\(1/3\). The sum of internal degrees on any path is at most
\(3(m-2)+2h\). All non-index factors have logarithm \(o(m)\).
This gives the stated \((3\sqrt3/2)^{m+o(m)}\) bound. Applying the
stabilizer search at the top costs only an additional polynomial.

For space, keep all fresh data, training environments and outcomes from
one verifier. The counts multiplying **either** child workspace, plus
new local workspace, are at most \(Q_m\), since each trial, vote and
recovery uses at most polynomially many operations on the retained
data per sample other than the named child calls. Long amplitude-
amplification loops reuse the same registers (§15.5). Thus maximum
space is at most \((3Q_m)^{O(h+1)}\operatorname{poly}(m)\), still
quasipolynomial. All ideal operations here have known descriptions.
Use the §15.5 global finite-gate budget with a coarse
\(\exp(Cm^2)\) occurrence envelope and \(O(m^2)\) bits of precision.
Compile the complete constant-error circuit with slack, reversing the
compiled gates exactly on inverse calls. Computing the integer schedules
bottom-up and streaming the gate descriptions costs at most polynomial
overhead per local instruction in register widths and counters; those
overheads fit \(Q_m\). In particular the coefficient of \(m\) above is
not an estimate that treats arbitrary block-diagonal unitaries as gates.

**Standalone local corollary.** Now use the *proved* degree-\(2b\)
recovery bound in §19.2, with its own top-degree cutoff. Boost for
\(\eta=O(\delta^2/M)\) using independent runs. The converter's copies
are quasipolynomial in \(b+2\) times a polynomial in
\(1+\log(1/\delta)\); its gates are
\((3\sqrt3/2)^{2b+o(b)}\operatorname{poly}(a,1+\log(1/\delta))\).
This corollary is not assumed in the proof of the global recursion.

**Scope and checks.** This is an analytic circuit construction for the
order-two supplied-state promise, not a full compiled large-instance
decoder, a polynomial-time algorithm, or a general graph-isomorphism
speedup. The small dense binary erasure test compares the actual vector
map with the unnormalized all-mask sum; the nonabelian pairing check
exhausts both branch directions for all 216 triples in \(S_3\).
For one and two translation states over \(S_3\), an additional dense
test implements a noisy pretty-good decoder and its inverse and checks
the residual tag against the branch error bound. This tests the erasure
step, not an entire recursive instance. The factorial barrier of §16.1
does not apply: the eraser does not amplify a reweighted subset test.
The cutoff tests compare exact stripped path products with explicit
enumeration and an integer entropy bound. See
`experiments/shift_eraser.py` and `experiments/capped_recursion.py`.
These checks do not establish the theorem for all degrees or certify
priority. The unresolved journal-version comparison in §17 still applies.

The [one-bit detector follow-up](one-bit-detector.md) investigates
polynomial-time measurements directly. It does not change the §19 bound.

## Sources

1. Beigi and König, *Simplified instantaneous non-local quantum computation
   with applications to position-based cryptography*, Appendix A,
   Lemma A.3. https://arxiv.org/pdf/1101.1065
2. Quek and Rebentrost, *Fast algorithm for quantum polar decomposition,
   pretty-good measurements, and the Procrustes problem*.
   https://arxiv.org/pdf/2106.07634
3. Gilyén, Lloyd, Marvian, Quek, and Wilde, *Quantum algorithm for Petz
   recovery channels and pretty good measurements*, Theorem 1 and the
   PGM application. https://arxiv.org/pdf/2006.16924
4. Moore and Russell, *For Distinguishing Conjugate Hidden Subgroups the
   Pretty Good Measurement is as Good as it Gets*, one-copy and
   Gelfand-pair multicopy results. https://arxiv.org/pdf/quant-ph/0501177
5. Queffélec and Zarouf, *On Bernstein's inequality for polynomials*,
   trigonometric Bernstein inequality. https://arxiv.org/abs/1903.10801
6. Bacon, Chuang, and Harrow, *Efficient Quantum Circuits for Schur and
   Clebsch-Gordan Transforms*, generalized phase estimation, pp. 3–4.
   https://arxiv.org/pdf/quant-ph/0407082
7. Moore and Russell, *Explicit multiregister measurements for hidden
   subgroup problems*, subset projectors and their combined span.
   https://arxiv.org/pdf/quant-ph/0504067
8. Wills, Hsieh, and Strelchuk, *Efficient Algorithms for All Port-Based
   Teleportation Protocols*, PRX Quantum 5, 030354 (2024).
   https://doi.org/10.1103/PRXQuantum.5.030354
9. Boyer, Brassard, Høyer, and Tapp, *Tight bounds on quantum searching*,
   randomized iteration counts for unknown success amplitude.
   https://arxiv.org/abs/quant-ph/9605034
10. Childs, Harrow, and Wocjan, *Weak Fourier-Schur sampling, the hidden
    subgroup problem, and the quantum collision problem*, Corollary 4.
    https://arxiv.org/pdf/quant-ph/0609110
11. Bacon, *How a Clebsch-Gordan Transform Helps to Solve the Heisenberg
    Hidden Subgroup Problem*, symmetry reduction and multiplicity-space
    measurement, Sections 5 and 7. https://arxiv.org/pdf/quant-ph/0612107
12. Rötteler and Beth, *Polynomial-Time Solution to the Hidden Subgroup
    Problem for a Class of non-abelian Groups*, §4.1 and §7, the
    elementary-binary wreath-product family.
    https://arxiv.org/pdf/quant-ph/9812070
13. Bacon, Childs, and van Dam, *Optimal measurements for the dihedral
    hidden subgroup problem*, §8, coherent uniform subset-sum fibers.
    https://arxiv.org/pdf/quant-ph/0501044
14. Dixon, *The Fitting subgroup of a linear solvable group*, Theorem 3,
    maximal orders of solvable permutation groups.
    https://doi.org/10.1017/S1446788700004353
15. Alagic, Moore, and Russell, *Quantum Algorithms for Simon's Problem
    Over General Groups*, accessible preprint §§3.1–3.3 and §4,
    https://arxiv.org/pdf/quant-ph/0603251 . Published as *Quantum
    algorithms for Simon's problem over nonabelian groups*,
    ACM Transactions on Algorithms 6(1), Article 19 (2009),
    https://doi.org/10.1145/1644015.1644034 . The journal abstract gives
    the improved fixed-base exponent; its full proof remains inaccessible
    in the 2 December review. See `amr-journal-audit.md` for the exact
    version comparison and unresolved growing-base dependence.
16. Babai, *Graph Isomorphism in Quasipolynomial Time*, explicit graph
    and string-isomorphism input model.
    https://arxiv.org/abs/1512.03547
    See also the author's corrected May 2017 manuscript:
    https://people.cs.uchicago.edu/~laci/17groups/version2.1.pdf .
    Its abstract and the author's correction announcement were verified;
    the full corrected proof was not reviewed in this checkpoint.
17. Imran and Ivanyos, *Zero sum subsequences and hidden subgroups*,
    Quantum Information Processing 23, 14 (2024), §2.4 and Lemma 2.
    https://doi.org/10.1007/s11128-023-04228-2
18. Fenner and Zhang, *The central nature of the Hidden Subgroup problem*,
    Theorem 4.6, stabilizer-chain decision/search reduction with
    hiding-function access. https://arxiv.org/pdf/cs/0610086
19. Dawson and Nielsen, *The Solovay–Kitaev algorithm*, efficient classical
    finite-gate compilation with polylogarithmic precision overhead.
    https://arxiv.org/abs/quant-ph/0505030
20. Ettinger, Høyer, and Knill, *Hidden Subgroup States are Almost
    Orthogonal*, Theorem 1 and §2, sequential candidate tests.
    https://arxiv.org/pdf/quant-ph/9901034
21. Nagaj, Wocjan, and Zhang, *Fast Amplification of QMA*, §2.3,
    amplification using known subspace reflections.
    https://arxiv.org/pdf/0904.1549
22. Hallgren, Moore, Rötteler, Russell, and Sen, *Limitations of quantum
    coset states for graph isomorphism*, Definition 1 and Corollary 6.
    https://www.cse.psu.edu/~sjh26/multireg.pdf
23. Moore, Russell, and Śniady, *On the impossibility of a quantum sieve
    algorithm for graph isomorphism: unconditional results*, §3 and
    Theorem 10. https://arxiv.org/pdf/quant-ph/0612089
24. `Jaspersands/qsearch`, informal public research notes,
    `coset_hidden_involution_binary_identification_self_reduction.json`,
    inspected at commit `cfcbef38aedf4827b773100a189bb2219c96b566`.
    This is not a peer-reviewed source or an implemented fast detector.
    https://github.com/Jaspersands/qsearch/blob/cfcbef38aedf4827b773100a189bb2219c96b566/research/representation/coset_hidden_involution_binary_identification_self_reduction.json
25. Childs and Wocjan, *On the quantum hardness of solving isomorphism
    problems as nonabelian hidden shift problems*, §§2–4 (standard shift
    states, oracle vs. state reductions, subgroup coset padding).
    https://arxiv.org/pdf/quant-ph/0510185
