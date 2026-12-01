# Pretty good measurement for the graph isomorphism hidden subgroup family

Research checkpoint, 1 December 2026. This is a separate investigation from
the full-QFT theorem in `paper.tex`; that manuscript is unchanged.

## Outcome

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
`experiments/amplification_lower_bound_probe.py` and [5].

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

The companion `experiments/gi_pgm_probe.py` is a dense small-instance
algebra verifier, **not** an efficient quantum implementation. It works
in full Fourier block decompositions, retaining their regular
multiplicities, rather than treating sampled blocks as the whole state.
Dimension limits must reject an incomplete calculation rather than
silently report it as a total success probability.
All matrix arithmetic is floating point; full sector coverage is not a
claim of exact arithmetic or a certified numerical spectral gap.

Tests in `tests/test_gi_pgm_probe.py` check group conventions, projector
identities, trace moments, the analytic bounds, and agreement with an
independent regular-representation calculation at small sizes. Numerical
inverse square roots are restricted to their detected support; numerical
rank thresholds and residuals must accompany the output.

The archived run in [`data/gi_pgm_audit.json`](data/gi_pgm_audit.json)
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

To reproduce this table and run the focused checks:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python experiments/gi_pgm_probe.py --m 3 --copies 1 2 3 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/pytest -q tests/test_gi_pgm_probe.py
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
