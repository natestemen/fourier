# A genuinely joint signal from interfering subset tests

Research checkpoint, 12 December 2026. This is an explicit polynomial-gate
measurement with no block-destination guess. It has a strictly positive
hidden-versus-null gap, even though choosing the same subset tests
*classically* has zero gap. The exact calculation below shows why this
is **not** the inverse-polynomial detector we need.

## The circuit and its gap

Write \(N=m!\), \(G=S_m\wr C_2\), \(d=2N^2\), \(H=\{e,h_s\}\).
Use the right regular representation \(R_k|x\rangle=|xk^{-1}\rangle\);
the inverse makes this a representation and changes nothing for \(h_s\).
Define \(C=N^{-1}\sum_s R_{h_s}\) on one register and \(B=\operatorname{sign}(C)\),
where the sign at zero is **zero**. This is not accessed by applying
a polynomial to a black-box normalized matrix. Use the
[explicit Fourier circuit](gi-gauge-pinching.md): in active coordinates
perform \(S_m\) QFTs, flag agreement of the two representation labels,
apply flip \(X\) and swap the two left matrix indices in the equal sectors,
and undo the changes of basis. The clean successful branch is exactly
\(B\); the zero sector is a flagged failure. This uncomputes all
scratch except the common success flag.

For a nonempty subset \(I\) of input copies, let \(B_I\) replace each
right translation in \(B\) by the **same translation on all positions
of \(I\)**. This does not mean taking a tensor power of \(B\).
To implement it, in ordinary wreath coordinates use one selected
\(x_a\) as anchor, and store \(x_j x_a^{-1}\) for other selected
registers. Simultaneous right translation changes only \(x_a\).
Apply the single-register Fourier filter there and reverse the coordinate
change. Group arithmetic remains polynomial even for a coherent mask.

Prepare a uniform superposition of \(L\) distinct nonempty masks.
Apply their controlled filters, undo mask preparation, and accept only
if the mask returns to its starting state **and** the filter succeeds.
There is no free postselection: both heralds count in the acceptance
probabilities. For a concrete exponential family with cheap preparation
take one position from each of \(t/2\) disjoint pairs of positions;
then \(L=2^{t/2}\). The accepted data operator is
\(M=L^{-1}\sum_I B_I\), so the effect is \(M^\dagger M\).

Let \(d_\lambda\) denote the dimensions of the irreducible
representations of \(S_m\), and put
\[
 w=\frac{\sum_\lambda d_\lambda^4}{N^2},\qquad
 b=\frac{\sum_\lambda d_\lambda^3}{N^2}.
\]
For every fixed \(s\), the **unconditional** probabilities are
\[
       p_{\rm null}=w/L,\qquad
       p_{\rm hidden}=w/L+(1-1/L)b^2 .
\]
The gap is \((m!)^{-1+o(1)}\) for \(L\ge2\), not inverse polynomial.
Here \(b\le1/\sqrt N\), and \(b\ge1/\sqrt{N p(m)}\) where \(p(m)\)
is the partition count. Polynomial gate count refers to implementing one
trial, not to resolving this tiny gap by repetition. Synthesis to
\(O(m\log m+t)\) bits suffices even for these small signals when \(t\)
is polynomial.

**Reason.** Expand any group-algebra filter \(D=\sum_k d_k R_k\).
One copy has expectation \(d_e+d_{h_s}\) under hidden and \(d_e\)
under null: traces of the regular action vanish off the identity.
For distinct nonempty masks \(I,J\), the two-filter expectation
*factorizes*, even for overlapping or nested masks. A translation
\(k\) on \(I\) and \(l\) on \(J\) must satisfy the relevant conditions
\(k\in H,\ l\in H,\ k^{-1}l\in H\) on positions of the three types
\(I\setminus J,J\setminus I,I\cap J\), respectively (up to inversion).
At least two types are present. Any two conditions force \(k,l\in H\);
the converse holds as well. Under null take \(H=\{e\}\).
For equal masks the expectation is the ordinary one-copy expectation
of the product instead.

For \(B\) the identity coefficient is zero, and the coefficient at
each \(h_s\) equals \(d^{-1}\operatorname{Tr}|C|=b\): conjugacy makes
this coefficient constant, and the equal-sector action has singular
value \(1/d_\lambda\) on the two flip copies of each \(d_\lambda^4\)
sector. \(B^2\) projects onto those sectors; its one-copy expectation
is \(w\) under *both* hypotheses (it has no flip-changing term).
Summing the \(L\) diagonal and \(L(L-1)\) off-diagonal terms proves the
formulas. Discarding the mask without interfering yields only the
diagonal terms and gap exactly zero. In the nonabelian example \(m=3\)
with the three two-position masks of three copies, the coherent gap is
\(25/486\); the incoherent gap is zero.

## Can choosing a better filter or mask readout fix this?

Here is a bound for **one layer** of this construction. For each
distinct nonempty \(I\), allow an arbitrary contraction \(D_I\) in the
single-register right group algebra. Its simultaneous version acts on
\(I\). The coefficients and masks can be chosen nonuniformly; the
bound does not rely on an efficient description. Prepare amplitudes
\(\alpha_I\), apply the controlled filters and use **any accepting effect
on the mask on their common clean success branch**, without inspecting
residual data. A failure is rejected. The mean absolute acceptance gap
over a uniform secret is at most \(5/\sqrt N\). In particular exponential
width of the mask superposition cannot by itself give a uniform
inverse-polynomial advantage in this architecture.

For a proof put \(p_I=|\alpha_I|^2\),
\(\mu_I(s)=\operatorname{Tr}\rho_sD_I\),
\(\eta_I(s)=\operatorname{Tr}\rho_sD_I^\dagger D_I\), and
\(v_s(I)=\alpha_I\mu_I(s)\); use subscript 0 for the null hypothesis.
By the off-diagonal factorization, the subnormalized success-branch
mask density matrix is
\[
 |v_s\rangle\langle v_s|
   +\operatorname{diag}\!\left(p_I[\eta_I(s)-|\mu_I(s)|^2]\right).
\]
Regular translations are orthonormal in normalized Hilbert–Schmidt
inner product. The sum of squared coefficients of a contraction is
at most one, including for \(D_I^\dagger D_I\). The \(h_s\) are \(N\)
distinct coefficients. Consequently
\(\mathbb E_s\|v_s-v_0\|^2\le1/N\), and
\(\mathbb E_s\sum_I p_I|\eta_I(s)-\eta_I(0)|\le1/\sqrt N\).
Both vectors have norm at most one. The rank-one difference thus has
expected trace norm at most \(2/\sqrt N\), as does its diagonal.
The triangle inequality gives \(5/\sqrt N\) for the trace norm of
the difference of the subnormalized mask states. This also bounds the
gap for any allowed mask effect; no conditioning on a rare success
event is allowed in quoting this bound.

**Even keeping all filter flags.** The same \(5/\sqrt N\) bound on mean
absolute gap holds if each mask \(I\) instead uses its own isometry
\(\sum_a |a\rangle D_{I,a}^{[I]}\), every \(D_{I,a}\) in the same
single-register right group algebra before lifting to \(I\), and
\(\sum_a D_{I,a}^\dagger D_{I,a}=I_{\rm data}\).
All flag amplitudes, including failure, can be coherently retained and
jointly measured with the mask; only the original data are traced out.
This is a structural assumption on **all** retained Kraus coefficients,
not something automatically satisfied by an arbitrary implementation
that happens to have the same accepting effect.

To verify it, form a vector on mask and flag with components
\(v_s(I,a)=\alpha_I\operatorname{Tr}(\rho_sD_{I,a})\), and likewise
\(v_0\). Both norms are at most one, by Cauchy–Schwarz in the input
state and the isometry relation. Parseval, now summed over the flags,
still yields \(\mathbb E_s\|v_s-v_0\|^2\le1/N\).
The off-diagonal **mask blocks** of the flag state are exactly those of
\(|v_s\rangle\langle v_s|\) by the two-mask factorization, including
off-diagonal flag entries. Removing the diagonal mask blocks from a
Hermitian operator increases its trace norm by at most a factor two
(triangle inequality and pinching). Thus this part of the change costs
at most \(4/\sqrt N\) in expected trace norm. For any *fixed final
accepting effect*, its diagonal mask blocks are flag effects. Pulling one
back through the corresponding single-register isometry gives an ordinary
one-copy effect \(F_I\) of norm at most one in the right group algebra.
Its acceptance difference is precisely its coefficient at \(h_s\);
the mean absolute value is at most \(1/\sqrt N\) by Parseval. Weighting
by \(p_I\) proves the claimed bound. This last step bounds probabilities
for a common readout, not the trace norm of each candidate's diagonal
flag state.

**Boundary.** This does not restrict a joint readout of the remaining
permutation data, coherent right-index operations which do not have this
group-algebra form, multiple interacting layers, or masks computed from
the unknown data. Those distinctions matter: the Fourier representation
labels can be preserved while nontrivial information remains in their
matrix indices. The next target is for that retained information to bias
the [one-edge score](gi-point-detector.md#which-signal-should-a-circuit-optimize).

[Reference calculation](experiments/gi_antichain_signal.py) and
[tests](tests/test_gi_antichain_signal.py): direct tensor squaring at
\(m=2\), full nonabelian coefficient contraction at \(m=3\), overlapping
and nested masks, and the zero-gap incoherent control. Dense sign
diagonalization in this numerical reference checks, but is not used to
justify, the polynomial-size Fourier implementation.
