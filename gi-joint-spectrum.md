# Which joint measurements can see a hidden swap?

Research checkpoint, 12 December 2026. We tried to detect a hidden swap by
comparing the permutation registers across many copies while keeping every
flip qubit. The signed-swap circuit below works but has a factorially small
gap. Two bounds show why enlarging the allowed comparisons does not suffice.
Neither bound applies to an arbitrary polynomial-size quantum circuit.

## Setup: use the ordinary coordinates

Let \(N=m!\) and \(R_s|a\rangle=|as\rangle\) on an \(N\)-dimensional
permutation register. Write a wreath register as \(|c,a,b\rangle\), where
\(c\) is the flip; **do not** swap the data registers when \(c=1\).
The null state is \(\tau=I/D\), \(D=2N^2\). The hidden state is
\[
 \rho_s=(I+H_s)/D,\qquad
 H_s=|1\rangle\langle0|\otimes R_s\otimes R_s^\dagger
     +|0\rangle\langle1|\otimes R_s^\dagger\otimes R_s .
\]
The same unknown \(s\) is used on every copy. The *acceptance gap* of
an effect \(0\le M\le I\) is
\(|\operatorname{Tr}M(\rho_s^{\otimes t}-\tau^{\otimes t})|\);
equal-prior success above one half is half that gap.

**An actual test.** Measure \(X\) on the flip times the swap \(S\) of
the two ordinary data registers and accept on \(+1\). One controlled
register swap and flip suffice (cost polynomial in \(m\)). The gap is
\(1/(2N)\) for every \(s\), since
\(\operatorname{Tr}[S(A\otimes B)]=\operatorname{Tr}(AB)\).

## A common-basis obstruction

Suppose the final effect is unchanged when **the same** \(U\in U(N)\)
acts on all \(2t\) data registers, with identity on the flips. Arbitrary
joint processing of the flips and coherently controlled reroutings of all
data registers are allowed. This is more general than observing the
permutation symmetry of whole copies (the weak-Schur rank test discussed
in [§10](gi-pgm-note.md#10-current-implementation-target-and-validation)).

For nonidentity \(s\), \(R_s\) has trace zero. At one copy, averaging
\(R_s\otimes R_s^\dagger\) over this common basis change gives
\((NS-I)/(N^2-1)\): the average lies in the span of \(I,S\), and its
traces against these operators are 0 and \(N\). It has eigenvalues
\(1/(N+1),-1/(N-1)\) on the symmetric and antisymmetric spaces
respectively, hence trace norm \(N\). The trace distance of the averaged
hidden state from null is therefore \(1/(2N)\). The signed-swap test
attains the optimum in this class at one copy.

For many copies it suffices to average over **fewer** basis changes:
diagonalize \(R_s\), then shuffle its eigenvalues by one uniform random
permutation reused on every register and copy. In that basis let \(z_i\)
be the shuffled phases. The resulting one-copy state, conditional on
the shuffle, has two independent uniform data labels \(a,b\) and the
pure flip \((|0\rangle+z_a\overline z_b|1\rangle)/\sqrt2\).
Write this state as \(\rho_z\), and let
\(\sigma_t=\mathbb E_z\rho_z^{\otimes t}\).
Invariance means the original acceptance gap is unchanged by this
averaging; the hidden basis and labels are not made available to the
actual circuit.

For independent shuffles \(z,z'\), put
\(q=N^{-1}\sum_i\overline z_i z'_i\).
Multiplying the conditional two-dimensional flip densities and averaging
over \(a,b\) gives \(D\operatorname{Tr}(\rho_z\rho_{z'})=1+|q|^2\).
Independence **conditional on a shared shuffle** therefore gives the exact
second moment
\[
 \chi^2:=D^t\operatorname{Tr}(\sigma_t-\tau^{\otimes t})^2
     =\mathbb E(1+|q|^2)^t-1 .
\]
Every gap is at most \(\sqrt{\chi^2}/2\) by Cauchy–Schwarz.
We may fix \(z\) and shuffle \(z'\); \(\mathbb E q=0\) because
\(\operatorname{Tr}R_s=0\). Expose the images of this permutation one
by one. Swapping two remaining images couples the conditional completions
and changes \(q\) by at most \(4/N\), also bounding each real or
imaginary Doob martingale increment. Azuma's inequality for these two
parts and a union bound give
\(\Pr(|q|\ge u)\le4e^{-Nu^2/64}\). Integrating this tail gives, for
\(0<t<N/64\),
\[
 \chi^2\le \mathbb E e^{t|q|^2}-1\le\frac{4t}{N/64-t}.
\]
Thus even a constant gap in this class requires \(\Omega(N)\) copies;
an inverse-polynomial gap in \(m\) requires \(N/\operatorname{poly}(m)\)
copies. The case \(s=e\) is deliberately excluded: then the flip is
already \(|+\rangle\). A worst-case supplied-state detector must handle
the other shifts as well.

## Keeping the Fourier sectors and left indices

Now require invariance only under common unitaries in the **right
regular group algebra**, a smaller symmetry and therefore a *larger*
measurement class. In the decomposition of the regular representation,
one data register consists of blocks
\(\mathbb C^{d_\lambda}_{\rm left}\otimes
\mathbb C^{d_\lambda}_{\rm right}\).
The permitted basis changes are independent \(U(d_\lambda)\)'s on the
right indices, used identically on all data registers. In particular
the class can read sector labels and perform arbitrary operations on
their left indices within a sector, use known left group translations,
and route whole data registers depending on the flips. This is not
a restriction on a circuit merely for using a QFT: a circuit that acts
on specific right-index directions can violate the symmetry.

Diagonalize each right block of \(R_s\), then shuffle its \(d_\lambda\)
eigenvalues independently **within** that block. Each phase occurs
with left multiplicity \(d_\lambda\), so the same second-moment identity
holds with
\[
 q=\frac1N\sum_\lambda d_\lambda\sum_{j=1}^{d_\lambda}
                    \overline z_{\lambda j}z'_{\lambda j},\qquad
 \mu:=\mathbb E q=\frac1N\sum_\lambda|\chi_\lambda(s)|^2
      =\frac{|C_{S_m}(s)|}{N}.
\]
The last equality is character column orthogonality; \(C_{S_m}(s)\)
is the group of permutations commuting with \(s\).
For a single exposure in block \(\lambda\), the increment bound is now
\(4d_\lambda/N\). The sum of the squared bounds is at most
\(16\sum_\lambda d_\lambda^3/N^2\le16/\sqrt N\), since
\(\sum d_\lambda^2=N\). The previous argument gives
\(\Pr(|q-\mu|\ge u)\le4e^{-\sqrt N u^2/64}\); in particular
\[
 \chi^2\le e^{2t\mu^2}
  \left(1+\frac{8t}{\sqrt N/64-2t}\right)-1
  \qquad(2t<\sqrt N/64).
\]
Here we used \(|q|^2\le2\mu^2+2|q-\mu|^2\). Choose an \(m\)-cycle
as the hard hidden shift: \(\mu=m/N\), since only its powers commute
with it. Consequently for polynomially many copies in \(m\), every
effect in this larger class still has smaller than inverse-polynomial
gap on that shift. This hard instance suffices for the uniform guarantee;
we do not assert the same bound for all conjugacy classes.

**Scope.** Joint measurements that resolve and mix the actual right
permutation representation are not ruled out. Nor is this a lower bound
on all circuits with few gates or on cleartext graph isomorphism. It
identifies which symmetry a detector has to break, not how to break it
with inverse-polynomial signal.

**Checks.** [Reference calculation](experiments/gi_joint_spectrum.py)
and [tests](tests/test_gi_joint_spectrum.py) compare exact sign-color
moments and direct small flip-block density matrices with the overlap
identity (including complex phases), test the centralizer drift in
the three Fourier sectors of \(S_3\), and verify signed-swap acceptance
by basis counting. These checks do not prove the large-degree bounds.
