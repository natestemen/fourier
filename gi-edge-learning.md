# What a measurement of the point score must add

The [point-score identity](gi-point-detector.md#which-signal-should-a-circuit-optimize)
identifies a small space containing the *objective*, not necessarily the
measurement. This distinction has a quantitative consequence: a readout
confined to the score space cannot acquire inverse-polynomial edge bias,
even with arbitrarily many supplied copies. Here the scores are **unpinched**;
these are architecture bounds, not a lower bound on the hidden-subgroup problem.

Let \(N=m!\), \(d=2N^2\), \(D=d^t\), \(H_s=R_{h_s}\) in the regular
representation, and write
\[
 K_{ij}=D T(B_{ij})={1\over N}\sum_s(1_{s(i)=j}-1/m)(I+H_s)^{\otimes t}.
\]
These operators are traceless and have zero row and column sums over
their *indices*. For an edge POVM the excess over random accuracy is
\(\delta=\sum_{ij}\operatorname{Tr}(E_{ij}K_{ij})/D\). The exact Gram
identity implies
\(\sum_{ij}\operatorname{Tr}K_{ij}^2/D=(2^t-1)(m-1)/N\).

## A large eigenvalue is not the same as large average signal

The ordinary action of the wreath group on the \(2m\) left/right
vertex labels embeds isometrically in its regular representation:
the normalized indicator vectors of the cosets of a point stabilizer
give a permutation module (use inversion to switch left/right
conventions). In this module let \(v_{ik}\) be the normalized sum of
the two vertices that \(h_s\) exchanges when \(s(i)=k\). If that edge
is incorrect, the image is disjoint from the original two vertices.
Thus \(\langle v_{ik},H_s v_{ik}\rangle=1_{s(i)=k}\). In particular
\[
 \langle v_{ik}^{\otimes t},K_{ij}v_{ik}^{\otimes t}\rangle
 =\frac{2^t-1}{m}\bigl(1_{k=j}-1/m\bigr).
\]
These are test vectors for the numerical range; they need not be exact
eigenvectors and are **not** supplied as part of the hidden input.

**One efficient circuit really does encode the entire score.** Write
\(M=2^t-1\). Prepare a uniform nonempty mask of the \(t\) copies,
and independently a fair sign bit. On the positive branch prepare a
uniform known permutation \(s\) mapping \(i\) to \(j\); on the negative
branch prepare a uniform \(s\) not doing so. In the latter case first
choose \(s(i)\) uniformly among the other destinations; in both cases
fill the other images using an ordinary permutation of \(m-1\) items.
Apply \(H_s\) on the selected copies, attach the branch sign as a phase,
and undo the preparations. The zero-ancilla block is \(K_{ij}/\Lambda\),
where
\[
 \Lambda=M\frac{2(m-1)}{m^2}\le 2\|K_{ij}\|_\infty .
\]
Indeed the empty-mask term cancels and the remaining signed weights in
the definition of \(K_{ij}\) have equal total positive and negative
mass \((m-1)/m^2\) per mask. The norm bound follows from the correct-edge
test vector above. Permutation unranking, controlled right multiplication,
and uniform integer preparation (for the masks use \(1,\ldots,2^t-1\))
give gate and qubit costs polynomial in \(m,t,\log(1/\epsilon)\) for
operator error \(\epsilon\) in the **normalized** block. The circuit
needs no oracle for the unknown matching, and does not postselect.

For an explicit, albeit weak, readout: choose \((i,j)\) uniformly,
perform a Hadamard test of this circuit, retain \(j\) on a positive
result and replace it by a uniform *different* destination otherwise.
Using \(\sum_j K_{ij}=0\), the effective edge POVM is
\(E_{ij}=m^{-2}[I+mK_{ij}/(2(m-1)\Lambda)]\). Hence its ideal
excess accuracy is \(m/[4(m-1)N]\), independent of \(t\); symmetry
makes this valid for each hidden matching. The coherent score includes
all orders but this particular linear readout gives no gain from more
copies. Its small bias is not an artifact of a bad block normalization.

**Affine readout.** Suppose all \(E_{ij}\) are in the real linear
span of \(I\) and the point scores. Randomly and independently relabel
the domain and range, undoing the relabeling of the output edge.
This preserves uniform-secret accuracy and the ansatz. The resulting
effects must be \(I/m^2+aK_{ij}\): their identity coefficients are
equal by transitivity and sum to one. The score-index coefficient
matrix of the effect at \((i,j)\) may be taken double-centered and
invariant under permutations fixing \(i\) and \(j\) separately.
There are four entry types (marked/unmarked endpoint on each side);
zero row/column sums leave just a multiple of \(B_{ij}\). Covariance
gives the same multiple at every edge. The Gram identity and the
positive/negative test vectors now give respectively
\[
 \delta=a(2^t-1)(m-1)/N,\qquad
 -\frac{1}{(m-1)(2^t-1)}\le a\le \frac{1}{2^t-1}.
\]
In particular \(-1/N\le\delta\le(m-1)/N\), at **all** copy counts.
In a general symmetrized POVM decompose each effect orthogonally (in
Hilbert–Schmidt inner product) into this affine part plus \(Q_{ij}\).
The same relation between \(a\) and \(\delta\) holds, because \(Q_{ij}\)
contributes no score. Nevertheless positivity on a wrong-edge test vector
forces
\[
 \|Q_{ij}\|_\infty\ \ge\
 \max\!\left(0,\frac{\delta N/(m-1)-1}{m^2}\right).
\]
A large cancelling piece in the decomposition is compatible with
\(0\le E_{ij}\le I\); the summands need not themselves be effects.

**Nonlinear scalar response.** Even suppose a perfect normalized
block encoding of \(K_{ij}/\Lambda\) were available, with
\(\Lambda\ge\|K_{ij}\|_\infty\). If \(E_{ij}=p_{ij}(K_{ij}/\Lambda)\)
for real polynomials of degree at most \(L\ge1\), bounded between zero
and one on \([-1,1]\), then \(|\delta|\le 2m^2L/N\).
Indeed \(|p(x)-p(0)|\le2L|x|\): on \(|x|\le1/2\) use the classical
Bernstein inequality \(\sqrt{1-x^2}|p'(x)|\le L\max_{[-1,1]}|p|\);
outside use \(|p(x)-p(0)|\le1\). Tracelessness removes the constant
term, so the total score is at most
\((2L/\Lambda)\sum_{ij}\operatorname{Tr}K_{ij}^2/D\). Divide by
the positive test-vector lower bound on \(\Lambda\).
The claim concerns **measuring a bounded polynomial of each individual
score**. A circuit using another access model, several noncommuting
scores, an unbounded polynomial between discrete eigenvalues, or a
data-dependent normalizer is not covered.

### Querying many different scores through a canonical interface

There is also a narrow obstruction that allows different, possibly
noncommuting scores in one algorithm. Grant coherent access to the
edge-indexed canonical dilations of \(A_e=K_e/\Lambda_e\),
\(\Lambda_e\ge\|K_e\|\):
\(U_{A_e}=Z\otimes A_e+X\otimes\sqrt{I-A_e^2}\).
Between queries allow arbitrary operations on auxiliary registers,
including the edge index, but **not** direct gates on the supplied data.
Only the auxiliaries may be read out. This is a stronger statement about
multiple *canonical score queries*, not about general access to the
physical mixed states or the internals of our signed permutation circuit.

For every fixed hidden input \(\sigma=\rho_s^{\otimes t}\), and every
edge, \(\operatorname{Tr}(\sigma A_e^2)\le 2m^2/[(m-1)N]\).
Indeed \(\sigma\le 2^t I/D\); the Gram identity gives
\(\operatorname{Tr}(K_e^2)/D=(2^t-1)(m-1)/(Nm^2)\). Divide by the
square of the positive test-vector bound on \(\Lambda_e\).
Replace all queries by \(U_0=X\otimes I\); this reference circuit
cannot learn the secret. Before every reference query, the ancillas
and data are independent. The squared query difference for each edge
is \(2I\otimes(I-\sqrt{I-A_e^2})\le2I\otimes A_e^2\), so the norm
difference on a purification of the reference input is at most
\(2m/\sqrt{(m-1)N}\), also under coherent control of the edge. Inserting
queries one at a time and using unitarity bounds the final trace distance
by \(2Qm/\sqrt{(m-1)N}\) for \(Q\) queries (trace distance uses the
one-half convention). Thus even this multiple-score interface has
factorially small uniform-secret advantage for polynomial \(Q\).
The actual mixed-data circuit can do more than this interface permits.

## Can throwing away rare local Fourier sectors cure the outliers?

One possible repair is to remove entire atypical irreducible sectors
on each copy and apply a bounded polynomial on the remaining spectrum.
Disjoint transpositions give an obstruction even to this repair.
Assume a common *central group-algebra projection* \(Q\) is used
on each unpinched copy, with normalized rank \(q_e\ge1/2\). On
\(Q^{\otimes t}\) read out one bounded polynomial of each compressed
score; assign independent uniform edges on the complement. Other flag
policies and unrestricted new blocks of resampled inputs are not assumed.
In this model inverse-polynomial bias requires degree \(2^{\Omega(m)}\),
not just a better normalization by eliminating the displayed
natural-representation witnesses.

Here are the details. Put \(k=\lfloor(m-1)/2\rfloor\), choose \(k\)
disjoint transpositions fixing \(i\), and let \(A\) be their rank-\(k\)
binary subgroup. The \(2|A|\)-element subgroup
\(L_0=\{(u,u,c):u\in A,\ c=0,1\}\) contains \(h_s\) exactly for
\(s\in A\); all these permutations agree on the marked vertex.
Write \(P=|L_0|^{-1}\sum_{\ell\in L_0}R_\ell\).
As \(Q\) is central, \(QP\) is a projection. For the state
\(\omega=QP/\operatorname{Tr}QP\) we have, uniformly over all such \(Q\),
\[
 \operatorname{Tr}\omega H_s=1\quad(s\in A),\qquad
 |\operatorname{Tr}\omega H_s|=O(m^{-1/2})\quad(s\notin A).
\]
Only sufficiently large \(m\) is needed. To check the second inequality,
write \(Q=\sum_x q_xR_x\). Its coefficients are constant on conjugacy
classes and \(\sum_x|q_x|^2=q_e\le1\); hence
\(|q_x|\le|\mathrm{Cl}(x)|^{-1/2}\). In \(\operatorname{Tr}\omega H_s\)
the denominator after cancelling \(d/|L_0|\) is
\(\sum_{\ell\in L_0}q_\ell=q_e+o(1)\):
all flip classes have size at least \(N\) (conjugating by permutations
of the first bank already gives \(N\) distinct elements), and
the summed nonidentity no-flip contribution is at most
\[
 \sum_{r=1}^k \binom kr\frac{2^r r!}{(m)_{2r}}=O(1/m).
\]
Here \((m)_n=m!/(m-n)!\ge(m/e)^n\); \(r\) is the number of disjoint
transpositions present. The summed flip bound is \(2^k/\sqrt N=o(1/m)\).

In the numerator \(\sum_\ell q_{(h_s\ell)^{-1}}\), the same flip
bound holds. A no-flip term has components \(su,s^{-1}u\) (up to
order or inversion), which have the same symmetric-group cycle type.
Its wreath class size is at least \(|\mathrm{Cl}_{S_m}(su)|^2\).
If \(su\) moves \(n\) vertices, its centralizer on these vertices
has size at most \(n^{n/2}\): in \(\prod_{\ell\ge2}\ell^{a_\ell}a_\ell!\)
each of at most \(n/2\) factors can be bounded by \(n\). Thus the
reciprocal symmetric-group class size is at most \(z^n\),
\(z=e/\sqrt m<1\). Let \(b\) of the \(k\) designated pairs not be
preserved as sets by \(s\). Every choice of swap inside one of those
pairs moves at least one point. For the others one choice fixes both
and the other moves both. Summing \(z^n\) over \(u\in A\) therefore
costs at most \((2z)^b(1+z^2)^{k-b}\), which is \(O(m^{-1/2})\)
if \(b\ge1\). If \(b=0\) and \(s\notin A\), at least two vertices
outside the designated pairs move, contributing the additional factor
\(z^2\). This proves the witness estimate, including its denominator.

For \(j\ne i\), the \(A\)-cluster has score \(-1/m\). Its contribution
to \(\operatorname{Tr}\omega^{\otimes t}K_{ij}\) is
\(-2^t |A|/(mN)\). All positive contributions together are at most
\((1+O(m^{-1/2}))^t/m\), since they occur only for the \(N/m\)
secrets satisfying \(s(i)=j\), none in \(A\). If
\(t\ge \log_2 N-k/2\) this error is less than half the cluster term
for large \(m\): at the threshold the relative ratio is at most
\(2^{-k/2}\exp(O(\sqrt m\log m))\), and it decreases above it.
Known two-sided relabelings conjugate the entire construction and
give the same negative witness for **every** output edge. Thus any
symmetric normalization on the retained space has
\(\Lambda\ge 2^t |A|/(2mN)\).

For the polynomial estimate, all these scores commute with the central
projection on each copy. The common constant term drops out since
\(\operatorname{Tr}Q^{\otimes t}K_{ij}=0\): \(q_{h_s}\) is constant
on the class of swaps. The compressed Hilbert–Schmidt mass is at most
the original mass, so the Bernstein calculation bounds the absolute
edge bias by \(4Lm(m-1)/2^k\). If \(t<\log_2 N-k/2\), *any* POVM
already has bias at most \(\sqrt{(2^t-1)(m-1)/N}\le\sqrt m\,2^{-k/4}\),
by Cauchy–Schwarz and \(\sum_{ij}\operatorname{Tr}E_{ij}^2\le D\).
These two cases give the claimed barrier without assuming all spectra
look like the Hilbert–Schmidt mean.

The [transcript-conditioned extension](gi-edge-transcript.md) also covers
choosing each scalar normalization and polynomial *after* seeing all local
Fourier labels. Neither result rules out processing the within-label
matrix indices coherently. [Finite checks](tests/test_gi_edge_learning.py)
verify the natural witness, the covariance calculation, and the binary
subgroup witness on actual group actions. No priority claim is made.
