# Recovering the Young transform from coherence with a single reference

The question is how much information a trial circuit has to preserve
about **superpositions** of tableaux. We can allow it to misidentify
the shape, mix up the first index, and put the second index in an
arbitrary environment. There is one matrix to control per shape.
A positive lower bound on that matrix gives the full clean QFT.

This is a conditional reduction. It gives a criterion for a new
algorithm. We do not yet have a quasilinear trial meeting the criterion
for every partition.

## 1. The criterion

Use $G=S_n$, $D=n!$, $d=d_\lambda$ and the real orthonormal columns
$b^\lambda_{ij}=F_n^\dagger|\lambda,i,j\rangle$. Let $R,C$ be
row and column reading at that shape. Suppose we have a reversible
trial $V$ on a **permutation** and blank work. Its display can hold a
shape and one tableau, or a failure. All remaining wires are $Z$.
No shape is given as input. For analysis write
$$
 v_{pi,j}=(\langle\lambda,p|\otimes I_Z)V b^\lambda_{ij},
 \qquad
 H^\lambda_{pi}=\frac1d\sum_j
                  \langle v_{RR,j},v_{pi,j}\rangle .             \tag{1}
$$
We take the inner product conjugate-linear in the first slot. The
comparison uses the **same** hidden second index in the two trials,
averaged uniformly. Shape and tableau errors are allowed.

**Claim.** Suppose, for a known $\alpha>0$, that
$$
                      H^\lambda\succeq\alpha I
                         \quad\text{for every }\lambda .          \tag{2}
$$
This means Hermitian positive definiteness in the usual Young
convention. If one trial costs $A$, the full two-index transform
costs
$$
             \widetilde O\big((A+n)\alpha^{-2}\big)               \tag{3}
$$
to clean operator error $\epsilon$, with logarithms of
$n$, $A+2$, $1/\alpha$ and $1/\epsilon$ suppressed. The construction
uses the adjoint of the trial. It does not assume a matching action,
the character transform, uniform tableaux, or a gate acting on two
permutation inputs. A quasilinear trial with inverse-polylogarithmic
$\alpha$ suffices. Conversely a full ideal QFT viewed as a trial has
$H^\lambda=I$. As usual one may approximate the ideal trial to the
precision required by the circuit. Section 4 quantifies a relaxation
of exact positivity.

There is a channel interpretation. Give the second index the
maximally mixed state, apply $V$, keep the correct shape block of
the display and trace out $Z$. Call this trace-nonincreasing channel
on the first index $\mathcal N_\lambda$. Then
$$
      H^\lambda|i\rangle
         =\mathcal N_\lambda(|i\rangle\langle R|)|R\rangle .
$$
Only the coherences with one reference enter. All $d$ directions
must survive, but the channel need not preserve every matrix unit.
These tests describe the mathematical promise. Certifying it by
brute force would already involve the unknown basis.

## 2. Turning the comparison into an embedding

Write $E_\lambda|p\rangle=b^\lambda_{pC}$. We first build a circuit
for $E_\lambda$, retaining an external $\lambda$ throughout. With
$D^{-1/2}$ normalization, the uniform split over $xy^{-1}=g$ gives
$$
       J b^\lambda_{ij}=\frac1{\sqrt d}
                  \sum_k b^\lambda_{ik}\otimes b^\lambda_{jk}.   \tag{4}
$$
This uses reversible permutation multiplication and one uniform
permutation. Substitute the matrix element of $xy^{-1}$ to check
the orientation. Its adjoint on $b^\mu_{ak}\otimes b^\lambda_{Cl}$
has value zero unless $\mu=\lambda$ and $k=l$, and then gives
$b^\lambda_{aC}/\sqrt d$.

Prepare the [signed orbit](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape)
$b^\lambda_{RC}$ and apply $J$. On the first permutation apply $V$.
Take the block where the display is $(\lambda,R)$, replace $R$
with the input tableau $p$ by swapping, and reverse $V$. Take its
clean block and reverse the split, also on its clean block. Each
block is implemented by reversible flags and reflections. No
measurement is made. The resulting map on $p$ is
$$
 \begin{aligned}
  B_\lambda|p\rangle
   &=\sum_i b^\lambda_{iC}
          \frac1d\sum_j\langle v_{pi,j},v_{RR,j}\rangle\\
   &=E_\lambda (H^\lambda)^\dagger|p\rangle .                    \tag{5}
 \end{aligned}
$$
In particular the untested shape errors of $V^\dagger$ disappear.
The sum over the hidden index supplies the full normalization.
It follows also that $\|H^\lambda\|\le1$.

By (2) the polar isometry of (5) is **exactly** $E_\lambda$.
Use [projected singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
with threshold $\alpha$. A projected error $O(\eta^2)$ costs
$O(\alpha^{-1}\log(2/\eta))$ uses of the block and its inverse.
On these input spaces the target is isometric. Unitarity bounds
the remaining leakage by $O(\eta)$ in norm. Taking the input
projector to check valid tableaux and initialized work suffices.
This only needs sorted prefix counts and boundary checks.

Now realize any displayed Young action, controlled even by a
superposition of $g$, by
$$
            E_\lambda^\dagger L_g E_\lambda=\rho_\lambda(g),
               \qquad L_g|x\rangle=|gx\rangle .                 \tag{6}
$$
The intermediate state stays exactly in the ideal image. All
controls, the seed preparation, and multiplication are charged.
Thus the large permutation gate needed for averaging has been
obtained from the very circuit that is to be averaged.

## 3. Removing the remaining errors and recovering both indices

Take the valid-display part of $V$ and form the projected block
$$
       T=\mathbb E_{g\in G}
           \left[\bigoplus_\mu \rho_\mu(g)^\dagger\otimes I_Z\right]
                      V L_g .
$$
Prepare a uniform $g$, perform the controlled actions and reverse
the uniform preparation, testing for a blank key. Orthogonality
of representation matrices gives
$$
        T b^\lambda_{ij}=|\lambda,i\rangle\,w_j,\qquad
        w_j=\frac1d\sum_p v_{pp,j}.                               \tag{7}
$$
The $w_j$ may even vanish for many $j$. The trace of (1) gives
$$
  \alpha \le \frac{\operatorname{tr} H^\lambda}{d}
     =\frac1d\sum_j\langle v_{RR,j},w_j\rangle
     \le\left(\frac1d\sum_j\|w_j\|^2\right)^{1/2}=s_\lambda ,
                                                                    \tag{8}
$$
since the corresponding mean square of $v_{RR,j}$ is at most one.

Apply (4) to the unknown input **before** (7). The good block is
$$
      (T\otimes I)J b^\lambda_{ij}
        =|\lambda,i\rangle\ \frac1{\sqrt d}
                         \sum_k w_k\otimes b^\lambda_{jk}.         \tag{9}
$$
Its Gram matrix on the input is $s_\lambda^2 I$ per shape and
zero between shapes. This is why the **average** in (8) suffices
even with an arbitrary reference. A second polar transformation
with threshold $\alpha$ divides (9) by $s_\lambda$. The result
has the form $|\lambda,i\rangle |L_\lambda(j)\rangle$ with
$L_\lambda$ an isometry. The
[four-use cleanup](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
saves $i$, inserts $C$, reverses, inverts the permutation, extracts
$j$, and removes $L_\lambda(C)$ using the same signed seed. Every
phase cancels.

Each outer use makes $O(1)$ calls to (6), each with the cost of
the inner polar transformation. Use outer accuracy $O(\epsilon)$
and inner clean error $O(\epsilon)$ divided by the total number
of inner calls, reducing the absolute constants for the four-use
cleanup. In the ideal outer circuit the displayed action always
receives a valid display or is bypassed by a flag. Both the
action and its adjoint build fresh embedding work and return it.
One may use separate fresh work for the inner actions at each
occurrence. Comparing the ideal and physical controlled operations
on their ideal inputs then gives the claimed bound by telescoping.
The same argument charges the preparation, synthesis and inverse
errors of all primitive circuits. This proves (3).

## 4. What an invertible comparison buys

There is a precise distinction between preserving the carrier and
putting it in Young coordinates. Assume only that each $H=U|H|$
has least singular value at least $\alpha$.

* The first polar step gives $E_\lambda U^\dagger$, so (6) acts
  by $U\rho_\lambda(g)U^\dagger$.
* In (7) the output display becomes $U|i\rangle$. Replace the
  vectors $v_{pi,j}$ in the formula for $w_j$ by their rotation on
  the display by $U^\dagger$. Keep the **original** $v_{RR,j}$
  as the comparison vector in (8). The new trace in that equation
  is $\operatorname{tr}(U^\dagger H)/d=\operatorname{tr}|H|/d$.
* Consequently (9) still gives a clean one-sided isometry, with
  $U$ on the first index. This already gives the
  [hidden exchange](frame-resource.md) by applying two such
  isometries, swapping the displayed indices on equal shapes,
  and inverting. The unknown basis cancels.

There is also a full **basis-independent** conclusion under the
[character-state preparation](word-roof.md). Let $A$ be this
one-sided isometry. Apply $A\otimes\overline A$ after (4).
On $b^\lambda_{ij}$ the output, suppressing shape copies, is
$$
       U|i\rangle\otimes\bar U|j\rangle\otimes
          \frac1{\sqrt d}\sum_k L_\lambda(k)
                                    \otimes\overline{L_\lambda(k)} .
$$
Conjugate the elementary gates to implement $\overline A$.
To clear the last factor, run the same preparation on the
normalized character $d^{-1/2}\sum_i b^\lambda_{ii}$.
The first two factors then form the ordinary equal-tableau Bell
state, independent of $U$. Supply that state using
[paired tableau preparation](../growth/sparse-tableau.md) and
reverse the preparation. This gives $(U\otimes\bar U)F$ blockwise.
The extra hypotheses here are unnecessary in (2).

A known correction for $U$ can instead be applied directly to the
one-sided display before the four-use cleanup. An unknown scalar
phase per shape is harmless there. If $\|H-H^\dagger\|\le\xi$
and $(H+H^\dagger)/2\succeq\alpha I$, then
$\|U-I\|\le\xi/(2\alpha)$. Indeed for $P=(H+H^\dagger)/2$ we
have $\sigma_{\min}(H)\ge\alpha$ by Cauchy. The equation
$$
   P(U-I)+(U-I)|H|=(H-P)-(H^\dagger-P)U
$$
has right side of norm at most $\xi$. Integrate it between
$e^{-tP}$ and $e^{-t|H|}$ for $0\le t<\infty$ to get the bound.
Thus $\xi=O(\alpha\epsilon)$ with a small enough constant suffices.
The positive distortion itself may be large.

## 5. Design rules and checks

**A family of trials is allowed.** Prepare a coherent random choice
$s$ with probabilities $p_s$ and retain the choice in $Z$. Then
$H=\sum_s p_s H_s$. In particular a collection of singular positive
comparisons suffices when their weighted sum covers all directions.
For example, if $H_s$ are coordinate projections, each tableau
needs inverse-polylogarithmic coverage. An implementation must
charge the coherent choice, and the same row reference must be
used throughout. This permits several incomplete circuits to supply
different directions of one shape.

**An exact way to cancel phases.** Suppose on the correct shape
the trial has the form $v_{pi,j}=\delta_{pi}e^{i\theta_i}z_j$
with arbitrary wrong-shape terms. Put
$b=d^{-1}\sum_j\|z_j\|^2$. Mix the trial and its gatewise complex
conjugate with equal weight. Reality of the hidden basis makes
$H_{ii}=b\cos(\theta_i-\theta_R)$. Constant unknown relative phase
errors strictly inside $(-\pi/2,\pi/2)$ with a uniform margin are
therefore tolerable if $b$ is bounded below. Complex conjugation
alone only takes the entrywise real part for a general trial.
It does not symmetrize an arbitrary matrix.

**A failure even with perfect readout.** If
$V b_{ij}=|\lambda,i\rangle|i,j\rangle$, every classical answer
is correct, but (1) is the rank-one projector onto $R$. The
unobserved copy distinguishes every input from the reference.
At the other extreme a coherent display rotation $U$ with
$U|R\rangle=|R\rangle$ and common isometric garbage gives $H=U$.
Every singular value is one, yet the polar step retains the rotation.
These are failures of this particular criterion.

**Relation to the other descriptions.** For the same trial as
an encoder in the [purity test](frame-resource.md#4-an-encoder-with-no-tableau-readout),
(2) implies purity at least $\alpha^4$. In the normalized
encoder tensor, contract the display and its reference against
$d^{-1/2}\sum_i|\lambda,i\rangle|i\rangle$. The squared norm is
$s_\lambda^2$ by (7). The largest eigenvalue of the reduced state
is at least this large. Purity alone forgets the orientation.
The [finite-speed construction](frame-geometric.md) proposes a
specific way to fix that orientation. Its right sweep is immaterial
to (1), since a common unitary on the averaged $j$ cancels exactly.

The [finite simulator](../../../experiments/frame_anchor.py) and
[tests](../../../tests/test_frame_anchor.py) use the signed orbit
and physical split, compute the projected block, implement (6)
and the group average in permutation coordinates and compare the
full cleanup to the two-index Fourier matrix through $S_4$. The
examples have complex positive filters, coherent wrong shapes and
a separate test with an extra phase rotation. The simulator uses
dense polar decompositions for the two ideal singular-vector maps.
Its synthetic trials use Fourier matrices to inject known errors.
They are tests of the reduction, not fast candidate decoders.

## 6. A target for the scattering circuit

Here is a direct application to the [scattering proposal](frame-geometric.md).
A **single unknown symmetric unitary error** on the left is removable,
even when it mixes many tableaux. This suggests looking at truncations
that leave a real symmetric Hamiltonian as their entire residual
evolution. Its elapsed time need not go to zero with $\epsilon$.

Specifically, seek a permutation circuit $W$ approximating the
following map on the whole word space, in operator norm to
$\delta=O(\epsilon)$ with a sufficiently small constant,
$$
 |w(P,Q)\rangle\longmapsto
 F^\dagger\left(U_\lambda d_g(P)|P\rangle\otimes M_\lambda|Q\rangle\right).
                                                               \tag{10}
$$
Here $w(P,Q)$ is inverse RSK and $d_g$ is the known edge phase
in the scattering note. The unitary $M_\lambda$ is unrestricted.
Let $U_\lambda^T=U_\lambda$ with spectrum on an arc of width $w$.
Assume $w\le 1/32$ radians at sizes $n$ and $2n$. The arc center
may depend on the shape. No classical description of either
unitary is supplied.

First recover RSK with the size-$2n$ calls. Absorb the arc center
in $M_\lambda$. The distance to (10) with $U=I$ is at most
$2\sin(w/4)+\delta$. Conjugating a block exchange incurs at most
twice that error, within the $1/8$ threshold of the
[rectangle test](../reductions/hecke-accuracy.md#1-a-test-on-the-padded-words-only).
The edge phases work as in
[the phased display argument](frame-geometric.md#6-extracting-an-ordinary-young-carrier).
The reversible majority construction therefore gives RSK to the
needed precision.

Apply $W^\dagger$, compute RSK and multiply the insertion display
by $d_g(P)$. In the ideal model (10) the trial now acts on the
first index as $B=U_\lambda^\dagger$, with a common unitary on
the second. Mix the trial with its gatewise conjugate as in §5.
Since $B$ is symmetric this gives
$$
                H=\frac{\bar B_{RR}B+B_{RR}B^\dagger}{2}
                         \succeq \cos(w)\,I .                    \tag{11}
$$
Indeed $B_{RR}$ is a convex combination of the eigenvalues of
$B$. On each eigenvector (11) averages cosines of differences of
angles in that arc. With a separate fast RSK circuit, any fixed
$w<\pi/2$ bounded away from $\pi/2$ works at size $n$.
An error $\delta$ on (10) changes (1) by at most $2\delta$ by
the two appearances of the trial in (5). Section 4 then controls
the final basis error, including on a reference.

An example of an allowed residual is a **single exponential**
of an unknown real linear combination of physical left swaps with
small spectral width. A time-ordered product of these exponentials
need not be symmetric. An available pair of trials with left
errors $B,B^\dagger$ also gives (11) without the symmetry
condition. These are acceptance criteria for the **net residual**
after all other operations. A generic constant-error simulation
does not suffice. Finding a short scattering circuit even with
this freedom remains open.
