# Looking for one bit: a phase-readout test for proposed detectors

Research checkpoint, 12 December 2026. **No polynomial-time detector is
established.** The positive result here is a reduction with no recursive
calls or block-destination guesses. It gives a quantitative test of what
any successful measurement circuit would have to do. The
[single-exponential upper bound](gi-pgm-note.md#19-erasing-a-known-translation-label-a-single-exponential-recursion)
is unchanged. All gaps below are *differences in acceptance probability*,
not excess success over a random guess.

## Turn one bit into a candidate, without guessing a block

Let \(G=(S_m\times S_m)\rtimes C_2\), \(d=|G|=2(m!)^2\),
\(h=h_s=(s,s^{-1},1)\), and \(R_h|x\rangle=|xh\rangle\).
Each supplied register is either \(\rho_h=(I+R_h)/d\), for the
**same fixed** unknown \(h\), or \(\tau=I/d\). No unknown state
preparation circuit, inverse, or oracle is supplied.

**Phase-readout lemma.** Suppose a known reversible circuit \(A\) with
zeroed workspace and final accept projector \(P\) has acceptance gap
\(\epsilon_h\) between \(t\) hidden copies and \(t\) null copies.
Using at most \(t-1\) supplied states, one execution each of \(A\)
and \(A^\dagger\), and polynomial overhead in \(m,t\), a procedure
outputs the actual \(h\) with probability at least
\[
                    4\epsilon_h^2/t^2 .
\]
The sign of the gap need not be known. The conclusion is pointwise,
not just for a random permutation. The lemma works for other finite
groups with an order-two shift as well, given efficient group
arithmetic and uniform sampling.

1. Choose \(i\) uniformly in \(\{1,\dots,t\}\). Use supplied states
   in the first \(i-1\) positions and known null states after \(i\).
   At position \(i\), put a **known** uniformly random basis element
   \(x\) and keep a classical record of it.
2. Apply \(U=A^\dagger(2P-I)A\). This means run the detector, apply a
   sign depending on acceptance *without reading the bit*, then undo
   the detector. Uncompute only the known circuit, not the input.
3. Read the element \(y\) at position \(i\). Return \(x^{-1}y\) if
   it is a valid cross-half involution, and otherwise report failure.

**Proof.** Let \(E=\langle0|A^\dagger P A|0\rangle\), with the sandwich
on workspace. Write \(p_i=\operatorname{Tr}E(\rho_h^{\otimes i}
\otimes\tau^{\otimes(t-i)})\) and \(\delta_i=p_i-p_{i-1}\).
These differences need not be positive but sum to \(\epsilon_h\).
Fix \(i\) and expand all *other* inputs as any ensemble of pure states
\(|w\rangle\), including the clean workspace. This is for analysis;
the algorithm need not know or prepare the ensemble. For the uniform
\(x\) used in step 1 define
\[
 a(x,w)=\langle xh,w|U|x,w\rangle .
\]
Since \(\rho_h-\tau=R_h/d\), summing those off-diagonal matrix elements
gives \(\mathbb E_{x,w}a(x,w)=2\delta_i\): the clean compression of
\(U\) is \(2E-I\), and the identity term has zero shift trace.
Measuring \(y=xh\), with **no** condition on any other output, has
probability at least \(|a(x,w)|^2\). Thus \(p_{\rm correct}(i)\ge
|\mathbb E a|^2=4\delta_i^2\). Averaging over \(i\) and applying
Cauchy–Schwarz once more proves the bound. The physical circuit
need not return its scratch registers to zero on the measured branch.

**How to use the candidate.** On a fresh supplied state, test the known
projector \((I+R_g)/2\) for the returned cross-half involution \(g\).
This uses a controlled permutation, a Hadamard and a bit measurement.
The correct candidate passes with probability 1; any wrong candidate,
or any candidate on the null input, passes with probability \(1/2\)
by the regular trace. Thus \(k\) fresh checks make a false pass at most
\(2^{-k}\). If the gap has magnitude at least a known \(\epsilon\)
for each hidden input, \(O((t/\epsilon)^2)\) independent trials and
\(k=O(\log(2+t/\epsilon))\) checks per trial suffice for constant-error
recovery/decision. Conversely, *any* cheaply generated candidate with
inverse-polynomial planted probability suffices after verification.
There is no factor \(m!\) incurred by checking a single reported element.

The [stabilizer-chain reduction](gi-pgm-note.md#164-decision-can-recover-the-shift-but-not-at-a-spectator-independent-cost)
already implied decision gives recovery. The additional content here
is that a specific transition of the **same degree, same circuit** must
carry inverse-polynomial probability. This is not a proof that such
a circuit exists, nor a claim of priority. An ideal projector supplied
as a dense matrix is not an efficient implementation.

**Sanity check.** A noisy two-copy joint measurement built by diagonalizing
the uniform-hidden minus null state at \(m=2\) has gap \(0.365625\).
Phase readout emits the correct hidden element with probability about
\(0.19891\); the lower bound is \(0.13368\). The exact small-instance
[matrix experiment](experiments/gi_phase_readout.py) includes a physical
unitary dilation and checks both possible output flags. Its
[tests](tests/test_gi_phase_readout.py) also cover an effect whose first
hybrid difference is zero, a negative gap, complex entries, and null
verification. These tests validate the reduction, not an asymptotic
detector.

## Two collective designs tested

- [Signed swaps and Fourier sectors](gi-joint-spectrum.md): a physical
  circuit detects every hidden swap, but its gap is only `1/(2m!)`.
  Even unrestricted many-copy processing within two specified basis
  symmetries cannot lift this to an inverse-polynomial worst-case gap.
- [Binary-period encoding](gi-commuting-kernels.md): one tempting plan is
  to relabel the *entire* input block, apply binary Fourier transforms,
  and check the rank of the outputs. For polynomially many copies, only
  a negligible fraction of shifts can have even one nearly deterministic
  nonzero parity of the strength this rank test needs in a fixed encoding.

The first result tests what happens if the right Fourier directions are
treated as interchangeable; the second tests a classical relabeling before
interference. Neither covers a general group-aware joint quantum circuit.

We also [implemented a coherent many-copy mask test](gi-coherent-mask-detector.md).
Its signal disappears when the mask is randomized instead of interfered,
but its exact gap saturates below `1/m!`. The proof explains why changing
the shape or the number of masks alone does not fix this one-layer design.

## A smaller constructive target

[One matched vertex pair](gi-point-detector.md) is enough: an edge predictor
whose accuracy is just `δ` above random becomes a two-shot detector with
gap `δ²/(m−1)`. Reading one point of a relative permutation preserves
enough information for a constant-gap joint test with polynomial copies;
reading a growing number before any joint processing provably does not.
The remaining problem is to implement the useful readout in polynomial gates.
A [Fourier edge sampler](gi-point-detector.md#a-group-aware-circuit-keep-the-signal-in-the-fourier-indices)
improves the explicit prediction bias from order `1/m!` to
`(m!)^(-1/2+o(1))`; neither bias is inverse polynomial.
Even arbitrary joint processing separately in the two permutation banks
does not suffice: see the [bank-separation bound](gi-bank-detector.md).
Keeping the relative permutation while classically relabeling and then
discarding its large anchor per copy also loses the signal, even when
the relative permutation controls the relabeling
([gauge bound](gi-gauge-pinching.md)). The
[point-score identity](gi-point-detector.md#which-signal-should-a-circuit-optimize)
specifies the remaining \((m-1)^2\)-dimensional target without assuming
that access to its operators is efficient.
