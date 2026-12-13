# One matched vertex pair would suffice

The [multi-copy benchmark](gi-edge-benchmark.md) gives an exact one-copy
optimum and certified joint improvements at three and four vertices.
It distinguishes a measurement that has inverse-polynomial edge bias
from a circuit that can implement it efficiently.

Research checkpoint, 12 December 2026. Let \(m\ge2\), \(N=m!\).
The task is to distinguish the [hidden swap from the null state](gi-pgm-note.md#1-model-and-notation).
We tried to extract just one edge of the hidden matching, without
finding where a block goes. The conversion from a weak edge prediction
to a one-bit answer is efficient. **The required predictor is not yet
efficiently implemented.** Below is a physically implementable candidate,
its actual gap, and a copy threshold for reading partial point images.

## A two-shot detector from a weak edge prediction

Suppose a circuit takes a block of \(t\) supplied copies and returns an
ordered pair \((i,j)\) of vertices, completing any failures to independent
uniform pairs. Let \(p=\Pr[j=s(i)]=1/m+\delta\), averaged over a uniform
\(s\) and the circuit randomness on hidden input. No vertex or destination
has to be guessed by the reduction. **Two** independent runs, with known
random relabelings, give for *every fixed secret* the acceptance gap
\[
                       \delta^2/(m-1).
\]
Thus even a negative inverse-polynomial correlation suffices. Quantum
processing within a block may be arbitrary; a hypothesis about
separate one-copy measurements is not being made.

**Circuit.** Independently for each run sample uniform \(u,v\in S_m\),
conjugate the whole block by \((u,v,0)\), run the candidate, and undo
the endpoint names on its classical pair: \((i',j')\mapsto
(v^{-1}i',u^{-1}j')\). Accept when both returned pairs are identical.
Conjugation sends \(s\) to \(usv^{-1}\), so for a fixed original \(s\)
the chance of a correct pair is \(p\). Symmetry under simultaneous
relabeling of the matching makes all \(m\) correct edges equiprobable,
and all \(m(m-1)\) incorrect edges equiprobable. The null output is
uniform over all \(m^2\) pairs. Hence the hidden collision probability is
\(p^2/m+(1-p)^2/[m(m-1)]\), versus \(1/m^2\) for null. Their difference
is exactly as claimed. Using a shared random relabeling for both runs,
or recycling a measured input block, would not justify this calculation.

### A weak predictor would recover the whole permutation, too

Under the independent relabeling above, for **each fixed** hidden \(s\)
the probability of any particular correct cell is \(p/m\); for any
particular wrong cell it is \((1-p)/(m(m-1))\). They differ by exactly
\(\delta/(m-1)\). Run the twirled predictor repeatedly on fresh blocks,
count each output cell, and in each row pick the largest count when
\(\delta>0\), or the smallest when \(\delta<0\). No block destination
is enumerated. With probability \(1-\epsilon\) all rows recover \(s\)
after
\[
 O\!\left(\frac{1+m|\delta|}{\delta^2}\log(m/\epsilon)\right)
\]
runs. To see this, fix a correct and a wrong cell in the same row.
Per run their count difference has absolute value at most one,
mean \(\delta/(m-1)\), and variance at most the sum of their cell
probabilities, \(O((1+m|\delta|)/m^2)\). Bernstein's inequality and
a union bound over at most \(m(m-1)\) comparisons give the claim.
If only a lower bound on \(|\delta|\) is known, use it in the run
budget. Try both signs, discard outputs that are not permutations,
then verify each candidate \(u\) on fresh copies by measuring the
known involution \(R_{h_u}\): its \(+1\) outcome is certain for the
true secret and has probability \(1/2\) for a wrong one or null input,
by the regular trace. Repetition controls false acceptances.

Thus in this state-only model, a polynomial-time predictor with any
inverse-polynomial advantage would already give polynomial-time full
hidden-permutation recovery. Conversely a reliable full decoder gives
a predictor by outputting one of its edges. This explains why even
predicting one pair is a substantial target.

## An actual sampler and a more informative partial readout

Use the active coordinates of [§15.1](gi-pgm-note.md#151-keep-matrix-valued-phases-until-the-final-approximate-measurement):
after swapping the data banks controlled on the flip, the hidden operator
is \(X\otimes U_s\), where \(U_s(x,y)=(ys^{-1},xs)\). Write
\(g=x^{-1}y\), so that the involution on \((x,g)\) is
\[
                (x,g)\longmapsto (xg s^{-1},\,s g^{-1}s).
\]
Reading both permutation banks and the flip in the \(X\) basis is cheap.
The observed \(g\) is uniform; its sign is fair except that it is always
positive when \(g=s\). This follows because only \(g=s\) makes the two
bank labels fixed by \(U_s\). Choose \(i\) uniformly. On a positive sign
emit \((i,g(i))\); on a negative sign choose the second endpoint uniformly
*different* from \(g(i)\). With a fair sign independent of \(g\) the
accuracy is \(1/m\); the exceptional \(g=s\) increases it by
**\(1/(2N)\)**. Thus this polynomial circuit has the right sign of
correlation but not the right scale. Its two-shot gap is
\(1/[4(m-1)N^2]\).

Try measuring just **one point** \(g(i)=j\), leaving the rest of \(g\),
the anchor \(x\), and the flip quantum. The observed \(j\) alone is
uniform under either hypothesis. Write \(k=g s^{-1}\), \(p_*=s(i)\).
The two coherent branches give \(k(p_*)\) and \(k^{-1}(p_*)\), so they
survive this measurement together precisely if \(k^2(p_*)=p_*\).
Conditional on \(j=p_*\) every off-diagonal row survives. Conditional on
\(j\ne p_*\), only a fraction \(1/(m-1)\) do: the permutation must
exchange \(j\) and \(p_*\). On the surviving rows the signed term is an
involution with unit singular values; it is zero elsewhere. Thus the
conditional trace distance to null **for fixed \(s\)** is \(1/2\) versus
\(1/[2(m-1)]\). This is a contrast in retained *quantum coherence*,
not a success flag. For instance, measuring only the flip has mean
\(1/(m-1)!\) in the correct bucket and zero in a wrong one.

A check on the temptation to use that contrast directly: also read
\(x(j)\). On a wrong surviving edge, \(k\) swaps \(j,p_*\) so this
destroys the off-diagonal; on a correct edge it does not. In the
correct bucket choose a known \(w\) sending \(i\) to \(j\). Write
\(r=sw^{-1},\,l=gw^{-1}\) in the stabilizer of \(j\). The surviving
map is \(x\mapsto xl r^{-1},\ l\mapsto r l^{-1} r\), which, after
removing the known left coset coordinate of \(x\), is exactly the same
hidden-swap problem at degree \(m-1\). Simply reading this second point
has not supplied an easy witness.

## A group-aware circuit: keep the signal in the Fourier indices

This smaller instance *does* give a better physical edge sampler.
Choose the source \(i\) uniformly, read \(j=g(i)\) and \(x(j)\) as above.
On the resulting child run the following one-copy test. If it accepts,
emit \((i,j)\); if it rejects, replace \(j\) by a uniform different
vertex. There is no search over destination sets, nor an oracle that
announces when \(j=s(i)\). This circuit gives
\[
 \delta_{\rm F}=\frac{\sum_{\lambda\vdash m-1} d_\lambda^3}{2mK^2},
 \qquad K=(m-1)! ,
\]
where \(d_\lambda\) are the irreducible representation dimensions of
\(S_{m-1}\). The circuit does **not** tabulate these dimensions.

To implement the test, write the child in its two ordinary permutation
banks in the **active** convention and apply an \(S_{m-1}\) Fourier
transform to each bank. If the irreducible labels differ, flip a fair
coin. If they agree, measure the flip \(X\) times the swap of their
**left matrix indices**, leaving their right indices intact; accept on
\(+1\). The two labels and indices must not all be measured and then
replaced by classical data. To check the formula, average the child's
\(U_r\) over all hidden \(r\). Matrix-coefficient orthogonality gives
zero on unequal labels, and the left-index swap divided by \(d_\lambda\)
on equal labels, in a sector of dimension \(d_\lambda^4\).
Thus our observable takes the sign of the uniform hidden-minus-null
operator, with zero mean on its kernel. Its acceptance gap is
\(\gamma=\sum_\lambda d_\lambda^3/(2K^2)\), and its null acceptance is
\(1/2\). If desired, independently relabel the smaller instance first
to make the same gap explicit for every correct child. A correct \(j\)
is kept with probability \(1/2+\gamma\); wrong \(j\)'s are kept with
probability \(1/2\). Since the original \(j\) was uniform, the excess
edge accuracy is \(\gamma/m\). This uses the equal-sector calculation
of [§6](gi-pgm-note.md#6-what-our-representation-machinery-can-already-reach)
and the [explicit swap action](gi-gauge-pinching.md); it is not a new
one-copy Helstrom principle.

For example, at \(m=4\) the elementary sign sampler has bias \(1/48\);
the Fourier sampler gives \(5/144\). In general,
\[
 \frac{1}{2m\sqrt{K p(m-1)}}\ \le\ \delta_{\rm F}\
 \le\ \frac{1}{2m\sqrt K},
\]
by the power-mean inequality and \(\sum d_\lambda^2=K\), with \(p(n)\)
the partition count. Since \(p(n)\le2^{n-1}\) for \(n\ge1\),
this improves the **specific edge sampler** from order \(1/m!\) to
\((m!)^{-1/2+o(1)}\). Its two-shot decision gap is
\(\delta_{\rm F}^2/(m-1)=(m!)^{-1+o(1)}\): **still far too small**.
It is not a better one-copy decision algorithm than using the full
one-copy Fourier information directly. The point is to supply a
group-aware benchmark for edge prediction. Even relative to this
small signal, the transforms and interval preparations can be synthesized
to sufficient accuracy using \(O(m\log m)\) precision bits and polynomial
gates; the cost of statistically resolving the gap is not polynomial.

## How many point images can be read before joint decoding?

Suppose the same fixed \(k\) distinct source points of \(g\) are read
**in each copy** before any other decoding. We may retain the entire
postmeasurement state and record, and allow an *arbitrary* subsequent
joint measurement. The following bounds concern this architecture only.
Here \(k\) denotes a number of points, not a permutation.

Let \(f_k\) be the fraction of coherent rows left. For a uniform
permutation to square to the identity on these \(k\) marked images,
they must be fixed points, internal transpositions, or paired to
unmarked images. Counting these cases gives
\[
 f_k=\binom{m}{k}^{-1}
   \sum_{\substack{F+2a+b=k\\0\le b\le m-k}}
       \frac{1}{F!\,2^a a!\, b!}.
\]
Indeed the marked labels admit \(k!/(F!2^a a! b!)\) choices of the
three types and their internal pairs; choosing external partners and
permuting the remaining labels contributes \((m-k)!\). In particular
\(f_0=1,\ f_1=2/m\), and \(f_2=5/[m(m-1)]\) for \(m\ge4\).

**Copy threshold.** For constant error the number of pinched copies
necessary and sufficient *information-theoretically* is
\(\Theta(\log N/f_k)\) as \(m\) grows. The lower bound has the same
order for inverse-polynomial acceptance gap; the upper bound is a
measurement definition, **not** a polynomial circuit.

- Write the single-copy pinched state as \((I+L_s)/d\) on the original
  data space, \(d=2N^2\). The classical outcome is readable there; keeping
  an explicit duplicate flag changes nothing. \(L_s\) is a partial
  signed permutation of fraction \(f_k\), traceless because it toggles
  the flip. Distinct secrets send each row to distinct destinations, so
  \(\operatorname{Tr}L_s L_u/d=f_k\,1_{s=u}\).
  For the uniform mixture \(\sigma_t\) of the \(t\)-fold hidden states,
  \(d^t\operatorname{Tr}(\sigma_t-\tau^{\otimes t})^2
  =[(1+f_k)^t-1]/N\). The acceptance gap is at most half its square
  root. For gap \(\epsilon\) in the common direction this requires
  \(t\ge\log(1+4N\epsilon^2)/\log(1+f_k)\).
- For a given secret the \(+1,-1\) eigenvalues of \(L_s\) have equal
  multiplicity on its support. The pinched state has rank
  \(d(1-f_k/2)\). Project onto the span of the \(N\) candidate tensor
  supports: every hidden input accepts with certainty, null with
  probability at most \(N(1-f_k/2)^t\). Taking
  \(t\ge 2\log(3N)/f_k\) gives null acceptance at most \(1/3\).

Consequently reading **one** image leaves a constant-gap joint test
possible with \(\Theta(m\log(m!))\) copies; any fixed number of images
still permits polynomial copies. But if the number read in each copy
grows without bound, polynomial copies cannot give inverse-polynomial
gap. For \(k\le m/2\) the sum is at most \(e^{5/2}\), while
\(\binom{m}{k}\) grows faster than any fixed power of \(m\) if \(k\to
\infty\); for larger \(k\), use monotonicity of survival. This does
not cover coherent point queries with no readout, adaptive choices based
on earlier joint information, or circuits which first operate across copies.

The [exact enumeration and density-matrix checks](tests/test_gi_point_signal.py)
test the independent two-sided relabelings, the physical sampler, the
conditional distances, the counting formula, and both spectral identities.
The open constructive target is a **group-aware joint readout of even
one edge with inverse-polynomial correlation**, not the count of surviving
rows or a projection onto a span given at zero cost.

## Which signal should a circuit optimize?

There is an exact low-dimensional target for that experiment. Let
\(\sigma_s\) be one pinched state above (including \(k=0\), no readout).
For a real \(m\times m\) matrix \(B\) with zero row and column sums, set
\[
 b(s)=\sum_i B_{i,s(i)},\qquad
 T(B)=\frac1N\sum_s b(s)\,\sigma_s^{\otimes t}.
\]
Then for any two such matrices \(B,C\),
\[
 d^t\operatorname{Tr}\big(T(B)T(C)\big)
  =\frac{(1+f_k)^t-1}{N(m-1)}\,\langle B,C\rangle_F .
\]
Indeed \(\mathbb E_s b(s)=0\). Splitting the second moment
\(\mathbb E_s b(s)c(s)\) into same and distinct source vertices gives
\(\langle B,C\rangle_F/(m-1)\): two distinct sources have uniform
distinct images. Insert the pairwise state overlaps from the copy proof
to obtain the formula. Thus these operators span exactly \((m-1)^2\)
directions for \(t\ge1\), with the same nonzero singular scale.

To see why this matters, take \(B_{ij}=(e_i-\mathbf1/m)(e_j-\mathbf1/m)^T\);
its score is precisely \(1_{s(i)=j}-1/m\). An edge-output circuit with
effects \(E_{ij}\) has correlation
\(\delta=\sum_{ij}\operatorname{Tr}(E_{ij}T(B_{ij}))\). This supplies
a concrete objective for looking for a structured circuit: it only needs
overlap with the *point-image* component, not all of the permutation
labels in the full likelihood operator. The effective number of directions
is polynomial, but their matrices act on a space of dimension \(d^t\).
Their Hilbert–Schmidt normalization includes \(d^t\); this identity does
**not** give an efficient circuit for measuring them or a free quantum
change of basis. That implementation is the remaining question.
