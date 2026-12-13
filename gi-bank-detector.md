# Where a hidden-swap measurement must couple its two data banks

**12 December 2026.** This is a restriction on a proposed family of
one-bit detectors, not a lower bound against all quantum circuits.
In the [supplied-state promise](gi-pgm-note.md#1-model-and-notation),
write \(N=m!\) and let \(s\in S_m\) be the fixed hidden matching.
On each copy first swap its two permutation registers conditional on
its flip bit. Call the resulting registers \(F,A,B\). Give one party
all \(F,A\) registers, and another party all \(B\) registers. Both can
jointly process arbitrarily many copies *within their bank*. The cut is
defined **after** the known coordinate change.

For any binary measurement that is PPT across this cut (both outcome
effects remain positive under transposition on the second bank), its
acceptance-probability gap on \(t\) copies obeys
\[
 |p_s-p_0|\le \min\!\left(1,\frac{(1+1/N)^t-1}{2}\right).
\]
The bound holds even if the measurement is tailored to a known \(s\).
In particular it covers arbitrary communication of classical outcomes
between the banks (LOCC, without pre-shared entanglement). Polynomially
many copies cannot give inverse-polynomial advantage in this family.

### Why the gap becomes small

Right multiplication by the hidden involution in the new coordinates
flips \(F\) and maps \((a,b)\mapsto(bs^{-1},as)\) (check both incoming
flip values). Thus, with \(X\) the bit flip and \(U_s\) this permutation
of data pairs,
\[
 \tau=I/(2N^2),\qquad \rho_s=(I+X\otimes U_s)/(2N^2).
\]
Let \(\Gamma\) transpose **only the second data index** in the group
basis. Transposing the matrix units gives
\[
 U_s^\Gamma=\sum_{a,b}|bs^{-1},b\rangle\langle a,as|
   =N|\Phi_s\rangle\langle\Phi_s|,\qquad
 |\Phi_s\rangle=N^{-1/2}\sum_a |a,as\rangle .
\]
So \(\|(\rho_s-\tau)^\Gamma\|_1=1/N\), whereas \(\|\tau^\Gamma\|_1=1\).
Expand \((\tau+(\rho_s-\tau))^{\otimes t}-\tau^{\otimes t}\) by nonempty
subsets. Multiplicativity of the trace norm on tensor products and the
triangle inequality bound the trace norm after transposition by
\(B_t=(1+1/N)^t-1\). For accepting effect \(E\), put \(M=2E-I\).
The difference of the input states is traceless, so the gap is bounded by
\(\|M^\Gamma\|_\infty B_t/2\), by the transpose trace identity and norm
duality. For PPT effects, \(0\le E^\Gamma\le I\), giving the claimed bound.

If a normalized \(|\Phi_s\rangle\) were supplied, measuring both labels
and computing their ratio would give \(s\) exactly. This is not a
preparation circuit: partial transposition is not a physical channel,
and for \(N>1\) the putative state \(\rho_s^\Gamma\) actually has the
negative eigenvalue \((1-N)/(2N^2)\). Conversely, if \(s\) *is known*,
the unrestricted global observable \(X\otimes U_s\) gives an acceptance
gap of \(1/2\) in a single copy; its partial-transpose norm is \(N\).

### A physical check and an entanglement budget

Measure \(X\) on the flip and the computational basis on both banks.
Communicate the results and form \(r=a^{-1}b\). The draw \(r\) is uniform
in both cases. The minus outcome, jointly with \(r\), has mass
\(1/(2N)\) under null, and the same mass for \(r\ne s\) but **zero**
for \(r=s\) under hidden. This follows directly from the fixed points
of \(U_s\). For known \(s\), accept hidden unless a minus outcome at
\(r=s\) has appeared: the gap is \(1-(1-1/(2N))^t\), attaining the
PPT upper bound at one copy and its leading term for \(t=o(N)\).
For unknown \(s\), accept if *any* group element is missing among
the minus outcomes. Hidden always accepts; a union bound gives null
acceptance at most \(N e^{-t/(2N)}\). This is a constructive collective
classical decision rule, but uses factorially many samples for reliable
detection, not the polynomial detector sought.

More generally, if the banks start with \(e\) Bell pairs, the
partial-transpose trace norm of that extra resource is \(2^e\).
Apply the same PPT bound on the enlarged cut: the gap is at most
\(2^e B_t/2\). At polynomial \(t\), inverse-polynomial gap requires
\(e\ge\log_2(m!)-O(\log m)\) in an entanglement-assisted LOCC
implementation. This is *not* an exponential gate lower bound: the
required number of Bell pairs is only of order \(m\log m\).

[Matthews and Winter](https://arxiv.org/abs/0710.4113) analyze related
many-copy LOCC discrimination for extremal Werner states. Their two
hypotheses are not this flip-flagged hidden swap versus maximally mixed
null; the inequality above is derived directly for the present model.
The [dense checks](tests/test_gi_bank_detector.py) start from literal
wreath multiplication and transpose the actual data-bank matrix indices.
