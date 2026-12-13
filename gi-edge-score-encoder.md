# Turning the point score into a pair of vertex registers

The [point-score identity](gi-point-detector.md#which-signal-should-a-circuit-optimize)
can be implemented as a quantum change of coordinates. In the new coordinates,
two physical copies contain a small register with a simple interpretation: its
two vertices are more likely than chance to form a hidden pair. **This does not
give inverse-polynomial overall advantage.** The change of coordinates is
efficient; the probability that the supplied mixed state lands in those
coordinates is small. We calculate both probabilities, including the branches
where the procedure returns a random pair.

## Encoding the entire score space, without a permutation table

Let \(N=m!\), \(d=2N^2\), \(D=d^t\), \(q=2^t-1\), and \(r=m-1\). We get
copies of \(\rho_s=(I+R_{h_s})/d\), all for the same unknown permutation
\(s\); \(h_s=(s,s^{-1},1)\) is the cross-half swap. A **logical** input is
an amplitude matrix \(B\) on two vertex registers, with all row and column
sums zero. Write \(V\) for this \(r^2\)-dimensional subspace, and \(P\)
for its projector, \((I-\mathbf 1\mathbf 1^*/m)^{\otimes2}\).
Its response to a known permutation \(u\) is \(b(u)=\sum_i B_{i,u(i)}\).
The elementary permutation second moment is
\(\sum_u |b(u)|^2=N\|B\|_F^2/r\): the equal-row terms and distinct-row
terms in the square have respective weights \(1/m\) and \(1/[m(m-1)]\);
zero row and column sums cancel the off-diagonal sums.

There is an isometry \(W\) from \(V\) to **two** banks of \(t\) regular
registers each. For \(x\in G^t\), let \(xh_u^J\) mean right-multiply by
\(h_u\) precisely on the coordinates of a nonempty subset \(J\). Then
\[
 W|B\rangle=\sqrt{\frac r{NqD}}\sum_{u,\,J\ne\varnothing,\,x}
               b(u)\,|x,xh_u^J\rangle .
\]
This is precisely \(\sqrt{NDr/q}\,\operatorname{vec}(T(B))\), with
\(T(B)=N^{-1}\sum_u b(u)\rho_u^{\otimes t}\): expand the tensor product
and cancel the empty mask using \(\sum_u b(u)=0\). Vectorizing just means
using the row and column indices of a matrix as the two quantum registers.

Here is a uniform polynomial-gate implementation, including the inverse:

1. Prepare a uniform known permutation \(u\) coherently. Controlled by it,
   undo the preparation of \(m^{-1/2}\sum_i|i,u(i)\rangle\) on the two
   input vertex registers. Flag the result when both registers are zero.
   The flagged map sends \(B\) to \(\sum_u b(u)|u\rangle/\sqrt{Nm}\).
2. The preceding second moment says that **every** unit input in \(V\)
   has the same success probability \(1/[m(m-1)]\). Amplify this known
   singular value using reflections about the input subspace and the
   flag, with \(O(m\log(1/\epsilon))\) applications for error \(\epsilon\).
   The input-subspace reflection only tests initialized workspace and
   orthogonality of each vertex register to the known uniform vector; it
   does not reflect about the unknown \(B\). Fix the common output phase.
3. Append uniform \(J\ne\varnothing\) and \(x\), compute \(y=xh_u^J\),
   and erase \(J,u\) reversibly. The right differences \(x_a^{-1}y_a\)
   reveal the nonempty mask and its common involution, which reveals \(u\).
   Uniform permutation unranking and all group operations have cost
   polynomial in \(m,t,\log(1/\epsilon)\). No factorial list is loaded.

This construction maps *logical input to operator amplitudes*. Reflecting
about its range on two banks is efficient too. But a supplied mixed state
is not a coherent vectorization of its own density matrix.

## The physical readout and its success probability

Apply the inverse change of coordinates to **two independent supplied
banks with the same secret**. If the range test succeeds, measure the
two logical vertices; otherwise emit an independent uniform pair.
On null input, the flag probability is exactly \(r^2/D^2\), by rank.
On hidden input it is at most \(r^2(2^t/D)^2\), since the largest
eigenvalue of each bank is \(2^t/D\). Even a perfect answer on every flag
would not rescue this particular readout.

For two supplied copies (\(t=1\)), one can see *what* the flag recovers.
Let \(L_s|i,j\rangle=|s^{-1}(j),s(i)\rangle\): a swap of the two logical
registers with the secret changing their vertex labels. Then
\[
 W^\dagger(\rho_s\otimes\rho_s)W=P(I+L_s)P/d^2.
\]
Indeed, a flip on just one physical register changes the parity of
\(x^{-1}y\) and leaves the encoded subspace. Simultaneous flips conjugate
\(h_u\) to \(h_{s u^{-1}s}\); on centered score amplitudes this is exactly
\(L_s\). The identity contributes \(P\). Since the trace of a swap on
two \(r\)-dimensional spaces is \(r\), the flag has probability \(mr/d^2\).
On flag, measuring the two vertices gives a correct pair with probability
\(2(m-1)/m^2\): on a correct edge the two diagonal contributions are both
\((1-1/m)^2\), before normalization. The **unconditional** excess over
guessing is \(r(m-2)/(m d^2)\).

For \(m=3\), two copies predict correctly \(4/9\) of the time *on flag*,
against \(1/3\) by chance. Only \(1/864\) of runs flag, so the gain on all
runs is \(1/7776\). With four supplied copies the conditional accuracy
increases to \(118/231\), but the overall gain falls to \(41/362797056\).
All figures here are analytic, with [independent finite matrix checks](tests/test_gi_edge_score_encoder.py).

### Keeping the absolute coordinate

There is a cheaper way to lose less signal at \(t=1\). Instead of projecting
the absolute coordinate \(x\) onto its uniform superposition, keep it as
a full group register. In \(W\) omit the uniform \(x\)-preparation and
map \(|x,B\rangle\) to \(\sqrt{r/N}\sum_u b(u)|x,xh_u\rangle\).
Call this isometry \(W'\). The same parity argument gives the exact pullback
\[
 (W')^\dagger(\rho_s\otimes\rho_s)W'
   =[I\otimes P+R_{h_s}\otimes L_sP]/d^2.
\]
The flag is now \(r^2/d\) on **both** promises. Simply ignoring \(x\)
loses *all* the signal since \(\operatorname{Tr}R_{h_s}=0\). Instead,
apply the [signed class filter](gi-edge-coupling.md) at degree \(m\) to \(x\).
On \(+\) keep the logical pair; on \(-\) replace its destination uniformly
by a different one; on zero or failure output an independent uniform pair.
Let \(b_m=\sum_{\lambda\vdash m} d_\lambda^3/N^2\).
The positive and negative projector traces against \(R_{h_s}\), divided by
\(d\), are \(+b_m/2,-b_m/2\): their difference is the sign of the class
average and their sum is parity-preserving. The centered edge reward of
\(L_sP\) is \(r^2/m-r/m=r(m-2)/m\) (sum its correct-edge diagonal,
then subtract its trace divided by \(m\)). Replacing a destination changes
a centered reward by a factor \(-1/(m-1)\). Hence this efficient spectator
readout has unconditional bias
\[
                         \delta_{\rm spectator}=b_m(m-2)/(2d).
\]
For \(m=3\) the gain is \(5/2592\), fifteen times the single-range readout.
This is not competitive with the [optimal one-copy predictor](gi-edge-benchmark.md).
It identifies a specific obstacle: keeping more dimensions is useful only
if we can also read the sign correlation they carry. A
[full-coordinate extension](gi-edge-spectators.md) gains a further factor
of \(2m!\), but proves that keeping only this simultaneous-flip term is
exactly equivalent to starting with just one hidden copy.

## Renormalization is not free: exact check for any number of copies

Write \(a_u(i,j)=1_{u(i)=j}-1/m\), \(I_m\) for the number of involutions
of \(S_m\), **including the identity**, and
\[
 A=3^t-2^t,\quad B'=4^t-2\,3^t+2^t,\quad C=8^t-3\,4^t+2\,2^t.
\]
For the uniform-absolute-coordinate \(W\) above, the flag and the joint
flag-and-correct probabilities are respectively \(r/(NqD^2)\) times
\[
 A N m+B'I_m r+Cr,\qquad
 2ANr/m+B'[(m-2)I_{m-1}+I_m/m]+Cr^2/m .
\]
To verify, put \(U_u=I+R_{h_u}\). The normalized regular trace of
\(U_u U_s U_v U_s\) is
\(2+2\,1_{u=s}+2\,1_{v=s}+1_{u=v}+1_{v=s u^{-1}s}\):
only group words equal to the identity survive. Raise this scalar to
the \(t\)-th power, multiply by \(|a_u\rangle\langle a_v|\), and sum.
One-index terms cancel by centering. The remaining terms are
\(A\) times the sum of the diagonal and twisted-swap kernels, \(B'\)
times their intersection (\((s^{-1}u)^2=1,\ u=v\)), and \(C\) times
the planted term \(u=v=s\). The diagonal frame sums to \((N/r)P\);
the planted vector has norm squared \(r\). In the intersection the
total number of matching vertices is \(m I_{m-1}\), by choosing a
fixed vertex of an involution. These counts yield the displayed masses.
They apply to this specified isometry, not an upper bound on arbitrary
joint measurements. The [joint edge PGM](gi-edge-benchmark.md) avoids
this rank loss information-theoretically; its efficient synthesis is open.
