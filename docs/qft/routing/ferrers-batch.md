# A coherent sweep over all possible last boxes

Here is a proposed circuit, subject to review. Given the
[collective row circuits](ferrers-star.md), each of these
transformations takes $n\,\mathrm{polylog}((n+2)/\epsilon)$
bounded-arity gates with no indexed memory. Error includes
cleanup in operator norm on the indicated inputs.

* Append a given last box to the physical highest word of a
  prefix and erase the last box label. In reverse, separate the
  actual last Young box from the word.
* For fixed $\mu$ implement $W$ in the
  [whole-cut calculation](ferrers-sum.md). Start with a highest
  word of histogram $\mu+e_r$ and tag $r$. Finish with the tag
  entangled with changed colors and no extra copy of $r$.

One row per call would still take too many calls. We solve that
problem with a triangular linear system. It initially leaves a
record of the original box. We erase it by reading successive
bits of the content from a partially undone sweep.

## 1. Common form

Order slices by decreasing, distinct integer keys $t_1,\ldots,t_d$
of magnitude $O(n)$, $d=O(n)$. A row $T_{a,j}$ maps slices
$a,\ldots,j-1$ to $j$. From each allowed starting vector $z_r^r$
in slice $r$ the recursion for $a\le r<j$, $\delta=t_r-t_j$, is
$$
 \begin{split}
  T_{a,j}^\dagger T_{a,j} z_r^{j-1}&=\delta z_r^{j-1},\\
  z_r^j&=\sqrt{\delta/(1+\delta)}\,z_r^{j-1}
       +\frac{T_{a,j}z_r^{j-1}}{\sqrt{\delta(1+\delta)}} .
 \end{split}                                                     \tag{1}
$$
At its own start $T_{a,r}^\dagger z_r^r=0$. Starts have mutually
orthogonal invariant types. For $a\le r\le k\le j$ take the
common promise of all types for starts in $[a,k]$. On this
whole promise, $T_{a,j}$ has a blank-work block at scale
$$
                 B_{a,j}=C\sqrt{t_a-t_j}                        \tag{2}
$$
for an absolute $C$ and $a<j$. An empty row is zero. Forward and
adjoint block errors include leakage.

**Appending.** In the [last-letter calculation](ferrers-hits.md#2-what-a-visible-word-color-says-about-the-last-box)
fix the full histogram $\alpha$ and open the nonempty colors in
reverse order. Use original color indices $i$ in this paragraph,
so the key is $-c_i=i-\alpha_i$. Slice $i$ is the residual
histogram $\alpha-e_i$ with tag $i$. At color $i$ the row is
$-(F_{bi})_{b>i}$ restricted to earlier slices in the window.
For a true last box $s$ put $h=\sum_i h_i\otimes|i\rangle$.
The starting vector is the normalized $h_s$ and the running vector
is the normalized restriction to the opened slices. Indeed
$$
       -\sum_{b>i}F_{bi} h_b=(c_i-c_s)h_i,\qquad
                         -F_{ib}h_i=h_b\quad (b>i).
$$
Thus the two vectors give exactly the singular pair in (1),
including its sign. All components before the start in the
adjoint are zero. At its own start the residual word is highest.
The promised types are $\alpha-e_s$ and the
[residual cap and circuit](ferrers-star.md) give (2). On completion
the tag is the physical final letter. For alternating words apply
sorting parity at both ends and the known sign for appending
the original color, as in the last-letter calculation.

**Dual sweep.** Use ordinary color order, $t_i=\mu_i-i$, slices
$\mu+e_i$, and row $T_{a,j}=(F_{ji})_{a\le i<j}$. Zero padding
is allowed. The starting type is $\sigma=\mu+e_r$.
The [whole-word recursion](ferrers-sum.md) gives (1) since its
$g_j-1=t_r-t_j$. Widening the input interval on the left
adds zero terms to the vector. It also adds zero components
to the adjoint on the trajectory by dominance, since a slice
$i<r$ cannot occur in type $\sigma$.

The cap holds on the **whole** type for $a\le r\le k\le j$.
For $r=j$ no leaf occurs. Otherwise on each leaf the first
$j-1$ counts saturate dominance, hence every $F_{ij}$ with
$i<j$ kills it. The Gram matrix has entries $F_{ib}-[i=b]\mu_j$
for $a\le i,b<j$ by commuting the two color operators.
The [dual star bound](ferrers-star.md#4-the-opposite-orientation)
on the first part is $\nu_1+j-a-1$ on each color type $\nu$
of that interval. Since the earlier counts are fixed and
$\sigma=\mu+e_r$, dominance at $a$ gives $\nu_1\le\mu_a+1$.
The Gram norm is therefore at most $t_a-t_j$.
This argument needs no knowledge of $r$ in the circuit.

## 2. A long ordered product of weak rotations

Suppose at step $j$ the earlier slices $v$ and the new one $x_j$
undergo the Cayley rotation
$$
       y_j-x_j=Q_j(v+v'),\qquad v'-v=-Q_j^\dagger(x_j+y_j).
                                                                    \tag{3}
$$
Here $v'$ and $y_j$ are the outputs at this step. This is unitary
by cancellation of the real cross terms, and the equations solve
uniquely since $I+Q_jQ_j^\dagger$ is invertible. In a singular
plane it turns by twice the arctangent of the singular value.
Some steps may be identity. Write $Q$ for the strictly lower
matrix of these rows and take
$$
       \|Q_j\|\le b_j,\qquad L=\sum_j b_j^2 .
$$
Assume we can call one row at scale $b_j$ in superposition
over $j$, including its inverse circuit. Assume $L$ is at most
polylogarithmic and the list of scales is efficiently computable.

**Linear system.** Let $u_j=y_j-x_j$ be the increment when
slice $j$ first opens. Use $D$ for the block diagonal of
$QQ^\dagger$, $N$ for its strict lower part, and $R=2N+D$.
At entry to step $j$ the earlier state consists of the earlier
$x_i+u_i$ with corrections $-Q_i^\dagger(2x_i+u_i)$ from
$i<j$. Substitution in (3) gives
$$
 \boxed{\begin{split}
        M u &=2(Q-R)x,\qquad M=I-2Q+R,\\
        U x &= x+u-Q^\dagger(2x+u).
 \end{split}}                                                     \tag{4}
$$
The second line returns the entire final state.

**Conditioning.** We have $\|Q\|\le\sqrt L$ and
$\|N\|\le\lceil\log_2 d\rceil L$ by decomposing the strict
triangle into levels of disjoint rectangles. For the inverse,
solve $Mu=f$ with zero initial input by adding $f_j$ on the
right of the first equation in (3). Put
$S_j=(I+Q_jQ_j^\dagger)^{-1}$. Each step is the old unitary
plus an injection $(-Q_j^\dagger S_j f_j,S_j f_j)$, of norm at
most $\|f_j\|$. The head of the unforced output is
$2S_j Q_j v$ and the earlier part is
$v-2Q_j^\dagger S_j Q_j v$. The inner product of that output
with the injection is $\langle Q_j v,S_j f_j\rangle$.
If $T$ is the largest intermediate norm, summing energy
increments to the maximizing step gives
$$
       T^2\le\|f\|^2+2T\sqrt L\|f\|,\qquad
       \|u\|\le\|f\|+2\sqrt L T .
$$
Thus $\|M^{-1}\|\le 1+2\sqrt L(\sqrt L+\sqrt{1+L})$.
No commutativity of the rows was used.

**Implementing (4).** Prepare a row label with amplitudes
$b_j/\sqrt L$, pad with a failure flag for a public bound,
apply the row block and erase the label against the output
slice. This gives $Q$ at scale $\sqrt L$. This erasure uses
the output *row*, which is present in the result. Project
the input to $i<j$ using a success flag. Prepare the label
distribution by a balanced tree of partial sums, computed,
routed and cleared in $\widetilde O(n)$ gates. For coherent
classical controls the tree can be traversed by one scan per
depth. No random access is needed.

For a level of $N$, keep the dyadic interval name of the input
and enforce the same name at the output with opposite half and
proper orientation. This selects the disjoint rectangles in one
use of $QQ^\dagger$. Equality of input and output slice selects
$D$. Products use fresh work and sums use superposition with
signed weights. Consequently $M$ has a block at some public
polylogarithmic scale $B$.

For $X=M/B$ approximate $M^{-1}$ by
$$
       \frac1B\sum_{\ell=0}^{p-1}(I-X^\dagger X)^\ell X^\dagger .
                                                                    \tag{5}
$$
On the promise the error is at most
$\|M^{-1}\|\exp[-p/(B\|M^{-1}\|)^2]$. The complementary Gram
$I-X^\dagger X$ has a unit-scale block by applying the circuit
for $X$, flagging nonblank work as success, then reversing
the circuit and requiring blank work. The same holds for any
blocked contraction. Thus polylogarithmic $p$ suffices, at
polylogarithmic total scale. The ideal matrices and their
adjoints preserve the promise. Products of implemented corners
may be compared on that promise by telescoping against the ideal
products. Even the exact complementary Gram of an approximate
block is a contraction on the entire space.

Finally (4) gives a block for a unitary on the promise at
polylogarithmic scale. Pad its success amplitude down to
$\sin(\pi/(4h+2))$ for a public polylogarithmic $h$, and use
$h$ rounds of oblivious amplitude amplification. On a singular
plane the good amplitude is $\sin((2h+1)\arcsin x)$ for input
singular value $x$. For robustness, the success polynomial is
a Chebyshev polynomial up to sign on the Hermitian dilation
of the block. The Chebyshev recurrence bounds its error on the
promise by $O((2h+1)^2)$ times the forward and adjoint block
errors. Indeed an error inserted at recurrence step $l$ propagates
by the second-kind polynomial of degree at most $2h+1-l$, of
norm at most $2h+2-l$ on a contraction. A good-block error
$\eta$ from an isometry leaves at most $\sqrt{2\eta}$ norm
in other work. The construction also gives the inverse on the
image by reversing the unitary.

## 3. Running a distant part without the starting label

Suppose we only know $t_r\in[l,l+w]$ for an integer $w\ge1$.
Let $a$ be the first index with $t_a\le l+w$ and $k$ the
last with $t_k\ge l-w$. Thus $a\le r\le k$. We can run a
single batch for **all** the steps $j>k$ from $z_r^k$ to
$z_r^d$, with its reverse, using just this interval.
In fact for $D_j=t_a-t_j$ we have
$$
        D_j/2\le\delta=t_r-t_j\le D_j,\qquad
        \sum_{j>k}1/D_j\le1+\log(1+\max t_i-\min t_i).
                                                                    \tag{6}
$$
The buffer of width $w$ gives the factor two even when
there are large gaps in the available contents.

For $T=T_{a,j}$ take the half-angle row
$$
      Q_j=T f(T^\dagger T),\qquad
      f(x)=\sqrt{1+1/x}-1
          =\int_0^1\frac{ds}{2\sqrt x\sqrt{x+s}} .
                                                                    \tag{7}
$$
Only the values at (6) are prescribed. There the singular
value of $Q_j$ is $\sqrt{\delta+1}-\sqrt\delta$, so (3) is
exactly (1) with the correct orientation. Use a polynomial
extension as follows to avoid the pole.

Put $b=B_{a,j}^2=C^2 D_j$ and $P=I-T^\dagger T/b$. Expand
each inverse square root in the integrand about $b$ and $b+s$
respectively, keeping degrees $0,\ldots,p-1$ in each. This
gives a polynomial in $P$ with coefficients
$$
 \frac{\binom{2u}u\binom{2v}v}{4^{u+v}}
       \int_0^1\frac{(b/(b+s))^v}{2\sqrt{b(b+s)}}\,ds
                 \quad\text{at power }u+v .
$$
These nonnegative weights are at most $1/(2b)$. They can be
computed by integrating the power of $b+s$ explicitly. On (6)
the expansion ratios are at most $1-1/(2C^2)$, so the error is
$O(e^{-\Omega(p)}/b)$ with absolute constants. Elsewhere the
truncation is simply a choice of rotation. The unit-scale block
for $P$ in §2 now gives the polynomial row at scale
$b_j=p^2/(2\sqrt b)$. Consequently $L=O(p^4\log(2n))$.
With $p=O(\log((n+2)/\epsilon'))$ the batch error on (1) is
at most $\epsilon'$ after adjusting constants. Indeed a change
of size $\eta$ in a half-angle singular value changes the
rotation by at most $2\eta$ on the corresponding plane. Sum
these errors on the ideal trajectories and use (4) for the
product of the actual polynomial rotations. No accuracy is
needed for (7) at singular values near zero.

To do the entire forward sweep with $r$ still available,
use $a=k=r$ and $D_j=t_r-t_j$. The same proof applies.

## 4. Erasing the starting label by interval refinement

A stored start is useful in the forward direction and dangerous
in the inverse. An inverse controlled by a new display label can
leak after the slot test. Instead, **compute the start from the
final state itself**. An approximate interval can be refined
coherently without a decision at a sharp internal boundary.

Start with the full key interval, enlarged to integer power-of-two
width. For each interval $[l,l+w]$ computed so far, undo the
suffix of §3 to get $z_r^k$. On the earlier slices $a,\ldots,k-1$
and on slice $k$ respectively use the two blocks of
$$
       E=\frac{T_{a,k}^\dagger T_{a,k}\ \oplus\
                        T_{a,k} T_{a,k}^\dagger}{2 C^2 w}.
                                                                    \tag{8}
$$
For $a=k$ take zero. Since $t_a-t_k\le2w$, (2) gives a
unit-scale block by using the row twice. Use the square of
the off-diagonal Hermitian dilation to retain the coherent
direct sum. By (1) both components of $z_r^k$ have the **same**
eigenvalue
$$
                         (t_r-t_k)/(2 C^2 w) .
$$
This also holds at $r=k$ by the adjoint null-space identity.

Estimate this eigenvalue to additive $1/(32 C^2)$ with squared
failure norm at most $\xi$. For instance simulate $\exp(iE)$
and use independent coherent Hadamard tests with success probability
$(1+\sin E)/2$ on an eigenvector. On $[0,1]$ the sine derivative
is at least $1/2$. Therefore $O_C(\log(2/\xi))$ copies of
the test register suffice by the binomial tail bound. Keep the
results. For the simulation, divide time into two halves, use
the Taylor polynomial of the block with total absolute weights
below two per half, pad to two and amplify once as in §2.
A logarithmic degree in inverse error suffices. The word is
unchanged in the ideal tests. Restore the suffix and keep the
old interval and test registers as history.

The inferred key is within $w/16$ on good results. Budget at
most another $w/32$ for arithmetic. For $w\ge4$ take an interval
of width $w/2$ centered at the nearest integer to the estimate.
It contains $t_r$ since $3w/32+1/2\le w/4$. For $w\le2$ round
the estimate to get the exact integer. A scan gives the unique
start. Invalid intervals or empty sets of compatible keys can
use any fixed fallback. The refinement has $O(\log(2n))$ levels.

Finally make the following unitary circuit.

1. Copy $r$ before running the batch with known start in §3.
2. Run interval refinement on $z_r^d$ without this copy. XOR
   the computed start into the copy.
3. Reverse the refinement, including all tests and histories.

For an error bound compare to ideal refinement stopped on the
first bad estimate. Different test histories are orthogonal.
At a given history the remaining ideal components for different
starts are on orthogonal invariant types. Thus the norm of
newly bad branches is at most $\sqrt\xi$ per level on any
superposition. The circuit after a bad estimate can be arbitrary,
at cost at most twice that norm by a hybrid. The other circuit
errors sum on good prefixes and the inverse uses the same
forward bound by unitarity. Equivalently, compare the XOR to
correct clearing on the ideal refined state, then undo the
actual refinement. Take $\sqrt{\xi}$ and all clean synthesis
errors small constant shares of $\epsilon/\log(2n)$ per level.
All inner tolerances in §§2–3 can be inverse-polynomial shares
in $n$ and $1/\epsilon$. There is a constant number of nested
polynomial constructions. Refinement does not call itself.

All choices of interval endpoints and row parameters require
only scans or ordinary arithmetic with polylogarithmic precision.
The maximum number of row calls on the entire computation is
polylogarithmic, including reverse computation. This proves the
claimed bound assuming the row circuits. The scale of the hit
Hamiltonian is a separate issue, as seen in the
[balanced parity obstruction](ferrers-norm.md).

## 5. Checks and scope

The [matrix reference](../../../experiments/ferrers_batch.py)
and [tests](../../../tests/test_ferrers_batch.py) compare (4)
with explicit products on noncommuting complex blocks and
check the inverse bound. They test the polynomial for (7)
over scales through $10^6$. For both orientations in §1 the
tests run all choices of the left endpoint and probe row on
selected diagrams, including $(3,2,1)$ for appending. They
check the full probe equation on the columns for **all** starts
in each interval, including the zero eigenvalue at its right end.
The exhaustive interval checks use exact dense half angles.
Separate end-to-end matrix checks for the refinement use 384
terms in each inverse square root, a bounded completion, and
deliberately biased coarse estimates. These checks use dense
linear solves. They do not build a gate-level inverse or
certify the asymptotic costs.
