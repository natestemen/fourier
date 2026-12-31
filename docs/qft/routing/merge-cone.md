# Confining the remaining obstruction to small hole counts

Use the [symmetric reservoir](merge-reservoir.md) at balance.
Let $L=2+\lceil\log((k+2)/\epsilon)\rceil$ and let
$0<\delta<1/8$ have $\delta^{-1}=\mathrm{poly}(L)$.

**One quasilinear circuit** for the physical signed gate
works on the linear span of the following two input spaces,
with unrestricted output ranks.
$$
   \min(\alpha_1,\beta_1)\le(1-\delta)k
                   \qquad\text{or}\qquad h\ge\delta k .
$$
Here $h$ is the initial hole count. No carrier or rank flag
is retained. In particular both marked first rows may equal
$k$ in the second space. This enlargement uses locality in
the number of holes on a short final parameter interval,
even though the full connection is dense. It is important to
run that interval **first** on the input.

## 1. A uniform estimate, including near the pole

Write $j$ for the current number of holes and $D_j$ for
the corresponding block of the positive single deletion
from the [two-resolvent estimate](merge-vacuum.md#2-a-sharper-norm-from-two-resolvents).
For every marked pair and $0\le s=\sqrt{k/p}\le1$,
$$
               \|s^3D_j/k\|\le
                 \exp\left(\frac{C}{j+1}-c\frac jk\right).      \tag{1}
$$
Here and below the constants are absolute. Indeed the
backward proposal sum is at most one. For the forward sum
use $T=p+j+1$, $\nu_1\le k-j$ and the marked width at most
$k$. For $k\le p\le2k$ the bound there is at most
$$
 (1+1/p)\frac j{p+j+1-k}-\frac jp+
        \frac{k-j}{p(T-\nu_1+1)}
 \le 1-\frac j{2k}+\frac{C}{j+1}.
$$
For $p>2k$ use $j/(p+j+1-k)\le1/2$ instead and enlarge
$C$ if necessary. The remaining content square root costs
$\exp(O(1/(j+1)))$. In the occupied log difference the
first row contributes at most
$C\sum_{v\ge0}(j+1+v)^{-2}\le C'/(j+1)$ by distinct column
positions. Every subsequent row has length at most $k/2$,
hence contributes $O(k^{-2})$ per box. This proves (1).
The unscaled $\|D_j\|$ is polynomial in $k$ by the same
formula, the strip products bounded by two and the physical
unweighted edge bound.

The [order average](merge-vacuum.md#1-a-comparison-for-every-deletion-length)
therefore gives the following estimate on the connection
between counts $j$ and $j+m$.
$$
        \|\mathcal A_{j+m,j}\|
            \le k^{C_1}\exp[-c_1 m(j+m-1)/k] .                 \tag{2}
$$
Use one unscaled factor and (1) on all the others, absorbing
the harmonic sum into the prefactor. Shrink $c_1$ to cover
$m=1$ and adjust constants for small $k$. Orthogonal rank
blocks and a sum over $m$ also give polynomial total norm
**without a spectral promise**.

## 2. Band the last interval, on every type at once

Use the uniform expressions of [the lifted circuit](merge-reservoir.md#5-the-ordered-determinant-connection)
with $M=\lceil C_2 L/\delta\rceil$, taking smaller constant
margins if needed. Write $\widetilde{\mathcal A}$ for its
ideal generator at the uniform law. It preserves the
physical code on all types, even outside the promise. The
cutoffs use full sums of spectral functions over the
occupied and marked slots and the last-slot function acts
before deletion. These preserve the marked types in the
complete step. The singular contraction of a step still
changes the hole count by one, since its odd dilation function
has lower block of the form $B g(B^\dagger B)$. Thus the
generator has bandwidth $M$ and norm at most $k B_L$ with
$B_L=\mathrm{poly}(L)$ on the entire space by the sample
scale bounds.

For counts $j\ge\delta k/4$ the denominators before cutoff
are bounded below by $c_2\delta$ at any marked width.
For the scaled step (1) gives a gap $\Omega(\delta)$, also
after the $O(M/(k\delta))$ relative perturbation in a short
length-dependent step. Assume $k$ above a fixed polynomial
in $L$, as in the reservoir proof. Use margins small enough
to preserve these high-count steps and the marked width-gap
steps. On counts $\ge\delta k/2$ we obtain
$$
  \|(\mathcal A-\widetilde{\mathcal A})\Pi_{\ge\delta k/2}\|
             \le \epsilon/(100k)
$$
by increasing $C_2$. All terms of length at most $M$ use
only high-count steps in either direction. For longer
transitions use (2) with $j+m\ge\delta k/2$, including
those arriving from a low count in the adjoint. Sum
over lengths and both directions. The same error estimate
holds on the entire marked width-gap promise by the
preceding construction.

## 3. Travel time and composition

Choose an inverse polylogarithmic $\ell>0$ so small that
$\ell k B_L\le \lfloor\delta k/(3M)\rfloor/(4e)$ and
$\ell\le1/4$. Starting at $h\ge\delta k$, no product
of fewer than $\lfloor\delta k/(3M)\rfloor$ banded
generators can reach a count below $\delta k/2$.
The ordered series bounds the amplitude there by
$\exp(-\Omega(\delta k/M))$, uniformly within that
interval, in either time order. This is smaller than any
required inverse polynomial in $k/\epsilon$ after the
stated small-size exclusion.

Apply Duhamel comparing the exact and banded **right**
equations on $[1-\ell,1]$. Put exact propagation on the
left and banded propagation on the right of the generator
difference. Its argument has the preceding tail, where the
global polynomial norm from §1 suffices. On the rest use
§2. The numerical mean-field simulation approximates the
banded propagation on the whole space, so the tail proof
need only address the ideal generator. Split the union by
the orthogonal marked-type projectors for the analysis.
Neither circuit requires such a test.

The remaining path through $1-\ell$ has
$p\ge k/(1-\ell)^2$, so the [off-balance circuit](merge-reservoir.md)
works there on every input. Run it second by composition
of right propagators. This proves the claim. The only
uncovered inputs have **all three**
$h,k-\alpha_1,k-\beta_1<\delta k$. Even the internal
permutation has first-row defect at most the smaller of
the two marked defects by containment. Thus the
[large first-row peel](merge-peel-wide.md) can apply on
this remainder for sufficiently small inverse polylogarithmic
$\delta$. The [two-row separation and collective correction](merge-exit.md)
give a further quasilinear range inside this corner. The
[joint transport](merge-joint-transport.md) covers the entire
corner when the relative threshold is chosen as in that proof.

The [finite checks](../../../tests/test_merge_reservoir.py)
include the full-width one-row sector and a sharp band
cut on a short interval. They check the direction of
composition and leakage of the restricted columns.
At $k=14$ on $[0.989,1]$, removing couplings touching counts
below two and restricting to bandwidth eight gives error
$0.0003251$ on columns with at least nine holes, compared
to $0.08293$ with the two propagators reversed. The error
on inputs below two holes exceeds $0.17$. These are spectral
norms on the indicated columns in one compact block.
