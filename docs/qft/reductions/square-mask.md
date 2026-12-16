# A linear-size square Kronecker reduction with opaque multiplicities

This note reduces the **unrestricted** Young QFT to repeated uses of
one ordinary Clebsch–Gordan transform for the diagonal action of
$S_N$ on the tensor square of one square-shaped irrep, with $N=O(n)$.
Sections 1–5 first allow two known inverse coupling states.
Section 6 removes this assumption using rectangular tableau
preparation. The [exterior spin circuit](kronecker-spin.md)
implements the coupling on a restricted span of two-block
invariants. The full required coupling remains open.

For $n\ge2$ choose
$$
  D=2\lceil 3\sqrt n\rceil,\qquad N=D^2,\qquad
  A=(D^D),\qquad t=2\lceil n/2\rceil,\qquad \gamma=(N-t,t).
$$
Assume a [one-sided intertwiner](one-sided.md#1-the-precise-one-sided-condition)
$U$ for $[A]\otimes[A]$, with its inverse. Require that one legal
multiplicity state each for $(N)$ and $\gamma$ can be prepared
coherently at cost $\widetilde O(N)$ or included in the oracle cost.
For ordinary indexed CG with consecutive copy numbers, the first
index suffices. Every other output multiplicity can be opaque.

If a call costs $C(N,\delta)$, the full QFT costs
$\widetilde O(n+C(N,\delta))$, using
$O(\log(2n)\log(2/\epsilon))$ calls with
$\delta$ an inverse-polynomial share of $\epsilon$. The input and
the two Young indices are unrestricted. Arbitrarily high precision
does not require increasing $D$ beyond a constant times $\sqrt n$.
The [exact envelope reduction](one-sided.md) has a different
trade-off, allowing completely opaque copies with polylogarithmically
larger diagrams.

## 1. The two inverse states

In a real Young basis the invariant subspace of $[A]\otimes[A]$
is the single line
$$
               \Phi_A=d_A^{-1/2}\sum_P |P\rangle |P\rangle .
$$
Inverting the trivial branch of $U$ prepares this state up to a
constant phase. This is the only tableau Bell state that has to be
prepared explicitly.

The $\gamma$ branch exists by the semigroup property of ordinary
Kronecker coefficients. For completeness, realization of a Kronecker
coefficient as the multiplicity of a triple of highest weights in
$\operatorname{Sym}(X\otimes Y\otimes Z)$ follows by applying
Schur–Weyl to each alphabet and taking the simultaneous symmetric
group invariants. Nonzero highest vectors multiply to a nonzero
highest vector of the sum of their weights, since this symmetric
algebra is a domain. Also transposing any two diagrams twists both
by sign and preserves the multiplicity. Thus two positive triples
can be added rowwise in all three factors, or by adjoining the
rows and resorting in the first two and adding rowwise in the third.

In size four the square $(2,2)$ tensored with itself contains
both $(4)$ and $(2,2)$. For instance this is the two-dimensional
standard representation of $S_3$ pulled back by the action on the
three pair partitions. Choose $t/2$ of the $(D/2)^2$ small square
tiles to contribute $(2,2)$ in the third factor, with the others
contributing $(4)$. Add across each tile row and then adjoin the
rows by the second rule. The first two diagrams are exactly $A$,
and the third is $(N-t,t)$. This proves positivity without a
multiplicity count.

## 2. Encode each bit by two square carriers

Use the balanced binary code in [§4 of the one-sided argument](one-sided.md#4-binary-labels-and-a-fixed-kronecker-pair).
Write $b=\lceil\log_2 n\rceil$. Each column of a permutation is
a subset of size $\lfloor n/2\rfloor$. The $S_n$ action on its
positions is the permutation module on that slice. The ordinary
two-symbol word transform splits it into all two-row types
$\beta=(n-j,j)$ exactly once. Every such type fits in $\gamma$.
Pad its standard index by the deterministic row-order suffix to
$\gamma$, then invert $U$ at the chosen copy of $\gamma$. The result
is a pair of $A$-carriers. The padded prefix rule makes this an
$S_n$-intertwining isometry, using the first $n$ letters inside
$S_N$. No individual factor of the pair is required to be invariant.

These operations on all columns give an intertwining isometric
encoding $V$ of the left regular representation inside $2b$ square
carriers $X_1,\ldots,X_{2b}$. Append the independent pair $\Phi_A$
in registers $M,R$, giving the new encoding
$E\psi=\Phi_A^{MR}\otimes V\psi$. Its diagonal $S_n$ action is
still the desired one. Register $R$ remains untouched until the
very last coupling. Its role is to make the reduced state on $M$
maximally mixed, while maintaining covariance of the entire encoding.

## 3. Tail after adjoining an arbitrary representation

For a fixed $1\le h\le n$ and $\sigma\vdash h$, put
$m_\sigma=f^{A/\sigma}$, taken to be zero if $\sigma$ does not fit.
The square restricts to $S_h$ with multiplicities $m_\sigma$ by
ordinary branching. For $\sigma\subseteq A$ the rotated complement
is a straight diagram. Reversing its labels gives the same standard
tableau count. The hook formula yields
$$
 \frac{m_\sigma}{d_A d_\sigma}
       =\frac{\prod_{x\in\sigma}(N-\operatorname{ct}(x)^2)}
                     {h!\,N^{\underline h}}
       \le\frac{N^h}{h!\,N^{\underline h}} .                  \tag{1}
$$
Here $q^{\underline h}=q!/(q-h)!$. For example, use
$d_\pi=|\pi|!\prod_{i<j}(\pi_i-\pi_j+j-i)/\prod_i(\pi_i+D-i)!$.
The complementary numerator Vandermonde equals that of $\sigma$.
In the quotient the factorial products leave
$\prod_{(i,j)\in\sigma}(D+j-i)(D+i-j)$ as asserted.

Let $X$ be **any** representation of $S_n$ in any density matrix,
independent of $M$, and take the diagonal action on $M\otimes X$.
In the restriction to $S_h$, the probability of the trivial type
equals a mixture over $\sigma$ in $X$ of $m_\sigma/(d_A d_\sigma)$.
Indeed the normalized partial trace over $M$ of the trivial
projector is scalar on each $X$-carrier by Schur orthogonality.
Its value follows by tracing the rank-one invariant in
$[\sigma]\otimes[\sigma]$ for each copy. For the sign type use
$m_{\sigma'}/(d_A d_\sigma)$ instead. The upper bound in (1)
applies to both.

To read the upper tail of the $S_n$ shape, average the trivial
$S_h$ projector over all $h$-subsets. This averaging step matters
when $X$ is not central. Each conjugate obeys the same bound.
By centrality the average acts on a shape $\tau$ by
$f^{\tau/(h)}/d_\tau$. If $\tau_1\ge h$, this is at least
$1/\binom nh$. Indeed deleting the first $h$ cells of row one
from a tableau, recording their set of labels, and standardizing
the rest gives an injection into such pairs of records.
For height use the sign projector and column deletion. Consequently
$$
 \Pr(\tau_1\ge h\text{ or }\tau'_1\ge h)
   \le 2\binom nh\frac{N^h}{h!\,N^{\underline h}}
   \le \frac{2n^h}{(h!)^2}.                                   \tag{2}
$$
The last step uses $(n-i)/(N-i)\le n/N$. These are inequalities for
all inputs, including inputs entangled with an outside reference.

## 4. Couplings, projections and the mask

In order, couple the running carrier with each $X_j$ by $U$.
Read the resulting $S_n$ prefix tableau and its shape. Keep every
other field as a spectator. If the shape fits in $A$, pad the
prefix back to $A$ by the deterministic suffix and continue.
Otherwise flag failure. After $2b$ successful steps couple the
running carrier with $R$ and retain the $S_n$ prefix as output.
No fit test is made on this last result. The resulting shape
can have any number of rows or columns.

For a precise good-block analysis, let $P_j$ be the central
projector for fitting in $A$ in the diagonal $S_n$ action on
$M,X_1,\ldots,X_j$, extended by identity on the other raw factors.
For $i<j$, $P_i$ commutes with the simultaneous action on the
larger prefix, hence with $P_j$. On each successful subspace
the coupling, prefix split and padding are isometric intertwiners.
The prefix projector implemented there therefore pulls back to
exactly $P_j$ on the raw carriers. Inducting over the steps gives
the good map $K$ with
$$
                    K^\dagger K=E^\dagger \prod_{j=1}^{2b}P_j E.
$$
Keep failed branches in orthogonal flag sectors, with the remaining
calls guarded. Reversible control and its inverse can be applied to
the actual gate sequences. No repeated preparation surrounds any
individual prefix projection.

For **each** raw $P_j$, tracing out $R$ leaves $I_M/d_A$ independent
of all $X$ registers. If $j$ is odd, the other half of the current
column is still among the spectators. Its correlations with the
first half only make the input to (2) mixed. One does not reapply
(2) to a state conditioned on earlier successes. Since the raw
projectors commute, the operator union bound and (2) give
$$
  (1-\xi)I\preceq K^\dagger K\preceq I,\qquad
  \xi=4b\, n^{D+1}/((D+1)!)^2
$$
when $D+1\le n$, and $\xi=0$ otherwise. With the stated $D$,
$\xi\le4b(e^2/36)^{D+1}<1/2$, using $b\le n\le(D+1)^2$.
Thus all singular values on the original permutation input are
at least $1/\sqrt2$.

## 5. Recovering a full QFT and bounding the errors

The good map $K$ intertwines the left action even though it can
lose norm. Its Gram operator commutes with this action. The polar
$$
                       K(K^\dagger K)^{-1/2}
$$
is therefore an exact one-sided isometry of the required kind.
Use [singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27)
with a constant cutoff below $1/\sqrt2$ for the whole projected
unitary. The source predicate checks a legal permutation and zero
work. The destination predicate checks the success flags and
appropriate zero work. No copy membership test is needed. The
polar circuit uses logarithmically many projected unitary calls
to achieve compressed error $O(\epsilon^2)$, hence clean-vector
error $O(\epsilon)$ including leakage by the real overlap bound.
Replacing physical circuit calls by their approximations telescopes
over the complete gate sequence, including adjoints. A uniform
inverse-polynomial share of the target tolerance per gate suffices.

Finally the [four-use decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
uses this one-sided map and its inverse to return both standard Young
indices with clean work. A raw pass uses $b$ inverse calls for the
bit columns, one for $\Phi_A$, $2b$ forward calls for the enlarged
prefixes, and one final call with $R$. This proves the stated
bound. All nonoracle routing, tableau conversion, flags, qubit word
transforms and signed seed preparations cost $\widetilde O(n)$.

The proof uses **ordinary Kronecker coupling in a square irrep**.
A crossed subgroup transform with four rectangular margins, or
a spectral measurement that retains the original carrier, does
not supply this primitive. The two preparations in §1 are extra
interface requirements when the one-sided output gauge is opaque.
The numerical [component tests](../../../tests/test_square_mask.py) cover
the multiplicity identity, the prefix tail and a coherent toy case
with entangled unprocessed factors. No near-linear implementation
of the required Kronecker coupling is assumed in those tests.

## 6. Obtaining the two states with completely opaque copies

The [rectangular tableau preparation](../growth/square-sampler.md) supplies
a second version of the reduction. Conditional on its quasilinear
clean preparation bound, **no known output copies of $U$ are needed**.
All rectangular shapes used below have bounded aspect ratio. Copying
the tableau basis label of a uniform positive superposition gives
its Bell pair. This directly supplies $\Phi_A$. The other copy uses
a subgroup projection and has constant success probability.

Keep $D,N,A$ as above, and in this version replace the second row
length $t$ of §1 by
$$
  s=\lfloor D/8\rfloor,\quad t=Ds,\quad m=N-t,
        \qquad \gamma=(m,t).
$$
Here $D\ge 10$, $D/16\le s\le D/8$, and $N\ge36n$, so every
two-row $\beta\vdash n$ fits in $\gamma$. Put
$$
 H=S_m\times S_t,\quad H'=S_{m+1}\times S_{t-1},\quad
 \nu=(D^{D-s}),\quad \mu=(D^s).
$$
The order with the larger block first is useful. In $[\gamma]$ the
unique $H$-fixed line is the row-reading tableau $R_\gamma$. Indeed
the first $m$ letters must fill the first row, leaving just the
second row.

### The prepared vector and its neighboring projection

Under $H$, the square restricts to a multiplicity-free direct sum
of $[\alpha]\otimes[\alpha^c]$ over the $m$-box diagrams inside
$A$, with $c$ the rotated complement. This follows from determinant
duality or the LR rule. The corresponding summand is the tableau
subspace with prefix shape $\alpha$ at $m$. Thus the $H$-invariant
subspace in the tensor square has orthonormal basis
$$
    v_\alpha=\frac{1}{\sqrt{d_\alpha d_{\alpha^c}}}
       \sum_{P:\operatorname{shape}(P_{\le m})=\alpha}|P,P\rangle .
$$
Use $v_\nu$ as input. It is a product of the Bell pairs on $\nu$
and $\mu$ since the suffix is a *translated straight rectangle*.
The two tableau words can be joined by shifting row numbers in
the suffix by $D-s$. There is no projection onto a rare prefix.

Let $\Pi'$ project onto the $H'$-fixed space. In the analogous
basis at size $m+1$ only $\nu^+=(D^{D-s},1)$ can overlap $v_\nu$.
Every tableau in $v_\nu$ has this enlarged prefix, since the
first $D-s$ rows are full. The complement loses its only removable
corner, so $d_{(\nu^+)^c}=d_\mu$. Direct counting and the hook formula
give
$$
 \|\Pi'v_\nu\|^2
   = \frac{d_\nu d_\mu}{d_{\nu^+}d_{(\nu^+)^c}}
   = \frac{2D-s}{D(m+1)}
   = \frac{N-(D-s)^2}{t(m+1)} .                            \tag{3}
$$

### Why only one large shape survives with constant probability

On the $H$-fixed lines of the two-row types $(N-j,j)$, $0\le j\le t$,
the squared singular values of projection onto $H'$-invariants are
$$
               b_j=\frac{(t-j)(N-t+1-j)}{t(N-t+1)} .         \tag{4}
$$
These are the only possible types by Pieri. Here is a direct
derivation of (4). In the permutation module of $l$-subsets use
the unnormalized deletion map $D_l$ to $(l-1)$-subsets. If $Y$
is a $(t-1)$-subset nested in a $t$-subset $X$ at the designated
block positions, then the normalized incidence operator
$D_t/\sqrt{t(N-t+1)}$ has matrix element between $|X\rangle$ and
$|Y\rangle$ lines in each irrep equal to the overlap of the two
stabilizer-fixed unit vectors. More explicitly, write the component
of $|X\rangle$ in an irrep of dimension $d$ as
$\sqrt{d/\binom Nt}\,v_X$, and similarly for $|Y\rangle$.
The $t$ terms in $D_t|X\rangle$ give identical overlaps against
$v_X$ by $H$ invariance. Their normalization cancels the factor
$\sqrt{t(N-t+1)}$ since
$\binom Nt/\binom N{t-1}=(N-t+1)/t$. This identifies the singular
values including their multiplicities in an arbitrary target module.
Counting deletions and reinsertions yields
$$
          D_{l+1}D_{l+1}^\dagger-D_l^\dagger D_l=(N-2l)I.
$$
The new type $j$ is killed at $l=j$. On each subsequent copy,
summing this recurrence gives $(t-j)(N-t+1-j)$ at $l=t$,
which proves (4).

The zero space in (4) is exactly the $\gamma$ component. The
other eigenvalues are at least $(N-2t+2)/(t(m+1))$. By (3),
$$
   1-\|\Pi_\gamma v_\nu\|^2
       \le \frac{N-(D-s)^2}{N-2t+2}\le\frac5{16}.
$$
In particular this argument itself proves that $\gamma$ occurs.

Apply $U$ to $v_\nu$ and flag output shape $\gamma$. The normalized
good state is
$|\gamma,R_\gamma\rangle|z\rangle$ for one fixed unit multiplicity
state $z$, because the input was $H$-invariant. A constant spectral
cutoff polar transformation on this **one input line** prepares it
to error $\delta$ using $O(\log(2/\delta))$ calls. The initial line
reflection uses the two rectangular Bell preparations and their
adjoints. Replace the tableau by the padded $\beta$ input of §2,
and use $U^\dagger$ to obtain the two square carriers. Every
tableau at this fixed copy $z$ is in the range of $U$ by the
[intertwining property](one-sided.md#1-the-precise-one-sided-condition).
There is no operation that reads or clones $z$. Prepare it afresh for
each column and invert the preparation when reversing the circuit.

The two polar transformations, here and in §5, have bounded nesting
depth and only logarithmic overhead in the error. Choosing a common
inverse-polynomial share of $\epsilon$ and telescoping covers all calls.
The resulting cost remains $\widetilde O(n+C(N,\delta))$. This version
depends on [rectangular tableau preparation](../growth/square-sampler.md)
in addition to the square coupling. The indexed-copy version in
§§1–5 is independent of that preparation argument.
