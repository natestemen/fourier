# A balanced Young transform from the spin primitives

15 December 2026. Write $s(\lambda)=\max(\lambda_1,\ell(\lambda))$
and $D\ge\sqrt n$. On the span of **all** Young labels with
$s(\lambda)\le D$ we give a conditional $\widetilde O(D^2)$ circuit
for $F_n^\dagger$, and by inversion for $F_n$ on the corresponding
group-algebra subspace. This includes superpositions with an
arbitrary reference. The tilde includes logarithms of inverse clean
error. Two assumptions at side $d$ suffice.

* **Coupling.** One-sided extraction on
  $[\lambda]\otimes\bigwedge^{n/2}\mathbb C^n$ for even $n$,
  $s(\lambda)\le d$, in $\widetilde O(d^2)$ gates, including the
  adjoint on its image. Opaque copy encodings suffice. Options are
  the [two homogeneous changes of basis](mixed-spin.md)
  or the [complementary embedding and spin swap](spin-phase.md#7-swapping-out-the-implicit-spin-by-two-mask-calls).
  The latter requires an efficient implementation of (12) there.
  The [square spin transfer](square-spin.md) instead uses the
  staircase basis change and two applications of a fixed spin swap.
* **Action.** Controlled action of a known permutation on those
  ordinary diagrams in $\widetilde O(d^2)$ gates. Section 1 shows
  that [fixed terminal half-exchanges](spin-phase.md#5-a-reduction-to-fixed-terminal-exchanges)
  in $\widetilde O(b)$ gates per terminal length $b$ suffice.
  These exchanges also give the selectors used in the swap.

We only need $d=O(D+\log(2n/\epsilon))$. The other inputs
are [paired tableau preparation](../growth/tableau-characteristics.md)
in the supplied square and [identity column preparation](../growth/plancherel-path.md).
For odd $n$ use [one-point extension](../growth/fourier-extension.md)
on the Fourier input. Each shape gains one box, and the extra
point is fixed in the permutation output.

[Sections 7 and 8](#7-one-remaining-coupling-on-exceptional-staircase-channels)
isolate the extra coupling needed for unrestricted inputs and show
why solving even the channels with nearly all boxes in the first
row would already suffice for the full problem.

## 1. Fixed terminal exchanges give arbitrary permutations

Pad an ordinary diagram of side at most $d$ by a deterministic
row-order suffix to a staircase of side $k\ge2d$, rounded up to a
multiple of four. Its size $N=k(k+1)/2$ is even and at least $2n$.
The action on the original $n$ labels preserves the padding at
completion. Conjugate by a full half-turn to move the active
positions to $N/2+1,\ldots,N/2+n$. These lie in the terminal
interval of length $L=2^{\lfloor\log_2 N\rfloor}$. Extend the
permutation by identities inside this interval.

Write $W_b$ for the exchange of equal halves of the final $b$
positions. For power-of-two $b\ge8$ exchange the middle quarters
of this interval by the following chronological sequence.
$$
 W_{b/4},W_{3b/4},W_{b/4},W_{b/2},
 W_{3b/4},W_{b/2},W_{b/4},W_{3b/4}.                            \tag{1}
$$
On eight consecutive equal packets this returns
$1,2,5,6,3,4,7,8$. At $b=4$ use one adjacent generator.

For a stable even-first gather of zero-based positions, gather
each half, then exchange the middle quarters. To run a child on
the first half, conjugate the terminal child by $W_b$. For the
whole permutation use the [reversible Beneš switches](../induction/routing.md#4-reversible-routing-controls-in-near-linear-size).
Switch adjacent input pairs, gather, run the two child permutations,
ungather and switch output pairs. Again conjugate the first child
by $W_b$. The only data-dependent elementary actions outside the
half-turns are local adjacent switches. For gather and permutation
costs $G,B$ this gives
$$
 G(b)\le2G(b/2)+\widetilde O(b),\qquad
 B(b)\le2B(b/2)+2G(b)+\widetilde O(b).
$$
Both are quasilinear. A uniform $\widetilde O(N)$ cost **per
short call** would be insufficient. The switch computation
erases against the unchanged permutation. No nonterminal long
exchange has been used.

## 2. A tail independent of the auxiliary representation

Take $[\lambda]$ of size $n$ and side at most $D$. Let $Y$ be
**any** representation in a state commuting with its action,
independent of the input on $[\lambda]$. In the diagonal tensor
product write $\nu$ for the output shape. For $1\le h\le n$,
$$
        \Pr[s(\nu)\ge h]\ \le\
        2\frac{(2D)^{2h}}{(h!)^2}
                 \le 2(2eD/h)^{2h}.                           \tag{2}
$$
Indeed the pulled-back central test commutes with $[\lambda]$,
so we may compute with the maximally mixed state on that carrier.
On the first $h$ letters, the probability of a trivial constituent
after coupling to any other factor is at most
$$
           \max_{\sigma\vdash h}
                     \frac{f^{\lambda/\sigma}}{d_\lambda d_\sigma}.
$$
This follows by tracing the unique invariant line on equal pairs
of $S_h$ carriers against the first maximally mixed factor. For
the sign line use transposed pairs. All subsets of $h$ letters
give the same bound. The average of their trivial projectors is
scalar $f^{\nu/(h)}/d_\nu$ on $[\nu]$, at least $1/\binom nh$
if $\nu_1\ge h$, by recording the locations of the first $h$
row cells in a tableau. Transpose for the column test.

[Okounkov and Olshanski, Theorems 8.1 and 11.1](https://arxiv.org/pdf/q-alg/9605042)
give for $\sigma\subseteq\lambda$ the exact identity
$$
 n^{\underline h}\frac{f^{\lambda/\sigma}}{d_\lambda}
     =\sum_T\prod_{u\in\sigma}(\lambda_{T(u)}-c(u)),
$$
where $T$ runs over reverse semistandard tableaux on $D$ letters,
using zero parts beyond the length. Each factor has modulus at
most $2D$. By the hook-content formula the number of tableaux is
$d_\sigma\prod_{u\in\sigma}(D+c(u))/h!\le d_\sigma(2D)^h/h!$.
Multiplying the resulting bound by $2\binom nh$ proves (2).
This cancellation allows $h$ proportional to $D$ across many
different auxiliary representations.

## 3. Reading the hidden column without leaving the window

For even $n$ take the $b=\lceil\log_2 n\rceil$ complementary
bit sets $A_j$ of [the signed orbit](../reductions/phase-branches.md#5-one-signed-wedge-per-bit-with-no-tableau-sampler).
Let $B(g)=\bigwedge^{n/2}P_g$. Prepare a uniform permutation
$r$ by reversible factorial digits. For every bit prepare
$B(r)|A_j\rangle$ by sorting, including its sign. Keep the
**same** $r$ through the entire calculation. On each bit in
turn use
$$
 \mathcal C:\quad |\widehat g\rangle|v\rangle
                \longmapsto |\widehat g\rangle B(g)|v\rangle .
$$
After the last step the signed code records $gr$. Decode it,
correct its sorting sign and recover $g$ by composing with
$r^{-1}$. All labels besides $g$ and the Fourier register clear
reversibly, including the uniform $r$ by inverse preparation.

To bound a prefix of $t$ actions let $Y=B^{\otimes t}$,
$y=|A_1,\ldots,A_t\rangle$. For fixed $r$ the processed registers
now hold $Y(g)Y(r)y$. All unused bits are independent of $g$
given $r$. The squared mass at any Fourier shape test is therefore
the probability for the ideal action with auxiliary density
$$
        \tau=\frac1{n!}\sum_r Y(r)|y\rangle\langle y|Y(r)^\dagger .
$$
This commutes with $Y$. Averaging is valid even though $r$ is
never measured, since the test does not touch its orthogonal labels.
A deterministic prefix need not give the same central test.

For clarity, the pullback of a Fourier shape projector under
this action is exactly the tensor test in §2 on the **second**
Young index. Use the factorization of
[the controlled exterior action](../reductions/phase-branches.md#3-reversing-a-copy-space-without-knowing-its-basis)
applied abstractly to $Y$. The first one-sided coupling acts
on the second index and $Y$ and determines the new shape.
All remaining operations preserve that shape. For an input
superposing old shapes, the pulled-back test is block diagonal
since the controlled action intertwines the simultaneous left
translations on the output with the old left action, and a shape
test commutes with that output action. Within each old shape
the first tableau is a spectator for the probability. Thus
(2) holds on the entire input promise, including any reference.
No large $Y$ is physically coupled.

Choose $h=\lceil 8eD+10\log(100n/\epsilon)\rceil$. Before each
call the ideal state has norm at most $\sqrt2\,4^{-h}$ outside
side $h$, or zero for $h\ge n$. This estimate always uses the
**original** $D$, so there is no doubling of the cutoff at
successive bits.

## 4. Implementing and clearing the readout

A single call on an input shape $\lambda$ of side at most $h$
only needs coupling through side $2h$. If a constituent $\mu$ of
$[\lambda]\otimes B$ has a row of length $u$, restriction to
the first $u$ points has a trivial line. Some subdiagram of
$\lambda$ of size $u$ thus occurs in the restriction of $B$,
a sum of exterior powers of the point module, all hooks. Hence
$u\le\lambda_1+\ell(\lambda)-1$. The sign-line argument is the
same since a transposed hook is a hook. Thus $s(\mu)\le2h$.
This covers the reciprocal coupling as well as the two Bell
operations in each four-call implementation of $\mathcal C$.
The total number of one-sided calls is $4b$.

Bypass out-of-window inputs with a retained failure bit counted
as leakage. In a hybrid along the ideal trajectory the discarded
part costs at most twice its norm per call. Approximation of the
legal isometries and adjoints costs the sum of their clean errors.

After reading $g$ it remains to erase $|\widehat g\rangle$.
Given the known $g$, prepare the identity column and act on its
first index by $\rho_\lambda(g)$. This prepares $|\widehat g\rangle$,
so use the inverse circuit. The identity column has squared mass
at most $2\binom nh/h!\le 2(e^2 n/h^2)^h$ outside side $h$ by
[the Plancherel estimate](../growth/plancherel-path.md#1-forward-probabilities-and-their-concentration).
Thus the controlled action of §1 needs the same window. Erasure
error is uniform on superpositions since $g$ remains a distinct
control. The ideal result on $\sum_g c_g|\widehat g\rangle$ is
$\sum_g c_g|g\rangle$. Use a sufficiently small constant times
$\epsilon/(b+1)$ per composite operation and polynomially smaller
shares per primitive.

## 5. Converse at the same scale

The **coupling and controlled action** assumptions in the
statement are together equivalent, up to logarithmic factors,
to the claimed balanced transforms at all side caps. This
converse does not produce either particular homogeneous basis
change or a length-sensitive short-suffix exchange.

Indeed, given the inverse transform through side $d$, append
a prescribed second tableau to $v\in[\lambda]$. Transform back
to permutations, left-multiply by the supplied permutation by
sorting, and transform forward. The shape and second index are
preserved, giving the required controlled action. To couple, use
that action and an explicit signed subset permutation to prepare
$$
          \frac1{\sqrt{n!}}\sum_g |g\rangle
                  \big(\rho_\lambda(g)\otimes B(g)\big)v .
$$
Apply the forward transform of side $2d$ to the permutation
register. This is a legal promised input by the longest-hook
argument of §4. More explicitly on any isometric copy $J$ of
$[\mu]$ and input $v=J|i\rangle$, orthogonality in the real
Young convention gives
$$
             |\mu,i\rangle\otimes
                 \frac1{\sqrt{d_\mu}}\sum_j|j\rangle J|j\rangle
$$
after reordering. All omitted sectors vanish, and the extra
vector depends only on the copy and shape. This is precisely
one-sided extraction. There is no unknown projection cost.

## 6. Coverage and limitations

For $D=\widetilde O(\sqrt n)$ the conditional charge is quasilinear.
The adjoint also approximates individual permutation columns.
Use half the error budget for the promised circuit and choose
$D=O(\sqrt n+\log(2n/\epsilon))$ so that the square root of
the Plancherel tail is below $\epsilon/4$. Every column has the
same shape probabilities. More generally, on a superposition
supported on at most $K$ permutations the discarded norm is at
most
$$
        \sqrt{2K}\left(\frac{e\sqrt n}{D+1}\right)^{D+1}.
$$
This follows by the triangle inequality and Cauchy–Schwarz,
even with reference vectors as coefficients. Taking
$D=O(\sqrt n+\log(2K/\epsilon))$ suffices. Thus even unknown
supports with $\log K=\widetilde O(\sqrt n)$ have the conditional
quasilinear guarantee. No gate uses the list of positions
of that support.

Uniform small error on individual columns
does not imply operator-norm control on arbitrary superpositions.
For instance the uniform permutation state has shape $(n)$
with certainty. Taking $D=n$ makes the supplied staircase quadratic
in area. The [padding obstruction](spin-padding.md) explains
why that cost cannot simply be dropped in this realization.

The [reference](../../../experiments/spin_window.py) and
[tests](../../../tests/test_spin_window.py) check the fixed exchanges and
switch layout, the reverse-tableau identity by direct skew path
counts, and centrality of the randomized signed prefix by dense
Fourier conjugation. They also include a fixed-prefix counterexample
and the composed readout with independent complex copy gauges,
all shuffles and all group columns through even size four.
They do not supply the missing dense staircase exchange or spin
basis changes.

## 7. One remaining coupling on exceptional staircase channels

Here is a way to use the balanced result even for a worst-case input.
In addition to the two hypotheses above, it suffices to implement
**one more kind of one-sided extraction**, on two copies of a single
ordinary staircase. Only the subspace where the **total** shape has
a very long row or column is required. This differs from the
[full square coupling reduction](../reductions/square-mask.md), which needs
no balanced transform but calls its coupling on unrestricted inputs.

For clarity we give sizes first. Put $d=\lceil\sqrt n\rceil$,
choose a fixed $\sigma\vdash n$ by filling rows of length $d$
and one possible shorter row, and set
$$
 h=\lceil 8e d+10\log(100/\epsilon)\rceil,\qquad
 k=2h,\qquad M=k(k+1)/2,\qquad H=\lceil8e k\rceil .
$$
Use the balanced transform through side $H$ at order $n$.
The extra primitive is a clean one-sided extractor for the
diagonal $S_M$ action on
$$
 \mathcal E_H =
  \bigoplus_{\nu\vdash M:\ s(\nu)\ge H}
       [\nu]\otimes\operatorname{Hom}_{S_M}
                ([\nu],[\Delta_k]\otimes[\Delta_k]).
                                                               \tag{3}
$$
Its copy convention is free. We require the forward isometry
on this physical subspace and the adjoint on its image. We do
**not** require a test for membership in (3). The fraction of
the tensor square occupied by (3) is at most $2\cdot4^{-2H}$
by (2) on the two independent maximally mixed staircases.
If $H>n$ use the balanced transform directly. Otherwise the
construction uses one call to (3) per one-sided pass, hence
**four** including inverses for the full two-index transform.
Both $M$ and $H^2$ are $O(n+\log^2(2/\epsilon))$.

### A single balanced carrier hides an arbitrary input shape

Let $A=\rho_\sigma$ and let $\Phi$ pair two standard copies of
$[\sigma]$. On an explicit permutation register apply
$$
 V|g\rangle=|g\rangle\,(A(g)\otimes I)\Phi .
$$
This costs quasilinear work by the action assumption and paired
preparation. The left regular action is carried to the diagonal
action on the permutation and first auxiliary registers. The
second auxiliary register is idle. For **any** input, measuring
the Fourier shape $\tau$ of the permutation alone now gives
$$
                  \Pr[s(\tau)\ge h]\le2\cdot4^{-2h}.           \tag{4}
$$
Pull back the test using **right** translations
$R_x|g\rangle=|gx^{-1}\rangle$. Direct substitution gives
$U^\dagger(R_x\otimes I)U=R_x\otimes A(x)$ for
$U=\sum_g |g\rangle\langle g|\otimes A(g)$.
Left and right central shape tests agree. Tracing out the idle
half therefore gives the diagonal test on the arbitrary right
regular input times $I_\sigma/d_\sigma$. In the proof of (2)
one factor being maximally mixed on a fixed small shape already
suffices for an arbitrary independent second state. Indeed the
partial trace of each subgroup line projector is scalar on
each matching subgroup carrier. Apply that proof with $D=d$.
This argument controls operator error even for an entangled input.

### Closing the last coupling

First separate group inputs with Fourier side below $H$ from their
orthogonal complement. Run the balanced transform and flag the
standard output with side below $H$ and zero work. Its inverse
on the flagged complement restores the original group vector
there. On the small-side branch we already have both indices.
A promised unitary suffices for this split because its exact
legal image fills the entire tested subspace. An orthogonal input
must miss that subspace. For approximate promises, the transfer
amplitude into the wrong subspace is at most the adjoint error
on the legal image, by duality. The flag stays as copy data.

On the other branch apply $V$, then transform the permutation
register through side $h$, keeping only $s(\tau)<h$ as the good
part. This time failure is leakage, with norm at most
$\sqrt2\,4^{-h}$ by (4), plus implementation error. The exact
projection commutes with the total action, so the good part
still has total $S_n$ shape of side at least $H$. Pad the first
tableau of $\tau$ and the active $\sigma$ tableau in row order
to $\Delta_k$. Both fit since their sides are at most $h$.
The unpadded right index of $\tau$, its shape and the idle
partner of $\sigma$ are copy data.

These two pads intertwine the first $n$ letters. By branching,
every total $S_M$ shape present must contain a total $S_n$ shape
of side at least $H$. Thus this input lies **entirely** in (3).
Apply the promised extractor and return its first $n$ tableau
cells and their shape, leaving its suffix and all other records
as copies. This is a one-sided intertwiner on the good part.
For the exact comparison isometry take the mathematical polar
of the good map $K$, including the exact small-side branch.
It intertwines, and $I-K^\dagger K$ has norm at most
$2\cdot4^{-2h}$ by (4). Hence the polar differs from $K$ by at
most that amount. No polar circuit is needed at the chosen $h$.
The physical failure component costs its norm. A gate hybrid
charges the other errors additively, using a sufficiently small
constant share of $\epsilon$ per composite operation. In
particular an approximate input to the exceptional extractor
needs no test or guarantee on its leakage component.

Finally use the [four-pass decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities).
The small dimension fraction of (3) gives no license to discard
it. For example on the uniform permutation input the total shape
is trivial, yet the first transform after $V$ has shape exactly
$\sigma$. The entire state then uses the exceptional extractor
when $H\le n$. The procedure isolates a missing operation for
the full QFT. It does not implement that operation.

## 8. Even the nearly trivial outputs contain a full coupling

There is a converse obstruction to treating (3) as a small
correction. Fix any constant $0<\alpha<1$. Suppose an extractor
for $[\Delta_k]^{\otimes2}$ is available **only on total shapes
with $\nu_1\ge(1-\alpha)M$**. This alone suffices for the full
QFT at quasilinear overhead, under the existing tableau preparation
proposals. In particular these channels already suffice without
assuming the balanced spin operations. One can even take
$\alpha=1/\operatorname{polylog}(2n)$ with polylogarithmic area
overhead. For sufficiently large $k$ these shapes form a subset
of (3). Their dimension fraction in the tensor square is at most
$\exp(-\Omega_\alpha(M\log M))$ by (2) with $D=k$.

Use the [one fixed square reduction with opaque copies](../reductions/square-mask.md#6-obtaining-the-two-states-with-completely-opaque-copies).
It needs a one-sided coupling of two copies of $[A]$ for
$A=(a^a)$ with $a=2\lceil3\sqrt n\rceil$. It is enough to
implement that entire coupling with the restricted staircase
extractor. Choose $k\ge 2a/\alpha$ as small as possible, rounding
up to a multiple of four if desired. Inside $\Delta_k$ let
$\mu=(k,k-1,\ldots,k-a+1)$ be the top $a$ rows. It contains
$A$, and the remaining bottom rows are a translated straight
staircase $\Delta_{k-a}$ of size $r$. We have
$$
    M-r=|\mu|=\frac{a(2k-a+1)}2\le ak\le\alpha M .
$$

Pad each square tableau deterministically to $\mu$. On the
last $r$ letters append **one common Bell pair** of tableaux
of $\Delta_{k-a}$, shifting the row numbers by $a$. The
[straight tableau construction](../growth/tableau-characteristics.md)
costs $\widetilde O(k^2)$ for this pair. It puts no restriction
on either input square. Every adjacent generator internal to the
suffix has exactly its straight Young matrix, since the content
shift cancels in axial differences. The paired suffix is therefore
invariant under the entire diagonal $S_r$. This subgroup is
conjugate to the first $r$ letters, so branching forces
$\nu_1\ge r$ in every total shape present. No rare projection
has to succeed.

Apply the promised coupling once and keep the first $a^2$ cells
of its output tableau as the new carrier. All other records are
copies. This is exactly a one-sided square coupling because both
pads intertwine the first $a^2$ letters. Its adjoint works on
its image, including when used with the opaque prepared copy
of the square reduction. The area $M=O(n/\alpha^2)$ and the
additional precision cost is logarithmic. In the other direction
a full QFT supplies the unrestricted staircase coupling by
the regular extraction of §5, implementing each controlled
action by inverse transform, left translation and forward transform.

Thus solving even this restricted version of the last operation
is equivalent at quasilinear scale to solving the unrestricted
problem. In §7 the four-call count uses the balanced assumptions.
This converse instead inherits the polylogarithmic call count of
the square reduction. It is a reduction in both directions, not
a superlinear lower bound.

The [extra checks](../../../tests/test_spin_window.py) verify the pullback
of every shape test through $V$ for several carriers through
$S_5$, and use a full $S_6$ character projector on the two
padded staircases to test preservation of the exceptional
subspace. A separate $S_{10}$ check verifies both the surviving
square action and the trivial suffix action on the same embedding.
The small checks use nonvacuous cutoffs instead of the asymptotic
constants in (4).
