# Three letters obstruct a long mean-field continuation

Consider the [Hecke transport](hecke-uniform.md)
$W(t)=F_n(0)^T F_n(t)$ on permutation words, $n\ge3$.
One might try to continue this path by dropping the pattern
symmetry of its generators or by dividing the required work
between the two ends of the unitary. A three-position test
constrains **both ends together**.

Say that an operator has budget $(\gamma,R)$ if it is the
sum of arbitrary terms $H_e$ on position subsets $e$, with
$$
             \|H_e\|\le\gamma/\binom{n-1}{r-1},
        \qquad 1\le r=|e|\le R .                              \tag{1}
$$
The terms can be compressed from the position registers to
permutations. They can differ on every subset. Extra scalar
terms are harmless. This is the per-subset bound used in
[shared partition simulation](shared-partition.md), even
before charging the cost of making the individual blocks.

**Claim.** For every $|t|\le1$, suppose
$$
      \|(W'-G_* W-W A_*)v\|\le1/256,\qquad
      v=W^T u,\quad u=(n!)^{-1/2}\sum_g|g\rangle .
$$
If $G_*,A_*$ have budgets $(\gamma_L,R_L),(\gamma_R,R_R)$,
respectively, then
$$
       \boxed{\ \gamma_L R_L^2+\gamma_R R_R^2=\Omega(n).\ }    \tag{2}
$$
Setting $A_*=0$ tests the output generator $W'W^T$. Setting
$G_*=0$ tests the input generator $W^TW'$. In the latter
case the proof even works for arbitrary differentiable unitaries
mapping $v(t)$ to $u$ up to phase. The two-sided result uses
only the action on the trivial line and the transport of the
first three positions' sign subspace.

For example, a pointwise fit over $[0,T]$ for $0<T\le1$
requires integrated budget times squared maximum arity
$\Omega(nT)$. This is compatible with the
[quasilinear construction at $T=c/n$](hecke-uniform.md#5-convergence-and-circuit-cost),
which rescales the time interval to unit length. On a longer
interval a normalized pointwise error bound is different from
an unscaled one. For a monotone parameterization with speed $b$
the argument gives a lower bound proportional to $n|b|$ for
the rescaled budgets when the error is at most $|b|/256$.
There is **no** lower bound here for the gate count of a
finite change of basis on its own.

## 1. The sign witness

Let $D=\{1,2,3\}$. Use the
[right Hecke generators](hecke-barrier.md#1-basis-trace-and-conventions)
on these positions. Put
$$
             Z_j(t)=\sum_{\pi\in S_j}e^{2t\,\operatorname{inv}(\pi)}.
$$
The trivial row of the Fourier transform gives
$v_g=e^{t\,\operatorname{inv}(g)}/\sqrt{Z_n(t)}$.
Fixing all positions after the third fixes the available values
in $D$. In each such fiber the normalized positive vector and
the normalized sign vector are
$$
       v_+(\pi)=\frac{e^{t\,\operatorname{inv}(\pi)}}{\sqrt{Z_3(t)}},
       \qquad
       v_-(\pi)=\frac{(-1)^{\operatorname{inv}(\pi)}
                           e^{-t\,\operatorname{inv}(\pi)}}{\sqrt{Z_3(-t)}}.
$$
Here $\pi$ is the relative order of the three values. The
adjacent ratios give generator eigenvalues $e^t$ and $-e^{-t}$
respectively. Each common eigenspace is one-dimensional on
the fiber by connectivity.

The conditional vector of $v$ is $v_+$. Define $w$ by replacing
$v_+$ with $v_-$ in every fiber while keeping the same positive
fiber amplitudes. Thus $\|w\|=1$, $\langle w,v\rangle=0$, and
the **set** of values in $D$ has identical distribution in
$v$ and $w$. The ordinary sign projector $P$ of $D$ satisfies
$P W w=W w$. Indeed the first three boxes in a Young index
must form the one-column path on the negative common line
for both Fourier transforms. To see this directly, the first
two boxes must be vertical. If the third were in the first row,
the second generator would have a nonzero swapped coefficient
into the forbidden first-row order of the first two boxes.
The one-column path has both required negative eigenvalues.

Differentiate $Wv=u$. The derivative $v'$ multiplies $v_g$
by $\operatorname{inv}(g)-\mathbb E_{v}\operatorname{inv}$,
where the probabilities are $|v_g|^2$. All inversion terms
except the internal three-position count are constant on a
fiber. The signed sum of inversion counts on $S_3$ is
$-2+4-3=-1$. Consequently
$$
 \langle Ww,W'v\rangle=-\langle w,v'\rangle
     =\frac1{\sqrt{Z_3(t)Z_3(-t)}}\ge\frac1{6e^3}>\frac1{128}.  \tag{3}
$$
The same magnitude holds with $Wv=e^{i\phi(t)}u$ for a
variable phase, as the extra scalar term pairs to zero.

## 2. The output side

If a term meets $D$ in at most one position, exchanging the
other two positions fixes $H_e u$. This also holds after
compression to permutations. The sign projection therefore
annihilates that vector. The total norm of all terms meeting
at least two positions is bounded, in either budget, by
$$
       3\gamma\sum_{r=2}^R
          \frac{\binom{n-2}{r-2}}{\binom{n-1}{r-1}}
          =\frac{3\gamma R(R-1)}{2(n-1)}.                     \tag{4}
$$
This bounds $|\langle Ww,G_*u\rangle|$ using the left budget.
This part of the proof only needs the ordinary sign support of
$Ww$. In particular it does not need the exact matrix on
that support.

## 3. The input side

We bound $|\langle w,A_*v\rangle|$. Terms meeting two or more
positions are covered by (4). Terms disjoint from $D$ give
zero by the conditional sign and positive lines. A term meeting
$D$ just at $i$ is more delicate. A swap of the other two
positions need not be an adjacent generator. We use both a
small cancellation factor and a bound on which values can be
exchanged.

### Cancellation for each pair of untouched values

Write $\tau=|t|$. Fix the unordered pair of values at the other
two positions in $D$. Identify the two orientations by
swapping these values. Let the $+$ orientation have them in
increasing order. On going from $+$ to $-$ the internal inversion
count increases by $\Delta=1$ or $3$, depending only on the
remaining value at $i$ and the fixed pair. Write
$M=\operatorname{diag}(e^{t\Delta})$. In this identification
the two components satisfy
$$
                    v_-=M v_+,\qquad w_-=-M^{-1} w_+ ,
$$
where subscripts here denote **orientations**. The fiber
amplitudes and cross inversions do not change in the swap.
The compressed $H_e$ acts by the same matrix $H$ in both
orientations and never changes the untouched pair. Thus the
sum of the two contributions uses
$$
                     H-M^{-1}HM .                             \tag{5}
$$
This matrix has norm at most $C\tau\|H_e\|$ for an absolute
constant, since $\Delta\le3$ and $\tau\le1$. Its entries with
the value at $i$ unchanged vanish exactly. The estimates still
hold when the bra and ket are restricted to separate sets
invariant under swapping the untouched pair. One can sum over
pairs by Cauchy–Schwarz. At $t=0$ (5) is already zero.

### Only a small range of values contributes appreciably

For $t>0$ use rank $n+1-x$ for value $x$, for $t<0$ use
rank $x$. Write $D_{\max}$ for the largest of the three ranks
in $D$. Split $v,w$ into vectors $v_k,w_k$ on the shells
$k/2<D_{\max}\le k$ for $k=1,2,4,\ldots$ through the first
power of two at least $n$. We have
$$
    \|v_k\|=\|w_k\|\le C e^{-\tau k/2},\qquad
       \sum_k \sqrt{k}\,\|v_k\|=O(1/\sqrt{\tau}).               \tag{6}
$$
Indeed the number of later, better-ranked values at each
position is an inversion digit in this rank order. These
digits have product law proportional to $e^{-2\tau j}$ on
their respective intervals starting at zero, by the bijection
choosing successively from the remaining ranked entries. Each
digit has upper tail at integer $j$ bounded by $e^{-2\tau j}$.
Each of the first three ranks is at most three plus its digit.
The union bound proves the first estimate, also for $w$ by §1.
Sum the geometric sequence of square roots through $1/\tau$
and use exponential decay on the remaining dyadic scales.

For a term with $e\cap D=\{i\}$ let $P_{e,l}$ test that the
positions of $e$ outside $D$ contain some rank at most $l$.
On a nonzero entry of (5) from shell $k$ to shell $l$, the
value at $i$ changes. Its replacement has rank at most $l$
and must come from $e\setminus D$ in the ket, since the input
and output are both permutations. Similarly the old value
must occur in those positions in the bra and has rank at most
$k$. Inserting these tests loses nothing. They preserve the
orientation argument, giving
$$
  |\langle w_l,H_e v_k\rangle|
       \le C\tau\|H_e\|\,\|P_{e,k}w_l\|\,\|P_{e,l}v_k\| .        \tag{7}
$$

Fix $i$ and arity $r\ge2$. On any single permutation, at most
$l\binom{n-2}{r-2}$ of the eligible sets pass $P_{e,l}$ by
choosing a position of rank at most $l$ first. Therefore
$$
       \sum_e\|P_{e,l}v_k\|^2
       \le l\binom{n-2}{r-2}\|v_k\|^2 .
$$
Apply this and its bra counterpart by Cauchy–Schwarz to (7),
then use (1). The total for the two given shells is at most
$$
     C\tau\gamma\,\frac{r-1}{n-1}
                    \sqrt{kl}\,\|w_l\|\|v_k\| .
$$
The two sums in (6) cancel the factor $\tau$. Unary terms
cannot change the value on permutations. Summing over $i,r$
and adding (4) proves
$|\langle w,A_* v\rangle|\le C'\gamma_R R_R^2/n$.
This argument uses only the input vectors and hence does not
require sign transport when $G_*=0$.

## 4. Scope

Pair the proposed two-sided derivative with $Ww$. Both estimates
together with (3) prove (2). The result complements the
[coefficient-independent pattern bound](hecke-arity.md) on
the output generator and the
[positional range bound](hecke-tail.md) on the input generator.
It constrains pointwise implementations under (1). It leaves
nonuniform interaction strengths, different embeddings of the
states, and algorithms for a finite change of parameter open.

The [tests](../../../tests/test_hecke_sign.py) compare both
derivative matrix elements with the actual Hecke Fourier
matrices. They also check the one-position cancellation and
both rank tests in (7) on all the relevant subsets of small
permutation registers.
