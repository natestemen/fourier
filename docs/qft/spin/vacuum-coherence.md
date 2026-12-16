# How much coherence does a padded vacuum test need?

15 December 2026. The [response reduction](vacuum-response.md)
uses an observable only between two copies of the same padding
isometry. This permits large coherent errors on small Fourier sectors.

* It suffices to control a compression to diagrams containing a large
  ordinary Plancherel subdiagram. Both added tableau suffixes even
  have exactly known marginal laws after rectification.
* Under the vacuum symmetries there is a sharp trace-norm bound on
  compressed error. A separate criterion uses only the individual
  hidden answer probabilities. It needs very low mean variance, but
  allows deterministic systematic errors on entire levels.
* Section 6 removes even score symmetry by padding before the Bell
  split. A low-variance bit with constant average error suffices
  even with arbitrary coherent errors and no symmetry promise.

These arguments do not construct the response. Section 5 shows why a
circuit tested on typical **ambient** shapes or individual hidden
columns can still fail on the padded subspace.

## 1. The compressed experiment

Use the [vacuum count](vacuum-response.md#1-what-is-needed)
$q_m(h)$ on zero-based letters. Write $N=n+r$ with $n,r$ even,
$2\le n\le r$, and $M=N!/n!$. Let $p$ be a permutation of the
last $r$ letters in their own coordinates. For a real function $a$
with $|a|\le 1$, write
$$
 V_p|\widehat h\rangle=|\widehat{h\oplus p}\rangle,\qquad
 R_a=\sum_{g\in S_N} a(q_N(g))|\widehat g\rangle\langle\widehat g|.
$$
For $q_r(p)=s$, the compression $V_p^\dagger R_aV_p$ has response
$a(q_n(h)+s)$. The [Fourier extension](../growth/fourier-extension.md)
gives $V_e$. Left translation by the disjoint adjacent swaps of
[the padding construction](vacuum-response.md#2-moving-the-count-with-fixed-points)
then gives a particular $V_p$ for every $0\le s\le\lfloor r/4\rfloor$
in $\widetilde O(N)$ gates.

Let $A$ be the Hermitian contraction of the physical binary
experiment on clean inputs. We need
$\|V_p^\dagger(A-R_a)V_p\|\le\xi$ for the requested counts.
Operator norms below include arbitrary entangled inputs. Keeping
the count in a separate control register gives the direct sum of these
blocks. The [conversion to label-controlled rotations](blade-correction.md#5-from-an-observable-to-a-label-preserving-experiment)
acts on this compressed experiment. Its projector checks the *logical*
clean workspace, including extension work.

For any orthogonal projector $P$ with
$\|(I-P)V_p\|^2\le b$ put $Y=P(A-R_a)P$. Then
$$
 \|V_p^\dagger(A-R_a)V_p\|
 \le \|V_p^\dagger YV_p\|+4\sqrt b.                          \tag{1}
$$
Insert $P$ on one side at a time and use $\|A-R_a\|\le2$.
Thus $\|Y\|\le\delta$ suffices at cost $\delta+4\sqrt b$.
There is no requirement on the other three blocks, including leakage
out of $P$. The projector is used only in the proof. An algorithm
promised to work on $P$ must still give a physical unitary defined
on every input.

## 2. A large guaranteed subdiagram and two typical suffixes

Let $d_\lambda$ count standard tableaux and $f^{\nu/\lambda}$
count standard skew tableaux. For any starting Fourier label
$(\lambda,P_0,Q_0)$, extension to $N$ gives endpoint probability
$$
 w_\lambda(\nu)=\frac{d_\nu f^{\nu/\lambda}}{M d_\lambda}.
                                                               \tag{2}
$$
Conditional on the endpoint, [the extension formula](../growth/fourier-extension.md#1-the-exact-isometry)
appends a maximally entangled pair of equal skew tableaux. A permutation
on the last $r$ letters rotates one skew factor unitarily, preserving
both uniform marginals. This follows from the adjacent Young
generators, which leave the first $n$ labels untouched. Distinct
input labels have disjoint output prefixes even after this rotation.
Thus every event diagonal in the two tableau labels has a diagonal
pullback. Bounds uniform in the input labels hold in operator norm.

**Exact suffix law.** Rectify either suffix by jeu de taquin.
For every $T\in\mathrm{SYT}(\tau)$, $\tau\vdash r$, its probability
is exactly $d_\tau/r!$ for every input. In fact the number of skew
tableaux of shape $\nu/\lambda$ rectifying to this particular $T$ is
$c_{\lambda,\tau}^\nu$ by the
[jeu de taquin Littlewood–Richardson rule, Theorem 7.4](https://math.univ-lyon1.fr/~ressayre/PDFs/nl_GORY.pdf#page=15).
Multiplying the uniform conditional probability by (2) and summing
over endpoints gives
$$
 \frac{\sum_\nu d_\nu c_{\lambda,\tau}^\nu}{M d_\lambda}
 =\frac{\binom Nn d_\lambda d_\tau}{M d_\lambda}
 =\frac{d_\tau}{r!}.
$$
The numerator identity is the dimension of the representation
induced from $[\lambda]\otimes[\tau]$ on $S_n\times S_r$.
Consequently a set of straight tableaux of failure probability
$\alpha$ under ordinary growth from the empty shape can be required
on **both** rectified suffixes at cost $b\le2\alpha$. There is no
independence claim or need to compute rectification in a circuit.

**Central version.** For any set of $r$-box shapes of Plancherel
mass $1-\alpha$, take $P$ to keep every ambient $\nu$ containing at
least one such shape. Then $b\le\alpha$. This follows also without
rectification by expanding
$f^{\nu/\lambda}=\sum_\tau c_{\lambda,\tau}^\nu d_\tau$
through restriction to $S_n\times S_r$.
A nonzero summand implies $\tau\subseteq\nu$ by ordinary branching
on the $r$ letters. For example, let $u=\lceil 4\sqrt r\rceil$.
It suffices to keep the diagrams satisfying
$$
              \sum_{i=1}^u \min(\nu_i,u)\ge r .               \tag{3}
$$
Indeed [the width and height bound](../growth/plancherel-path.md#1-forward-probabilities-and-their-concentration)
gives $\alpha\le 2(e^2 r/u^2)^u$. This guarantees a Durfee square
of side at least $r/(2u)$, since a diagram of Durfee side $d$ occupies
at most $2du$ cells inside the $u$-square. At most $n$ boxes can
lie outside the square.

One may additionally require $d_\nu\ge \sqrt M e^{-3\sqrt N}$.
Since $d_\lambda f^{\nu/\lambda}\le d_\nu$ by counting tableaux,
(2) bounds the additional failure by $p(N)e^{-6\sqrt N}$, where
$p(N)$ counts partitions. In the partition generating function take
$x=e^{-1/\sqrt N}$. Then
$\log p(N)\le\sqrt N+\sum_{k\ge1}1/[k(e^{k/\sqrt N}-1)]\le3\sqrt N$.
Both central restrictions therefore cost $b=e^{-\Omega(\sqrt N)}$.
For very high accuracy one can first increase the logical size by
fixed points to at least $C\log^2(2/\epsilon)$, preserving quasilinear
cost with precision logarithms. Undo this outer extension at the end.

## 3. A sharp bound on symmetric coherent errors

Let $K$ preserve the two output colors and $H$ preserve the input
matching. The orbits of their left and right actions are exactly the
levels of $q_m$. Define
$$
 B_m(t)=\#\{h:q_m(h)=t\}
 =\frac{k!\,2^{k-2t}}{t!^2(k-2t)!}(k!)^2,\qquad k=m/2,
 \qquad
 C_s=\max_{0\le t\le\lfloor n/4\rfloor}\frac{B_n(t)}{B_N(t+s)}.
                                                               \tag{4}
$$
Choose the full, empty and mixed pairs, orient the mixed pairs, then
permute the two colors separately. For any Hermitian $Y$ commuting
with $H\times K$,
$$
 \boxed{\displaystyle
      \|V_p^\dagger YV_p\|\le\delta+
      C_s\,\operatorname{tr}(|Y|-\delta I)_+}
      \qquad (\delta\ge0).                                    \tag{5}
$$
Here the trace is unnormalized. For $Z=(|Y|-\delta I)_+$ one has
$\pm Y\le\delta I+Z$. The hidden diagonal of $Z$ is a nonnegative
function $z(q_N)$, so
$$
 \|V_p^\dagger ZV_p\|\le\operatorname{tr}V_p^\dagger ZV_p
 =\sum_t B_n(t)z(t+s)\le C_s\operatorname{tr}Z.
$$
For $\delta=0$ equality is attained by the rank-one projector onto
the uniform hidden superposition at a maximizing level $t+s$.
The nonzero eigenvalue of its pullback is exactly the fraction of
that level in the image. One can use (5) in (1) whenever $Y$ is
symmetric, for example with symmetric $A$ and the central projectors
of §2. A suffix-tableau projector need not preserve this symmetry.

For $|s-r/8|\le L=o(N)$ one has
$$
 C_s\le\frac{n!}{N!}\,O(\sqrt{N/n})\exp(O(L^2/r)).
                                                               \tag{6}
$$
For $L=O(\sqrt r)$ the order is $\Theta(\sqrt{N/n}/M)$.
To see this let $a=n/2$, $b=r/2$, $v=a-2t$. At an adjacent pair of
legal $t$ the ratio of successive quotients in (4) is
$$
 \frac{v(v-1)}{(v+b-2s)(v-1+b-2s)}
      \left(\frac{t+1+s}{t+1}\right)^2.
$$
The square root lies between the expressions obtained using only
$v-1$ or only $v$ in the two fractions. Comparing with one gives a
maximum at $t=as/b+O(1)$, including endpoints. Indeed it is
increasing if $(v-1)s>(t+1)(b-2s)$ and decreasing if
$vs<(t+1)(b-2s)$. At a maximum $t+s=N/8+O(L+1)$. Stirling's
bounds in (4) give $B_m(j)/m!=O(1/\sqrt m)$ uniformly, and
$\Omega(m^{-1/2})\exp(-O((j-m/8)^2/m))$ for $|j-m/8|=o(m)$.
For the first bound the mode is within a constant of $m/8$ by the
adjacent ratio in a single level count. For the second, the
multinomial proportions are $(j/k,j/k,1-2j/k)$ near
$(1/4,1/4,1/2)$, with relative entropy $O((j/k-1/4)^2)$, and the
central binomial denominator cancels one factor $1/\sqrt k$.
Using $t$ nearest $n/8$ gives the matching lower bound in the
narrower window.

In particular at $r=n$ and $L=O(\sqrt r)$, symmetric error of norm
at most two on rank $d$ costs at most $O(d/M)$, in addition to any
small uniform error. In the wider logarithmic window include the
factor in (6). This argument uses symmetry analytically, without a
circuit implementing arbitrary permutations of $H$ or $K$.

## 4. A sufficient condition on answer probabilities alone

Suppose only that the scores
$\langle\widehat g|A|\widehat g\rangle=a(q_N(g))$
are radial. No invariance of $A$ is assumed here. Define
the mean binary answer variance
$$
 \sigma^2=\frac{1}{N!}\sum_g (1-a(q_N(g))^2).
$$
Since $A^2\le I$, the squared norm of column $g$ of $A-R_a$ in hidden
coordinates is at most $1-a(q_N(g))^2$. Sum this over the columns
selected by $V_p$ and use (4) to get
$$
 \|V_p^\dagger(A-R_a)V_p\|^2
 \le \|(A-R_a)V_p\|_{\rm F}^2\le C_s N!\,\sigma^2.            \tag{7}
$$
In particular the signs of the scores can be systematically wrong.
The [response condition](vacuum-response.md#1-what-is-needed)
separately controls whether they convey enough information. The
same argument works with a radial *upper bound* on the squared
column errors in place of the variances.

As an example, suppose $\sigma^2\le\exp(-cN/\log^k(2N))$ for fixed
$c>0$, $k\ge0$. Take $N$ of order $D n\log^{k+1}(2n)$ with $D$
sufficiently large and round to an admissible size. Then (6)–(7)
beat the factor $n!$ even in the logarithmically enlarged window.
The compressed error is $\exp(-\Omega(n\log n))$. As in §2, first
increase $n$ if needed for high precision. The response construction
uses dummy counts around $(N-n)/8$. Both its original window and
the enlarged amplification window of radius $O(\sqrt N\log^2 N)$
fit these sizes, with overhead $\exp(O(\log^4 N))$ in (6). This is a quasilinear sufficient
condition **without hidden diagonality**. It requires a low-variance
experiment at the enlarged physical size. Independent repetition of
a destructive measurement on the same hidden input is not justified.

## 5. An obstruction to using only typical ambient shapes

Let $P$ keep just the shapes with $\nu_1<n$ and set
$F=R_{(-1)^q}$, $A=PFP$. Both are $H\times K$ invariant Hermitian
contractions. This $A$ is a valid signed observable, for instance
by a unitary dilation. The discarded normalized dimension satisfies
$$
 \beta=\frac{\operatorname{tr}(I-P)}{N!}
     \le \binom Nn/n!\le (e^2N/n^2)^n .
$$
Since $P$ is central its hidden diagonal is constant. Since $F$ is
diagonal with signs, **every** hidden column has
$\|(A-F)|\widehat g\rangle\|\le2\sqrt\beta$, by writing
$A-F=-(I-P)F-PF(I-P)$. Even the answer failure on each individual
column is at most $3\beta/2$. Expand $PFP$ as
$F-(I-P)F-F(I-P)+(I-P)F(I-P)$ and use the same diagonal identity.
For $N$ between $2n$ and $n\,\operatorname{polylog} n$ this is
$\exp(-(1-o(1))n\log n)$ or smaller.

Yet for the logical trivial label $u$ every endpoint of $V_pu$
contains the first row of length $n$. Hence $PV_pu=0$, whereas
$V_p^\dagger FV_p$ is a diagonal sign in hidden coordinates and has
unit norm on $u$. The compressed error is at least one for every pad.
The missing large-row shapes are compulsory for this extension.
This example limits the column and typical-shape arguments here.
It is not a lower bound for other QFT reductions.

[Finite checks](../../../tests/test_vacuum_coherence.py) use [explicit slides,
independent Fourier matrices and level counts](../../../experiments/vacuum_coherence.py)
to check the rectification law, both rotated suffix marginals, the
sharp constant, its maximizing level, the wide-row obstruction and
the two-factor estimate in §6.

## 6. Removing even score symmetry by splitting after padding

There is a stronger route when the errors have small mean square.
It does not require radial **scores**, an invariant observable, or
column bounds on the particular padded permutations. The change is
to pad the input *before* taking its random factorization, and
compress the character test *after* the forward reports.

### A bound on whole report isometries

Use $n$ original letters and an intermediate size $m\ge n$. Let
$W=W_{n,m}$ append fixed points and $J_m$ be the
[Bell factorization](blade-correction.md#1-a-random-factorization-without-a-fourier-call).
For a unit vector $u$ in hidden coordinates, the coefficient
matrix of $J_mWu$ is
$$
        T_{xy}=\frac{(Wu)(xy^{-1})}{\sqrt{m!}}.
$$
Here $Wu$ is supported on the $n!$ permutations of the prefix.
Every row and column has absolute sum at most $\sqrt{n!/m!}$ by
Cauchy. Hence both reduced density matrices have operator norm
at most $n!/m!$. Equality occurs for the uniform subgroup vector.
For every linear map $D$ out of one factor,
$$
      \|(D\otimes I)J_mW\|\le\sqrt{n!/m!}\,\|D\|_{\rm F},       \tag{8}
$$
and similarly on the second factor. This operator inequality
automatically extends to a reference system.

Let $U_0$ be a label-preserving comparison report on $m$ letters
with uniform-average whole-permutation error $e<1/8$. Let $U$ be
the actual forward report isometry, including all its work.
The two isometries $(U\otimes U)J_mW$ and
$(U_0\otimes U_0)J_mW$ differ by at most
$2\sqrt{n!/m!}\|U-U_0\|_{\rm F}$ by telescoping. Compute a Walsh
character of the reported quotient restricted to the original
prefix, with a fixed fallback if necessary, and reverse. The two
signed blocks on the original logical space differ by at most
$$
                  4\sqrt{n!/m!}\,\|U-U_0\|_{\rm F}.            \tag{9}
$$
This step uses only **forward** error. The ideal block is diagonal
with correct signed gap at least $1-4e$ on each logical label
because the two hidden factors are individually uniform given their
product. Apply the [clean amplification](blade-correction.md#1-a-random-factorization-without-a-fourier-call)
on the original space, using the compression-to-rotation step first
if needed. Specifically simulate a rotation at angle
$\pi(1-b)/4$ on a fresh bit for signed block eigenvalue $b$.
The ideal probability of a correct character is at least
$\cos^2(\pi/8)$, and a perturbation of the signed block by $\xi$
costs at most $\pi\xi/4$ in the rotation by Duhamel's formula.
Use fresh repetitions, reversible majority, phase, and reversal.
This avoids assuming that a perturbed walk preserves any logical
label. The Walsh sandwich and [four-use decoder](../reductions/one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
complete the transform if (9) is sufficiently small compared with
$\epsilon$ divided by the number of repetitions.

As a direct example, a **destructive** reversible whole-word decoder
of mean failure $p$ is within squared Frobenius distance $2m!p$
of an ideal isometry reporting the correct word on every label.
Normalize its correct-output component in each column, choosing any
unit vector with the correct report when that component vanishes.
These comparison columns are orthogonal because the reports differ.
The correct report itself can serve as the preserved hidden label.
Thus even such a decoder suffices if $n!p$ is sufficiently small.

### A low-variance predictor with arbitrary systematic mistakes

There is a version with just a single output bit. On $m$ letters
let $a_g=\langle\widehat g|A|\widehat g\rangle$ be arbitrary,
$\sigma^2=\mathbb E_g(1-a_g^2)$ and $f_g=(-1)^{q_m(g)}$.
Suppose
$$
   \mathbb E_g (1-f_ga_g)/2\le 10^{-5},\qquad
   \sigma^2\le\exp(-c m/\log^k(2m))                            \tag{10}
$$
for fixed $c>0,k\ge0$. No symmetry of the errors is needed.
Take $U_0$ to be the [quadratic cube decoder](blade-correction.md#4-correcting-the-quadratic-on-each-family)
with ideal label-controlled rotations of scores $a_g$. Its
whole-report error is below $1/8$ by that decoder. Write
$R=\sum_g a_g|\widehat g\rangle\langle\widehat g|$. Then
$\|A-R\|_{\rm F}^2\le m!\sigma^2$. The simulated rotation with
$A$ in place of $R$ differs in Frobenius norm on the label and
answer bit by at most $(\pi/4)\sqrt2\|A-R\|_{\rm F}$, by integrating
the exponential difference with unitary factors on both sides.

In the forward report, every cube address uses fresh uniform
directions retained as orthogonal controls through the local
uncomputation. In an ideal history for fixed hidden $g$, the
directions and target address keep their original probabilities
until those calls are done. Indeed the translations are undone
at each call, all answer operations leave the addresses in place,
and the majority phase does not change branch norms. The same
holds for the inverse calls inside the cube. Even for a target
depending on an earlier probe, adding any nonempty subset of the
three fresh directions gives a uniform translated address. For a
fixed address the queried label $P_s(u)gQ$ is a bijection of $g$.
For each such label, arbitrary answer and work states cost at most
the sum of squared column errors on its two answer basis states,
times the branch probability. Orthogonality of address controls
and summation over $g$ therefore bound the Frobenius error of
each replacement by $O(\sqrt{m!}\,\sigma)$, without paying for
the number of direction words. With $T$ predictor uses,
$$
 \|U-U_0\|_{\rm F}\le O(T\sqrt{m!}\,\sigma).
$$
This includes all inner uncomputation. Here $T$ is polylogarithmic.
Taking $m$ a sufficiently large constant times
$n\log^{k+1}(2n)$ rounded to a multiple of 16 makes (9)
$\exp(-\Omega(n\log n))$. Enlarge $n$ first for high precision
as in §2. In (10) one may equivalently start from a deterministic
sign with a small constant fraction of systematic mistakes and
exponentially small **mean disagreement with that sign**. No
evaluation of this comparison sign is used in the circuit.

### A response unrelated to parity

Finally let $N=m+d$, with $m$ the intermediate size and
$d=\Theta(\sqrt m\log^2 m)$ rounded to an admissible multiple
large enough for the [shift windows](vacuum-response.md#2-moving-the-count-with-fixed-points).
Here the padding has two different jobs. The first $m-n$ letters
dilute the coherent error by (8), while the last $d$ only translate
the count. Only the interval of shifts must fit. In particular
$d/8$ exceeds twice the central window radius, and applying (8)
of the response note to $m$ letters with that radius still gives a
superpolynomially small tail. Suppose some radial $R_a$ has inverse-polylogarithmic
variation as in the [response theorem](vacuum-response.md#1-what-is-needed)
and
$$
           \|A-R_a\|_{\rm F}^2/N!
              \le \exp(-cN/\log^k(2N)).                      \tag{11}
$$
In particular (11) follows up to a factor four if $a$ is any
deterministic sign by level and the mean disagreement with that
sign is this small. It need not correlate with parity.

Use the unamplified product probes of §§3–5 of that theorem.
Each fresh product mask and shift has probabilities independent
of the hidden label, and conditional on these controls the public
translations permute the hidden basis. For a single shift the
Frobenius error of the simulated exponential is at most
$\|V_s^\dagger(A-R_a)V_s\|_{\rm F}\le\|A-R_a\|_{\rm F}$
by the same integral identity. Sum the squared errors over the
$m!$ labels and average over the control probabilities. Every
earlier ideal trial retains the label, and its records have unit
norm for that label. Telescoping gives
$\|U-U_0\|_{\rm F}\le T\|A-R_a\|_{\rm F}$ for $T$ fresh trials.
The square of (9) is thus at most
$$
       16T^2\,n!\,(N!/m!)\,\exp(-cN/\log^k(2N)).
$$
Since $\log(N!/m!)\le d\log N=O(\sqrt N\log^3 N)$, the same
choice of $m$ as above suffices. No Frobenius estimate for the
Grover-amplified probes is needed for the quasilinear conclusion.

In all three applications, physical synthesis and extension errors
bounded in operator norm are added **separately** by a gate hybrid.
One needs only inverse-polynomial operator precision for those
steps. The small mean errors are hypotheses on the comparison
algorithm before ordinary finite-precision synthesis. There is no
general procedure here for reducing the variance of a destructive
constant-error experiment to the scale in (10) or (11).
