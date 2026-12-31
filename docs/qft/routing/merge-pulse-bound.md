# A balanced obstruction to alternating pulses and a physical repair

Consider the [replacement gate](merge-telescope.md) on $m$ actual
permutation letters. The following balanced family separates two
ways to implement it.

* Even at constant error, alternating operations that preserve the
  hit and operations that preserve the total shape need
  $\Omega(\sqrt m)$ rounds in the sector-preserving model below.
  The obstruction holds for every choice of matched copy gauges.
  With normalized central signals and free hit controls the lower
  bound rises to $\Omega(m^{3/2})$ queries or integrated time,
  even with access to every conjugacy class.
* On the very same family there is a proposed $\widetilde O(m)$
  **gate** implementation. It acts on a physical permutation and
  extends by identity off the chosen sector. It handles a larger
  family in superposition, including both first margins of
  polylogarithmic Durfee size, with both second margins rows.

The two resources differ. The circuit changes the representation
of the permutation during the operation. This is a limitation on
a synthesis based on two spectral resolutions. It leaves the cost
of the unrestricted cell open.

## 1. A two-channel example with four large margins

Use the array of the [ordinary crossed matrix](../recoupling/square-recoupling.md)
$$
 \begin{array}{cc|c}
  \kappa & \eta & S \\
  \xi & \omega & \alpha \\ \hline
  R & \beta & T
 \end{array}.
$$
On $m=2n$ letters, $n\ge3$, split both axes in half. Require
$$
 R=(3,1^{n-3}),\quad S=(2,1^{n-2}),\quad \alpha=\beta=(n).
$$
Here the first position and first value factors have types $R,S$.
The second position and second value factors have types $\beta,\alpha$.
Denote this joint isotypic sector by $\mathcal D$. We keep the
entire four-carrier space.

Since $\alpha,\beta$ are rows, the three corners other than $\kappa$
are rows or empty. Both $R/\kappa$ and $S/\kappa$ are horizontal
strips. The possible first corners are exactly
$$
    \kappa_+=(2,1^{n-3}),\qquad \kappa_-=(1^{n-2}).
$$
The bottom-right hit $z=|\omega|=|\kappa|$ is $n-1$ or $n-2$.
On the other side $T/R,T/S$ are horizontal strips, giving exactly
$$
     T_+=(n+2,1^{n-2}),\qquad T_-=(n+1,2,1^{n-3}).
$$
All couplings are multiplicity free. The classical arrow pairs
the plus choices and the minus choices by the usual one-square
growth rule proved in §3. In particular every matched copy rotation
on this block is a phase on a line. It cannot change the required
destination subspace.

Let $K$ be the sum of all position transpositions and $H$ the hit.
In $\mathcal D$ write $P$ for the higher-hit projection and $Q$
for the projection onto $T_+$. The ordinary frame overlap is
$$
          PQP=\delta P,\qquad QPQ=\delta Q,
                  \qquad \delta=\frac{2}{n+1}.                   \tag{1}
$$
Here is a short derivation. Denote by $c(\rho)$ the content sum
of a diagram. The two eigenvalues of $K$ differ by
$c(T_+)-c(T_-)=n+1$ from the single box move. In the high-hit
space the compression of $K$ equals
$$
 \big(c(R)+c(S)+2c((n))-c(\kappa_+)-c((n-1))\big)P
      =\big(c(T_-)+2\big)P .
$$
Indeed use [the equal-hit formula](merge-fusion.md#1-one-scattering-gate-on-a-permutation-of-size-m)
and the two singleton off-diagonal corners. This gives the first
identity of (1) and equality of ranks gives the second.

## 2. A bound independent of all spectral angles

Allow arbitrary workspace. Each operation preserves $\mathcal D$
tensored with that workspace, and within it preserves either $H$
or $K$. Free operations preserving both include arbitrary actions
on the four carriers. Each operation may use different coherent
ancilla controls and unbounded evolution times. In particular
one may act by any matrix-valued function of the hit or of the
total shape. The class also includes pulses of the equal-hit
transposition sum. Consecutive operations of the same kind combine.

Tensor all projections with workspace identity. By (1),
$\|P-(I-Q)\|=\sqrt\delta$ inside this sector, as follows by
squaring $P+Q-I$ on the two lines. A hit operation preserves
$P$ and a total operation $U$ preserves $I-Q$, hence
$$
                 \|U^\dagger P U-P\|\le2\sqrt\delta .
$$
Start on any unit vector in $P$. After $b$ total operations the
probability of the high hit is at least $1-2b\sqrt\delta$.
The required output lies in $Q$ and has high-hit probability
$\delta$. At clean vector error $\epsilon$ its high-hit amplitude
norm is at most $\sqrt\delta+\epsilon$. Therefore
$$
        \boxed{b\ \ge\ \frac{1-(\sqrt\delta+\epsilon)^2}
                                 {2\sqrt\delta}.}                \tag{2}
$$
For any fixed $\epsilon<1$ this grows as $\sqrt m$.

### Normalized central signals

The same witness costs more if the central action uses its
physical normalization. Put $L=\binom{2n}{2}$ and $Z=K/L$.
On $\mathcal D$ the two eigenvalues of $K$ are $3n$ and $2n-1$.
By (1) the exact commutator norm is
$$
       \|[P,Z]\|=\frac{(n+1)\sqrt{\delta(1-\delta)}}L
                 =\frac{\sqrt{2(n-1)}}{L}.
$$
Indeed $P Q(I-P)$ has singular values $\sqrt{\delta(1-\delta)}$
on its support. For an evolution with generator
$D(t)+Z\otimes B(t)$, allow any sector-preserving $D(t)$
commuting with $P$ there, including unbounded hit strengths,
and arbitrary Hermitian workspace coefficients $B(t)$. The
derivative of the high-hit probability has magnitude at most
$\|[P,Z]\|\|B(t)\|$. Consequently
$$
  \int\|B(t)\|\,dt
       \ \ge\ \frac{L}{\sqrt{2(n-1)}}
                     \big(1-(\sqrt\delta+\epsilon)^2\big).
$$
This is $\Omega(m^{3/2})$ for fixed $\epsilon<1$. The same
argument permits intermediate instantaneous hit controls.

A discrete query may use $\exp(itZ)$ at $|t|\le1$ or the signal
reflection
$$
    \begin{pmatrix} Z&\sqrt{I-Z^2}\\
             \sqrt{I-Z^2}&-Z \end{pmatrix},
$$
including inverses and coherent direct sums selected by workspace.
On the two eigenvalues, which lie in $[0,3/5]$, the scalar
reflection matrix has derivative norm $1/\sqrt{1-x^2}\le5/4$.
For a matrix-valued function of this two-point spectrum the
commutator with $P$ is exactly $[P,Q]$ tensored with the
difference of its two values. Thus each query changes the
probability by at most $5\|[P,Z]\|/4$. This gives the same
$\Omega(m^{3/2})$ query bound with free sector-preserving
hit operations. A generic unitary extending a block encoding
need not have this commutator bound. In particular this proof
does not cover arbitrary access to individual controlled swaps.

### Giving away every normalized conjugacy class

This obstruction persists if the central signal is chosen freely
from **all** normalized class sums. More generally allow
$$
     Z'=\sum_C \left(\frac{1}{|C|}\sum_{\pi\in C}R_\pi\right)
                        \otimes B_C,\qquad
       B_C=B_C^\dagger,\quad \sum_C\|B_C\|\le1 ,
$$
where $C$ runs over conjugacy classes of $S_{2n}$. One query
is a unit-time evolution or the displayed signal reflection
with $Z'$ in place of $Z$. Coherent direct sums of such queries
are allowed, so a single query can select among all cycle types.
The claim follows from two bounds on the normalized characters
$r_\pm(\pi)=\chi_{T_\pm}(\pi)/d_{T_\pm}$,
$$
       \max_\pi |r_+(\pi)-r_-(\pi)|=O(1/n),\qquad
       \max_{\pi\ne 1}|r_\pm(\pi)|\le 3/4
                         \quad\text{for sufficiently large }n .   \tag{3}
$$

To prove the bounds let $r_{N,j}$ be the normalized character
of $(N-j,1^j)$, with $N=2n$ or $2n-1$ and $j=n+O(1)$. Write
$s$ for the support size of $\pi$ and $l_i\ge2$ for its nontrivial
cycle lengths. By the exterior powers of the standard module,
$$
      r_{N,j}(\pi)=
       \frac{[x^j]\,(1+x)^{N-1-s}\prod_i(1-(-x)^{l_i})}
            {\binom{N-1}j}.
$$
Indeed take the determinant of $I+x\pi$ on the point module
and remove the trivial line. For $s\le n/2$ expand the product,
obtaining at most $2^{s/2}$ signed terms, each with magnitude
$$
           w_j(h)=\binom{N-1-s}{j-h}/\binom{N-1}j,\quad 0\le h\le s.
$$
The middle binomial bound and $j=n+O(1)$ give $w_j(h)=O(2^{-s})$
uniformly. Moreover
$$
       \frac{w_{j-1}(h)}{w_j(h)}
         =\frac{(j-h)(N-j)}{j(N-s-j+h)}=1+O(s/n).
$$
Thus $|r_{N,j}|\le O(2^{-s/2})$ and
$|r_{N,j}-r_{N,j-1}|\le O(s\,2^{-s/2}/n)$ in this range.
For $s>n/2$, bounding the binomial numerator by $2^{N-1-s}$
gives $O(\sqrt n\,2^{-s/2})$ for both characters. When there
are no fixed points use the formal series for $(1+x)^{-1}$
instead, incurring only a factor two. At each fixed $s\ge2$
the magnitude bound tends to at most $2^{-s/2}$ since each
$w_j(h)\to2^{-s}$. Together with the uniform tail this gives
a limsup at most $1/2$ over nonidentity elements for the hooks.

Now induce $\mu=(n+1,1^{n-2})$ from $S_{2n-1}$. The three
summands are $T_+,T_-$ and $(n+1,1^{n-1})$. The two hooks
have dimension $O(d_\mu)$ by the binomial formula, out of
$2n\,d_\mu$ in total. The normalized induced character is
$(1-s/(2n))r_\mu(\pi')$ with $\pi'$ obtained by deleting a
fixed point, and zero without fixed points. This follows by
counting fixed cosets. Thus $r_-$ differs from that expression
by $O(1/n)$. For $s\le n/2$ the restriction of $T_+$ is
$\mu\oplus(n+2,1^{n-3})$. Its normalized character differs
from $r_\mu(\pi')$ by $O(1/n)$ by the neighboring-hook
estimate. The extra factor $s/(2n)$ times $r_\mu(\pi')$
is itself $O(1/n)$. For larger $s$ all the hook character
contributions are exponentially small. This proves (3).

In fact **transpositions maximize the character separation** for
all sufficiently large $n$. To see this, the preceding argument
gives $n|r_+-r_-|=O((s+1)2^{-s/2})$ when $s\le n/2$.
In the induction estimate the suppressed hook terms have
magnitude $O(2^{-s/2})$ before their $O(1/n)$ mixing weights.
For $s>n/2$ the scaled separation is uniformly exponentially
small. It suffices to compare the limits at fixed nontrivial
cycle types. Write
$p(x)=\prod_i(1-(-x)^{l_i})$. Then
$$
 \lim_{n\to\infty} n(r_+-r_-)
                   =2^{-s}\big(s\,p(1)-p'(1)\big).
$$
Indeed the neighboring-hook weight ratio above is
$1+(s-2h)/n+O_s(n^{-2})$. The restriction of $T_+$ weights
the two neighboring hooks asymptotically equally. Its contribution
beyond $r_\mu$ after scaling is
$2^{-s}(s\,p(1)/2-p'(1))$. In the induction formula for $r_-$
all hook character ratios have the same limit $2^{-s}p(1)$,
so the small mixing weights contribute zero in the scaled limit.
The fixed-point factor supplies the other $s\,p(1)/2$.

With $b$ nontrivial cycles all odd the result is $s\,2^{b-s-1}$,
at most $3/8$ since every length is at least three. With at
least two even cycles it vanishes. With exactly one even length
$l$ it is $l\,2^{b-s-1}$, equal to $1/2$ for a transposition
and at most $1/4$ otherwise. The uniform tail justifies comparing
these fixed-type limits to identify the eventual unique maximum
class. Its exact separation is $(n+1)/L$.

Put $u=\sum_{C\ne\{1\}}\|B_C\|$. The two total blocks of
$Z'$ are $D_\pm=\sum_C r_\pm(C)B_C$, with
$\|D_+-D_-\|=O(u/n)$ and $\|D_\pm\|\le1-u/4$.
Their exponential difference is $O(u/n)$ by Duhamel's
inequality. For $u>0$, $Y_\pm=\sqrt{I-D_\pm^2}$ have eigenvalues
at least $\sqrt{u/4}$. Solving
$Y_+ X+X Y_-=D_-^2-D_+^2$ by integration against
$e^{-tY_+},e^{-tY_-}$ gives $\|Y_+-Y_-\|=O(\sqrt u/n)$.
When $u=0$ the blocks coincide. Thus both kinds of query
have block difference $O(1/n)$ and commutator with $P$
of norm $O(n^{-3/2})$. The probability argument proves the
claimed query lower bound. The integrated-time variant charges
the time integral of the sum of coefficient norms.

The argument uses one joint sector. It does not cover operations
that temporarily move out of this sector, e.g. arbitrary changes
of the cuts, or pulses that resolve both noncommuting quantities
within one call. It does not assign a linear gate cost to a pulse.
The separate [generator bound](../recoupling/generator-barrier.md)
uses indexed normalized JM queries for full tableau readout.
The [two-phase crossing](cut-phase-pair.md) uses a different pair
of projectors, with large overlap on the desired transition.
Here that overlap tends to zero.

## 3. A direct change of coordinates

Take arbitrary positive cuts, with
$$
  |R|=a,\qquad |S|=c,\qquad h=m-c,\qquad k=m-a,\qquad
                \alpha=(h),\quad \beta=(k).
$$
Allow $R,S$ to vary with Durfee size at most $d$. The operation
below agrees on that whole sector with $A(P_{\rm crys})$ for the
positive horizontal-strip gauge and the signed crystal permutation
of the [six-factor calculation](merge-six.md). The same method
handles the unsigned choice. Elsewhere we can implement identity.
In particular this is a partial implementation of the desired
grid rule. Substituting identity on all other sectors of the full
grid has no justification.

**Label bijection.** Use common labels $R,S$, an ordinary tableau
of each, and an input $\kappa$ satisfying
$$
 R/\kappa,\ S/\kappa\ \text{horizontal},\qquad
      x=|\kappa|,\qquad z=m-a-c+x\ge0 .
$$
The other three corners are $\xi=(a-x),\eta=(c-x),\omega=(z)$,
interpreting zero as empty. All six LR spaces are lines.
The crystal output label is
$$
 \begin{aligned}
 T_1 &= \max(R_1,S_1)+z,\\
 T_{i+1}&=\max(R_{i+1},S_{i+1})+\min(R_i,S_i)-\kappa_i .
 \end{aligned}                                                   \tag{4}
$$
Indeed the second positions and the second values both have
row shape. In a representative permutation their two corresponding
subwords are therefore increasing. Collapse the second positions
to one position group and the second values to one letter group.
Standardizing equal entries precisely recovers the original
permutation, because of these two increasing conditions. The
ordinary RSK matrix rule at that square gives (4), with $z$ in its
corner. Every admissible input occurs by surjectivity of
the classical incoming frame in the
[six-factor construction](merge-six.md#3-making-all-the-deformed-labels-classical-at-once).

Equation (4) is reversible by subtraction, recovering
$\kappa$ from the lower rows. It maps onto the $T$ with
$T/R,T/S$ horizontal and $|T|=m$. For $N(\lambda)=
\sum_i(i-1)\lambda_i$ multiply by
$(-1)^{N(T)+N(R)+N(S)+N(\kappa)}$ for the signed choice.
All these operations take row scans.

**Incoming encoder $E$.** Starting with the common labels, run
one inverse positive [Pieri stream](../induction/batched-induction.md#2-a-signed-strip-of-arbitrary-size)
from each of the two tableaux $R,S$, with old shape $\kappa$.
Keep $\kappa$ throughout these streams. Recover two tableaux
on $\kappa$ and two subsets. The subsets indicate which first
positions and first values, respectively, are absent from the
upper-left corner. Apply the inverse ordinary Fourier transform
of size $x$ to the two old tableaux, consuming $\kappa$. This
gives the partial bijection between the selected $x$ positions
and $x$ values.

Complete uniformly to a permutation with that exact upper-left
partial bijection. Choose the positions of the $z$ matches
among the last $k$ positions and the matched values among the
last $h$ values. Use independent uniform bijections in the
three remaining corners. Every completion occurs once, and the
number of completions is
$$
           M=\binom{k}{z}\binom{h}{z}z!(a-x)!(c-x)!
             = h!k!/z! .
$$
Subsets, permutations and the partial bijection are recovered
by sorting the result so temporary registers are clear. The
uniform operations use reversible shuffles and subset preparation
as in the [hook recursion](../growth/hook-recursion.md).
Only the input labels $R,S$ disappear in the streams themselves.
Their sizes and $x$ can be erased from the cuts and hit count.

To check the normalization, for a mask $I$ of inserted letters
in a shape $L$ let $g_I$ shuffle the old letters and the new
letters into their specified increasing positions. Write
$$
 U_{L,I}=\sqrt{\frac{d_L}{\binom{|L|}{|I|}d_\kappa}}\,
           \rho_L(g_I) C^L_{\kappa,(|I|)} .
$$
Here $d_L$ is the number of standard tableaux and $C$ uses
positive horizontal embeddings. At a permutation with the
specified hit, with standardized partial bijection $\pi$ and
absent sets $I_R,I_S$, the carrier matrix of the encoder is
$$
    \sqrt{\frac{d_\kappa}{M x!}}\,
       U_{S,I_S}\rho_\kappa(\pi) U_{R,I_R}^{\mathsf T}.
$$
On other hits it is zero. This is precisely $\Phi_{\rm in}^\dagger$.
The two nontrivial mask changes are Pieri induction, and all the
remaining row factors give uniform sums.

**Destination encoder $G$.** On the same valid labels compute
(4) and the sign. Keep the two tableaux, then extend each by
the normalized positive horizontal skew vector to $T$ using
[signed-strip preparation](../induction/strip-fast.md). Here
$S$ is followed by $h$ letters and $R$ by $k$. Clear the old
endpoints against the shapes of the two prefixes. Apply the
inverse Fourier transform at $T$. This is
$\Phi_{\rm out}^\dagger P_{\rm crys}$ on our labels.

The ranges of $E$ and $G$ coincide with the selected four-margin
sector, since the two orthonormal coupled frames have these fixed
carrier labels and (4) pairs all their channels. In particular
$E^\dagger G$ need not be diagonal. Its noncommuting action is
what (2) made expensive to synthesize with the two pulse families.

## 4. From promised encoders to a unitary on all permutations

A plain product of the two circuit extensions can act arbitrarily
on the orthogonal complement. To obtain identity there, let $E,G$
denote the **whole** clean-encoder unitaries in a common padded
register. Write $D$ for the computational predicate on valid
labels with all input work zero. Let $\Pi$ be the physical
sector with work zero. In the ideal model
$$
                    E D E^\dagger=G D G^\dagger=\Pi.
$$
The predicate checks shapes, tableaux and interlacings by sorted
scans. Mark $\Pi$ with a flag by applying $E^\dagger$, testing
$D$ coherently, and applying $E$. Apply $G E^\dagger$ controlled
on that flag. Since this maps $\Pi$ onto itself, the same marking
circuit clears the flag. The result on the physical space is
$$
                    G D E^\dagger+(I-\Pi).
$$
This construction also provides the coherent sector test alone.
There is no assumption on either circuit away from $D$.

More precisely, if an encoder has clean isometry error at most
$\tau$ on $D$ then its implemented range projector differs from
$\Pi$ by at most $2\tau$, by expanding the product of the two
isometries. Its flagging unitary thus differs from ideal by at
most $4\tau$ on the whole padded space. On $\Pi$ the implemented
decoder differs from the ideal one by at most $\tau$, by applying
the adjoint of the implemented encoder to its forward error.
The controlled product in between therefore has at most $2\tau$
error on the ideally flagged input. The total error is at most
$10\tau$ including workspace and a reference.

For cost, the chosen $R,S$ lie in the $(d,d)$ hook, as does
$\kappa$. Adding a horizontal strip puts $T$ in the
$(d+1,d)$ hook by interlacing. Every prefix in the streams has
at most $O(d+1)$ distinct positive parts. The stream compilation
and the two promised inverse Fourier circuits of the
[hook transform](../growth/hook-recursion.md) cost
$\widetilde O(m(d+1)^2)$ gates, including the masks and all
ordered accesses. Use public length caps with zero padding
for varying sizes. Testing and changing between the labels
takes $\widetilde O(m)$ operations, as do the uniform completions
and the two prepared strips. The ranges also make the cut sizes
recoverable from the prescribed external registers. Thus the
whole unitary and its adjoint cost
$$
                     \widetilde O(m(d+1)^2).
$$
In the witness of §1, $d=1$. Both ordinary inverse transforms
here have a small shape promise. Replacing them by arbitrary
inverse transforms would make the argument circular.

The [tests](../../../tests/test_merge_pulse_bound.py) compare
(1) with four-leaf contractions up to $m=16$, evaluate (3)
on sample sizes up to $m=28$, check (4) for all
applicable permutation cuts through $m=7$, and verify the
incoming and destination encoders, their relative crossed
matrix and the identity extension on small examples. The
[dense reference](../../../experiments/merge_pulse_bound.py)
evaluates individual matrix elements. It does not compile
a finite gate implementation.
