# Balanced signed removal at the smallest spectral gaps

Take the [signed flow](merge-flow.md) with $p=k$ and use its
parity-twisted partial-matching coordinates. Fix any constant $H$.
There is a proposed $\widetilde O_H(k)$ circuit for its columns
with $0\le h\le H$ input holes under the following additional promise.
For a partition $\alpha$ of $k$ with $\alpha_1\ge 9k/10$, both
marked types equal $\alpha$ and the internal permutation of the
$k-h$ edges has type
$$
                 \lambda_h=(\alpha_1-h,\alpha_2,\ldots).
$$
Allow all carriers and superpositions of these columns. Take
$k\ge 20(H+1)$ for convenience, using fixed-size circuits below.
Types describe the promise and are never supplied. The tail
diagram can have linear size and Durfee size of order $\sqrt k$.

These sectors include the successive smallest gaps in the signed
flow at balance. They also include the fully symmetric example
in which even the complete column has uniform output hole count
from zero to $k$. The construction moves many edges at once.
Its constants and logarithmic powers depend on $H$. It leaves
open growing input holes and branches adding to lower rows.

## 1. A second triangular factorization

Write $Z=UT$ for (3)–(4) of [the degree construction](merge-flow.md#2-orthogonalize-by-degree),
so $T$ is upper triangular by increasing edge count.
Use the inverse transpose instead,
$$
       E=Z^{-\mathsf T}=U T^{-\mathsf T},\qquad
       E_{y,x}=\mathbf1_{y\subseteq x}(-1)^{l-h}
                    \sqrt{(k)_h/(k)_l},                         \tag{1}
$$
where $x,y$ have $h,l$ holes respectively, and $(k)_l$ is falling.
Indeed intervals in matching inclusion are Boolean. Write $E_h$
for the columns with $h$ input holes. Their image only uses
spectral holes $j\le h$. The internal spectral diagrams
must contain $\lambda_h$, by the triangular containment rule of
the signed flow and its survival under inversion. With both
marked types $\alpha$ these diagrams are among
$\lambda_j$ for $0\le j\le h$, since each is between
$\lambda_h$ and $\alpha$. Each occurs once by Pieri.

Let $\Pi_j$ project onto the image of the corresponding promised
columns of $U$ with $j$ holes. Then
$$
         (I-\sum_{j<h}\Pi_j) E_h = U_h T_{hh}^{-1}             \tag{2}
$$
on our promise, since the diagonal $T_{hh}$ is the positive
Gram square root in the degree construction. Its eigenvalue
there is scalar. In particular the polar of (2) has the
same signs as the signed flow.

## 2. How much normalization is available?

Put $s=k/(k+1-\alpha_1)$. The scalar in (2) is
$\Theta_H(s^{h+1/2})$. It increases at the same rate as the
cost of summing over subsets of the output holes.

Write $M=k+h$, $r=k-h$, and
$C=C_{M,r}(\lambda_h)$ for the complete harmonic Gram in
[the scale estimate](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator).
It is $\Theta_H(s)$ since $M+1-(\lambda_h)_1=k+1-\alpha_1+2h$.
For fixed masks the incidence vector $Z_h$ is a coarse complete
matching on $r$ marks and $M$ ordinary letters multiplied by
$\sqrt{(k+h)_h/(k)_h}$. This follows by comparing the
$(k+h)!$ physical completions with the input orbit of size
$k!(k)_h$. Projecting to the top coarse rank multiplies its
norm by $1/\sqrt C$ on this type. Summing over masks now gives
one factor $J$ on each axis, the shuffle of the coarser prefix
in [the physical sign calculation](merge-flow.md#3-why-the-copy-signs-really-can-be-matched).
Thus
$$
       T_{hh}=\sqrt{\frac{(k+h)_h}{(k)_h C}}\ g_h,\qquad
       g_h=\prod_{i=0}^{h-1}
                \frac{k+h-\alpha_1+i+1}{k+i+1},                \tag{3}
$$
where $g_h$ is the eigenvalue of $JJ^\dagger$ on one marked
carrier. In particular $g_h=\Theta_H(s^{-h})$.

To check the product in (3), fix total $(M,\lambda_h)$.
After transferring $i$ specific marks to the ordinary symmetric
group, put $m=k+i$, $a=h-i$, and $b=k-i$. The only remaining
marked type inside the original $\alpha$ compatible with that
prefix is $\lambda_i$, by containment and size. For a single
further mark $j$ the projection to a longer symmetric prefix
on the present invariant space is
$$
            P_j=\frac{I+\sum_{u\text{ ordinary}}(u,j)}{m+1}.
$$
The sum over the $b$ remaining choices acts by
$$
 \frac{b+c_{(M,\lambda_h)}-\binom m2-c_{\lambda_i}}{m+1}
       =a\,\frac{M-(\lambda_i)_1+1}{m+1},
$$
using the content sum $c$. The statement about remaining types
holds by restricting the original marked action to the unchosen
marks, whose action commutes with the new prefix projection.
The final projector for an ordered sequence of choices is the
product of nested projections. Sum recursively by squared norms
and divide by $h!$ to forget order. The result is the sum of
projections for all masks, which is exactly $JJ^\dagger$.

## 3. A complete permutation as an intermediate state

Let $D_h$ choose a uniform set $I$ of $h$ sources of a complete
permutation and delete their edges, projecting their internal
bijection onto the normalized uniform permutation. Its coefficient
on every allowed deletion is $1/\sqrt{(k)_h}$. Restrict the
internal type after deletion to $\lambda_h$, defining
$A_h$ on the complete type $\alpha$. To implement the restriction,
order $I$ last in the subgroup chain and require every one of
the last $h$ Jucys–Murphy (JM) contents to exceed $0.7k$.
Within $\alpha$ this selects exactly the first-row removals.
The large contents exceed $0.8k$ and the alternatives are below
$0.2k$. The selected strip carries trivial $S_I$ action.
Write $P_I$ for this test on complete permutations.

Perform $P_I$ before deletion on the branch indexed by $I$.
Then
$$
                 A_h^\dagger A_h=(f^{\lambda_h}/f^\alpha) I.     \tag{4}
$$
Indeed averaging $P_I$ is central and the relative rank is
the dimension ratio by branching. No further loss occurs
from projecting the deleted permutation. The ratio is bounded
below by a positive constant depending on $H$. For removal of
one first-row box from $\gamma$, the hook formula gives at least
$(\gamma_1-\gamma_2)/|\gamma|$ by telescoping the factors of the
overhanging row. Apply this $h$ times. Thus the polar of $A_h$
identifies the complete $\alpha$ space with the desired input
copy. Its adjoint takes the promised input to a complete
permutation. The two spaces have equal dimension and the
averaged block is equivariant on the promise.

JM tests use bounded polynomial filters on scaled JM operators
with uniform transpositions at scale $k$. Logarithmic degree
suffices for the constant gap, for instance by coherent majority
of a constant-accuracy phase test with its reversal. Filters
preserve the complete type. A constant-cutoff singular vector
transformation implements the polar. Surjectivity gives the
promised adjoint action.

## 4. Summing over many disjoint edges

Let $Q_i$ project onto matchings missing source $i$ and
$Q_I=\prod_{i\in I}Q_i$. On complete type $\alpha$,
$$
      E_h A_h=(-1)^h\sum_{|I|=h} Q_I P_I E_0 .                  \tag{5}
$$
Here $P_I$ on partial matchings uses the same permutations of
sources. First apply $P_I$ on the complete input. The remaining
column of (1) times $1/\sqrt{(k)_h}$ agrees with $(-1)^h E_0$
on rows missing all of $I$ and vanishes elsewhere.
The full $E_0$ intertwines source permutations, proving (5).

The difficult case has $l\gg h$ physical holes. Simply
preparing $I$ uniformly and erasing it among the output holes
costs $\sqrt{\binom kh\binom lh}$ in normalization. We reduce
this to $O_H(l^h)$.

For one removed letter $i$ let $X_i$ be its JM sum divided
by $k$, excluding previously removed letters. Write the
high-content projector as $X_i f(X_i)$ on the relevant spectrum,
with $f$ zero on the low band and $1/x$ on the high band.
This bounded filter costs polylogarithmically many calls.
For example combine a majority threshold filter with the
truncated series $x\sum_{j=0}^a(1-x^2)^j$ for the reciprocal,
$a=O(\log(1/\delta))$. The latter has polynomial normalization
in $a$ by implementing each $1-X_i^2$ via the squared failure
amplitudes of a unit-scale block of $X_i$. The extra logarithms
are harmless. All factors preserve $l$.

On a fixed $l$-hole output, $Q_i X_i$ has a block at scale
$\sqrt{l/k}$. In the reverse direction choose any of $k$ letters
to swap with $i$, checking that $i$ started as a hole and that
the transposition is allowed. In the forward direction choose
one of the $l$ holes to swap with $i$, since only those swaps
can leave $i$ empty. Keep the swap index in the common record
to count repeated outputs correctly. Overlap of preparations
gives the sum divided by $\sqrt{kl}$, as claimed.

Order the removals as $i_1,\ldots,i_h$. All their JM operators
commute, and $Q_{i_j}$ commutes with each later operator since
that operator excludes $i_j$. Hence $Q_I P_I$ factors into
$Q_{i_j}X_{i_j}f(X_{i_j})$ in reverse removal order as written
from left to right. Use these blocks between uniform choice of
$I$ and inverse preparation among the missing letters.
The total normalization apart from logarithms is at most
$$
       O_H\left(\sqrt{\binom kh\binom lh}(l/k)^{h/2}\right)
                       =O_H(l^h).                               \tag{6}
$$
Use a zero block for $l<h$. Formula (6) bounds the operator norm
of the ideal sum without logarithms by using the ideal bounded
$f$. It also supplies an efficient implementation. Individual
filter errors can be made inverse polynomial in $k,1/\delta$
since $h$ is fixed.

## 5. Truncation and coherent cleanup

Use the [dyadic scale test](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
on complete input to estimate $s$ within constant factors.
At each good estimate choose $L$ capped at $k$ and otherwise
of order $s\log((k+2)/\delta)$ with a sufficiently large
constant depending on $H$. Equation (5) restricted to $l\le L$
uses the simultaneous deletion block for $E_0$ at scale
$\sqrt{L+1}$ followed by (6) padded to the maximum scale.
Its normalization is $\widetilde O_H((L+1)^{h+1/2})$.
On $l>L$ use the bound $O_H(k^h)$ in (6) and the
[exponential tail](merge-limit.md#3-a-balanced-physical-circuit-with-one-sign-spectator)
of $E_0$. This gives absolute discarded norm below $\delta$.
The ratio of block normalization to the desired singular value
in (2) times (4)'s square root is polylogarithmic.

For a fixed good estimate, construct isometries from complete
type $\alpha$ to the normalized columns of (2) composed with
$A_h$, in increasing order of $h$. To project away each previous
image, use its isometry circuit and the test of its valid input
port with blank work. Equivalently use $I-V_j V_j^\dagger$
where $V_j$ is the clean output block of the earlier circuit
on the complete input port. This version costs a factor two
in normalization per previous image, harmless at fixed $H$.
No input type predicate is needed. Indeed all the ideal blocks
on complete inputs intertwine the **target** marked action on
the left, including away from the promised types. Source JM
filters commute with that action, as do deletion sums, the
truncation, products and polar polynomials. The left type
already distinguishes all complete input sectors. Consequently
the adjoint in these products has no contamination from other
complete types. The same fact licenses taking polars on the
promised sectors alone. Divide precision over these boundedly
many nested polynomial operations, comparing the truncated
block to the exact restricted block by the tail bound. The
singular values on each good sector stay above a reciprocal
polylogarithmic cutoff.

Precompose with the adjoint polar of (4). This cancels the
intermediate identification exactly in the ideal map. The
input hole number can be erased coherently using the output
image tests just constructed, one for each $j\le H$.
Reverse the scale test on the left marked action at the
destination since the required isometry intertwines it.
Bad estimates contribute at most twice their amplitude to
clean error, so use squared error tolerances for their weights.
The same argument works on entangled inputs by the direct
sum over left types.

All subset and permutation operations use sorted scans.
A fixed number of JM stages and of nested polars, logarithmic
degrees, and no free addressed memory give the claimed cost.
The [orbit conversion](merge-flow.md#6-gate-cost-and-precision)
includes parity and the physical permutations. The circuit
is an isometry on these promised columns with its inverse on
the image. The extension on other columns is unspecified.

The [small tests](../../../tests/test_merge_holes.py) compare
(1)–(5) against degree orthogonalization for symmetric and
nontrivial tails. The identities apply whenever the removals
are valid, with exact first-row projections replacing the
wide-gap filter in the tests. They do not compile the circuit.
