# A quasilinear last transfer for determinant-twisted symmetric powers

The [normalized count transfer (15)](color-flag.md#an-explicit-final-gate-for-a-band-of-height-one)
has a direct circuit on the following family with many destinations
and a growing number of transfers. Let $m=qt$, $q\ge2$ and
$$
  0\le d\le t,\qquad T=t-d,\qquad
  \beta=(d+qT,d^{q-1}),\qquad
  V_\beta=\det^d\otimes\operatorname{Sym}^{qT}(\mathbb C^q).
$$
Use a final band of height one. The cost in bounded-arity gates
with clean error $\epsilon$ is
$$
       \boxed{\widetilde O(q(T+1))\text{ in occupation labels},
              \qquad \widetilde O(m)\text{ on column-reading words}.}
$$
Tildes hide powers of $\log((K+m+2)/\epsilon)$, with $K$
bounding the endpoint coordinates. The compact cost assumes public
capacities, or uses the caps on the given coherent family.

This is the count stage, including its signs and normalization.
The earlier band steps and the output rotations in the
[full factorization](color-flag.md#fixed-normalization-matrices)
are separate. The key restriction here is one-dimensional weight
spaces in $V_\beta$. This includes the two-coordinate spin formula
for every allowed spin, but excludes general multiplicities.
The [dual symmetric family](#4-the-dual-symmetric-family)
also has a quasilinear count transfer. For the different case
of one old plateau and arbitrary slot indices see the
[physical harmonic transfer](color-harmonic.md).

## 1. Which inputs occur

The initial multiplicity is the multiplicity of
$V_{\theta+(t^q)}$ in $V_\theta\otimes V_\beta$.
Move the determinant to the left. By horizontal Pieri this is
one exactly when
$$
             \theta_i-\theta_{i+1}\ge T\quad(1\le i<q),         \tag{1}
$$
and zero otherwise. Indeed the extra strip has $T$ boxes in
each row, so these are exactly the conditions that its columns
are distinct. This also shows why the case $T>0$ requires
singleton bands. In the rounded family take $t=2\ell$ and
$\theta_i=(q-i)\ell$. Then $d=\ell$ gives $T=\ell$ with
overlapping original tiles. Both $q$ and $T$ can grow subject
to $(q-1)\ell\le K$. For $T=0$ the count map is identity.

Use unit symmetric occupation states with the determinant factor
suppressed. Let the incoming occupations be
$(n_1,\ldots,n_p,T)$ with $p=q-1$ and $\sum_i n_i=pT$.
The physical occupations include an extra $d$ at every coordinate.
The incoming support is invariant under slot permutations, since
the old projection intertwines them and the subsequent tensor
actions commute with them. It is also invariant under the diagonal
torus. The projection has fixed weight and conjugating a chart
rotation by the torus only shifts its phase. Thus in this sector
each occurring occupation gives the whole slot carrier times its
single weight line. In particular the restriction in (14) of
[the flag construction](color-flag.md) causes no matrix mixing
between occupation labels. Our circuit extends to all occupations
of the given sum with the fresh count fixed.

For the actual column-reading input the first $d$ columns are
each full antisymmetric blocks of $q$ letters. The remaining
$qT$ letters are symmetric. This follows also by building the
tableau one box at a time. The first $d$ columns give determinant
lines, and the remaining horizontal row gives the symmetric
power. Conversely the product of these spaces is one copy of
$V_\beta$ with precisely that slot index. Leave the full columns
untouched. Convert the positive uniform multiset of the remaining
letters to its histogram, using the inverse of the
[uniform orbit preparation](color-kernel.md#3-the-normalized-problem-on-representatives),
and undo the change after transfer with the new counts. This
uses $\widetilde O(m)$ gates. With compact occupations an
arbitrary slot index already separated can simply be carried
along.

## 2. The normalized amplitudes

Write $a_i=q-i+\theta_i-\theta_q$, so $a_i>T$ by (1).
Let $r_i$ be the transfers from $q$ to $i$,
$s_i=\sum_{j=i}^p r_j$, $s_{p+1}=0$, $s_1\le T$.
Use $x_{\underline v}=x!/(x-v)!$. The off-diagonal generators
annihilate the determinant. On symmetric tensors one replacement
has coefficient $\sqrt{(n_i+1)n_q}$. It follows that
$$
  \|C_{\mathbf r}|n,T\rangle\|^2
   =T_{\underline{s_1}}\prod_i\frac{\binom{n_i+r_i}{r_i}}{r_i!}.
$$
The output occupation is $n_i+r_i$ at each old letter and
$T-s_1$ at the last. Distinct input occupations yield orthogonal
outputs for any fixed $\mathbf r$. Combining the coefficient
with the [suffix weights (17)](color-flag.md#what-breaks-for-many-fresh-letters)
gives the exact unnormalized squared amplitudes
$$
   P(\mathbf r)=\prod_{i=1}^p g_i(s_i) B_{n_i}(s_i-s_{i+1}),
   \quad B_n(r)=\binom{n+r}{r},\quad
   g_i(s)=\frac{(b_i)_{\underline s}}{(a_i-1)_{\underline s}},
   \quad b_1=T,\quad b_i=a_{i-1}\ (i>1).                       \tag{2}
$$
The normalized amplitude is $(-1)^{s_1}\sqrt{P(\mathbf r)/Z}$
where $Z=\sum_{\mathbf r}P(\mathbf r)$. For $q=2$ the symmetric
spin is $T$ and (2) reduces to the
[normalized spin row (9)](color-flag.md#one-step-that-can-be-normalized-explicitly).

For $s=0,\ldots,T$ compute positive arrays backwards,
$$
 \begin{split}
   H_p(s)&=g_p(s) B_{n_p}(s),\\
   H_i(s)&=g_i(s)\sum_{u=0}^s B_{n_i}(s-u)H_{i+1}(u).
 \end{split}                                                    \tag{3}
$$
Prepare $s_1$ with square-root amplitudes from $H_1/Z$, where
$Z=\sum_sH_1(s)$. Given $s_i$, prepare $s_{i+1}=u$ with
probabilities proportional to $B_{n_i}(s_i-u)H_{i+1}(u)$.
All factors telescope to (2). Apply the parity phase of $s_1$,
clear the arithmetic using the original occupations, take
successive differences to obtain $\mathbf r$, and update the
occupations reversibly. No branch is measured. The inverse
circuit works on the image.

A convolution per row in (3) suggests a fast Fourier transform,
but the positive terms can have an exponential range. The next
section gives the relative precision argument needed to justify
this cost.

## 3. A positive binomial convolution with relative accuracy

For finite real log inputs $x_0,\ldots,x_{N-1}$ of polynomially
bounded magnitude and nonnegative integer $n$, compute
$$
   \log\!\left(\sum_{j=0}^k e^{x_j}B_n(k-j)\right),
     \qquad 0\le k<N,                                          \tag{4}
$$
to absolute error $\eta<1/2$ using $\widetilde O(N)$ reversible
gates. Here the logarithmic factors include the bit lengths of
$n$, the magnitude bound and $1/\eta$. The case $n=0$ is a
prefix sum in the log domain. For $n>0$ let $b(r)=\log B_n(r)$.
Its first differences are $\log(1+n/(r+1))$, so the table is
available by prefix sums. Define $f(k,j)=x_j+b(k-j)$.

### A monotone list of approximate maxima

For $k<k'$ and $j<j'\le k$,
$$
       f(k,j)+f(k',j')-f(k,j')-f(k',j)\ge0.                       \tag{5}
$$
This is the discrete concavity of $b$. Choose pivots $p_k\le k$
nondecreasing in $k$ and within one of the true maximum log
score. They can be found in $O(\log(2N))$ layers. Search the
median row of the current interval over its allowed columns.
Restrict the columns of the lower-numbered rows to the left
of the pivot inclusive, and those of the higher-numbered rows
to its right inclusive. Intersect each search with $j\le k$.
At each level a near-maximum in the previous range is retained
to within the new search error. Indeed a discarded better
column and the pivot are reversed in (5), and replacing that
column by the pivot costs at most the pivot's own deficit.
For an earlier row with a discarded column the pivot is feasible
since it is smaller. For a later row a discarded column was
feasible at the median. Thus errors of $1/(2+\lceil\log_2 N\rceil)$
per maximum suffice. The ranges sharing endpoints have total
length $O(N)$ per layer.

### Keeping only a quasilinear volume of small convolutions

Choose $L=\lceil\log(16N/\eta)\rceil$. We will retain all
terms within $L$ of their row's maximum. Handle $r=k-j=0$
separately. For each dyadic $R=1,2,4,\ldots<N$, consider
$R\le r<2R$. Take $h$ the dyadic ceiling of
$\sqrt{R(n+R)/n}$, capped at $\max(1,R/4)$. Group both rows
and columns into consecutive blocks of $h$ indices. Set
$D=1+\lfloor\sqrt{20(L+1)}\rfloor$. If $R<2Dh$, use every
block pair meeting the indicated range of $r$. There are
$O(D)$ such column blocks per row block.

Otherwise for a row block $[l,u]$ keep just the column blocks
intersecting the interval
$$
        [p_{l-Dh}-Dh,\ p_{u+Dh}+Dh],                             \tag{6}
$$
also enforcing intersection with the possible distances.
Missing left and right samples give bounds $0,N-1$ respectively.

To see why this suffices, the magnitude of the second difference
at $z$ is
$$
  2b(z+1)-b(z)-b(z+2)
    =\log\left(1+\frac{n}{(z+1)(n+z+2)}\right)
    \ge\frac{n}{(z+2)(n+z+1)}.
$$
At $0\le z\le3R$ this is at least $1/(20h^2)$ in the pruning
case, where $h$ was uncapped. A violation of the left bound in
(6) gives a reversed pair consisting of the candidate and the
earlier pivot. The two rows and the two columns are each at
least $Dh$ apart. Summing the second differences in (5) over
just the $Dh$ by $Dh$ corner nearest the candidate gives a
gain of at least $D^2/20>L+1$. Distances in that corner range
downwards from $k-j$ and stay nonnegative by feasibility of
the earlier pivot. For a violation on the right the distances
increase from $k-j$ by at most $2Dh\le R$. The same gain
applies. This contradicts a deficit at most $L$ at the
candidate and at most one at the pivot. All removed terms
together contribute at most $Ne^{-L}$ times any row's total.

The pivot widths in (6) sum to $O(DN)$. Each consecutive pivot
increment occurs at most $2D+2$ times, and only $O(D)$ boundary
blocks need missing samples. Rounding to blocks therefore
retains $O(DN/h)$ pairs per octave.

### Geometric rescaling of a retained pair

For a retained pair with column block starting at $j_0$ all its
distances lie in $[R/2,3R]$, including entries outside the
octave mask. For $h=1$ there is just one distance. Choose a
center distance $r_0$ and a supporting line
$\ell(r)=b(r_0)+c(r-r_0)$ using the forward first difference.
Throughout the pair,
$$
                    0\le\ell(r)-b(r)\le C
$$
for an absolute constant $C$. Indeed the magnitude of the
second difference is $O(n/(R(n+R)))$ here, distances differ
by at most $2h$, and $h\le2\sqrt{R(n+R)/n}$.

Compute $A=\max_j(x_j-c(j-j_0))$ on this column block and
convolve
$$
  e^{x_j-c(j-j_0)-A},\qquad
     \mathbf1_{R\le r<2R}\,e^{b(r)-\ell(r)}
$$
on the required intervals, padding with zeros. Both arrays
are bounded by one. The log scale to restore in row $k$ is
$A+b(r_0)+c(k-j_0-r_0)$. Importantly this scale is at most
$C$ above the true full log total in that row. The column
realizing $A$ gives a legal summand of (4), even if it lies
outside this octave. Hence absolute numerical errors before
restoring scale turn into relative errors for the full total.

Use a zero-padded radix-two FFT of length $O(h)$ for each pair.
A polynomial in $N$ times the elementary absolute error bounds
the resulting absolute error. For example each butterfly layer
has maximum row sum at most two, the unnormalized intermediate
magnitudes are polynomial, and there are $O(\log(2N))$ layers
and one pointwise product. Rounded twiddle factors satisfy the
same estimate with a slightly larger constant per layer. Clip
negative results to zero. Combine the scaled partial answers
at each row by subtracting the largest log scale before
exponentiation, then re-add it after taking the log. That
maximum includes the zero-distance term, and the scaled sum
is bounded below by $(1-Ne^{-L})e^{-C}$ before arithmetic
error. Polynomially many pieces therefore require only
$O(1+\log(N/\eta))$ fractional guard bits up to constant
factors. Exponentials below the elementary absolute tolerance
can be set to zero. Scales need enough integer bits for the
promised log input bound, kernel values, and their products
with indices. No exponential-sized integer is computed.

### Reversible cost and composition

All the real functions just used admit polylogarithmic
arithmetic. For instance reduce logarithms by powers of two
and use the convergent series for $\log y$ in $(y-1)/(y+1)$
on $1\le y\le2$, and reduce exponentials to bounded intervals
before squaring. For rotations the same precision can be
achieved by interval bisection with trigonometric evaluations.
Comparisons near a tie may return either adjacent approximation
within the specified error. Only deterministic arithmetic on
rounded values is used for the actual reversible branches.

The pivot layers use prefix sums for lengths, expand to a
fixed capacity per layer, and fetch all table entries by a
[sorted join](carrier-resources.md#1-uniform-controls-and-reversible-data-access).
The same operations expand each kept block interval into its
pairs, copy their inputs and collect the results. With coherent
$n$ one can loop over the $O(\log(2N))$ dyadic choices of $h$
and activate only the correct one, using the public pair bound
for that length. The cap for slots of length $h$ is
$O(DN/h)$ regardless of the data. The work per pair is
$\widetilde O(h)$. Sorting networks, compute-copy-uncompute
and all padded schedules preserve the quasilinear total. This
does not assume constant-cost addressed quantum reads.

For (3) all log values are polynomially bounded, directly by
the factorial products and the number of counts. Approximating
$\log g_i$ takes only $O(T+1)$ elementary evaluations by
prefix sums. The log of a positive sum of exponentials is
one-Lipschitz in the sup norm, so at most $O(q\eta)$ absolute
error accumulates in the log messages. Normalizing a vector
with log entries perturbed by $\nu$ changes each square-root
amplitude by a multiplicative factor between $e^{-\nu}$ and
$e^\nu$. Hence accuracy $\eta$ a sufficiently small multiple
of $\epsilon/q^2$ suffices before finite preparation error.
For a controlled parent sum $s$, scan all $O(T+1)$ children
and form their positive interval sums in the log domain.
A binary tree of controlled rotations prepares the desired
amplitudes, with structurally impossible children set to zero.
Use additive rotation error $O(\epsilon/(q(T+1)))$ with a
sufficiently small constant. All tree data can be cleared
against the parent and labels before updating them. The
operator errors telescope on ideal prefixes, including arbitrary
superpositions with spectators. This proves the stated gate
bound.

## 4. The dual symmetric family

Another family has the same $\widetilde O(m)$ count cost.
For this section set $d=t+T$, $0\le(q-1)T\le t$ and take
$$
  \beta=(d^{q-1},d-qT),\qquad
  V_\beta=\det^d\otimes(\operatorname{Sym}^{qT}\mathbb C^q)^* .
$$
The same gap condition (1) follows by transferring the symmetric
power to the opposite side of the tensor multiplicity and applying
horizontal Pieri. The initial and final diagrams for Pieri are
$\theta-(T^q)$ and $\theta$, translated together by a determinant
if needed.

Here $n_i$ count holes with physical occupations $d-n_i$ and
$n_q=T$. The generator $E_{iq}$ on the dual is minus the
opposite replacement, so the parity in (15) cancels. The old
hole counts decrease by $r_i$ and the last increases by $s_1$.
Use the following changes in (2).
$$
  B_{n_i}(r)=\binom{n_i}r,\qquad
  g_1(s)=\frac{(T+s)!}{T!\,(a_1-1)_{\underline s}},\qquad
  0\le s_i\le N_i=\sum_{j=i}^p n_j.
$$
Indeed the squared generator coefficient is
$(T+s_1)!/T!$ times $\prod_i\binom{n_i}{r_i}/r_i!$.
On reachable occupations $N_i\le(q-i)T$. Initially each hole
count is $T$, and earlier lower triangular actions give upper
triangular actions on the old dual letters, which can only move
holes towards smaller indices. By (1) this guarantees $N_i<a_i$.
All rows in (3) are positive on the indicated intervals. The
common capacity $N_1=(q-1)T\le t$ suffices.

For the finite binomial convolution, the row domain becomes
$\max(0,k-n)\le j\le\min(N_{i+1},k)$ with $n=n_i$.
The two endpoints are nondecreasing, so swapping any reversed
pair in (5) stays feasible and the pivot proof is unchanged.
Handle $r=0,n$ separately, counting only once when $n=0$.
For $1\le r\le n/2$ use the same octaves clipped to this range
and take $h$ the dyadic ceiling of $\sqrt R$ with the same cap.
For the remaining distances reverse both input and output
indices, replacing $r$ by $n-r$. The second difference of
$\log\binom nr$ has magnitude
$$
       \log\left(1+\frac{1}{z+1}\right)
       +\log\left(1+\frac{1}{n-z-1}\right).
$$
This is at least $1/(3R+2)$ on the feasible portion of the
corner in the pruning proof, and $O(1/R)$ within a retained
pair. For the latter bound, a block pair intersecting the clipped
octave has all distances between $R/2$ and $n/2+2(h-1)\le3n/4$.
Thus the maximum used to restore scale still has a legal term
in the full convolution. These estimates give the same precision
and cost. Zero-probability children are excluded by range checks.

The column-reading words now start with $d-qT$ full columns.
Each remaining column has height $q-1$ and encodes a single hole.
Use the signed missing-letter basis
$(-1)^{j-1}e_1\wedge\cdots\widehat{e_j}\cdots\wedge e_q$,
identifying this factor with $\det\otimes(\mathbb C^q)^*$.
The $qT$ holes are symmetric. Indeed each prefix of complete
hole columns is symmetric on its holes and thus has precisely
the corresponding rectangular shape above the full columns.
Within the next column there is only one legal sequence of
additions reaching the next shape, from top to bottom. This
fixes the column-reading slot index. Encode or decode a hole
by sorting and signed uniform permutations of the other letters
with the displayed phase. All $qT$ blocks together take
$\widetilde O(q^2T)=\widetilde O(m)$ gates. Convert the symmetric
hole word by the same multiset operation as in §1.

## Checks and limits

The [numerical reference](../../../experiments/color_symmetric.py)
uses floating point in place of adaptive guard precision.
The [tests](../../../tests/test_color_symmetric.py) compare (2)
and its dual with exact factorial weights, the spin formula, and
actual letter replacements on tensor words with determinant
columns or signed missing-letter columns. They also check both
positive convolutions at large dynamic ranges and that the
pruning rule keeps the relevant terms in a long example. Branch
enumeration in the tests serves only to check small instances.
The circuit makes one coherent sequence of conditional preparations.

For multi-dimensional weight spaces, the scalar product (2)
would have to retain the directions of the transferred vectors
inside each weight. The argument above does not address that
matrix normalization.
