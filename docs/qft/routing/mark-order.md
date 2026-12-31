# Keeping the ordinary labels first with isolated direct links

The [alternating-orbit reduction](word-mark.md#6-a-sufficient-many-point-case-with-no-closed-cycles)
exposes ordinary Young indices when the marks are first. There is
also a **marks-last** reduction, if some successive marks can be
adjacent on a cycle. Use $t=16m$ ordinary points and $t+m$ marks.
Every cycle contains both kinds of point. The numbers of ordinary
points between consecutive marks are a **fixed list** of $t$ ones
and $m$ zeros, indexed by the outgoing mark. No two zeros can be
consecutive on a cycle.

The same proof works for any even $t\ge16m$ at additional cost
$\widetilde O(t)$. Thus one can make the fraction of direct links
as small as any fixed inverse power of $\log(2m)$ while retaining
the quasilinear implication.

Only a particular superposition over the successors is needed.
The two-index transform on this family and its adjoint, **six calls
in total**, suffice for the unrestricted Young QFT on $S_m$ with
$\widetilde O(m)$ additional gates. This is conditional. Computing
the indicated transform remains open. Section 5 shows why simply
looking for a translated straight suffix on the strictly alternating
inputs is insufficient.

## 1. The family

Start in the temporary order of $t$ ordinary labels, $t$ auxiliary
marks, then $m$ data marks $B_1,\ldots,B_m$. Write $A_1,\ldots,A_m$
for the last $m$ auxiliary marks. The permutation $\theta$ changes
the last $2m$ positions from two runs to
$A_1,B_1,\ldots,A_m,B_m$, preserving order within each run. Let
$J$ exchange the members of the $m$ resulting adjacent pairs.
Write $w$ for the exchange of the two initial sets of size $t$.
The required input on a basis vector $g\in S_m$ is
$$
 {\cal V}|g\rangle=\frac1{t!}\sum_{u,v\in S_t}
      \left|\theta\left( ((u\oplus v)w)\oplus g\right)
                     \theta^{-1}J\right\rangle .                 \tag{1}
$$
Maps compose right to left. The two independent bijections in the
alternating part make (1) invariant under conjugation by permutations
of the ordinary labels. Each $A_i$ maps directly to $B_{g(i)}$.
All other marks map bijectively to the ordinary labels, which map
bijectively onto the auxiliary marks. In particular an orbit
description needs only a uniform bijection from the remaining $t$
marks to the $t$ auxiliaries for their successors. It can be
prepared coherently even when $g$ is a superposition. The explicit
permutation version of (1) uses two uniform permutations instead.
Sorted joins recover every input label including $u,v,g$ from the
resulting permutation, so both preparations and their inverses cost
$\widetilde O(m)$.

Assume a unitary implementation of $F_{2t+m}{\cal V}$ on initialized
inputs and access to that same circuit's adjoint.
Here $F$ is the ordinary two-index transform in the real Young basis.
If the transform accepts normalized orbit labels, include the initial
uniform successor preparation in this definition. The $J$ can be
removed on the second output index by one layer of adjacent Young
generators. With row and column coordinates these have entries
$1/d,\sqrt{1-1/d^2}$ for axial difference $d$. Switching between
row and coordinate encodings uses sorted counts. In particular we
have direct access to the transform of
$\theta(\xi\otimes\psi)\theta^{-1}$ in the linear extension of
permutation notation, where
$$
        \xi=(t!)^{-1}\sum_{u,v\in S_t}|(u\oplus v)w\rangle
$$
and $\psi$ is the arbitrary input. We never apply the long shuffle
$\rho(\theta)$ as a circuit.

## 2. The two-row prefix and the straight lower part

Write $Z_{\sigma,U,V}$ for the coordinates of $F_{2t}\xi$.
Only shapes $\sigma=(2t-j,j)$ occur. Their probabilities are
$$
  p_j=\sum_{U,V}|Z_{\sigma,U,V}|^2
      =\frac{d_\sigma}{\binom{2t}{t}}
      =\frac{\binom{2t}j-\binom{2t}{j-1}}{\binom{2t}t},
      \qquad 0\le j\le t .                                    \tag{2}
$$
Indeed averaging over $S_t\times S_t$ gives an invariant projector
of rank one on those shapes and zero elsewhere by row Pieri.
Multiplication by $w$ preserves its Frobenius norm. The normalization
in (2) follows from $F_{2t}$, and the last equality follows from
the hook formula. Keep $j\ge t/2$, with total probability
$$
         p=1-\binom{2t}{t/2-1}/\binom{2t}{t}\ \ge 1/2 .
$$
The discarded binomial is at most a third of the next one.

First consider the unshuffled state $\xi\otimes\psi$. For each
retained $\sigma$ and arbitrary $\mu\vdash m$, keep the large shape
$$
                          \lambda=(\sigma_1,\sigma_2,\mu).
$$
Its top two rows contain exactly $2t$ cells. Only $\sigma$ can be
its initial $2t$-shape in either index of this state. In fact all
other possible prefix shapes of nonzero amplitude would also have
to fit in those two rows, by (2). The skew suffix is literally
$\mu$ moved down two rows. Its adjacent matrices are the original
Young matrices since all contents have shifted equally. Thus the
unshuffled coefficient on the two concatenations of $U,P$ and
$V,Q$ is
$$
     \sqrt{h_{\sigma\mu}}\, Z_{\sigma,U,V}\,
                       (F_m\psi)_{\mu,P,Q},\qquad
     h_{\sigma\mu}=
       \frac{d_\lambda}{\binom{2t+m}m d_\sigma d_\mu}.            \tag{3}
$$
This follows by applying the two subgroup actions separately and
taking the ratio of the three Fourier normalizations.
If $H_{i,c}=\sigma_i-c+3-i$ is a top hook length in $\sigma$, then
$$
     h_{\sigma\mu}=\prod_{i=1}^2\prod_{c=1}^{\mu_1}
                   \frac{H_{i,c}}{H_{i,c}+\mu'_c}
              \ge \exp(-2/7).                                 \tag{4}
$$
Only those hooks change. Use $H_{i,c}\ge7m$ and
$\sum_c\mu'_c=m$.

## 3. Accounting for the shuffle without implementing it

After removing $J$, the available answer has $\rho_\lambda(\theta)$
on each of the two indices in (3). Test the same large shapes, and
test that the last $2m$ entries in **each** index now alternate
between the top two rows and the lower rows, starting at the top.
All preceding entries must be in the top rows. On acceptance take
the two subsequences of each tableau and raise the lower rows by
two to read $U,P$ and $V,Q$.

For $U$ let $a_i$ be the content of its $i$th entry among the last
$m$ entries. Let $b_k$ be the content of the $k$th entry of $P$
after shifting down two rows. The last $m$ top entries have columns
at least $t/2-m+1$, so $a_i\ge 7m-1$. Also
$-m-1\le b_k\le m-3$. In a shortest shuffle expression, $B_k$
crosses $A_i$ exactly when $k<i$. Every such pair is incomparable,
and $a_i-b_k\ge6m$. The **only** path reaching the tested pattern
uses the off-diagonal entry at every generator. Indeed the inversion
count between top and lower entries must increase by exactly the
length of the word. A diagonal entry or a swap between two entries
of the same kind makes this impossible. The entire path therefore
preserves the relative orders within the two kinds. This argument
also excludes contributions from different initial tableaux.

The coefficient after the test is (3) multiplied by
$$
    L(U,P)L(V,Q),\qquad
    L(U,P)=\prod_{k<i}\sqrt{1-(a_i-b_k)^{-2}} .                  \tag{5}
$$
Each factor is positive in the Young convention. In particular the
total extra weight in amplitude obeys
$$
    W=\sqrt{h_{\sigma\mu}}L(U,P)L(V,Q)
      \ \ge\ e^{-1/7}(1-1/(36m^2))^{m(m-1)/2}
      \ \ge\ e^{-1/7}(1-1/72)>1/\sqrt2 .
$$

**Computing the product.** There is no need for a quadratic table
of angles. For one pair, twice the logarithm of the square root
in (5) equals
$$
 \sum_{d\ge1}\frac{2b_k^d-(b_k+1)^d-(b_k-1)^d}{d\,a_i^d} .
$$
Expand the logarithms of the three differences about $a_i$.
Since $(|b_k|+1)/a_i\le1/2$, the tail past $D$ is bounded by
$4\cdot 2^{-D}$. For each $d$ accumulate the integer numerator
in a prefix sum over $k<i$, and divide once per $i$. Take
$D=O(\log(2m/\epsilon))$ with a sufficiently large constant.
The integers have $O(D\log(2m))$ bits. Rounding with
$O(\log(2m/\epsilon))$ extra fractional bits makes the total
error arbitrarily small compared with $\epsilon$. Evaluate (4)
and the binomial ratio for $p$ by summing logarithms, or multiply
the factors of the latter as ratios at most one. All these
operations and their reversals cost $\widetilde O(m)$.

## 4. Constant normalization and cleanup

On acceptance use an additional flag with success amplitude
$1/(2\sqrt p\, W)$. This is bounded strictly below one by the
previous estimates. Uncompute all arithmetic and replace the
successful output by canonical separate upper and lower records.
Both the tableau split and its inverse are fixed routings under
the tests in §3. The entire successful block is now
$$
     \frac12\, |Z_{\rm good}\rangle\otimes F_m|\psi\rangle,
 \qquad
    |Z_{\rm good}\rangle=
        p^{-1/2}\sum_{j\ge t/2,U,V} Z_{\sigma,U,V}
                                      |\sigma,U,V\rangle .     \tag{6}
$$
No knowledge of the phases or even an individual preparation of
the $Z$ columns is needed. Standard amplitude amplification with
one iteration takes $\sin(\pi/6)$ to one, using the reflection
on clean input and the reflection on the success flag. The input
test includes the validity of the permutation. The initial map
can be implemented by any unitary extension. The reflection about
its image uses that extension and its adjoint, and the good block
(6) alone determines the rotation on every singular direction.

This takes three calls. To remove $Z_{\rm good}$ supply the known
Fourier output of a uniform $S_m$ permutation, the sole vector
of the trivial shape $(m)$. Invert the amplified preparation on
the spectator and this reference. Unprepare the uniform permutation.
This takes another three calls, with the same spectator for every
input. Equivalently one can reverse the whole construction for
the inverse QFT. Instrument errors can be bounded by the ordinary
hybrid bound on the elementary gates. For a subspace-only oracle
take a common implementing unitary and its actual inverse. Its
input error suffices for the amplified construction since it has
a unitary extension of the ideal isometry within $O(\epsilon)$
in full norm. For instance align the two image frames by a
near-identity rotation of their subspaces followed by the
near-identity unitary matching the frames. Taking all call errors
a sufficiently small constant times $\epsilon$ and budgeting the
arithmetic separately gives the stated precision.

## 5. Why the strictly alternating projection is different

For the [strictly alternating family](word-mark.md#6-a-sufficient-many-point-case-with-no-closed-cycles)
with ordinary labels first, a smaller input of type $\mu$ forces
the ordinary prefix shape to equal $\mu$. This follows by averaging
the two half actions as in (10) of that note. To read the marks by
a translation of the two suffixes as in (3) would require
$\lambda/\mu$ to be a translate of $\mu$.

This is impossible unless $\mu$ is a rectangle. Write $r$ for its
height. For a translation by $(p,q)$ down and right, each of the
$r$ rows of the suffix starts at column $q+1$, so
$\mu_{p+i}=q$ for $1\le i\le r$, using zero padding. If $p=0$
all rows are equal. Otherwise $q=0$, $p=r$ by contiguity, and the
first added row of width $\mu_1$ forces $\mu_r=\mu_1$.

A rectangle has just two candidates, obtained by doubling the height
or the width. Each LR coefficient is one. By the shape marginal in
the alternating reduction and the hook formula the probability for
one candidate is
$$
      \prod_{x\in\mu} \frac{h_\mu(x)}{h_\mu(x)+d}
             \le \prod_{k=1}^m\frac{k}{k+1}=\frac1{m+1},
$$
where $d$ is the side being doubled. In row-reading order the hook
at entry $i$ contains at most $m-i+1$ cells. For $\mu=(d^d)$ with
$m=d^2$ every factor is at most $2/3$, giving at most $(2/3)^m$.
A rotated square has the same support. Thus this direct projection
cannot supply a constant acceptance probability on the strict
family. Other operations on the two skew suffixes remain possible.

The [finite tests](../../../tests/test_mark_order.py) compare (3)–(5)
with actual sums over permutations, check the fixed gap pattern
and compare the prefix-sum implementation to the full product.
