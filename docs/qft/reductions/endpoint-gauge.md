# Singular right factors at the signed RSK endpoint

Let $C_N$ be [signed RSK](hecke-carrier.md#1-the-available-action)
and $F_N$ the ordinary real Young Fourier transform. A weaker target
than the [unitary one-sided endpoint](hecke-accuracy.md#3-the-last-call-may-use-any-second-index-basis)
suffices. Allow a **flagged contraction** on permutation words,
$$
 B_N=F_N^\dagger\left[\bigoplus_{\lambda\vdash N}
           I_{d_\lambda}\otimes M_\lambda\right] C_N,
 \qquad K_\lambda=M_\lambda^\dagger M_\lambda\preceq I.             \tag{1}
$$
A circuit realizes the indicated block between two specified work
states, with efficiently testable success and a physical adjoint.
Include input and output word validity in the block. Neither $M$
nor its singular vectors need to be available separately.

Take $l$ the next power of two at least $n$. The following two tests
suffice for a full clean two-index QFT on $S_n$, for $0<\alpha\le1$.

* At size $n$ require $\operatorname{Tr}K_\lambda/d_\lambda\ge\alpha$
  for every shape.
* At size $2l$, for each dyadic $b\le l$ set $H=l/b$, let
  $D$ be the column-major tableau of $R=(b^H)$ and take
  $\nu=R+\lambda$ for any $\lambda\vdash l$ of height at most $H$.
  For each $Q\in\operatorname{SYT}(\lambda)$ require
  $\langle D\mid Q|K_\nu|D\mid Q\rangle\ge\alpha$,
  where $D\mid Q$ denotes the **single** horizontally concatenated
  recording tableau. One can even use a different block for each $b$.

For inverse-polylogarithmic $\alpha$ there are only polylogarithmically
many calls, and $\widetilde O(n+S)$ other gates and work, hiding
logarithms of $n/\epsilon$, with $S$ the maximum workspace of a
call including its flag tests. In particular, the stronger condition
$\|B_N|x\rangle\|^2\ge\alpha$ on every basis word at both sizes
suffices. No lower singular value bound is required, even on the
span of the padded inputs. For example, projecting onto the sum
direction in each pair of recording coordinates, retaining an
unpaired singleton, passes **both** tests with $\alpha=1/2$.

Sections 1–3 prove the reduction. Sections 4–5 give a direct exact
algebraic factorization and a normalization obstacle even for dense
corrections of the raw column frame.
A quasilinear circuit for (1) with these guarantees remains open.

## 1. Right translation fills the missing multiplicities

First suppose clean $C_n$ is available. Write
$|b(P,Q)\rangle=F_n^\dagger|\lambda,P,Q\rangle$. Prepare a uniform
permutation $g$ in a new register, retain it, right translate the
input by $g^{-1}$, then apply $C_n B_n^\dagger$. In the successful
block $T$ the result on $b(P,Q)$ is
$$
 |\lambda,P\rangle\otimes
 \frac{1}{\sqrt{n!}}\sum_g |g\rangle M_\lambda^\dagger\rho_\lambda(g)|Q\rangle.
$$
This spectator map has Gram matrix $p_\lambda I$, where
$p_\lambda=\operatorname{Tr}K_\lambda/d_\lambda$, by Schur averaging.
After normalization it is an isometry, including for singular $M$.

For clarity, amplification only has to preserve the unknown
spectator up to a shape phase. Put $z=e^{i\pi/3}$ and phase the
input and success subspaces by $z$, with operators $S_i,S_o$.
Replace the physical unitary $U$ by $U S_i U^\dagger S_o U$.
Multiplication gives the new successful block
$$
          (2z-1)T+(z-1)^2 TT^\dagger T.
$$
Thus each shape keeps its spectator direction and the failure
probability cubes. After $j$ stages it is at most
$e^{-\alpha 3^j}$. Taking $3^j=O(\alpha^{-1}\log(2/\epsilon))$
large enough gives the required clean
[one-sided isometry](one-sided.md#1-the-precise-one-sided-condition).
The [four-use decoder](one-sided.md#3-four-uses-remove-all-opaque-multiplicities)
cancels all spectator phases. This argument needs no dimension
computation or Bell state preparation.

On contractions the displayed polynomial is $5$-Lipschitz by
telescoping. Thus an initial block error $\eta$ contributes at most
$5^j\eta$ in the final successful block. If that block is within
$\xi$ of the chosen isometry, the total vector error including
failure is at most $\sqrt{2\xi}$ by unitarity. Choosing initial
errors $O(\epsilon^2/5^j)$ with small enough constants therefore
suffices for (1), RSK and uniform preparation. Approximate phase
gates can be charged by ordinary telescoping over the $O(3^j)$
physical operations. The other work consists of reversible
permutation operations and tests on the work registers.

## 2. Recovering insertion even when the recording changes

Use the equal-halves [rectangle construction](hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau)
at size $2l$. Let $\Pi$ project onto words whose first $l$ positions
have recording tableau $D$. This predicate costs $\widetilde O(l)$.
Reverse each successive length-$H$ run into a column and check
strict increase down columns and across rows. Necessity and
sufficiency follow from the [rectangle word formula](hecke-carrier.md#2-reading-a-rectangle-when-its-recording-tableau-is-fixed).
On shape $\nu$ this is exactly the right projector $\pi$ onto
$D\mid Q$ with unrestricted $Q$ of shape $\lambda$.

For $h$ exchanging the two halves, use the flagged block
$$
 A=\Pi B_{2l}^\dagger L_h B_{2l}\Pi,
 \qquad
 C_{2l} A C_{2l}^\dagger\big|_\nu=\rho_\nu(h)\otimes G,
 \qquad G=\pi K_\nu\pi.                                         \tag{2}
$$
Use fresh work for successive blocks so that all flags must succeed.
Prepend the fixed word $w(D,D)$ to an arbitrary standardized word
of length $m\le l$ by direct sum, padding the latter to $l$ with
increasing high letters. Write $P,Q$ for its padded tableaux and
$q=D\mid Q$. Its height is at most $H$ in this round.
The input pair is $(D\mid P,q)$. With endpoint signs canceled,
the successful output is
$$
       \sum_S c_S|PS\rangle\otimes G|q\rangle,\qquad
       \sum_S|c_S|^2=1.                                        \tag{3}
$$
Here $PS$ starts with $P$ and the remaining vector depends only
on the shape and the fixed rectangle. This is the
[carrier identity](hecke-carrier.md#3-exposing-the-first-columns-of-an-arbitrary-insertion-tableau).
Success probability is $\|Gq\|^2\ge\alpha^2$.

Every supported recording still starts with $D$. Hence the same
[display replacement](hecke-carrier.md#4-replacing-the-exposed-columns-without-disturbing-the-tail)
$J$ works on every term. Save the first $b$ columns restricted to
labels at most $m$, replace their $k$ entries by $1,\ldots,k$ in
column order and relabel the remaining original entries increasingly
into $k+1,\ldots,m$. Write $P'$ for the changed padded tableau.
Now **just gather the letters with values in $[k+1,m]$** and
standardize. Their insertion tableau is exactly the remaining
original columns by interval restriction and the column reading
representative. This works irrespective of the recording or $S$.
In particular the high padding positions need not be known after
a successful move.

Use this gathered word as the input to the next doubled-width
round, tracking the sorted list of original labels as in
[the carrier iteration](hecke-carrier.md#5-iterating-on-the-remaining-subword).
After $r=1+\log_2 l$ rounds this yields the exact insertion tableau.
Apply the same procedure to the inverse word for its recording.
Only a forward XOR oracle for the pair has been constructed so far.

## 3. Recovering the exact word and controlling errors

For a reversible update that preserves the recording, take the
additional step $A^\dagger$ after $J$ in (3). On the padded input,
$A^\dagger J A$ has the following successful output in tableau
coordinates, with the saved columns understood,
$$
                   |D\mid P'\rangle\otimes G^2|q\rangle.          \tag{4}
$$
Indeed $J$ leaves the suffix vector untouched and this vector is
the same for $P'$ as for $P$. The reverse trial uses
$A^\dagger J^\dagger A$ on the corresponding padded updated word
with the saved columns. It gives the original insertion tableau
and the **same** $G^2|q\rangle$. This uses the valid inverse
display on every recording in the range of $\pi$.

The wanted recording $q$ has amplitude
$\langle q|G^2|q\rangle\ge\alpha^2$. Distinguish that term by
the forward oracle of §2. In (4) and its reverse the words are
direct sums of $w(D,D)$ and a length-$l$ word, since both tableaux
are horizontal concatenations with the same initial rectangle.
Check that the recording of the latter word agrees with the
input's suffix recording, including the padding. These two calls
involve words of length $l$, so §2 applies without any further
increase in oracle size. On success the exact desired word is
obtained with probability at least $\alpha^4$. The dummy letters
then occur in their prescribed positions.

This supplies both directions of every classical replacement.
They can therefore be used in the
[gather-and-scatter conversion](hecke-carrier.md#5-iterating-on-the-remaining-subword)
that keeps the full recording tableau fixed. At the end the word
is $w(D_\lambda,Q)$, recoverable directly from $Q$ by inverting
its column reading word. Thus both $C_n$ and its adjoint are
available, including the computable shape sign.

Here are details of the coherent cost. Copy basis sources by XOR,
use fresh trials and retain all outcomes. Copy a selected output
word before using it as the next trial source. Keeping those
records makes the distribution for each fixed basis source exactly
the classical retry distribution. Supposing each size-$2l$ block
has operator error at most $\tau=\alpha^2/(128\sqrt r)$, the
successful map of (2) errs by at most $2\tau$. A forward trial
therefore has correct flagged probability at least $\alpha^2/4$
and wrong flagged probability at most $4\tau^2$. Taking the first
success among $\lceil4\alpha^{-2}\log(32r)\rceil$ trials gives
failure or error at most $1/(32r)+16\tau^2/\alpha^2$. A union
bound over the $r$ conditional rounds gives error below $1/16$.
Repeat this complete procedure for each tableau. As in
[the basis amplification argument](hecke-accuracy.md#2-removing-all-errors-and-phases-from-the-classical-map),
majority on whole strings, XOR into a target and physical reversal
gives clean operator error $\zeta$ with $O(\log(2/\zeta))$ repeats.
Keeping the source makes the comparison a direct sum, even on
entangled inputs.

For (4) or its reverse take $\zeta\le\alpha^2/128$ for each
recording check. The total successful block error is at most
$4\tau+2\zeta\le\alpha^2/16$. The correct flagged probability
is at least $\alpha^4/4$ and the wrong one at most $\alpha^4/256$.
The first success in $\lceil 4\alpha^{-4}\log 32\rceil$ trials
therefore has error including failure below $1/16$. Repeat with
majority, XOR and reversal to the desired precision divided by
$O(r)$, then use the two XOR directions to erase the old word.
All counts are polylogarithmic for the stated $\alpha$. Tests
and the inverse of $J$ can use arbitrary reversible extensions on
invalid data. Their behavior there is covered by the error bounds.

## 4. A direct signed-orbit factorization and its normalization

Use $R,C,H,K,w$ as in the
[signed seed identity](one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape),
so $w$ takes column numbering to row numbering. Write $u_{T,P}$ for
the unique permutation taking the label in every cell of $T$ to
the label of the same cell in $P$. Define
$$
 \begin{aligned}
 X_\lambda|P\rangle&=\rho_\lambda(u_{R,P})|R\rangle,&
 Y_\lambda|Q\rangle&=\rho_\lambda(u_{C,Q})|C\rangle,\\
 D|\lambda,P,Q\rangle&=
 \frac{1}{\sqrt{|H||K|}}\sum_{h\in H,k\in K}\operatorname{sgn}(k)
 |u_{R,P} h w k u_{C,Q}^{-1}\rangle .
 \end{aligned}
$$
Left and right translation of the seed gives
$D=F_n^\dagger\bigoplus_\lambda(X_\lambda\otimes Y_\lambda)$.
For any right factors $M_\lambda$ this yields the direct formula
$$
 B_n=D\left[\bigoplus_\lambda X_\lambda^{-1}\otimes
                   (Y_\lambda^{-1}M_\lambda)\right]C_n.            \tag{5}
$$
Each signed column can be prepared in quasilinear cost **with its
controls retained**. Erasing those controls, implementing the
correction and directly using word inputs in (5) are separate
issues.

To verify the inverses, take any seed $T$ and order the tableaux by
increasing inversion distance from its cell order. Then
$Z_T|P\rangle=\rho(u_{T,P})|T\rangle$ is upper triangular, with
positive diagonal
$$
 a_T(P)=\prod_{\{x,y\}\ \mathrm{reversed\ between}\ T,P}
       \sqrt{1-1/(\operatorname{ct}(x)-\operatorname{ct}(y))^2}.  \tag{6}
$$
Indeed, adjacent sorting crosses only reversed incomparable cells.
Every diagonal choice in the Young product leaves fewer swaps than
the required distance, so only the all-swap term reaches that
distance, and it reaches $P$. This proves (6), and identifies the
orthogonal factor in the positive-diagonal QR decomposition of
$D$ as $F_n^\dagger$ in the indicated orders. Equivalently use
the right polar gauge
$M=Y(Y^\dagger Y)^{-1/2}$ in (5) to correct only the right Gram
matrix while keeping the left triangular correction.

Every incomparable pair is reversed between $R$ and $C$, hence
$$
 a_R(P)a_C(P)=a_C(R)
    =\sqrt{\frac{n!}{d_\lambda |H||K|}}=:c_\lambda
$$
by taking the amplitude at $w$ in the signed seed. For a square
$\lambda=(p^p)$, $n=p^2$, the hook formula gives
$\log d_\lambda=\frac12 n\log n+O(n)$ and
$\log c_\lambda=-\frac14 n\log n+O(n)$. In particular $X$ has
least singular value at most $c_\lambda$, by the diagonal of
$X^{-1}$. Even invertible diagonal rescaling of these normalized
columns cannot lower the condition number below $1/c_\lambda$.
The norm is at least the modulus of the weight on column $C$,
and the inverse norm at least its reciprocal divided by
$c_\lambda$.

Two further limitations distinguish the left and right problems.

* **Libraries of relabelings.** For any seed $T$ of the square,
  if $a_T(P)\ge e^{-t}$, (6) gives inversion distance at most
  $8nt$ since all content gaps are at most $2p$. Thus the number
  of such tableaux is at most
  $\binom{n+\lfloor8nt\rfloor}{n}$, by encoding a permutation by
  its $n$ inversion counts and dropping their individual caps.
  At $t=O(\log n)$ this is $\exp(O(n\log\log n))$. Even a
  library of $\exp((1/2-\delta)n\log n)$ arbitrary seeds for
  fixed $\delta>0$ covers a vanishing fraction of targets at
  inverse-polynomial overlap. This estimate concerns the canonical
  cell relabeling, with no restriction on other group actions or
  coherent combinations.
* **Leaving the right frame uncorrected.** Even if the left
  correction were free, $M=Y/\|Y\|$ has
  $\operatorname{Tr}(M^\dagger M)/d=1/\|Y\|^2$ since all columns
  have norm one. On the square,
  $$
     \|Y\|^2\ \ge
       \left(1+\frac{(p-1)^2}{p^2}\right)^{\lfloor p/2\rfloor}.
  $$
  Pair consecutive columns of $C$. In each pair use its local
  labels $1,\ldots,2p$. Either leave the pair alone or exchange
  $i\in[2,p]$ with $j\in[p+1,2p-1]$ and sort within columns.
  All these fillings are standard, independently across pairs.
  For one pair the generator matrices are exactly those of the
  two-column rectangle since the contents have a common shift.
  The expectation at the column seed of any cross-column
  transposition equals $1/p$. The entries are equal by the sign
  action within each column, and summing over $(i,p+1)$ for
  $1\le i\le p$ gives the content $1$ of $p+1$ by the
  Jucys–Murphy rule. Sorting within the columns changes only
  a sign, since the resulting relabeling is that transposition
  composed on the right with a column permutation. The subspace
  of all independent pair fillings carries the tensor product
  of the pair actions, again by the adjacent generator rule.
  Summing the squared overlaps on this family gives the stated
  lower bound on the squared norm of row $C$. Scalar normalization
  therefore leaves at most $\exp(-\Omega(\sqrt n))$ mean success.
  The same row bound rules out arbitrary column weights if
  **every** column must have inverse-polynomial squared norm in a
  contraction.

These are limitations of particular choices in (5), with no general
gate lower bound.

## 5. Even arbitrary column weights have exponentially small mean success

There is a stronger bound on the uncorrected right frame. For even
$p$ take $\lambda=(p^p)$, $n=p^2$, $d=d_\lambda$, $Y=Y_\lambda$.
For **every** diagonal $D_w$ such that $M=Y D_w$ is a contraction,
$$
            \frac{\operatorname{Tr}(M^\dagger M)}d
                        \le e^{-\Omega(n)}.                     \tag{7}
$$
The weights may vanish on any subset. The argument uses the sum
$J$ of transpositions on the first $k=n/2$ labels. Its eigenvalue
on a tableau with prefix shape $\mu$ is the content sum $c(\mu)$.
In particular $\|J\|\le kp$.

### Most columns have large negative expectation

Write $a_i$ for the number of labels at most $k$ in column $i$ of
$Q$, and $v_Q=Y|Q\rangle$. The expectation of a transposition
is $-1$ for two labels from the same column of $Q$ and $1/p$ for
different columns. The latter calculation in §4 applies to any two
columns. Permuting entire columns preserves the seed line since
it normalizes the column subgroup and its sign space in this irrep
is one-dimensional. Consequently
$$
 \langle v_Q,Jv_Q\rangle
 =\frac{\binom k2}p-(1+1/p)\sum_i\binom{a_i}2
 =\frac n8-\frac{1+1/p}2\sum_i(a_i-p/2)^2.                      \tag{8}
$$

Put $m=p/2$ and $s=\sum_i(a_i-m)_+$. This counts small labels in
the lower half of $Q$. The number with given $s$ is at most
$d_{(p^m)}^2\binom{k}{s}^2$. Standardize the two horizontal
halves separately and specify which $s$ small labels were below
and which $s$ large labels were above. The hook formula gives
$$
 \frac{d_{(p^m)}^2}{d}
   =\binom nk^{-1}\prod_{i=0}^{m-1}
     \frac{(i+p+m)!\,i!}{(i+p)!\,(i+m)!}
   \le (n+1)2^{-n}\binom{p+m}m^m
   \le (n+1)2^{-n/4}.
$$
Each factor in the product decreases with $i$. For $s\le k/64$,
$\binom{k}{s}^2\le (64e)^{n/64}\le 2^{n/8}$. Thus outside an
$e^{-\Omega(n)}$ fraction, $\sum_i(a_i-m)^2\ge 4s^2/p=\Omega(p^3)$.
By (8), for some fixed $u>0$ and all sufficiently large $p$ these
columns have expectation at most $-2up^3$. Each then has at least
a fixed positive squared norm in the spectral projector
$E=\mathbf1_{J\le-up^3}$, by the bound on $\|J\|$.

### This spectral tail has exponentially small rank

The number of standard tableaux with prefix $\mu$ equals
$d_\mu d_{\mu^c}$ for the rotated complement $\mu^c$. In coordinates
$x_i=\mu_i+p-i$, $L=2p-1$, the hook formula writes this weight as
$$
             W(x)=(k!)^2
              \frac{\prod_{i<j}(x_i-x_j)^2}
               {\prod_i x_i!\,(L-x_i)!}.                       \tag{9}
$$
Take $y$ from $\mu^\top$ in the same way, so $W(y)=W(x)$.
If $|c(\mu)|\ge up^3$, the two shapes have opposite content sums,
hence $\|x-y\|_1\ge 2up^2$ by counting cells of their symmetric
difference. Thus $\|x-y\|_2^2\ge4u^2p^3$.

For the midpoint $z=(x+y)/2$, extend $\log(t!)$ to $[0,L]$ by
linearly interpolating the values of
$\log(t!)-t^2/(4p)$ and adding back $t^2/(4p)$. The interpolated
part is convex because
$\log(1+1/t)\ge1/(t+1)\ge1/(2p)$ at interior integer $t$.
Concavity of each log gap and both factorial terms in $\log W$
therefore gives
$$
               \log W(z)\ge\log W(x)+\|x-y\|_2^2/(8p).
$$
Round the first half of the half-integer coordinates up and the
rest down. Their number is even and this preserves the sum.
The corresponding averaged row lengths remain weakly decreasing
and in $[0,p]$, so the rounded vector gives a valid shape.
Log factorials change by $O(p\log p)$ in total. Each gap changes
by at most one and is at least $j-i$ before and after, so the log
Vandermonde loss is also $O(p\log p)$. The rounded shape thus has
weight at least $W(x)e^{\Omega(n)}$ and at most $d$. Summing over
at most $\binom{2p}p$ shapes gives
$\operatorname{rank}E\le d e^{-\Omega(n)}$.

Finally,
$\sum_Q |w_Q|^2\|Ev_Q\|^2=\operatorname{Tr}(E M M^\dagger)
\le\operatorname{rank}E$. Each exceptional column has
$|w_Q|^2\le1$. The other columns have the constant lower bound
on $\|Ev_Q\|^2$, proving (7). This rules out diagonal reweighting
even for the averaged test in §1. It leaves open corrections
that mix different recording coordinates.

### Arbitrary dense corrections also require large normalization

For every matrix $Z$ with $YZ$ a contraction we have
$$
   \frac{\operatorname{Tr}((YZ)^\dagger YZ)}d
        \le e^{-\Omega(n)}(1+\|Z\|^2).                          \tag{10}
$$
Thus even inverse-polynomial mean success requires
$\|Z\|=e^{\Omega(n)}$. We prove that
$\|(I-E)Y\|_{\rm F}^2\le d e^{-\Omega(n)}$. The two contributions
to $\|YZ\|_{\rm F}^2$ are then bounded by $\operatorname{rank}E$
and $\|(I-E)Y\|_{\rm F}^2\|Z\|^2$, giving (10).

**A classical law for the spectral measure.** For fixed $Q$ with
counts $a_i$, independently choose a uniform $a_i$-subset of
$[p]$ for each column. Concatenate these sets as strictly decreasing
runs. The RSK shape $\mu$ of this word has exactly the law of
the prefix shape in $v_Q$, with weakly increasing insertion rows.

Indeed, take $n$ tensor positions of alphabet size $p$ and put the
unit alternating tensor on the $p$ sites of each column of $Q$.
This realizes $v_Q$ up to a multiplicity state. The tensor space
is a sum of word permutation modules, one per histogram. By
horizontal Pieri only shapes of height at most $p$ occur. The sign
condition in each of $p$ columns requires width at most $p$ by
vertical Pieri, forcing the square. Within the square the sign
space on these columns is the single line of $v_Q$. Tracing out
the last $n-k$ positions gives the normalized projector onto the
product of alternating spaces on the remaining column sets.
In fact a single alternating tensor split across $a,p-a$ sites
has equal Schmidt coefficients indexed by $a$-subsets, by grouping
terms of its signed permutation sum.

Regroup the first $k$ positions by column, which preserves their
shape projector. The dimension of the alternating subspace of
type $\mu$ is the product of two counts. The multiplicity in
the full $k$-position tensor space counts semistandard tableaux
of shape $\mu$ on $[p]$ by horizontal Pieri on each histogram.
Within each copy of $[\mu]$, vertical Pieri counts chains of
vertical strips of sizes $a_1,\ldots,a_p$. The product counts
the proposed words by RSK. Indeed their recording tableaux have
a descent at every interior step of a decreasing run, by the row
bumping rule. This is equivalent to taking each vertical strip
in increasing row order, the unique order with those descents.
The total dimension and number of words both equal
$\prod_i\binom p{a_i}$, proving the law.

**Concentration.** Replacing one member of one subset changes
the sum of the first $j$ row lengths of $\mu$ by at most one for
every $j$. By Greene's rule this sum is the maximum size of a
union of $j$ disjoint weakly increasing subsequences, and the two
words share a deletion of length $k-1$. For completeness one
can standardize equal letters from left to right and use Knuth
equivalence to the row reading word. The subsequence maximum is
unchanged by $xzy\leftrightarrow zxy$ for $x<y<z$. Only a chain
containing $x,z$ can be disrupted. Replace $z$ by $y$ if unused,
and if a second chain contains $y$, change the two local segments
to $x,y$ and $z$ and swap the tails. The reverse move preserves
all existing chains, and reversal and complementation handle
the other Knuth move. In the bottom-to-top row reading word,
columns bound the union size and taking the top $j$ rows attains it.

For the two shapes $\mu,\mu'$ the content difference is
$$
 c(\mu)-c(\mu')=\sum_{i=1}^p
    (\mu_i-\mu'_i)(\mu_i+\mu'_i+1-2i)/2 .
$$
The coefficients decrease over a range at most $2p$ since each
run contributes a vertical strip. Summation by parts bounds this
difference by $2p$. Reveal each subset by successive sampling
without replacement. Conditional on two possible next values,
couple the remaining choices by interchanging those values.
The completed subsets differ by at most one replacement. Hence
the martingale of conditional expected content has increments
bounded by $2p$ for $k$ draws. On each typical column from (8),
the probability that content exceeds $-up^3$ is at most
$\exp(-u^2p^6/(8kp^2))=e^{-\Omega(n)}$ by bounded differences.
This is precisely $\|(I-E)v_Q\|^2$. Including the exceptional
columns gives the claimed Frobenius estimate.

The estimate also survives a library of frames. If
$M=\sum_{j=1}^s L_j Y Z_j$ is a contraction, project onto the
span of the ranges of $L_j E$. Its dimension is at most
$s\operatorname{rank}E$. On the orthogonal complement only the
terms $L_j(I-E)Y Z_j$ contribute. The triangle inequality gives
$$
 \frac{\operatorname{Tr}(M^\dagger M)}d\le e^{-\Omega(n)}
       \left(s+\Big(\sum_j\|L_j\|\|Z_j\|\Big)^2\right).
$$
Thus subexponentially many changes of basis with subexponential
normalization still fail the mean test.

This is a bound on the normalization of a **separate** correction.
A joint implementation of the product could avoid it.
The [small checks](../../../tests/test_endpoint_gauge.py) exercise
the right twirl, singular recording update, signed factorization,
prefix energy law and midpoint weight estimate.
