# A quasilinear absolute Hecke transform on fat hooks

Fix $a,b\ge0$, $D=a+b\ge1$. In the
[real Hecke Fourier convention](hecke-barrier.md#1-basis-trace-and-conventions)
let $\mathcal H_{a,b}$ contain all triples $(\lambda,P,R)$
with $\lambda_{a+1}\le b$. The inverse $F_n(t)^T$ on this
whole span and the forward transform on $F_n(t)^T\mathcal H_{a,b}$
have clean bounded-arity circuits of gate and workspace cost
$$
            n\,\mathrm{poly}\big(D,\log(2n/\epsilon)\big).          \tag{1}
$$
The error is at most $\epsilon$ in isometry norm including scratch.
This is quasilinear for polylogarithmic $D$, including **all hooks**
at $a=b=1$ and every shape of polylogarithmic Durfee size with
$a=b$ set to that cap. The bound is uniform over real $t$ given
its clipped value to logarithmic precision as specified in §5.
It works on superpositions of both tableau indices and shapes.
The [range flag argument](../routing/merge-pulse-bound.md#4-from-promised-encoders-to-a-unitary-on-all-permutations)
also implements a coherent test of this sector on arbitrary inputs
using the inverse encoder and its adjoint. The transform itself has
a promise, and the unrestricted quasilinear QFT remains open.

The key identity is simple to implement. In the
[ordinary signed induction stream](../induction/batched-induction.md#the-local-rule)
keep the tests, signs and label updates. **Replace every surviving
content $c$ in the interlacing matrix by**
$$
           x_c=\frac{1-e^{-2tc}}{2\sinh t},\qquad x_c=c
                                \ \text{at }t=0.                \tag{2}
$$
This gives the exact signed Hecke induction, even for long runs.
The argument below explains why the nonunitary individual Hecke
generators lead to these orthogonal blocks. The
[two-index hook recursion](../growth/hook-recursion.md) then
works with weighted signed words and with no large Hecke generator
product in the circuit.

## 1. Signed parabolic restriction

Write $Q=e^{2t}$, $[d]=\sinh(td)/\sinh t$ with $[d]=d$ at zero,
and $[k]!=\prod_{j=1}^k[j]$. Use $T_i^2=1+2\sinh(t)T_i$ and
$T_g$ the standard basis for permutations $g$. A signed run
of size $k$ has character $\chi_\sigma(T_i)=\tau=\sigma e^{\sigma t}$
for $\sigma\in\{1,-1\}$. Its trace weight is
$$
    b_{\sigma,k}=\left(\sum_{s\in S_k}\tau^{2\ell(s)}\right)^{-1}
          =\frac{e^{-\sigma t\binom{k}2}}{[k]!} .                \tag{3}
$$
The first equality follows from the norm of its Fourier row,
the second by insertion of the largest letter. Here $\ell$
counts inversions. Empty runs have weight one.

In a skew interval the character occurs once for a horizontal
strip when $\sigma=1$, or a vertical strip when $\sigma=-1$,
and vanishes otherwise. For a standard strip ordering of contents
$c_1,\ldots,c_k$ use the real unit vector
$$
 v_\sigma(c_1,\ldots,c_k)=
  \sigma^{\#\{i<j:c_i>c_j\}}
  \sqrt{\frac1{[k]!}\prod_{i<j}
             \frac{[c_j-c_i+\sigma]}{[c_j-c_i]}}.               \tag{4}
$$
To verify this, a forbidden cover in a column or row can be
listed consecutively and forces a zero by the opposite eigenvalue.
Adjacent legal swaps connect the extensions and propagate this
zero. In an admissible strip a consecutive legal pair at
distance $d=c_{i+1}-c_i$ has swapped-to-original ratio
$\sigma\sqrt{[d-\sigma]/[d+\sigma]}$, the Young eigenline
ratio by the two-by-two formula. Forced pairs already have
the required eigenvalue.

For normalization the last element $q$ of a strip $D+q$
has probability
$$
          L_q^2=\frac1{[k]}\prod_{d\in D}\frac{[q-d+\sigma]}{[q-d]}.
                                                                    \tag{5}
$$
For $\sigma=1$ telescope each content interval in the strip,
giving precisely the [last-box law](hecke-tail.md#2-conditional-law-on-the-last-strip).
Equivalently the rational function
$\prod_{c\in D+q}\sinh(t(u-c+1))/\sinh(t(u-c))$
in $X=e^{2tu}$ has limits $e^{kt},e^{-kt}$ at infinity and
zero. Its residue at $X=Q^q$ divided by $Q^q$ is $2\sinh(t)$
times the product in (5). Nonfinal boxes have canceled poles.
The sum of these ratios equals the difference of the limits.
For $\sigma=-1$ negate all contents, and at zero use continuity.
This proves (5) and normalization by induction. Similarly the
first element $p$ of $p+D$ has squared coefficient
$H_p^2=[k]^{-1}\prod_{d\in D}[p-d-\sigma]/[p-d]$
by factoring (4). We use $L_q,H_p\ge0$, with signs stated separately.

## 2. A global transform and its last-letter recurrence

Let $N=m+k$, $\lambda\vdash m$, and $P$ a tableau of shape
$\lambda$. For $I\subset[N]$ of size $k$ let $g_I$ be the
permutation increasing on the first $m$ and last $k$ positions,
with the latter having images $I$. The signed induction is
the orthogonal matrix from $(I,P)$ to $(\mu,U)$ for admissible
$\mu/\lambda$, with entries
$$
  \sqrt{\frac{\beta_\mu}{\beta_\lambda b_{\sigma,k}}}\,
     \langle U|\rho_\mu(T_{g_I})|P,v_\sigma(\mu/\lambda)\rangle .
                                                                    \tag{6}
$$
Here $\beta$ denotes the Fourier trace weight. To see every
normalization, fix a second index $R$ of $\lambda$ and use the
inverse Fourier state of $(\lambda,P,R)$ on $h\in S_m$, times
$\sqrt{b_{\sigma,k}}\tau^{\ell(s)}$ on $s\in S_k$. Send these
labels to $g_I(h\oplus s)$. This is a bijection with length
additive, hence $T_{g_I(h\oplus s)}=T_{g_I}T_{h\oplus s}$.
In the old algebra the inverse Fourier coefficients represent
the matrix unit $|P\rangle\langle R|/\sqrt{\beta_\lambda}$,
by orthogonality of the Fourier rows. The character contributes
its projector divided by $\sqrt{b_{\sigma,k}}$. Applying
$F_N(t)$ therefore gives (6) with second index $R,v_\sigma$.
Conversely the fixed right matrix-unit projector and character
cut out this whole output space by §1. In the permutation basis
they act independently on the suffix factors $h,s$ at each $I$.
Thus the input and output described exhaust the same subspace.

Read the input as the old word interleaved with stars at $I$.
In a last-letter recurrence, let $\lambda$ be the full old
endpoint and $\nu$ the emitted endpoint immediately before
the last letter. Here $k$ counts the stars through that letter.
For an old last letter $p$ the previous old endpoint is
$\kappa=\lambda-p$. For a last star the old endpoint is unchanged.
Use actual boxes in shape tests, contents in scalar formulas.

If $\lambda\subseteq\nu$, put $D=\nu/\lambda$, of size $k-1$.
The columns are star and all removable $p$ of $\lambda$ for
which $D+p$ is admissible. The rows are addable $q$ of $\nu$
for which $D+q$ is admissible. Put $\mu=\nu+q$ and
$r_\nu(q)=\beta_\mu/\beta_\nu$. For a last star $g_I$ fixes
$N$ and (6) factors through the smaller transform with local entry
$$
     \sigma^{\#\{d\in D:d>q\}}\,
       \sqrt{r_\nu(q)\,e^{\sigma(k-1)t}[k]}\ L_q .              \tag{7}
$$
For an old last letter use $v=T_{N-1}\cdots T_m$.
The representative in (6) factors as the previous one fixing
$N$, times $v$ on the right, since the old last point now
has image $N$. The length increases by $k$. Also
$T_i v=v T_{i+1}$ for $m\le i\le N-2$ by the braid relations.
Thus the transformed suffix has the required character on
$m,\ldots,N-1$. On the branch through $\nu$, it factors through
the smaller transform with entry
$$
   \sqrt{\frac{r_\nu(q)}{r_\kappa(p)}}\,K,\qquad
   K=\langle v_\sigma(D+p),q|\rho(v)|p,v_\sigma(D+q)\rangle .   \tag{8}
$$
Common earlier boxes are suppressed. These local changes are
orthogonal. Indeed split the inputs of (6) by their last letter,
then perform the smaller orthogonal transform independently on
each summand. Removing this direct sum from (6) leaves exactly
the local blocks, with the earlier output tableau fixed.

When $\lambda\not\subseteq\nu$, only the missing old box $p$
can be the last output, and it is the unique possible input.
It is incomparable with the boxes added from $\kappa$ to $\nu$.
Every swap in $v$ must move it along the word to the final
slot. All such off-diagonal entries are positive, and the
strip vector before and after this move has the same phases.
Thus the one-dimensional coefficient is $+1$. This includes
the case $k=0$.

## 3. Why the contents warp

Use $Y_1=1$, $Y_{i+1}=T_i Y_i T_i$, diagonal with eigenvalues
$Q^{c_{i+1}}$. The identity
$Y_{i+1}T_i-T_iY_i=2\sinh(t)Y_{i+1}$ yields
$$
    Y_Nv-vY_m
       =2\sinh(t)Y_N
          \sum_{i=m}^{N-1}
           (T_{N-1}^{-1}\cdots T_{i+1}^{-1})
           (T_{i-1}\cdots T_m) .
$$
In each summand the two parenthesized factors commute because
$T_i$ was omitted. The low indices thus act on the bra of (8)
by $\tau$ per generator and the high indices on the ket by
$\tau^{-1}$ per inverse. Their scalar sum is
$\sum_{j=0}^{k-1}\tau^{2j-(k-1)}=\sigma^{k-1}[k]$.
Consequently
$$
       (Q^q-Q^p)K=
           2\sinh(t)Q^q\sigma^{k-1}[k]\,
             \langle v_\sigma(D+p),q|p,v_\sigma(D+q)\rangle .
$$
The remaining overlap factors into $H_p L_q$ times the signs
from the two ends of (4). After removing the row and column phases
$$
   s_q=\sigma^{\#\{d\in D:d>q\}},\qquad
   s_* = 1,\qquad
   s_p=\sigma^{k-1+\#\{d\in D:d<p\}},
$$
the star entries (7) are positive. Dividing an old entry by
the star entry in the same row gives
$$
     \frac{e^{t(q-p)}}{[q-p]}\,
           \frac{\sqrt{[k]}\,H_p}
                {e^{\sigma(k-1)t/2}\sqrt{r_\kappa(p)}}
       =\frac{1}{x_q-x_p}\,
           \frac{e^{-2tp}\sqrt{[k]}\,H_p}
                {e^{\sigma(k-1)t/2}\sqrt{r_\kappa(p)}} .        \tag{9}
$$
Here $x_q-x_p=e^{-t(q+p)}[q-p]$. The surviving lists strictly
interlace by the [ordinary strip filters](../induction/batched-induction.md#proof-of-the-local-rule),
which depend only on the shapes. Thus $q\ne p$ and (2) preserves
the order. At zero use the continuous limit.

For clarity, orthogonality uniquely determines the remaining
normalizations in (9). Write $\alpha_q$ for the positive star
entry without phase. The rational function
$\sum_q\alpha_q^2/(X-x_q)$ vanishes at every $x_p$ by star
orthogonality. Its leading term at infinity is $1/X$.
It must equal $\prod_p(X-x_p)/\prod_q(X-x_q)$.
Taking residues and using the norm of each old column gives
$$
  \alpha_q^2=\frac{\prod_p|x_q-x_p|}{\prod_{q'\ne q}|x_q-x_{q'}|},
 \qquad
  \delta_p^2=\frac{\prod_q|x_q-x_p|}{\prod_{p'\ne p}|x_p-x_{p'}|},
 \qquad
  A_{q,*}=s_q\alpha_q,\qquad
  A_{q,p}=s_qs_p\frac{\alpha_q\delta_p}{x_q-x_p}.
                                                                    \tag{10}
$$
Indeed $1/\delta_p^2$ is minus the derivative of that rational
function at $x_p$. This proves the claimed replacement (2).
No small denominator in (9) needs to be formed in the circuit.

## 4. Saving and recovering both child indices

For a signed alphabet with multiplicities $r_i$, let $H_r$
be the interval parabolic of those sizes. The representative
$g_y$ sends successive occurrences of letter $i$ in a word
$y$ to successive values of its interval. Put
$b_r=\prod_i b_{\sigma_i,r_i}$. In the permutation basis use
$$
     L_r|y\rangle=\sqrt{b_r}
           \sum_{h\in H_r}\chi(T_h)|h g_y\rangle .
$$
These are orthonormal at fixed histogram. Keep histograms as
separate summands. By length additivity and the same matrix-unit
argument as in (6), the word transform $U$ induced by $F_m(t)L_r$
has entries
$$
    \langle C,R|U|y\rangle=
        \sqrt{\beta_\theta/b_r}\,
            \langle v_C|\rho_\theta(T_{g_y})|R\rangle ,
$$
where $C$ is a chain of signed strips ending at $\theta$ and
$v_C$ is the product of the vectors (4). The chain determines
the histogram. These amplitudes are implemented by successive
applications of (6), processing the symbols in order. In the
inverse representative $g_y^{-1}$ the new interval maps to the
positions of the new letter, and the old letters retain their
relative order. The lengths add, the norms telescope, and
$\rho(T_{g_y^{-1}})=\rho(T_{g_y})^T$.

Two facts ensure that the [ordinary recursion](../growth/hook-recursion.md#2-save-the-child-indices-on-the-fourier-side)
still works.

1. Right generators on a word are local. For different neighboring
   letters the action is the swap plus $2\sinh(t)$ times the
   original word in the descending case. For equal letters it
   is multiplication by the character scalar $\tau$ of that
   letter. In fact exchanging adjacent equal occurrences in
   $g_y$ on the right is an adjacent exchange in the corresponding
   interval on the left, both length increasing before application
   of the character projector. For distinct letters the swapped
   representative is still increasing within every interval.
   Thus restricting to adjacent generators in two position blocks
   gives exactly the two local word actions, even when the local
   histograms vary coherently.
2. For two consecutive disjoint alphabets, fixing the string $f$
   of block names factors the lift as the two subword lifts followed
   by stable interleaving. In fact $g_y=(g_{y_0}\oplus g_{y_1})t_f$
   where $t_f$ is increasing to each block, and both the weight and
   character are products. In the analogous split of arbitrary
   permutations $(g_0\oplus g_1)t_f$, left Hecke generators within
   a value block act exactly on $g_0$ or $g_1$. The shuffle preserves
   the relative positions of values from each block.

Use the canonical seed chain $C_\lambda$ filling the first $a$
rows and then the remaining $b$ columns. Its vector $z_\lambda$
is the corresponding standard tableau times
$(-1)^{\sum_i\binom{h_i}2}$ for lower column lengths $h_i$,
by (4). Empty runs are retained. For an inverse input
$(\lambda,P,R)$ keep $R$ and implement the following steps.

* Apply $U^T$ to $(C_\lambda,P)$ and $U$ to the two position
  blocks of public sizes $\lfloor m/2\rfloor,\lceil m/2\rceil$.
  Save the child endpoints and standard indices $(\mu,i),(\nu,j)$.
  Replace those standard indices by $z_\mu,z_\nu$ including phases.
  Invert both block transforms and apply $U$ on the whole word.
  On each saved branch this implements the matrix unit
  $|z_\mu,z_\nu\rangle\langle i,j|$ in the two-block algebra
  tensored with identity on all copies, by fact 1. Such units
  belong to the algebra by Fourier orthogonality. The original
  word embedding intertwines the action, so the chain is again
  $C_\lambda$ and can be erased. The standard index now carries
  the matrix unit applied to $P$.
* Compress that index by the adjoint of (4) for the concatenated
  child seed runs. It lies in the required character space by the
  replacement just made. Apply $U^T$ to this chain and $R$, consuming
  the parent shape as the last endpoint. Split the word into
  $f,y_0,y_1$ and apply the child word transforms to $y_0,y_1$.
  By fact 2 this computes the split of the seeded inverse Fourier
  state followed by $F_{\lfloor m/2\rfloor}(t)\otimes
  F_{\lceil m/2\rceil}(t)$ on the two local permutations, with
  first indices compressed. That split intertwines the left
  two-block algebra. Therefore the inserted unit leaves precisely
  the child first indices $z_\mu,z_\nu$, whose compressed labels
  are $C_\mu,C_\nu$ with coefficient $+1$. This conclusion is on
  the state after interference among words.
* Erase the two chains from the saved endpoints, insert $i,j$ as
  the child first indices and retain the new second indices.
  Summing over $i,j$ now restores the identity in each child type.
  Call each inverse Fourier circuit once. Merge by $f$, erasing
  the split by the inverse stable partition.

As in the ordinary recursion every chain after $u$ positive and
$v$ negative strips has $\theta_{u+1}\le v$ by horizontal
interlacing and vertical growth by at most one box per row.
Thus the recursive inputs are promised, and at most $2D$ distinct
positive row lengths occur even in the concatenated word transform.
No choice of basis for the multiplicities of the restriction is used.

## 5. Finite precision and coherent cost

Use the [ordinary storage and cleanup](../growth/hook-recursion.md#4-compression-gates-and-verification)
with these changes to the local arithmetic.

* In (10) form logarithms from
  $\log|x_i-x_j|=-t(i+j)+\log|[i-j]|$.
  For signed skew preparation use (5) and its sign in (4).
  Each run in the strip is a consecutive content interval
  (transpose for a negative strip). Telescope each product of
  consecutive bracket ratios before computing the logarithm.
  At most $O(D+1)$ intervals remain since in the horizontal
  case only the first row of each equal-length run can grow.
  Allowed endpoints, phase exponents and cancellations are
  determined by integer comparisons and clipped interval counts.
* No exponentially large or small number need be stored. For
  $l\ge1$, $s=|t|$,
  $$
        \log [l]=(l-1)s+
                \log(1-e^{-2ls})-\log(1-e^{-2s}).
  $$
  At $s\ge1$ each local log magnitude in (10) or square root
  of (5) is a half-integer multiple of $s$ plus
  $O((D+1)e^{-2s})$. The multiple is nonpositive since the
  same fixed data give normalized entries for every $s$ on
  that ray. Hence replacing $s>T\ge1$ by $T$ changes each
  entry by $O((D+1)e^{-T/2})$ for $T$ sufficiently large
  compared with $\log(D+1)$. Take $T=C\log(2nD/\epsilon)$
  with a sufficiently large absolute constant. For finite
  $t$, $\log[l]$ has derivative of magnitude at most $l-1$
  since $[l]=\sum_{h=0}^{l-1}e^{(l-1-2h)t}$. Every local
  entry therefore has derivative $O(n(D+1))$ by its norm
  bound and the log formulas. A clipped signed parameter
  with $O(\log(2nD/\epsilon))$ fractional bits suffices for
  an inverse-polynomial share of $\epsilon$. It can be a
  read-only control. The cost of obtaining such a parameter
  from an external real-number description is separate.
* For absolute entry error $2^{-B}$ use
  $O(B+\log(2nD/\epsilon))$ bits, increasing the constant
  for guard precision. For $0\le s\le1$ evaluate
  $\log[l]=\log l+\log(\sinh(ls)/(ls))-\log(\sinh(s)/s)$
  whenever $ls\le1$, using the even Taylor series and its
  continuous value at zero. For larger arguments use
  $\log(\sinh u/u)=u-\log(2u)+\log(1-e^{-2u})$ at $u\ge1$.
  These formulas also handle $s>1$. Logs of positive numbers
  on a fixed compact interval use the convergent series for
  $2\operatorname{arctanh}((x-1)/(x+1))$ after binary scaling.
  In exponentials discard negative arguments below a negative
  constant times the working precision by returning zero.
  Otherwise a Taylor polynomial of degree linear in that
  precision with sufficiently large constant suffices by
  the factorial tail, using additional linear guard bits
  for cancellation or first reducing the argument. The
  sums of logs have size $O((D+1)n(T+1))$. Cap approximate
  final log magnitudes at zero before exponentiating, which
  is nonexpansive on this range.

To implement a local matrix with $O(D+1)$ ports use the
[controlled Householder construction](../growth/hook-recursion.md#a-slower-independent-compilation-for-small-alphabets)
with $B=O(D+\log(2nD/\epsilon))$. Its sign choice uses the
computed pivot also in the ideal comparison, keeping the
reflector direction bounded away from zero. Each reflector
propagates error by at most a constant plus polynomially
many rounding errors, so the extra $O(D)$ bits absorb the
product. For skew preparation the single normalized vector
of square roots can likewise be prepared by a reflection.
Small rotations can be synthesized with a polynomial in the
logarithm of their inverse error. In controlled rotations
one may conjugate an exact controlled $X$ by a synthesized
half rotation and multiply by the same controlled $X$, using
the actual adjoint to cancel global phase. Include final
diagonal signs explicitly. The arithmetic is reversible and
uncomputed from unchanged controls.

In each public stream slot compute the new old endpoint,
keeping the incoming letter, by a reversible box update.
With that endpoint and the previous emitted shape fixed, map
the letter to the appropriate port, apply (10) or the
detour, and map the resulting port to the outgoing letter.
The row or column list is recoverable from the fixed controls.
Update the emitted shape reversibly from the outgoing letter.
Both endpoints erase at the end against the known old endpoint
and the output chain. In a skew preparation the chosen box
and the updated shape recover the old shape. Conditional slots
beyond a public cap use identity, and unused classical inputs
can have reversible defaults. Padding runs to the node size
and sorting, stable merges and prefix counts cost
$m\,\mathrm{poly}(D,\log(2n/\epsilon))$ at a node of size $m$.
All lists manipulated per letter have $O(D+1)$ records.
No data-dependent array read on the whole word is needed
inside a letter step.

The recursive calls have total mass $m$ and depth
$O(\log(2n))$. Allocate each local step and inverse a share
$\epsilon/\mathrm{poly}(n,D)$ with the polynomial covering
the public step count and conversion of entry error to norm.
Telescope on ideal inputs, including all work registers.
Unitarity gives the corresponding reverse bound on the exact
target image. This proves (1).

The [numerical local rules](../../../experiments/hecke_hooks.py)
are used by the [same recursive reference](../../../experiments/hook_recursion.py)
at nonzero $t$. The [tests](../../../tests/test_hecke_hooks.py)
check (6) against explicit Young products for both characters,
the full promised columns through size five, and a restriction
with two independent copies at size six. They also test gaps
whose exponential coordinates exceed floating point range.
These are finite checks of the identities and cleanup, separate
from a compiled gate implementation.
