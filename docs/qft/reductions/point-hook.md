# Which hooks can implement the parity phase?

15 December 2026. Write $H_r=(N-r,1^r)$ and
$a(r)=\min(r,N-1-r)$, the shorter arm outside the corner.
The [direct factorization](phase-branches.md) uses $a(r)=N/2-1$.
Here are an upper bound for shorter arms and a restriction on
using them to reach the same phase.

* The [single-induction circuit](../induction/time-cuts.md) gives a candidate
  $\widetilde O(N(1+a(r)))$ one-sided coupling of **every** $[\lambda]$
  with $[H_r]$. It also gives clean lookup of an entire hidden
  image $g(j)$, and hence $D_{I,J}$ for arbitrary $I$ and
  polylogarithmic $|J|$, at quasilinear cost.
* In the model of §3 the sum of arm bounds **after removing
  the largest** must be at least
  $\lfloor N/2\rfloor-1-\tfrac12\sqrt{N/(1-\epsilon^2)}$
  for clean error $\epsilon<1$ on $D$. Section 4 gives the exact
  two-hook selection rule. Section 5 narrows the large-size
  tradeoff to $(1+o(1))N/a$ transitions when the common cap
  obeys $1\ll a\ll N$, and gives exact optima at the two endpoints.

The upper bound uses the analytical time-cut proposal. The support
bounds are independent of its gate analysis. A quasilinear large-hook
circuit remains open.

## 1. One hidden image in full

Use the [real Young convention](mask-phase.md), and let
$t_i=(i,\ldots,N)$ send $N$ to $i$ with the other images in order.
For $\kappa\vdash N-1$ the last induction is
$$
 U_\kappa|i,p\rangle=
    \sum_{\lambda\searrow\kappa}
       \sqrt{\frac{d_\lambda}{N d_\kappa}}\,
       \rho_\lambda(t_i)|p+(\lambda/\kappa)\rangle .
$$
Use its inverse with control $\kappa$ given by the prefix of the
**right** tableau. The inverse consumes the full shape and the
**left** tableau. The last right cell can be removed first since
the two shapes determine it. On a hidden column this gives
$$
     |\widehat g\rangle\ \longmapsto\
         |g(N)\rangle\ |\widehat{t_{g(N)}^{-1}g}\rangle_{N-1}.
                                                               \tag{1}
$$
The residual permutation fixes $N$. This follows by factoring
$\rho_\lambda(g)=\rho_\lambda(t_{g(N)})\rho_\lambda(t_{g(N)}^{-1}g)$
and restricting the second factor. The two Fourier normalization
factors differ by exactly the square root in $U_\kappa$.

For coherent $j$ first replace $g$ by $g t_j$, using
$\rho_\lambda(t_j)^T$ on the right index, a controlled sweep of
at most $N-1$ adjacent actions. After (1) the residual permutation
deletes slot $j$ and rank-compresses the remaining images. Copy
the extracted value by XOR, or apply $(-1)^{[g(j)\in I]}$ by a
scan of the mask, then undo both steps. This restores the
Fourier register including all relative phases. Superpositions
of $j$, masks and Fourier inputs are allowed. Transposing the
two tableaux gives inverse lookup.

Repeat for each element of the smaller of $J,J^c$, correcting
by $(-1)^{|I|}$ in the complement case. Exchanging sides gives
cost $\widetilde O(N(1+s))$ for any public bound $s$ on
$\min(|I|,N-|I|,|J|,N-|J|)$. Reversible sorting prepares the
selected list. Inactive slots use valid queries with their phase
disabled. On $s=\Theta(N)$ this schedule is quadratic.

## 2. A one-sided hook coupling

In the point representation $P(g)|i\rangle=|g(i)\rangle$ first
apply the following isometry to a tableau vector $v$ of shape
$\lambda$ and a point $i$.
$$
             v\otimes |i\rangle
          \longmapsto |i\rangle\otimes\rho_\lambda(t_i)^\dagger v .
$$
Read the resulting prefix $\kappa$ at size $N-1$. For fixed
$\lambda$ the last cell is determined by $\kappa$. This is
the coset model of the induced restriction, since under $g$
the new point is $g(i)$ and the second register changes by
$\rho_\kappa(t_{g(i)}^{-1}g t_i)$. Applying $U_\kappa$ now
gives an ordinary Young carrier, with $\kappa$ an untouched copy
index. Both steps have candidate cost $\widetilde O(N)$.
There is no normalization loss on arbitrary multiplicities.

Let $a=a(r)$. After a possible sign twist, $[H_r]$ is the
$a$th exterior power of the zero-sum point space. Use the
[adjacent mode conversion](phase-branches.md#2-coupling-an-exterior-register-with-just-one-hook-oracle)
with the constant mode empty. In the resulting point basis
replace every increasing $a$-subset with its normalized
antisymmetric tensor of $a$ point registers. A uniform permutation
of its distinct entries and the permutation sign suffice. The
ranks of the final tuple recover the permutation and sorting
recovers the subset, so both original fields clear. The cost
is $\widetilde O(N+a)$ by reversible sorting and
[permutation conversion](../../../NEW_METHODS.md#146-an-actual-peripheral-improvement-near-linear-permutation-encoding).
No projection onto the alternating representation is used.

Couple the $a$ registers in turn, leaving all previous copy
data untouched. The tensor power intertwines on the entire
antisymmetric subspace. For a sign twist transpose the original
hook and the last output carrier with the signed tableau convention.
For $a=0$ just retain or transpose the carrier. Each induction or
sweep can use a sufficiently small constant times $\epsilon/(a+1)$
error. The conversions have coherent inverses on the ideal image.
A gate hybrid handles leakage without multiplying the errors
by the number of tableaux.

## 3. Why a single large hook cannot finish the phase

Keep a distinguished physical shape register. Permit arbitrary
ancillas, arbitrary shape-preserving gates and free transposition
of shapes. For a charged gate of public cap $a_i$ require only
that its $\lambda\to\mu$ block vanish unless
$$
                  [\mu]\subseteq [\lambda]\otimes[H_r]
                  \quad\text{for some } a(r)\le a_i .
$$
This restricts support alone. It includes adjoints by self-duality
and includes the identity. A hook coupling counts this way if its
input and output shapes are those of the distinguished register.
A basis change to another physical representation need not obey it.

Reorder caps $a_1\ge\cdots\ge a_t$ **for the support proof only**.
Starting from the trivial shape, any reachable final shape lies
in a tensor product of one hook per charged gate, up to sign.
A nonzero matrix block needs at least one path of nonzero blocks,
and semisimplicity gives this tensor containment on the path.
Sign twists can be collected at the end. The order of the factors
is immaterial for containment, even when no reordering of the
actual operations is valid.

Put $b_d(\lambda)=\sum_{i>d}(\lambda_i-d)_+$, the number of
boxes outside the first $d$ rows and first $d$ columns.
It is invariant under transposition. One point tensor removes
and adds one cell by the induced restriction identity, increasing
$b_d$ by at most one. A hook of cap $a_i$ is contained, up to
sign, in at most $a_i$ point powers by §2. The first hook alone
has $b_1=0$, regardless of its size. Thus every reachable shape
satisfies
$$
                    b_1(\lambda)\le\sum_{i=2}^t a_i .          \tag{2}
$$
For $D|\mathrm{triv}\rangle$ the shapes are $(N-j,j)$,
$0\le j\le k=\lfloor N/2\rfloor$, with $b_1=(j-1)_+$.
The [transposition moment calculation](mask-phase.md#6-unrestricted-point-tests-and-the-cost-of-composing-them)
gives $\mathbb E[(k-j)^2]\le N/4$. At least $1-\epsilon^2$
of the ideal squared mass must lie on reachable labels. Applying
this inequality to (2) yields
$$
       \boxed{\displaystyle\sum_{i=2}^t a_i\ \ge\
                    k-1-\frac12\sqrt{N/(1-\epsilon^2)} .}     \tag{3}
$$
With two transitions **both** must be nearly balanced at fixed
small error. For an approximation to the specified support model
include its total implementation error in $\epsilon$ by the triangle
inequality. Tiny per-entry leakage with no global bound is insufficient.

More generally after the first $l\ge1$ hooks the shape lies
in the $(2^{l-1},2^{l-1})$ fat hook. Each factor occurs in a
binary signed word space. In the tensor product, a site is an
$l$-bit symbol, with odd Hamming weight negative. For distinct
symbols $u,v$ conjugate by the parity counting inversions of
this unordered pair when $u\cdot v$ is odd. This cancels exactly
their adjacent exchange signs, leaving the equal-symbol signs.
Now use [signed Pieri](../growth/hook-recursion.md#1-the-signed-word-transform).
Hence $b_{2^{l-1}}(\lambda)\le\sum_{i>l}a_i$ for every reachable
shape. For example reaching the square of side $p$ requires the
tail sum to be at least $(p-2^{l-1})_+^2$ for each $l\le t$.
These bounds leave open the gate cost inside a large coupling
or an unrestricted Fourier circuit.

## 4. Exact two-hook support on the phase channels

For $2\le j\le\lfloor N/2\rfloor$ the multiplicity of $(N-j,j)$
in $[H_r]\otimes[H_s]$ is
$$
       [x^r y^s]\, (1+x)(1+y)
                         \sum_{u=j-1}^{N-j-1}(xy)^u.           \tag{4}
$$
In particular $|r-s|\le1$ is necessary. At $N=2k\ge4$,
$j=k$ forces **both** legs in $\{k-1,k\}$. The hook $H_{k-1}$
paired with itself reaches every two-row channel. This is a
support statement and supplies no implementation of its copies.

To prove (4), let $L_h(z)=1+z+\cdots+z^h$. On
$S_j\times S_{N-j}$ the zero-sum space splits into the two
smaller zero-sum spaces and one trivial line. By exterior
expansion and orthogonality, the generating polynomial for
the dimension of the common restriction intertwiners is
$(1+x)(1+y)L_{j-1}(xy)L_{N-j-1}(xy)$ when $0<j<N$.
By reciprocity this counts all two-row channels through $j$
once each, by the subset permutation module and Pieri.
Subtract the preceding cut. The difference of the two products
of geometric sums is exactly the sum in (4). At $j=0$ the
answer is $\mathbf1_{r=s}$. At $j=1$ use the same subtraction
with preceding polynomial $L_{N-1}(xy)$.

### The extreme channel has polynomial weight

The top channel is actually necessary even for quite modest
accuracy. For $k=\lfloor N/2\rfloor$ its squared mass in
$D|\mathrm{triv}\rangle$ is
$$
 p_k=\frac{4^k}{\binom Nk}
     \begin{cases}
        1/(k+1)& N=2k,\\
        2/(k+2)& N=2k+1 .
     \end{cases}                                               \tag{5}
$$
Thus $p_k\sim\sqrt{\pi/k}$. If $\epsilon<\sqrt{p_k}$ then
$\sum_{i\ge2} a_i\ge k-1$ exactly. In particular at even size
**two allowed transitions must both have the largest possible
cap**, including for inverse-polynomial errors $o(N^{-1/4})$.

Indeed work on the uniform $k$-subset $X=gE$, with
$f(X)=(-1)^{|E\cap X|}$. Match each $a\in E$ injectively to
$b(a)\in E^c$. The vector
$$
      w_b(X)=\prod_{a\in E}(\mathbf1_{a\in X}-\mathbf1_{b(a)\in X})
$$
lies in the top channel. Its overlap with any containment test
$\mathbf1_{Y\subseteq X}$ for $|Y|<k$ vanishes by swapping
an untouched pair. Equivalently this vector is alternating on
$k$ disjoint pairs, a character absent from all lower subset
modules since every lower subset misses some pair. By Pieri
only the top channel remains.

Average over matchings. For $h=|X\cap E|$ the result is
$w(X)=(-1)^{k-h}/\binom{N-k}{k-h}$, since the mates of the
unselected points of $E$ must be exactly $X\setminus E$.
In the subset module the top channel occurs once and has just
one $S_E\times S_{E^c}$-invariant direction by reciprocity.
Hence the projection of $f$ is along $w$. The absolute overlap
is $2^k/\binom Nk$ and the squared norm of $w$ is
$\sum_{h=0}^k\binom kh/\binom{N-k}{k-h}$ divided by $\binom Nk$.
The sum is $k+1$ or $(k+2)/2$, proving (5).

## 5. A sharp asymptotic transition count

The preceding bound can be strengthened for many small hooks.
For $N\ge4$ and $t\ge2$, any reachable two-row channel obeys
$$
                    2j\le \sum_{i=1}^t (a_i+1).               \tag{6}
$$
To see this, pull out the overall sign so all hook legs
$r_i\le a_i$ are short. Embed each factor in the signed
$r_i$-subset space. As in §3 the tensor product splits by
histograms of the membership bit strings. Some histogram must
contain the desired shape or its transpose. In that histogram
the total number of ones is $A=\sum r_i$. The zero string
has multiplicity $m_0$. First add its horizontal strip, a row
of length $m_0$.

If seeking $(N-j,j)$ itself, each of the $t$ weight-one
symbols has a vertical strip of length $m_i$. It contributes
at most $\min(1,m_i)$ to the second row. A symbol of weight
$w\ge2$ with multiplicity $m$ contributes at most $m$. Double
the resulting bound for $j$ and use
$2\min(1,m_i)\le m_i+1$ and $2m\le wm$. This gives (6).
If seeking the transpose, its width is at most two and
$m_0\le2$, so $2j\le N\le A+2$. This proves (6) also
when the free sign twist is used.

### Exact reachability from the trivial shape

Discard zero caps, which allow only identity and transposition.
For $N\ge4$ and sorted positive caps $a_1,\ldots,a_t$, the
reachable two-row shapes are **exactly** $(N-j,j)$ with
$$
 0\le j\le J_*=\min\left\{k,\ 1+\sum_{i=2}^t a_i,\
                        \left\lfloor\frac{\sum_i a_i+t}{2}\right\rfloor
                   \right\}.
$$
Necessity is (2) and (6), with $t=0,1$ immediate. To see
sufficiency, build a membership histogram. If $j\le t$, use
$j$ distinct weight-one symbols once each, with $N-j$ zero
symbols. Otherwise use every weight-one symbol once and set
$e=j-t$. Use $e$ more symbols of weight two, allowing repeats.
They are the edges of a loopless multigraph on the $t$ coordinates
with vertex capacities $b_i=a_i-1$.

The graph exists since $\sum b_i\ge2e$ and
$\sum_{i>1} b_i\ge e$. Truncating every capacity at $e$
leaves sum at least $2e$, whether zero, one or at least two
capacities exceeded $e$. Lower the resulting capacities arbitrarily
to integer degrees summing to $2e$. List the $2e$ stubs grouped
by vertex and pair each of the first $e$ with the stub $e$
places later. A vertex has at most $e$ consecutive stubs, so
every edge has distinct endpoints.

In either construction the bit-column sizes $r_i$ are within
the caps. In the product of the corresponding point exterior
powers the histogram has only trivial stabilizer signs. Each
odd symbol present occurs once. By Pieri, add all $N-j$ zeros
as the first row, then each remaining symbol as a horizontal
strip in row two. This realizes $(N-j,j)$. Each nonempty
exterior power splits into hooks of legs $r_i$ and $r_i-1$,
and degree zero is trivial. Thus some choice of allowed hooks
and some path through their tensor product reaches the target.
Tensor the factors in the required schedule order. Every edge
can actually be traversed in the model by swapping two basis
states and fixing all others, since reverse edges are legal.

### Upper and lower bounds on the whole phase

For a common cap $1\le a\le k-1$ let $T_a$ be the least number
of charged transitions at even $N=2k$ to clean error
$\epsilon<\sqrt{p_k}$. Equations (2), (5) and (6) imply
$$
 \boxed{\displaystyle
  \max\left\{1+\left\lceil\frac{k-1}{a}\right\rceil,
                  \left\lceil\frac{2k}{a+1}\right\rceil\right\}
   \ \le\ T_a\ \le\
  \min\left\{k,\ 2\left\lceil\frac{k-1}{a}\right\rceil\right\}.}  \tag{7}
$$
Zero or one transition cannot reach $j=k\ge2$. For the upper
bound, each $D_{E,\{j\}}$ is a single allowed cap-one operation
since its function is a linear combination of point coefficients
and a constant. Their product gives the first option. For the
other option implement the signed action on the half-filled
exterior register from [§§1–2 of the phase construction](phase-branches.md).
Split off the constant mode, then identify the two transpose
hook branches by signed tableau transposition. The only
difference in the resulting actions is a controlled sign
character. Its Fourier-side operation transposes shapes for free.

The remaining action is on $\bigwedge^{k-1}$ of the zero-sum
space. Split this power into tensor factors of degrees $d_i\le a$
with $\sum d_i=k-1$ using the normalized antisymmetric embedding
(group the ordered slots in §2 into packets and invert their
individual antisymmetrizations). This embedding intertwines
the full action and changes only the ancillary data. On each
packet, allow the entire hidden controlled action of $[H_{d_i}]$
as one charged transition. It has the required support because
each matrix coefficient multiplies the original Fourier column
by a coefficient of that hook, as in the derivation of (4) in
the phase construction. After all packets the state is again in
the embedded image, so reverse the splitting. This uses
$\lceil(k-1)/a\rceil$ charged transitions per action. Apply the
subset sign and reverse the action for the second half of the
count. This is an upper bound in the **support model** only.
An entire controlled action can itself require several couplings.

Thus $T_1=k$, $T_{k-1}=2$, and $T_a=(1+o(1))N/a$ when
$a\to\infty$ and $a/N\to0$. For fixed $\epsilon<1$ the
same asymptotic follows by replacing $k$ on the lower-bound
side with $k-O_\epsilon(\sqrt N)$ using the second moment.

### Full Fourier weights and finite error

One can calculate all the weights underlying this obstruction.
For $0\le j\le k$ define
$$
 u_j=(-2)^j[z^{k-j}]\, (1-z)^{k-j}(1+z)^{N-k-j},\qquad
 p_j=\frac{\big(\binom Nj-\binom N{j-1}\big) u_j^2}
             {\binom Nk^2},                                  \tag{8}
$$
with $\binom N{-1}=0$. Indeed the matrix
$M_{X,Y}=(-1)^{|X\cap Y|}$ on $k$-subsets commutes with the
permutation action and hence is scalar on each two-row type.
For the $j$th type use a product of $j$ disjoint indicator
differences as above. It is in the span of the $j$-subset
containment tests by expansion, and the pair signs exclude all
lower types. At an $X$ containing the first but not the second
point of every pair the vector is one. Summing over $Y$ gives
one factor $-2$ per pair and the displayed coefficient on the
remaining sites. This proves the eigenvalue $u_j$. Each
isotypic projector has constant diagonal equal to its dimension
divided by $\binom Nk$, by transitivity. Apply it to a normalized
column of $M$ to obtain (8). In particular at even size only
$j\equiv k\bmod2$ occurs. With $P_*=\sum_{j=0}^{J_*}p_j$,
the smallest possible **vector error on the trivial input alone**
is $\sqrt{2-2\sqrt{P_*}}$. The overlap bound is Cauchy–Schwarz.
To attain it, prepare a work label $j$ in the relative amplitudes
of the normalized projection. Route each branch along a chosen
allowed path, controlled by $j$. At its end an unrestricted
within-shape operation prepares the correct normalized component.
The final shape clears $j$. If $P_*=0$, any reachable vector
is orthogonal. The single-input construction gives a lower bound
on the full circuit error. It need not act correctly on other inputs.

The [dense checks](../../../tests/test_point_hook.py) use the
[time-cut swap reference](../../../experiments/induction_swaps.py) to
recover both the image and the residual permutation in (1).
They test the one-sided coupling against every adjacent generator
through size seven, lift several exterior degrees, check (4)
by summing characters over permutations, and check (5) by
projecting away the lower subset incidence space. They also
check both directions of reachability with products of up to
four hook characters through $N=9$ and compare (8) with the full
signed intersection matrix through $N=10$. The
[reference](../../../experiments/point_hook.py) enumerates small spaces only.
