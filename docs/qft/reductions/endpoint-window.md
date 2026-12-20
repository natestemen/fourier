# How much of the direct QR factor can be compiled?

Use the [lexicographic QR factor](endpoint-fusion.md#a-continuous-qr-flow-using-only-the-weighted-transpositions)
$Q(t)=\mathcal Q(e^{tA})$ with positive diagonal in the triangular
factor. Its endpoint is $W=F_n^T C_n$. For $n\ge2$ we obtain
three estimates for the **same** normalization of time.

* For $|t|\le 1/(96 n^2)$ the QR factor on all permutations has
  a proposed $n\,\operatorname{polylog}((n+2)/\epsilon)$ gate and
  workspace implementation, using [shared partition simulation](shared-partition.md).
* The Taylor series of its skew generator at zero has radius
  between $1/(96 n^2)$ and $O(\log(n)/n^2)$.
* At operator distance $\delta<1/2$ from the endpoint, positive
  time must be at least $\tfrac12\log(1/(2\delta))$ for $n\ge3$.
  The standard representation already detects the gap. Even
  allowing different times on every prefix, each side must pay
  separately for every interior prefix. The left constraint
  survives **any** choice of recording gauge.

These are a short circuit and an obstruction to continuing that
same series directly. They leave open other ways to evaluate the
factor at infinity. In particular a count of analytic intervals
is not a gate lower bound.

## 1. Local terms without access to the evolving unitary

For $|a|\le1/(96n^2)$ solve on $0\le s\le1$
$$
 K(0)=aA,\quad K'=[K,\mathcal J(K)],\quad
 \frac{d}{ds}Q(as)=Q(as)\mathcal J(K(s)).
$$
On symmetric matrices $\mathcal J$ retains the strict lower
triangle, negates the strict upper triangle and deletes the diagonal.
Use this entrywise sign rule on arbitrary matrices when expanding
sums. Write $K(s)=\sum_{k\ge1}s^{k-1}K_k$. Then
$$
 K_1=aA,\qquad
 K_k=\frac1{k-1}\sum_{p+q=k}[K_p,\mathcal J(K_q)] .              \tag{1}
$$

On a one-based word $w$ the two regular sums in $aA$ combine into
a **single swap of positions** $i<j$ with weight
$$
                 a(2n+2-j-\max(w_i,w_j)).                        \tag{2}
$$
Indeed the left transposition exchanges the two values there.
Work with terms given by a permutation of a set of sites times
a coefficient function of their **incoming** records of modulus
at most one, and a separate nonnegative weight. Products compose
these permutations and evaluate each function on the appropriate
intermediate records. The $\mathcal J$ operation just multiplies
by the comparison sign between outgoing and incoming lists in
position order. Outside records agree, so this requires neither
a global comparison nor any increase in weight. It applies even
to a product whose net permutation is the identity.

Disjoint terms commute. A surviving bracket therefore has a
nonempty intersection and a union of at most $k+1$ positions.
Expand it as two products. Each coefficient is computable from
a binary tree of $k$ leaves by traversing each product right to
left, including the signs on the indicated subtrees. Keep the
declared support equal to the union even if an entry cancels.
This also defines the terms on invalid repeated records by using
the local comparison rule there. The leaf swaps are symmetric
and their weights are swap invariant. On the enlarged record
space the same recursion has symmetric $K_k$ and skew
$\mathcal J(K_k)$ because transpose reverses the comparison sign.

## 2. Bounding and selecting the trees

Let $\gamma=|a|n^2$. For every fixed set of size $r$ use the
same sum of weights $b_{k,r}$, initialized by $b_{1,2}=2\gamma/n$
and zero otherwise. The leaf's remaining multiplier in (2)
has modulus at most one. For $k>1$ the recursion is
$$
 b_{k,r}=\frac{2}{k-1}\sum_{p+q=k}
     \sum_{\substack{i,j\le r\\ i+j>r}}
     \binom ri\binom i{i+j-r}\ b_{p,i}b_{q,j}.                   \tag{3}
$$
Choose the first set, then its intersection with the second.
Everything in the union outside the first must belong to the
second. The factor two covers both product orders. This upper
envelope uses no data-dependent probabilities.

Set $c_k=n^{-1}\sum_r\binom nr b_{k,r}$ and $d_k=(k+1)c_k$.
We have $c_1\le\gamma$. Two independent uniform sets of sizes
$i,j$ intersect with probability at most $ij/n$. Using
$i\le p+1$, $j\le q+1$ gives, for $k>1$,
$$
 c_k\le \frac{2}{k-1}\sum_{p+q=k}d_p d_q,\qquad
 d_k\le6\sum_{p+q=k}d_p d_q
       \le 2\gamma(48\gamma)^{k-1}.                             \tag{4}
$$
The last step uses the binary tree count
$\mathrm{Cat}_{k-1}\le4^{k-1}$. Thus the operator series for
both $K$ and its skew part converge absolutely past $s=1$.
The polynomial differential equation and uniqueness identify
the sum with the QR solution. Truncation through $l$ costs at
most $4n\gamma\,2^{-l}$ in integrated generator norm and hence
in clean operator error by variation of constants.

For a fixed $r$, the sum of weights through the truncation obeys
$$
  \binom{n-1}{r-1}\sum_{k\le l}b_{k,r}
       \le\sum_{k\le l}d_k\le4\gamma .
$$
Group terms on each declared set before simulation. Symmetry
of the grouped $K_k$ on that set follows inductively since
both orders of each bracket occur on the same union. Its
skew part is therefore a valid local generator. For the
right-acting equation use the time-reversed generator
$\mathcal J(K(1-s))$ in the usual left-acting circuit.

At $l=O(\log((n+2)/\epsilon))$, the selector at a specified set
first chooses $k$ with weights $b_{k,r}$, then descends (3).
Choose the two subsets by subset ranks, and the order by a
single bit. All local names and records fit in polynomially
many logarithmic bits. A selected tree has $2k-1$ nodes.
Prepare and reverse its choices, using the product permutation
on the records and a scalar rotation for the signed multiplier
including time. Uncompute arithmetic before changing the data,
or retrieve the input records by the inverse selected permutation.
Unused weight contributes a zero block. The tables can use
$\gamma=1/96$ throughout and put the smaller signed time
in the leaves. Exact rational entries have polynomial bit length
since every denominator divides
$(96n)^k(l!)^{k-1}$ up to the already integral factors in (3).
The truncated time dependence is polynomial with derivatives
bounded by the same weight sums times $l$. Standard reversible
integer arithmetic, angle evaluation with squared tolerance
near endpoints and gate synthesis to inverse-polynomial shares
of the local error take polynomial cost in the logarithms.
The hypotheses of [shared partition simulation](shared-partition.md)
now apply at arity $l+1$ and constant budget. In particular the
circuit makes no recursive call for $Q$ or $K$ at an earlier time.

## 3. A complex singularity visible in one column

Let $e$ denote the identity permutation basis vector, the first
word. Put $D=n!$, $M=2\binom{n+1}3=\|A\|$ and
$$
     Z(z)=\langle e,e^{2zA}e\rangle .
$$
The trivial representation contributes $e^{2tM}/D$ at real
positive $t$. Conjugating $A$ by permutation parity negates it
and fixes $e$, so $Z$ is even. At the origin
$$
     [z^2]\log Z(z)=2\|Ae\|^2
           =8\sum_{j=2}^n(j-1)(n+1-j)^2=O(n^4).
$$

Set $t=\log(D)/M$. Then $\log Z(t)\ge\log D=Mt$.
Suppose $Z$ has no zeros in $|z|<R=16t$. Its analytic logarithm
$f$ vanishing at zero satisfies $\Re f(z)\le2MR$ there, since
$\|e^{2zA}\|\le e^{2M|z|}$. Every Taylor coefficient of positive
degree $j$ has modulus at most $4MR/R^j$. Indeed on a circle of
radius $s<R$ use the $j$th Fourier coefficient of the nonnegative
function $2MR-\Re f$, whose mean is $2MR$, and let $s$ tend to $R$.
Evenness and the explicit second coefficient now give
$$
 f(t)\le O(n^4t^2)+4MR\frac{(t/R)^4}{1-(t/R)^2}<Mt
$$
for all sufficiently large $n$, since the first term is
$O(\log^2 n)$ and $Mt=\log(n!)$. This contradiction gives a
zero within $O(\log n/n^2)$.

The first QR column at real time is
$Q(t)e=e^{tA}e/\sqrt{Z(t)}$. Its squared overlap with the
uniform unit vector is $e^{2tM}/(D Z(t))$. As a holomorphic
identity use the square of the linear functional, without
complex conjugation of $t$. It has a pole at every zero of $Z$.
An analytic skew generator throughout a larger disk would give
an analytic solution of the linear equation for $Q$ there,
which is impossible. Together with (4) this proves the two
radius estimates.

## 4. Why the small window does not suffice

In shape $(n-1,1)$ put $n$ alone in the second row of each
tableau. The resulting eigenvalue of $A$ is $M-2n$, since only
the last prefix differs on either side. Its initial squared
weight is $(n-1)/D$ by the Fourier coefficient of $e$. Therefore
for the uniform unit vector $u=W e$,
$$
         |\langle u,Q(t)e\rangle|^2
          \le\frac{1}{1+(n-1)e^{-4nt}} .
$$
At operator distance at most $1/2$ the left side is at least
$3/4$ by projection off $u$. This gives the claimed necessary
time. In particular even the entire disk of convergence of
the first generator series falls short by a factor $\Omega(n)$.
A different construction would be needed to bridge the gap.

## 5. Separate constraints on every interior prefix

There is a much stronger test at smaller fixed error. Allow
nonnegative integrated weights $l_k,r_k$ on the left and right
transposition sums on $1,\ldots,k$. Let $B$ be their combined
weighted sum and $V=\mathcal Q(e^B)$, still in lexicographic order.
The original circuit target has $l_k=r_k=t$. Since the prefix
sums commute, this also covers any schedule of successive
positive QR steps with these integrated weights. Indeed in
$\mathcal Q(e^{B_2}\mathcal Q(e^{B_1}))$ one may discard the
right triangular correction with positive diagonal.

For $2\le i<n$ we have
$$
 \boxed{\quad
 \|V-W\|_{\rm op}\ \ge\
   \tfrac12\max\{\exp(-i l_i),\exp(-i r_i)\} .\quad}             \tag{5}
$$
Here $i$ is an integer index and the exponentials are real.
In particular for $\delta<1/2$ every such coefficient must be at
least $\log(1/(2\delta))/i$. The generator norm must obey
$$
    \|B\|=\sum_{i=2}^n\binom i2(l_i+r_i)
      \ \ge\ \binom{n-1}{2}\log(1/(2\delta)).
$$
The first-column test independently requires
$l_n+r_n\ge (2n)^{-1}\log((n-1)(1-\delta^2)/\delta^2)$,
using the hook with $n$ in row two.

**Proof.** The initial segment of $(n-i+1)!$ words is the subgroup
fixing $1,\ldots,i-1$ pointwise. Call its span $S$. QR preserves
each initial span, so $VS=e^B S$. We construct an explicit unit
vector orthogonal to $VS$ with large projection onto $WS$.

In the standard representation $(n-1,1)$ let $p_j$ denote the
tableau with $j$ in the second row. In the natural sum-zero
module its vector is
$$
      p_j=\frac{e_1+\cdots+e_{j-1}-(j-1)e_j}{\sqrt{j(j-1)}} .
$$
The adjacent generators give exactly the real Young convention
by taking inner products. Project $\sum_{a<i}e_a$ to sum zero.
The resulting vector $x$ is fixed by the subgroup and has
coordinates $x_j=0$ for $j<i$, $x_j=(i-1)/\sqrt{j(j-1)}$ otherwise.
Use Fourier labels to define
$$
    y=\sum_{j=i}^n x_j\,|p_j,p_n\rangle
                       -\sqrt{n-1}\,x_n|\mathrm{triv}\rangle .
$$
For every subgroup element $g$ we have
$\langle x,\rho(g)p_n\rangle=x_n$, so $F_n^\dagger y\perp S$
including the Fourier normalization. Thus
$z=e^{-B}F_n^\dagger y$ is orthogonal to $VS$.

The ideal span $WS$ contains the trivial line and all the
displayed pairs with $j>i$. For each of these pairs inverse
insertion is the direct sum of the identity on $i-1$ letters
and a smaller permutation. Indeed removing the first $i-1$
entries of the top row in both tableaux leaves a straight pair
after shifting the top rows left and subtracting $i-1$ from all
remaining labels. The direct-sum insertion rule recovers the pair.
The signs of $W$ do not affect this span.

In Fourier coordinates $e^{-B}$ is diagonal. Between the terms
$j=i$ and $j=i+1$ the only score difference is the left prefix
of length $i$, changing from shape $(i-1,1)$ to $(i)$ and
increasing the score by $i l_i$. Thus the ratio of the second
coefficient modulus to the first in $F_n z$ is
$$
               b=\sqrt{\frac{i-1}{i+1}}\,e^{-i l_i}.
$$
All terms except possibly the first belong to $WS$. The relative
norm projected there is at least $b/\sqrt{1+b^2}\ge e^{-i l_i}/2$.
Since $z\perp VS$, this lower bounds $\|(V-W)|_S\|$ by duality.
Interchanging the two hook indices gives the same argument with
$r_i$, proving (5).

**Arbitrary recording bases.** The left constraint persists for
every exact endpoint
$W'=F_n^\dagger(\bigoplus_\lambda I\otimes M_\lambda) C_n$
with unitary $M_\lambda$. In the hook block write the Fourier
action of $e^B$ as $D_L\otimes D_R$ with positive diagonals.
In $y$ replace $p_n$ in the second slot by
$q=D_R M_{(n-1,1)}p_n$ and $x_n$ by $\langle x,q\rangle$
(using the convention linear in the second slot). The subgroup
orthogonality remains valid for complex $q$, since $x$ is real
and fixed. After $e^{-B}$ the second slot is $M_{(n-1,1)}p_n$.
All terms except possibly the first belong to $W'S$ by the same
direct-sum argument. Their left ratio is unchanged. Hence
$\|V-W'\|\ge e^{-i l_i}/2$ at every interior prefix, regardless
of the right basis. This is a witness argument and no circuit
for preparing $q$ is assumed.

For uniform weights and fixed $\delta<1/2$, the necessary time
therefore exceeds the upper bound on the initial Taylor radius
by a factor $\Omega(n^2/\log n)$. Neither this test nor the QR
instability rules out direct synthesis of the limiting unitary.

The [tests](../../../tests/test_endpoint_window.py) compare
the union recurrence with explicit commutators, the short
circuit's generator with finite QR and the first-column
estimates with the exact central weights. They also verify the two
orthogonality witnesses for unequal left and right prefix weights.
