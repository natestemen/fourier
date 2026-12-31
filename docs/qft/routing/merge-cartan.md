# A multiplicity-one loader has an exponentially large intermediate pairing

Consider the [Cartan split](merge-gauge.md#3-the-only-high-precision-subproblems)
on two identical children $a=(w^d)$ and parent $\Gamma=((2w)^d)$.
Write $m=dw$. The final Littlewood–Richardson (LR) coefficient
is one. At the cut between values $m$ and $m+1$, typical intermediate
LR multiplicities for $d=w$ are **exponential in the area**. Both
copies of this index are paired with equal Schmidt coefficients.
Even rotating the two copy spaces independently before truncation
does not help.

There is a way to avoid preparing the individual LR vectors. A
[physical unitary-group Bell state](physical-bell.md) gives exactly
the needed reference tableau at any cut of a rectangle, including
its phase. With the [rotated QFT](merge-fusion.md) and routines for
the smaller ordinary carriers this loads the whole rectangle. The
smaller carriers can have arbitrary shape. This leaves an open
recursion problem, described in §5.

## 1. The first failure, concentrating on a few masks

Let $f_\nu=\dim[\nu]$ for a Specht module, and let $D_k(\nu)$ be
the dimension of the polynomial $U(k)$ representation $V_\nu$.
For $E:[\Gamma]\to\mathrm{Ind}([a]\boxtimes[a])$ the Cartan
isometry, write $E_S$ for its component with first-child alphabet
$S$, of size $m$. With $C:[a]\otimes[a]\to[\Gamma]$ the ordinary
isometric restriction map and $s$ the stable shuffle onto $S,S^c$,
$$
 E_S^\dagger=\sqrt r\,\rho_\Gamma(s)C,\qquad
 r=\frac{f_\Gamma}{\binom{2m}{m}f_a^2}.                         \tag{1}
$$
Indeed the fiber intertwiner at the initial mask is unique up to
scale. Translating and taking traces gives (1) with common phase
chosen positive.

A normalized vector on at most $b$ masks therefore has squared
projection onto the Cartan summand at most $br$, by the triangle
and Cauchy–Schwarz inequalities. This holds with any child
tableaux and any phases or entanglement across the chosen masks.
For $d=w$, the hook formula gives
$$
 r=\prod_{i=0}^{d-1}\frac{(d+i)!^2}{i!\,(2d+i)!}
   =\prod_{i=0}^{d-1}\prod_{j=1}^d\frac{i+j}{d+i+j}
   \le (2/3)^{d^2}.
$$
For instance $-\log_2 r$ is $17.83,72.10,289.42,1158.97$
at $d=4,8,16,32$. Loading the dictionary mask and projecting
would pay an exponential normalization. A circuit can of course
generate exponentially many masks cheaply.

## 2. The exact pairing after a cut

Use a value cut after $t$ letters, $0\le t\le2m$. For a rectangle
of height $d$ write $\bar\nu$ for the straight shape obtained by
rotating its complement through 180 degrees, using the rectangle
of the corresponding carrier. Split the parent tableau into a
prefix of shape $\lambda$ and a complementary suffix. The suffix
can be read as a straight tableau on $\bar\lambda$ by rotating
the boxes and reversing the numbering. This reverses the order
of suffix labels in the group action, since adjacent axial
differences are preserved. Use the same convention for both
children. Write $u=|S\cap[t]|$, $v=t-u$, and let $\kappa,\eta$
be the two child prefixes of sizes $u,v$ respectively.

The block of $E_S^\dagger$ from these child shapes to this parent
shape is a tensor of two maps, with multiplicity. Up to unitary
changes on the individual legs, it is
$$
 \boxed{\displaystyle
 \sqrt{\frac{r\,D_d(\lambda)}{D_d(\kappa)D_d(\eta)}}
       \sum_{j=1}^{c^\lambda_{\kappa,\eta}} X_j\otimes Y_j .}     \tag{2}
$$
Here $X_j:[\kappa]\otimes[\eta]\to[\lambda]$ are isometries onto
orthogonal copies. The $Y_j$ do the same for the three complements.
The copy basis on one side is dual to that on the other. For
noncanonical masks the two stable shuffles within the two halves
act separately, so they preserve the operator Schmidt spectrum.

To prove (2), realize $[\Gamma]$ as the determinant component
$\det^{2w}$ in $(\mathbb C^d)^{\otimes 2m}$ by Schur–Weyl duality.
Each child is the $\det^w$ component. Thus $C$ in (1) is literal
inclusion after tensoring the two children. Inside the first
child at its cut the two unitary-group factors are $V_\kappa$ and
$\det^w\otimes V_\kappa^*$. The normalized determinant line is
their identity tensor divided by $\sqrt{D_d(\kappa)}$.
The same applies to $\eta$. Their tensor product is the
normalized identity of $V_\kappa\otimes V_\eta$. Decompose that
space as $\bigoplus_\lambda V_\lambda\otimes M^\lambda_{\kappa,\eta}$.
The identity tensor on each block factors into the identity on
$V_\lambda$ and the identity on the LR copy space. The first
identity divided by $\sqrt{D_d(\lambda)}$ is exactly the parent
determinant line at the cut. The remaining one pairs orthogonal
Specht embeddings, since permuting tensor slots commutes with
the unitary group and the two decompositions use the same LR
multiplicities. This proves the formula. It permits arbitrary
unitary bases on $M$ paired with their conjugates.

Give the input of $E$ the maximally mixed state. Taking the
squared Hilbert–Schmidt norms of the blocks and dividing by
$f_\Gamma$ makes a probability measure on their labels. The
conditional probability of $\lambda$ given the two child shapes is
$$
     \frac{c^\lambda_{\kappa,\eta}D_d(\lambda)}
          {D_d(\kappa)D_d(\eta)}.                             \tag{3}
$$
In particular $\lambda$ is a full unitary-group tensor product
sample. Summing over the masks at the cut gives the marginal
$$
 \Pr(\kappa,\eta)=
 \frac{D_d(\kappa)D_w(\kappa^\top)
       D_d(\eta)D_w(\eta^\top)}{\binom{2m}{t}} .               \tag{4}
$$
Indeed the two child indices are independently maximally mixed
conditional on the mask by (1). The number of masks with split
$u,v$ is $\binom tu\binom{2m-t}{m-u}$. Use the hook and
hook-content formulas in the form
$$
  \binom{m}{u} f_\kappa f_{\bar\kappa}/f_a
                  =D_d(\kappa)D_w(\kappa^\top).
$$
Explicitly, $f_\kappa/u!$ is the reciprocal hook product,
$D_d(\kappa)$ adds the factors $d+j-i$ on its boxes, and
$D_w(\kappa^\top)$ adds $w+i-j$. Equivalently, inserting the
Vandermonde dimension formulas on the left gives the product on
the right by canceling the $d$ factorials of the complement.

## 3. A quantitative failure of low-rank separation

Take $w=d$, $t=m=d^2$ and natural logarithms. Put
$$
 L=\tfrac12\int_0^1\int_0^1
            \log\frac{3+y-x}{1+y-x}\,dx\,dy
   =0.6014221454\ldots .
$$
For any fixed $c<\log 2-L=0.0917250350\ldots$,
$$
 \Pr\big[\log c^\lambda_{\kappa,\eta}\le c d^2\big]
                       \ \le\ \exp(-\Omega_c(d^2)).            \tag{5}
$$
The fact that the *terminal* coefficient
$c^\Gamma_{a,a}=1$ gives no comparable bound on the intermediate
copy dimension.

First, for every possible $\lambda$,
$$
 D_d(\lambda)^2\le
 \sum_{\nu\subseteq((2d)^d)}D_d(\nu)^2
       =D_{2d}((2d)^d)=\exp((2L+o(1))d^2).
$$
Restrict the rectangular $U(2d)$ module to two $U(d)$ blocks.
The LR rule gives complementary pairs once each, since the
coefficient into a rectangle is the dimension of a determinant
pairing. The dimension formula for the right side has one factor
$(2d+j-i)/(j-i)$ for each $1\le i\le d<j\le2d$, giving the
integral. The logarithmic singularity at the corner contributes
a vanishing normalized tail by counting pairs at each difference.

We next show that, except with probability $\exp(-\Omega_\delta(d^2))$,
both child dimensions have log at least
$(\tfrac12\log2-\delta)d^2$ for any fixed $\delta>0$.
The following elementary argument supplies the exponential rate.

For $\kappa\subseteq(d^d)$ put $X=\{\kappa_i+d-i\}$, padding by
zeros. The corresponding sites for the transpose are the reflection
of the complement in $\{0,\ldots,2d-1\}$, by the boundary path of
the diagram. Partition $[0,1]$ into $2d$ equal intervals, and let
$\mu$ have density two on the intervals in $X$ and zero elsewhere.
Write $\ell$ for uniform measure and $\sigma=\mu-\ell$. Reflection
preserves all distances, so $2\ell-\mu$ suffices for the transpose.
For $\mathcal E(\nu)=\iint\log|x-y|\,d\nu(x)d\nu(y)$ we have
$$
  d^{-2}\log D_d(\kappa)
   =\tfrac12(\log2+\tfrac32+\mathcal E(\mu))
      +O(\log(2d)/d).                                        \tag{6}
$$
In fact $D_d(\kappa)$ is the product of the site differences
divided by the product for $\{0,\ldots,d-1\}$. Replacing the
scaled site distances by interval averages changes log distance
at separation $j\ge2$ by $O(1/j)$. At separation one it costs
a constant, and each diagonal interval costs $O(\log(2d))$.
There are at most $d$ ordered pairs per signed difference.
The reference intervals carry uniform mass on $[0,1/2]$, with
energy $-3/2-\log2$. This proves (6) uniformly.

Let $e=-\mathcal E(\sigma)$. The expansion
$-\log|x-y|=\sum_{j\ge1}(1-|x-y|)^j/j$ has positive semidefinite
terms on the interval. The base kernel is the inner product of
the indicators of $[x,x+1]$ and $[y,y+1]$ and powers use tensor
products. Absolute integrability holds against the bounded density
of $|\sigma|\otimes|\sigma|$. Keeping the first term, and using
the zero mass of $\sigma$, gives
$$
 e\ge 2\int_0^1 \sigma([0,x])^2\,dx .
$$
The uniform logarithmic potential
$F(x)=x\log x+(1-x)\log(1-x)-1$ has $F'\in L^2$. By parts,
$|\int F\,d\sigma|\le\|F'\|_2\sqrt{e/2}$. Hence (6) gives
$$
 \begin{split}
  d^{-2}\log D_d(\kappa)&=\tfrac12\log2+\int F\,d\sigma-e/2+o(1),\\
  d^{-2}\log(D_d(\kappa)D_d(\kappa^\top))&=\log2-e+o(1).
 \end{split}
$$
If the first dimension misses its stated lower bound, $e$ must
be bounded below by a positive constant depending on $\delta$.
The second line and (4), with
$\binom{2m}m\ge 4^m/(2m+1)$ and at most $4^d$ shapes per child,
give the claimed tail for either dimension.

Finally, take $2\delta<\log2-L-c$. On the good child shapes
each term of (3) with copy count at most $\exp(c d^2)$ is
at most $\exp((c+L-\log2+2\delta+o(1))d^2)$.
There are at most $\binom{3d}d$ possible parents. This proves (5).

**Consequence for circuits factoring through the cut.** Suppose
a proposed linear map $B$ has operator Schmidt rank at most
$\exp(c' d^2)$ on every block of (2), for a fixed
$c'<\log2-L$. More precisely, arrange its matrix entries with the
prefix input and output indices together on one side and suffix
input and output indices on the other. Bound the ordinary rank
of this matrix separately at every mask and triple of shapes.
Then
$$
 \|E-B\|_{\rm op}^2\ \ge\
       f_\Gamma^{-1}\|E-B\|_{\rm HS}^2
                    \ \ge\ 1-\exp(-\Omega_{c'}(d^2)).           \tag{7}
$$
In (2) all $c^\lambda_{\kappa,\eta}$ nonzero singular values of
that rearranged matrix are equal, since the two lists of maps are
orthogonal and have fixed Hilbert–Schmidt norms. Keeping rank $b$
can retain at most a fraction $b/c^\lambda_{\kappa,\eta}$ of their
squared norm. Apply (5) with $c'<c<\log2-L$ and sum over the
orthogonal matrix blocks. No equivariance of $B$ is required.
This obstructs truncating the paired index, even in arbitrary
bases on each half. A circuit creating many entangled pairs
can have exponential rank at linear cost.

## 4. A replacement using one physical Bell state

Here allow a general rectangle $\Omega=(W^d)$, $N=dW$, with
a cut at $t$. A reference $T_\lambda$ at prefix shape $\lambda$
lists the prefix boxes in column order, then the remaining boxes
also in column order. In the reversed suffix convention this is
column reading of $\bar\lambda$. We can load this reference,
with the **correct relative phase** across $\lambda$, directly
in the determinant sector of $(\mathbb C^d)^{\otimes N}$.

Fix the isometric intertwiner $Z:[\Omega]\to(\mathbb C^d)^{\otimes N}$
by requiring that column reading maps to the tensor product
of $W$ normalized alternating tensors on $1,\ldots,d$. It exists
because that product is in the determinant sector, and the line
antisymmetric within each column is unique there. For the prefix
put $l_i=\lambda_i^\top$, padding to $W$ columns. Use the copy
of $V_\lambda$ in $\bigotimes_i\wedge^{l_i}\mathbb C^d$ generated
by the product of highest columns. Define $*$ on each sorted
subset $b_1<\cdots<b_l$ to take the sorted complement with sign
$(-1)^{\sum_j(b_j-j)}$. Keep the column order on **both** sides.
In any orthonormal real basis of this physical copy,
$$
 Z|T_\lambda\rangle
     =\frac1{\sqrt{D_d(\lambda)}}\sum_i |i\rangle\otimes *|i\rangle .  \tag{8}
$$
Here expand each exterior column as a normalized alternating
tensor in ordinary tensor slots. Reversing the columns and the
order within them is needed only to *interpret* suffix labels.

For a proof, permute the full column reading to $T_\lambda$.
Splitting each alternating tensor gives the Bell state between
its two complementary exterior powers with exactly the Hodge
sign above. Project the first half of these pairs onto type
$\lambda$. There is only one such copy on the exterior columns
by vertical Pieri. Projection therefore produces (8) up to a
**positive** scale, and the suffix belongs to $\bar\lambda$.
The two groups of columns have the required signs, fixing the
two column readings uniquely. In the Specht basis the coefficient
of $T_\lambda$ in the permuted column reading is positive. A
shortest sequence of adjacent exchanges between the two linear
extensions can reach it only by using every off-diagonal entry,
all positive. Thus no shape-dependent sign is missing.

Use the [physical Bell construction](physical-bell.md#1-give-the-two-legs-different-realizations)
on the Ferrers copy with $W$ exterior columns. Match the order
of fermion sites to the tensor product of columns, with the
permutation parity if changing conventions. Its Bell state is
invariant under a simultaneous real basis change. Complement
the second array with the indicated signs and expand both arrays
with sorted uniform permutations. All steps after the Bell call
cost $\widetilde O(N)$ gates including sign computation. In a
balanced box $d,W=O(\sqrt N)$ this yields the same proposed
$\widetilde O(N^{3/2-\delta/2})$ anchor cost as that Bell
construction, subject to its hypotheses. No full word-basis
transform is being assumed for (8).

## 5. What the seed buys under a rotated transform

Suppose a rotated regular QFT and its adjoint are fast at the
sizes in use. Allow a distinct rotation on each index, fixed
within each shape. A hidden first index can now be traded between
two physical realizations of the same carrier. For a representation
$D$ with a controlled action, use
$$
 x\ \mapsto\ (k!)^{-1/2}\sum_{g\in S_k}|g\rangle D(g^{-1})x
$$
and the rotated QFT on the permutation. On any irrep this displays
the first index in the common rotated basis with the remaining
state independent of that index, by matrix-element orthogonality.
Swap the displays and undo both operations. For a physical
permutation register use just the rotated QFT. The same method
copies a shape by reading it and reversing the operations.
On words the controlled action only permutes tensor slots, so
it costs $\widetilde O(k)$ with sorted routing.

Assume available smaller loaders $p\mapsto b_{\nu,p,R_\nu}$,
where $b$ denotes a physical inverse Young Fourier column and
$R$ denotes row reading. Use them once each, at $t$ and $N-t$,
on the two straight parts of an arbitrary input $P$ of shape
$\Omega$. Prepare (8) and use the two hidden exchanges to put
those carriers on its two groups of slots. The suffix action
uses reverse numbering. The returned smaller states are exactly
$b_{\nu,C_\nu,R_\nu}$ with $C$ column reading, removable by the
[inverted signed orbit](../reductions/one-sided.md#2-an-explicit-clean-fourier-seed-for-every-shape).
The result is $Z|P\rangle$ because the suffix and prefix actions
are ordinary Young actions in those coordinates, and (8) fixed
the phase. Remove the saved $\lambda$ by copying the prefix
shape of the word. Exchange the whole word with
$b_{\Omega,C_\Omega,R_\Omega}$ to obtain $b_{\Omega,P,R_\Omega}$,
leaving the elementary product of full alternating columns,
which can be erased directly. The cost is one smaller loader
per half, one Bell preparation, a constant number of rotated
transforms, and $\widetilde O(N)$ other gates. All calls are on
their ideal images. Divide the norm error among them by the
usual hybrid bound.

For $\Omega=\Gamma$ this already gives the controlled action
needed for [calibration](merge-gauge.md#6-a-second-use-of-maximal-shape-loading)
on that rectangle. If the explicit Cartan split is wanted,
prepare $E|R_\Gamma\rangle$ by the
[row-wise uniform subsets](../spin/blade-group.md#2-two-exact-operations-with-opaque-copies).
Exchange the first carrier with $b_{\Gamma,P,R_\Gamma}$
and undo the new loader on the remaining
$b_{\Gamma,R_\Gamma,R_\Gamma}$. This exchange uses the controlled
action on $\mathrm{Ind}([a]\boxtimes[a])$, available from the
smaller loaders by computing the two rank permutations, applying
them in physical coordinates and reversing the loaders. This
implements (2) without ever enumerating or truncating LR copies.

The recursion is open. The two smaller shapes in the straight
input can be arbitrary complements. Both can need bounding boxes
of essentially the original area. At even $d=W$ and a midpoint
cut, take $\lambda=(d,(d/2)^{d-2})$. It is its own complement
and both bounding boxes have area $d(d-1)$. Repeating the argument
with bounding-box padding therefore lacks a uniform shrinkage
factor. A rectangular parent also covers only some of the public
splits in the [Cartan dictionary](merge-gauge.md#3-the-only-high-precision-subproblems).
One next target is an anchor for an irregular parent preserving
the arbitrary skew suffix copy, or a joint implementation on the
two complementary inputs without padding them separately.

The [small reference](../../../experiments/merge_cartan.py) and
[checks](../../../tests/test_merge_cartan.py) compare all
midpoint block singular values in three small rectangles against
(2), including two equal nonzero singular values for
$\kappa=\eta=(2,1)$, $\lambda=(3,2,1)$ at $d=3,w=2$. They
check (4), the complement count and the signed formula (8)
against a separate sequence of Young adjacent rotations.

## 6. The next failure, padding the halves separately

Even choosing the cut from the supplied tableau can be expensive.
Consider a cost model in which each call splits a rectangle at
any proper cut and pays **two independent calls with the full
rectangle promise** on bounding boxes of the children. Stop at
bounded smaller side. Let $T(n)$ be the infimum number of calls
in a worst-case cost bound of this form over rectangles with both
sides at least $n$. Even allowing free anchors and free routing,
$$
   T(n)\ \ge\ T(n-1)+T(\lfloor n/2\rfloor),\qquad
   T(n)\ \ge\ \exp(\Omega((\log n)^2)).                       \tag{9}
$$
The first inequality holds above the stopping threshold, for
$n\ge5$. For the second, sum the recurrence over the top half of
the indices to give at least $\lfloor n/2\rfloor T(\lfloor n/4\rfloor)$
and iterate. Counting every call including the leaves gives a
positive starting value.

To see the first inequality, take a $d$ by $W$ rectangle and
write $s=\min(d,W)\ge n$. Start the tableau with the hook of
height $d-1$ and width $W-1$, visiting the northwest corner,
then alternating down the first column and across the first row
until a leg runs out, and finishing the longer leg. End the
tableau with the rotated hook in reverse order. These hooks
are disjoint. Complete the intervening skew set in row order.
For **every** cut, the larger part contains its entire hook
because $dW/2\ge d+W-3$. Its two dimensions are at least
$d-1,W-1$. If the smaller part has fewer than $s$ cells then
the larger part touches every row and every column. It would
request the identical full rectangle promise again, which
cannot improve a finite bound. Otherwise each part includes
at least the first $s$ cells of its own hook read from its end.
These occupy at least $\lfloor s/2\rfloor$ rows and columns,
proving the claim.

Equation (9) is a failure of a recurrence. A circuit exploiting
the actual padded subspace or processing the two halves together
can evade it. The [checks](../../../tests/test_merge_cartan.py)
exercise every cut for side lengths 5 through 13.
