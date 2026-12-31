# A collision echo for unrestricted matching rotations

Use the physical [partial matching registers](merge-collective.md)
after twisting parity. Allow up to $2k$ source slots and $k$
targets. A word assigns a target or a blank to each source. Legal
words have distinct nonblank values. Write $N$ for the number of
**unused targets** and $a_i$ for erasing the value at source $i$
at amplitude $1/\sqrt k$, zero on a blank. On legal words
$a_i^\dagger$ can insert only unused targets. Put
$$
 E=\sum_i a_i,\quad Y=E^\dagger-E,\quad Z=i(E^\dagger+E),\qquad
 X=\frac1k\sum_i\sum_{b\ {\rm unused}}(\text{move value at }i\text{ to }b).
$$
A move requires $i$ occupied. The sums in $E,Y,Z$ may also be
over a designated subset of sources.

**Claim.** Controlled evolution under $Y,Z,iX$ is possible at cost
$O_\eta(k(k/\epsilon)^\eta)$ for every fixed $\eta>0$ for
polylogarithmic times, with **no width, height or rank bound**.
Below, call this cost fast and put $L=2+\log((k+2)/\epsilon)$.
For inverse polynomial accuracy this gives exponent arbitrarily
close to one. The dependence on $\eta$ matters. The argument
does not give $k\,\mathrm{polylog}(k/\epsilon)$.

## 1. Precision convention and splitting

We use the following facts about bounded skew matrices. Suppose
every mixed nested bracket of each fixed length $r$ has norm
$O_r(k L^{C_r})$, allowing $C_r$ independent of $k,\epsilon$.
When splitting a sum with polylogarithmically many terms we
allow polylogarithmic absolute coefficient sum. Equivalently
one can include the weights in the factors. If each term is
fast, their sum is fast. One may restrict these bounds to
a common reducing subspace of all factors. When factors
leave the subspace we also need estimates along their
intermediate trajectories, as in §2.

Here are details of the error argument. Start with the symmetric
forward and backward half steps. To raise even order $b$ to
$b+2$, concatenate steps at $a t,c t,a t$ where
$2a+c=1,\ 2a^{b+1}+c^{b+1}=0$. The first error in the formal
logarithm cancels and time symmetry removes even degrees.
For a product $V(t)$ the logarithmic derivative $V'V^{-1}$ is
a sum of generators conjugated by preceding factors. Expand
these conjugations from the inside out to total order $b-1$
by integrating the derivative of $e^{tA}B e^{-tA}$. On reaching
total order $b$, keep **all outer conjugations exact**.
With a bound on the whole space this costs
$O_b(k L^{C'_b}|t|^b)$ since the remainders contain brackets
of length $b+1$. Terms of lower positive degree vanish formally.
Duhamel integration gives local error $O_b(k L^{C'_b}|t|^{b+1})$.
For a bound only on a subspace, exact conjugations also act on
the right. Section 2 supplies the extra estimate needed in that
case. No norm bound on a bracket restricted to legal inputs alone
would justify discarding those right factors.

For a bracket $[A,B]$ with whole-space estimates start with
$e^{tA}e^{tB}e^{-tA}e^{-tB}$. If the logarithm equals
$t^2[A,B]+O(t^m)$, use two copies at $at$ and an inverse at
$ct$, with $2a^2-c^2=1,\ 2a^m-c^m=0$. This raises $m$ by
at least one. The same derivative argument subtracting
$2t[A,B]$ gives local error $O_m(k L^{C'_m}|t|^m)$.
Use $t=\sqrt{\text{step size}}$. Reversals handle negative times.

For smooth parameter dependence include all fixed derivatives
in the bracket estimates. One can split the translation
$\partial_s$ and pointwise multiplication on functions of $s$.
For example $e^{t(\partial_s+H(s))}$ applied to a constant
matrix and evaluated at $s$ gives the solution of the right
equation on $[s,s+t]$ by the ordered series. Translations in
the product just shift the sampling points. The same derivative
proof works since conjugation by a translation shifts coefficients,
and every bracket containing a translation differentiates a
multiplier. Pure translations in the derivative cancel exactly.
Use an extension to a small fixed neighborhood with the same
bounds and sufficiently small steps. This proof only needs
smooth test functions, with the remainder bounded in supremum
norm by multiplication and translation.

In each use the number of steps is bounded by
$\mathrm{poly}_b(L)(k/\epsilon)^{O(1/b)}$ at arbitrarily high
fixed order. A fixed number of nested applications preserves
the stated cost by choosing orders sufficiently large. For
clarity, at one level use at most $(k/\epsilon)^\delta$
calls up to constants and pass error $\epsilon$ divided by
a constant times that count to each call. The next exponent
$\delta'$ then costs at most $(1+\delta)\delta'$ in addition
to $\delta$. Polylogarithms can be absorbed into arbitrarily
small fixed powers. All approximations are compared against
the ideal circuit with work registers restored by telescoping.

## 2. Collision parity and two counts

Temporarily allow repeated values. A free generator $K$ is a sum
of one-slot blank to uniform rotations (either quadrature), or
$i$ times the sum of one-slot projectors onto the uniform target
state. These exponentiate independently. The projectors include
the diagonal occupied count divided by $k$, which commutes with
the moves and can be removed separately. Let
$$
 J|w\rangle=(-1)^{\#\mathrm{occupied}-\#\mathrm{distinct\ values}}|w\rangle
$$
where the counts exclude blanks. Reversible sorting and undoing
implement $J$ in $\widetilde O(k)$ gates. A single insertion,
erasure or move changes this excess by at most one. Therefore
$(K+JKJ)/2$ reduces the legal space and has the desired
compression there. Split these two terms.

**First count, connected words.** Restrict the input of any
length-$r$ bracket to words of maximum target multiplicity
$\le B$. Its norm is at most $C_r k(1+B)^{2r}$.
To see this, expand each generator into blank/value flips
of amplitude $1/\sqrt k$. A projector term is an erasure
and insertion at the same source. Conjugation by $J$ can
be distributed across those flips. Its only effect per flip
is a sign depending on the multiplicity of that target.
Terms with disjoint source and target supports commute, also
with the signs. The bipartite graph of source and target
indices of a surviving Lie monomial must therefore be connected.

Expand its products and fix an equality pattern among the
indices. Write $\ell\le2r$ for the number of flips, $e$ for
the number of distinct edges, $v$ for the number of vertices
and $o_-,o_+$ for the numbers of touched occupied sources
at input and output. On each touched source the matrix units
fix its two boundary states. Each edge used only once must
be a boundary value on its source. Thus
$$
  v\le e+1,\qquad \ell\ge 2e-o_--o_+ .
$$
For a fixed input, enumerate target indices and the source
indices blank at input. Each remaining source has a specified
target so has at most $B$ choices. The column sum is bounded
by $C_r(1+B)^{2r}k^{v-o_--\ell/2}$. For a fixed possible output
use the same enumeration with $o_+$ and multiplicity at most
$B+\ell$. The geometric mean of the two bounds is at most
$C'_r(1+B)^{2r} k$. There are only a constant number of patterns
at fixed order.

**Second count, multiplicity along a split step.** Fix a target
$b$ and decompose by its multiplicity $z$. Each free generator
or parity conjugate connects only neighboring levels and the
diagonal. The block from $z$ to $z+1$ has norm at most
$\sqrt{2(z+1)}$. For a flip there are at most $2k$ choices
forward and $z+1$ backward with weight $1/\sqrt k$. For a
move there are at most $2k$ forward and $(z+1)k$ backward
with weight $1/k$. Conjugation preserves the estimate.
Starting from a legal state, reaching level at least $B$ in
any sequence of such evolutions of total absolute time $T$
costs at most
$$
       \prod_{z=1}^{B-1}\sqrt{2(z+1)}\ \frac{T^{B-1}}{(B-1)!}
$$
in vector norm. Indeed solve the driven equation on levels
$\ge z+1$ using the unitary internal evolution there, bounding
the driving term by the previous tail times the interface norm.
Integrate successively in absolute time. Summing over targets
costs at most $k$. For $T\le1$ the tail is smaller than any
required inverse polynomial in $k/\epsilon$ by taking
$B=C_r L$ with a sufficiently large constant. This bound
holds for arbitrary input vectors on the legal space.

Apply the second count to the right factors of every integral
remainder in §1. Their total time is bounded by a fixed
order-dependent constant times step size, which we keep at
most one after that multiplier. Use the first count at
$B=C_r L$ and the crude $O_r(k^{r+1})$ bound on the remaining
tail. In comparing exact and split propagation use
$V'-H V=(V'V^{-1}-H)V$ for $H=(K+JKJ)/2$, including $V$
itself in the right factors. This proves the required
local error on legal inputs. Telescoping whole steps against
the exact reducing evolution proves the claim. In particular
there is no assumption of small **total** collision probability.

## 3. Weighted erasure on legal words

In a fixed occupied source mask the move operator has eigenvalue
$(c_\beta-c_\nu-\binom j2)/k$, where $c$ denotes total content,
$\beta$ is the marked target type, $\nu$ the occupied type and
$j=N$. Indeed the target transposition sum is the occupied sum,
the unused sum and the cross moves. The unused sum is trivial.
On erasure $\nu\to\nu-x$ the difference of $X$ is
$d=(c_x-j)/k$. Thus
$$
 E(t)=e^{itX}E e^{-itX}
 =\sum_i a_i e^{it J_i/k} e^{-itN/k},\qquad
 J_i=\sum_{l\ne i}1_{i,l\ \mathrm{occupied}}\,(i,l).
$$
Here $(i,l)$ swaps source contents. For the second equality use
the difference of the occupied transposition sums before and
after erasing $i$. The remaining sum intertwines with $a_i$,
and commutes with $J_i$. The target sum also intertwines.
This calculation holds separately per erased slot.

For an analytic multiplier $f(d)$ uniformly regular on a fixed
neighborhood of the gap interval, the two skew quadratures of
erasure with entries multiplied by $f(d)$ are fast. Use a smooth
Fourier expansion as in §5 and split a sum of conjugated
quadratures. In the application all relevant operations preserve
the marked target type. A gap outside the interval can be given
any smooth extension. Taking scalar errors polynomially smaller
suffices since only $O(k)$ different gaps occur and selecting
one gap by a cyclic average of conjugations is contractive.
To justify the splitting we need mixed bracket bounds.

## 4. Bounds under further composition

On legal words, use extensive sums over a slot $i$ of bounded
products of the following letters, with fixed product length.

* One-site occupations, $a_i,a_i^\dagger$.
* $e^{itJ_i/k}$, also permitting $J_i$ to use only $l<i$,
  and $e^{itN/k}$, with $|t|=\mathrm{poly}(L)$.

All mixed brackets of length $r$ have norm $O_r(k L^{C_r})$.
Here is a counting proof. The erasures and insertions have
norm at most one. On distinct slots, like operations commute.
The opposite bracket $[a_i,a_l^\dagger]$ for $i\ne l$ equals
$-1/k$ times transfer of the value from $i$ to blank $l$,
zero on other masks. Only insertion of the just-erased value
distinguishes the two orders. Transfer is strictly local and
preserves the target multiset, as does an occupied swap. These
letters commute with all disjoint atomic operations.

Apply Leibniz to nested brackets, keeping products on overlapping
supports as products. To bracket an exponential use
$$
 [e^{itF},B]=it\int_0^1 e^{i(1-u)tF}[F,B]e^{iutF}\,du.
$$
For two exponentials open both this way. Opening a normalized
star $J_i/k$ introduces a summed vertex $l$ linked to $i$ at
cost $1/k$. For $N/k$ use a constant minus the sum of occupied
indicators divided by $k$ and link its index to the anchor as
well. The remaining exponentials have norm one. Each bracket
joins two previously connected expressions by a shared slot or
a transfer carrying another $1/k$. If an atomic bracket overlaps,
expand it into its two products, retaining the shared index.
For each fixed equality pattern on $v$ distinct indices the
result is connected and has at least $v-1$ factors of $1/k$.
There are $O_r(k^v)$ assignments and at most two openings per
bracket. This proves the estimate including polylogarithmic
linear combinations. Applying it to §3 completes the proof
for weighted erasure.

We also use two consequences.

1. The sums over occupied $i$ of functions of the earlier
   occupied star divided by $k$ and $N/k$ are in the same
   class for functions with the Fourier bounds below. On
   each mask these are sums of functions of the contents
   of $\nu$ by the JM rule. They preserve both marked types.
   Thus in **bounds** on equivariant sums we can add functions
   of the two marked shapes as scalar parameters on each block.
   This statement does not give a circuit for reading the types.
2. Divide extensive operators by $k$. Mixed length-$r$ brackets
   then cost $O_r(L^{C_r} k^{1-r})$. This property persists
   under fixed products and smooth functions of Hermitian
   normalized operators. Indeed at each product or exponential
   level expand by Leibniz and the displayed integral. The
   resulting products of lower-level brackets of lengths
   $r_i$ have $\sum_i(r_i-1)=r-1$, counting untouched factors
   as singletons. Iterate through the fixed number of levels.
   Fourier expansions with polylogarithmic fixed moments suffice.
   Derivatives of exponentials use the same integral with
   $[F,B]$ replaced by $F'$. After multiplication by $k$ this
   recovers extensive bounds, also for any fixed derivatives.

## 5. Scalar phases at extensive scale

Use functions on fixed boxes with derivatives through order $m$
bounded by $A B^m(m!)^q$ for some fixed $q$ and
$A,B=\mathrm{poly}(L)$, uniformly in controls. The functions
used here can all be evaluated with $\mathrm{poly}(L)$ gates
to polynomially small error. Smoothly extend from an interval
with a fixed margin by multiplying with a cutoff on a larger
box and periodizing. For instance $e^{-1/x}$ for positive
$x$, zero otherwise, has such bounds with $q=2$ on bounded
intervals, by the Cauchy estimate on a disk of radius $x/2$
and maximizing $x^{-m}e^{-c/x}$. Dividing this function by
its sum with its reflection about $1/2$ gives a smooth step.
The denominator is bounded below on $[0,1]$ and repeated
Leibniz differentiation of the reciprocal identity gives
the same bounds after increasing $B$. Integration by parts
$m$ times at frequency $u$ gives decay
$O(A)\exp(-c(|u|/B)^{1/q})$ by choosing
$m$ of order $(|u|/B)^{1/q}$. This gives polylogarithmic
absolute moments at every fixed order. A polylogarithmic
Fourier grid suffices for inverse polynomial errors, including
aliasing by summing this same tail. Fixed dimension, shrinking
margins by inverse polylogarithms and fixed parameter derivatives
are allowed. Use the smooth functions for exact norm statements
and truncate only for circuits.

Suppose controlled evolution under $iH$ is fast and $H/k$
is bounded. Then so is the phase for $k f(H/k)$ with real
$f$ as above. This also works jointly for a fixed number
of commuting such observables. In particular it does not
cost phase estimation time proportional to inverse error.

* Estimate $H$ coherently to **constant additive** accuracy
  with norm of the bad part smaller than the error budget.
  Scale the phase by a known multiple of $1/k$ avoiding wrap,
  use $O(\log k)$ precision bits with a constant number of
  extra bits for constant success above $1/2$, and take a
  reversible median of $O(L)$ repetitions. The maximum
  evolution time per repetition is bounded. Keep the estimates
  and all work coherent.
* For estimate $b$ apply the scalar phase for $k f(b/k)$.
  On a fixed window around zero implement the remaining
  Hamiltonian
  $$
     h_b(x)=k\big(f((b+x)/k)-f(b/k)\big),\qquad x=H-b.
  $$
  This has polylogarithmic bounds even at order zero by the
  mean value theorem. Use a fixed larger window and the Fourier
  construction above. Each frequency is evolution of $H$
  and a scalar phase. The resulting block has polylogarithmic
  scale, so ordinary bounded-block Hamiltonian simulation
  needs only polylogarithmically many calls. For instance
  divide time into pieces with absolute Taylor weight at
  most two, truncate at $O(L)$, pad the weight to two with
  canceling terms, and use one oblivious amplification step
  on each piece. The good branch lies in the window. Arbitrary
  bounded unitary behavior on the bad branch incurs at most
  twice its norm in error. Undo the estimates.
* Good-branch errors hold in operator norm since the ideal
  phase-estimation circuit and the blocks are diagonal in the
  joint spectral variable. All arithmetic uses guard bits,
  including $O(\log k)$ for subtracting close values. For a
  spectral promise use the extension or a clipped estimate
  outside the required window.

Finally, for Hermitian $F,G$ with fast extensive evolutions
and the mixed bounds of §4, $k(FG+GF)$ is fast by subtracting
the squares of $F+G,F-G$ and dividing by two. The other
Hermitian combination $ik[F,G]$ uses the bracket construction
on $ikF,ikG$ with time rescaled by $1/k$. Hence both
quadratures of an ordered product are available by linearity.
All these simulation statements require the relevant mixed
bounds when sums or brackets are split. Scalar phase estimation
itself only uses the given one-parameter evolutions.

The [dummy-source construction](merge-vacuum.md) uses these
facts to implement the hidden factors of the determinant.
