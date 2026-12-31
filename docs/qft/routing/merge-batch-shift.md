# An unrestricted improvement at exact balance

Here $U_p$ is the [signed replacement](merge-flow.md) on
physical matching registers, including all marked types and
all hole counts. This is still the sign-spectator problem.
The unrestricted four-margin replacement is a separate goal.

**Proposed consequence.** For some absolute $\zeta>0$,
$U_k$ costs $\widetilde O(k^{2-\zeta})$ bounded-arity gates
with no width or height promise. This improves the
[quadratic shift bound](merge-shift.md) in exponent. The
proof gives a potentially very small saving. It does not
establish the $3/2$ exponent on this gate, or any improvement
to the general symmetric group Fourier transform.

The same argument gives the following bounds away from balance.
Put $L=2+\log((p+k+2)/\epsilon)$. These are matching-register
costs, with $\widetilde O(p+k)$ for the physical orbit changes.

* For $p\ge k(1+L^{-C})$ at any fixed $C$, the cost is
  $\widetilde O(k\exp(O_C(\sqrt{\log(k+2)})))$.
* Already for $p\ge k^{1+\tau}$ at any fixed $\tau>0$
  the compressed cost is $\widetilde O_\tau(k)$. This
  applies uniformly over both marked diagrams.

## 1. Batch all the swaps of a single inverse

In the [one-spectator shift](merge-shift.md#3-blocks-without-labels)
the costly inverse is $(a-J)^{-1}$ with $J$ the sum of
transpositions between a distinguished position and $m$
earlier positions. We have $m\le k$, $a-m\ge1$. The
normalized block is a positive average
$$
 (a-m)(a-J)^{-1}
     =(1-q)\sum_{r\ge0}q^r (J/m)^r,\qquad q=m/a .
$$
Handle $m=0$ by identity. With $R=O((k+1)L)$ terms the
tail has norm at most $q^R$, as small as required since
$1-q\ge1/(k+1)$. Prepare the finite geometric law coherently
by its binary prefix sums, with a reject flag for the tail.
Conditional on $r$, prepare a list of $r$ **independent**
uniform earlier positions, padded to $R$. Multiplying the
chosen transpositions in order and unpreparing the choice
registers gives exactly the required truncated block.

There is no need to query the permutation separately for each
transposition. For a fixed choice list, label every active
swap by its time and its two slots. For each slot link its
input to the first use, consecutive uses to each other, and
its last use to its output. At each use route the incoming
value to the opposite slot. Equivalently a node $(t,i)$
denotes the value **entering** time $t$ on slot $i$. Its
successor is the next use of the other slot after $t$, or
that slot's output. Inputs with no use go directly to their
outputs. Make output nodes self-links. Build the links with
a sort on slot and time, a swap of the two outgoing links
at equal times, and sorted joins. Pointer doubling through
$\lceil\log_2(R+2)\rceil$ rounds now gives the output slot
for every input, since time increases strictly up to the
output. Each doubling is a sorted join with a copy of the
link table. Route the data once according to this permutation
and uncompute all tables from the choices. Keeping the
histories makes every step reversible. Sorting networks on
$O(k+R)$ records of polylogarithmic size suffice. Thus the
block costs $\widetilde O(k)$, including the preparation of
the choices in superposition. Noncommutation of two swaps
does not affect the argument because the routed order is exact.

Use this inverse for all three functions in
[the shift circuitry](merge-shift.md#4-uniform-cost-and-precision).
Their rank-controlled scales, bounded Taylor series and
diagonal square root are unchanged. The block for
$Q_p=U_p^\dagger\sqrt{1-N/p}\,U_{p-1}$ now costs
$\widetilde O(k)$ at constant normalization. The polar still
costs $\widetilde O(\sqrt{p/(p-k)})$ queries. Consequently
$$
 \operatorname{cost}(U_p^\dagger U_{p-1})
       =\widetilde O\!\left(k\sqrt{\frac p{p-k}}\right).
                                                               \tag{1}
$$
In particular, for $1\le d\le k$ the entire last $d$ shifts
cost $\widetilde O(k^{3/2}\sqrt d)$ by summing inverse
square roots. The previous harmonic sum lost this saving
even for a short terminal interval.

## 2. Uniform use of the collective construction up to a gap

Suppose the desired end parameter is $P\ge k(1+\delta)$
with $0<\delta\le1/2$. Set $D=L/\delta$. The
[width-gap proof](merge-vacuum.md) works **without** any
marked promise throughout $0\le s\le\sqrt{k/P}$.
For every current $p=k/s^2\ge P$ and every shape, the
denominators $p+j-c$ are at least $p-k\ge\delta p/2$.
Use the same relative margin in all filters. The key
forward proposal in §2 of that proof now uses
$$
          \frac{j}{p+j+1-\beta_1}\le\frac{k}{p+1}
                                  \le(1+\delta)^{-1}.
$$
The backward bound of one still holds. The $O(1/(\delta k))$
and $O(1/(\delta^2 k))$ losses are small compared with
$\delta$ for sufficiently large $k$ relative to $D$.
Hence the scaled step is a contraction by $\Omega(\delta)$.
The positive order comparison needs no change. All arguments
operate on the full matching space.

Here we need polynomial dependence on $1/\delta$, including
for $\delta$ a small inverse power of $k$. More precisely
there are absolute constants $A,B,C_1$ such that for $k\ge D^A$
the cost is at most
$$
                  k D^B \exp(C_1\sqrt{\log(k+2)}).             \tag{2}
$$
To see the uniformity use $D$ in place of the coefficient
and degree budget $L$ in the
[arbitrary-height order estimate](merge-auxiliary.md#7-keeping-track-of-the-order).
Keep precision bits, interpolation order and the order of
the product formulas at their original values. The reasons
only fixed powers of $D$ enter are as follows.

* The deletion cutoff is $O(D)$, and the residual uses
  $O(D^2)$ telescoping positions. The thresholds for the
  small step differences and the contraction require only
  fixed powers of $D$. Restoring unit block scale before
  multiplying the steps is essential.
* All rational functions have inverse polynomial margins
  in $D$, and so do the smooth truncations, the shift of
  $s^3$ in the angular reconstruction, the arcsine rescaling
  and the analytic extension for the Chebyshev polynomials.
  The strip logs are evaluated as blocks, with the scalar
  exponential restricted to $[0,\log 2]$. There is no
  exponential of a norm polynomial in $D$ in the cost.
  At order $r=O(L)$ the Fourier moment and derivative bounds
  are $D^{O(r+1)}$, by the cutoff proof and the
  inverse-polynomial analytic radii. The strip difference
  is still $O(1/(\delta^2 k))$. Frequency grids, arithmetic
  and time intervals for scalar simulation have polynomial
  size in $D$. In implementing block combinations, normalize
  with a known polynomial upper bound and pad rejected weight.
* The high bracket argument absorbs $k$ by increasing the
  coefficient budget to $D^{C_2}\exp(C_2\sqrt{\log(k+2)})$
  for an absolute constant $C_2$. Taking the reciprocal for
  the simulation segment length, with a sufficiently high
  fixed power, compensates the order-dependent weights.
  A constant number of levels suffices, since high powers
  are taken by scalar Chebyshev phases. The ordered residual
  uses only polynomially many calls in $D$. Local precision
  can be chosen with $O(L)$ bits up to constant factors
  since $D\le k$.

For inverse polylogarithmic $\delta$ this proves the first
off-balance assertion. If $k<D^A$ in that regime a polynomial
circuit suffices, for example the polynomial matching circuit
of [the shift note](merge-shift.md) through its starting
parameter, or the [small-ratio construction](merge-local-flow.md)
for a still larger parameter.

## 3. Crossing to exact balance

Choose a fixed $\theta>0$ small enough that
$2A\theta<1$ and $(B+1)\theta<1/2$. Put
$d=\lceil k^{1-\theta}\rceil$, $P=k+d$, $\delta=k^{-\theta}$.
If $L>k^\theta$, the previous quadratic bound itself fits
$\widetilde O(k^{2-\theta/2})$ because a factor $\sqrt L$
absorbs the saving. Otherwise $D\le k^{2\theta}$ so (2)
applies. It costs
$\widetilde O(k^{1+B\theta}\exp(C_1\sqrt{\log(k+2)}))$
using $D=L k^\theta$. Apply the relative gates (1) for
$p=k+1$ through $P$ in increasing chronological order,
then $U_P$. Their product is exactly $U_k$ with ideal gates.
The relative cost is $\widetilde O(k^{2-\theta/2})$,
dominating the preceding bound. Orbit conversion adds
$\widetilde O(k)$ only once. This proves the claimed
positive exponent saving $\zeta=\theta/2$. We have not
optimized or numerically evaluated $A,B$.

## 4. All shapes when the spectator is polynomially larger

In the [auxiliary calculation](merge-auxiliary.md) use a
box of side $w=k$, and parameter $t=\sqrt{P/p}$ through
$t=1$, for a desired $P\ge k^{1+\tau}$. Replace the
edge amplitude by $1/\sqrt P$, the move scale by $1/P$
and $\sigma$ by $\sqrt{k/P}$. All assignment sets still
have cardinality $O(k)$. In particular (1) of that note
now uses $\sqrt P$ on the left and the swap norm is
$O(k)$. The commutator estimate becomes
$(Cr)^{Cr} k(k/P)^{r/2}$. For the initial rotations use
one full group and its collision echo. The connected count
at weight $1/\sqrt P$ has precisely this gain.

To check the rest, write $D^{(P)}=\sqrt{k/P}\,D_s$ for
the single deletion in the new parameter. The gap is
$(c_x-j)/P$, the rational denominator in (4) is unchanged
since $1/p=t^2/P$, and the blank compression uses
$t^2[G_0^\dagger,G_f]=k L_\beta$ with $k$ extra sources.
The count phases and marked log ratio have small parameter
$k/P$. The length-$m$ term in (7) now has coefficient
$(-1)^m(t^3/P)^{m-1}/m$ on $(\widehat D^{(P)})^m$ by the
chain rule. A physical step costs $O(k\sqrt{k/P})$ in
block scale up to logarithms. The high tail therefore
has ratio at most $\mathrm{poly}(L)(k/P)^{3/2}$ and the
fixed-length differences have scale at most
$\mathrm{poly}(L)k/P$ times the corresponding one-step
ratio factors. The derivative and extrapolation estimates
of §§1–6 there now hold with $\sigma\le k^{-\tau/2}$
and complex parameter disk of radius $c/\sigma$.
This proves the compressed bound. To avoid any dependence
on an enormous $P$ in polynomial prefactors, one can
equivalently use the construction only through $P=k^2$
and stop an evolution earlier for a larger desired value.

The [tests](../../../tests/test_merge_batch_shift.py)
check the order of the routed swaps, repeated visits to the
same position and truncated geometric blocks against dense
resolvents. The [shift tests](../../../tests/test_merge_shift.py)
check the polar orientation. The asymptotic arguments,
including the exponent saving, are analytical.
