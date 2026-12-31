# Removing the inner simulation from the signed flow

In the [all-hit sign sector](merge-flow.md) take $k$ marks and
a sign spectator of size $p$ on each axis. The earlier circuit
simulates a transposition Hamiltonian inside a second evolution.
Its two costs multiply. Here the cancellation in a commutator
removes the first factor for sufficiently small $k/p$.

**Proposed improved bound.** For a sufficiently large absolute
constant $C$, put $L=\lceil\log_2((k+2)/\epsilon)\rceil+2$.
For $p\ge k(CL)^C$ the cost in partial-matching coordinates is
$$
          \boxed{\widetilde O(k+k^{5/2}/\sqrt p)}.               \tag{1}
$$
The logarithms may also involve $p$. In particular the physical
gate, including the test of both ordinary sign representations,
has quasilinear cost in $p+k$ whenever
$$
                             p\ge k^{5/3}.                       \tag{2}
$$
To see why (2) does not need a precision restriction, if (2)
holds but the first threshold fails then $k<(CL)^{3C/2}$.
Use the previous polynomial bound in that case. The cases with
$p<2k$ in (2) have bounded $k$. The power of the logarithm
in this argument may be large. No practical crossover is implied.

The input includes every hit and both marked carriers. The
algorithm implements the **same** matched gate as the signed flow.
The price for the physical spectator is still paid once.
For $p=k^{5/3}$ the marked circuit is allowed order $k^{5/3}$
gates up to logarithms. This is superlinear in $k$.

For a sense of scale, these are sufficient spectator sizes
obtained by comparing the polynomial powers alone.

| Marks $k$ | Earlier $k^2$ | Refined $k^{5/3}$ |
|---:|---:|---:|
| 64 | 4,096 | 1,024 |
| 512 | 262,144 | 32,768 |
| 4,096 | 16,777,216 | 1,048,576 |

These counts omit precision factors and constants. They are
neither lower bounds on spectator size nor measured gate counts.

## 1. Local operators

It suffices to block encode
$$
            e^{i\tau H(t)} B(t)e^{-i\tau H(t)}
                                                               \tag{3}
$$
for $|\tau|=O(L)$, $0\le t\le 1/\sqrt p$, with normalization
$\widetilde O(k^{3/2})$ in $\widetilde O(k)$ gates.
Here $H$ and the skew matrix $B$ are the
[matching operators](merge-flow.md#5-a-physical-filter).
The outer flow costs $\widetilde O(1+k^{3/2}/\sqrt p)$ such
queries by the [Gaussian filter and outer simulation](merge-flow.md#6-gate-cost-and-precision).
Local errors can be $\delta=(\epsilon/(k+2))^{C_0}$ for a
sufficiently large constant $C_0$. Choose that constant first.

Encode each source and target by its partner or a blank, requiring
mutual consistency. An edge creation $A_{ij}$ is the two-site
matrix unit that changes two blanks to a mutual pair. Its adjoint
deletes that pair. Write $A=\sum_{ij}A_{ij}$ and let $N$ be the
sum of the $k$ source blank projections. This counts holes. Then
$$
 \begin{aligned}
 B&=(1-t^2N)^{-1/2} A-A^\dagger(1-t^2N)^{-1/2},\\
 H&=N+t\big((1-t^2N)^{1/2}A+A^\dagger(1-t^2N)^{1/2}\big)
                         +t^2\big(S-(N^2+N)/2\big).
 \end{aligned}                                                  \tag{4}
$$
The coefficient sees the smaller number of holes, as required.
In $S$ the moves are the following sums of local matrix units.

* Move one end of a paired edge to an unused vertex of the same
  kind. Both directions and both kinds are included.
* Swap the targets of two paired sources, each unordered source
  pair counted once. Sum over the possible current targets.

Each summand tests and changes only the specified endpoints.
Order a source pair by its actual indices to remove duplication.
All terms preserve consistency. They have well-defined extensions
on the full tensor product, where disjoint supports commute.

Expand the two powers in (4) by the binomial series. The absolute
scalar coefficients are at most one. A power $N^a$ is an ordered
list of $a$ source blank tests with repetitions allowed.
Assign degree $2a$ to a term of $B$, degree $1+2a$ to a creation
or deletion term of $H-N$, and degree two to the remaining moves
and diagonal terms. Each term carries the indicated power of $t$.
Pass to the interaction picture of $N$. A creation or deletion
then acquires only a known unit phase at the sampled time, while
the other terms commute with $N$.

## 2. Counting one nested commutator

Start with a single local term from $B$ and apply successive
commutators with local terms from $H-N$. A new support disjoint
from the union so far gives zero, **before** splitting the new
commutator into its two orders. Keep only attachments meeting
that union, then choose left or right multiplication with the
appropriate sign. This rule also applies to control vertices
from blank projections.

Group the terms by an abstract pattern. Record the term kinds,
degrees, product orders and exactly which vertex occurrences
are equal, separately for sources and targets. Use consecutive
names in order of first appearance. Do not yet specify the
physical indices of these names. Discard zero products. Each
product specifies a full initial matching and a full final
matching on its touched vertices, allowing blanks. In fact
each local term prescribes both sides on its entire support,
and any partner mentioned in a prescription is itself on that
support. At a multiplication the prescriptions on the shared
boundary must agree. All untouched vertices are spectators.

Let $v$ count the touched vertices, and $e_-,e_+$ the numbers
of paired edges at the initial and final boundaries. The sum
over all injective assignments of this pattern has a block with
normalization
$$
                     k^{v-(e_-+e_+)/2}.                        \tag{5}
$$
From the initial matching choose a source index for each initial
edge, retrieving its target from the input, and an independent
index for each initial blank. This gives $k^{v-e_-}$ proposals.
Do the reverse on the output side with $k^{v-e_+}$ proposals.
Require injectivity within each kind, all prescribed pairs,
blanks and index inequalities. Each valid assignment has one
description on each side. The common record consists of the
assignment and the two matchings. Both lists of proposal indices
can be recovered from that record. Route failed proposals to
disjoint flags. Taking the overlap of the two preparations gives
the block with the geometric mean normalization, even if many
assignments produce the same pair of matchings. Sorted joins or
a scan per name cost $\widetilde O(k\,\operatorname{poly}(v+1))$
gates. No free random access is used.

For total degree $j$, the essential inequality is
$$
                      v-(e_-+e_+)/2\le 3/2+j/2.                 \tag{6}
$$
Here is the proof for either side of attachment.

* The initial edge contributes $2-1/2$. Each extra blank test
  adds at most one vertex and costs two degrees.
* An attached creation sharing an endpoint adds at most one
  vertex and one edge on the outer boundary. An attached
  deletion touching an occupied vertex must also touch its
  already specified partner, so adds no vertices and removes
  one edge there. Either increases the exponent by at most
  $1/2$. Reversing the side of attachment exchanges these cases.
  If only a blank test touches the old support, an isolated
  edge costs $3/2$ but at most $a-1$ of the $a$ tests add vertices.
* A move of one endpoint that shares the occupied edge has at
  most one new vertex. If it shares only the blank, two new
  vertices enter as a pair. An exchange of two occupied edges
  touching one has at most one new pair. Each new pair adds
  two vertices but increases the sum of boundary edge counts
  by two, since the old product was identity on that pair and
  the move preserves edge count. The increase is at most one.
* A diagonal term of degree two has at most two blank tests
  and shares at least one vertex, hence costs at most one.

This proves (6) for every surviving pattern. In particular, each
extra degree in the conjugation costs a factor $\sqrt{k}\,t$ up
to counting overhead. Charging a separately normalized sum of
all edge additions at every step would pay $k^{3/2}t$.

## 3. Why the truncated expansion is both accurate and cheap

Take $J=\lceil C_1 L\rceil$ for a sufficiently large constant
relative to the desired local error exponent. First truncate
the binomial powers of (4) at $a=J$. Since $\|t^2N\|\le k/p$
and $\|A\|\le k^{3/2}$ by the row and column degrees, the two
operator errors are $O(k^{3/2}(k/p)^{J+1}/(1-k/p))$. The truncated
$H$ is Hermitian. Duhamel's inequality bounds the induced error
in (3) by the $B$ error plus twice $|\tau|$ times the $H$ error
times the norm of the truncated $B$. This is below $\delta$ for
the stated threshold and sufficiently large constants.

For the truncated problem let $V(s)=e^{-isN}(H-N)e^{isN}$.
In the interaction picture the propagator on operators
$\mathcal U(b,a)$ has generator
$\mathcal L_s(X)=i[V(s),X]$ and preserves operator norm.
For $\tau\ge0$ iterate
$$
  \mathcal U(\tau,0)=I+\int_0^\tau
                       \mathcal U(\tau,s)\mathcal L_s\,ds .
$$
Negative times use the opposite generator at reversed times.
After $J$ full orders, the remainder on $B$ is an integral
over $0<s_1<\cdots<s_{J+1}<\tau$ of
$$
       \mathcal U(\tau,s_{J+1})\mathcal L_{s_{J+1}}
                                 \cdots\mathcal L_{s_1}(B).
$$
Only the nested commutators need a bound, since the remaining
exact propagation is on the **outside**. This avoids an
exponential in the norm of the full interaction. Restore the
outer $N$ conjugation at the end.

For all terms up to and including this remainder the total
degree is $O(J^2)$. At degree $j$ the number of abstract
descriptions is at most $(C_2 J)^{C_2(j+1)}$ for an absolute
$C_2$. There are $O(j+1)$ term, vertex, equality, direction
and multiplication-order fields with $O(\log(J+2))$ bits each.
This bound includes all degree compositions, repetitions and
commutator signs. A padded code using these fields with a
unique canonical description per term suffices. The time
simplex at commutator order $l\le j$ has volume
$|\tau|^l/l!\le(1+|\tau|)^j$. By (5) and (6), at each $j$
the operator norm and the absolute block normalization of the
summed patterns are bounded by
$$
 k^{3/2}(C_3 J)^{C_3}
             \left((C_3 J)^{C_3}\sqrt{k/p}\right)^j .            \tag{7}
$$
For the remainder this just bounds the norm, since we never
implement its outer propagator. Choose $C$ so the ratio is
at most $1/4$. The remainder has degree at least $J+1$, so
the geometric tail is $O(\delta)$ after increasing $C_1$.
One may also discard all full-order terms of total degree
above $J$. This proof takes a finite Taylor remainder before
using (7). It does not assert convergence of an infinite
series with a growing pattern count.

## 4. Coherent implementation

Use the degree majorant in (7) as preparation weights, with
a geometric ratio $1/4$. At each degree prepare the uniform
padded description, checking the canonical form, the support
intersections and the boundary constraints reversibly. Reject
invalid fields. A description can be processed by comparing all
pairs of its vertices and composing its matrix units. Its size
and the processing cost are polynomial in $J$. The register
does not list the possible descriptions.

For order $l$ prepare $l$ independent uniform times, sort a copy
and attach the interaction phases. This gives the normalized
ordered integral. Multiply by the simplex volume, the product
of binomial and other scalar coefficients, $t^j$, the signs and
the block normalization (5). Divide by the chosen weight per
description, using a controlled rotation with the appropriate
phase. The bounds above can be chosen with uniform padded code
counts and the maximal weight per code, so the ratio is at most
one. Equivalently pad each pattern to $k^{3/2+j/2}$ and use
the crude common time bound $(1+|\tau|)^j$. Encode the pattern
by the two preparations of §2 and reverse the description and
time preparations. Only the clean block is used. A Hermitian
part can be taken after multiplying the filtered block by $i$.

The interaction phase frequencies have absolute value at most
one per term. Replacing each sample by a grid point within
$\Delta$ changes the product of phases by at most $l\Delta$,
since sorting is a contraction in maximum distance. Thus a
grid of polynomial size in $k,1/\delta$ suffices by (7), with
logarithmic register length. All scalars have short product
descriptions. Even separate numerator and denominator arithmetic
needs only polynomially many bits in $J,\log(p+1)$ plus precision.
Values at $t=0$ use zero for positive degrees. The implementation
works with coherent $t,\tau$ and the same fixed normalization.
Together these steps prove the block bound of §1, and therefore
(1) and (2).

## 5. Limit and checks

At $p$ comparable to $k$ the ratio in (7) need not be small.
Neither local cancellation nor the single-edge implementation
alone controls that regime. Beyond the sign sector the ordinary
degrees of freedom on a matching would also have to be retained.

The [reference checks](../../../tests/test_merge_local_flow.py)
compare (4) and the low-degree interaction expansion with direct
matrix evolution, and enumerate boundary patterns of elementary
moves to test the increments in (6). They also check the radial
recurrence below. The practical constants of the coherent series
remain unpriced.

## 6. How far must the outer circuit move?

The remaining factor $k^{3/2}/\sqrt p$ in the **number of
queries** has a matching obstruction in a model where each
operation changes only a few edges. This applies even if the
copy signs are chosen differently. For $k\le p\le k^3$, write
$w=k^{3/2}/\sqrt p$. On a single input rank there is a unit
vector with a constant probability of moving at least $c w$
ranks under the ideal gate, for some absolute $c>0$.
Consequently a circuit supported on changes of at most $b$
edges per layer needs $\Omega(w/b)$ layers for sufficiently
small constant error. This does not charge a scan per layer.
The separate [half-swap obstruction](merge-exchange.md)
uses two equal but unknown input shapes in a different sector.

Here is a proof. Work after parity twist. In the uniform vector
of rank $r=\lfloor k/2\rfloor$, both marked actions are trivial.
Its destination is the unique radial column of spectral degree
$r$, up to phase. Write $q$ for output rank and $n=p+k$. The
[radial difference operator](merge-hahn.md#1-a-one-particle-scattering-identity)
on functions of $q$ is
$$
 \mathcal D f(q)=(k-q)^2(f(q+1)-f(q))
                    +q(p-k+q)(f(q-1)-f(q)).
$$
The weights are proportional to $\binom kq\binom p{k-q}$.
Let $P_j$ be the monic degree-$j$ eigenpolynomial. For falling
products $f_j(q)=(q)_j$ one has
$$
 \mathcal D f_j=-j(n-j+1) f_j + j(k-j+1)^2 f_{j-1}.
$$
This follows by direct differencing, or by using the leading
coefficient, the zeros at $0,\ldots,j-2$ and the value at $j-1$.
Thus the next two coefficients in the falling basis are
$$
 u_j=-\frac{j(k-j+1)^2}{n-2j+2},\qquad
 v_j=-\frac{u_j(j-1)(k-j+2)^2}{2(n-2j+3)}.
$$
Use zero for coefficients below degree zero.

The matrix $Q$ of multiplication by $q$ in the orthonormal
polynomial basis is tridiagonal by self-adjointness. For the
interior indices needed here,
$$
 \begin{aligned}
 Q_{jj}&= j+u_j-u_{j+1},\\
 Q_{j-1,j}^2&=
 \frac{j(n-j+2)(k-j+1)^2(p-j+1)^2}
 {(n-2j+3)(n-2j+2)^2(n-2j+1)} .
 \end{aligned}                                                  \tag{8}
$$
Indeed in the monic recurrence the subdiagonal coefficient is
$(j-1-Q_{jj})u_j+v_j-v_{j+1}$, using $q f_j=f_{j+1}+j f_j$.
This equals the squared orthonormal off-diagonal by symmetry.
Substitution gives (8).

At $j=r+O(1)$, the off-diagonal magnitude is $\Theta(w)$.
The diagonal shift $|Q_{jj}-j|$ is $O(k^2/p)=O(w)$ by taking
the displayed first difference. Since $w\ge1$, the first two
steps of the tridiagonal recurrence give
$$
  \mathbb E(q-r)^2=\|(Q-rI)|r\rangle\|^2=\Omega(w^2),\qquad
  \mathbb E(q-r)^4=\|(Q-rI)^2|r\rangle\|^2=O(w^4).
$$
The second-moment inequality applied to $(q-r)^2$ proves the
constant probability claim. The support of an initially
rank-$r$ vector stays within $b$ times the depth, proving the
layer bound. The radial column alone also admits the fast
[Hahn change of basis](merge-hahn.md), which can change many
edges at once. The obstruction concerns the choice of allowed
moves.

For the next improvement, the natural target is a simultaneous
change of many disjoint edges, or a way to pay less than a full
scan for each local update. Saving logarithms in the filter
cannot remove this movement requirement.
