# A linear number of multipole translations for interlacing masses

This is the weight computation for the [three-logarithm bound](three-logs.md).
Given the two sorted strictly interlacing lists in the
[manuscript](../hexagon/grid.tex), use $K\ge1$ for the order cap, $d\ge1$
for the unsigned coordinate width after translation, and $b\ge1$ for
relative accuracy bits. Write $L=2+d+\lceil\log_2(2K)\rceil+b$.
The proposed uniform reversible circuit produces all **squared** weights
within relative error $2^{-b}$ in $O(KL^3)$ gates. It uses at most
$O(KL^3)$ temporary bits and preserves the input. There is no bound on
area or density. Either list may be empty in the allowed geometries.

The [integer reference](../../../experiments/compressed_masses.py)
evaluates the formulas below. The gate argument uses fixed-capacity
networks and fast integer multiplication. Python uses dictionaries,
native integer products and only the occupied boxes.

## 1. Count interactions before computing moments

Merge the $m\le 2K$ finite sites, with charges $e_x=-1$, $e_y=1$.
At $t$ the desired log weight is
$$
 -e_t\sum_{s\ne t} e_s\log |t-s|.
$$
Use natural logs. Neighboring sites at distance one contribute zero.
For every other pair take the coarsest dyadic width $w=2^h$ at
which their boxes are nonadjacent. Their parents are adjacent, so
the target box index minus the source box index is $j=\pm2,\pm3$.
Conversely, every occupied pair of such boxes with adjacent parents
is used. This is the [paper's separation rule](../hexagon/circuits.tex).

**Counting lemma.** For $m>0$ there are at most $4(m-1)$ unordered
interactions, independent of $d$.

At one refinement let $A$ and $A'$ count adjacent occupied pairs
before and after, and $r$ the number of branching parents. Write
$c_i=1+u_i$ for the number of occupied children of occupied parent $i$.
Children of a common parent contribute exactly $r$ adjacencies.
All others come from adjacent parents. The number of new interactions is
$$
 \sum_{i\sim j} c_i c_j -(A'-r)
 \le A-A'+4r,
$$
where the sum is unordered. Indeed
$c_i c_j\le 1+\tfrac32(u_i+u_j)$ and each parent has at most
two neighbors. Sum from the single root down to unit width. The
adjacency terms telescope and $\sum r=m-1$.

Keep the root, all leaves, all branching vertices and both ends of
each interaction. This leaves at most $10m$ vertices. Join each to
its nearest retained ancestor. All omitted edges are on unary chains
with no interactions. In particular, a sparse point near a dyadic
boundary can have arbitrarily many successive adjacent ancestors
without paying for any of their translations. Empty input uses a
fully masked schedule.

## 2. Three operations on vectors

For box $B=[iw,(i+1)w)$ let $c_B=(2i+1)w-1$ be twice its midpoint
on the integer grid, and $u_B(t)=(2t-c_B)/w$. Thus $|u_B|<1$ and
a leaf has coordinate zero. Retain orders $0,\ldots,p$, where
$$
 p=b+2d+\operatorname{bitlength}(2K)+12,\qquad f=8p,\qquad S=2^f.
$$
In particular $p\ge 16$. Use $f$ fractional bits throughout.

**Upward.** Store moments $M_i(B)=\sum_{s\in B}e_s u_B(s)^i$.
A leaf has only the charge at degree zero. For parent $B$ and
retained child $C$ put
$$
 \delta=(c_C-c_B)/w_B,\qquad \rho=w_C/w_B .
$$
Since $u_B=\delta+\rho u_C$ and $|\delta|+\rho\le1$, each
child contributes $TM(C)$ with
$$
 T_{ki}=\binom{k}{i}\delta^{k-i}\rho^i,\qquad 0\le i\le k\le p .
$$
Sum the contributions. The row absolute sums of $T$ are at most one.

**Across.** Put $c=2j$, let $u$ be the local coordinate of the source
and $v$ that of the target. Expand the kernel **by total degree**,
$$
 \log|t-s|=\log(w|j|)+
 \sum_{h=1}^p \frac{(-1)^{h+1}(v-u)^h}{h c^h}+R,\qquad
 |R|\le 2^{-p}.
$$
Indeed $|(v-u)/c|\le1/2$. The contribution to target coefficient $k$ is
$$
 [k=0] M_0 \log(w|j|)+
 \frac{(-1)^{k+1}}{k!c^k}
 \sum_{\substack{i+k\le p\\i+k>0}}
 (i+k-1)!\frac{M_i}{i!c^i}.
$$
Apply this in both directions, once per unordered interaction.
The map from moments in maximum norm to coefficients in sum norm
has norm at most $d+3$, by summing absolute binomial terms at each
degree. The constant term uses $\log(w|j|)=h\log 2+\log|j|$ for
$w=2^h$.

**Downward.** Accumulate all incoming coefficient vectors at each
vertex. Add the parent's local polynomial in the child's coordinate
by $T^\top$ on coefficients. This does not increase their sum norm
and needs no new truncation in degree. The leaf constant, multiplied
by $-e_t$, is the desired log up to truncation and rounding.

## 3. One packed product per translation

This uses the reduction of polynomial work to multiplication,
as in [fast Taylor shifts](https://arxiv.org/abs/1304.8069).
Here explicit integer factors let us charge a bit circuit without a
real-arithmetic assumption.

Let $F_i=i!$ and $F=p!$. Compute $\Delta_i$ approximating
$S\delta^i$ by starting at $S$ and repeatedly multiplying by the
signed dyadic $\delta$ and flooring. Set $R_i=\lfloor S\rho^i\rfloor$.
A large shift gives zero. Both arrays cost $O(L^3)$ gates with school
products, masks and variable shifts. Use the following ordinary
convolutions on stored integers, including the common scaling by $S$
on vector entries. The notation $[a_i]_i$ means coefficients in order
from zero to $p$, and “rev” reverses that list. Floor each indicated
output once.

* Upward, convolve $[M_i R_i(F/F_i)]_i$ and
  $[\Delta_i(F/F_i)]_i$. Multiply entry $k$ by $F_k/(FS)^2$.
* Downward, convolve $\operatorname{rev}([a_iF_i]_i)$ with
  $[\Delta_i(F/F_i)]_i$. Multiply entry $p-i$ by $R_i/(F_iFS^2)$.
* Across, put $H=F\,12^p$. Convolve
  $\operatorname{rev}([M_i H/(F_i c^i)]_i)$ and
  $[0,0!,1!,\ldots,(p-1)!]$. Multiply entry $p+k$ by
  $(-1)^{k+1}/(H F_k c^k)$. Add the log term separately. All input
  factors are integral since $|c|=4$ or $6$.

The packed words are temporary. Each coefficient of either input
or the convolution fits $O(L\log(2L))$ bits, including signs,
factorials, powers and a guard for $p+1$ summands. Take radix $2^r$
more than twice the maximum absolute convolution bound. Evaluate
both integer polynomials there, multiply and recover balanced digits.
For a circuit, pack positive and negative parts separately and subtract.
To decode, split into radix digits with sign extension and propagate
one carry from low to high, subtracting the radix whenever the digit
including carry reaches half the radix. This avoids a long shift
of the whole product per coefficient.

For clarity, three-way Toom multiplication is enough. Split an $s$-bit
input into three limbs, view them as a quadratic, evaluate at
$0,1,-1,2,\infty$, multiply the five pairs, interpolate and recombine.
Interpolation is a fixed rational linear map with exact small divisions.
The recurrence is $5T(\lceil s/3\rceil+O(1))+O(s)$, so the Boolean
size is $O(s^{\log_3 5})$. Save the Boolean history once, copy and
reverse the entire calculation. Reversing separately at each recursive
level inside this recurrence would invalidate that bound. For
$s=O(L^2\log(2L))$, $2\log_3 5<3$ absorbs the logarithm. Each
remaining per-coefficient multiplication or division by a public
constant also fits the total. For positive divisor $a$ and
$0\le x<2^r$, multiply by $\lfloor 2^r/a\rfloor$ and shift by $r$.
The quotient is at most one low, corrected by a product and comparison.
Handle signs for floor division, and use a constant list of alternatives
for $j$. Thus the entire translation costs $O(L^3)$ gates. Final
stored vectors use only $O(L^2)$ bits.

## 4. Error and exponentiation

Put $u=2^{-f}$. Each normalized power error is at most $pu$ for
$\delta$, at most $u$ for $\rho$. Consequently either translation
matrix has error at most
$(p+1)(2p+1)2^p u\le 2^{-6p}=:\tau$ in its respective induced
norm. This follows by a product difference and $|\Delta_i/S|\le1$.
Final coefficient floors contribute at most $(p+1)u$ in either
norm. For the two public logs the integer reference truncates the
series $2\operatorname{atanh}((j-1)/(j+1))$ after $r$ terms at $r$
fractional bits with $r=f+\operatorname{bitlength}(f+1)+5$.
The ratio is at most $1/2$, so summing all term floors and the
geometric tail before the last floor gives error below $2u$.

Here are explicit bounds on the accumulation. Exact moments have
maximum norm at most the number of descendant leaves. Every edge
introduces at most that number times $\tau$ plus $(p+1)u$ on
the exact input. At most $d$ more translations amplify this by at
most $(1+\tau)^d<2$. Summing over leaf paths and at most $10m$
edges gives error at most $2(dm\tau+10m(p+1)u)<2^{-4p}$.
Each interaction adds sum-norm error at most
$$
 E=(d+3)2^{-4p}+2(d+1)(m+1)u+2(p+1)u .
$$
On one downward path there are at most $4(d+1)$ incoming
interactions. The ideal accumulated sum norm is at most $m(d+3)$,
since for a given descendant target the represented source sets
are disjoint. Thus the leaf arithmetic error is at most
$2[4(d+1)E+d(m(d+3)\tau+(p+1)u)]<2^{-2p}$.
These loose inequalities use $d\le p$, $m<2^p$ and $p\ge16$.
The log error including the series tail is at most
$m2^{-p}+2^{-2p}$. No accuracy is required relative to a
possibly vanishing signed moment.

By interlacing the true squared masses are in
$[2^{-2d},2^{2d}]$ as in the manuscript. For the approximate log
$z$ this implies $|z|\le p$. Set $h=\operatorname{bitlength}(p)+1$.
Evaluate $\exp(z/2^h)$ by the recurrence
$y\leftarrow 1+zy/(i2^h)$ from $y=1$, $i=p,\ldots,1$,
flooring at $f$ fractional bits each time. Then square $h$ times
at the same precision. The series argument has magnitude at most
$1/2$, so the initial absolute error is at most
$2u+2^{-p}/(p+1)!$ by contraction and the tail. For an explicit
relative estimate, the initial log error is at most four times this
amount. Each square doubles it and adds at most $2^{2d+3}u$ since
the ideal intermediates are at least $2^{-2d}/2$ and accumulated
log error stays below $1/4$. This last assertion follows inductively
from $2^h\le4p$ and the same geometric sum. The resulting log error,
including the multipole error, is below $2^{-b-3}$. Finally floor
to $b+2d+2$ fractional bits. The floor costs at most $2^{-b-2}$
relative to the true mass, giving strictly positive integers and
relative error below $2^{-b}$. The $O(p)$ school products and
short divisions on $O(L)$-bit words cost $O(L^3)$ per site.

## 5. Fixed layouts for a coherent tree

First form $O(K(d+1))$ **scalar** records by listing the ancestor
at each level for each site. Sort, deduplicate, mark splits by
sibling presence and query the four possible partners by a sorted
join. Test parent adjacency. Compact marked vertices and pairs
to the public bounds $20K$ and $8K$, with empty slots masked.
Only then attach vectors. Throughout, a constant number of sorts on
$s$ records of $a$ bits takes $O(sa\log(2s))$ gates by the
[uniform sorting argument](three-logs.md#sorting-and-routing).
Thus preparing the structure costs $O(KL^3)$ gates.

Order the retained intervals for an upward postorder by increasing
right endpoint, descendants first on ties. Each leaf pushes a vector.
An internal node pops its one or two child vectors, translates, sums
and pushes the result. Emit a copy under the node name for the
interaction pass. Child counts and nearest retained parent names can
first be computed by an interval traversal. Sort opening and closing
events by coordinate, closings before openings at a common boundary,
outer openings first and inner closings first. The top at an opening
is its parent. A stack of $O(d+1)$ slots suffices for either pass,
since the tree is binary and each level has at most one pending
sibling on the current path. Scan the whole stack for each operation,
including masked operations. This costs $O(L^3)$ per vertex even for
a stack of $O(L^2)$-bit vectors.

Gather source moments by name for both directions of the interaction
list. Compute local coefficients, sum by target and join to the
opening and closing sequence. This is a constant number of sorts and
scans on $O(K)$ vector records. In the downward traversal read the
parent from the stack at an opening, translate and add, then push.
Pop at the matching close. Collect leaf values and return by original
index. This uses $O(KL^3)$ gates, including all access. Bound the
reversible tape by the gate count. Copy out only the final masses
and reverse, and later erase the masses from the unchanged sites.
The construction works on superpositions because the generator
depends only on capacities and precision. Arithmetic uses total
fixed-width extensions outside the promise.

[Tests](../../../tests/test_compressed_masses.py) check the unique
interaction cover, compression bounds, signed convolution, both
directions of translation, all four offsets and agreement with exact
product ratios. To reproduce, run

```sh
.venv/bin/python -m pytest -q tests/test_compressed_masses.py
```
