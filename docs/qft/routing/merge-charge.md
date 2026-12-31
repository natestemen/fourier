# Solving one signed child of the balanced merge

Take the [two-list scattering gate](frame-tree.md) on $m=a+b$ letters.
Require the second list $B$ to transform under its whole position
group as the trivial ($\sigma=+1$) or sign ($\sigma=-1$) character.
This is an invariant subspace of **every** pulse. There is no
restriction on the first list $A$, on the subset of values in $B$,
or on superpositions of these data. The lists may both have length
$m/2$.

The entire time-ordered product on this sector has an exact
factorization at any $g>0$. In the crystalline regime
$e^{-\pi g}\lesssim\epsilon/m^2$ it has just **one ordinary
signed strip transform** left over when the first list is held
in Young coordinates. Everything else including the charge phases
takes $\widetilde O(m)$ gates for $g=O(\log(m/\epsilon))$.
The converse holds as well in these coordinates. With a physical
first list of polylogarithmic Durfee size the whole product is
quasilinear, even at fixed positive $g$. We also give a separate
fast-forwarding circuit for each individual $X_j$ when **both**
lists carry general small Durfee shapes.

The unrestricted merge requires higher-dimensional second-list
representations. Also, the one ordinary strip for an unrestricted
first shape still costs up to $\widetilde O(m^{3/2})$ in the stream
implementation. The result isolates where that cost lives.

## 1. The identity

In a fixed subset $I$ of labels in $B$, use the normalized signed
sum over their assignments. Standardize $A$ and take its ordinary
Fourier coordinates $(\alpha,P,R)$. The index $R$ is a spectator
because the merge commutes with every permutation of positions
in $A$. For fixed $\alpha,R$ use the following square matrix,
with the [signed Hecke strip convention](../reductions/hecke-hooks.md)
at real parameter $t$,
$$
       U_t:(I,P)\longrightarrow (\mu,Q),\qquad
           \mu/\alpha\text{ a strip of sign }\sigma .
$$
Thus $U_0$ is the [ordinary strip](../induction/batched-induction.md#the-local-rule).
The convention for alternating strips orders the cells by increasing
content. Use $d_g(T)$ and $h(z)=\Im\log\Gamma(1+igz)$ from
[the scattering formula](frame-geometric.md#1-a-two-pulse-target).
Set
$$
 \begin{split}
 H(z)&=h(z+1)+h(z-1)-2h(z),\qquad
 K(z)=\tfrac12(h(z+1)-h(z-1)),\\
 \theta_\alpha(z)&=h(z)+\sum_{p\in\alpha}H(z-p),\\
 \eta_\sigma(\alpha,\mu)&=
   \tfrac12\sum_{d\in D}\theta_\alpha(d)
       -\sigma\sum_{\{d,d'\}\subset D} K(d-d'),\qquad D=\mu/\alpha .
 \end{split}                                                       \tag{1}
$$
Here sums over cells use their contents with multiplicity. The last
sum is over unordered pairs of distinct cells. Its kernel is even.

**Product identity.** In the above coordinates the physical merge is
$$
 \boxed{\quad M_m(g)=
 U_0^\dagger\,
 \operatorname{diag}_{\mu,Q}\!\left[e^{i\eta_\sigma(\alpha,\mu)}d_g(Q)\right]
 U_{-\pi g}\,
 \operatorname{diag}_{I,P}\!\left[\overline{d_g(P)}\right] .\quad}    \tag{2}
$$
In particular the two gamma phases outside the central transformation
do not require the history of intermediate subsets. Equation (2)
includes the reference phases of the high and low ends of every
collision.

## 2. Why the local dynamics have rank one in each charge block

Use the physical binary mask of the two lists and the standardized
first-list coordinates. At value $j$, fix the suffix of labels above
$j$ and the active positions of the two lists. The active positions
carry all labels through $j$. For identical $B$ letters use the
normalized signed basis on the active sublist. Its orientation is
consistent under restriction by separating the low and high labels
in the sorted representative. For $A$ restriction, condition on the
positions of the high letters and use their induced order on the
remaining positions. Equivalently use the ordinary subgroup chain on
the **values** of $A$. Within this chain the suffix of its insertion
tableau and its right index are passive. This follows also by
expanding the Fourier column at fixed higher letters, since a change
of the low assignment acts by low value translations alone.

In these local coordinates let $\lambda$ be the $A$ prefix shape
through $j$, $k$ the current number of $B$ labels through $j$, and
$\nu$ the combined shape **before** $j$ in the ordinary strip
stream. Fix the earlier output tableau. Use $c(\lambda)$ for the
content sum. In the output frame of the current ordinary step
$X_j$ has eigenvalues
$$
          c(\nu)-c(\lambda)-\sigma\binom{k}{2}+x                \tag{3}
$$
where $x$ ranges over possible new contents in $\nu$. Indeed it
is the transposition sum on all active letters less the two child
sums. In the incoming ordinary frame $P_j$ tests the star, a single
column. On the remaining columns labeled by the old $A$ cell $p$,
$X_{j-1}$ has the same expression as (3) with $x$ replaced by $p$.
On the star the replacement is $c=\sigma(k-1)$. Thus the common
scalar in (3) cancels in the scattering problem. When $\lambda$
is not contained in $\nu$ there is a single detour column, $P_j=0$,
and the collision is identity. This includes the case $k=0$.

On the active blocks let $X$ and $Y$ be the strictly interlacing
contents $x$ and $p$ of the filtered ordinary strip. Their
resolvent is
$$
 f(z)=\frac{\prod_{p\in Y}(z-p)}{\prod_{x\in X}(z-x)}
     = f_\lambda(z)\prod_{d\in\nu/\lambda}
                       \frac{z-d}{z-d-\sigma},
 \qquad c=\sum X-\sum Y .
$$
The ordinary star column has coordinates $r_x$ with
$r_x^2=\mathrm{Res}_x f$, after removing the conventional row signs.
The other columns are $r_x/((x-p)s_p)$ with $s_p^2=-f'(p)$,
up to the same row signs and the ordinary signed column signs.
In particular the differential equation is exactly the
[rank-one scattering problem](frame-geometric.md#4-an-exact-rank-one-scattering-calculation)
on translating all $X,Y$ by $-c$. The translation makes the star's
high energy zero without affecting any energy differences.

For clarity, the hypergeometric calculation there through its
equation (10) uses only interlacing, the resolvent and zero centroid.
Writing $\theta(z)=\sum_X h(z-x)-\sum_Y h(z-p)$, the translated
star coefficient has phase $\theta(x)$ and squared modulus
$$
 e^{\pi g(x-c)}
       \frac{\prod_{p\in Y}\sinh(\pi g(x-p))}
            {\prod_{y\in X\setminus x}\sinh(\pi g(x-y))}.
$$
This is the residue weight on $\xi(z)=e^{2\pi gz}$.
Completing the missing gamma factor in (10) using the reflection
formula gives for the other columns, relative to the star, phase
$-\theta(p)$ and the sign of $x-p$. The squared modulus of this
ratio is
$$
 \frac{e^{-2\pi g(x-(p+c)/2)}}{\sinh^2(\pi g(x-p))}
 \frac{\prod_{y\in X}|\sinh(\pi g(y-p))|}
      {\prod_{p'\in Y\setminus p}|\sinh(\pi g(p'-p))|}.
$$
Here the ordinary distance products cancel $s_p^2$ and interlacing
cancels the argument shifts from $\Gamma(iv)=\Gamma(1+iv)/(iv)$.
Expanding $\xi(u)-\xi(v)=2e^{\pi g(u+v)}\sinh(\pi g(u-v))$ gives
exactly the square of the reciprocal-derivative column factor
divided by $(\xi(x)-\xi(p))^2$. The row and column signs removed
above are restored unchanged. This is the warped-content rule for
$U_{-\pi g}$ times the phase
$$
           \theta(x)-[j\text{ in } A]\theta(p).                 \tag{4}
$$
The filtered sets may change at every step. The ordinary incoming
frame for one collision is the preceding outgoing frame. Their
intermediate ordinary transforms therefore cancel, leaving $U_0^\dagger$
at the end of the chronological product.

## 3. Eliminating the phase history

Write $u_s(z)=h(z+s)-h(z)$ for $s=\pm1$. The filtered resolvent gives
$$
  \theta(z)=h(z)+\sum_{p\in\lambda}u_\sigma(z-p)
                       +\sum_{x\in\nu}u_{-\sigma}(z-x).
$$
Use this expression also on detours, where $p=x$ makes (4) vanish.
For any old input cell $p$ and output cell $x$, their contribution
is $u_\sigma(x-p)$ regardless of which cell comes first. Indeed
$-u_{-\sigma}(p-x)=u_\sigma(x-p)$, and on the same step the
input cell is already in $\lambda$. The same-side terms are over
strictly earlier output cells and weakly earlier input cells.
Substitution of $u_s=H/2+sK$ gives the two ordered phases
$\arg d_g(Q)-\arg d_g(P)$. In the remaining sum the odd kernel
$H$ cancels on $\alpha\times\alpha$ and the even kernel $K$
combines by subtraction of the two diagrams. The diagonal terms
of $K$ cancel because the output sum is strict and the input sum
is weak. The remaining angle is precisely (1). This proves (2).

The sums in (1) use the same
[dyadic evaluation](frame-geometric.md#6-extracting-an-ordinary-young-carrier)
as $d_g$. For $K$ take the difference of the two shifted logarithms
instead of the second difference. Restrict interaction lists to the
two specified cell sets, counting unordered pairs once. The analytic
bounds and sorted moment scans are unchanged. The cost is
$\widetilde O(m)$ at polylogarithmic $g$, including inverse precision.

## 4. Compressing the entire deformed half for arbitrary first shapes

Let $q=e^{-\pi g}$. Before the conventional alternating-strip signs,
the crystal rule sends the star to the largest $x$ with sign $+1$
and each $p$ to the next smaller $x$ with sign $-1$. For a block of
dimension $r$, each of these selected entries has squared modulus
at least $(1-q^2)^{2r}$. For the star, compare each gap in its
residue to the larger of its two warped endpoints. In the other
columns the squared entry is
$$
  \prod_{y\ne p}\frac{|\xi(x)-\xi(y)|}{|\xi(p)-\xi(y)|}
  \prod_{z\ne x}\frac{|\xi(p)-\xi(z)|}{|\xi(x)-\xi(z)|},
       \quad y\in Y,\ z\in X .
$$
Replacing every gap by its larger endpoint gives one because $p,x$
are consecutive and have equally many smaller endpoints in the
respective products. Every numerator retains a factor at least
$1-q^2$. Thus each block is within $2rq$ in Frobenius norm of
its signed rule. The total operator error is at most
$2m(m+1)q$ by telescoping the direct sums. At
$q\le\epsilon/(4m(m+1))$ this leaves half the error budget for
arithmetic and synthesis.

Convert the input to a time-ordered stream of old row numbers and
stars. The following two classical maps implement the crystal rule.
Keep $\alpha$ throughout. At the end apply the sign
$$
          (-1)^{n(\mu)-n(\alpha)},\qquad
          n(\lambda)=\sum_r(r-1)\lambda_r .                      \tag{5}
$$

### Positive strip

A star emits row one. An old row $r$ stays in that row if the current
surplus of emitted over old cells there is zero. Otherwise it moves
to $r+1$. Indeed in the latter case the filtered numerator has the
old corner and the next lower denominator is the addable cell of
row $r+1$, since the previous horizontal strip ended in row $r+1$
no farther right than the earlier old row $r$. Every move down
one row contributes one minus sign, proving (5).

For a direct circuit send the sorted star labels to the first row.
In each row match incoming labels greedily to the next unused larger
old label, in increasing order. Send the matched old labels down,
retaining all arrivals and unmatched old labels in this row. Equivalently
scan the merged order with a queue length, incrementing on arrivals,
decrementing at an old label if positive. These are prefix sums
reflected at zero, computable by sorted scans. In reverse, process
rows bottom up. The final $\mu_r-\alpha_r$ entries of row $r$
were unmatched arrivals, since after a failed match no larger
old entry remains. Set them aside and match each returned bump
in decreasing order to the largest remaining smaller entry.
Those matched entries and the set-aside tail are the arrivals.
The chosen smaller entry is exactly the one that displaced that
bump, since no untouched old entry can lie between them.

The first row uses $O(m)$ records. Each later row $r$ has room
for $O(m/(r-1))$ records since arrivals are old cells from row
$r-1$ and each tableau has row length at most $m/r$. Padding to
these public caps costs $O(m\log(2m))$ records over all rows,
with no access oracle.

### Negative strip

Now each row has a surplus bit. A vacancy is a row of surplus zero.
A star emits the least vacancy and fills it. On an old row $r$
take the least vacancy $s\ge r$, emit $s$, fill it and insert the
vacancy $r$. In particular $s=r$ changes nothing. To see this,
a vacant old row is a detour. On a filled old row, the next old
step clears that row in the intermediate difference diagram.
The next lower admissible output is exactly the next vacant row.
It is addable since the intervening rows were filled. A star
likewise takes the first vacancy. With the alternating-strip
convention a move from $r$ to $s>r$ has the ordinary negative
sign and one sign per filled row strictly in between. A star
has one sign per earlier filled row. The signs are respectively
$(-1)^{s-r}$ and $(-1)^{s-1}$, proving (5).

**One subsequence calculation suffices for all vacancies.**
Begin with the sorted list $1,\ldots,m$. At each old request
insert $r$ by replacing the least current entry at least $r$.
For the stars use strictly increasing negative sentinels, one
per star. They remain smaller than all later requests. Thus the
bumped sequence is exactly the output tableau row word. No request
appends, by the vacancy rule and the bound of $m$ on output rows.
Prepend the initial list as input and use a single
[longest-increasing-subsequence row](../reductions/hecke-rsk.md#1-one-row-by-sorted-scans),
breaking equal values by **decreasing** time to realize the weak
comparison. This gives all bump values by a fixed sorting circuit.
There is no succession of indexed searches.

To invert, the final list consists of the negative sentinels and
the rows $r$ with $\mu_r=\alpha_r$. Process the emitted word in
reverse order. Replace the largest list entry at most the emitted
value by that value. The removed entry is the previous request,
since there was no old entry between it and the displaced vacancy.
Negation and reversal of the initial list turn these operations into
the same one-row computation. Any ordered list of $b$ negative
sentinels suffices. They can only return star markers.

Both classical maps and their inverses cost $\widetilde O(m)$
gates by reversible sorting, scans, copying and reversal. In
particular (2) reduces the represented merge to $U_0^\dagger$
with only quasilinear other gates. Conversely the same identity
solved for $U_0^\dagger$ gives that strip map from the represented
merge at the same precision and overhead.

## 5. Physical sectors and fast-forwarding

Suppose the first child has Durfee size at most $d$. In permutation
coordinates, sort and retain the mask, standardize $A$, and remove
the signed uniform state of $B$ by a phase and inverse uniform
preparation. Apply the [promised first-child QFT](../growth/hook-recursion.md)
on $A$ and invert it after (2). Since each prefix has at most $2d$
distinct row lengths and the strip adds at most one to the Durfee
size, both the positive and negative streams fit a compact boundary.
The cost is $\widetilde O(m(d+1)^2)$ at crystal coupling, or
$m\,\mathrm{poly}(d,\log(m/\epsilon))$ for polylogarithmic $g$
using the [warped interlacing circuit](../reductions/hecke-hooks.md)
without taking the crystal limit. The same mask and assignment
operations in reverse use the **output** mask. These bounds hold
on coherent superpositions of all allowed shapes and right indices.

There is a wider sector for a **single** time evolution
$\exp(it X_j)$ at arbitrary specified time. Let the two children
have Durfee caps $d_A,d_B$. Compute the positions occupied by
letters through $j$, compact each list stably and operate on these
low positions only. On each fixed pattern write
$$
             X_j=C_{\rm all}-C_A-C_B ,
$$
where $C$ denotes the transposition sum on the indicated low
positions. The three terms commute. Lower child shapes are
subdiagrams of the original ones by restriction. Conditioning on
the pattern is safe since its projector commutes with the subgroup
permuting those fixed low positions in each child. Every combined
low shape has Durfee size at most $d_A+d_B$. Indeed the two child
shapes fit in $(d_A,d_A)$ and $(d_B,d_B)$ hooks. Each occurs in
a signed word space on the corresponding positive and negative
alphabets. Inducing their product embeds it in the word space
with those alphabets disjoint, giving the stated combined hook
bound by signed Pieri.

For each of the three terms take the promised Fourier transform
of its permutation list, apply the phase of the content sum,
and invert. For child terms standardize the selected values and
retain their sets. The combined term preserves the child sectors
since it commutes with each child action. For coherent sizes start
the hook recursion at public capacity the next power of two above
$m$. Split a live length $l$ into $\lfloor l/2\rfloor,\lceil l/2\rceil$
in two arrays of half the capacity. Lengths are functions of the
retained pattern alone. Mask all scans to valid positions, keep
empty letters and skip calls below length two. Each level still
has total capacity $O(m)$ and the unchanged sorting networks pack
and unpack the children.
The cost is $\widetilde O(m(1+d_A+d_B)^2)$ independent of time
after reducing it modulo $2\pi$ by integrality. It is enough to
supply the reduced time to $O(\epsilon/m^2)$ accuracy. This
includes shapes on which the unshifted norm is quadratic.

Fast-forwarding each generator does not fast-forward the
time-ordered product. The rank-one condition used in (2)
fails in general when several second-child removals and
multiplicity spaces coexist. Extending that factorization is
the open step.

## Checks

The [reference code](../../../experiments/merge_charge.py) compares
(2) to direct integration of the unsplit physical permutation
generator, using independent ordinary induction matrices. The
[tests](../../../tests/test_merge_charge.py) cover every first
shape and both signs for the indicated sizes through $m=4$.
They check the two crystal maps and their inverse through $m=8$
and compare the signs to large-deformation columns through $m=6$.
These are finite matrix checks, with no gate synthesis benchmark.
