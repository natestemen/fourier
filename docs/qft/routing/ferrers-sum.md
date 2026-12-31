# Collective isometries for the whole cut

For $h(g)=|I\cap gJ|$ write $H|g\rangle=h(g)|g\rangle$.
Use the [hybrid encoding](ferrers-hits.md#1-the-two-realizations-and-the-edge-test)
$Yb^\lambda_{P,Q}=|\lambda,P,J_-Q\rangle$.

**Proposed bound.** A unitary with initialized-work block
$H/n$ on the hybrid code, including no leakage from the code
in that block, takes $\widetilde O(n)$ gates to precision
$\epsilon$, suppressing powers of $\log((n+2)/\epsilon)$.
For one fixed target value the **full reflection** takes
the same cost, without the scale $n$. This uses the
[collective batching construction](ferrers-batch.md).
The displayed side takes one ordinary induction for all values.
Alternatively §5 attains the optimal scale $\min(|I|,|J|)$
and gives coherent access to $g$ as an in-place permutation.

Section 5 improves the scale to $\min(|I|,|J|)$ and gives
both directions of the in-place address map. For two physical
indices these circuits require no separate display induction.
At balanced cuts, turning the normalized count into parity by
a polynomial still needs linear degree, even with the
[one-sided error allowance](frame-bridge.md#1-the-two-encodings).

## 1. Sum all positions before correcting the word

Take $m=2n$ colors. First use ordinary positive words.
Let $D_i^u$ extract color $i$ at slot $u$ and delete the slot,
giving zero on mismatch. On a color tag and a full word put
$$
  D=\sum_{u,i}|u\rangle\langle i|\otimes D_i^u,\qquad
  G_J=D^\dagger (1_J\otimes I)D=(F^J_{ij})_{i,j=1}^m ,
  \qquad F^J_{ij}=\sum_{u\in J}|i\rangle\langle j|_u .
$$
Write $G,F_{ij}$ for the full set. The polar
$S=(DD^\dagger)^{-1/2}D$ is a coisometry and
$$
              Q_J=S^\dagger (1_J\otimes I)S
                  =G^{-1/2}G_JG^{-1/2}                         \tag{1}
$$
is an orthogonal projection. Use zero inverse on the kernel.
In fact $DD^\dagger$ has diagonal slot blocks $mI$ and each
off-diagonal block is a permutation. Inserting at one slot and
deleting at another determines the inserted color uniquely.
The off-diagonal block matrix has norm at most $n-1$, so the
spectrum is in $[m-n+1,m+n-1]$.

**Cost of (1).** There is a direct unitary block for
$D^\dagger/\sqrt{m+n-1}$. Use the same intermediate record
$(i,\text{full word},u)$ in two preparations.

1. Given slot $u$ and a residual word of counts $\nu$, choose
   color $i$ with probability $(\nu_i+1)/(m+n-1)$ and insert it
   at $u$.
2. Given the tag $i$ and full word, choose a uniform occurrence
   of $i$ as $u$. Use a disjoint flag when there is none.

Use positive square roots in both preparations. Each matching
overlap is $1/\sqrt{m+n-1}$. The preparations and their inverses
use reversible sorting, cumulative counts and a uniform rank.
For the first, group a list consisting of all residual letters
and one of each color. After choosing a uniform rank, erase
the rank within the group by inverse uniform preparation
controlled by its size. The original data can be recovered
from the intermediate record. These operations cost
$\widetilde O(n)$ gates.

The nonzero singular values of the block are at least
$\sqrt{(m-n+1)/(m+n-1)}$. By
[singular vector transformation, Theorem 26](https://arxiv.org/pdf/1806.01838#page=27),
the isometry $S^\dagger$ on the whole slot and residual space
takes only logarithmically many uses of these preparations in
the inverse error. Choose squared precision for the projected
block to control clean norm error. Conjugating the reflection
on the initialized slot subspace $u\in J$ by this isometry's
unitary implementation reflects about $Q_J$, including inputs
in $\ker D$. This uses the full image of the initialized
subspace, so the unitary completion on its complement is immaterial.

## 2. An exact common rotation

Let $\alpha$ be a histogram that is a partition, padded to $m$.
Take any highest word vector $w$ at $\alpha$, so $F_{ab}w=0$
for $a<b$. Pick any removable row $r$, put $\nu=\alpha-e_r$,
$c_i=\alpha_i-i$, and start with $|r\rangle w$. Each tag $i$
will have word histogram $\nu+e_i$. Define
$$
                 A_j=\sum_{i<j}|j\rangle\langle i|\otimes F_{ji}.
$$
For $j=2,\ldots,m$ rotate every right and left singular pair
of $A_j$ through $\arctan(1/\sigma)$ at singular value
$\sigma>0$, from right toward left. Leave the two null spaces
fixed. This defines one unitary $U$ with no read-only copy of
$r$. Write $W_r w=U(|r\rangle w)$.

All steps through $r$ are inactive, including $j=r$ by the
highest-weight equations. For $j>r$ the incoming vector $z$
has
$$
       A_j^\dagger A_j z=(g_j-1)z,\qquad
       g_j=c_r-c_j\ge 1+j-r .                                \tag{2}
$$
Thus on this input the step is exactly
$$
  \exp\left[\frac{\arcsin(1/\sqrt{g_j})}{\sqrt{g_j-1}}
                         (A_j-A_j^\dagger)\right].
$$
The time coefficients sum to $O(\log n)$. For the circuit it
suffices to implement $U$ on the entire tagged highest input,
with inverse on its image. Its extension elsewhere is free.

**Proof.** After step $k\ge r$, with $z_i$ the components and
all $z_i=0$ for $i>k$, the invariants are
$$
 F_{ab}z_i=[i=b]z_a\quad(a<b\le k),\qquad
 F_{ab}z_i=0\quad(a<b,\ b>k),\qquad
 \sum_{i\le k} F_{li}z_i=(k+c_r)z_l\quad(l\le k).
                                                               \tag{3}
$$
At $k=r$ these follow from highest weight and the count
$\alpha_r$. Before step $j$, commute $F_{lj}$ through $F_{ji}$
for $l,i<j$. This gives
$$
         F_{lj}\sum_{i<j} F_{ji}z_i
          =\sum_{i<j}F_{li}z_i-\alpha_j z_l=(g_j-1)z_l ,
$$
proving (2). The old components acquire a factor
$\sqrt{(g_j-1)/g_j}$ and the new one is
$\sum_{i<j}F_{ji}z_i/\sqrt{g_j(g_j-1)}$. The last commutator
proves the new raising equation for $b=j$. For $a<b<j$ the
commutator $[F_{ab},F_{ji}]=-[i=a]F_{jb}$ cancels the action on
$z_i$. Raisings with $b>j$ still annihilate every component.
For $l<j$ the new term in the last equation of (3) is exactly
the updated component $z_l$. For $l=j$ the older terms give
$g_j-1$ times the new component, and $F_{jj}$ contributes
$\alpha_j+1$. This proves (3), in particular
$$
                        GW_r w=(m+c_r) W_r w .                  \tag{4}
$$

**A second way to count the steps.** In the first $k$ colors,
the probability of final tag $j>r$ equals
$g_j^{-1}\prod_{j<l\le k}(1-g_l^{-1})$. The probability of
$r$ is $\prod_{r<l\le k}(1-g_l^{-1})$. One can prepare this
distribution first, recursively prepare through $j-1$ if
$j>r$, then apply the polar of $A_j$ on that branch. The
incoming vector is in its initial space by (2), and the new
tag $j$ clears the saved choice. This is an exact recursion
for a supplied $r$. With unitary completions for the polars,
stopping after $q$ jumps has vector error at most twice the
square root of the probability of more than $q$ jumps.
At every return the choices have orthogonal saved labels
before uncomputing, so squared errors average. The jump count
has the law of a sum of independent Bernoulli variables with
probabilities $1/g_j$, by conditioning on the last success.
Its mean is at most $1+\log m$ and the exponential moment at
one is bounded by $\exp((e-1)(1+\log m))$. Thus
$q=O(\log(m/\epsilon))$ suffices. This is a count of
normalized polar calls with a supplied endpoint. We use the
separate [batching construction](ferrers-batch.md) for the
gate cost and coherent erasure of the endpoint.

## 3. Identifying the deletion including its sign

For ordinary words let $b_r(u)$ on the highest copy bring slot
$u$ stably to last and remove its last tableau box if it is
in row $r$. The output is a highest word of histogram $\nu$.
Write $p=d_\alpha/(n d_\nu)$. Then
$$
                SW_r w=\sqrt p\sum_u |u\rangle b_r(u)w .        \tag{5}
$$

Indeed, the components of $DW_r w$ are highest at $\nu$.
Commuting $F_{ab}$ through deletion subtracts $D_b^u z_a$
from $\sum_iD_i^u F_{ab}z_i$ and (3) gives zero. The row
rotations commute with permutations of the slots. By ordinary
multiplicity-free branching each component must therefore
be proportional to $b_r(u)$ with one scalar for all $u$.
By (4), $SW_r w=DW_r w/\sqrt{m+c_r}$ and has norm $\|w\|$.
Also $\sum_u b_r(u)^\dagger b_r(u)=p^{-1}I$ by symmetry and trace.

To check positivity compare to the bare extraction
$D_r^u$. Summing the inner products of the bare and unnormalized
corrected extractions gives
$\langle w,(GW_r w)_r\rangle>0$ for nonzero $w$, since the
$r$ component retains a positive multiple of $w$. For bare
extraction paired with $b_r(u)$ the sum is positive too, by
the [positive last-color coefficient](ferrers-hits.md#2-what-a-visible-word-color-says-about-the-last-box)
on this prefix. This fixes (5).

For the stable negative column word of shape $\lambda$ take
$\alpha=\lambda'$ and $r$ the column of the removed box.
Before $U$ multiply the word by its sorting sign and the
additional sign $(-1)^{\sum_{a>r}\alpha_a}$. After $S$ multiply
by the residual sorting sign and $(-1)^{n-u}$. Indeed stable
movement to last has global parity $(-1)^{n-u}$ and appending
$r$ to the residual changes sorting parity by the stated
histogram sign. These are precisely the two conversions to
ordinary coordinates and back. The signs after $S$ commute
with the slot test. Denote the signed version of $W_r$,
including its input signs only, by $W^-_r$.

## 4. One induction for all values

For $x$ removable in $\lambda$ set $\mu=\lambda-x$,
$r$ its column, $p_x=d_\lambda/(n d_\mu)$.
Make the isometry
$$
 C|\lambda,P,B\rangle=\sum_{x\in\mathrm{rem}(\lambda)}
        \sqrt{\frac{d_\mu}{d_\lambda}}\,
        |\mu\rangle|\lambda,P\rangle W^-_r B .                 \tag{6}
$$
The probabilities sum to one by branching. They can be
prepared in $\widetilde O(n)$ gates. There are $O(\sqrt n)$
corners and the hook ratios telescope over runs of equal
row lengths and column heights. Each corner takes
$O(\sqrt n)$ such factors. Since the factors are positive,
polylogarithmic precision in $n/\epsilon$ suffices for a
uniformly small relative error, then prepare by cumulative
probabilities. The tag $r$ is initialized from $(\lambda,\mu)$.

Let $U_\mu$ be the [ordinary last induction](../reductions/point-hook.md#1-one-hidden-image-in-full)
from a value $v$ and prefix display to the direct sum of all
successor displays. Put
$P_{\mu,I}=U_\mu(1_I\otimes I)U_\mu^\dagger$. The identity is
$$
  \boxed{\displaystyle
       C^\dagger\left(\bigoplus_\mu P_{\mu,I}\otimes Q_J\right)CY
                            = Y H/n .}                         \tag{7}
$$
There is no final projection onto the code on the left.

To see the normalization, apply $U_\mu^\dagger$ and $S$
after (6), including the harmless output signs. On the
display the $v$ component is a stable move and last-box
removal with coefficient $\sqrt{p_x}$. On the word the $u$
component is (5), also with coefficient $\sqrt{p_x}$.
Their product times the coefficient of (6) is
$\sqrt{p_x/n}$. By the
[edge formula](ferrers-hits.md#1-the-two-realizations-and-the-edge-test)
this gives the isometry
$$
    |g\rangle\longmapsto
      n^{-1/2}\sum_u |g(u),u\rangle\,
                     Y_{n-1}|\operatorname{delete}_u(g)\rangle .
$$

**Why the inverse has no leakage.** At fixed $\mu$ the
images under signed $SW_r$ of all successor highest spaces
are orthogonal. Their preimages have distinct tags before
the common $U$, and $S$ is isometric on their span by (4).
Their dimensions sum to $n d_\mu$, exhausting the slot
times prefix highest space. Thus the inverse on *any* such
slot vector returns precisely the tagged highest spaces,
even after a slot test. At the same time inverse display
processing may return a different successor. Undoing the
tag initialization accepts only the matching column, hence
the matching successor. All accepted outputs are in the code.
The isometry on permutations above now proves (7).

**Gate and error accounting.** Implement the middle projection
by flipping a fresh rejection bit unless both $v\in I$ and
$u\in J$. Reverse the two transforms, then the common word
rotation. Crucially its inverse has $\mu$ but no control by
the new displayed successor. Clear the returned tag against
the displayed successor, keeping a nonzero work value on
mismatch. Invert the down probabilities controlled by the
current display. The initialized-work block is (7). The same
construction in reverse gives its adjoint. The
[time-cut proposal](../induction/time-cuts.md) supplies the
single induction and the
[collective batching construction](ferrers-batch.md) supplies
the common rotation on the tagged highest input, each in
$\widetilde O(n)$ gates. All other steps are in §1 or use
sorting and ordinary arithmetic. A constant number of
operations can use constant shares of $\epsilon$. For an
inverse on the ideal image use
$\|\widetilde U^\dagger Uv-v\|=\|Uv-\widetilde Uv\|$.
Each inverse here acts on its ideal image even when the
rejection bit is set, by the dimension argument. This gives
the required clean norm estimate by telescoping, without any
promise on the approximate circuit's action on errors.

**One value at full strength.** For $I=\{n\}$ use the prefix
of $P$ directly as $\mu$, replace the final box by its tag
$r$, and remove the redundant successor shape. Apply $W^-_r$
using that tag. Now $Q_J$ gives the desired projection with
no down weighting or factor $1/n$. In fact (5) alone gives
the components of $\partial_{nu}$ since the displayed endpoint
already selects the right box. The dimension argument above
guarantees that the inverse on the whole slot times prefix
space restores legal tableaux with no leakage. The reflection
$I-2Q_J$ therefore gives the parity on this singleton in one
conjugation. A stable move handles any other fixed value.

For two physical indices the same proof replaces the display
projection by a second copy of (1), in positive coordinates
with row tags. Initialize both tags from $x$ in (6), clearing
the original shape against $\mu$ and those tags. In the
inverse accept only pairs of tags forming the same addable
box of $\mu$. The same coefficient and code argument apply.

## 5. The whole hidden permutation as a controlled action

There is a stronger access model than (7). Under the same
quasilinear proposals one can apply the unitary
$$
    |u\rangle Y_n|g\rangle\longmapsto |g(u)\rangle Y_n|g\rangle
                                                                 \tag{8}
$$
and its inverse. The address is replaced in place, including
when entangled with the hidden permutation.

The common intermediate register consists of an edge and a
hybrid permutation with that edge removed. There are two
unitaries onto precisely this space.

* Given $v$ and the hybrid permutation, perform the singleton
  construction of §4 forward through the slot exposure. Keep
  $v$. A stable move of $v$ to last on the display costs one
  controlled sweep of adjacent Young actions. The result is
  $|v,u\rangle Y_{n-1}|\operatorname{delete}_u(g)\rangle$
  with $u=g^{-1}(v)$, by (5).
* Given $u$ instead, move it to last on the physical word.
  Use the [last-box separation](ferrers-batch.md) at fixed
  histogram $\alpha=\lambda'$ to separate the column $r$ and
  its residual highest word. Use the two sorting parities and
  histogram sign of §3 for this last-slot operation. The pair
  $(\lambda,r)$ determines $\mu$ and conversely the pair
  $(\lambda,\mu)$ determines $r$. Clear $r$ and apply
  $U_\mu^\dagger$ to the display. The coefficient of the
  double removal is now $\sqrt{p_x}$ from the display alone.
  The edge formula again gives
  $|v,u\rangle Y_{n-1}|\operatorname{delete}_u(g)\rangle$,
  this time with $v=g(u)$.

Both maps are onto since any pair of endpoints and any residual
permutation reconstruct exactly one original permutation.
Running the second followed by the inverse of the first
therefore proves (8), including clean inversion on the ideal
image. The matching of slot and value phases matters here.

**No tableau induction on two physical words.** In the
[two-word encoding](ferrers-hits.md#1-the-two-realizations-and-the-edge-test)
replace the display by a positive row word. For a supplied value
move its site to last on the row word and separate the actual
last row by the inverse append operation. This gives the residual
row word and determines the column for the signed operation (5)
on the other bank. For a supplied position do the signed last-box
separation and use positive (5) on the row bank. In both cases
relabel the box between its row and column while the old and
new shapes are available. With the prefix shape retained, an
addable row or column alone determines the successor, so clear
the successor before (5). There is one factor $\sqrt{p_x}$
in either route. Thus (8) holds with $Y$ replaced by $E$.
Both directions use only the two word sweeps, the constant-gap
polar and routing. They do not require conversion of either word
to a standard tableau.

For the count there is a shorter route. Prepare $v$ uniformly
on a nonempty $I$, use only the first exposure, flag rejection
if $u\notin J$, and reverse. The initialized-work block on
the code is **$H/|I|$** and the circuit uses no ordinary
induction. The second exposure similarly gives $H/|J|$.
Choosing the smaller set attains the optimal normalization for
the unshifted positive count, since $\max_g h(g)=\min(|I|,|J|)$.
An empty set gives zero directly. More generally the first
exposure tests arbitrary efficiently computable edge weights
of magnitude at most one against any efficiently preparable
distribution of values.

In particular, writing $b=\min(|I|,|J|)>0$, this is a
quasilinear **simulation** of $e^{itH}$ for
$b|t|=\mathrm{polylog}((n+2)/\epsilon)$. Use the Taylor
and amplification construction of the
[row circuit](ferrers-star.md#1-extracting-a-row-from-an-ordered-sweep)
for $O(1+b|t|)$ segments. A fixed angle on a balanced cut
falls outside that bound.

These accesses keep the hybrid code as a coherent control.
Applying the sign test to each value independently still takes
a linear number of calls for a balanced cut. The
[shape displacement bound](ferrers-norm.md#5-parity-itself-travels-almost-the-maximum-number-of-boxes)
also rules out sublinear polynomial degree in the normalized
count at fixed error below one, even on the trivial shape.

The same obstruction applies to arbitrary uses of (8) as a
query, with arbitrary interleaved work gates acting only on
address and auxiliary registers. Starting in the trivial
shape, after $d$ queries in either direction every work
component is a polynomial of degree at most $d$ in the
indicators $[g(u)=v]$, times the uniform input amplitude.
Each monomial of degree $l$ names at most $l$ distinct values.
Left permutations fixing all the named values preserve it, so
a conjugate of $S_{n-l}$ fixes it. By branching its shapes
have first row at least $n-l$. Thus inequality (11) of the
linked bound gives $d\ge (n-1)/2-O(\sqrt n)$ for fixed
error below one at the odd balanced cut. This permits any
coherent choices of address. Fusing the internal operations
across calls or acting on the hybrid data directly lies
outside this query argument.

## 6. Checks

The [dense reference](../../../experiments/ferrers_sum.py)
and [tests](../../../tests/test_ferrers_sum.py) verify (7)
and the singleton identity on all permutation columns through
$n=5$. They also check the opposite last-box rotation on all
signed input branches through that size. For (8) they
compare the two independent exposures against literal edge
deletion, for every position of every permutation through
five letters. For two physical words they compare the two
last-endpoint exposures to literal deletion using the signed
cell enumeration, again through five letters. The full
Frobenius errors in hybrid coordinates at five letters for the
alternating value cut and first two slots, and for the last
value and first two slots, were respectively $4.4\cdot10^{-15}$
and $1.5\cdot10^{-14}$.

There is a failure already at $n=2$. Retain $r$ and use the
fixed scalar times of (2) on the entire word space, including
when undoing a branch after the cut with a possibly different
$r$. Both compressed answers are right. For $I=\{2\}$ and
$J=\{1\}$ the full Frobenius errors of (7) and the singleton
identity are about $0.126$ and $0.251$. The common rotation
avoids this error. These checks use dense singular value
decompositions and provide no bound on the cost of the rotations.
