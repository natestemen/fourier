# Tight cuts in dense open growth grids

At a saturated cut one whole northwest rectangle is occupied and
one southeast rectangle has zero [defect](defect-routing.md).
Inside the remaining blocks, different physical rows can be
deleted on the two sides of a cell. The total number of retained
rows across all blocks is linear, even on open grids with many
corners. This gives an explicit circuit bound on a family with
half the hits present. The general half-filled case remains open.

## 1. The bound and its controls

Use the [open grid](open-window.md#1-an-exact-change-of-the-two-boundary-bases)
with $p$ vertical runs of final lengths $h_i$ and $q$ horizontal
runs of final lengths $k_j$. Grid indices $i,j$ increase down and
right. The input consists of the hit matrix $C$ and two chains
$$
 P_0=Q_0=\kappa,\qquad P_p=R,\qquad Q_q=S
$$
of V and H strips respectively. Their old lengths are the final
lengths less the corresponding hit counts. On output we have V
and H chains $S=X_0\to X_p=T$ and $R=Y_0\to Y_q=T$. Write
$\lambda_{ij}$ for a grid vertex, with $\lambda_{i0}=P_i$,
$\lambda_{0j}=Q_j$, $\lambda_{iq}=X_i$, $\lambda_{pj}=Y_j$.
Assume a nonempty sector and $p,q,\ell(R),S_1=O(K)$, so every
vertex has height and width $O(K)$. Set $M=\ell(R)$ and
$N=|S|+\sum h_i=|R|+\sum k_j$.

For $0\le a\le p$, $0\le b\le q$ define
$$
 U_l(a,b)=\min(S_l+a,R_{l-b}),\qquad
 \delta(a,b)=|U(a,b)|-|S|-\sum_{i\le a}h_i+\sum_{j>b}k_j .
$$
Throughout, parts with nonpositive indices are infinite and
missing positive parts are zero. A cut is **tight** if
$\delta(a,b)=0$. Take all tight cuts, or any subchain containing
both endpoints, in the order
$$
 (a_0,b_0)=(0,q),\quad \ldots,\quad (a_m,b_m)=(p,0)
$$
with $a$ nondecreasing and $b$ nonincreasing. Both
endpoints are automatically tight. The degenerate case of no
runs on one axis needs no cells. For $1\le s\le m$ put
$u_s=a_s-a_{s-1}$ and $w_s=b_{s-1}-b_s$. Blocks with
$u_sw_s=0$ pass their boundary through unchanged. At each cut define
$$
 \begin{aligned}
 D_s&=[b_s]\cup
 \{r+b_s:1\le r\le M,\ R_r>S_{r+b_s}+a_s\},\\
 D_s^+&=[b_s]\cup
 \{r+b_s:1\le r\le M,\ R_r\ge S_{r+b_s}+a_s\},\\
 f_s&=|D_{s-1}^+|-|D_s|\qquad (s\ge1).
 \end{aligned}
$$

**Claim.** For a public cap $B\ge\sum_s u_sw_sf_s$, the entire
signed grid and its inverse cost $\widetilde O(K^2+B)$ Clifford+T
gates and $\widetilde O(K^2)$ live qubits. The tilde suppresses
fixed powers of $\log((K+2)/\epsilon)$ for isometry error $\epsilon$.
The cuts can be computed from endpoint shapes and margins,
all unchanged by the transform. Write $J=\{s:u_sw_s>0\}$.
In particular
$$
 \sum_{s\in J} f_s\le q+2M,\qquad
 \mathrm{cost}=\widetilde O(K^2+Kd^2)
 \quad\text{if }\max_{s\in J}(u_s,w_s)\le d.
$$
Thus blocks of side up to $\sqrt K$ are affordable in quasilinear
cost relative to area $K^2$.

## 2. What equality forces

For one cut abbreviate $U=U(a,b)$. On output, $X_a\cap Y_b$
is contained in $U$ by the two strip conditions and $X_a\cup Y_b$
is contained in $T$. Thus
$$
 \delta=|U|-|X_a\cap Y_b|+N-|X_a\cup Y_b|\ge0.
$$
To see why all zeros form one staircase, use $D(a,b)$ for $D_s$
at a general cut. The difference
$$
 \delta(a+1,b)-\delta(a,b)=|D(a,b)|-h_{a+1}
$$
strictly increases with $b$, since $S_{r+b}$ decreases weakly
and $[b]$ gains one row. Thus if $a<a'$ and $b<b'$, the sum
$\delta(a,b)+\delta(a',b')$ strictly exceeds the sum at the two
other corners. Both terms cannot vanish together.

Equality in the containment bound forces both containments to
be equalities. In particular,
the southeast rectangle $i>a,j>b$ has defect
$|T|-|Y_b|-\sum_l(X_{a,l}-Y_{b,l})_+=0$.
By [conservation](defect-routing.md#1-a-conserved-nonnegative-count)
on its reverse sweep, every one of its cells transports both
increment vectors unchanged with sign $+1$. This applies to every
legal intermediate basis state since the remaining sweep is
unitary and every such state has some nonzero continuation.

On input write $\alpha_r=R_r-P_{a,r}$, $\beta_l=S_l-Q_{b,l}$
and $L_r=\max(R_r-a,S_{r+b})$. Let $c_{\rm NW},c_{\rm SE}$ count
hits in $[a]\times[b]$ and its diagonally opposite rectangle.
Using $|U|=|R|+|S|+ab-\sum_r L_r$ and the old lengths gives
$$
 \delta=(ab-c_{\rm NW})+c_{\rm SE}+
       \sum_{l\le b}\beta_l+
       \sum_{r\ge1}(\kappa_r+\alpha_r+\beta_{r+b}-L_r).
$$
All terms are nonnegative by $P_{a,r}\le\kappa_r+a$ and
$Q_{b,r+b}\le\kappa_r$. At equality all northwest hits are one
and all southeast hits zero. Write $A=\{r:R_r>S_{r+b}+a\}$.
Equality also implies

* for $r\in A$, $P_{i,r}=\kappa_r+i$ for $i\le a$ and
  $Q_{b,r+b}=S_{r+b}$,
* for $r\notin A$, $P_{a,r}=R_r$ and
  $Q_{j,r+j}=\kappa_r$ for $j\le b$ by interlacing.

At ties both conclusions hold. Also $Q_{b,l}=S_l$ for $l\le b$.

Every northwest vertex $i\le a,j\le b$ is given by
$$
 \lambda_{ij,l}=\min(Q_{j,l}+i,P_{i,l-j})
 =\begin{cases}
 Q_{j,l}+i & l\le j\ \text{or }l-j\in A,\\
 P_{i,l-j} & \text{otherwise}.
 \end{cases}                                                   \tag{1}
$$
Indeed the two boundary formulas agree with the inputs. In a
cell let $y_l=\lambda_{i,j-1,l}-l$ and
$x_l=\lambda_{i-1,j,l}+1-l$. By induction, an unselected incoming
V row must be $l=r+j-1$ with $r\notin A$ and
$P_{i,r}=P_{i-1,r}$. Hence $y_l=x_{l+1}$ is blocked.
All other finite columns are occupied and the star is occupied.
The entire remaining determinant is taken, so the output selects
all rows except the shifted blocked rows. This proves (1) and
in particular $\lambda_{ab}=U$.

In the [star-last convention](../induction/exterior-lemma.md#2-free-blocked-and-forced-coordinates)
the resulting sign is $(-1)^{t-1}$ where
$t=|P_i|-|P_{i-1}|+j$ is the local outgoing V length.
After blocked pairs are deleted, the full determinant on $t$
rows has this sign. For strict interlacing, continuously take
each finite content up to the next higher pole. This leaves
positive matched entries and the star on the lowest pole,
a cyclic permutation. Forced pairs are the corresponding positive
limits. Equivalently each removed forced pair contributes one
minus sign by the two ordered cofactor positions. Thus the
northwest union over the chain has phase exponent
$$
 \sum_s\left[u_s\binom{b_s}{2}
       +b_s(|P_{a_s}|-|P_{a_{s-1}}|)\right].                    \tag{2}
$$

## 3. Deleting rows inside the active blocks

To the northeast of a tight cut, $i\le a,j\ge b$, every V step
selects all physical rows of $D=[b]\cup(b+A)$, and every H step
avoids them. This holds on the two incoming edges by (1) and the
vanishing $\beta$ entries. In a cell the difference between V
and H increments is unchanged. Its value $1$ in a row forces the
new V increment to be one and H increment zero. Hence
$\lambda_{ij,l}=S_l+i$ for $l\in D$.

The same geometric argument with shapes transposed and the axes
exchanged shows that in the southwest, $i\ge a,j\le b$, every V
step avoids columns $c\le a$ and $c>a$ with
$S'_{c-a}>R'_c+b$. Here primes denote transpose. This uses just
the input equality and strip conditions in the transposed frame,
with (1) on the common northwest rectangle. Consequently
$$
 \lambda_{ij,r+j}=R_r
 \qquad\text{if }1\le r\le M,\quad R_r<S_{r+b}+a .                \tag{3}
$$
Indeed (1) gives this value at $i=a$. Column $c=R_r+1$ is then
forbidden, since either $c\le a$ or $S'_{c-a}\ge r+b>R'_c+b$.

Block $s$ has cells $a_{s-1}<i\le a_s$, $b_s<j\le b_{s-1}$.
At a vertex of this block, including its boundary, keep only
the rows with absolute names in
$$
 \begin{aligned}
 B_s(j)&=\{r+j:1\le r\le M,\ R_r<S_{r+b_{s-1}}+a_{s-1}\},\\
 I_s(j)&=[M+j]\setminus\big(D_s\cup B_s(j)\big).
 \end{aligned}                                                  \tag{4}
$$
Here $B_s(j)$ lists the deleted rows of (3). The two deleted sets
are disjoint by monotonicity of $R,S$ and the cut order.
The retained width is $|I_s(j)|=f_s+j-b_{s-1}$, increasing by
one at each column. In particular $f_s\ge w_s$.
Both $|D_s|$ and $|D_s^+|$ are nonincreasing, so telescoping
over all drops of $|D_s|$ gives
$$
 \sum_{s\in J} f_s\le |D_0|-|D_m|+
   \sum_{s\in J}(|D_{s-1}^+|-|D_{s-1}|)\le q+2M
$$
since for each $r$ the threshold $S_{r+b_{s-1}}+a_{s-1}$ strictly
increases along $s\in J$, giving at most one tie. Refining a
block by an additional tight cut can only lower its charge.
Each smaller block has $f$ at most the original $f$, and their
areas sum to at most the original area. Thus using all the tight
cuts minimizes the stated cap over subchains.

On a cell keep $y_l$ for $l\in I_s(j-1)$ and $x_l$ for
$l\in I_s(j)$. The omitted $D_s$ are occupied pairs $y_l=x_l$.
The omitted $B_s(j-1)$ are unoccupied pairs $y_l=x_{l+1}$,
whose partners are exactly $B_s(j)$. Any extra zero padding
also cancels as blocked pairs. Use the
[one-cell compiler](../induction/local-circuits.md#one-open-cell)
on the remaining lists in their original content order, classifying
any additional ties by content. For incoming and outgoing V
indicators $v,v'$ include the additional phase exponent
$$
 \sum_{l\in I_s(j-1)} v_l\,|\{d\in D_s:d<l\}|
 +\sum_{l\in I_s(j)} v'_l\,|\{d\in D_s:d<l\}|.                    \tag{5}
$$
These are the two cofactor signs for moving the deleted forced
entries to the front in increasing content order. The star is last.
The remaining degree is the incoming retained occupancy plus
the hit. Erase it from the outgoing retained occupancy. The
reduced lists suffice to reconstruct the retained valley or
peak from the respective subsets and neighbors, as in the
original compiler. In particular no copy of a hit survives.
Each cell now costs $\widetilde O(f_s)$ including signs.

## 4. Reversible boundary maps and scheduling

Compute (2) and use (1) only on the staircase boundary of the
northwest union. This consists of the left and top edges of each
block and has $O(K)$ vertices. For the inverse, let $A_s$ denote
$A$ at cut $s$. These sets decrease and $A_m$ is empty. For each
$r\le M$ take the first $s\ge1$ with $r\notin A_s$. Then
$$
 \kappa_r=\lambda_{a_{s-1},b_s,r+b_s}-a_{s-1}.
$$
This follows from (1) at cut $s$ and either $r\in A_{s-1}$ or
$a_{s-1}=0$. On block $s$ recover $P_i$ from its left edge using
(1) at cut $s$, filling $P_{i,r}=\kappa_r+i$ for $r\in A_s$.
Recover $Q_j$ from the top edge by (1) at cut $s-1$, filling
$Q_{j,r+j}=\kappa_r$ for $r\notin A_{s-1}$. The fixed hits can
be restored directly. This inverse clears the input copies.
Deleting the fixed rows in (4) is reversible by the explicit
formulas above. Shared corner vertices are invariant endpoints
of the blocks and any duplicate copies can be erased from them.

After all blocks, restore omitted entries on the outgoing edges.
The southeast union passes the two lists of increments through
unchanged. Prefix sums from $S,R$ reconstruct $X,Y$. Conversely
recover the increments by differencing, then sum along the
outgoing staircase from $R$ to reconstruct the block boundaries.
Both directions inspect only $O(K^2)$ scalar entries.

All ranks in (4), weights in (5), and row requests on the two
staircases can be prepared by [reversible sorted joins](carrier-resources.md#1-uniform-controls-and-reversible-data-access)
on $O(K^2)$ records. In particular only $O(K)$ pairs of a block
and a local column are needed. Computing all tight cuts takes
$\widetilde O(K^2)$ gates. For each $b$, sort the $M$ thresholds
$R_r-S_{r+b}$ and evaluate $\sum L_r$ for all $a$ by prefix sums.
Compact the zeros in increasing $a$, breaking ties by decreasing
$b$. By §2 at most $p+q+1$ survive.

Bypass zero-area blocks. For the remaining blocks round
$u_s,w_s,f_s$ up separately to
powers of two. In a bin with padded dimensions $u,w,f$ allocate
$\lfloor 8B/(uwf)\rfloor$ slots, also capped at
$\lfloor 2(q+2M)/f\rfloor$ using public upper bounds for $q,M$.
This suffices by §3. Pack boundary records, mode indices and hits by
sorting. Run the padded sweeps with inactive cells bypassed and
actual heights and widths treated as controls. Keep the frontier
at the last actual edge during padding, using dummy entries on
inactive runs. The per-slot cost is $\widetilde O(uwf)$ by the
[finite-gate exterior bound](../compiler/exterior-resources.md#1-interface-and-bounds).
Keep only the current $u+w+1$ frontier vertices, the mode lists
at $w+1$ columns and the $uw$ hits. This takes
$\widetilde O((u+w)f)$ qubits per slot since $w\le f$.
The second cap gives $\widetilde O(K^2)$ qubits per bin and
there are only logarithmically many bins per index. Unpack and
clear the schedules from the preserved controls. For $L$ public
padded cell calls take error at most $\epsilon/(1+L)$ per call
on legal inputs, with padding controlled exactly. The isometry
hybrid bound holds through unchanged coherent controls and
arbitrary references.

## 5. A half-filled open family

Let $p=q=K$, with an even divisor $d$ of $K$. Take
$(a_s,b_s)=(sd,K-sd)$. In both margin lists assign
$K-sd+d/2$ to runs $(s-1)d+1,\ldots,sd$. Start with empty
endpoints. The northwest union is full, the southeast union
empty, and each surviving $d$-square has row and column sums
$d/2$. This realizes tight cuts and exactly $K^2/2$ hits.
Choosing a permutation independently inside each $2$-square of a
fixed tiling of each surviving block gives at least $2^{Kd/4}$
legal masks.

For a genuinely open example start at the self-transpose staircase
$\kappa=(2K-1,2K-2,\ldots,1)$. Add one box to each of the first
$K$ rows at every old V step to get $R$, and one to each of the
first $K$ columns at every old H step to get $S=R'$. Increase
every final margin above by $K$. The same masks work. For $r\le K$
we have $R_r-a\ge S_{r+b}$ and the old V steps select row $r$.
For $r>K$ we have $R_r=\kappa_r$ and $Q_{j,r+j}=\kappa_r$.
The input equality of §2 holds at every indicated cut.
All runs now have length $\Theta(K)$ and the ordinary defect
is $K^2/2$. Complementing the whole grid still leaves $K^2/2$
hits. At $d\le\sqrt K$ both families cost $\widetilde O(K^2)$.

In contrast, for empty endpoints and all margins $K/2$ there is
no interior tight cut. Here $\delta=(ab+(K-a)(K-b))/2$,
so this bound alone retains the cubic charge. The unrestricted
QFT exponent is unchanged.

[Small matrix checks](../../../tests/test_partial_dual.py) compare
all signed columns with direct open sweeps and exhibit errors
if the cofactor phase (5) is dropped.
