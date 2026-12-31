# A unitary rotation on the normalized histogram representatives

There is an exact factorization of the [normalized kernel](color-kernel.md#3-the-normalized-problem-on-representatives)
into a rotation and a residual basis change per color. The rotation
extracts **all the hits of one color at once**. It includes the
binomial factors, acts directly on representatives, and uses no
small postselection probability. In a tableau basis its raising
block on the invariant space only contracts two pairs of shared
steps. The reverse block requires a projection. The residual
basis change acts on the subspace with zero remaining hits of this
color.

This is a unitary identity. A bounded-arity circuit implementing the
rotation and the basis change fast enough for positive $\tau$ remains
open. In particular, time $\pi/2$ under the generator below does
not by itself give a constant gate count.

## 1. Extracting a whole partial matching

For a common anchor $\mu$ let
$$
 \mathcal H_r=\bigoplus_{\lambda:\ |\lambda|-|\mu|=r}
       [\lambda/\mu]_V\otimes[\lambda/\mu]_H .
$$
Let $G_r$ be the forward open grid on these $r$ slots per side, with
both exteriors $\mu$. Its input is a partial matching and the two old
paths. An empty matching will be called unmarked. Define a linear map
$A_r:\mathcal H_r\longrightarrow\mathcal H_{r-1}$ on standard paths.
It is zero unless the last two added boxes, one per path, agree.
In the matching case delete both, multiplying by
$$
     \alpha_\rho(x)=\sqrt{\frac{d_{\rho+x}}{(|\rho|+1)d_\rho}},
     \qquad \lambda=\rho+x .
 \tag{1}
$$
Here $d_\rho$ is the Specht dimension. This is a coisometry by
branching. Moreover $A_r^\dagger$ is exactly insertion of the
final direct edge in the $G$ coordinates. The forward grid passes
the marked endpoints to the final cell, where the marked column
is (1). By the [cut action](../hexagon/grid.tex) we may choose any
V and H positions by moving them to the ends, preserving the order
of the other positions. Denote the resulting removal by $A_{ij}$.

Start with $m$ slots on each side. Take the direct sum over partial
matchings $F$ of transferred edges. Place $\mathcal H_{m-|F|}$ on the
unused names. Define
$$
 L\,|F;\psi\rangle =
       \sum_{i,j\ \mathrm{unused}}
       |F\cup\{(i,j)\}; A_{ij}\psi\rangle .
 \tag{2}
$$
The generator is defined by the one-box formula and permutations
alone. To prove what it does, temporarily apply $G_{m-|F|}^\dagger$
in each summand. A basis label now consists of the two old paths,
a total partial matching $E$, and a subset $F\subseteq E$. On that
fiber of fixed $E$ and old paths, (2) becomes
$$
               \sum_{e\in E}|1\rangle\langle 0|_e .
$$
Indeed an edge with endpoints $i,j$ can be removed from the residual
matching with coefficient one if it is present, and otherwise the
contraction gives zero. Flat steps are dropped with the endpoints.
All the different bits commute. Hence
$$
               \mathcal R=\exp\!\big(\tfrac\pi2(L-L^\dagger)\big)
 \tag{3}
$$
moves the empty transferred subset to the full subset with positive
sign, independently of its size. The Hermitian generator
$i(L-L^\dagger)$ has integer spectrum in $[-m,m]$.

The proof used the grids to identify the action. On returning to
the original coordinates after (3), the transferred edges are
explicit and the rest is in the **forward unmarked subspace**
$G_{m-|E|}|\varnothing,\mathrm{old}\rangle$. The old paths still
need to be recovered. The rotation does not do this last change
of basis.

## 2. Both actions remove the edge labels from the generator

Adjoin straight reference representations $[\beta]$ on V and
$[\alpha]$ on H. Take invariants for the V and H actions on the
references and the respective slots in (2). At $t$ transferred
edges choose the canonical representative with $r=m-t$ active
slots followed by $t$ identity edges. Its orbit has size
$$
                  N_{m,t}=\binom mt^2 t! .
$$
The normalized representative is the coefficient there multiplied
by $\sqrt{N_{m,t}}$. It belongs to the invariant space $\mathcal I_t$
in $[\beta]\otimes[\alpha]\otimes\mathcal H_r$ for the following
three groups.

* The first $S_r$ acts on the active V references and V path.
* The second $S_r$ acts on the active H references and H path.
* A diagonal $S_t$ acts on the two marked reference suffixes.

These are exactly the stabilizer factors. Any such vector extends
to a unique invariant on the whole orbit by equivariance and the
factor $1/\sqrt{N_{m,t}}$. Denote orthogonal projection onto
$\mathcal I_t$ by $P_t$. The generator between consecutive normalized
representatives is
$$
 \boxed{\displaystyle
     L_t = r\sqrt{t+1}\ P_{t+1}(I\otimes A_r)P_t .}
 \tag{4}
$$
To see this, fix the canonical target. Any one of its $t+1$ edges
could have just been transferred. Adding the edge in position $r$
contributes $I\otimes A_r$ on the source. Relabeling the marked
suffix in both references gives the other contributions, since
the active names are fixed. Their average is projection to the
new diagonal invariants. The two active symmetries already hold
by restriction. Normalizing multiplies the sum by
$\sqrt{N_{m,t+1}/N_{m,t}}=r/\sqrt{t+1}$. This proves (4).

The tridiagonal skew-Hermitian matrix with raising blocks (4) and
reverse blocks $-L_t^\dagger$ is the restriction of (3)'s generator.
It simultaneously includes every count, without selecting a set of
marked positions. On a fiber of $s$ hits the norm of the raising
block from $t$ is $\sqrt{(s-t)(t+1)}$ by the incidence matrix of
$t$-subsets and $(t+1)$-subsets. Its row and column sums give the
upper bound, attained by uniform vectors on the fiber. In particular
$\|L_t\|\le\sqrt{r(t+1)}$ on our invariant subspace.

## 3. Two shared steps suffice in the forward direction

Read both straight tableaux with slot order reversed. The $t$ marked
positions now form a common prefix. Diagonal invariance means this
prefix has the same shape $\nu$ on both sides and carries the line
$$
                  d_\nu^{-1/2}\sum_T |T,T\rangle .
$$
Factor out the line, retaining $\nu$ and both straight suffix paths.
In these coordinates the forward action of (4) on an invariant input
does the following.

1. Delete the common **last** box on the two paths from $\mu$ with
   coefficient (1). Unequal last boxes give zero.
2. Require the same **first** addition $\nu\to\nu+y$ in the two
   remaining straight paths. Consume both steps with coefficient
   $\sqrt{d_\nu/d_{\nu+y}}$.
3. Multiply by $r\sqrt{t+1}$.

Indeed the overlap of the old diagonal line extended by the two
steps with the new diagonal line is precisely the coefficient in
step 2, by counting its $d_\nu$ summands. The surviving two active
groups still fix the output. This is why the forward formula does
not require an explicit average in the path basis.

On unrestricted paths steps 1 and 2 together form a coisometry $C_t$.
For step 2 use $\sum_{\nu\nearrow\omega}d_\nu=d_\omega$.
Consequently the forward rule has compressed norm at most $1/\sqrt r$
before step 3 on the invariant subspace, even though $\|C_t\|=1$
when the target is nonempty. The adjoint for the rotation requires
projecting $C_t^\dagger$ back to the old active invariants. After
inserting the two pairs of steps the surviving $S_{r-1}$ symmetries
still hold, so averaging the $r$ coset positions independently on V
and H suffices. Omitting this restoration can give leakage of norm one
already at $\mu=\beta=\alpha=(2,1)$ and $t=0$.
Indeed $\dim\mathcal I_0=10$. In the outer product of two $(2,1)$
shapes the multiplicity is two at $(3,2,1)$ and one at each of
$(4,2),(4,1,1),(3,3),(3,1,1,1),(2,2,2),(2,2,1,1)$ by the LR rule.
For $\mathcal I_1$ each straight reference restricts to the regular
representation of $S_2$, so $\dim\mathcal I_1=\dim\mathcal H_2=14$
by enumerating the two-step path pairs. The unrestricted $C_0^\dagger$
is isometric, hence some unit vector from this larger space maps
perpendicularly to $\mathcal I_0$.

## 4. A normalized factorization through every color

For $\mu\ne\varnothing$ define $B_{\mu,r}$ to be $G_r^\dagger$
followed by restriction to the empty partial matching and then the
[rotated reversal](joint-seed.md#1-reversing-the-two-paths-together)
to paths from $\mu^*$. It is a partial isometry with initial space
the forward unmarked subspace. In particular there is no loss on
the residual outputs of (3). Its entries can alternatively be
specified entirely through one permutation per choice of boundary
shapes. Write $n=|\mu|$, $v,h:\mu\to\lambda$ and $a,c:\kappa\to\mu$
where $|\kappa|=n-r$. Then
$$
 \langle a^*,c^*|B_{\mu,r}|v,h\rangle
 =
 \sqrt{\frac{d_\lambda d_\kappa(n!)^2}
 {d_\mu^2(n-r)!(n+r)!}}\,
 \langle c\,v|S_r|a\,h\rangle .
 \tag{5}
$$
Here $S_r$ swaps the two consecutive blocks of $r$ letters in
$[\lambda/\kappa]$. This is the [block-swap calculation](color-kernel.md#4-a-formula-for-the-matrices-using-just-block-swaps)
with no direct hits, leaving both old chains open. For $r>n$ this
subspace has dimension zero. Formula (5) is a realignment of matrix
entries. A circuit acting by $S_r$ in the ordinary order still needs
a means to implement the realignment.

Start with the normalized V and H copy encodings of $I,J$ in the
[kernel construction](color-kernel.md#3-the-normalized-problem-on-representatives).
The H encoding uses the unique shortest reference embedding, which
can be extracted from its known reading line. Apply (3) in the
representative spaces of §2. Retain the count $t$, apply (5) on
the remaining $r$ paths, reverse the remaining active slot list
on both references and repeat on anchor $\mu^*$. For an empty
anchor (3) transfers every remaining edge and there are no paths
left to convert. At each stage the two straight references retain
their original sizes. The earlier color groups are spectators.
To use §3 one can place the current slots first in reverse order
by a straight action while carrying along the spectator positions.

This gives a factorization into unitaries and partial isometries
on their exact initial spaces. It can be extended to a unitary
with padding. If $z$ is the histogram, the canonical positions are
exactly the ones in the kernel formula, since each step transfers
a suffix then reverses the rest. The normalization telescopes as
$$
   \prod_j \sqrt{N_{m-\sum_{i<j}z_i,z_j}}
      =\frac{m!}{\sqrt{\prod_j z_j!}}=\sqrt{m! L_z}.
$$
The initial two reference lines supply $1/\sqrt{d_\beta d_\alpha}$.
The resulting straight-index matrix at $z$ is therefore
$$
       \sqrt{\frac{m!L_z}{d_\beta d_\alpha}}\,I^T K_{c_z}J .
$$
Contracting against $UV^T/\sqrt{d_\nu}$, or doing the paired
[copy transfer](color-kernel.md#removing-the-remaining-indices-inside-each-color),
gives exactly (5a) of that note, with its phases.

## 5. Gate cost and checks

The factorization removes an explicit hit-set sum and the product
attenuation of the [two-interval construction](colored-jm.md#6-a-whole-rectangle-component-from-two-interval-products).
It does not price a fast implementation of (3) or (5). Even the
local coisometry from §3 with the projectors has immediate block
normalization $r\sqrt{t+1}$ in (4), as large as order $m^{3/2}$,
and there can be many colors. The small number of alternating
steps in the mathematical factorization does not bound the cost
of simulating a step. No positive $\tau$ follows here.

The [reference](../../../experiments/color_pulse.py) exponentiates
the restricted tridiagonal matrices and uses (5) on the residual
sectors. The [tests](../../../tests/test_color_pulse.py) compare
every normalized histogram block against the independent kernel
recursion, including all ten input invariants for $\mu=\beta=\alpha=(2,1)$.
They also check integer spectra, the two shared-step contractions
on each invariant space and a case of adjoint leakage. The dense
matrices are for verification only.

~~~sh
.venv/bin/python -m pytest -q tests/test_color_pulse.py tests/test_color_kernel.py
~~~
