# Rounding both ends of a short tail

**Conditional reduction.** In the [restricted preparation for the
Young QFT](collective-reset.md#5-a-sufficient-block-preparation), it
suffices to solve the following smaller family. Both endpoint diagrams
have at most $O(K^{3\gamma})$ corners, and every row length of both
diagrams is a multiple of the same public
$\ell\asymp K^{1-3\gamma}$. The input is still a coherent path of
$O(K^{1-\gamma})$ vertical strips. No restriction is placed on its
intermediate shapes. The [joint recursion](joint-seed.md) now handles
arbitrary paths for fewer than $K^{\gamma/3}$ plateaus by a fixed
power. The [determinant reduction](determinant-seed.md) narrows the
remaining problem, which still needs a faster circuit.

The argument assumes the analytic [physical Bell preparation and
localization](physical-bell.md#5-reversing-a-restricted-preparation)
and [collective reset](collective-reset.md#2-paying-for-one-controlled-block).
The latter uses the unitary-group transforms of
[Schmidhuber and Harrow, §§4 and 6](https://arxiv.org/pdf/2612.37677).
Take $0<\delta\le 1/2$ to be a common fixed saving in the two
subroutines. Fix $0<\gamma<\delta/4$ and let
$b=\lceil K^{1-\gamma}\rceil$. The extra work to reduce an
arbitrary seed of at most $b$ steps to a **single** rounded seed of
at most $3b$ steps is
$$
                       \widetilde O(K^{3-2\gamma}).
$$
Here and below a tilde hides powers of $\log((K+2)/\epsilon)$.
The bound counts bounded-arity gates with clean vector error on
the promised subspace, allowing arbitrary references.

## 1. The seed and concatenation

Use the [physical Bell notation](physical-bell.md#5-reversing-a-restricted-preparation).
Take $q\le K$ columns. For a diagram $\rho$ let
$e_{\rho,H}=G^\dagger|h_V(\rho),H\rangle$ denote a physical copy
of the column irrep $V_\rho$, and write $e_\rho$ for its highest
vector. This vector includes the signed Ferrers phase. One may use
a common width of $K+\ell$ physical rows for the copy by adding
empty rows after its highest V path. For a vertical path
$v:\rho\to\sigma$ with lengths $t_j$ define
$$
   W_v=\bigotimes_j\bigwedge^{t_j}\mathbb C^q,\qquad
   B_v e_{\sigma,H}=G^\dagger|h_V(\rho)v,H\rangle
            \in V_\rho\otimes W_v.
$$
The target for a tail $u:\mu\to\lambda$ is to consume $u$ and
produce $B_u e_\lambda$, keeping $\mu,\lambda$ as controls.
Initially the diagrams fit the $K$ square. Different paths with the
same endpoints give orthogonal copies, with lengths encoded by the
occupations of the corresponding physical rows.

For composable paths $v,w$ we have the exact equality
$$
               B_{vw}=(B_v\otimes I_{W_w})B_w .                \tag{1}
$$
In the inverse grid, undo the rows of $w$ first. This leaves a
superposition of H paths to the shared endpoint. Replacing the
physical highest V prefix there by $B_v$ acts on each of these H
paths by its defining equation. The resulting inverse grid is
exactly the one for $vw$. Empty rows are immaterial. This fixes
the sign in (1) without choosing a new phase for a Pieri map.
All tensor factors stay in their original row order.

## 2. A rounded path with inexpensive ends

Set
$$
 d=\lceil K^{1-2\gamma}\rceil,\qquad
 R=\lceil K/d\rceil,\qquad
 \ell=2^{\lfloor\log_2(b/R)\rfloor}.
$$
Here $R\le b$, $R\ell\le b$ and $\ell\asymp K^{1-3\gamma}$.
Round down on the left and up on the right, with zero padding,
$$
  \theta_i=\ell\lfloor\mu_i/\ell\rfloor,\qquad
  \Lambda_i=\ell\lceil\lambda_i/\ell\rceil .
$$
Both fit a $(K+\ell)$ square and have at most
$\lfloor(K+\ell)/\ell\rfloor$ distinct positive parts.

Construct fixed paths $A:\theta\to\mu$ and
$C:\lambda\to\Lambda$ from the retained controls. In each case
visit consecutive row intervals of size at most $d$ from top to
bottom. In one interval add one box to each unfinished row at
each of $\ell$ steps. Include empty steps. Within the interval
the lengths after $j$ steps are the minimum of the targets and
the initial lengths plus $j$, so they are nonincreasing. Earlier
intervals are already at their targets and later ones are still at
their initial lengths. Thus all steps are legal. Each of $A,C$
has at most $R\ell\le b$ steps. Each factor belonging to one
interval changes only $d$ consecutive rows.

Apply the putative rounded circuit to $A u C$. It outputs
$$
   (B_A\otimes I_{W_u}\otimes I_{W_C})
                    (B_u\otimes I_{W_C}) B_C e_\Lambda .       \tag{2}
$$
All side lengths are $O(K)$, including the empty padding.
The rounded call only needs to work on this subspace with the
prescribed ends. A circuit for all paths with the rounded
endpoints and the displayed size caps also suffices.

## 3. Removing both ends without a probability loss

For a known factor $f:\rho\to\sigma$ in either path, the
[localized construction](physical-bell.md#5-reversing-a-restricted-preparation)
prepares $B_f e_\sigma$ in
$\widetilde O(K^{3-\delta}+Kd^2)$ gates. This extends to
$B_f$ on the whole irrep for the same cost. Reset the column
action on the source, replace $e_\sigma$ by $B_f e_\sigma$,
then undo the matching reset on the target. This works because
$B_f$ is an isometric column intertwiner and the reset acts by
the same matrix units on all copies. The adjoint works on its
image. Apply these adjoints to (2), one factor of $A$ at a time
starting at the left. The result is
$$
                     (B_u\otimes I_{W_C}) B_C e_\Lambda .       \tag{3}
$$

The suffix cannot simply be dropped. For example, the first
factor of $B_C e_\Lambda$ need not be highest in $V_\lambda$.
To remove it, denote the history isometry of a column reset on
$V_\lambda$ by $L_\lambda$. In the ideal highest approximation
the reset sends $x$ to $e_\lambda\otimes L_\lambda x$.
The same reset on the image of $B_u$ sends $B_u x$ to
$B_u e_\lambda\otimes L_\lambda x$ **independently of $u$**.
Use one common reset schedule for both realizations, padding with
vacuum rows as needed. On (3) this gives
$$
      B_u e_\lambda\ \otimes\ z_C,\qquad
      z_C=(L_\lambda\otimes I_{W_C})B_C e_\Lambda .            \tag{4}
$$
This factorization holds on superpositions of paths. In particular
the new history and the $C$ rows can be erased together without
having access to the consumed $u$.

To prepare $z_C$ independently, start with $e_\Lambda$ and apply
the whole-irrep maps of the factors of $C$ from right to left,
using (1). Reset the ordinary $V_\lambda$ factor and erase its
known highest vector. Run this circuit backwards on the second
factor of (4). It cleans both that history and the suffix rows.
All remaining padding and rounded controls can be removed using
the original endpoints. The only surviving state besides the
specified controls is $B_u e_\lambda$ with its original sign.

For a reset with leakage $\zeta$, the highest component of its
history map differs from its isometric polar factor by at most
$1-\sqrt{1-\zeta^2}$, by the
[reset bound](collective-reset.md#1-reset-disjoint-blocks-in-one-layer).
Thus each use of the ideal factorization in (4) costs
$O(\zeta)$ in norm plus implementation error. The polar factor is
only a comparison map. Inverting the physical preparation of $z_C$
uses the forward error on its ideal input, by unitarity. The
whole-irrep construction has the same error estimate by the
intertwining argument. All comparisons are uniform over the
orthogonal path copies and coherent endpoint controls. Dividing
the error by a polynomial in $K$ and telescoping therefore suffices.

## 4. A faster family without the rounded call

There is a direct consequence for paths whose changes move from
one short interval to another. Suppose $u$ has a public partition
into at most $R$ consecutive segments. Within each segment the
changes lie in some interval of at most $d$ rows. The paths can
be arbitrary inside those intervals. Their union can cover every
row, and successive intervals may overlap or occur in either
order. Under the two physical subroutine hypotheses this family
alone costs $\widetilde O(K^{3-2\gamma})$ per seed, **without**
assuming the rounded circuit.

Apply (1) from right to left. At each step reset the current
irrep, consume the next segment by the localized preparation on
its highest vector, and undo the reset. For a superposition of
segments, the local preparation consumes the segment label and
the images are orthogonal. The reset therefore extends it to a
joint isometry with the same cost. The intermediate endpoint
labels are available from the original path. For a segment
$f:\rho\to\sigma$, the sum of the occupations in each column
of $B_f e_\sigma$ is exactly the corresponding part of $\sigma$.
Omit already assembled later factors from these counts. Hence
one can clear the old intermediate header $\sigma$ **before**
undoing the reset, retaining $\rho$ for the next segment. The
reset schedule can use one common cap for all $\sigma$.
No segment label survives. A single strip can change two rows farther than
$d$ apart, so the promise does not cover general paths.

## 5. Cost and scope

The total overhead apart from the single rounded call is
$$
   \widetilde O\left(R(K^{3-\delta}+Kd^2+K^2)\right)
   =\widetilde O(K^{3-\delta+2\gamma}+K^{3-2\gamma})
   =\widetilde O(K^{3-2\gamma}).
$$
The $K^2$ term covers reversible scans of the path and arrays,
including padding and coherent layout. If the rounded cost is
$\widetilde O(K^{2-\sigma} b)$ for some fixed $\sigma>0$,
the [block growth bound](collective-reset.md#5-a-sufficient-block-preparation)
then gives a closed grid in
$\widetilde O(K^{3-\min(\gamma,\sigma)})$ gates. The
[four closed calls](collective-reset.md#4-four-closed-calls-for-arbitrary-old-chains)
and [long and short interval reduction](rounded-target.md)
transfer a fixed saving to the unrestricted Young QFT under
their hypotheses. This argument does not price the rounded call.
In particular, a few corners at both endpoints give no comparable
bound on the corners of an arbitrary intermediate path.

The [finite checks](../../../tests/test_rounded_seed.py) use signed
inverse grids for the original paths, the enlarged paths and the
two fixed ends. They check the copy-independent history in (4),
including its phases, using exact ideal reset maps up to floating
point error. They do not simulate the physical Bell circuit or
implement the missing faster rounded preparation.
