# Coherent little groups in the wreath product transform

The recent [QFT toolbox, Theorem 8.1 and Table 4](https://arxiv.org/pdf/2608.28573#page=59)
gives $nC_F(\epsilon/(2n))+\widetilde O(n^3+n^2 L_F)$ gates
for $F\wr S_n$. The little group is a product of symmetric groups
whose **sizes are in superposition**. Replacing only a fixed list of
symmetric transforms would miss that issue.

Here is a transfer of the [three-logarithm proposal](../compiler/three-logs.md).
Use a one-line permutation and the base group's own encoding. Suppose
a clean base transform of cost $C_F(\eta)$ exposes comparable
irrep names and two separate index words, all of width at most $w$
each. Include adapters in $C_F$ if necessary. Use $w\ge1$, for example
$O(1+L_F)$ for compact ordinal names and indices in the toolbox.
For clean operator error $\epsilon$ put
$D=2+\lceil\log_2(n+1)\rceil+\lceil\log_2(1/\epsilon)\rceil$.
The induced basis below has a proposed circuit of cost
$$
 n C_F(\epsilon/(2n))+
 O\!\left(n^{3/2}D^3+n(w+D)\log(2n)\right).
$$
The same construction using the unmodified working manuscript gives
$D^5$ instead of $D^3$ on the first overhead term. It uses the
base gate model plus reversible logic and Clifford+$T$ gates.
The output uses stable transversal permutations and explicit Young
tableaux. No relative-path or disjoint-cycle encoding is required.

For instance $F=S_m$ with the project's explicit labels gives
$\widetilde O(nm^{3/2}+n^{3/2})$ gates. The base width here is
$O(m\log(2m))$. For sites with pairwise distinct base
irreps the stabilizer is trivial. More generally a promise that
every label occurs at most $B$ times **after** the base transforms
reduces the first overhead term to $O(n\sqrt B\,D^3)$.
The unrestricted case includes a single run of size $n$.

## Coefficients and invertible routing

Use $(\pi\cdot z)_a=z_{\pi^{-1}(a)}$ and the multiplication
$(f,\pi)(g,\tau)=(f(\pi\cdot g),\pi\tau)$.
After the $n$ base transforms write $\lambda$ for the list of base
irreps, $i_0,j_0$ for their two matrix indices and $\sigma$ for
the names sorted in decreasing order. Let $L$ and $R$ be the stable
permutations sending $\sigma$ respectively to $\lambda$ and
$\pi^{-1}\cdot\lambda$. Let $H$ permute positions inside equal runs.
Form
$$
 h=L^{-1}\pi R\in H,\qquad
 i=L^{-1}\cdot i_0,\qquad j=h^{-1}\cdot(L^{-1}\cdot j_0).
$$
The inverse recovers $\pi=LhR^{-1}$, $\lambda=L\cdot\sigma$,
$i_0=L\cdot i$, $j_0=L\cdot(h\cdot j)$. Therefore all the old
labels, including the input permutation, can be erased **before**
transforming $h$. Subsequent routing uses only $\sigma$ and lengths
derived from it. In particular no copy of $h$ is needed after it
mixes. All these permutations, including inversion and composition,
are sorts or joins on a constant number of banks of $n$ records.
Moving a $w$-bit index uses controlled swaps of the whole word.

To check the order of the right index, put
$\rho_\sigma=\bigotimes_a\rho_{\sigma_a}$ and let $P_h$ permute
tensor factors by $h$. On the row and column transversals $L,R$
the induced representation has block
$$
 [\rho_\sigma(L^{-1}\cdot f)P_h]_{i,j}
 \ \rho_\nu(h)_{P,Q},
 \qquad \nu\in\widehat H .
$$
Other blocks vanish unless $L^{-1}\pi R\in H$. The base matrix
product gives the first factor precisely because its sorted column
index equals $h\cdot j$. The second factor comes from the product
of Young transforms. The irrep dimension is
$\left[S_n:H\right]\,\left(\prod_a d_{\sigma_a}\right)d_\nu$. Divide by $|F|^n n!$
and take the square root to obtain the product of the base and
little-group normalizations. This proves the full two-index formula,
including the orientation of $P_h$. Use these matrix conventions
throughout if a base transform has complex coefficients.

## One bucket at a time

Group the nonempty runs of $\sigma$ by their least dyadic upper
bound $p$. A public schedule reserves
$$
 c_p=\left\lfloor\frac{n}{\lfloor p/2\rfloor+1}\right\rfloor
$$
slots at scale $p$, each of capacity $p$. This includes $c_1=n$.
The last scale is at most $2n$ or $2B$ under the promise. There are
at most $c_p$ runs because each has length strictly above
$\lfloor p/2\rfloor$. Moreover $pc_p\le2n$.

At each scale gather all the selected runs from their original
positions by a stable sort, using their block number within the bucket
and their within-block rank. Convert $h$ to local coordinates by
subtracting each original run's start. Add fixed-point suffixes and
size-zero dummies. Each slot runs the same capacity-$p$ Fourier
circuit on the retained actual size. Erase fixed padding and return
the new tableau records by the same layout, leaving all other runs
unchanged. The current scale of a run, its start and its length can
all be uncomputed from $\sigma$. A fixed mixed-format bank suffices
because at each stage $\sigma$ determines which runs are transformed.
This uses $O(nD^2)$ routing gates per scale. Wide base names and
indices need move only in the initial routing. Store the boundaries
of equal runs once for the remaining sorts.

There are $\sum_p c_p=O(n)$ slots, so clean accuracy
$\epsilon/(2\sum_p c_p)$ per slot suffices. Since
$$
 \sum_p c_p p^{3/2}\le 2n\sum_p\sqrt p=O(n\sqrt n)
$$
by a geometric sum, the extra routing over all scales fits the
claimed overhead. Reuse scratch between slots. The costs apply in
direct sum over all label lists. For diamond tolerance $\epsilon$
use half that clean tolerance.

[Routing checks](../../../tests/test_wreath_routing.py) exercise the
[small reference](../../../experiments/wreath_routing.py). They check
the exact indexing and numerical representation convention. They
include the full 72-dimensional transform of $S_3\wr S_2$ and
multiplication by generators on every irrep.
