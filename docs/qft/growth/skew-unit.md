# A local skew matrix unit from separated clusters

This supplies a heralded block for [the Young-subgroup extension, (1)](young-subgroup-extension.md#1-the-block-law-and-its-full-multiplicity-vector).
Keep the $r$ actual cells of $\nu/\mu$ as controls, with coordinates at
most $n$. Let $G=S_r$, let $D$ be their real skew Young representation,
and write $d=d_\alpha$, $c=c_{\mu\alpha}^{\nu}$. Matrix entries use the
first tableau as row, the second as column. We construct the success
block
$$
 |\alpha,P,Q\rangle\ \longmapsto\
 \frac{\operatorname{vec}M_{\alpha,P,Q}}{\sqrt{dt}},\qquad
 M_{\alpha,P,Q}=\frac d{r!}\sum_{g\in G}
                              \rho_\alpha(g)_{P,Q}\,D(g).       \tag{1}
$$
Here $t$ is a product of local skew dimensions specified below.
The success amplitude is $\sqrt{c/(dt)}$ on each normalized output,
and the block is zero if $c=0$. Computing or estimating $c$ is unnecessary.
The circuit costs $\operatorname{poly}(r,\log(2n/\epsilon))$ gates
at clean operator error $\epsilon$ for the block, with its adjoint
available. The cost does not include amplification of this success
factor. All later changes of coordinates in this note have constant
singular gap or are isometries.

## 1. An induced model with the same legal orders

Sort cells by content. Cut across gaps of size at least $8r^2$,
or any larger threshold. Denote the resulting clusters by $C_i$,
of sizes $r_i$. Cells from different clusters are incomparable. Indeed
two comparable cells contain their whole intervening rectangle in
the skew diagram, hence are connected by a sequence of content
differences of absolute value one. Thus a legal order is exactly
a shuffle of the internal legal orders. Put
$$
 H=\prod_i S_{r_i},\quad h=|H|,\quad
 \tau=\bigotimes_i D_{C_i},\quad t=\dim\tau,\qquad
 f^{\nu/\mu}= \frac{r!}{h}\,t .
$$
Use consecutive intervals for $H$ in the stated cluster order.
The coset representative $s$ for $sH$ sends each such interval
in increasing order to the labels of its cluster. The induced
representation $B=\operatorname{Ind}_H^G \tau$ has basis $(s,v)$
with $v$ an internal order in each cluster. If $a s=s' h_0$,
the action sends $|s,v\rangle$ to $|s'\rangle\tau(h_0)|v\rangle$.

In the common legal-order basis the actions of an adjacent generator
agree exactly if the two labels are from one cluster. For distinct
clusters $B$ swaps them with coefficient $+1$. The true Young block
has diagonal entries $\pm1/\Delta$ and off-diagonal entry
$\sqrt{1-1/\Delta^2}$, where $|\Delta|\ge8r^2$. Its norm difference
from that swap is at most $2/|\Delta|$. Telescope along at most
$r(r-1)/2$ adjacent generators to get $\|D(g)-B(g)\|\le1/8$.
Consequently
$$
                  A=\frac1{r!}\sum_{g\in G}D(g)B(g)^\dagger
$$
satisfies $D(a)A=AB(a)$ and $\|A-I\|\le1/8$. Its real orthogonal
polar factor $U=A(A^\dagger A)^{-1/2}$ intertwines the two actions
exactly. Uniform permutations, controlled actions and inverse uniform
preparation block-encode $A$. [Singular vector transformation,
Theorem 26](https://arxiv.org/pdf/1806.01838#page=27) at a constant
cutoff gives $U$ with logarithmic dependence on inverse error.
Use squared compressed tolerance to account for leakage. This is
one average of close unitaries, regardless of the number of copies.

## 2. Project only once and keep its full output

On $V=[\alpha]\otimes\tau$ let
$$
       \Pi=\frac1h\sum_{u\in H}\rho_\alpha(u)\otimes\tau(u).
$$
By Frobenius reciprocity its rank is $c$. Prepare the positive Bell
state of $V$ in its indicated basis by preparing one uniform index
and copying the basis records. Apply $\Pi$ to the first half by
preparing uniform $u$, applying the controlled product action, and
testing for zero after inverse uniform preparation. The success
component, for any **real** orthonormal basis $\xi_l$ of $V^H$, is
$$
                   \frac1{\sqrt{dt}}\sum_{l=1}^c
                                      |\xi_l\rangle|\xi_l\rangle .       \tag{2}
$$
Both halves are invariant. The projector is a genuine block with
a retained success flag. There is no measurement or division by $c$.

For $\xi=\sum_i |i\rangle v_i\in V^H$, where $i$ runs over the
standard tableaux of $\alpha$, use the map
$$
 J_P\xi=\sqrt{dh/r!}\sum_{s\in G/H}|s\rangle
                      \sum_i \rho_\alpha(s)_{P,i} v_i .        \tag{3}
$$
To implement it, apply $F_r^\dagger$ on $(\alpha,P,i)$. Write its
permutation $g=s u$ with $u\in H$. The coefficient before splitting
is $\sqrt{d/r!}\sum_i \rho_\alpha(su)_{P,i}v_i$. Invariance gives
$$
             \sum_i \rho_\alpha(u)_{j,i}v_i=\tau(u)^{-1}v_j .
$$
Apply $\tau(u)$, then remove the independent uniform $u$ by inverse
preparation. This proves (3) with its orientation and normalization.
It is an isometry jointly on $P$ and the invariant factor, also across
different $\alpha$, since the construction uses a unitary inverse
Fourier transform and clears only a fixed register. Left multiplication
before splitting is precisely the induced action after splitting.
In particular
$$
             B(a)J_P\xi=\sum_K \rho_\alpha(a)_{K,P}J_K\xi .
$$
Apply this procedure to both halves of (2), using $P$ on the first
and $Q$ on the second. Convert shuffle records to actual orders
and apply $U$ to each. For each $l$ the map
$|P\rangle\mapsto UJ_P\xi_l$ is one real Young copy of $\alpha$,
and all $c$ copies occur orthogonally. Thus the resulting sum of pairs
is exactly (1), by real matrix-coefficient orthogonality. Using
the same real frame on both sides cancels every change of copy basis,
including signs. Transposing just one matrix coefficient would instead
exchange $P,Q$.

The two inverse Fourier calls can consume the actual $P,Q$ and two
basis copies of $\alpha$. A retained duplicate of any of the three
labels can also be erased after success. For the first output factor
append uniform $g$, apply $D(g)$ and then $F_r$ on its label. On a
Young copy with input $P$ this appends $\alpha$ and $P$ as the shape
and **second** tableau of the Fourier output, with its first tableau
entangled with the moved carrier. XOR the redundant labels and run
the readout backwards. The second output factor gives $Q$ in exactly
the same manner. These operations are controlled on success and do
not require a basis for the residual copies.

## 3. Cost on small records

Every choice above is coherent in the diagram, the labels and any
legal input order used to list the cells. Sort to one canonical cell
list and retain the original order as an external control if needed.
The induced shuffle uses ordinary permutations of the labels, with
no sign for swapping different clusters. Within a cluster use the
**original** contents, including the forced eigenvalues $+1$ and
$-1$ for neighboring cells in the same row and column respectively.
Consequently changing which legal order was used to describe the
endpoint cannot change the sign or phase of (1).

Each cluster is a union of edge-connected components. They occupy
disjoint rows and columns in northeast-to-southwest order. For counting
only, delete empty rows and columns to represent the cluster as a skew
diagram of at most $r$ rows and columns. These deletions preserve
the order relations. The same holds after any fixed legal prefix.
For a remaining skew shape $\beta/\gamma$ of size $a$ the count is
$$
             a!\det[1/(\beta_i-\gamma_j-i+j)!]_{ij},
$$
with negative factorial reciprocals set to zero, by the
[noncrossing path argument](tableau-characteristics.md#4-localization-at-earlier-sizes).
Factorials have arguments at most $2r$. Clearing denominators and
fraction-free elimination use polynomially many bits and operations,
including exact pivot tests. Counts of completions in a fixed cell
order give rank and unrank by trying each possible next cell. Thus
uniform legal orders, their paired states and erasure of a positive
uniform order conditional on the endpoint all cost polynomially many
gates in $r,\log(2n/\epsilon)$. The straight $\alpha$ case is included.
For $t$ multiply the individual counts, with $t\le r!$.

All permutations can be generated by factorial digits and acted on by
adjacent generators in polynomial cost. The controlled Young rotation
on an allowed pair uses the two physical contents and an order bit.
For a forbidden pair use its exact scalar sign. Computing stable cosets,
orders, shapes and inverses by scans of the $r$ cells suffices.
An ordinary polynomial-size $F_r$ circuit on the local group is enough,
for example [streamed subgroup induction](../induction/batched-induction.md).
There is no $F_n$ call on the ambient size. Use padded local arrays,
exact integer comparisons for all discrete choices, and reversible
arithmetic and synthesized rotations at an inverse-polynomial share of
the desired tolerance in the physical circuit length. The constant-gap
polar calls include the same accuracy allocation on their adjoints.
The resulting estimates are uniform on the legal direct sum of controls.

The [dense checks](../../../tests/test_skew_unit.py) compare the two actions,
the real polar intertwiner, (3), and the complete heralded matrix
against the direct skew group sum, including zero-copy and repeated-copy
examples. The reference uses enumeration only for validation.
