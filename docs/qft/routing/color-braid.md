# A four-site test for unitary two-site scattering

The positive [two-square filters](color-polar.md#4-the-two-square-filters)
multiply to the success Gram matrix for every reduced order of the
crossings. Replacing each by a two-site unitary dilation and retaining
all the other occupancies is tempting. On the balanced $t=1$ family,
already **four sites rule out this Yang–Baxter construction**. The
obstruction uses the first color count, even if one only requires
the correct final subspace and allows an arbitrary input basis.

## 1. Precise model

Use the [fermionic coordinates](color-rank.md#1-exact-multiplicity-space)
with four particles and four sites in geometric order. A site has
vacuum, spin up, spin down and double occupancy. The initial subspace
has one particle per site and total spin zero. Its dimension is two.
The desired isometry is the [normalized histogram transformation](color-kernel.md#3-the-normalized-problem-on-representatives)
with $\beta=(2,2)$ and $\alpha=(4)$, in the exterior coordinates.
Site 1 carries the first color. The other sites correspond to the
other squares, in geometric order after undoing the turns.

In restored site names use each pair once. Assume a unitary at every
crossing, commuting with total number and spin $SU(2)$ on those sites.
No auxiliary systems pass between gates. When both sites are singly
occupied, let $T_{ij}$ be the block for remaining singly occupied.
Assume the local success Gram is the corresponding two-square filter.
On the two spins this says
$$
 T_{ij}T_{ij}^\dagger=F_{ij}=I-p_{ij}P_{ij},
 \qquad p_{ij}=\frac{2}{2(j-i)+1}\qquad(i<j),
$$
where $P_{ij}$ projects to the spin singlet. Indeed the transposition
in the exterior convention is minus the spin swap, so the singlet
has the attenuated eigenvalue. A triplet cannot leak, since the
other two states at particle number two are singlets. By Schur's
lemma, after removal of an overall phase we have
$$
       T_{ij}=I+(a_{ij}-1)P_{ij},\qquad |a_{ij}|^2=1-p_{ij}.
$$
All complex phases and all completions on the remaining sectors are
allowed. The argument needs the local Gram assumption only for
$12,13,14$.

Consider the valid reduced order $12,13,14,23,24,34$. The argument
also covers any later order on the last three sites. A Yang–Baxter
family giving order-independent output must work in particular in
this order.

## 2. What the actual transform requires

Let $B$ be the actual first-pass component with exactly one hit,
including reversal of the surviving paths. In the two-dimensional
multiplicity space,
$$
                     \operatorname{Tr} B^\dagger B=4/5.          \tag{1}
$$
Here and below traces are unnormalized. For the uniform input on
that space the probability is $2/5$.

To prove (1), take the [equal-count block](color-tree.md#2-an-invertible-block-of-the-actual-descent)
$A_4$ with singleton V and the shortest H line. It factors as $S B$,
where $S$ applies the three-site equal-count block to the remaining
names, separately for each choice of the first hit. Indeed at one
hit the remaining H strip has full width three and turning gives
the same staircase one size down. This uses normalized H run labels.
The residual block is square and invertible. These equivariant maps
restrict to the corresponding multiplicity matrices. On the output
with all sites single, the pair-filter rule gives
$$
       A_4 A_4^\dagger=F_{34}F_{24}F_{23}F_{14}F_{13}F_{12},
       \qquad S S^\dagger=F_{34}F_{24}F_{23}.
$$
For the second identity induce the three-site rule, keeping the
first hit fixed. Reversal of the remaining geometric order gives
the reversed three-factor product, equal to the same Gram by
self-adjointness. Thus
$$
       \operatorname{Tr}B^\dagger B
       =\operatorname{Tr}\big((SS^\dagger)^{-1}A_4 A_4^\dagger\big)
       =\operatorname{Tr}(F_{14}F_{13}F_{12}).
$$

On the four-spin singlet plane, $P_{12},P_{13},P_{14}$ are rank one
with real unit vectors $u,v,w$. Each is a product of the two singlets
on the corresponding complementary pairs. Their signs can be chosen
so that
$$
        \langle u,v\rangle=\langle v,w\rangle=1/2,\qquad
        \langle u,w\rangle=-1/2 .
$$
For instance, expand each pair as
$(|\uparrow\downarrow\rangle-|\downarrow\uparrow\rangle)/\sqrt2$.
Writing $x=2/3,y=2/5,z=2/7$ for the three losses, this gives
$$
 2-x-y-z+(xy+xz+yz)/4+xyz/8=4/5,
$$
as claimed.

## 3. What every unitary completion leaves behind

Just after $12,13,14$, the block for **all four** sites to be single
is precisely $T_{14}T_{13}T_{12}$. If the first leakage is at $1j$,
site $j$ is empty or double and is untouched for the rest of these
three gates. Fermionic routing phases on the all-single path cancel
in restored names. All later gates preserve the occupancy of site 1.
Consequently the final trace of single occupancy there is at least
$$
 \begin{aligned}
 \|T_{14}T_{13}T_{12}\|_F^2
    &= \operatorname{Tr}(F_{13}F_{12})
        -z\langle w|T_{13} F_{12} T_{13}^\dagger|w\rangle\\
    &=2-x-y+xy/4-z\left(1-y/4-x|3-a_{13}|^2/16\right)\\
    &=\frac45+\frac{4/5-\operatorname{Re}a_{13}}{14}.
 \end{aligned}
$$
The middle line uses $\langle w|T_{13}|u\rangle=(a_{13}-3)/4$.
Since $|a_{13}|=\sqrt{3/5}<4/5$, the trace is at least
$0.8018145236\ldots$, strictly larger than (1). This is a mismatch
in a directly measurable probability. The uniform input gives an
absolute probability gap of at least
$(4/5-\sqrt{3/5})/28$.

The bound for this observable is attained by a local completion.
Take $a_{ij}$ positive real and rotate the singly occupied singlet
into the pair at the first site of the crossing, leaving every
other sector fixed. Any loss in the first three crossings then
keeps site 1 double through the rest of those crossings.

This excludes pairwise unitary dilations with the stipulated local
success blocks in the indicated order, and hence a schedule-independent
Yang–Baxter realization with those blocks. The proof does not cover
other local survival probabilities, repeated crossings, memory
carried between gates, or a network required to work only in a
different fixed order. It gives no lower bound on general circuits
for the normalized transform.

## Checks

The [finite calculation](../../../experiments/color_braid.py) obtains
(1) independently from the full color kernel, summing every histogram
in the two copies of $[2,2]$. It also applies two-site gates directly
in the 70-dimensional four-particle Fock space, with fermionic signs.
The [tests](../../../tests/test_color_braid.py) check the extremal
real completion and several complex completions mixing both
one-particle and three-particle sectors.

~~~sh
.venv/bin/python -m pytest -q tests/test_color_braid.py tests/test_color_polar.py
~~~
