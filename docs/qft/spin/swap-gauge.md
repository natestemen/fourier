# Recovering the full Clifford swap from an arbitrary rectangular basis change

Put $R=(q^p)$ for $q\ge p$ and $p$ even, $c=q-p$, $m=pq$ and
$X=V_\beta$ for the corresponding shifted double staircase.
Suppose we have a **unitary** mixed basis change
$$
    B_R:[R]\otimes B\longrightarrow X
$$
with unrestricted copy gauge. Here $B$ carries the basic lifts
$S_i(b)$ with explicit axes $b_1,\ldots,b_m$. The
[conjugate convention](mixed-spin.md#1-the-two-maps) is equivalent
by conjugating with the odd-axis blade. We give a reduction from
the full physical swap to $B_R$ and an alignment of $p$ Clifford
axes. At height two, the uniform mode and a parity identity
suffice for an explicit circuit in §4. For **fixed height** $p$,
§5 implements those axes in
$\widetilde O_p(m)$ gates. Thus a fast $B_R$ would suffice at
fixed height even with a completely unknown gauge.

The reduction applies on the full physical space, including the
second spin insertion. The [two-row carry](two-row-converter.md)
supplies $B_R$ and its adjoint at height two. The
[higher-row carry](higher-carry.md) does so with a specific
[triangular gauge](triangular-gauge.md) in which two calls suffice
for the swap. The cost of §5 grows rapidly with height. For an
arbitrary gauge on a square, the [improved frame schedule](fast-alignment.md)
uses $\widetilde O(p^{2/3})$ calls.

## 1. Which axes must be matched?

Use the [odd-cycle identity](swap-degrees.md#2-corner-orthogonal-polynomials-and-alternating-cycles)
with positive leading coefficients in the spectator axes $W_j$.
Write $d_i$ for the corrected hidden axes and $E$ for the
[orientation](rectangle-spin.md#2-resolving-the-orientation)
when $c>0$. Use $E=I$ when $c=0$. On $[R]\otimes B$ define
$$
 P_j=(-1)^{j-1}
       \sqrt{\frac{s}{m\prod_{k=1}^{j-1}(p^2-k^2)(q^2-k^2)}}
       \sum_{(i_1,\ldots,i_s)\in\mathcal C_s}
          \rho_R((i_1\,\cdots\,i_s))\otimes b_{i_1}\cdots b_{i_s},
 \qquad s=2j-1 .
$$
The tuples are distinct modulo cyclic rotation, with both
orientations included. In particular $P_1=I\otimes\sum_i b_i/\sqrt m$.
The abstract hidden decomposition
$\Phi:X\otimes W\to [R]\otimes B\otimes L$ obeys
$$
 \Phi d_i\Phi^\dagger=I\otimes b_i\otimes I,\qquad
 \Phi(E W_j)\Phi^\dagger=P_j\otimes I_L .
$$
Thus the $P_j$ are Clifford axes commuting with the projective
action. Write $\Xi_j=B_R P_j B_R^\dagger$. These generate the
entire commutant on $X$. Indeed the irreducible spin carrier has
multiplicity $w=2^{p/2}$ by
[the homogeneous identity](mixed-spin.md#1-the-two-maps), and
$p$ anticommuting Hermitian involutions generate $M_w$.

It suffices to implement **any** unitary $G$ on $X\otimes W$
commuting with $T\otimes I$ such that
$$
                    G(EW_j)G^\dagger=\Xi_j\otimes I .           \tag{1}
$$
In fact $G_*=(B_R\otimes I_L)\Phi$ has both properties after
identifying $L$ with $W$. The quotient $G G_*^\dagger$ commutes
with both $T$ and the $\Xi_j$ on $X$, hence is identity on $X$
times a unitary on $W$. It follows that
$$
 d_i=G^\dagger\left[(B_R(I\otimes b_i)B_R^\dagger)\otimes I_W\right]G .
                                                               \tag{2}
$$
Conjugating the explicit spin swap by $(B_R^\dagger\otimes I)G$
therefore gives the correct physical $U$, with the original
phase convention on *every* sector. This conjugation is performed
once around the whole operation. Explicitly use the formula
$$
 U=\exp(\mathrm i\pi(-1)^{m/2}P/4)\exp(\mathrm i\pi H/4)
$$
with $H=\sum_i\bar\gamma_i b_i$ and $P=\prod_i\bar\gamma_i b_i$
in the explicit coordinates. The two factors of each product
act on independent spins. Their joint signs can be computed and
uncomputed by explicit Clifford monomials and Hadamards in
$\widetilde O(m)$ gates.

## 2. A small swap handles the gauge

The physical orientation $E$ commutes with $W$ and $T$. Apply
$$
 J_E=\frac{I+E}2\otimes I_W+\frac{I-E}2\otimes\Pi_W ,
 \qquad
 S=\frac1w\sum_{J\subseteq[p]} \Xi_J\otimes W_J^\dagger ,
 \qquad G=S J_E .
$$
Here $\Pi_W$ is the physical spectator parity, and subscripts $J$
denote ordered products. First $J_E$ sends $EW_j$ to $W_j$.
The [Clifford swap](spin-phase.md#exact-clifford-swap) $S$ then
takes $W_j$ to $\Xi_j$. This gives (1). We never require $E$
to commute with $\Xi_j$.

Two ordered selectors of $\Xi_j$ suffice per $S$ by the same Walsh
construction. Each selector uses $B_R^\dagger$, the corresponding
selector of $P_j$, and $B_R$. The public orthogonal change for
the spectator axes costs $O(p^2)$ rotations. Approximation errors
can be allocated additively by a hybrid on legal states, using
the inverse on the ideal image at each return. A fast one-sided
map into a larger unknown image does not by itself meet the
unitarity hypothesis on $B_R$.

## 3. Determining the sign of the orientation

For a square there is no sign to determine. For $c>0$ let $C_a$
be the shifted spin axis at the label occupying diagonal box
$a$ of the shifted tableau. Then
$$
 E_0=\mathrm i^{p/2}\prod_{a=1}^p C_a,\qquad E=\eta E_0,
 \qquad \eta\in\{1,-1\}.
$$
To see this, each $C_a$ anticommutes with the shifted generators
by the [local rule](mixed-spin.md#2-a-prefix-compatible-shifted-convention).
The diagonal coefficients omit the axis at content zero, and
the off-diagonal Majorana difference negates and exchanges the
two adjacent axes. Each $C_a$ commutes with the raw terminal
operator since the last label has nonzero content, and so commutes
with all the transported raw axes. It anticommutes with $\chi$
and hence with $E=\Pi_D\chi$. On the other hand $E$ commutes
with every shifted JM square and is therefore tableau diagonal.
It commutes with all nondiagonal spin axes via the JM elements.
Thus $E_0$ has exactly the same commutations and anticommutations
as $E$ on each shifted spin block. Both act trivially on the
spectator. Irreducibility makes their quotient a sign on each
tableau, and connectedness under legal exchanges makes it common.
The diagonal labels and the monomial for $E_0$ can be obtained by
a reversible scan, with a sorting sign if needed, in
$\widetilde O(m)$ gates.

A calibration at the smallest corner recovers $\eta$ without a
classical formula. Construct $G_0=S J_{E_0}$ using the unsigned
choice, and define $d_i^0$ by (2) with $G_0$. When $\eta=1$ the
axes are already correct. When $\eta=-1$ one has
$G_0=G(I\otimes\Pi_W)$, hence $d_i^0=\Pi_W d_i\Pi_W$.
In the [rectangular terminal formula](rectangle-spin.md#1-a-local-correction-at-the-last-box)
put $M=-\mathrm i\gamma_m\Pi_T$ and use a known tableau ending
at content $x=c$, for instance the row reading. On this block
$$
    \tfrac12\{d_m^0,M\Pi_W\}E_0
                =\eta\sqrt{c/(c+1)}\,I.                       \tag{3}
$$
Indeed the $\Gamma(b_x)$ term anticommutes with $M\Pi_W$ and
drops out in either orientation. The parity term gives the
displayed scalar.

Use a Hadamard test of $d_m^0 M\Pi_W E_0$ on any fixed state of
this block. Its real expectation is (3), since $E_0$ commutes
with both other factors. Its absolute value is at least
$1/\sqrt2$. A coherent majority of $O(\log(2/\epsilon))$
independent copies thus recovers the sign with wrong amplitude
$O(\epsilon)$ by the binomial tail bound. Use that bit to apply
the correct $J_E$ and undo the test circuit. Comparing with the
circuit controlled by the true constant sign costs at most twice
the wrong amplitude, uniformly on the data and any reference.
The test needs only a controlled candidate axis, available by
sandwiching a controlled explicit $b_m$ between ordinary forward
and inverse maps. It has no dependence on an already corrected
$G$. Thus up to logarithms the full cost is the cost of $B_R$,
the selector of canonical $P_j$ and $\widetilde O(m)$ additional
gates.

## 4. A direct full swap at height two given the basis change

There is a useful shortcut for the total copy parity. To cover
the square as well, let $O=\Pi_D\Pi_T\Pi_W$ use the **raw**
hidden volume, which agrees with the corrected volume since $m$
is even. Here $O=E$ for $c>0$. In a square $E=I$ by our convention,
while $O$ need not be identity. On both types of input,
$O=\eta E_0$ by the argument of §3. Indeed in the square case
$O$ commutes with $T,D$, and acts trivially on $W$ by commuting
it past the terminal sum and averaging each $P_x$. The diagonal
axes commute with the raw terminal term on a square as well.

The operator $O\Pi_T$ is in the algebra generated by $T$. On each
tableau it is a known scalar times the ordered product of all
nondiagonal spin axes, since the diagonal axes cancel. The tableau
projectors are functions of shifted JM squares, and each nondiagonal
axis on the block is its JM element divided by a nonzero scalar.
Thus **every** $G$ commuting with $T$ fixes $O\Pi_T$ by conjugation.

Write $u$ for the orthogonal matrix with columns $u_j$ and
$\Pi_\Xi=\mathrm i^{p/2}\prod_j\Xi_j$. Since $p$ is even, the
product of $EW_j$ has parity $(\det u)\Pi_W$. Equation (1) and
$\Pi_W=O\Pi_T\Pi_D$ now give
$$
 \Pi_\Xi=(\det u)\,O\Pi_T\, B_R(I\otimes\Pi_b)B_R^\dagger ,
 \qquad \Pi_b=\mathrm i^{m/2}\prod_i b_i .                      \tag{4}
$$
This follows using the **abstract** $G_*$ to transport the volume
in (2). The right side needs no circuit for $G$.

For $p=2$ take the positively oriented terminal frame as in the
[two-row proof](two-row-swap.md#3-determining-the-orientation-sign).
That proof gives $\eta=+1$ for all $q\ge2$. The positive leading
coefficients of the constant and linear polynomials imply
$\det u=+1$. Indeed the two rows of their evaluations in increasing
corner order have positive determinant. We therefore have
$$
 \Xi_1=B_R\left(I\otimes\frac{\sum_i b_i}{\sqrt m}\right)B_R^\dagger,
 \qquad \Xi_2=-\mathrm i\,\Xi_1\Pi_\Xi .
$$
These two controlled axes need only a constant number of calls
to $B_R$ and its inverse and $\widetilde O(m)$ further gates.
Together with §§1–2 this implements the **entire** physical $U$
on two-row rectangles, including arbitrary inputs outside the
rectangular isotype. The [integrated implementation](two-row-full-swap.md)
uses the streaming basis change. The [isotype-only first use](two-row-swap.md)
also has a shorter formula.

## 5. Implementing the canonical axes at fixed height

The following construction of the $P_j$ on $[R]\otimes B$ is
independent of $B_R$. Use the [ordinary Schur circuit](../marks/box-decoder.md#5-gate-accounting-for-the-embeddings)
to place $[R]$ in $(\mathbb C^p)^{\otimes m}$. The $GL_p$
factor is the one-dimensional determinant power, so the chosen
Schur input is specified. The circuit can be reversed on the
ideal output. In these coordinates $\rho_R(\tau)$ is the ordinary
permutation of sites restricted to this sector.

Fix $s=2j-1$. Sum over **ordered** tuples instead of cyclic tuples
and divide by $s$. For distinct sites $i_1,\ldots,i_s$, the
permutation taking $i_t$ to $i_{t+1}$, cyclically, expands as
$$
   \sum_{a_1,\ldots,a_s\in[p]}
           \prod_{t=1}^s |a_{t-1}\rangle\langle a_t|_{i_t},
            \qquad a_0=a_s .
$$
For independent uniform site colors $h_i\in[s]$, set
$$
 Q_{t,ab}=\frac1{\sqrt m}
            \sum_{i:h_i=t} b_i\otimes |a\rangle\langle b|_i .
$$
Here $b_i$ is a Clifford axis and the second factor acts on the
$p$-letter site alphabet. We use tensor order
spin then sites in this display.

Each $Q_{t,ab}$ has a unit-normalized block encoding, meaning its
clean-ancilla to clean-ancilla block is exactly $Q_{t,ab}$ in
ideal arithmetic. A matrix unit is a phased average of Hermitian
involutions. A diagonal unit is $(I+Z)/2$ for a suitable reflection.
An off-diagonal unit is $(X+\mathrm iY)/2$ on its two letters,
extending each Pauli by opposite signs on the complement in two
equally weighted branches. For each involution term use
$\sum_i b_i\otimes V_i/\sqrt m$, with $V_i$ the one-site
involution on active sites and a common random sign times identity
on inactive sites. Average that sign coherently. Each such sum
is unitary since the site operators commute and the spin axes
anticommute. Diagonalize the one-site involutions locally and
apply the uniform spin axis with the resulting signs. An
arbitrary sign pattern can be applied by conjugating with a
Clifford monomial since the binary map
$J\mapsto J+|J|\mathbf1$ is its own inverse for even $m$.
Uncompute the monomial controls and the local basis changes.
The cost is $\widetilde O_p(m)$ per block.

Use fresh block ancillas for the ordered product of the $s$
factors $Q_{t,a_{t-1}a_t}$ and coherently average over all colors
and letters. A repeated site cannot survive two different colors.
A distinct ordered tuple survives with probability $s^{-s}$.
Consequently the clean block on the rectangular input is
$P_j/\alpha$ after inserting the overall sign $(-1)^{j-1}$, where
$$
 \alpha=\frac{p^s s^s m^{s/2}}s
       \sqrt{\frac{s}{m\prod_{k=1}^{j-1}(p^2-k^2)(q^2-k^2)}} .
$$
For fixed $p$ this is bounded independently of $q$, because
$q^2-k^2\ge q^2(1-k^2/p^2)$ for $k<p$. All color and letter
registers are prepared and unprepared as uniform product states.
There is no memory-access oracle. Individual block paths may
leave the rectangular sector, so keep the sites until the entire
average has been formed.

To turn this into a clean gate, attenuate the known amplitude
$1/\alpha$ by one ancilla to $\sin(\pi/(4t+2))$ for
$t=O(\alpha)$ chosen so this is no larger. Use $t$ rounds of
amplitude amplification with the clean ancilla projector and its
conjugate. The clean block and its adjoint preserve the rectangle
sector, since on all sites the block is a sum of permutations
times spin monomials. On that sector all singular values are the
same, so the usual two-dimensional rotation applies coherently
for every input and gives a unitary $P_j$ with no residual
ancilla. Correct any fixed global phase before controlled use.
Only now undo the Schur embedding. Standard synthesis with an
inverse-polynomial share of the error per elementary operation
gives $\widetilde O_p(m)$ gates. Applying the $p$ controlled
gates in order gives the selector at the same fixed-height cost.
The normalization above grows too quickly with $p$ for this
construction to handle general growing rectangles efficiently.

The [small gauge checks](../../../tests/test_swap_gauge.py) build
two unrelated copy gauges for each of $2\times2$ and $2\times3$.
They recover every hidden axis and verify both signs of the
six-letter calibration. They use dense matrices and direct
three-cycle sums.
