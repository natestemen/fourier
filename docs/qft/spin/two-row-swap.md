# A direct first swap on every two-row rectangle

Let $R=(q,q)$, $q\ge2$, $m=2q$, $\beta=(q+1,q-1)$. On the
entire $R$ isotype of $\overline A_m\otimes V_\beta$, tensored
with the spectator $W$, the fixed swap of the
[square](square-spin.md#4-transfer-all-the-copy-axes-at-once) or
[rectangle](rectangle-spin.md#4-two-uses-of-one-fixed-swap-still-suffice)
has a direct $\widetilde O(m)$ implementation. This is the first
use of that swap, including arbitrary input copies. The later spin
insertion can act outside this isotype. Its implementation does
not follow from the result here. The [full two-row circuit](two-row-full-swap.md)
handles insertion using a separate streaming change of basis.

## 1. The circuit

Use $a_j=\bar\gamma_j$ on the explicit conjugate spin and $\gamma_j$
on the shifted spin. Let $\bar\Pi_A=(-\mathrm i)^q\prod_j a_j$,
$\Pi_T=\mathrm i^q\prod_j\gamma_j$, and $\Pi_W=\mathrm i\Gamma_1\Gamma_2$.
Use a positively oriented corner frame $b_{q-2},b_q$ on $W$ (for
example, the rows of the lower Cholesky factor). Set
$$
 a_*=\frac1{\sqrt m}\sum_j a_j,\qquad
 E_0=\mathrm i\gamma_1\gamma_d,\qquad r=\mathbf1_{q>2},
$$
where $d$ is the label of the second shifted diagonal box.
Put $u_1=\sqrt m\sum_x p_x b_x$, with the shifted down probabilities
$p_x$, and take $u_2$ perpendicular with positive orientation.
Write $W_j=\Gamma(u_j)$. Define the commuting involutions
$$
 Z_1=E_0^r a_* W_1,\qquad
 P=\bar\Pi_A E_0\Pi_T\Pi_W,\qquad Z_2=PZ_1.
$$
Then on the promised subspace the circuit is
$$
 \boxed{\displaystyle
 U=\exp\!\left(\frac{\mathrm i\pi}{4}
 \left[ Z_1+3Z_2+\big(2(q-2)+(-1)^q\big)P\right]\right).}
$$
In particular no shifted terminal exchanges, reflections about the
isotype or shifted Clifford product oracles are needed.

To implement $a_*$, rotate one Majorana into the uniform direction
by $m-1$ adjacent plane rotations and undo after using it.
Locate $d$ by a reversible scan. Compute $\mathrm i\gamma_1\gamma_d$
by a controlled Pauli string, using one comparison per site and
the Jordan–Wigner string for the selected axis, then clear $d$.
The parities are explicit strings with known signs. All these
operations admit controlled versions. For example read the two
joint signs of $Z_1,P$ by controlled involutions between Hadamards,
apply the phases modulo eight and uncompute. The directions on
$W$ require just a one-qubit basis change. At clean error $\epsilon$,
synthesizing all elementary rotations to $O(\epsilon/m)$ gives the
stated cost, allowing logarithms in $m/\epsilon$. The construction
preserves the carrier and works with a reference.

## 2. Locating both modes

Use $D_i$ for the raw axes, $\Pi_D=\mathrm i^q\prod D_i$,
$\chi=\Pi_T\Pi_W$ and $E=\Pi_D\chi$. Use $D_i'=E^rD_i$ in the
Hamiltonian. For the square this retains the original uncorrected axes.
The parity argument of [the rectangular construction](rectangle-spin.md#2-resolving-the-orientation)
shows that $E$ commutes with $D,T$ and acts trivially on $W$.
For $q=2$ the latter argument still applies, since the terminal
formula contains only the $\Gamma(b_x)$ terms. In both cases
$E$ commutes with the shifted JM squares, hence preserves
every tableau block. In each block it commutes with all
nondiagonal $\gamma_j$ by the nonsingular shifted JM operators.

The two operators $\gamma_1$ and $\gamma_d$ anticommute with every
shifted generator. Indeed in the diagonal part of the
[seminormal formula](mixed-spin.md#2-a-prefix-compatible-shifted-convention)
the coefficient at a diagonal box vanishes, and in the switched
part the difference of adjacent Majoranas sends each to minus
the other under conjugation. Both commute with $D_m$. For $q>2$
the last box is nondiagonal, so the extra term $\gamma_m\chi$
also commutes with them. Thus both commute with every transported
$D_i$ and anticommute with $E$. It follows by irreducibility of
the full shifted spin algebra that $E=\eta E_0$ on each tableau
for a sign $\eta$. Commutation with the generators and connectivity
of the shifted paths make the sign common. Section 3 proves $\eta=+1$.

Let $F$ denote the $R$ projector before adjoining $W$, and $K(v)$
the hidden transpose axis in direction $v$ in the copy space. The
[terminal compression](rectangle-spin.md#3-the-parity-term-on-the-copy-space)
after adding the two local signs, or the
[square compression](square-spin.md#3-a-collective-hamiltonian-on-an-unknown-copy-space),
gives, on this isotype,
$$
 F E^r a_m P_x F=p_x K(b_x).
$$
As $a_*$ commutes with the ordinary action and the restriction
of $R$ to $S_{m-1}$ is irreducible, every $a_j$ compresses to
the same operator there. Thus $E^r a_*=K(u_1)$. In particular
$u_1$ is a unit vector. For $M=m\sum p_x b_x b_x^T$, the matrix
$M-u_1u_1^T=m\operatorname{Cov}(b_x)$, of rank at most one.
The two eigenvalues of $M$ are $1,3$. On a unit vector in
the covariance kernel the quadratic form of $M$ is at most one,
so that vector must be parallel to $u_1$. Thus $u_1$ has frequency
one and $u_2$ has frequency three.

Writing $K_j=K(u_j)$, the physical parity is
$$
 P=\bar\Pi_A E\Pi_T\Pi_W=(K_1W_1)(K_2W_2).
$$
As $\Pi_W W_1=-\mathrm i W_2$, this yields
$K_2=-\mathrm i\bar\Pi_A a_* E^{1-r}\Pi_T$.
With the sign fixed in §3, the two $Z_j$ of §1 are exactly
$K_jW_j$. Substitution of the two frequencies and the parity
term $2(q-2)P$ proves the circuit.

## 3. Determining the orientation sign

This step is a trace proof only. It entails no group sum in the
circuit. Consider the real trace
$$
 C=\operatorname{Tr}\left[
 F\big((-\mathrm i\bar\Pi_A a_* a_m)\otimes
      (\Pi_T E_0 P_q)\big)\right],
$$
where the tensor product inside the trace is applied before $F$.
The test operator before $a_m P_q$ is $\eta K_2 E^r$ on the
isotype and preserves it. By terminal compression and the trace
of two Clifford axes,
$$
 C=\eta\,\operatorname{rank}(F)\, p_q\, (u_2\cdot b_q).
$$
The final factor is positive by the orientation of $b_{q-2},b_q$.
It suffices to show $C>0$.

Expand the ordinary central projector $F$ using the character of $R$.
Odd permutations give zero trace on $A$ by Clifford parity.
For an even permutation $g$, its conjugate basic word reduces to
a product of differences $(a_i-a_{i+1})/\sqrt2$ along an adjacent
word, since pairs of lift parities cancel. Up to a sign this
word is a product of $m-\#\mathrm{cycles}(g)$ unit differences,
by factoring the cycles into transpositions. Indeed the adjacent
differences are Pin lifts of the exchanges, and lifts of the
same orthogonal map differ by a sign. The trace with $\bar\Pi_A$
requires the top Clifford degree, so the two other factors
$a_*,a_m$ leave only permutations with exactly two cycles.

Let the cycle avoiding $m$ have length $a$, and the one through $m$
length $m-a$. There are $(m-1)!/a$ such permutations. The operator
tested against $F$ commutes with the ordinary $S_{m-1}$ action,
since the two spin parities both change sign, $E_0$ is invariant
and $P_q$ is terminal. Thus use the representative
$(1\,\ldots\,a)(a+1\,\ldots\,m)$, with adjacent word in increasing
order omitting $a$. The character of $(q,q)$ is the difference
of the permutation characters on $q$-sets and $(q-1)$-sets by
Pieri. Counting invariant subsets gives $2$ at $a=q$, $-1$ at
$a=q\pm1$ and zero elsewhere.

For this word the spin trace on $A$ without the scalar
$-\mathrm i$ is
$$
 \operatorname{Tr}\big(\bar\Pi_A a_* a_m\bar S(g)\big)
 =2\mathrm i^q(-1)^{a-1}a/\sqrt m.
$$
Indeed the determinant with first two columns the uniform vector
and $e_m$ and remaining columns $(e_j-e_{j+1})/\sqrt2$ for $j\ne a$
is $(-1)^{a-1}a/(\sqrt m\,2^{q-1})$. Expand at $e_m$, then use
the first chain of differences against the uniform column.
The volume trace contributes $2^q\mathrm i^q$.

On the shifted register only the unswitched term contributes to
a tableau diagonal, since no adjacent edge occurs twice. Put
$z_j=x_j(x_j+1)/2$ for the content $x_j$ at label $j$. The
insertion $\Pi_T E_0$ requires each nondiagonal axis exactly once.
Each of the two chains must therefore contain one diagonal box,
so $d>a$. On each edge the selected axis is the endpoint farther
from that chain's diagonal. In increasing order the selected axes
are the nondiagonal axes in order. Their numerator is
$(-1)^{d-a-1}B$, with $B=\prod_{j\notin\{1,d\}}\sqrt{z_j}>0$
independent of the tableau. Their volume trace with $\Pi_T E_0$
is $2^q\mathrm i(-\mathrm i)^q(-1)^{d-2}$, by moving $\gamma_d$
past $d-2$ axes. Combining the two traces, the scalar $-\mathrm i$
and the class counts cancels all signs and the factor $a$.
Therefore $C$ is a strictly positive constant times
$$
 2S_q-S_{q-1}-S_{q+1},\qquad
 S_a=\sum_{T:\ x_m=q,\ d>a}\prod_{j\ne a,\ 1\le j<m}(z_{j+1}-z_j)^{-1}.
$$

The first $a$ cells must be in the top row and the last must
finish that row. Hence $S_{q+1}=0$ and $S_q>0$ comes from the
single tableau with the complete lower row between these two
segments. At $a=q-1$ insert the top cell of content $q-1$ into
the lower-row list $0,\ldots,q-2$, before its last entry. Every
such position is legal. Write $y_j=j(j+1)/2$ and $Q=y_{q-1}$.
Insertion at the start multiplies the second chain weight by
$1/(y_0-Q)$, and insertion between $j$ and $j+1$ multiplies it by
$$
 \frac{1}{Q-y_j}+\frac{1}{y_{j+1}-Q}.
$$
These sum to $1/(y_{q-2}-Q)=-1/(q-1)$. The shorter first chain
gives the compensating factor $q-1$, so $S_{q-1}=-S_q$. The trace
is positive, proving $\eta=+1$.

The [tests](../../../tests/test_two_row_swap.py) check the sign using
the raw Clifford volume at $q=2,3,4$ and the signed chain sums through
$q=9$. At $q=2,3$ they compare the three rotations with the full
physical swap on every copy of $R$ and exhibit disagreement off
the promised subspace.
