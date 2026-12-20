# A finite motion bound for normalized subset evolutions

The [three-letter velocity test](hecke-sign.md) leaves open
cancellation of generator errors. There is a different restriction
on the **final unitary** of an arbitrary normalized subset evolution
on permutation space. It applies even after the
[simultaneous prefix change](hecke-digits.md) removes the entire
uniform-state velocity.

Fix $n\ge5$ and a position $i$. Write $\mathcal D_i$ for the map
that sets a matrix element between two permutations to zero if
their values at $i$ differ, leaving it unchanged otherwise.
Use the normalized Hilbert–Schmidt norm
$|M|_2^2=\operatorname{Tr}(M^\dagger M)/n!$ and put
$$
            \delta_i(U)=|(I-\mathcal D_i)U|_2 .
$$
Its square is the probability that the value at $i$ changes when
one starts at a uniform **classical** permutation, applies $U$
and measures in the permutation basis.

Consider a propagator $V$ from the identity with anti-Hermitian
generator $H(z)=\sum_e H_e(z)$ on permutation space. At each
time $z$ assume the [shared partition normalization](shared-partition.md)
$$
     \|H_e(z)\|\le\gamma(z)/\binom{n-1}{r-1},
                         \qquad r=|e|\le L(z).
$$
We require only that entries of $H_e$ preserve the word outside
$e$. Dependence of entries on the entire word is allowed. One
may include arbitrary additional generators or intervening
gates that preserve the value at $i$.

For either $U=W_n(t)$ or $U=W_n(t)B_n(t)^T$, for an absolute
$t_0>0$ and $0<|t|\le t_0$, we obtain
$$
 \boxed{\quad \|V-U\|_{\rm op}\le |t|/10
     \quad\Longrightarrow\quad
       \int\gamma(z)L(z)^{3/2}\,dz=\Omega(|t|\sqrt n).\quad}    \tag{1}
$$
In particular, even a completely different path in this
permutation-preserving model with polylogarithmic arity and
integrated budget cannot reach a fixed sufficiently small
nonzero $t$ to the stated accuracy. The motion test alone
does not exclude $|t|$ of order $1/\sqrt n$ or smaller.

## 1. Upper bound for arbitrary paths

For arity $r$ fix a column $g$. Only sets containing $i$
contribute to its motion. For each output $h$ with $h(i)\ne g(i)$
there must be a second changed position $j\ne i$, for instance
the old location of $h(i)$. Thus at most $\binom{n-2}{r-2}$
terms can contribute to this entry. By Cauchy–Schwarz over the
terms and then summation over $h$, the squared moving column
norm is at most
$$
 \binom{n-2}{r-2}\sum_{e\ni i,\ |e|=r}\|H_e|g\rangle\|^2
                     \le\gamma^2\frac{r-1}{n-1}.
$$
It is zero for $r=1$. Average over columns and sum the norms
over $r$ to get
$$
     |H-\mathcal D_i H|_2\le\gamma L^{3/2}/\sqrt{n-1}.
$$
Delete the moving entries at every time. The modified generator
is still anti-Hermitian and its propagator $V_0$ preserves the
value at $i$. Duhamel's formula and unitary invariance give
$$
    \delta_i(V)\le |V-V_0|_2
          \le \int \gamma L^{3/2}\,dz/\sqrt{n-1}.             \tag{2}
$$
Common intervening gates preserving this value cancel in the
same comparison. No restriction on how closely the generator
follows the Hecke derivative appears here.

## 2. A constant-size witness at the endpoint

Use $i=4$. In [centered notation](hecke-barrier.md#2-the-derivative-on-the-actual-permutation-register)
write the regular generator as
$r=\operatorname{sech}(t)s-\tanh(t)D$, with $s$ the ordinary
swap of positions 4 and 5 and $D$ the diagonal ascent sign.
Write $b=F_n(0)^T\widehat b_4(t)F_n(0)$ for the Young
generator in the ordinary frame. Then
$$
                 \|b-s\|_{\rm op}\le C t^2
$$
for $|t|\le 1/2$ and an absolute $C$. The Young blocks involve
only the first five letters, with bounded integral axial
distances. Their entries are even analytic functions of $t$
near zero, including the fixed one-dimensional blocks.

For $U=W_n(t)$ take $E=I$. For $U=W_n(t)B_n(t)^T$ use
$E=I-P_3^+-P_3^-$ from the [digit construction](hecke-digits.md#2-simultaneous-circuit-and-agreement-on-the-last-digit).
In either case $E$ preserves the value at 4, commutes with
$r$, and $|E|_2\ge\sqrt{2/3}$. Furthermore
$$
                         U r E=b U E .
$$
For the residual this follows because $B^T$ on $E$ acts on
the first three positions alone and $W r=b W$.

Put $U_0=\mathcal D_i U$. The matrices $U_0sE$ and $sU_0 E$
have no entries preserving the value at $i$. In the first
product the swap changes it and in the second product the
swap necessarily changes it after all preceding operations
have preserved it. Applying $\mathcal D_i$ to the displayed
intertwining equation and using that this is an orthogonal
projection in the normalized Hilbert–Schmidt norm gives
$$
 |\tanh t|\,|U_0 D E|_2
       \le (1+\operatorname{sech}t)\delta_i(U)
                       +\|b-s\|_{\rm op}|E|_2 .
$$
Because $D,E$ preserve the value, the two parts of $U D E$
split orthogonally, and in particular
$|U_0 D E|_2\ge |E|_2-\delta_i(U)$. Therefore
$$
   \delta_i(U)\ge
    \frac{|\tanh t|-\|b-s\|_{\rm op}}
         {1+\operatorname{sech}t+|\tanh t|}\,|E|_2
      \ \ge\ |t|/4
$$
for sufficiently small absolute $t_0$.
Since $|\delta_i(V)-\delta_i(U)|\le\|V-U\|_{\rm op}$,
equation (2) proves (1).

## 3. Scope

The bound concerns the effective propagator **on permutations**.
The circuit implementing any such propagator may use work registers,
as in the shared partition construction. The argument does not
apply if extra levels or copied data participate in the simulated
dynamics outside this space. Arbitrary swaps, sorting networks
and local changes to the value at the tested position are also
outside the free operations in (2). In particular this is no
gate lower bound for the QFT. The [finite tests](../../../tests/test_hecke_digits.py)
check the residual intertwining identity and the motion witness
in both frames.

## 4. A pointwise sign test after the digit change

For $U=W_n(t)B_n(t)^T$ a second obstruction uses the **left**
action on values $1,2,3$. Here assume $n\ge6$, $|t|\le1$ and
genuine local terms as in [the sign test](hecke-sign.md), with
budgets $(\gamma_L,L_L)$ and $(\gamma_R,L_R)$ for $G,A$.
In particular, a term cannot depend on the untouched word.
There is a unit input $x$ for which
$$
 \|(U'-G U-U A)x\|\le1/256
 \quad\Longrightarrow\quad
 \gamma_L L_L^2+\gamma_R L_R^2=\Omega(n).                       \tag{3}
$$
This tests the derivative at a single parameter. Equation (1)
instead allows unrelated paths and arbitrary exterior controls.

On positions $1,2,3$ put values $4,5,6$ in any fixed unit
relative-order vector in the ordinary mixed sector $E$. On
positions $4,5,6$ put values $1,2,3$ in the deformed positive
vector $v_+$ from the [three-letter calculation](hecke-sign.md#1-the-sign-witness).
Fix all remaining positions in order. Call this vector $x(t)$
and replace $v_+$ by the deformed sign $v_-$ to obtain $z(t)$.
On both vectors $B_n(t)^T$ acts on the first three positions
alone. Hence $Ux$ and $Uz$ are ordinary left positive and sign
vectors on values $1,2,3$, respectively. Indeed the two local
character vectors are unchanged under inversion of the relative
permutation, and the Fourier path preserves the initial three
boxes of the left index. Differentiate $Ux$ in its fixed
positive space to obtain
$$
   \langle Uz,U'x\rangle=-\langle z,x'\rangle
   =1/\sqrt{Z_3(t)Z_3(-t)}>1/128.
$$

In $\langle z,A_e x\rangle$ a term touching at most one of
positions $4,5,6$ cannot change any of their three values
between the two supports. For fixed touched value, exchanging
two untouched ones pairs equal matrix entries with opposite
weights since $v_-(\pi)v_+(\pi)$ is proportional to the parity
sign. Thus only terms hitting at least two positions contribute.

For $\langle Uz,G_e Ux\rangle$ the corresponding test is that
at least two **values** among $1,2,3$ lie in $e$. The subset
of those values in $e$ is conserved between permutations by
$G_e$. In a sector failing the test, swapping two of them
outside $e$ preserves the ket and negates the bra while leaving
the term unchanged. Write $J_e$ for the projector passing the
test. We may insert $J_e$ on both sides. On every permutation
at most $3\binom{n-2}{r-2}$ subsets of size $r$ pass, so
$$
 \sum_{|e|=r}\|J_e Uz\|\|J_e Ux\|\le3\binom{n-2}{r-2}
$$
by Cauchy–Schwarz. The input uses the same count directly.
Multiplying by the respective per-subset bounds and summing
over arities gives at most $3\gamma L(L-1)/(2(n-1))$ on each
side, proving (3). The [tests](../../../tests/test_hecke_motion.py)
check the two left characters, derivative and subset cancellations.

## 5. All the way to the crystal endpoint

The finite obstruction also holds at arbitrarily **large**
deformation, including the limit, in both frames. Now test
$i=5$ with the same swap of 4 and 5. Let $c=\operatorname{sech}t$.
For every real $t$ we have
$$
                 \delta_5(U)\ \ge\
                       \frac{\sqrt{2/3}}{32}(1-c).             \tag{4}
$$
This removes the possibility of reaching the
[signed RSK endpoint](hecke-crystal.md) by going around the
small fixed parameter of §2 within the same model.

To prove (4), use $E$ from §2. In both cases $U$ commutes with
$E$, so $bE=U r E U^\dagger$. Also $E$ commutes with $s$ and $b$.
In the ordinary Fourier frame $E$ just selects allowed shapes
at the third step. For a Young block of positive axial magnitude
$d\le4$, write $a=\tanh(t)\coth(dt)$ using its limit at zero.
The diagonal entries of $s b$ on that block are
$$
     \frac{a}{d}+\sqrt{1-1/d^2}\sqrt{1-a^2}
              \ \ge\ c+(1-c)/d^2 .
$$
Indeed $a\ge1/d$ by concavity of $\tanh$ on the positive ray,
and $1-a^2=c^2(1-(\sinh t/\sinh(dt))^2)\ge c^2(1-1/d^2)$.
The same calculation covers a forced box with $d=1$.
Every entry of $sE$ moves position five. Pairing $bE$ with
$sE$ in normalized Hilbert–Schmidt inner product gives
$$
       |(I-\mathcal D_5)bE|_2
               \ge \big(c+(1-c)/16\big)|E|_2 .
$$
On the other hand replace $U$ by $V_0=\mathcal D_5 U$ in
$U r E U^\dagger$. It is a contraction since it is a direct
sum of compressions. The error costs at most $2\delta_5(U)$.
Only the swap term of $V_0 r E V_0^\dagger$ can change the
value at five, and its norm in this calculation is at most
$c|E|_2$. Comparing proves (4). All inequalities pass to the
limit by the [endpoint estimate](hecke-crystal.md) and the
[digit limits](hecke-digits.md#3-polylogarithmic-cost-of-an-entire-helmert-matrix).

Consequently, for $|t|\ge1$ and sufficiently small **constant**
operator error, even allowing all gates that preserve the value
at five for free, the integrated budget in (1) is
$\Omega(\sqrt n)$. With no free gates one can combine the tests
at positions four and five to get $\Omega(\sqrt n\min(1,|t|))$
at error a sufficiently small constant times $\min(1,|t|)$.
This bound concerns a class of reachable unitaries. It does
not convert a simulation upper bound into a gate lower bound.
