# A quasilinear full Clifford swap at height two

For every $q\ge2$, set $m=2q$, $R=(q,q)$ and $\beta=(q+1,q-1)$
shifted. There is a direct implementation of the physical swap on
$$
 \overline A_m\otimes V_\beta\otimes W,\qquad \dim W=2,
$$
with $\widetilde O(m)$ bounded-arity gates and $\widetilde O(m)$
qubits, including the input. Tildes hide powers of $\log(2m/\epsilon)$
for clean operator error $\epsilon$. This includes the second use
that inserts an arbitrary supplied spin, and it gives the coherent
ordered selector of all **corrected** axes in the same asymptotic
cost. The proof below joins the one-bit carry, the orientation
sign and the multiplicity correction. No oracle for a basis change,
a shifted exchange or an isotype test is needed at this height.

## 1. Expose a basic spin

Use the [two-row carry circuit](two-row-converter.md) on $[R]$
and the basic spin. Denote its output map in the difference-lift
convention by $C$. There is just one final carry for equal rows,
and its output is $V_\beta$. Convert the usual lifts
$S_i=\mathrm i\Pi_\gamma(\gamma_i-\gamma_{i+1})/\sqrt2$
to the difference lifts using
$$
 B_R=C(I\otimes e^{\mathrm i\pi\Pi_\gamma/4}).
$$
Indeed conjugating $S_i$ by this parity rotation gives
$(\gamma_{i+1}-\gamma_i)/\sqrt2$. This fixes the convention
before trying to recover the physical axes. The fast inverse
of $B_R$ alone exposes a basic spin with an unspecified copy
basis. The next step corrects that basis.

## 2. Correct the two copy axes

Let $\gamma^T$ denote the shifted spin axes. Let $d$ be the
label in its second diagonal cell. On the shifted register form
$O=\mathrm i\gamma_1^T\gamma_d^T$ and its spin parity $\Pi_T$.
Use a positively oriented frame on the spectator and the
frequency-one and frequency-three axes $W_1,W_2$ with the
[positive polynomial signs](swap-degrees.md#2-corner-orthogonal-polynomials-and-alternating-cycles).
Set $E=I$ at $q=2$ and $E=O$ otherwise.

The [orientation calculation](two-row-swap.md#3-determining-the-orientation-sign)
and [total copy parity identity](swap-gauge.md#4-a-direct-full-swap-at-height-two-given-the-basis-change)
give
$$
 \Xi_1=B_R(I\otimes m^{-1/2}\sum_i\gamma_i)B_R^\dagger,
 \quad \Pi_\Xi=O\Pi_T\,B_R(I\otimes\Pi_\gamma)B_R^\dagger,
 \quad \Xi_2=-\mathrm i\,\Xi_1\Pi_\Xi .
$$
These are genuine physical operations. The two conjugated gates
use the streaming circuit, the uniform axis takes $O(m)$ plane
rotations, and the diagonal index and parity strings use scans.
In particular the parity here has $O$ even on the square $q=2$.
Using $E$ in its place would lose a sign sector.

For ascending monomials let
$$
 S=\tfrac12\sum_{J\subseteq\{1,2\}}\Xi_J\otimes W_J^\dagger,
 \qquad
 G=S\left(\tfrac{I+E}2\otimes I+\tfrac{I-E}2\otimes\Pi_W\right).
$$
This is the swap of a single encoded qubit with a public qubit
after the controlled orientation correction. Use the
[Walsh circuit](spin-phase.md#exact-clifford-swap) on two bits
for $S$ so there is no postselection. Only constantly many
controlled $\Xi_j$ calls occur. A controlled conjugation can
use an ordinary basis change, a controlled central gate and the
unconditional inverse.

## 3. Apply the fixed rotation on explicit qubits

Set $D=(B_R^\dagger\otimes I_W)G$. On the output registers
$[R]\otimes B\otimes W$ the aligned decoder satisfies
$$
 D d_i D^\dagger=I_R\otimes\gamma_i\otimes I_W
$$
for every physical corrected axis $d_i$, by
[gauge recovery](swap-gauge.md#1-which-axes-must-be-matched).
Keep the supplied conjugate spin intact during $D$. In these
coordinates put $z_i=\bar\gamma_i\otimes\gamma_i$ on the two
explicit spins, leaving $[R]$ and $W$ idle. Apply
$$
 \boxed{\displaystyle
 U=(I\otimes D^\dagger)
  \exp\!\left(\frac{\mathrm i\pi}{4}
       \left[\sum_i z_i+(-1)^q\prod_i z_i\right]\right)
                       (I\otimes D).}
$$
The conjugate convention and $(-1)^q$ retain the absolute phase of
the [rectangular quarter turn](rectangle-spin.md#4-two-uses-of-one-fixed-swap-still-suffice).
The terms commute. For example compute their signs with Hadamards
around a controlled product of explicit monomials. These are Pauli
strings with order phases computable by prefix parities. Count
modulo eight, phase and undo. This costs $\widetilde O(m)$ gates.
All preparations are reversed, including diagonal and parity work.
The constant number of carry conversions and the scans preserve
the total quasilinear bound. Use a sufficiently small constant
fraction of $\epsilon$ for each large subroutine, then divide
its budget among its synthesized gates. Unitarity bounds the
sum of errors also on inputs entangled with a reference.

Conjugating a supplied explicit monomial by $U$ gives a coherent
physical product without leaving the mask entangled with any
scratch spin. Thus this circuit also removes the exchange
hypothesis for the selector on this family. The
[first-use-only formula](two-row-swap.md) is shorter if the
input is already in the $R$ isotype. The probability of that
isotype on insertion is [just $2^{2-m}$](swap-words.md#6-exact-weight-of-the-odd-frequency-sector-at-insertion).
The circuit here covers all other sectors as well.

The [dense reference](../../../experiments/two_row_fixed_swap.py)
uses the actual carry circuit and the displayed copy correction.
The [independent tests](../../../tests/test_two_row_fixed_swap.py)
construct the terminal axis and transport it by shifted generators.
They compare every decoded axis for $q=2,3,4$ and the full matrices
including phase for $q=2,3$ (dimensions 64 and 640). This is a
finite check of a gate construction, not a machine-checked proof.

## 4. Scope

The height-two converter branches to at most two shifted shapes
at every prefix. Growing rectangular height changes the intermediate
multiplicities and the number of modes whose orientation must be
fixed. The [compact higher-row carry](shifted-readout.md) and
[triangular gauge](triangular-gauge.md) give a separate extension
to polylogarithmic height. A two-row spin swap does not supply the
[unrestricted mixed couplings](mixed-spin.md#7-two-fixed-spin-couplings-at-quasilinear-area-for-unrestricted-inputs).
