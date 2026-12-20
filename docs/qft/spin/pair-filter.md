# The exact loss at a two-color raising step

The [collective row walk](row-walk.md) instead uses every odd
raise and its adjoint, with the ordinary rotations of all the
source colors. It gives a sharp success law for that algebra.

The [normalized raising product](triangular-gauge.md#5-the-exact-normalization-of-every-partial-product)
is an isometry after every step on the specified input. Here is
a limit on turning those steps into separate gates. At pair $a<b$
write
$$
 s=q+b-2a,\qquad t=q-a+1,\qquad h=s-t=b-a-1,\qquad n_0=s+t .
$$
Suppose the input is the *exact normalized prefix* on any unit
determinant input, including a reference. For operations built from
the two-color algebra of the $E,Q$ on $a,b$, including arbitrary
trivial work, the maximum probability of reaching the next
counts $(s+1,t-1)$ is exactly
$$
   \boxed{\displaystyle 1-\frac{h(t-1)}{n_0(h+1)}}.          \tag{1}
$$
The successful branch can be made proportional to the desired next
vector. For the first and last colors of a square this lost fraction
is $(p-2)/(3p-2)$, tending to **one third**. Exact implementation
on the specified input with clean error tending to zero therefore
needs something outside this algebra. This includes the possibility
of acting jointly on several colors or changing the intermediate
states. It is a restriction on this factorization, with no implication
for general circuit lower bounds.

## 1. The singular values on the ordinary highest space

Use $E=E_{ab}$, $F=E_{ba}$, $Q=Q_{ab}$, $R=Q_{ba}$,
$C=Q_{aa}-Q_{bb}$. The [colored tensor relations](higher-carry.md#1-a-colored-tensor-used-only-to-derive-local-gates)
give
$$
 Q^2=0,\quad \{Q,R\}=C^2=n_0 I,\quad
 [E,R]=[Q,F]=C,\quad [E,C]=-2Q,\quad
 [E,Q]=\{Q,C\}=0.
$$
Let $v$ denote the specified input. Then $Ev=0$. Indeed, at
the start of row $a$ the remaining colors form a determinant, and
$E$ commutes with all preceding $Q_{aj}$ in that row. Also
$\|Qv\|^2=s$ by the exact prefix norm.

Restrict $Q$ to the space $\mathcal H$ of weight $(s,t)$ killed
by $E$ and denote the restriction by $A$. For any $w$ in its
image, $Ew=Qw=0$. Therefore $ERw=Cw$, $ECw=0$, and the adjoint
restricted to that image is
$$
                A^\dagger w=Rw-\frac{FCw}{h+2}.
$$
Indeed $[E,F]$ is the count difference, equal to $h+2$ on $Cw$.
The displayed vector lies in $\ker E$ and the subtracted part in
its orthogonal complement. Consequently
$$
       AA^\dagger w=n_0\frac{h+1}{h+2}w=:\lambda w.
$$
Thus $\lambda^{-1}A^\dagger A$ is the support projection on
$\mathcal H$. The squared norm of the component of $v$ killed by
$Q$ is $1-s/\lambda=h(t-1)/(n_0(h+1))$.

## 2. Why the missing component cannot be amplified locally

Write $v=v_++v_0$ for the support and kernel parts. Both $E$ and
$Q$ annihilate $v_0$. In any word in the two-color algebra,
sort all raising operators to the right, diagonal operators to
the middle and lowerings to the left. This is valid by the
supercommutators used in the carry proof. Every surviving term
on $v_0$ can only keep or decrease count $a$. This argument
also applies to every block of a unitary in this algebra tensored
with arbitrary work matrices. Consequently the entire target-count
amplitude comes from $v_+$ and has norm at most $\|v_+\|$.
Clean approximation to the intended isometry has vector error at
least $\sqrt{2-2\sqrt{s/\lambda}}$ on every such input.

To attain (1), the partial isometry $A/\sqrt\lambda$ on
$\mathcal H$, extended by zero, belongs to the algebra. The
weight projector is spectral in the counts, and $\ker E$ is
spectral in $FE$. Use a unitary completion with a flag and
failure block the complementary support projector on input.
This maps $v_+$ to $Qv/\sqrt\lambda$ with clean flag and retains
$v_0$ on the original counts in the failure branch. Equivalently
one can amplify the [two-color block](triangular-gauge.md#what-is-still-missing-in-the-circuit)
between the input highest projector and the target weight
projector. The unique positive squared singular value of this
block is $(h+1)/(h+2)\ge1/2$. Attenuate its amplitude to $1/2$
and use one amplification step. This sharp success bound allows
coherent flags. No physical access to $v$ itself is assumed.

The [sparse tensor checks](../../../tests/test_pair_filter.py)
test the support decomposition and its norms on each pair at
heights two and three, with an explicit nonzero kernel component
on the second raising of the three-row square.
