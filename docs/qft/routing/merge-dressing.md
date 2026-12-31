# Transporting a moving kernel after aligning the group action

The [two-letter correction](merge-exit.md#12-the-smallest-failure-of-a-common-correction-angle)
has two jobs. It must intertwine the exchanges, and it must
put the symmetric prefix in the correct width sector. There is a
way to perform both continuously, even when the width condition
changes along the path. The correction for the second job uses
a filtered integral of commutators. Its long-time cost is small
when the leading Hamiltonian is a sum of single-site operators.

## 1. Transport lemma

Use a fixed code on $M\le k$ records of polylogarithmic width,
a real orthogonal representation $R_s$ of a finite group,
and a real symmetric nonnegative operator $H_s$ on the code,
for $0\le s\le s_*\le1$. Assume the following on the code.

* $H_s$ commutes with $R_s$, has kernel projector $Q_s$ and
  has all other eigenvalues at least $1/2$. The families are
  continuously differentiable.
* A real skew generator $A_s$ satisfies
  $R_s'(u)=[A_s,R_s(u)]$ for every group element $u$.
  The average $\mathbb E_u R_s'(u)R_s(u)^\mathsf T$
  is such a generator by differentiating the group law.
* $H_s,H_s',A_s$ have polynomially bounded norm. There are
  local expansions as in §3 for all three to sufficiently
  high inverse polynomial precision in $k$.

**Conclusion.** For any fixed $c>0$ the construction below gives
a real orthogonal evolution which, on the code, follows the
group action and transports the kernel up to error $O((k+2)^{-c})$.
More precisely there is a reference evolution on the code
that intertwines $R_0,R_s$ exactly, with the same kernel
error. An implementation of the local approximation to
this evolution costs $\widetilde O(k)$ gates, using
[shared partition simulation](../reductions/shared-partition.md).
Sections 3–4 give the size condition on the perturbation
and the implementation at arbitrary circuit accuracy.

Suppose a desired frame $D_s$ in $Q_s$ is a continuous
real isometric intertwiner for a fixed input representation,
and the real intertwining space into $Q_s$ is one-dimensional
on each input type. In particular the input types are
multiplicity free here. Start with $D_0$, fixing its real
sign on each type by continuity. The kernel projection of
the reference transport is then a **positive** scalar times
$D_s$ on every type. It is enough to approximate this frame
to constant operator error and then perform the real group
average, projection and polar of
[the physical output](merge-exit.md#7-removing-the-entire-remaining-error-at-once).
The latter circuit supplies the final clean accuracy $\epsilon$.
In this use the truncation orders and the allowed perturbation
size depend on $\log(k+2)$, independently of $\epsilon$.

## 2. The generator and its signs

Temporarily drop the subscript $s$. The covariant derivative
$$
                     D=H'-[A,H]                               \tag{1}
$$
is real symmetric and commutes with $R$. Here $D$ by itself
denotes an operator, distinct from the frame $D_s$.
Indeed differentiate $[H,R]=0$ and substitute $R'=[A,R]$.
For positive $\sigma,T$ set
$$
 \begin{aligned}
  w(t)&=\operatorname{erfc}\big(t/(\sqrt2\sigma)\big),\\
  B&=\frac{i}{2}\int_0^T w(t)
       \left(e^{itH}D e^{-itH}-e^{-itH}D e^{itH}\right)\,dt,\\
  U'&=(A+B)U,\qquad U(0)=I .
 \end{aligned}                                                 \tag{2}
$$
The factor $i$ gives a real skew matrix, and $[B,R]=0$.
Consequently $U^\mathsf T R_s(u)U=R_0(u)$ for every $s$.

On an energy difference $x$, the infinite-time version of
$B$ multiplies the matrix element of $D$ by
$$
             -\int_0^\infty w(t)\sin(tx)\,dt
                 =-\frac{1-\exp(-\sigma^2x^2/2)}{x}.
$$
At zero this means zero. The formula follows by integration
by parts using the characteristic function of a centered
normal with variance $\sigma^2$. The kernel-to-complement
block of the desired rotation is $-H_\perp^{-1} D Q$ after
restricting its range to the complement. Here $H_\perp$ is
the restriction of $H$ to $I-Q$. Indeed $HQ=0$ gives
$$
       (I-Q)Q'Q=(I-Q)AQ-H_\perp^{-1}(I-Q)D Q.
$$
The diagonal blocks of $Q'$ vanish. Since the input energy
of this block is exactly zero, the approximation error is
bounded directly by **one-sided** functional calculus, with
no dimension factor. In operator norm
$$
 \| Q'-[A+B,Q]\|
       \le \left(2e^{-\sigma^2/8}
               +\sqrt{2/\pi}\,\sigma e^{-T^2/(2\sigma^2)}\right)
             \|D\| .                                           \tag{3}
$$
For the second term integrate the Gaussian tail defining
$w$ in the opposite order. The two adjoint off-diagonal
blocks have the same norm and form a self-adjoint matrix
of that norm.

Choose $L=\lceil\log_2(k+2)\rceil$, $\sigma^2=T=C L$
with a sufficiently large integer $C$ depending on $c$
and the polynomial norm bound. The right hand side of (3)
is $O((k+2)^{-c})$. Integrating
$(U^\mathsf T Q_s U)'$ shows that
$\|Q_s-U Q_0 U^\mathsf T\|$ obeys the same bound.
In particular $Q_s U D_0$ has singular values close to
one, and its real scalar relative to $D_s$ on each type
never vanishes. That scalar starts at one. This proves
the orientation claim. If the starting sign has a factor
common to both axes, such as $(-1)^l$, it cancels on
their tensor product.

## 3. A sufficient local hypothesis

Use lists of $p$ ordered sites, chosen independently and
uniformly with replacement. A family of scale $b_p$
represents
$$
             M b_p\, \mathbb E_{i_1,\ldots,i_p}
                            C_s(i_1,\ldots,i_p),               \tag{4}
$$
where $C_s$ is a contraction on the named sites with
a unit-scale clean block. Repeated names always address
the same register. An extra selector over local operations
can be included in $C_s$. The aggregate scale is the sum
of $b_p$ over all lengths. Use computable public majorants
for these scales. A constant term may include a dummy
site. Assume $\operatorname{poly}(L)$ gate cost per local
block to polynomially many bits of precision, allowing
polynomial dependence on extra precision bits as needed.
The $s$ Lipschitz constants may be $2^{\operatorname{poly}(L)}$.

Write the approximations to $A,H,H'$ as
$\widetilde A,\widetilde H=H_0+V,\widetilde H^{\,\prime}$.
The last expression denotes the approximation to $H'$,
which need not be the derivative of the truncated $H$.
The local hypotheses are as follows.

* $H_0$ is a sum of bounded single-site real symmetric
  terms, independent of $s$, with efficient local
  exponential blocks. This has length one and scale
  $B_0=O(1)$.
* $\widetilde A,V,\widetilde H^{\,\prime}$ are expansions
  (4) with $1\le p\le P=\operatorname{poly}(L)$ and
  aggregate scales $B_A,B_V,B_{H'}=\operatorname{poly}(L)$.
  The perturbation satisfies
  $$
                        2P^2 T B_V\le1/4 .                    \tag{5}
  $$
  These matrices are respectively real skew, real
  symmetric, real symmetric, and have error at most
  $\xi$ as maps from the code into the entire register.
  Take $\xi$ a sufficiently small inverse polynomial in
  $k+2$. Symmetric or skew parts of local formulas may be
  taken provided the approximations and their adjoints
  obey these bounds.

The ordered exponential of (2) built with the local
approximations differs from the reference on code inputs
by $\xi\,\operatorname{poly}(k+2)$. Indeed (4) first gives
a polynomial global norm bound for each approximation.
This bounds the error in the products of (1), by using
an ideal suffix on code inputs. For the exponentials
of $H$ one application of Duhamel gives error at most
$|t|\xi$ on the code. The same product comparison with
ideal suffixes in (2), integration up to $T$, and a
further Duhamel estimate for $U$ give the assertion.
The individual list terms need not preserve the code.

The inequality (5) is mild when the expansions are in
a small parameter. For example take truncation order
$n_*=\Theta(L)$, $P=O(n_*)$, and suppose the coefficients
of $V$ at positive order $n$ have list scale at most
$(C_1 n)^{C_2 n}$ multiplied by $s^n$, where $C_1,C_2$
are constants. Then
$B_V\le\sum_{n\ge1} ((C_1 n_*)^{C_2}s_*)^n$
for the truncated sum. Taking $s_*\le c_3 L^{-C_2-4}$
with small enough $c_3$ gives (5), including any fixed
constants in $T,P$. A shift by one power for
$\widetilde A$ or $\widetilde H^{\,\prime}$ and a factor
$n$ still yields polylogarithmic scale. This example
assumes a separate finite-order remainder estimate to
the stated precision. It requires no convergence of
the infinite perturbation series.

## 4. Filter synthesis on a short list of sites

For two sums as in (4) with lengths $a,b$ their
commutator has length $a+b-1$ and scale at most
$2ab$ times the product of their scales. As in
[the connected expansion](merge-peel-wide.md#11-conjugation-and-connected-commutators),
disjoint lists commute. For the other pairs select the
first equal pair of slots in lexicographic order,
identify the two names and sample all remaining slots
independently. Test that the chosen pair really was
first. Further coincidences are allowed. The equality
costs $1/M$ which cancels precisely one factor $M$ in
(4). The two multiplication orders and signs account
for the factor two. In particular the approximation
to (1) has length at most $2P$ and scale at most
$$
                  B_D=B_{H'}+2P^2 B_A(B_0+B_V).               \tag{6}
$$

To conjugate this $\widetilde D$ by
$e^{it(H_0+V)}$, first work in the interaction picture.
Write $W(t)=e^{-itH_0}e^{it(H_0+V)}$. Then
$W'=iV_t W$ with $V_t=e^{-itH_0} V e^{itH_0}$.
Every local term of $V_t$ is implemented by conjugation
on just its support, as is the final conjugation by
$e^{itH_0}$. The $q$th term for
$W(t)\widetilde D W(t)^\dagger$ is
$$
   i^q\!\!\int_{0<t_q<\cdots<t_1<t}
       [V_{t_1},[\cdots,[V_{t_q},\widetilde D]\cdots]]
             \,dt_q\cdots dt_1 .                               \tag{7}
$$
For the negative time use the opposite signs throughout.
Before inserting bracket $j$ counting from inside,
the inner length is at most $(j+1)P$. Thus a term of
order $q$ has length at most $(q+2)P$, and **after**
the time integral its scale is at most
$$
   B_D\frac{T^q}{q!}\prod_{j=1}^q 2(j+1)P^2 B_V
            = B_D(q+1)(2P^2 T B_V)^q .                         \tag{8}
$$
The factorial from chronological ordering cancels
the growing number of overlapping choices. The full
scale for $B$ in (2) is at most
$T B_D \sum_{q\ge0}(q+1)4^{-q}$.
Truncating after $q_*=O(L)$ costs
$O(M T B_D(q_*+2)4^{-q_*})$ in norm. This suffices
for the inverse polynomial transport accuracy. The
truncated integral is real and skew by the opposite
signs in (2), or we can take the real skew part.

Here are details to ensure a circuit realizes (8)
without enumerating histories. Select order by its
upper weight there, and lengths for $\widetilde D$
and each $V$ by their respective scales. For fixed
order the output length is the sum of all lengths
minus $q$. The distribution conditioned on that sum
uses a convolution table of polynomial size. For
each bracket, choose an outer slot among $P$ and
an inner slot among $(j+1)P$ with rejection of excess,
paying exactly the majorants of (8). Carry out all
first-equality tests on the resulting list. The
order of the products uses a bit per bracket to put
the new factor on the left or the right of the current
product, with the appropriate sign.

Choose $t$ uniformly on $[0,T]$ and attenuate by
$w(t)(t/T)^q$. Obtain the times in (7) by sorting
$q$ independent uniform fractions and scaling by
$t$. Reversibly retain the choices for uncomputation.
All these operations need polynomial cost in $L$ and
the precision bits. For example $w$ can be computed
by integrating the Taylor expansion of the Gaussian
on a rescaled interval of length $O(\sqrt L)$ with
guard bits. Binary uniform grids for the time integrals
give arbitrarily small error by Lipschitz bounds.
Sorting is Lipschitz on the real fractions in maximum
norm. Only the sorted values enter the integrand, and
the biased weights in (8) have already paid the volume.

Finally a list of length at most $(q_*+2)P$ and
aggregate scale polynomial in $L$ fits the local
hypotheses of shared partition simulation. Condition
on $b$ distinct names as in
[the reservoir sampling rule](merge-reservoir.md#2-a-sampling-rule-for-smooth-expressions-in-averages).
Their support is a uniform $b$-subset. Given that set
the list is a uniform onto word, sampled by a polynomial
completion table. The normalization conversion
$M/\binom Mb=b/\binom{M-1}{b-1}$ costs at most a
polylogarithmic factor. Include the term
$\widetilde A$ along with (2). All local blocks have
time Lipschitz constants at most $2^{\operatorname{poly}(L)}$
by the stated hypotheses and polynomial length of the
formulas. Shared partition simulation gives the stated
quasilinear cost, with polynomial dependence on the
logarithm of the required circuit precision. The large
matrix exponentials in (2) are used only in the proof.

## 5. Finite checks

The [reference](../../../experiments/merge_dressing.py)
uses both real lines for the [two-letter example](merge-exit.md#12-the-smallest-failure-of-a-common-correction-angle)
at $s=1/k$. On each high branch the adjacent exchange
is the two-by-two Young matrix. The high-first block
of $P_1$ is $I-ee^\mathsf T$ in the real gauge with
positive components of $e$, and the low-first block
vanishes. Then $H=P_1+R(s_1)P_1 R(s_1)^\mathsf T$.
The desired columns have exchange signs $+1,-1$ and
high-first amplitudes proportional to $e$. This supplies
an independent endpoint for the numerical integration.
For $h=2,k=10$ the rotation by $A$ alone intertwines
the exchange but leaves operator error $0.169714$ on
the two columns. Adding $B$ at $\sigma^2=T=48$ gives
error approximately $2.13\cdot10^{-10}$.

The [tests](../../../tests/test_merge_dressing.py) also check
the derivative of the kernel projector, the one-sided
bound with nearly equal excited energies, and (7) through
order ten against direct conjugation in a noncommuting
two-qubit example. They do not compile the shared
partition recursion.
