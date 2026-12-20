# Coherent repair of a small fraction of failed matrix corners

This is a circuit lemma for independent child calls in a recursive
simulation. Suppose $J$ disjoint packets have a common public
schedule for raw unitaries $U_j$. Site names, durations and other
arguments may be packet parameters or shared read-only controls.
Within each control sector the data of distinct packets are
disjoint, with arbitrary initial entanglement. Use the same
input and output clean space $P$ in each packet, consisting of
all data and blank work. Any fixed changes of layout can be
included in the raw calls. Assume the clean corner, written as
a data operator, satisfies
$$
               \|P U_j P-sV_j\|\le e,\qquad
       s=\sqrt{1-q^2},\qquad 0<q\le 1/2                       \tag{1}
$$
for unitaries $V_j$ and common known $q$. All bounds are uniform
in the controls. We assume the schedule implements the same
selectable operation on any packet in any public slot, including
controlled use and its literal inverse. Each packet carries all
the parameters needed to select its operation. The model gives
no free indexed access to the $J$ packets.

For $0<\xi\le1/2$, put
$$
 K=\min\!\left\{J,\,
      \left\lceil 2Jq^2+2\log_2(8/\xi)\right\rceil\right\}.
$$
Then $\bigotimes_j V_j$ has a clean implementation using
$$
 \boxed{\displaystyle J+O(K/q)\ \text{raw calls},\qquad
   \text{error}\ \le\ \xi+O((J+K/q)e/q).}                    \tag{2}
$$
The first $J$ calls are a single ordinary parallel layer,
each charged exactly once. The remaining calls can use
controlled schedules. Here and below the error is vector norm
on the entire clean subspace, with an arbitrary reference and
with all work included. The physical adjoint satisfies the same
bound in reverse. The logarithm in $K$ is independent of $e$.

## 1. Repairing a known failure

For now suppose $e=0$. Work in one fixed control sector.
Write $\iota$ for the clean inclusion. There is an isometry
$B_j$ into the failed space $I-P$ such that
$$
               U_j\iota=s\iota V_j+qB_j,\qquad
               P U_j^\dagger B_j=q\iota .                      \tag{3}
$$
Indeed the first equality defines $B_j$, whose Gram is identity
by unitarity. Taking the clean part of $U_j^\dagger U_j\iota$
gives the second equality. Thus the failed component still
contains the entire input with a known amplitude for recovery.

Starting from $B_j z$ we first recover $\iota z$ using
$O(1/q)$ calls. The trial is $U_j^\dagger$ from $I-P$ to $P$.
Its corner has singular pair $(B_j z,\iota z)$ with singular
value $q$ by (3) and its first equality projected onto $I-P$.
There is no need to recognize the image of $B_j$ separately.
For example put $r=\lceil 1/q\rceil$ and
$\theta=\pi/(4r+2)$. Thin the trial's good amplitude by
$\sin(\theta)/q\le1$ with a fresh flag. Use the input projector
$(I-P)$ with the flag blank, the output projector $P$ with
the good flag, and the trial with this attenuation. On every
singular pair the trial prepares good amplitude $\sin\theta$.
After each round the angle increases by $2\theta$ by reflecting
with sign minus on the good output, then with sign plus on
the trial image of the input space and minus on its complement.
The latter reflection uses the inverse trial, the input
reflection and the trial. The final angle is $\pi/2$, so the
recovered vector is exactly $\iota z$ with positive phase.
Use the same two-projector construction next on $U_j$ from
$P$ to $P$, attenuating $s$ to $1/2$ and taking one round.
This gives $\iota V_j z$. Flags are chosen good at zero or
reset to zero by a fixed flip. The entire repair has the
relative phase of the original good branch.

## 2. A single routing of the failed packets

Apply every $U_j$ once and coherently copy the bit for failure
$I-P$ to a separate register. For each failure string $a$, the
amplitude is $s^{J-|a|}q^{|a|}$ times the tensor product of
the corresponding isometries $\iota V_j$ or $B_j$ on the
original data. This follows by multilinearity even on
entangled inputs. The distribution of $|a|$ is
$\operatorname{Bin}(J,q^2)$ and is independent of the controls.

Move the failed packets to the front by reversible stable sorting
controlled by $a$, carrying their data, raw work and private
parameters together. In each of the first $K$ slots repair a
failure by §1 if present, then undo the routing. The original
string $a$ is kept through this whole operation. The failure
predicate after a repair is **not** used to erase the old bit.
If every failed packet had been repaired we would have exactly
the desired data and blank packet work, tensored with
$(s|0\rangle+q|1\rangle)^{\otimes J}$. Apply inverse product
preparation to the failure register.

The omitted repairs can cost at most twice the square root of
the probability of more than $K$ failures, by orthogonality
of the flag strings before the last unpreparation. For $K<J$,
$$
   \Pr(|a|>K)\le 2^{-K}\mathbb E\,2^{|a|}
         =2^{-K}(1+q^2)^J\le 2^{-K}\exp(Jq^2)\le(\xi/8)^2 .
$$
The overflow is zero for $K=J$. This leaves ample room for
the other synthesis errors in $\xi$.

## 3. Linear stability for imperfect raw calls

We need an estimate linear in the corner error when this lemma
is used repeatedly. Merely taking square roots of a success
probability error at each recursive level could require very
high precision.

Drop the packet subscript. Put $F=U\iota$, $A=\iota^\dagger F$,
$L=(I-P)F$. By (1),
$$
       \|L^\dagger L-q^2 I\|=\|s^2 I-A^\dagger A\|\le2e .
$$
For $e\le q^2/100$ write $L=B\sqrt{L^\dagger L}$ with
$B$ isometric. The exact isometry $G=s\iota V+qB$ satisfies
$\|F-G\|\le e+2e/q$, by rationalizing the scalar square roots.
There is a unitary $W$ with $WF=G$ and
$\|W-I\|\le6\|F-G\|$. For a direct construction take
$$
   X=GF^\dagger+(I-GG^\dagger)(I-FF^\dagger).
$$
Then $XF=G$, $X^\dagger G=F$ and
$\|X-I\|\le3\|F-G\|<1$. Its unitary polar part $W$ still
maps $F$ to $G$ since $X^\dagger X F=F$, and
$\|W-X\|\le\|X-I\|$ by the singular values. Thus $WU$ is
an exact-corner unitary within $O(e/q)$ of the actual
unitary **on the whole packet**, including all failed states.
This replacement is for analysis only. It applies in direct
sum over controls and commutes with the interpretation of a
packet's name after routing.

Compare every actual call and adjoint with this exact
replacement by a unitary hybrid over the query count. This
costs $O((J+K/q)e/q)$ in vector error, proving (2) even though
the nested circuit uses failed states as inputs. For larger
$e$ the bound holds by increasing the absolute constant, since
the right side already bounds two when the constant is large
enough. To see this when $J\ge1$, use $K\ge1$.
Applying the physical inverse to the forward error proves the
clean bound for the inverse on the ideal image.

## 4. Nonquery cost and use in a recursion

Let $w$ be the full width of a packet including all the raw
unitary's work and private control fields. For the sorting,
compute one permutation from the failure flags and public indices.
Use a bitonic network with recorded swap bits on these short
keys, apply the swaps to the payloads, and reverse the swaps
after repair. No payload bit gets a sorting history. Each clean
test and reflection uses $O(w)$ gates with $O(w)$ reusable
scratch by reversible AND. For $D=\lceil\log_2((J+2)/(q\xi))\rceil$,
additional gates are bounded by
$$
   O\big((J\log^2(2J)+K/q) w
                   +(J+K/q)\operatorname{poly}(D)\big).
$$
Besides the $Jw$ packet wires, the scratch is
$O(w+J\operatorname{poly}(D))$ by processing the repairs in
succession. Private copies of shared control bits, if used,
can be counted in $w$ and cleared after inverse routing.
Compute the public rotations in §1 and the final
unpreparation to total error below $\xi/2$ by sharing the
tolerance over their occurrences, using the same literal
inverse in each trial. This assumes $q$ and its functions can
be evaluated to the required accuracy in $\operatorname{poly}(D)$
work, as for a public reciprocal integer. The normalizations
are known in advance. No conditional schedule or branch
probability has to be estimated from the data.

For instance, with a common $\Lambda\ge2$,
$q=\Lambda^{-3}$, $J\ge\Lambda^{10}$ and
$\log(1/\xi)=O(\Lambda^2)$, the number of raw calls is
$J(1+O(\Lambda^{-3}))$. The multiplicative error loss on $e$
is polynomial in $\Lambda$ if $J$ is as well. These estimates
are local to the sibling group. Using them in a concrete
recursion also requires a bound on the work in each packet,
a selectable common schedule, and a separate argument for
the number of layers of children.

The [matrix tests](../../../tests/test_sparse_repair.py) apply
both amplification sequences to explicit complex trials, sum the
projected output over all failure histories on three packets,
and check the exact polar replacement for perturbed trials.
