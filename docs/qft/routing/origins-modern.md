# Where the modern one-letter transforms spend their gates

The $7/2$ and $5/2$ exponents come from different ways to
implement the same induction isometry. The choice of which
intermediate registers to materialize matters even more than the
choice between them. Section 3 gives a circuit obstruction for
the exposed induction interfaces. Section 4 derives an alternative
erasure formula that also works for a whole group of output shapes.
Both are deductions here, separate from the published bounds.

## 1. A common accounting

Use the [project convention](../README.md), up to exchanging the
two Young indices. At level $m$, condition on the old shape
$\lambda\vdash m-1$ and its spectator index. Set $d_\lambda$
equal to its irrep dimension. Representatives $t_j$ send $m$ to
$j$. With $\iota_\mu$ the isometric extension of a tableau by the
new box of $\mu/\lambda$, the desired square unitary is the
horizontal concatenation $U=[U_1\ \cdots\ U_m]$, where
$$
 U_j=\bigoplus_{\mu\succ\lambda}\sqrt{p_\mu}\,C_{\mu j},
 \qquad C_{\mu j}=\rho_\mu(t_j)\iota_\mu,\qquad
 p_\mu=\frac{d_\mu}{m d_\lambda}.                              \tag{1}
$$
Thus $U_j^\dagger U_i=\delta_{ij}I$. Each individual $C_{\mu j}$
is an isometry. The sum of the $p_\mu$ is one. The formula follows
by splitting the Fourier sum along a coset and using Young
branching. See [Bruinsma, Grinko and Ozols (BGO), §3.3](https://arxiv.org/pdf/2608.28569v2#page=9)
and [Rajakumar, Rathore and Zhou (RRZ), §3](https://arxiv.org/pdf/2612.17325v1#page=8).

The first three rows below count one- and two-qubit gates and
suppress logarithms in size and inverse error. The estimates use
the respective papers' register conventions.

| Construction | Repeated work at size $m$ | Gates at size $m$ | Gates summed through $n$ |
|---|---|---:|---:|
| [Kawano–Sekigawa circuit, revised by BGO, Lemma 5.22](https://arxiv.org/pdf/2608.28569v2#page=25) | One embedding at each $r\le m$, up to $\widetilde O(r^{3/2})$ gates per embedding | $\widetilde O(m^{5/2})$ | $\widetilde O(n^{7/2})$ |
| [Optimized Beals circuit, BGO, Fig. 6 and Lemma 4.5](https://arxiv.org/pdf/2608.28569v2#page=13) | $m-1$ sequential updates, each with linear cost up to logs | $\widetilde O(m^2)$ | $\widetilde O(n^3)$ |
| [Amplified induction, RRZ, Theorems 4.2–4.3](https://arxiv.org/pdf/2612.17325v1#page=13) | $\Theta(\sqrt m)$ forward or reverse attempts, each with a linear ladder | $\widetilde O(m^{3/2})$ | $\widetilde O(n^{5/2})$ |

**Versions and models.** [Kawano and Sekigawa's 2016 journal paper](https://www.sciencedirect.com/science/article/pii/S0747717115001157)
reports the progression from [ISSAC 2013](https://doi.org/10.1145/2465506.2465940)
at power four to $O(n^3\log n)$, or $O(n^3)$ with threshold
gates. The first row above is BGO's later explicit decomposition.
Their point concerns the coherent computation of a matrix
decomposition, an additional issue beyond threshold gates.
[BGO v2, Theorems 1.1 and 1.2](https://arxiv.org/pdf/2608.28569v2#page=3)
give $\widetilde O(n^3)$ depth and $\widetilde O(n^{3/2})$
qubits for both of their constructions in diamond norm.
[RRZ v1, §1.1 and Theorem 1.1](https://arxiv.org/pdf/2612.17325v1#page=3)
observe the possible tighter Beals space bound and claim
$\tfrac32 n\log_2 n+O(n)+\mathrm{polylog}(n/\epsilon)$ qubits
for their own algorithm. Their error analysis sums operator
errors. Their [Appendix B resource model](https://arxiv.org/pdf/2612.17325v1#page=18)
counts Toffoli-class operations and fixed rotations separately,
omitting Clifford gates and depth. Those numbers cannot be used
as a count of all Clifford+$T$ gates.

For power $3/2$, distinguish the [28 December Hexagon preprint](https://hexagonmath.org/2612.10654v1)
with $O(n^{3/2}\log^7(n/\epsilon))$ Clifford+$T$ gates from
the [local manuscript](../hexagon/main.tex) at log power five.
Both target the full transform. The [separate compiler note](../compiler/three-logs.md)
proposes a further logarithmic improvement. None of these are
costs for a single instance of (1).

## 2. What can be reused

**Kawano–Sekigawa.** Restricting an induction step back to the
subgroup splits off the matched letter and a smaller induction
step. In the [Mackey reconstruction, BGO §§5.2–5.5](https://arxiv.org/pdf/2608.28569v2#page=17),
unequal intermediate shapes give a deterministic relabeling.
At equal shapes the nontrivial unitary has dimension at most
$O(\sqrt r)$, indexed by corners. A dense implementation makes
$O(r)$ eliminations and coherently updates $O(\sqrt r)$ entries
per elimination. This is why the power $7/2$ appears. The
[project's streaming formulation](../induction/time-cuts.md)
exposes the Cauchy structure and routes the deterministic parts
separately. The reusable idea is to keep multiplicity labels
only where the two restrictions agree. Even a constant-cost
operation at every position of the two loops would still leave
a quadratic schedule.

**Beals via BGO.** Adjacent steps of the sequential erasure
combine two representation actions into the action of a
relative permutation. BGO's cyclic representatives make each
relative action a single sweep of adjacent generators
[§4.2, equations (28)–(29)](https://arxiv.org/pdf/2608.28569v2#page=13).
There is a simple limit to optimizing this part. In the literal
adjacent-swap model, visit the representatives in any order.
Their one-line lists must present every symbol in the last
position. Every pair of symbols therefore occurs in both
relative orders, costing at least $\binom m2$ swaps in total.
This is attained by visiting the successive suffix reversals
$[1,\ldots,i-1,m,m-1,\ldots,i]$ for $i=1,\ldots,m$.
If the final list is identity and the first list has $L$
inversions, at least $2\binom m2-L$ swaps are needed, since
every pair initially in order must cross twice. Thus BGO's
$(m-1)^2$ swaps are optimal under $L\le m-1$. This argument
prices only the relative actions in that model. A different
choice can move work into encoding, growth or digit controls.

**RRZ.** Their stable $t_j=(j,\ldots,m)$ permits one controlled
sweep. A mixer on the digit then puts the same scalar multiple
of every column (1) into the clean sector. No dependence on
the unknown input remains in the singular values. With
$$
 k_m=\left\lceil\frac{\pi}{4\arcsin(1/\sqrt m)}-\frac12\right\rceil,
 \qquad \theta_m=\frac{\pi}{4k_m+2},
$$
the success amplitude is deliberately reduced to $\sin\theta_m$
so an integer number of rotations succeeds exactly before
roundoff. Their [Theorem 4.3](https://arxiv.org/pdf/2612.17325v1#page=14)
counts $\sum_m(2k_m+1)(m-2)$ Young rotations. Shape-dependent
growth angles can be cached across attempts. Young angles
depend on evolving tableau data. Section 4 below asks how
much of the loss is caused by using a digit-only mixer.

## 3. A lower bound for exposing one-letter inductions

Suppose each level starts with an old Fourier state, independent
factorial digits and clean work, and ends with the new Fourier
state and clean work. Require the moving index in disjoint
registers for the contents of labels $1,\ldots,m$, as in
RRZ. Use bounded-arity gates, fixed wiring and an ordinary
binary register for $j$. Constant small error is allowed on
arbitrary coherent inputs **at the stated cuts**.

**Claim.** Every such schedule needs $\Omega(n^2)$ gates,
even if (1) is implemented from scratch with arbitrary
transversals. The same bound holds for the stable transversals
with the moving index stored instead as its row word. If the
forward and inverse attempt boundaries of the RRZ amplification
are also exposed, the lower bound becomes $\Omega(n^{5/2})$.

Here is the one-step witness. Take $\lambda=(m-1)$, so the
two output shapes are $(m)$ and $(m-1,1)$. On the hook the
grown tableau has its second-row box occupied by $m$. In the
standard representation on the zero-sum subspace of
$\mathbb C^m$ this is, up to sign,
$$
 h_m=\frac{e_1+\cdots+e_{m-1}-(m-1)e_m}{\sqrt{m(m-1)}} .
$$
The vector $h_a$ given by the same formula with $m$ replaced
by $a$ has second-row label $a$, by the successive zero-sum
subspaces. The hook weight is $(m-1)/m$. When $j=m$, every
transversal fixes $h_m$. When $j=1$, every transversal takes
it to the same vector with the exceptional coordinate at one.
Hence
$$
 \Pr(\text{second-row label }2\mid j=1)
       =\frac{m-1}{m}|\langle h_2,\rho(t_1)h_m\rangle|^2
       =\tfrac12 .
$$
For each $3\le i<m$ this event forces content $i-2$.
At $j=m$ the content is always $i-1$, including the trivial
branch. The same marginal distinction holds with the digit
still attached and after any mixer acting on the digit alone.

For the row-word witness use an old path alternating between
rows one and two, ending at $(a,b)$ with $a+b=m-1$ and
$a=\lceil(m-1)/2\rceil$. At $j=m$ the first $m-1$ row
labels stay fixed. At $j=1$ grow into row three, then take
the swap branch of the descending stable cycle at generators
$m-1$ through $3$. This leaves the new row word
$(1,2,3,P_3,\ldots,P_{m-1})$. The two remaining generators
give signs because the first three boxes now form a column.
Reaching row three at label three forces all the swaps just
specified. Its probability is exactly
$$
 \underbrace{\frac{a+1}{a+2}\frac{b}{b+1}}_{\text{growth by the hook formula}}
 \prod_{u=2}^a\left(1-\frac1{(u+1)^2}\right)
 \prod_{v=2}^b\left(1-\frac1{v^2}\right)=\tfrac13.
$$
The distances are from content $-2$ to columns $u$ in row
one and $v$ in row two. Each row label $4\le i<m$ therefore
has a constant marginal distinction.

Only $O(\log m)$ input wires can initially distinguish the
two digits. A wire untouched by all gates in the level retains
its input marginal. At least one wire per distinguished output
register must have been touched or already available among
the distinguishing input wires. Equivalently one may take the
union of the supports of the gates and the original digit.
Thus $\Omega(m)$ gates are needed. This proof allows wire
permutation by fixed relabeling. Errors of trace distance
$\delta$ on the state at both cuts can change a comparison
of the two differences by at most $4\delta$. The ideal old
states used for different levels need not arise on the same
input. Each is reachable by unitarity of the preceding prefix,
with all future digits fixed as desired. This suffices for a
fixed circuit with the stated error guarantee.

For the stronger claim let $A$ be the RRZ attempt including
the mixer and let $W$ denote one amplification round. For
each initialized $x$, the state $W^r A x$ is within Euclidean
distance $2r\theta_m$ of $A x$, up to a common phase, by the
[two-dimensional rotation](https://arxiv.org/pdf/2612.17325v1#page=12).
In the following round, the state immediately after the
inverse attempt is $A^\dagger (I-2\Pi_{\rm success})W^r A x$
up to phase. It lies within $2(r+1)\theta_m$ of $x$ by
reflection of that same angle. For $0\le r\le c\sqrt m$,
with $c>0$ small enough and $m$ large, both perturbations
are below $1/32$. Apply the preceding marginal argument to
the disjoint intervals **from round entry through the inverse
attempt**. Even with another $1/32$ trace error at each cut,
the two digits remain distinguishable on a linear number
of registers at entry and indistinguishable up to that small
error outside the digit at exit. Thus $\Omega(\sqrt m)$
intervals cost $\Omega(m)$ gates each. This also covers
an implementation optimized only for the states encountered
in those rounds.

These are bounds on particular exposed interfaces. They do
not apply to clean error only at the final answer, a data
structure that has yet to materialize the indicated registers,
or collective induction across many levels.

## 4. What if the eraser can also use the tableau?

A digit-only mixer has identical clean amplitude $\eta$ on
$m$ orthogonal digit states, so $m|\eta|^2\le1$. Consider a
more flexible architecture. Group the possible new shapes
into disjoint, nonempty sets $B$. Allow **any** contraction on
the joint digit and output tableau inside each group. It may
mix the new shapes within $B$. It must respect the division
between groups. First run a modified forward pass retaining
$j$ and using arbitrary positive proposal probabilities
$q_\mu$ in place of $p_\mu$ in (1). Let
$$
 V_{Bj}=\bigoplus_{\mu\in B}\sqrt{q_\mu}C_{\mu j},\quad
 U_{Bj}=P_B U_j,\quad q_B=\sum_{\mu\in B}q_\mu ,
$$
where $P_B$ projects onto the group. Seek the same clean
amplitude $\eta$ for the **original** target $U$ on every
input. The optimum in this model is
$$
                       |\eta|^2=\min_B q_B .                  \tag{2}
$$
Indeed let $F_B=[F_{B1}\ \cdots\ F_{Bm}]$ be the success
block of the eraser in group $B$. We need
$F_{Bj}V_{Bj}=\eta U_{Bj}$. Since
$V_{Bj}^\dagger V_{Bj}=q_B I$,
$$
 I\succeq F_BF_B^\dagger
    \succeq\frac{|\eta|^2}{q_B}\sum_j U_{Bj}U_{Bj}^\dagger
    =\frac{|\eta|^2}{q_B}I .
$$
Equality in the second inequality is attained by
$F_{Bj}=(\eta/q_B)U_{Bj}V_{Bj}^\dagger$. These contractions
can always be dilated algebraically. There is no efficient
dilation implicit in (2). With $b$ groups, choosing equal
proposal masses $q_B=1/b$ maximizes the success probability.

### The operation worth trying to accelerate

Take one group per shape and let $r$ be the number of addable
boxes. With flat proposal $q_\mu=1/r$, the optimal block has
adjoint
$$
       |y\rangle\longmapsto
       \sqrt{p_\mu}\sum_{j=1}^m |j\rangle
                     C_{\mu j}C_{\mu j}^\dagger |y\rangle .   \tag{3}
$$
It coherently measures the restriction to shape $\lambda$
after excluding each possible letter $j$, retaining the
physical tableau. Its output norm is one by (1). The success
probability of the whole attempt is $1/r$, even though the
target growth distribution may be extremely skewed.
Since $r=O(\sqrt m)$, the nominal amplification cost becomes
$O(m^{1/4})$ **if** (3) is available at the price of the
forward pass. This is not a gate improvement by itself.

In fact starting $j$ uniformly, rotating into the frame of
$t_j$, projecting onto the old shape, and rotating back gives
(3) divided by $\sqrt{m p_\mu}$. This is the
[fixed-branch inverse induction](../compiler/packed-children.md#2-a-projected-inverse-column)
with the representation action restored. To see the entire
accounting, suppose the available clean block for (3) has
scale $\beta_\mu\ge1$, meaning one obtains (3) divided by
$\beta_\mu$ with consistent phases. Its adjoint used directly
for erasure gives the target coefficient
$\sqrt{q_\mu}/\beta_\mu$ in each new shape. Choosing
$q_\mu=\beta_\mu^2/\sum_\nu\beta_\nu^2$ makes this constant.
The round count scales as $\sqrt{\sum_\mu\beta_\mu^2}$.
The uniform-tag construction has
$\sum_\mu\beta_\mu^2=m\sum_\mu p_\mu=m$, losing the entire
apparent improvement. A fast special implementation on a set
of total growth mass $1-\delta$ at constant scale would instead
give $O(\sqrt{r+m\delta})$ rounds, assuming comparable costs
and efficient proposal preparation.

The reusable part is the **sum of squared scales** and the
orthogonality used to get it. The same calculation holds for
a batched induction whenever the block of each input label
in each output sector is a scalar times an isometry. In the
presence of multiplicities this condition has to be checked.
For a specified sector it is the concrete test
$U_j^\dagger P_B U_j=p_B I$ for every $j$. Without that test
one cannot replace a matrix of overlaps by its average.
A worthwhile search is for large batches with this property
and a physical realization of (3) that does not first
project a uniform label. Applying the single-letter formula
at every level still faces §3.

### Checks

Using the [independent dense and streaming references](../../../experiments/streaming_induction.py),
I checked the two probabilities in §3 at $m=4,\ldots,12$.
For each old partition at $2\le m\le7$ and each nonempty
subset $B$ of its addable shapes, I took $q=p$ and checked
the optimal group operator at $\eta=\sqrt{q_B}$ locally.
Across 155 subsets the maximum entrywise discrepancy in
$F_BF_B^\dagger=I$ and $F_{Bj}V_{Bj}=\eta U_{Bj}$ was
$1.23\cdot10^{-15}$ or less. These are small matrix checks.
