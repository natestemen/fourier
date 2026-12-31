# A lower bound for normalized permutation dynamics

Can a single coherent evolution recover a Young index by combining all
the Jucys–Murphy measurements? Consider the normalization used by the
[shared-partition simulation](../reductions/shared-partition.md).
Allow different time-dependent interactions at every subset of sites,
arbitrary coefficients in each local permutation algebra, arity up to
a polynomial in $\log n$, and overlapping intervals at all scales.
There is a **superlinear lower bound in this model** even for reading
one index with arbitrary residual states.

| Allowed interactions | Necessary integrated volume |
| --- | --- |
| Pairs with arbitrary diagonal workspace controls | $\Omega(n^{3/2})$ |
| Polylogarithmic arity with the same controls and a shared polylogarithmic number of writable qubits | $\widetilde\Omega(n^{9/8})$ |

The bounds hold along $n=17s^2$ at fixed small error. Volume counts the
sites in each normalized pulse times its incident budget. The result
also survives interleaving quasilinearly many adjacent queries and
ordinary normalized JM queries. The obstruction applies already in the
regular representation.

**Scope.** This rules out a quasilinear volume schedule in the model.
There is no lower bound here on the number of gates for a general
circuit, or even on the gates for simulating any particular trajectory.
The [short exchange schedule](content-pulses.md) uses unit strength
on each pair, which can have large volume. Direct arithmetic on the
word, changes of encoding and unrestricted routing are additional
resources. The proof gives a reason to pursue those resources.

## 1. Model

Choose one representation factor of $S_n$. Write permutations for their
unitaries on that factor. Workspace-only gates are free. In a workspace
control block one contribution to the Hamiltonian is
$$
 H_{I,r}=\frac{\gamma_{I,r}}{\binom{m-1}{r-1}}
           \sum_{S\subseteq I,\ |S|=r} B_S,\qquad m=|I|,\quad 2\le r\le m .
 \tag{1}
$$
Here $I$ is an interval of positions in the tableau order,
$\gamma_{I,r}\ge0$, and $B_S$ is a contraction in the regular norm of
the complex group algebra of $S_S$, the permutations supported on $S$.
It can be matrix-valued on one common side register of dimension $D$.
All terms of this contribution use the same side register. In the
first row of the table $r=2$ and $D=1$. In the second row both $r$ and
$\log D$ are at most $\operatorname{polylog}(n)$. Other workspace can
select arbitrary direct sums. Thus one can change the couplings,
intervals and even side register between blocks or times. Every block
must have the stated form. Arbitrarily many contributions may be
summed. The total generator is Hermitian.

Charge the time integral of the sum of $m\gamma_{I,r}$, taking the
maximum over coherent alternatives at each time. If adding terms with
different control bases, add their separate charges. Denote the
integrated volume by $V$. Durations and signs may be absorbed in the
weights and contractions. A set of noncontiguous sites can be used
with its own normalization if it is charged the span of the set, by
the same proof below.

We require isometry error at most $10^{-3}$ from outputting the
tableau in a separate register on arbitrary inputs, including
superpositions. The residual for each tableau may be arbitrary.
The representation factor is accessed only through (1) and the
optional extra queries in §5. In particular a second writable copy
of all the physical sites which interacts with the chosen factor
at each site would be a different model. The common writable
register in (1) is an allowance in the lower bound. The simulation
theorem itself requires locality on the records.

## 2. A reversed Gram matrix for a star

Let every constituent have width and height at most $K$. This
property persists under restriction to any smaller symmetric group.
Fix a center $i$ and a disjoint leaf set $L$. Write $X_j=(ij)$.
On the tensor product of a leaf index and the representation, define
$$
 G_{jk}=X_k X_j,\qquad
 F_{jk}=\begin{cases}(jk)&j\ne k,\\0&j=k.\end{cases}
$$
Then
$$
 G=1+\operatorname{diag}(X_j)F,\qquad \|G\|\le K+1.             \tag{2}
$$
The order of the two factors matters. The ordinary block Gram matrix
$[X_jX_k]$ has norm $|L|$.

For the bound, let $C_M$ be the sum of transpositions in $M$.
On the leaf index and representation acted on simultaneously by
$S_L$, its central transposition sum equals
$F+\operatorname{diag}(C_{L\setminus\{j\}})$. Indeed a transposition
either fixes the index or changes it to the other endpoint. The
simultaneous action is induced from the representation on one fiber
$j_0$ restricted to $S_{L\setminus\{j_0\}}$. To see this, transport
each vector of the reference fiber by any permutation sending $j_0$
to $j$. The ambiguity is exactly the stabilizer action. Split the
reference fiber into irreducibles $[\mu]$. On each induced summand
the diagonal term is the content sum of $\mu$. By Young branching
the simultaneous central sum has the eigenvalues of the shapes
$\mu+\square$. The difference is the content of that box, bounded
in absolute value by $K$ since $\mu$ is a subdiagram. This proves
$\|F\|\le K$ and (2).

For $g$ stars on pairwise disjoint sets of positions, put
$X_{\bf j}=\prod_{a=1}^g X^a_{j_a}$. For **arbitrary scalar arrays**
$\alpha$ we get
$$
 \left\|\sum_{\bf j}\alpha_{\bf j}X_{\bf j}\right\|
       \le (K+1)^{g/2}\|\alpha\|_2 .                           \tag{3}
$$
Indeed the squared output norm on $\psi$ is the quadratic form of
$\prod_a G^a$ on $\overline\alpha\otimes\psi$. Each factor has a
separate leaf index and their representation entries commute across
stars. Interchanging the two dummy tuples proves the quadratic form
identity. Submultiplicativity and (2) prove (3).

## 3. A star with a small writable register

For arbitrary contractions $Y_j$ of dimension $d$ and $N=|L|\ge1$, set
$$
 T=N^{-1}\sum_{j\in L} Y_j\otimes X_j .
$$
For every even $k\ge2$ put $u=\max(k^2,k(K+1))/N$. Then
$$
 \|T\|\le \min\left(1,\big((k+1)d^2\big)^{1/k}u^{1/4}\right).
 \tag{4}
$$
In particular $k$ of order $1+\log d$ suffices. Assuming $u\le1$,
let $P=(T^\dagger T)^{k/2}$. Positivity gives
$\|P\|\le d\|\operatorname{Tr}_{d}P\|$ with unnormalized trace.
For example, split an input vector into its $d$ components, apply
$P^{1/2}$ to each separately and use Cauchy–Schwarz. The partial
trace is $d$ times a sum of the form
$$
 N^{-k}\sum_{j_1,\ldots,j_k}\alpha_{j_1,\ldots,j_k}
                      X_{j_1}\cdots X_{j_k},\qquad |\alpha|\le1,
 \tag{5}
$$
since each traced product on the side register has norm at most one.

Group by the partition of the $k$ indices into equal labels. A
partition with $b=k-\ell$ distinct labels can be specified by the
$\ell$ nonfirst occurrences and the first occurrence for each. There
are at most $k^{2\ell}$ such partitions. At most $2\ell$ occurrences
belong to nonsingleton classes. Of the consecutive pairs
$(1,2),(3,4),\ldots$, choose
$g=\max(k/2-2\ell,0)$ in which both labels occur just once.
For each chosen pair use
$$
                X_a X_b=X_b(ab).
$$
The $(ab)$ can move to the far right because neither label occurs
again. Fix all labels except the first member $a$ of each chosen
pair. The prefix is now a fixed unitary. What remains is a sum over
distinct choices of $g$ leaves for $g$ fixed centers $b$.

Color the available leaves independently and uniformly with $g$
colors and require leaf number $p$ to have color $p$. Each legal
tuple survives with probability $g^{-g}$. For each coloring (3)
applies to disjoint stars. If the color class sizes are $N_p$, the
unrestricted sum has norm at most
$$
       g^g(K+1)^{g/2}\max\prod_p\sqrt{N_p}
            \le \big(gN(K+1)\big)^{g/2}.
$$
Use 1 for $g=0$. There are at most $N^{b-g}$ choices for the fixed
labels. Including the normalization and partition count, the norm
in (5) is at most
$$
 \sum_{\ell=0}^{k-1}(k^2/N)^\ell
      \big(k(K+1)/N\big)^{\max(k/4-\ell,0)}
 \le (k+1)u^{k/4}.
$$
Taking $k$th roots proves (4). For $u>1$ use the triangle inequality.

The dimension restriction has content. With a full second copy of
a real Young module available, choose $Y_j=X_j$. Every
$X_j\otimes X_j$ fixes the normalized maximally entangled vector,
so the average has norm one.

## 4. Grouping an arbitrary local algebra

Fix $i\in I$. In each $B_S$ retain only permutations moving $i$,
and let $M_i$ be their contribution to (1). Write $N=m-r+1$.
For any even $k\ge2$, (4) gives
$$
 \|M_i\|\le \gamma_{I,r}(r-1)^2
     \min\left(1,\big((k+1)d^2\big)^{1/k}
        \left(\frac{\max(k^2,k(K+1))}{N}\right)^{1/4}\right),
 \qquad d=D(r-2)! .                                          \tag{6}
$$

Here are the details avoiding an arity factorial in front of the
bound. The projection $E_H$ retaining the coefficients in a subgroup
$H$ is contractive in the regular norm even with matrix coefficients.
It compresses the regular matrix to the subgroup basis. For a fixed
$j\in S\setminus\{i\}$, put $U=S\setminus\{j\}$. The part with
$\pi(i)=j$ equals
$$
  B_{U,j}(ij),\qquad B_{U,j}=E_{S_U}\big(B_S(ij)\big).
$$
This holds because $\pi(ij)$ fixes $j$ exactly in that case.
Split once more according to the image $a$ of $i$ in $U$ to get
$$
 B_{U,j}=\sum_{a\in U} (ia) C_{U,j,a},\qquad
 C_{U,j,a}=E_{S_{U\setminus\{i\}}}\big((ia)B_{U,j}\big),
$$
with $(ii)=1$. Each $C$ is a contraction.

Fix $U,a$ and average over $j\in I\setminus U$. The factor $(ia)$
can be pulled out on the left. The $C$ terms live on the side
register and the spectator positions $U\setminus\{i\}$. Restrict to
the direct product of the symmetric group of those positions and
that of the complementary positions. In each irreducible tensor
factor the spectator dimension is at most $(r-2)!$, and the
complement still has width and height at most $K$. Multiplicity
spaces are untouched. Thus (4) applies with dimension at most $d$.
The sum over $a$ costs $r-1$. Summing over $U$ containing $i$ costs
another $r-1$ since
$$
 \binom{m-1}{r-2} N \big/ \binom{m-1}{r-1}=r-1 .
$$
This proves (6). With $k$ the smallest even integer at least
$2+2\log d$, the dimension factor is bounded by an absolute constant.
In the stated polylogarithmic regime (6) is
$\widetilde O(\gamma_{I,r}(K/m)^{1/4})$, including $m<2r$ by the
trivial bound.

For scalar pairs there is a stronger estimate
$\|M_i\|\le 4\gamma_{I,2}K/(m-1)$. Every subset sum of a single
star is a conjugate JM element on a smaller symmetric group, hence
has norm at most $K$. Split complex weights into positive and
negative real and imaginary parts and integrate their threshold
subsets between zero and one.

## 5. Applying the smooth witness at every scale

Use [the full-star witness, §2](../recoupling/generator-barrier.md#2-a-smooth-sum-of-full-stars).
On $\lambda=((9s)^s,s^{8s})$, $n=17s^2$, put $K=9s$,
$R_i=(8s)^{-1}\sum_{j\ne i}(ij)$ and
$$
 A=\sum_i a_i R_i,\qquad
 a_i=\min\!\left(1,\max\!\left(0,
        \frac{i-15s^2}{\lceil s^2/128\rceil}\right)\right).
$$
The cited calculation gives $\|R_i\|=1$, $\|A\|\le 2s^2$ and
$\|A-\operatorname{diag}_{\rm Young} A\|>s^2/16$. It follows that
readout has to change $A$ by $\Omega(n)$ in the compute, sign and
uncompute experiment. Indeed averaging conjugation by diagonal
signs gives the diagonal compression, so some sign has commutator
at least $s^2/16$. Compute, sign and uncompute has error at most
$2\epsilon$ on the initialized subspace and loses at most
$4\epsilon\|A\|$ from this witness.

Every permutation fixing $i$ commutes with $R_i$. Also
$\sum_{i\in I}R_i$ is invariant under permutations of $I$. Subtract
the value $a_*$ at the first position of $I$ to obtain
$$
 [A,H_{I,r}]=\sum_{i\in I}(a_i-a_*)[R_i,M_i] .
$$
For an interval of span $h$ the weights differ by $O(h/n)$.
Consequently
$$
 \|[A,H_{I,r}]\|\le
 \begin{cases}
 O(\gamma_{I,2} h K/n)&\text{scalar pairs},\\
 \widetilde O(\gamma_{I,r} h(K/n)^{1/4})&\text{polylogarithmic arity and memory}.
 \end{cases}
$$
In the second line use
$(m/n)(K/m)^{1/4}\le(K/n)^{1/4}$. For intervals $h=m$.
The same argument works for a subset of cardinality $m$ with
span $h=\max I-\min I+1$.

Integrating the Heisenberg derivative bounds the total change by
twice the integrated commutator norm. This argument permits arbitrary
time ordering, and workspace-only operations commute with $A$.
As in the cited witness proof, one adjacent query contributes
$O(1/n)$ and one ordinary normalized JM query contributes
$O(1/\sqrt n)$. With volumes $V_2$ for scalar pairs and $V_*$ for
the other (1) terms, the combined inequality is
$$
 \Omega(1)\le O\!\left(\frac{q_{\rm adj}}{n^2}
                 +\frac{q_{\rm JM}+V_2}{n^{3/2}}\right)
               +\widetilde O\!\left(\frac{V_*}{n^{9/8}}\right).
$$
In particular using many short, independently normalized intervals
cannot avoid the obstruction. The gain from the slow variation
of $a_i$ exactly pays for the smaller denominator in the pair case.

[Finite checks](../../../tests/test_word_alternate.py) exercise the
reversed Gram identity, the collision reduction, matrix-valued
coset grouping and the role of the side register.
