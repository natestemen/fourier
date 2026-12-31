# From a constant-error Young transform to accurate translations

Take binary one-line inputs, separate tableau indices and a clean
unitary implementation of the [Young transform](../hexagon/main.tex)
on $S_n$. Let $G$ count arbitrary two-qubit gates with unrestricted
connectivity and depth, allowing free one-qubit gates. Put
$s=G+n\lceil\log(n+1)\rceil$. All logarithms are binary.

**Proposition.** Fix clean isometry error
$0\le\epsilon<\sqrt{2-\sqrt 2}$ on the legal subspace. For every
sufficiently large $n$ and $2\le p\le\lfloor(\log n)/2\rfloor$,
translations in Definition 7.7 of Claude,
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf),
have overhead
$$
                   O\left(\frac{s\log p}{n\log n}\right).
$$
Precisely, one can choose $S$ before the precision parameter
$\theta$. For every integer $\theta\ge 1$ there is a signed sum of
size $O(\theta S2^p\,s\log p/(n\log n))$ with pointwise absolute
error at most $2^{-\theta S2^p}$ for the predicate
$$
       y_{i,a\oplus h}=x_{i,a}\quad
       \text{for all } i\in [S],\ a\in\{0,1\}^p .
$$
The $p$-bit shift $h$ is an input shared by all arrays. This gives
the translation half of [Theorem 7.8's obstruction](young-batch.md#1-external-theorem).
The [packing argument](young-lookup.md#6-the-lookup-consequence)
supplies the lookup implication under the same cheap-subsequence
hypothesis and gives an all-sizes lower bound at this error.

## 1. A nonnegative matrix with sufficient overlap

Write $r=\lfloor\log n\rfloor$, $m=2^r$, $M=mr$ and $L=2^p$.
Consider all $m$-tuples of $r$-bit words, encoded in $M$ bits.
Embed each tuple as the first $m$ slots of the one-line input by
adding one to each word, fixing all later slots to the identity and
setting all workspace to zero. Denote this isometry by $J$. Exactly
$m!$ of the embedded tuples are legal.

Let $U$ be the given circuit, $F$ the ideal isometry and $S_{\rm tab}$
the swap of the two tableaux. Form
$$
      B=J^\dagger U^\dagger S_{\rm tab} UJ,\qquad
      C_{v,u}=|B_{v,u}|^2 .
$$
Since $B$ is a contraction, $C$ is nonnegative with all row and
column sums at most one. For a legal permutation $g$ we have
$S_{\rm tab}FJ|g\rangle=FJ|g^{-1}\rangle$ by real orthogonality.
Consequently
$$
       C_{g^{-1},g}\ge c^2,\qquad
       c=2(1-\epsilon^2/2)^2-1>0 .
$$
Indeed, both $S_{\rm tab}UJ|g\rangle$ and $UJ|g^{-1}\rangle$ have
real inner product at least $a=1-\epsilon^2/2$ with the same ideal
unit vector. In the underlying real Hilbert space their mutual
inner product is at least $a^2-(1-a^2)$ by orthogonal decomposition.

Index the positions by pairs $(u,v)$ of $p$ and $r-p$ bits. Let
$\lambda_h(u,v)=(u\oplus h,v)$. Let $D_h$ apply $\lambda_h$ to
every **value** in the tuple, and let $P_h$ permute the **positions**
by $\lambda_h$. Define
$$
             A_h=C D_h C,\qquad E_h=P_h^\dagger A_h .
$$
The product sums over the intermediate tuple after taking squared
moduli separately in each inversion. On legal tuples the path of
two correct inversions gives
$(\lambda_h\circ g^{-1})^{-1}=g\circ\lambda_h^{-1}$, the desired
position permutation. Nonnegativity ensures that other paths
cannot cancel it. Substochasticity gives $\|E_h\|_{\rm op}\le1$
by the row and column sum bound, and
$$
    f_h=2^{-M}\operatorname{tr}E_h
       \ \ge\ c^4\,\frac{m!}{m^m}
       \ \ge\ c^4 e^{-m}=2^{-o(M)} .
$$
No estimate of the circuit error on an illegal tuple is used.

Each $A_h$ is a contraction of $O(s)$ bounded-arity factors of
modulus at most one. Use $B$ and its conjugate with common external
indices for $C$, and implement $D_h$ by bitwise XOR. Incrementing
words and checking fixed slots costs $O(M+n\log n)$. Consecutive
one-qubit gates on each wire can be merged. Any work wires meeting
no two-qubit gate and having pinned endpoints can be contracted to
one overall scalar. Neither $P_h$ nor $E_h$ needs a circuit here.

## 2. A code respecting the position shifts

We use the construction of [robust routing, §4](robust-routing.md#4-an-independent-reduction-to-exponentially-accurate-routing)
with XOR in the row index. View the physical bits as $L$ rows of
$b=M/L$ qubits, with $b\ge Lr$. There is a stabilizer isometry
$V$ from $L$ rows of $k$ logical qubits to these physical rows
with the following properties.

* The encoding cost is $O(M)$ and the distance is $d\ge\gamma M$
  for a constant $\gamma>0$.
* $P_h V=V Q_h$, where $Q_h$ shifts the logical rows by $h$.
* The total logical length $D=Lk$ can be chosen as a sufficiently
  small constant fraction of $M$, retaining the same lower bound
  on distance.

For detail, [Wills, Lin, Zhang and Hsieh, Theorem 1, §§4 and 7](https://arxiv.org/pdf/2603.04543)
give CSS codes with linear encoding cost and positive constant rate
and relative distance. Their recursive lengths grow by a fixed
ratio by equation (28) and Proposition 4.1. Take the nearest
available length below a target length and pad with zero qubits.
Use an inner code from $\ell=\Theta(b)$ to $b$ qubits per row,
with distance $d_i=\Omega(b)$, and an outer code from
$k=\Theta(\ell)$ to $\ell$ qubits per row, with distance
$d_o=\Omega(\ell)$. Encode outer rows first. For $0\le j<\ell$,
send coordinate $j$ of row $u$ to coordinate $j$ of row
$u\oplus(j\bmod L)$ by fixed wiring, then encode inner rows.
These operations commute with the row shifts.

A physical Pauli of weight $w$ has at most $w/d_i$ inner rows
of weight at least $d_i$. The others compress to scalars on their
inner codes. Undoing the wiring leaves at most
$\lceil\ell/L\rceil w/d_i$ affected coordinates per outer row.
If this is below $d_o$, the outer compression is scalar as well.
Thus the distance is at least $d_i d_o/\lceil\ell/L\rceil=\Omega(M)$.
Freezing the same logical inputs to zero on each row reduces the
rate as needed and preserves the scalar compression property.

## 3. Selecting rotations with a nonzero scalar

Fix $h$ temporarily. Let $T$ be a product of independent uniform
single-qubit Cliffords. Decompose
$$
    V^\dagger T^\dagger E_h T V=\alpha I+R,\qquad
    \operatorname{tr}R=0 .
$$
The overlap estimate of §1 gives a **mean** bound on $\alpha$.
Pauli averaging gives $\mathbb E\alpha=f_h$, and $|\alpha|\le1$
by contraction. In particular
$$
          \Pr[|\alpha|\ge f_h/2]\ge f_h/2 .
$$

We recall the variance estimate. Expand $E_h$ in Hermitian Paulis,
$E_h=\sum_P c_P P$. Then
$\sum_P |c_P|^2=2^{-M}\|E_h\|_F^2\le1$. A Pauli compressed to a
stabilizer code gives zero, a scalar identity, or a nonidentity
logical Pauli up to phase. The last case requires weight at least
$d$. For a fixed such physical Pauli, hold its rotated letters
outside $d-1$ support positions fixed and ignore signs. There are
$3^{d-1}$ equiprobable remaining choices. Any two choices
commuting with every stabilizer differ up to phase by a stabilizer,
since their product is supported on fewer than $d$ positions.
At most $2^{d-1}$ stabilizers are supported there, by the dimension
bound on an isotropic subspace of the binary Pauli space. Thus the
probability of a nonscalar logical term is at most
$(2/3)^{d-1}$. A uniform Clifford can be sampled by composing a
representative of a random axis permutation with a uniform Pauli.
The Pauli conjugation signs of distinct physical Paulis are
orthogonal characters, so their cross terms average to zero.
This proves
$$
           \mathbb E\|R\|_F^2\le 2^D(2/3)^{d-1}.
$$

Choose the logical rate so that
$(d-1)\log(3/2)\ge 6D$ for large $n$, still with $D=\Theta(M)$.
By Markov's inequality the probability of
$\|R\|_F>2^{-D}f_h/2$ is at most $4\cdot 2^{-3D}f_h^{-2}<f_h/2$.
For every $h$ there is therefore a choice $T_h$ with both
$|\alpha_h|\ge f_h/2$ and $\|R_h/\alpha_h\|_{\rm op}\le 2^{-D}$.
It follows that
$$
 Z_h=\alpha_h^{-1}V^\dagger
           (P_h T_h^\dagger P_h^\dagger) A_h T_h V
     =Q_h(I+R_h/\alpha_h)
$$
is within $2^{-D}$ of the logical shift in operator norm.
Here $P_h T_h^\dagger P_h^\dagger$ is simply a list of local
rotations. Each real matrix entry of the target $Q_h$ is the
translation test on $k$ arrays of length $L$. Taking the real
part of the corresponding entry of $Z_h$ gives pointwise error
at most $2^{-D}$.

## 4. A shared input shift and arbitrary precision

The choices in §3 may depend on $h$ and the original circuit.
We detail their cost because the offset is variable in the external
theorem. Decode the $L$ bits $[h=a]$ once. With $O(LM)$ Boolean
gates, select the two lists of $M$ Clifford settings by taking the
OR of the relevant indicators for each setting bit. Use a fixed
finite set of Clifford representatives. The setting bits apply
to every occurrence of the basic expression, with free Boolean
fan-out. Each occurrence needs only bounded-arity local tables
for its selected rotations. No dynamic wiring is required.

Choose a common integer $t=O(m+1)$ with $2^t\ge 2/\min_h f_h$.
Represent the scalar of **each** active occurrence by
$$
      2^t\prod_{a\in\{0,1\}^p}
      \begin{cases}
         2^{-t}\alpha_a^{-1} & h=a,\\
         1 & h\ne a .
      \end{cases}
$$
Each factor is one bounded complex table with the indicator bit
as its argument. The power of two is a sum over $t$ free bits.
Thus the cost per occurrence is $O(L+t)=O(s)$, with $O(s)$
distinct table entries independent of the number of occurrences.
The complex constants here are exact coefficients in the expression
before conversion to a signed sum. Taking the real part uses a
conjugate branch and a factor $1/2$. When disabling an expression,
force all its summation bits to zero and replace its factors by
one. This includes the bits giving the power of two. The shared
decoder remains active throughout.

Apply [the amplification and compaction in §4 of the batch proof](young-batch.md#4-nonzero-error-at-high-precision),
using Lemmas 9.2–9.3 and Construction 9.4 of
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf).
For each fixed $h$ take the argument to consist of the two $D$-bit
strings and an activity flag. At flag zero the exact test and its
approximation both give one. Only this argument is routed in
compaction, so unused destinations receive a dummy argument with
the same $h$. All estimates are uniform in $h$.

Specifically, take $J_0=\lceil 3\log p\rceil$ and choose a power
of two $q$ with $q/2^{J_0}\ge d_0$ from Lemma 9.2, $q\ge L$,
and $\log q$ larger than the $O(s)$ magnitude-type count in
[the batch simulation variant](young-batch.md#2-batch-simulation-lemma).
These choices precede $\theta$. At stage $j<J_0$ there are
$q/2^j$ arguments. Amplification of order $8d_0\theta 2^j$
gives error at most $2^{-4d_0\theta 2^j D}$ on each. The
compaction bound with $E=4\theta qD$ leaves total error at most
$2^{-2\theta qD}$ for large $n$. The last $q/2^{J_0}$ arguments
are evaluated exactly by $p$ conditional bit shifts per array
in $O(qD)$ total gates. Including the shared decoder, the
expression has size $O(LM+\theta qs\log p)=O(\theta qs\log p)$.
Its magnitude types remain bounded by $O(s)$, as the selected
constants and the control tables are reused at every stage.

The simulation variant with budget $\lceil 2\theta qs\log p\rceil$
adds at most $2^{-2\theta qD}$ error since $D\le s$. The starting
product with every flag active is exactly the desired test for
$S=qk$ arrays, with $S2^p=qD$. This proves the proposition.

## 5. Consequence for a hypothetical cheap subsequence

Let $\kappa_T(p)$ and $\kappa_L(p)$ be the least integral overheads
for translations and lookups in Definitions 7.6–7.7. If, for a fixed
error in the stated range, $G(n)\le Cn\log n$ along **any** unbounded
subsequence, then
$$
              \kappa_T(p)=O_C(\log p)\qquad\text{for every }p\ge2.
$$
Indeed, for each fixed $p$ use any sufficiently large size on the
subsequence with $n\ge 2^{2p}$. The implicit constant in the
proposition is uniform in $n,p$ for the chosen error. The batch size
is allowed to depend on both. Consequently Theorem 7.8 forces
$\kappa_L(p)>p^\delta$ at **every sufficiently large multiple of 129**.

The [lookup reduction](young-lookup.md#6-the-lookup-consequence)
under this same hypothesis gives lookup overhead $p^{o(1)}$ along
an unbounded sequence of multiples of 129, a contradiction.
There is no need to synchronize those widths with a separate set of
hard translation widths.
