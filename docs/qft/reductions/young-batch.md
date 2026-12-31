# A lower bound at every sufficiently large size for the exact Young transform

Let $G_0(n)$ be the minimum number of two-qubit gates for the **exact**
Young orthogonal transform on $S_n$ with binary one-line input and
separate tableau indices as in the [manuscript](../hexagon/main.tex).
Take any connectivity, any depth, free one-qubit gates, arbitrary
complex unitary gates on at most two qubits, and any number of clean
ancillas. Require the stated action including clean workspace on the
legal subspace. Remove any common global phase by a free scalar
one-qubit gate before using the circuit.

**Theorem.** For an absolute $\delta>0$, for all sufficiently large $n$,
$$
                 G_0(n)=\Omega(n(\log n)^{1+\delta}).
$$
The same proof allows two tableau row words. All logarithms are binary.
Section 4 extends the result to error $2^{-K n\log n}$ for a sufficiently
large absolute $K$, allowing a smaller positive exponent. The proof
is analytic and has not been checked in Lean.

The [matching construction](young-matching.md) uses the trivial and
sign rows of the transform and the swap of its two indices. It produces
exact tensor contractions for two operations on data. Our next step
must handle arbitrary complex gate entries. The number of bits of a
gate description is unrestricted, so charging a full-precision
approximation at every gate would be too expensive. Instead we
simulate many copies jointly. The number of copies can be enormous
but must be fixed **before** the requested accuracy is known.

## 1. External theorem

Use Definitions 7.5–7.7 and Theorem 7.8 of Claude,
[*P Does Not Have Circuits of Linear Size*](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf).
See also the [formal statement of NoCheapDataMovement](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/lean/Superlinear/Statements.lean).
The order of the quantifiers is crucial here.

A signed sum of size $b$ is a function
$$
     2^{-e}\sum_{y\in\{0,1\}^z}\sigma(x,y),
       \qquad 0\le e\le z\le b ,
$$
where a Boolean circuit of at most $b$ binary gates computes the
nonzero flag and sign of $\sigma\in\{0,1,-1\}$. Constants, fanout and
fixed wiring are free. A product of $2^m$ lookups into a common
table $f:\{0,1\}^p\to\{0,1,-1\}$ has data length $D=p2^m$.
A translation test checks $y_{i,a\oplus g}=x_{i,a}$ for each of $S$
bit arrays of length $2^p$ and a common input shift $g$. Its data
length is $D=S2^p$.

There is $\delta>0$ such that for every sufficiently large multiple
$p$ of 129 the following is impossible. For both tasks, choose a
batch size ($m\ge p$ for lookups and $S\ge1$ for translations)
such that for **every** integer $\theta\ge1$ a signed sum of size at
most $\kappa\theta D$ approximates the answer pointwise to absolute
error $2^{-\theta D}$, with the same $\kappa\le p^\delta$.

## 2. Batch simulation lemma

Consider a fixed expression $A(x)$ given by a sum over $O(s)$ bits
of a product of $O(s)$ bounded-arity complex factors. Their arguments
are input bits, summation bits or outputs of an $O(s)$-gate Boolean
circuit. The entries have modulus at most one. Allow an overall
scalar of modulus at most $2^{O(s)}$. The constants in the size and
arity bounds are absolute. For all sufficiently large $q$ depending
on $s$, for every integer $\theta\ge1$, a signed sum of size
$O(\theta sq)$ gives
$$
               \operatorname{Re}\prod_{i=1}^q A(x_i)
   \quad\text{to absolute error at most }2^{-\theta sq}.
$$
Inputs in different copies can share bits. The implicit cost constant
is independent of $s,q,\theta$ and the entries.

### Paths and a precision budget

Extract a nonnegative integer power of two from the scalar to leave a
bounded factor. Split each entry into signed real and imaginary
parts, summing over the choice of part. Accumulate the phase modulo
four and keep the real part. Divide all magnitudes by two, collecting
the compensating factors outside the sum. Thus it suffices to sum
over $O(sq)$ bits terms of the form
$$
             2^b\,\sigma\prod_{j=1}^r c_j^{m_j},
       \qquad 0\le c_j\le1/2,\quad r=O(s),\quad 0\le b=O(sq).
$$
Here the $c_j$ enumerate all entry magnitudes after scaling, with
separate indices for different factor positions. Each index occurs
at most once per copy. A circuit of size $O(sq)$ gives $\sigma$ and
the multiplicities $m_j$. For each fixed entry count its occurrences
across copies by a balanced tree of binary additions. The sum over
tree levels of $O(iq/2^i)$ is $O(q)$.

Take $P$ a power of two between $C\theta sq$ and $2C\theta sq$ for
a sufficiently large absolute constant $C$. Set $L=\log P$ and take
$q$ so large that $r\le L$, uniformly in $\theta$. We may assume
$r\ge1$ by adding a dummy index. With terminating expansions at
dyadics write
$$
 c_j=\sum_{\ell=1,2,4,\ldots} 2^{-(2\ell-1)}a_{j,\ell},
        \qquad 0\le a_{j,\ell}<2^\ell.
$$
The integer $a_{j,\ell}$ is the block of fractional digits in
positions $\ell$ through $2\ell-1$. When expanding the product
retain only terms of total block length at most $P$. If $M=\sum_j m_j$,
the absolute discarded mass for one path before the scalar is at most
$$
  2^{-P/2}
   \left(\sum_{\ell=1,2,4,\ldots}2^{1-\ell/2}\right)^M .
$$
This follows by weighting each block by $2^{\ell/2}$ and using
$2^{-(2\ell-1)}a_{j,\ell}\le 2^{1-\ell}$. Since $M=O(sq)$, the
number of paths is at most $2^{O(sq)}$ and $b=O(sq)$, the total
error is at most $2^{-\theta sq}$ by the choice of $C$.

### Multiplicities and multinomial coefficients

Guess block counts $m_{j,\ell}$ for $\ell\le P$ using unique
fixed-length binary encodings. Check
$$
   \sum_\ell m_{j,\ell}=m_j,\qquad
   \sum_{j,\ell}\ell m_{j,\ell}\le P .
$$
Arithmetic on polynomially many $O(L)$-bit counts costs
$\operatorname{poly}(L)=o(P)$ gates. Each choice contributes a
multinomial coefficient for each $j$. In increasing order of $\ell$,
put $R_{j,\ell}=\sum_{u\ge\ell}m_{j,u}$. The product of required
coefficients is
$$
   \prod_{j,\ell}{R_{j,\ell}\choose m_{j,\ell}},
   \qquad
   \sum_{j,\ell}R_{j,\ell}
   =\sum_{j,u}(1+\log u)m_{j,u}\le P .
$$
For each pair we need $R_{j,\ell}$ summation bits of prescribed
Hamming weight $m_{j,\ell}$. Their lengths vary with the guesses.
Here is an implementation with **fixed** wiring and $O(P)$ cost.

Let $J=r(L+1)$ and $B=\lceil P/J\rceil$. Give the pairs in a
fixed order $\lceil R_{j,\ell}/B\rceil$ consecutive chunks of $B$
bits each, from a pool of $2J$ chunks. Compute the endpoints using
small counters. A chunk determines its assigned pair and its active
length by testing all ranges, at cost polynomial in $L$ for the
whole pool. Compute the Hamming weight of each chunk by a balanced
tree. Require all unused bits to vanish. For a partially active
chunk, decode the active length into a prefix mask in $O(B)$ gates
by a binary decoder followed by a prefix OR. Add the chunk weights
into the corresponding counters and check the prescribed totals.
Only the weights and lengths go through multiplexers. This counts
exactly the desired number of assignments, with no multiplicity from
unused chunks.

### Realizing the block powers

The remaining integer numerator is
$\prod_{j,\ell}a_{j,\ell}^{m_{j,\ell}}$. We use a single hardwired
bit table with a polynomial number of reads in $L$.
Let $T$ be the largest power of two at most $P/r$.

* For $\ell\le T$, store each
  $a_{j,\ell}^{2^i}$ with $1\le2^i\le T/\ell$, in $2^i\ell$ bits
  including leading zeros. This takes less than $2T$ bits per pair.
  Use the binary expansion of the remainder of $m_{j,\ell}$ modulo
  $T/\ell$ and use the quotient as the number of copies of the
  largest stored power. The quotient is at most $P/T<2r$.
* For $\ell>T$, store only $a_{j,\ell}$ and use it at most
  $P/\ell<2r$ times. These blocks occupy less than $2P$ bits per
  index $j$.

The table has length at most $2r(L+1)T+2rP=O(PL)$.
Pad it to a power of two $N$ with $P\le N=O(PL)$.
The choice of powers uses $O(r(L+1)(L+2r))$ slots, with inactive
slots interpreted as factors one. For each active power guess a bit
position $i$ in its stored integer, starting at zero for the least
significant bit, and require that bit to equal one. Check all ranges
and force every inactive guess to zero. The [static table lemma](young-static.md)
answers these $\operatorname{poly}(L)$ queries simultaneously for
$O(N/\log N)=O(P)$ gates. The table depends only on the constants
of the expression and the chosen precision. It never stores the
variable table of the lookup problem.

Let $I$ be the sum of the guessed bit positions and
$D'=\sum_{j,\ell}(2\ell-1)m_{j,\ell}$. On a retained term
$0\le I\le P$ and $0\le D'\le2P$. Its weight must be
$\sigma 2^{b+I-D'}$. Set the fixed denominator exponent to $2P$
and provide $3P+b$ more bits. Leave the first $2P+b+I-D'$ of
these bits free and require the others to vanish, again by prefix
decoding in linear size. Summing gives precisely the stated weight.
Summing over the bit positions expands each integer in binary, and
the earlier counts supply the multinomial coefficients. The total
number of bits and gates is $O(P)$ and the denominator exponent
does not exceed the number of summation bits. This proves the lemma.

**Variant.** The proof actually applies to one expression with
$O(V)$ factors, Boolean gates and summation bits, scalar bounded
by $2^{O(V)}$, and only $r\le\log V$ distinct magnitude types
(after splitting real and imaginary parts). Here $P=\Theta(V)$
gives error at most $2^{-V}$ in size $O(V)$. To count types in
linear size, assign a type to each possible local table entry at
each factor, then sum the occurrence bits of each type by separate
addition trees. The total number of leaves is $O(V)$ since arity
is bounded. Repeated occurrences of one type need not be grouped
into identical copies of a circuit.

## 3. Closing the size quantifier for exact circuits

For clarity we summarize the role of the [two inverse tensors](young-matching.md).
Preparing the inverse transform of the trivial or sign label, copying
the one-line permutation, and inverting the original register gives,
after scaling by $\sqrt{n!}$, the two functions
$$
        [A\in S_n,\ C=A^{-1}]\operatorname{sgn}(A)^e,
        \qquad e=0,1 ,
$$
interpreted as zero on malformed tables. The first inverse check
routes records through guessed intermediate positions. The second
checks their destinations and supplies the alternating sign.
For each destination the sum over intermediate positions is a
determinant equal to one when all transported data agree. Disjoint
supports force zero when any data disagree. This adapts the
[grid and inverse checks of Xu, §§3–4](https://nextrxiv.org/papers/NR-2026.3304)
to real signed weights. A unique sorted order then suffices to
evaluate a batch of lookups. Fixed XOR destinations give translations.

Fix **any** sufficiently large $n$. Use the parameters of the
matching construction, writing $t$ here for its grid parameter $s$,
$$
 t=\left\lfloor\frac{\log n+1}{60}\right\rfloor,\qquad
 r_0=30t-1,\qquad m_0=2^{r_0},\qquad
 p=129\left\lfloor\frac{r_0-1}{129}\right\rfloor .
$$
Hence $2m_0^2\le n<2^{60}\cdot 2m_0^2$ and $1\le r_0-p\le129$.
For the two operations the initial data lengths are
$$
        D_1=p2^{r_0+p},\qquad D_2=pm_0^2 .
$$
Both are $\Theta(n\log n)$ and $p=\Theta(\log n)$ is a multiple
of 129. Each expression has size $O(s)$, with
$s=G_0(n)+n\lceil\log(n+1)\rceil$ and $D_1,D_2\le s$. The possible
factor $(n!)^{180}$ is covered by the scalar bound in §2.

Choose a power of two $q$ sufficiently large for both expressions.
Use $q$ copies with the same variable table or the same offset and
disjoint remaining inputs. Their products are precisely the external
theorem's two tasks with parameters
$$
       m=r_0+p+\log q,\qquad S=q m_0 p\,2^{r_0-p}.
$$
For every $\theta\ge1$ the batch lemma gives error at most
$2^{-\theta sq}\le 2^{-\theta D_i q}$ in size $O(\theta sq)$.
The desired product is real, so taking the real part loses nothing.
By §1, for an absolute constant $C_1$ large enough,
$$
 p^\delta <
 \left\lceil C_1\frac{s}{n\log n}\right\rceil .
$$
Since $p$ grows proportionally to $\log n$, the additive cost
$O(n\log n)$ is absorbed for all sufficiently large $n$. This proves
the theorem without a monotonicity or uniformity assumption on $G_0$.

The use of arbitrarily many copies concerns only the external
signed sums. Every copy uses the circuit at the **same** size $n$.
No circuit for any other symmetric group is assumed.

## 4. Nonzero error at high precision

There are absolute constants $K,\delta'>0$ such that the same model
at clean isometry error at most $2^{-K n\log n}$ satisfies
$$
           G(n)=\Omega(n(\log n)^{1+\delta'})
$$
for all sufficiently large $n$. Taking $q$ independent copies of a
fixed approximation alone would not yield the needed accuracy.

### Accuracy of one expression

Use §3 with $s=G(n)+n\lceil\log(n+1)\rceil$ and take either initial
task $I(x)$ of data length $D\in\{D_1,D_2\}$. Its total input length
is $O(D)$. Replacing the transforms in one inverse tensor by circuits
of error $\epsilon$ changes the normalized state by at most
$3\epsilon$ in Euclidean norm. The inverse transform on the initial
label costs at most $\epsilon$ in error since the label lies in the
ideal image. After copying, the ideal input to the inversion is a
superposition of legal basis states with a reference. The forward
transform and the inverse on the swapped ideal image each cost at
most $\epsilon$ more by the same isometry bound. Every amplitude
changes by at most $3\epsilon$ and still has modulus at most one,
including at invalid tables.

There are at most 360 such normalized tensors. Once they are viewed
as individual functions, the remaining sums use only $O(n\log n)$
bits and factors of modulus at most one, before the external scalar
of size $2^{O(n\log n)}$. Telescoping the products shows that the real
part $Z(x)$ of the resulting scaled expression satisfies
$$
         |Z(x)-I(x)|\le 2^{O(n\log n)}\epsilon\le 2^{-D}
$$
for a sufficiently large absolute $K$. This estimate is independent
of the number of gates inside the quantum circuits. Take the real
part by adding a conjugate branch and dividing by two. A flag can
extend $I,Z$ by a dummy input on which both equal one.

### Reducing the error at one input

Put $u_\pm(z)=z(z\pm1)/2$ and
$$
 B_k(z)=\sum_{a=k}^{2k-1}\binom{2k-1}{a}z^a(1-z)^{2k-1-a},
 \qquad
 R_k=B_k(u_+(Z))-B_k(u_-(Z)).
$$
The two $u$'s give the indicators of $+1,-1$ at the three possible
exact values. Each perturbed indicator differs by at most $3\cdot2^{-D}$.
Since $B_k(1-z)=1-B_k(z)$ and $|B_k(z)|\le 8^k|z|^k$ for
$|z|\le1/2$, for large $D$ we have
$$
                    |R_k-I|\le 2^{-kD/2}.
$$
The expression for $R_k$ costs $O(ks)$. Sum over $2k-1$ choice
bits, require at least $k$ ones, and insert the corresponding
factor $u$ or $1-u$ per bit. Each uses constantly many copies of
$Z$. To select between two summed expressions use a branch bit,
pin every unused summation bit to zero and replace each inactive
factor by one. Scalar factors larger than one are first expressed
by bounded factors as in the matching construction. Repetition
does not increase the number of **distinct** entries beyond $O(s)$.

### Reducing the error of the whole product

We use Lemmas 9.2–9.3 and Construction 9.4 of the
[external paper](https://github.com/anthropics/crypto-notes/blob/main/notes/000139-p-needs-superlinear-circuits/p-needs-superlinear-circuits.pdf)
with zero lift dimension. Here is the precise use of compaction.
Given $N$ exact evaluations of $I$ in a product and approximations
with pointwise error $\le 2^{-P_0}$, one may replace them by $N$
controlled approximations and a product of $N/2$ exact evaluations.
For even $N\ge d_0$, with $d_0$ the absolute constant of Lemma 9.2,
the error is at most $2^{10N+1-E}$ if $d_0 E\le P_0N$.

The replacement is an expression summed over at most $9N$ control
bits. In each term every left vertex either contributes the signed
approximation or sends its input to a designated right vertex for
exact evaluation. Invalid selections contribute zero and unused
destinations receive the dummy input. Each vertex has bounded
degree, so choosing the arguments and checking the control bits
costs $O(ND)$ gates. This is an algebraic identity up to the stated
error, before expanding the approximations as complex networks.
A uniform error $\xi$ in the product at the right vertices adds at
most $2^{10N}\xi$, since each approximate value has modulus at most
two. This permits iteration even when the routed inputs depend on
the earlier summation variables.

Let $J=\lceil 3\log p\rceil$. Choose a power of two $q$ with
$q/2^J\ge d_0$ and $\log q$ greater than the number of distinct
magnitude types needed below. This number is $O(s)$ independently
of $q,\theta$. For $\theta\ge1$ set $E=4\theta qD$.
At stage $0\le j<J$ take
$$
      N=q/2^j,\quad k=8d_0\theta 2^j,\quad P_0=kD/2 .
$$
Then $P_0N=d_0 E$. Use $R_k$ in the compaction step. The cost
of each stage is $O(Nks+ND)=O(\theta qs)$. At the end evaluate
the $q/2^J$ remaining factors exactly. A sorting network on
$O(2^p)$ items with $O(p^2 2^p)$ comparators of $O(p)$ gates
suffices for each group of $2^p$ lookups, as in Lemma 14.1 of the
paper. For translation, use $p$ conditional XOR shifts on each
array. Thus the last stage costs $O((q/2^J)p^2 D)=O(qD)$.

As $\sum_j q/2^j\le2q$, all compaction errors together are at most
$J\,2^{20q+1-E}\le 2^{-2\theta qD}$ for large $n$. The expression
has size $O(\theta qs\log p)$ and uses only $O(s)$ magnitude
types. Indeed its additional gates implement Boolean tests, signs
and conditional choices among the same local tables, with constants
zero, one and halves. The controls for each stage route inputs to
the next stage, so a subsequent factor need not incorporate an
unbounded number of controls. The variant of §2 with
$V=\lceil 2\theta qs\log p\rceil$ adds at most $2^{-V}$ error.
This yields the required $2^{-\theta qD}$ accuracy in signed sums
of size $O(\theta qs\log p)$.

Theorem 7.8 now implies $s=\Omega(n\log n\,p^\delta/\log p)$.
We may take $\delta'=\delta/2$. The proof works at one fixed
accuracy $2^{-K n\log n}$ for the quantum circuit. It does not
assume access to quantum circuits of increasing precision as
$\theta$ grows.

### Why constant error needs a different argument

The passage from a normalized sign state to the matching tensor
multiplies amplitudes by $\sqrt{n!}$. A perturbation of constant
Euclidean norm could be concentrated on one invalid table. The
argument gives no useful uniform error bound on the resulting
lookup or translation in that case. The
[packed permutation predictor argument](young-lookup.md) handles
constant error at all sufficiently large sizes, with a power of
$\log\log n$ in the overhead. Its §6 supplies the lookup implication
through the predictor recursion.

## 5. Finite checks

The [matching tests](../../../tests/test_young_matching.py) cover
the sign on the second inverse, malformed maps, disjoint supports,
determinants and tagged transfers. The
[batch tests](../../../tests/test_young_batch.py) compare the grouped
integer weights with an independent expansion into ordered digit
blocks, and test the signed polynomial near $-1,0,1$ using rational
arithmetic. These examples check identities. The asymptotic claims
use the proofs above.
