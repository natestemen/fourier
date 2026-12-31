# A constant number of batched reads per particle launch

The [exterior walk](../hexagon/circuits.tex) prepares a weighted partner
inside a dyadic box. One cumulative mass table per list suffices for
**all widths**. Quantile selection followed by coherent erasure replaces
the bit-by-bit descent. This changes the price of a launch while keeping
the descriptors, overlap and number of outer reflections unchanged.

The [reference](../../../experiments/prefix_launch.py) simulates the
finite comparison coins and the reflected walk. It uses either the
[compressed multipole tree](compressed-masses.md) or the rational
product formula for test masses. The circuit takes an already computed
table of rounded masses. The analysis below includes the prefix sums,
reads, coin arithmetic and cleanup. It excludes forming the residues,
wedges and grid routing.

## A uniform register with one round of amplification

Take an integer $M\ge1$, $D_M=2^{\lceil\log_2 M\rceil}$, precision
$p\ge5$ and $\delta=2^{-p}$. A comparator can supply a chosen
**amplitude**. Prepare $p$ Hadamards, XOR $[j<u]$ into a clean bit,
and undo the Hadamards. The component on the zero coin and bit one
has amplitude $u/2^p$. The other components are retained.

Prepare a uniform proposal $r<D_M$ and apply this comparator with
$$
u_M=\left\lfloor 2^p\sqrt{D_M/(4M)}\right\rfloor
    =\operatorname{isqrt}\left(\left\lfloor
      2^{2p}D_M/(4M)\right\rfloor\right).
$$
The proposal uses controlled Hadamards on the low bits of a public
register. Mark $r<M$ jointly with the comparator's good outcome.
The normalized good state is uniform on $[0,M)$ with its other
registers fixed. Its initial amplitude is
$\nu=\sqrt{M/D_M}\,u_M/2^p=1/2-e$ with $0\le e\le\delta$.

Negate the marked part and reflect about the prepared state using
preparation, its inverse and a phase on the all-zero input. Flip the
comparator bit back. The marked amplitude now equals
$$
a_M=3\nu-4\nu^3=1-6e^2+4e^3.
$$
Consequently the unitary $U_M$ on clean input has Euclidean error at
most $\sqrt{12}\,\delta$, including every unmarked component. The
same error holds for $U_M^\dagger$ on the ideal uniform state. For
$M$ a power of two the result is exact, including $M=1$. Empty
windows disable this procedure. All operations, comparisons and the
reflection run separately in each particle slot.

### Emitted sampler

The [gate emitter](../../../experiments/prefix_launch.py) implements
this sampler with $X$, CNOT, Toffoli, $H$, $Z$, $S$, $T$ and their
inverses. It computes the Hadamard enables by a suffix OR on $M-1$.
The transition between active and inactive bits gives $D_M$, allowing
an extra high bit. The comparison coin needs no analog rotations.
The controlled Hadamards conjugate a controlled $Z$ by
$S H T H S^\dagger$, which rotates $Z$ to $H$ by conjugation.

Since $1\le D_M/M<2$, the integer part is one and the starting
remainder is $D_M-M$. To generate $2p-2$ fractional bits use signed
non-restoring division. From remainder $r\in[-M,M)$ form
$r'=2r-M$ if nonnegative and $r'=2r+M$ otherwise. Output
$[r'\ge0]$. The ordinary remainder represented by $r$ is
$r+M[r<0]$, so $r'$ is twice that ordinary remainder minus $M$.
This proves the bit rule and the same interval bound inductively.
One extra sign bit suffices even if the doubled intermediate wraps
before the modular add. The restoring square root of the resulting
integer gives exactly $u_M$. Zero mass is assigned the extension
for $M=1$ inside the emitter. The outer empty-window mask still
marks a miss.

For equal mass and coin widths the following are literal gate
counts for one sampler including its arithmetic inverse. A Toffoli
counts as one operation here. The wire count includes all inputs,
signal, flags and reusable work.

| Bits | Total operations | Toffolis | Wires |
| ---: | ---: | ---: | ---: |
| 8 | 5,416 | 658 | 1,248 |
| 16 | 18,768 | 2,146 | 4,660 |
| 32 | 68,512 | 7,426 | 17,820 |

The emitted circuit is tested on coherent superpositions of all
small masses, including zero. The tests compare every signal and
workspace bit against an independent statevector and run the adjoint.
The full multi-particle walk remains a numerical reference.

## Select the label and erase the conditional offset

Store each occupied coordinate $x_i$ with an integer mass $m_i>0$
and the exclusive sum $P_i=\sum_{j<i}m_j$. Use enough bits to include
the total. For an interval $[l,h)$ compute $A=\sum_{x_i<l}m_i$
and $B=\sum_{x_i<h}m_i$ by two predecessor queries. Both endpoints
may be quantum data. A query for the full list includes the top
endpoint $2^d$ in $d+1$ bits. For $M=B-A>0$ perform these steps.

1. Apply $U_M$ with a fresh coin and flag.
2. Record $[r\ge M]$ in a separate side-private signal bit. XOR into
   the partner label the index of the last source with $P_i\le A+r$.
   Test $r<M$ before forming this key and return the default rank zero
   on overflow. Erase the reads using the unchanged $r$.
3. From the **resulting** label read $P_i,m_i$ and subtract
   $P_i-A$ from $r$ modulo the public word range. On the ideal input
   this leaves an offset in $[0,m_i)$. Apply $U_{m_i}^\dagger$ to
   the offset with a **separate** fresh coin and flag. Erase the
   reads using only the label.
4. Flag any nonzero offset, coin or sampling flag as a side-private
   failure. Keep those registers and this failure indicator in the
   signal until the launch is reversed.

On the exact uniform proposal, step 3 before erasure has state
$$
\sum_{i:\,A\le P_i<B}\sqrt{m_i/M}\,|i\rangle
       \frac{1}{\sqrt{m_i}}\sum_{c=0}^{m_i-1}|c\rangle .
$$
Thus the sampling error, including garbage, is at most
$2\sqrt{12}\,\delta$ by the triangle inequality and direct sum over
the retained label. For the numerical reference the exact finite
clean coefficient is $a_M a_{m_i}\sqrt{m_i/M}$. Both the clean
first coin and the unset overflow flag are essential. For masses
$(5,1)$ the proposals $r=6,7$ have nonzero clean-coin amplitude in
both $U_6$ and $U_5$. Without the flag those terms can return to the
common branch at rank zero. Overflow is absent on the ideal state,
so its reversible test has no additional error cost.

For arbitrary initial targets each XOR, modular subtraction and
controlled unitary has an inverse. Supply fixed defaults for invalid
keys, leave an absent label's offset unchanged and disable its inverse
sampler. A batched read sorts sources before equal queries, propagates
the last source in each list, writes its answer by XOR and reverses
the computation. Repeated queries and dirty answers are allowed.
An implementation can keep ranks as labels throughout, converting
to physical coordinates by a final join. Each read restores its shared
workspace on every signal state. The particle maps therefore restrict
to a tensor product even between reflections. Include all signal
registers in the source zero tests except the preserved source itself.

## Keep the gap sign and the two private failure spaces

Use $J$ equal to the least power of two at least $4d+3$,
$t=4J$, $s=\sin(\pi/(4t+2))$ and $z=Js$. Both sides prepare
uniform descriptors as in the [manuscript](../hexagon/circuits.tex).
Use the same signed difference of row and column box indices and
check neighboring parents. Only one descriptor contributes to each
finite pair. The singleton and star descriptors have their original
meanings. Extra descriptor slots miss.

On the row side sample the column using squared weights $\beta_y^2$.
On the column side sample the row using $\alpha_x^2$. For the star,
the row launch writes a fixed star label and the column launch samples
the full row list. For box norms $a,b$ and gap $g=|x-y|$, accept
on the column side with amplitude $zab/g$, attaching the sign of
$x-y$. At the star take $b=g=1$ and positive sign. Use a dedicated
comparison coin, flipping its success flag so the accepted component
has all-zero ancillas. The row side keeps these registers zero.
On the ideal successful components the overlap is
$$
\frac{1}{J}\frac{\beta_y}{b}\frac{\alpha_x}{a}
           \frac{zab}{x-y}=sA_{xy},
$$
and $s\alpha_x$ at the star. Misses, sampling failures and comparison
rejects have no overlap with the opposite launch. They are orthogonal
between distinct sources on their own side as well. The numerical
reference compresses them to one private orthogonal vector per source.
The two launch Gram matrices and their mutual overlaps determine the
walk on their spans, so this compression preserves the amplified error.

## Precision and cost

Allow relative error $\delta$ in each positive squared weight and keep
zeros exact. Flooring rational residues to $p+2d$ fractional bits
suffices because each is at least $2^{-2d}$. The reference keeps two
more bits to match the compressed multipole table.
Each normalized partner amplitude changes relatively by at most
$\delta/(1-\delta)$, by bounding the ratio of a mass and its sum.
Approximate $z^2$ to absolute error $\delta^2$ using the
[public sine routine](../../../experiments/packed_children.py).
The nonnegative square root then has error at most $\delta$.
The manuscript gives $ab/g\le3$ and $zab/g<3\pi/16$. The computed
product of box norms has relative error at most $\delta$.
Flooring the final acceptance amplitude to $p$ fractional bits costs
at most another $\delta$. The total amplitude error is therefore at most
$$
[3(1+\delta)+3\pi/16+1]\delta<5\delta.
$$
Both amplitudes are below $3/4$. Choose the ideal normalized reject
direction to agree with the finite comparator. The derivative of
$u\mapsto(u,\sqrt{1-u^2})$ has norm below two here, so this
replacement costs at most $10\delta$. The launch error on each
source subspace, with all failures retained, is at most
$$
\left(2\sqrt{12}+\frac{32}{31}+10\right)\delta<18\delta .
$$
A signed range reflection costs at most four times this error, by
expanding the difference of the two isometric projectors. The initial
launch and final inverse each cost one launch error on their promised
inputs. Hence the one-particle walk has clean error at most
$18(8t+2)\delta$, or $18v(8t+2)\delta$ for $v$ occupied slots,
before adding the wedge costs.

Put $L=2+d+\lceil\log_2(2K)\rceil+p$. Each particle uses a constant
number of integer roots, divisions and products per launch, each
costing $O(L^2)$ elementary gates. Compute and uncompute one slot's
arithmetic at a time, retaining only its $O(L)$-bit result across a
batched step. Each launch uses a constant number of batches of reads
over $O(K)$ records. Each batch takes
$O(KL^2)$ gates with an $O(K\log(2K))$ comparator network such as
[Goodrich's constructive sort](https://arxiv.org/abs/1403.2777).
Thus the walk, including its membership tests and inverse launches,
uses $O(KL^3)$ gates. With one switch bit per comparator and reusable
arithmetic scratch, the walk needs $O(KL+L^2)$ live qubits. Batcher
sorting gives $O(KL^4)$ gates. Both estimates charge for data access.
These are asymptotic circuit bounds. The reference enumerates
rectangles and constructs matrices for verification only.

Run `uv run --no-sync pytest -q tests/test_prefix_launch.py` from
the repository root. The tests include explicit small coin states,
conditional offset erasure, repeated windows, dirty targets, overflow,
wide integer masses and full amplification on all 255 nonempty
subsets of a three-bit coordinate universe.
