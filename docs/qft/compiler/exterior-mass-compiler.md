# Interlacing masses from quantum coordinates

The [mass compiler](../../../experiments/exterior_masses.py) computes the squared
weights of the [exterior transform](exterior-compiler.md) from quantum
registers holding the source nodes. The circuit XORs the fixed-point
outputs into the answer registers and restores all work, leaving the
source nodes unchanged.
The [tests](../../../tests/test_exterior_masses.py) exercise the direct gate list,
hierarchical lowering, signed fixed-point arithmetic and padded active counts.

## Contract

Let $K$ be the public capacity and $d\ge1$ the common unsigned coordinate
width. A common translation of signed coordinates preserves all gaps.
The two allowed orders are
$$
  y_1<x_1<\dots<y_k<x_k,\qquad
  x_1<y_1<\dots<y_{k-1}<x_k .
$$
The second layout reserves a star in addition to the ordinary $y$ columns.
The active count $0\le k\le K$ can be quantum. Empty lists have no
nonzero output. Inactive suffix values are arbitrary. Cancel ties before
calling the compiler. On active coordinates the outputs approximate
$$
 \alpha_x^2=\frac{\prod_y|x-y|}{\prod_{x'\ne x}|x-x'|},
 \qquad
 \beta_y^2=\frac{\prod_x|y-x|}{\prod_{y'\ne y}|y-y'|}.
$$
All output words are little endian with $B$ fractional bits and at least
$B+2d+1$ bits total. Inactive answers are zero. The [weight bounds](../routing/five-thirds-audit.md)
put each positive squared weight between $2^{-2d}$ and $2^{2d}$.
An absolute error below $2^{-B}$ therefore gives relative error at
most $2^{2d-B}$. In particular take $B\ge2d+\lceil\log_2(1/\rho)\rceil$
for relative tolerance $\rho$. A smaller experimental precision can
round an active mass to zero and is not covered by a positivity guarantee.

The auto method uses direct integer products at $K\le4$ and the dyadic
multipole circuit otherwise. The direct branch uses exact integer gaps,
masked factors $1$, and one final integer division after shifting the
numerator left by $B$ bits. It rounds down and never truncates a product.
Explicitly forcing that branch at arbitrary sizes does not give the
near-linear bound.

## The scalable straight-line program

Let $N=2K$ or $2K-1$ be the total number of supplied coordinates, padded
as needed. Merge the two lists by their public alternating index pattern.
Replace inactive nodes by $2^d-1$ with charge zero. Every active $x$ has
charge $-1$ and every active $y$ charge $+1$. The self-excluded potential
$\sum_s e_s\log|t-s|$ gives the log squared weight at $x$ and its negative
at $y$.

At box width $w=2^\ell$ use the integer box number $b(t)=\lfloor t/w\rfloor$
and centered coordinate $u(t)=(2(t\bmod w)+1-w)/w$. For a target and
source take the coarsest width where their boxes are non-neighbors.
The signed offset $j=b(t)-b(s)$ is $\pm2$ or $\pm3$. For magnitude
three the higher box must be odd. This tests that the parents are
neighbors. Each distance of at least two is covered just once. At
distance one the log is zero, and distance zero is excluded.

Compute source moments $M_i=\sum_s e_s u(s)^i$ in the matched box.
The source records, with keys $2(b(s)+3)$, are sorted. The requests,
with keys $2(b(t)+3-j)+1$, are sorted too. Pad each run to the next
power of two, reverse the second, and perform a fixed bitonic merge.
A segmented prefix sum by the high part of the key gives each query
its box moments. Reversing the recorded switches on the sums alone
returns all answers to their original target order. The zero-charge
suffix is harmless even when the last active node equals its sentinel.
There is no target-by-source scan.

For $u=u(t)$, put $q=u/(2j)$ and $z=1/(2j+u)$. Then
$$
 \log |t-s|=\log(w|j|)+\log(1+q)+\log(1-z u(s)).
$$
Use $p$ terms for $\log(1+q)$ and the geometric expansion of
$z=(2j)^{-1}(1+q)^{-1}$. The whole box contributes
$$
 M_0\big(\log(w|j|)+\log(1+q)\big)-\sum_{i=1}^p M_i z^i/i
$$
up to truncation and rounding. Horner evaluation keeps the number
of arithmetic operations linear in $p$ for each matched query. Width
one only needs $M_0\log|j|$. The constants $\log2,\log3$ use public
rational power series for $2\operatorname{atanh}((a-1)/(a+1))$.
These are compile-time constants, independent of the input nodes.

## Rounding and overflow

Write $l(t)=\lfloor\log_2(t)\rfloor+1$ for positive integers.
The implemented conservative parameters are
$$
 p=B+6d+2l(N)+24,\quad F=p+3l(p)+8,\quad
 W=F+2d+l(N)+l(d)+9 .
$$
All arithmetic uses $W$-bit words. Signed values have $F$ fractional
bits and use two's complement. Put $\lambda=2^{-p}$ and
$\delta=2^{-F}\le\lambda/(256p^3)$. Every fixed-point multiply
rounds down with absolute error below $\delta$. The low $W+F$
bits of the product of sign-extended operands suffice for the
$W$ bits after the arithmetic shift.

For a source the $i$th power has error at most $i\delta$, by
$|u(s)|\le1$. The moment error is at most $Ni\delta$. Its zeroth
moment is exact. The constants $\log2,\log3$ have error below
$2\delta$ by the geometric tail at argument at most $1/2$ and
one final floor. The computed $q$ has error at most $2\delta$
and absolute value below $1/3$. Both Horner recurrences in $q$
contract by at least a factor of three. The omitted tails are
at most $\lambda$ for the log correction and for the scaled
reciprocal. Summing the geometric rounding errors and using the
derivatives on $[-1/3,1/3]$ gives error at most $2\lambda$
for each. In particular $|\widehat z|\le1/2$. On that interval
the derivative of the moment polynomial is at most $2N$.
Its omitted tail at the true $z$ is at most $N\lambda$.
Each computed coefficient $M_i/i$ has error at most
$N(i+1)\delta+2\delta$, and the remaining Horner products cost
at most $2\delta$ in aggregate. Together the errors of the
constant and variable parts are bounded by $16N\lambda$ per
offset. Four offsets per level give total log error
$\Delta\le64Nd\lambda<1/4$.

The exponential uses $h=2^{l(4d+4)}\le8(d+1)$, hence the reduced
argument has magnitude at most $1/2$ even with the extra floor.
Use a degree-$p$ Taylor polynomial and $l(4d+4)$ squarings.
The coefficients $\lfloor2^F/i!\rfloor$ follow by successive
integer divisions by $i$. The Taylor tail and contracted rounding
cost at most $2\lambda$ absolute error at the initial reduced
exponential, or $4\lambda$ relative to its exact value. Each
exact intermediate exponential of the approximate log is between
$2^{-2d-1}$ and $2^{2d+1}$. Relative error in a squaring therefore
obeys $e'\le 2e+e^2+2^{2d+1}\delta$. Induction bounds all those
errors by $h^2(4\lambda+2^{2d+1}\delta)<1/2$, using the factor
three in the recurrence. The final absolute error before rounding
to $B$ fractional bits is at most
$$
 2^{2d+1}\left(64Nd\lambda+
         h^2(4\lambda+2^{2d+1}\delta)\right)<2^{-B-2}.
$$
The displayed parameters suffice by $h^2\le 2^{2d+6}$ and
$N<2^{l(N)}$. Rounding to nearest at the very end leaves less than
one unit of absolute error in the output integer.

Signed moments and the partial sums of log contributions stay
within $O(N(d+1))$ because every accepted source contributes once
and each unrounded log has magnitude at most $d\log 2$. Intermediate
log and moment Horner quantities are bounded by $8N(d+1)$, and
squaring values stay below $2^{2d+2}$. The extra integer bits in
$W$ also accommodate the public sentinel key $2^{d+5}$. Inactive
log values are set to zero before exponentiation. The argument is
on the promised node space. The gates remain reversible outside it.

## Physical lowering and resource accounting

Each instruction writes a fresh word. Constants, shifts and masks
are literal X or CNOT lists. For an arithmetic operation, copy each
operand to its own local register, run the bit-blasted
[Boolean builder](../../../experiments/reversible_gate_ir.py), XOR the result
to its destination, undo its Boolean tape and clear the operand
copies. This makes the schedule independent of operand aliasing.
Scratch of this template is reused between instructions. The whole
program copies the final rounded values, then executes the XOR
templates again in reverse instruction order. On a clean scratch
space each template XOR is self-inverse, including on a dirty
answer. This clears the complete program tape.

There are $O(N d (p+1)\log(2N))$ word operations, counting the
bitonic merges and their payload routing. Each template costs
$O(W^2)$ gates or less, and uses at most $O(W^2)$ reusable scratch.
The stored word tape costs $O(N d(p+1)W\log(2N))$ wires.
Thus this compiler is near-linear in the public mode count for
logarithmic coordinate and precision widths. Its constants are
large. For $K=5,d=4,B=8$ with square lists and a quantum active
count, one mass XOR alone gives 6,029,974 X, 13,060,631,306 CNOT,
8,327,641,964 Toffoli and 28,741,476 physical wires, including
both directions of cleanup. The count comes from the multiplicities
of elementary gate templates in the compressed circuit.

Use `mass_plan(K, d, star=False, bits=B, padded=True)` for the scalable
program. Its gate iterator remaps actual elementary templates to
wire numbers. Its counter uses the multiplicity of each emitted
template times its gate histogram. Its word evaluator executes
the same schedule with fixed-width integer semantics. Tests compare
an intentionally tiny full template expansion to that evaluator.
At recommended guard widths the complete multipole expansion is
too large for a literal basis sweep. The direct small branch is
checked by applying every Boolean gate to packed basis inputs.

### Counts at the exterior compiler's default mass precision

For eight-bit coordinates and twelve angle bits the
[exterior compiler](../../../experiments/exterior_compiler.py) selects
$B=12+2d+2=30$ fractional bits. The following counts are for **one**
clean mass XOR on square lists with a quantum active count. Every row
uses the multipole program, including $K=4$ where automatic selection
would use direct products. The full transform calls this XOR twice,
once before preparation and once after the prefix tables are cleared.
The mass work area is reused. These figures exclude the tables, the
walk and all other exterior operations.

| Capacity $K$ | X, CNOT and Toffoli gates | Clifford+T gates | Logical qubits |
|---:|---:|---:|---:|
| 4 | 180,495,666,540 | 1,181,140,652,300 | 100,725,702 |
| 8 | 380,436,731,502 | 2,485,669,466,926 | 239,892,075 |
| 16 | 801,098,444,170 | 5,226,414,436,778 | 560,656,490 |
| 32 | 1,685,395,561,256 | 10,979,986,539,880 | 1,291,789,936 |
| 64 | 3,542,814,931,508 | 23,048,998,245,524 | 2,942,990,142 |
| 128 | 7,441,155,628,352 | 48,346,734,780,608 | 6,643,170,425 |

To reproduce the table, run this Python code from the repository root.
The [finite gate word](../../../experiments/finite_gate_lowering.py) uses 15
gates per Toffoli, of which seven are T or its adjoint.

```python
from experiments.exterior_masses import mass_plan

for k in (4, 8, 16, 32, 64, 128):
    plan = mass_plan(k, 8, star=False, bits=30, padded=True)
    counts = plan.gate_counts()
    raw = sum(counts.values())
    print(k, raw, raw + 14 * counts["ccx"], plan.qubit_count)
```

The test of the exterior scheduler isolates both mass calls, with
39 occupied core wires between the shared data and the mass scratch.
It checks all 168 packed input lanes of a reduced-precision two-row
star program, including the output XOR, its inverse and the full
Boolean gate counts. A separate numerical test uses the nodes
$X=(0,127,255)$ and $Y=(126,128)$. The middle squared row weight
is $1/16256$. With only 12 fractional bits it rounds to zero. It
survives at both $B=16$ and $B=30$, which illustrates why the mass
precision includes a coordinate-width allowance.
