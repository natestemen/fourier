# Compiling the coherent exterior transform

15 December 2026. The [compiler](../../../experiments/exterior_compiler.py)
implements the strict interlacing transform used by the
[six-band construction](../routing/five-thirds-audit.md) and the
[three-halves proposal](../routing/three-halves.md). It handles variable
degree, finite arithmetic, private particle walks, adjoints and cleanup.
The surrounding QFT still has to encode the tableaux, supply the
boundary phases and schedule the recursive calls.

The gate analysis gives **$\widetilde O(K+1)$** at public capacity
$K$ with logarithmic coordinate widths and precision-parametric
synthesis. The executable uses binary64 public angles and accepts
at most 48 angle bits. For a requested uniform error of $10^{-3}$,
the saved five-mode circuit has 652,542,904,114 logical elementary
gates. Computing and erasing the weights accounts for 99.29% of that
total. The [reproduction instructions](#reproduction) explain how
to check these counts and the error budget from saved gate words.

## Interface and convention

Compile for public capacity $K\ge1$, unsigned coordinate width $d$,
and either square or star geometry. The following are **quantum inputs**.

* Two increasing active prefixes with $k\le K$ rows. Square lists obey
  $y_1<x_1<\cdots<y_k<x_k$. Star lists obey
  $x_1<y_1<\cdots<y_{k-1}<x_k$. Store $K$ row records and respectively
  $K$ or $K-1$ ordinary column records. Unused suffix contents are arbitrary.
* Active count $k$ and degree $0\le v\le k$. The vacuous case $k=v=0$
  has no occupied slots.
* The first $v$ slots contain a strictly increasing subset $P$ of the
  active columns. Translate both lists by the same integer into
  $[0,2^d)$. Code the optional star by $2^d$ and order it last.
  All other slots and workspace start at zero. Content zero is legal.

The same slot wires receive the row labels. For fixed geometry the
target isometry is
$$
 |P,0\rangle\longmapsto\sum_{|Q|=v}\det A[Q,P]\,|Q,0\rangle,
 \qquad A_{xy}=\alpha_x\beta_y/(x-y),\quad A_{x*}=\alpha_x .
$$
The node lists and counts are preserved. The positive
[residue weights](exterior-mass-compiler.md) make $A$ orthogonal.
This is the **free** matrix after cancellation in the
[window lemma](../induction/exterior-lemma.md). Forced-coordinate cofactor
signs, transposed-window phases and the ribbon-exchange diagonal
signs belong to the surrounding basis conversions. A star-first basis
also needs the corresponding column permutation sign.

## A direct signed rotation inside each separated pair

The earlier proposal expanded the reciprocal in each separated
rectangle. Once the two labels coexist in a particle, we can compute
their gap reversibly. This removes the series for the **interaction**.
The large-capacity mass computation still expands the log potential.

Use a single public list of descriptors, padded to a power of two $J$.

* Distance one has two signed singleton offsets.
* At widths $w=2^\ell$ for $0\le\ell\le d-2$, use box offsets
  $j=\lfloor x/w\rfloor-\lfloor y/w\rfloor\in\{-3,-2,2,3\}$
  with neighboring parents. For magnitude three the higher box must
  be odd. For magnitude two either parity works.
* Add one descriptor for the whole row set against the star when present.

Every distinct finite pair at distance at least two has a unique
coarsest level with non-neighboring boxes. The parents are neighbors,
so the signed offset is in the list. Each descriptor determines at
most one partner box from either side. Thus $J=O(d+1)$, with no tag
for the box number. Padding and out-of-grid matches give misses.

For one matched pair of boxes $B,F$, put
$$
 a^2=\sum_{x\in B}\alpha_x^2,\qquad b_F^2=\sum_{y\in F}\beta_y^2,
 \qquad t=4J,\quad \nu=\csc\frac{\pi}{4t+2},\quad z=J/\nu .
$$
The star has $b_F=1$ and gap one. Each active slot independently
prepares a uniform descriptor with balanced rotations. In common
register order $(x,y,\mathrm{tag},\mathrm{flags})$, define two
clean-launch isometries $L,R$.

1. $L$ keeps $x$ and samples $y$ with amplitudes $\beta_y/b_F$.
   A matched star writes its canonical code. Its reject flag stays zero.
2. $R$ keeps $y$ and samples $x$ with amplitudes $\alpha_x/a$.
   It phases the term by the sign of $x-y$ and rotates the reject
   flag so its zero amplitude is $h=z a b_F/|x-y|$. The star has
   positive sign.
3. A miss or zero box mass sets a private failure flag, different
   on the two sides. Both sides preserve their source label.

For ordinary separated boxes, every entry of $A[B,F]$ has the
same sign. Testing it between the two normalized weight vectors
gives $a b_F/\max_{B,F}|x-y|\le\|A[B,F]\|\le1$.
Consequently $a b_F/|x-y|\le (|j|+1)/(|j|-1)\le3$,
even using the full box endpoints. Singletons and the star have
bound one. Since $z<\pi/16$, the rotation has constant slack.
There is exactly one matching term per pair. Its contribution is
$$
 (L^\dagger R)_{xy}
   =\frac1J\frac{\beta_y}{b_F}\frac{\alpha_x}{a}
      \operatorname{sgn}(x-y)h
   =A_{xy}/\nu .
$$
For the star the same cancellation gives $\alpha_x/\nu$.

**Raw labels.** The physical reflections check the opposite label,
tag and flags for zero. They leave the source coordinate unrestricted.
This includes missing grid points and malformed star codes. On valid
launches the ideal partner tree emits only occupied labels. A shared
component needs matched launches on both sides, since their failure
flags differ. Thus both valid-to-invalid cross blocks vanish.
In particular expanding the projectors to all raw source words
does not change the walk on valid inputs.

## Circuit, phases and cleanup

The [mass circuit](exterior-mass-compiler.md) uses exact gap products
and division for $K\le4$. Above that cutoff it uses a fixed sequence
of signed fixed-point operations, dyadic moments, bitonic merges and
a scaled exponential. Each instruction expands into X, CNOT and
Toffoli gates. It computes **one** shared table before the walks and
clears it after them. The two mass calls include each call's internal
reverse computation.

For each list, segmented prefix sums give a mass per occupied dyadic
box. Keep one active row per prefix, with a sentinel bit encoding
its depth. Each request layer is a [batched reversible XOR
lookup](../../../experiments/audit_lookup.py) over all slots. The compiler
allows a linear scan per query only at $K\le4$. The source and
partner keys are computed on the descriptor superposition. Starting
at the known partner prefix, read both child masses and rotate the
next free bit. The lookup only reads higher bits, so the entire
lookup tape reverses after this rotation. For the signed flag, use
the two masses, the squared gap and a public fixed-point scale.
Missing addresses, zero denominators and out-of-range inputs have
total reversible defaults. No branch measurement or indexed memory
primitive is used.

[Two restoring square roots and CORDIC](exterior-angle-compiler.md)
compute each angle. Its bits control public rotations. The compiler
synthesizes a half rotation $V$ and emits, in time order,
$V,\mathrm{CX},V^\dagger,\mathrm{CX}$. The inactive action is
exactly identity. The active action $XV^\dagger XV$ cancels any
projective phase of $V$. Negative angles use the actual adjoint
word. Each Toffoli expands to 15 Clifford+$T$ gates, including seven
$T$ or $T^\dagger$ gates. Both the arithmetic tape and the sign
predicate are reversed without touching their inputs.

Let $U_L,U_R$ extend the launches to unitaries on the signal.
In each active slot the walk is
$$
 U_L^\dagger\big[(2RR^\dagger-I)(I-2LL^\dagger)\big]^t U_R .
$$
For unit column vector $q$, set $u=L A q$ and
$R q=\sin(\theta)u+\cos(\theta)u_\perp$ with
$\theta=\pi/(4t+2)$. The two signed reflections increase this
angle by $2\theta$ in the invariant plane. The final angle is
$(2t+1)\theta=\pi/2$, giving the **positive** clean target.
Each launch circuit occurs $2t+1$ times counting both directions.
There are $t$ uses of each reflection. A joint reflection conditioned
on all particles succeeding would implement a different operation.

[Antisymmetrization](exterior-wedge-compiler.md) prepares the signed
permutation state on just the first $v$ slots. With the invariant
data fixed the walks factor as a tensor product. Each launch has
its own tag and flags. The lookup restores its temporary sorting
records even for repeated addresses. Swapping the two label words
puts the result back on the original wires. Undo the permutation
circuit, then the prefix sums and mass table. The inverse is valid
on every physical state. After rounding, failure components can
retain garbage, including after inverse rank erasure. The error
below charges their full norm.

## A uniform error budget

Write $b$ for angle bits, $u=2^{-b}$ and $B\ge b+2d+2$ for
fractional mass bits. The mass error is less than $2^{-B}$
in absolute value. Each positive mass is at least $2^{-2d}$.
All prefix sums are exact on the rounded grid, with extra integer
bits for $K$ summands. Positive masses stay positive, empty groups
stay zero and all nonzero sums have relative error $\rho\le u/4$.

* A tree half-angle is $\arctan\sqrt{m_1/m_0}$. Its derivative
  in the log ratio has magnitude at most $1/4$. The perturbation
  costs at most $\rho/(2(1-\rho))$, with zero children handled exactly.
* The public integer in the flag numerator represents $z^2$ on
  $b+6$ fractional bits. The rational Machin series and sine series
  in the compiler use $P=b+6+\operatorname{bitlength}(J)+24$ bits
  of working precision. Each arctangent remainder is below $2^{-P}$.
  The sine argument is below $1/10$, so after $\lfloor P/3\rfloor+2$
  terms the sine remainder is below $2^{-2P}$. The final scale
  error, including rounding, is below $u/64$. Since
  $0.18<z<\pi/16$ for $J\ge2$, its squared relative error
  $|\widehat{z^2}/z^2-1|$ is at most $u/2$.
  The perturbed $h$ lies between $h(1\pm u/4)\sqrt{1\pm u/2}$
  using matching signs. Thus $|\widehat h-h|\le0.56u h$,
  $\widehat h<0.76$ and the half-angle error is below $0.54u$.
* The [angle arithmetic](exterior-angle-compiler.md) adds at most
  $1.5u$ in operator norm per rotation. A layer is a direct sum
  over controls, so $e=3(d+1)u$ bounds the error of **one clean
  launch**, before public synthesis. A telescoping sum uses the
  ideal tree support at each step.

The gap estimate need only hold for a sampled partner in the matched
box. A dirty destination in the middle of the walk can violate it.
Use the clean launch estimate to compare the two projectors instead.
For isometries $V,\widehat V$ at distance $e$, their range
projectors differ by at most $2e$, and the reflections by $4e$.
Arithmetic scratch clears for arbitrary signal inputs because each
rotation leaves the tape's controls unchanged. The walk therefore
acts by these reflections on the zero-arithmetic-work subspace.
The initial launch costs $e$ and the final unprepare costs $e$ on
the ideal clean image by unitarity. Both reflections repeated $t$
times cost $8te$. The two wedge calls together cost at most $r u$
where $r$ counts rounded rotations in one wedge.

Let $n_\phi$ count all uses of each signed angle, including inverses.
The [independent word checker](../../../experiments/exterior_certificate.py)
bounds the actual rotation error $c_\phi$ relative to its binary64
target by exact cyclotomic arithmetic and rational trigonometric
bounds. Charge an extra $2^{-51}$ per rotation for representing
$\pi$ and its binary rescalings. The other rounded public angles
are exactly representable dyadics for $b\le48$. The resulting
clean-input isometry bound, including reference systems, is
$$
 \boxed{\displaystyle
 \big[3K(d+1)(8t+2)+r\big]2^{-b}
 +\sum_\phi n_\phi(c_\phi+2^{-51}) .}
$$
The direct sum over invariant geometries takes a maximum. There is
no factor for the number of possible input shapes. This is an
analytic bound with machine-checked finite words. The arithmetic
proof has not been formally verified. Very coarse choices can give
a vacuous bound larger than two.

## Why the exponent survives

Use arbitrary connectivity and count bounded-arity gates. Let
$w=O(B+b+d+\log(2K))$ bound the tree, probability and gap words,
let $p,W$ be the multipole order and work width from the
[mass proof](exterior-mass-compiler.md), and let $S$ bound the
length of a synthesized public rotation. The following charges
include reversing the relevant computations.

| Part | Gate count up to constant factors |
|---|---|
| Two mass calls | $K d(p+1)\log(2K) W^2$ |
| Prefix sums | $K(d+1)w$ |
| Both permutation circuits | $K\log^3(2K)w+K\log(2K)S$ |
| One launch across all slots | $K(d+1)[w\log^2(2K(d+1))+w^2+(b+1)S]$ |
| One layer of local reflections or the output swap | $O(Kw)$ |

The direct product and scan options are restricted to constant
capacity. For the launch, the two initial lookups use $O(K(d+1))$
records, then each of $d$ levels uses $O(K)$ records. The arithmetic
per slot consists of $O(d)$ prefix tests and shifts on $O(w)$-bit
words, $d+1$ probability rotations and a constant number of wide
products. Prefix construction and weight computation are **outside**
the $4t+2$ launch calls. There are $2t$ reflection layers.

For target error $\xi$, choose $b$ so the arithmetic term is at most
$\xi/2$, using $r\le K\operatorname{bitlength}(K)$, then
$B=b+2d+2$. The public rotation count is
$O(K[(t+1)(d+1)(b+1)+\log(2K)])$. Allocate the remaining error
across these occurrences. With $d=O(\log(n+2))$, $K$ polynomial
in $n$ and a local inverse-polynomial share of the global error,
$b,B,p,W,w$ are polynomial in the logarithms. The
[Solovay–Kitaev construction](https://arxiv.org/abs/quant-ph/0505030)
suffices for polylogarithmic $S$. Thus the circuit family costs
$\widetilde O(K+1)$ gates. In particular there is no multiplication
by the degree beyond the public $K$ slots, and no recursive QFT
inside a reflection.

The executable uses [grid synthesis](https://arxiv.org/abs/1403.2975)
for shorter words and checks what it actually emits. The exponent
argument needs no expected-runtime or optimality claim for that
search. The Python interface caps angle precision at 48 bits and
uses binary64 targets. It can reject a requested accuracy. Arbitrary
precision in the asymptotic statement requires more public angle
bits and a precision-parametric synthesis method. There is no
practical space or crossover claim.

## What was compiled and what was simulated

The [saved runs](../../../data/exterior_compile_audit.json) contain aggregate
counts by block, public half-rotation words and numerical diagnostics.
These are logical elementary gates and
allocated circuit wires, before hardware error correction. Both
rows below requested a **uniform** error of $10^{-3}$.

| Geometry | $b,B$ | Rounds | Gates | $T+T^\dagger$ | Wires | Upper bound |
|---|---:|---:|---:|---:|---:|---:|
| $K=2,d=2$, star | 24, 30 | 32 | 283,450,366 | 92,404,034 | 115,150 | $2.779\times10^{-4}$ |
| $K=5,d=4$, square | 27, 37 | 64 | 652,542,904,114 | 275,681,231,988 | 51,624,108 | $2.978\times10^{-4}$ |

For five modes, 647,881,152,500 gates come from the two mass calls,
2,904,182,418 from $R$ and its inverse, and 1,756,673,883 from $L$
and its inverse. The remaining 895,313 gates cover prefix sums,
the wedge circuits, reflections and the swap. The arithmetic term
is below $2.873\times10^{-4}$ and all 95,484 rotation occurrences
together contribute less than $1.054\times10^{-5}$.
Large counts come from expanding the multiplicities of actual gate
templates. The iterator can emit the gates serially. We did not
materialize or simulate hundreds of billions of individual gates.

**Numerical examples.** For the star take $X=(0,3),Y=(1)$.
For the square take $X=(1,4,7,10,14),Y=(0,3,5,9,13)$.
Each entry is the largest operator norm over all degrees in the
indicated geometry. The maxima in different columns may occur at
different degrees. These are example errors, separate from the
uniform bounds above.

| $K$ | $b$ | Gates | Full isometry error | Leakage | Clean block error |
|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 51,318,144 | 0.14761 | 0.14721 | 0.01089 |
| 2 | 8 | 74,155,382 | 0.01723 | 0.01644 | 0.00544 |
| 2 | 12 | 111,721,882 | 0.001343 | 0.001297 | 0.000481 |
| 2 | 16 | 160,173,566 | 0.0000648 | 0.0000648 | 0.0000102 |
| 5 | 8 | 383,490,593,024 | 0.05963 | 0.05843 | 0.02398 |
| 5 | 12 | 432,510,034,454 | 0.003562 | 0.003235 | 0.002054 |
| 5 | 16 | 485,490,919,884 | 0.0002144 | 0.0001977 | 0.0001203 |

Forcing the hierarchical mass circuit and batched lookup on the
two-mode eight-bit example gave the same numerical errors at
3,055,067,474 gates. Across the three five-mode examples switching
from ideal public rotations to the emitted words changed the clean
block by less than $3.6\times10^{-9}$. In these examples the leading
accuracy issue is finite arithmetic amplified by the walk. The
leading gate cost is the conservative multipole circuit.

### How the checks retain leakage

The [execution harness](../../../experiments/exterior_execution.py) uses
two independent paths.

* The small full-schedule check streams every reversible instruction
  from mass formation through final erasure, including the actual
  signed reflection gates. It accelerates Toffoli by its exact
  Boolean action and rotations by the matrices multiplied from
  their emitted words. It propagates all physical bits with no
  amplitude cutoff. [Integration tests](../../../tests/test_exterior_compiler.py)
  combine the vacuum and one-particle sectors of different active
  lengths and node tables coherently, check a physical adjoint,
  and separately test simultaneous two-particle preparations and
  local reflection signs. The smallest finite stream is also
  enumerated to verify its histogram.
* For the larger runs execute the fixed-width mass program, gate
  traces of both preparations on **every** raw source label, and
  the actual two wedge launches. The multipole evaluator performs
  the same shifts, truncations and word operations as the expanded
  Boolean templates. A reduced-width full expansion tests this
  correspondence. Compute $C=L^\dagger R$ from the simulated
  amplitudes including all flags. Write the walk state as $L l+R r$
  with $l=0,r=I$. Each pair of reflections updates
  $l\gets l+2Cr$ followed by $r\gets r-2C^\dagger l$ using the
  new $l$. Its clean projection is $l+Cr$. Contract its tensor
  power between the two simulated wedge states. This uses the actual
  nonuniform permutation amplitudes at finite precision. No polar
  correction or normalization is applied.

For clean matrix $M=E^\dagger U$, full physical isometry $U$, clean
embedding $E$ and ideal compound matrix $D$, the squared errors are
$$
 \|U-ED\|^2=\lambda_{\max}(2I-D^\dagger M-M^\dagger D),\qquad
 \|(I-EE^\dagger)U\|^2=\lambda_{\max}(I-M^\dagger M).
$$
These identities include every failure state, even ones corrupted
by running inverse permutation logic off its promised sector.
The floating-point Gram subtraction loses precision near zero.
The independent uniform bound uses no measured Gram matrix.

## Reproduction

Run from the repository root in the configured environment.

    .venv/bin/python -m pytest -q tests/test_exterior*.py tests/test_finite_gate_lowering.py tests/test_audit_lookup.py
    .venv/bin/python -m experiments.exterior_execution

The second command prints fresh JSON. The saved runs used Qiskit
2.3.0. Grid synthesis can choose different words on a new search.
For an exact comparison with the tables, replay the ten saved
circuits. Each call checks the angle dictionary, gate counts and
uniform bounds. The example-level leakage and isometry diagnostics
are separate simulations.

```python
import json
from pathlib import Path
from experiments.exterior_execution import replay

runs = json.loads(Path("data/exterior_compile_audit.json").read_text())["runs"]
for run in runs:
    finite = replay(run)
    print(run["capacity"], run["bits"], finite.report()["elementary"],
          float(finite.error_budget()["total"]))
```

For a fresh circuit use
`compile_for_error(5, 4, 1e-3)` from
[the compiler](../../../experiments/exterior_compiler.py).
`finite.iter_gates()` and `finite.iter_gates(adjoint=True)` return
lazy finite instructions. The saved dictionaries key angles by
exact hexadecimal binary64 strings. H, X, Z, S and T have their
usual meanings, and lowercase s and t denote adjoints.
The numerical `synthesis_bound` field in the resource report is
a sum of floating-point word errors. Use `error_budget()` for the
rational bound, or `uniform_upper` in the JSON for its upward-rounded
display value.
