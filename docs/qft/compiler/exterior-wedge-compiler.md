# A reversible compiler for variable-degree antisymmetry

[The compiler](../../../experiments/exterior_wedge.py) implements the change
of basis used on either side of the shared one-particle circuit in
[the exterior compiler](exterior-compiler.md). Its public inputs
are a slot capacity $K$, slot word width $B$ and angle resolution.
An unchanged quantum register specifies $0\le v\le K$. The first
$v$ words contain distinct increasing labels, possibly including zero.
The rest are zero padding. The required action is
$$
 |v,x_0,\ldots,x_{v-1},0,\ldots\rangle\longmapsto
 \frac1{\sqrt{v!}}\sum_{\pi\in S_v}\operatorname{sgn}(\pi)
 |v,x_{\pi(0)},\ldots,x_{\pi(v-1)},0,\ldots\rangle .
$$
Either side may be entangled with external registers. All controls
are computed by Boolean circuits and uncomputed. The gate trace
uses X, CNOT, Toffoli, Z and public controlled rotations. Its exact
adjoint supplies the inverse on the image.

## Routing and erasure

Generate independent ranks $r_i$ uniformly from $0,\ldots,i$ for
$i<v$, setting $r_i=i$ otherwise. Apply the phase
$(-1)^{\sum_i(i-r_i)}$ by Z on low bits conjugated by X for odd $i$.
Read indices from $K-1$ down to zero. Assign position $i$ the
$r_i$-th smallest unassigned value, counting from zero. Inactive
positions are therefore fixed. The code is bijective and $i-r_i$
counts the earlier values greater than the value at position $i$.
This proves uniformity and the sign.

To avoid a fresh scan for each rank, split the public value interval
of length $s$ into children of lengths $\lfloor s/2\rfloor$ and
$\lceil s/2\rceil$. Scan the records in decreasing original position
order with a count of remaining left values. A rank below this count
enters the left child and decrements the count. Otherwise subtract the
count and enter the right child. A fixed odd-even merge sorting network
stably groups the two children by sorting on the branch and the record's
position at entry to this node. Recurse on both public lengths. The
singleton leaves are in increasing value order.

Use the retained comparator decisions in reverse order to move the
slot labels from the leaves to the root, then reverse the descending
root order. Reverse the whole Boolean calculation of the controls
from the digits. This is clean because the computation did not read
the moving slots. The controlled swaps of labels are separate from
the inverse control tape.

To erase the digits compute prefix ranks of the new labels with keys
$(\text{inactive},\text{label},i)$. The last coordinate breaks ties
in the zero suffix. At each index-interval split sort by key, count
earlier left-child items in that order, reverse just the count
routing, and add those cross counts to the right child's ranks.
Each earlier smaller pair contributes at its lowest separating
split. On legal labels the reconstructed ranks are exactly $r_i$.
XOR them into the digits and reverse the rank calculation. No input
label, digit or sorting record remains on workspace. All steps are
reversible on the full physical space, even where the labels are
malformed. Zero workspace on return is required on the promised
sector only.

## Precision and cost

For the uniform digit $0,\ldots,i$ prepare bits from high to low.
Each prefix strictly below the corresponding prefix of $i$ needs
only a balanced rotation. Along the single boundary prefix the split
has left count $L=2^j$ and right count $R=(i\bmod 2^j)+1$ if bit
$j$ of $i$ is set. Otherwise only the zero child is legal. Thus
there are $O(\log(K+1))$ public angles per digit and the support is
exact even with rounded angles. Inactive digits are written without
using any nontrivial rotation.

For $R<L$ form $u=\sqrt R/(\sqrt L+\sqrt{L+R})$. Then
$4\arctan u=2\arctan\sqrt{R/L}$. At scale $S=2^{b+8}$ round the
numerator down and both denominator terms up by scaled integer square
roots. The error in $u$ is at most $2/S$ and $u<1/2$.
Truncate the alternating arctangent series after
$\lfloor(b+10)/2\rfloor$ terms, then round to a multiple of $2^{-b}$.
The angle error is below $2^{-b}$. Integer and rational word sizes
are polynomial in $b+\log(K+1)$. For $R=L$ the exact half-angle
shortcut of [the lowering pass](../../../experiments/finite_gate_lowering.py)
handles $\pi/2$. The elementary IR currently stores public angles as
binary64, so the executable restricts $1\le b\le48$.

The rounding contribution to the single-use operator error is at most
the number of rounded rotations times $2^{-b-1}$. Add the finite
lowerer's sum of full controlled-matrix errors. A use together with
its inverse costs at most twice this bound. These are absolute,
phase-sensitive bounds. Floating-point evaluation of the synthesized
words is a numerical check.

There are $O(K\log^3(K+1))$ sorting comparators across both interval
trees. Each involves $O(B+\log(K+1))$ bits, and the scans use
$O(\log(K+1))$ gates per record per level. For logarithmic-size
degree registers the Boolean gate count including all tapes is
$O(K\log^3(K+1)(B+\log(K+1)))$. A separate
$O(K\log(K+1))$ public rotations require finite synthesis.
The asymptotic estimate assumes polylogarithmic synthesis to the
requested error. The finite backend reports compilation failure
when its precision or search limit prevents it from meeting the tolerance.

## Checks

[The tests](../../../tests/test_exterior_wedge.py) exercise every degree
through capacity five, a complex superposition of all subsets of
size at most three of four labels, and the physical adjoint with
illegal labels. Two small instances also execute the flattened
Clifford+T words, independently of the accelerated simulation.

| Capacity | Slot bits | Elementary IR operations | Clifford+T gates | Error against the ideal full-degree column |
|---:|---:|---:|---:|---:|
| 2 | 2 | 59 | 238 | $2.49\times10^{-16}$ |
| 3 | 2 | 1,532 | 23,890 | $6.41\times10^{-6}$ |

These counts are for one direction of the antisymmetrizer with
12-bit angular rounding and $10^{-5}$ synthesis tolerance per
rotation. They exclude the one-particle transform. A two-slot
specialization prepares the signed swap flag and erases it by
comparing the output labels on the degree-two sector.
