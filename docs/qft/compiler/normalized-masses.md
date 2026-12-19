# A bounded-width reversible table of squared residues

18 December 2026. The [table builder](../../../experiments/normalized_masses.py)
is a finite-size choice for the [adjacent-box sampler](adjacent-boxes.md).
It also works for the square interlacing lists of the
[signed strip conversion](../induction/local-circuits.md#elementary-signed-run-conversion).
It replaces growing exact products with small mantissas, avoiding
both the large integer quotient and the balancing iteration.
There are still quadratically many gap updates per cell. Retain
the [moment compiler](exterior-mass-compiler.md) for the asymptotic
three-halves argument.

## Real arithmetic and truncation

Use the [interlacing convention](exterior-resources.md#1-interface-and-bounds)
with capacity $K$, coordinate width $d$, angle precision $b\ge1$,
$N=2K$ finite slots in a square and $N=2K-1$ with a star.
Let $B=b+2d$. For a live node $i$, its squared residue is
$$
 z_i=\frac{\prod_{j\text{ opposite}}|x_i-x_j|}
           {\prod_{j\ne i\text{ same}}|x_i-x_j|}.
$$
Only live nodes participate. Here $x_i$ runs over **both** finite
lists. Set every gap with a disabled endpoint to one. For the active
prefix of length $k$ on the first list, use length $k$ on the second
list in the square case and $\max(0,k-1)$ in the star case.
The star itself needs no product. The interlacing rank order supplies
the sign of each subtraction before masking. The circuit has a fixed
schedule, including in the empty case.

Keep numerator and denominator separately in the form
$m\,2^{u-p+1}$ with $2^{p-1}\le m<2^p$ and
$$
       p=b+\lceil\log_2 K\rceil+5.
$$
Start at $(2^{p-1},0)$. For a gap $g$ form $w=mg$ exactly on
$p+d$ bits. Let $a=\operatorname{bitlength}(w)-p$, in $[0,d]$.
Update to $(\lfloor w/2^a\rfloor,u+a)$. Truncation loses at most
$2^{1-p}$ relatively. Each product has at most $K$ factors, so its
ratio to the true product is in $[1-\delta,1]$ with
$\delta=K2^{1-p}\le2^{-b-4}$. Taking the ratio of these two
approximations costs at most $\delta/(1-\delta)<2^{-b-1}$ relatively.

For the resulting numerator and denominator mantissas $m,l$ and
exponents $u,v$, put $h=2d+2$. Since $1/2<m/l<2$ and the true
residue is in $[2^{-2d},2^{2d}]$, the difference $u-v$ lies in
$[-h,h]$. Keep the two exponents **modulo** $2^e$ for
$e=\operatorname{bitlength}(4d+4)$. The modular result of
$h+v-u$ is the actual nonnegative shift, even if both exponents
wrapped many times. The inactive case has $u=v=0$.

Use one restoring division with a $p+1$ bit remainder, one integer
bit and $B+1+h$ fractional bits. Shift the quotient right by $h+v-u$,
keeping the low $b+4d+2$ bits. Since floors nest under power-of-two
right shifts this gives exactly
$\lfloor(m/l)2^{B+1+u-v}\rfloor$. Use its low bit to round the
remaining word up on a tie. The result in units of $2^{-B}$ adds
at most $2^{-B-1}$ absolute error, at most $2^{-b-1}$ relatively.
Thus every positive mass meets the sampler's $2^{-b}$ relative
contract and fits $b+4d+1$ bits. Mask inactive outputs to zero.
Compute both exact inclusive prefix fields, mass and coordinate
times mass, independently on each list. A zero prefix precedes
each list and padding repeats the terminal prefix.

## Literal circuits and space

The [emitter](../../../experiments/normalized_masses.py) uses only
$X$, CNOT and CCX. Carry and shift histories can stay live through
read-only use. A copy of either list is unnecessary. Clear the
entire computation by its physical adjoint before changing the
coordinates or active count. The normal price is 15 gates per CCX.
The [optional relative-phase word](direct-clifford-cost.md#one-shared-phase-gradient)
uses nine in each direction. On basis controls the table builder
then has an extra phase depending only on the controls. The
intervening walk never changes the coordinates or the table.
Consequently the adjoint cancels that phase exactly, also on
superpositions. In a signed deletion, erase the table before
shortening the list.

For example a $p$-by-$d$ product materializes $pd$ partial bits
by AND. Subsequent rows add $p$ bits each, emitting one low bit
and keeping the other $p$ as accumulator. The disposable full
adder uses
$\mathrm{maj}(x,y,c)=c\oplus((x\oplus c)\land(y\oplus c))$ and
uses an old input bit for the sum. Thus the forward product costs
$p(2d-1)$ CCX and $5p(d-1)$ CNOT. An update obtains the leading
position from suffix ORs of the top $d$ bits. Bit $j$ of $a$ is
the parity of the thresholds $[a\ge t]$ at positive multiples of
$2^j$. A high-to-low shift using $z$ binary controls and $w$
desired output bits needs $z(w-1)+2^z-1$ multiplexers. At stage
$j$ retain just $w+2^j-1$ possible output sites.

The counter includes $N(N-1)$ normalized multiplications, all
comparisons and gap masks, $N$ final quotients, prefix products,
scans and their inverses. It accounts for a repeated CCX control
on the shared live flags. The [checks](../../../tests/test_normalized_masses.py)
compare the symbolic counts and fresh wire count with literal
emission, invert the traces on basis states including inactive
suffixes and compare truncated masses with exact rational products.

At $(K,d,b)=(1581,22,80)$ the growing numerator could allocate
$Kd=34{,}782$ bits. The new mantissa has 96 bits, the product
118 bits and each exponent seven bits. For a star the full build
and erasure count is 356,425,378 $X$, 237,925,561,978 CNOT and
93,874,518,220 CCX. With exact CCX this gives 1,646,399,760,656
Clifford+$T$ gates per shared table. The forward tape allocates
47,741,666,429 fresh logical wires for outputs and scratch.
This is a gate-oriented choice. Computing, copying and immediately
erasing each node separately could reuse scratch but would require
charging for recomputation during cleanup.
