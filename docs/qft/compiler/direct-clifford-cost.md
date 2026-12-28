# Clifford+$T$ baseline for the grid comparisons

The [counter](../../../experiments/direct_clifford_cost.py) prices the
reference circuit in the [one-grid comparison](seed-walk-cost.md).
It takes a one-line permutation to the two tableau row words and padded endpoint
partition. The error parameter is a channel bound. Count one gate per
single-qubit Clifford, $T,T^\dagger$ or CNOT. The exact [CCX
word](../../../experiments/finite_gate_lowering.py) costs 15 including
seven $T$ or $T^\dagger$. Use all-to-all connectivity, no free data-dependent
access and no resets.

Run `python experiments/direct_clifford_cost.py 1000 100000 1000000 --epsilon 1e-6`.
The total is a constructive **upper** bound. The repeated rotation
kernels and the single synthesized gradient have literal gate counts.
For the specified circuit, `generator_rotation_gates` alone gives a
**lower** bound before any inter-kernel compiler optimizations. It is a
subset of `generators`. Other charges are ceilings for reversible
implementations detailed below. The entire QFT has not been emitted.
The lower bound makes no claim about other QFT circuits.

## One shared phase gradient

For angular precision $p$ use $L=p+2$ qubits in

$$
 G_L=2^{-L/2}\sum_{x=0}^{2^L-1}e^{-2\pi i x/2^L}|x\rangle .
$$

Modular addition of $a$ gives phase $e^{2\pi i a/2^L}$. To apply a
controlled $R_y(\pi j/2^p)$ with $0\le j\le 2^p$, mask the $p+1$ bits
of $j$ into a clean $L$-bit addend by CCX. On the target apply
$S^\dagger$ then $H$. In this basis add $-j$ on zero and $+j$ on one,
with the masked value in place of $j$. Return by $H$ then $S$. This
conjugates $Z$ to $Y$ and gives both half-angle phases with the right
relative sign. Complement all addend bits and set the input carry when
the target is zero. Undo those operations and the mask after addition.
The ripple adder in `_add_mod` restores its inputs other than the sum
register. It takes $2L$ CCX and $4L$ CNOT. Including two target flips,
$2(L+1)$ CNOT, four basis gates and $2(p+1)$ mask CCX gives

$$
 H_p=36L+8+30(p+1).
$$

A public word uses at most this cost by copying the enable into its
set bits. Negative rotations take the actual circuit adjoint. For
two distinct $w$-bit quantum inputs $A,B$ define $C(w,p)$ to be
`rotation_cost(w,p).total`. It is $H_p$ plus twice the count from
executing [the CORDIC Boolean builder](../../../experiments/exterior_angles.py)
on individual wires with CCX priced as above. The second copy is its
literal inverse. The uniform [angle error](exterior-angle-compiler.md)
for $R_y(2\arccos\sqrt{A/B})$ is $1.5\cdot 2^{-p}$, including endpoint
conventions. The [tests](../../../tests/test_direct_clifford_cost.py)
cross-check the counter against the emitted finite circuit and simulate
both columns, both controls and the complete gradient on small words.

For the adjacent Young generators use $C_1(w,p)$, the same count with
a public numerator one. Setting `unit_numerator=True` folds the entire
first square root into constants. At $w=44,p=84$ this brings a generator
rotation from 2,628,024 gates down to 2,023,876. The direct children
and root actions of the grid get the same specialization.

The optional `relative=True` mode prices each CCX in the CORDIC
arithmetic at nine gates, four of them $T$ or $T^\dagger$. Use, in
chronological order on the target,
$H,T,C_b,T^\dagger,C_a,T,C_b,T^\dagger,H$ where $C_i$ is CNOT from $i$.
On fixed controls this is the desired permutation up to basis phases.
Indeed, between the Hadamards the cases $(a,b)=(0,0),(0,1)$ give the
identity. For $a=1$ they give $X$ with an extra relative sign between
its two nonzero entries when $b=1$, so conjugation by $H$ gives a
diagonal for $b=0$ and an off-diagonal for $b=1$. The
[lookup checks](../../../tests/test_shared_lookup_cost.py) verify the
matrix. The Boolean tape then maps a basis input to its usual output
times a scalar phase. The kickback leaves these wires unchanged.
Use the physical **adjoint** of the tape after kickback so the phases
cancel for every input, even with a nonideal gradient. The same applies
when a branch word controls many kickbacks. All kickback gates and
the other direct charges retain the exact CCX price.

### Preparation certificate

Use bit $L-1-j$ for the state with relative phase $e^{-i\theta}$,
$\theta=\pi/2^j$. Apply $R_y(\theta)$ to zero, then $S,H$. The
amplitudes are $e^{i\theta/2}/\sqrt 2$ and $e^{-i\theta/2}/\sqrt 2$.
The known overall phase cancels on unpreparation. For $j=0$ use $X$ for
the preparation of the real state. For sufficiently small $\theta$ skip
the rotation if $2/2^j\le\tau=\epsilon/(32L)$. Otherwise obtain a
controlled word from the existing grid synthesizer with the shared
control set to one. Charge both flips of this control and every gate
of preparation and its adjoint.

The backend's floating error report does not certify this count.
`_first_column` evaluates each candidate at fixed control one in
$2^{-s}\mathbb Z[\sqrt2,i]$ using integers. `_state_error_squared`
bounds all four real coordinates in units $1/U$ for $U=2^{256}$.
It encloses $U\sqrt 2$ between its integer square root estimate and
the next integer. Starting at $\cos\pi=-1$ it encloses each successive
half-angle cosine by rounding $\sqrt{(1+c)/2}$ outwards with integer
square roots. The last half-step uses $\pm c$ for cosine and sine.
For each coordinate the largest opposite-endpoint distance bounds the
error. Sum their squares and require at most $\tau^2$ before accepting.
A backend or certificate failure returns no bound.

The product state differs by at most $L\tau$. Every use with the ideal
gradient returns it exactly, even on dirty logical inputs, since the
gradient is only translated and is never tested. By unitarity the
error from starting with the synthesized state propagates unchanged.
Using the actual adjoint at the end costs at most another $L\tau$
relative to clean zero. Thus total preparation error is at most
$\epsilon/16$, independent of the number of uses. The argument applies
unchanged when an outer circuit supplies the same gradient to many
children.

## Avoiding a promise sort inside amplification

At stage $m$ fix the previous endpoint $\lambda\vdash m-1$. All
arguments are direct sums over this unchanged control. Keep absolute
row and column coordinates for each label of both tableaux across
stages. The left tableau has an extra last slot. In addition to the
branch ordinal $t$, carry a word $a$ for the row of the added box,
which need not be the row of label $m$ after the transversal.
Write $k$ for the number of addable boxes. Use two larger spaces than
the input and output of induction.

* The source space is the disjoint union of A and B. In A the prefix is
  any standard tableau of $\lambda$, the last slot is blank, $a=0$ and
  $0\le t<k$. In B the full tableau is standard of some
  $\mu=\lambda+\Box_a$, the row of label $m$ differs from $a$ and $t=0$.
* The target space consists of every standard tableau of such a
  $\mu=\lambda+\Box_a$, with that row $a$ recorded and $t=0$.

Both spaces allow **every** tag bit pattern and attenuation flag.
All other transient work is clean. The right tableau and unused
digits are spectators. The fixed table of corners, weights and angles
is computed once from $\lambda$ and held through amplification, with
its histories, then exactly erased before the shape changes.

The following gives a unitary between the two larger spaces.

1. Only in A, prepare the branching amplitudes on the ordinal. At a
   dyadic interval with left endpoint $i$ and midpoint $j$, rotate
   **only the pair** $i,j$. Control the branching bit on the higher
   prefix and on every lower bit being zero. Use parent and left
   masses just as in the usual top-down tree. The first basis vector
   produces the usual square-root distribution by induction down
   the tree. The active leaves are consecutive. If $j\ge k$ the right
   child is empty and the rotation is exactly identity. This includes
   zero parents. Thus every active ordinal stays in the active sector
   in both directions, even with rounded positive weights and rounded
   rotations on the ideal gradient.
2. On A, attach the selected box in the last slot, copy its row to
   $a$ and erase $t$. On B, do nothing. The bit $q=[a=0]$ computed
   before step 1 controls the scans. Clear it at the end with
   $[\mathrm{row}(m)=a]$. In a standard tableau label $m$ in row $a$
   must occupy its rightmost box, precisely the new box. Removing it
   gives a standard prefix of shape $\lambda$. Thus A maps bijectively
   after the rotation to that part of the target. B supplies the
   entire complement. See the reversible `start_branch` and
   `finish_branch` and the exhaustive small-shape tests of both
   directions.
3. Apply the selected transversal for every valid tag and identity for
   other tags. Each adjacent generator preserves the standard tableaux
   of the same shape and their coordinates. Rounded pair rotations
   also preserve this subspace exactly. The carried $a$ stays fixed.
   Apply the inverse tag preparation and flag attenuation. These last
   two gates may mix arbitrary tags and flags within the target space.

Consequently $W$ and its implemented version with rounded arithmetic and
ideal gradient both take the whole larger source unitarily onto the whole
larger target. Their adjoints map back. On these alternating spaces the
complete induction reflections reduce exactly to the following tests.

* For $I$, require $a=0$, blank last coordinates, zero ordinal, flag
  zero and tag in $[1,m]$.
* For $J$, require zero tag and zero flag.

In particular no appeal is made to validity inferred from a zero tag
alone on the unrestricted physical space. The tests are the full
projectors **on the two invariant spaces**. An arbitrary extension
elsewhere suffices. Each iterate uses the sign in
$-W R_I W^\dagger R_J$. If the two restricted isometries on $I$ differ
by at most $\eta$ in operator norm, their range projectors differ by
at most $2\eta$ by the triangle inequality. The corresponding
reflections differ by at most $4\eta$. Telescoping the initial
preparation and $r$ reflections gives clean error $(4r+1)\eta$.
No approximation bound on arbitrary active-ordinal inputs is required.
For a later
stage, telescope at its ideal valid input. The initial gradient
replacement argument is applied around the whole computation.

## Gate ceilings

Use $s=\operatorname{bitlength}(n)+2$ bits per coordinate, tag or
row length, $b$ fractional weight bits and
$u=b+1+\log_2 K_n$ bits per mass. At each stage put

$$
 r=\lceil\sqrt m\rceil,\quad c=2r+1,\quad
 K=\operatorname{pow2}(\lceil\sqrt{2m}\rceil+1),\quad
 D=\operatorname{pow2}(m+1),\quad R=\operatorname{pow2}(2m)
$$

where pow2 rounds up. The following budgets contain both directions of
every clean computation unless a direction is explicitly specified.

| Item | Charge per stage |
| --- | ---: |
| Generators | $c(m-1)[C_1(2s,p)+200s^2+5000s]$ |
| Branch angles and scans | $(K-1)[C(u,p)-H_p]+c[(K-1)(H_p+200s)+500sK]$ |
| Weights | $2K(K-1)[300s+100(s+2)(b+1+s)]+54u(K-1)$ |
| Tags and attenuation | $cD(H_p+200s)$ |
| Reflections and iterate signs | $2r\cdot 500s$ |
| Corners and endpoint transfer | $2S(R)+15000sR$ |

Here $S(R)$ is one bitonic sort and its reversal. For
$d=\log_2 R$ use $R d(d+1)/4$ comparators with cost
$140(4s+4)+120$ each. Records have at most $4s+4$ bits. Compare a
$w$-bit key by complementing one operand and running the majority
half of the ripple adder with the appropriate carry. Copy the high
carry and reverse, costing at most $36w+3$. A Fredkin per record bit
costs 17 each. Save the decision through subsequent computations and
invert both swap and decision during unsort. The displayed price
dominates both directions. Ascending and descending comparators
are covered.

The following details explain the linear and quadratic allowances.

* On fresh wires the [adder](../../../experiments/exterior_angles.py)
  `_sum` uses at most five XORs and one AND per bit, at most 25 gates.
  The [Boolean builder](../../../experiments/reversible_gate_ir.py)
  uses at most 19 gates per bit for equality or mux and 60 for
  comparison. An AND of two extra flags costs 15. With width $s\ge4$,
  testing a public prefix including low zeros and additional enables,
  using it, and undoing the test fits $200s$. The other $500sK$
  covers construction and erasure of $q$, two equality scans over
  $K$ slots, at most two flag conjunctions per hit in each scan,
  at most $3s$ CCX and $s$ CNOT per slot for attachment and ordinal
  erasure. The $(K-1)$ angular computations use distinct input wires
  and remain live from before the first column until after the last.
  The tag tree has $D-1$ public nodes, followed by one public attenuation.
* Use the [bounded factors](../../../experiments/direct_induction_precision.py) $0<a/d<1$ for active corners.
  Disabled updates use $1/1$ and inactive leaves start at zero.
  Two ordered differences, a denominator guard, validity flags and
  muxes fit $300s$ in one direction. Modular subtraction of signed
  contents yields the required nonnegative difference on valid
  branches. With $B=b+1+s$, forming a $(b+1)$-by-$s$ product uses
  $15s(b+1)+25sB$ gates by shifted partial products. Restoring long
  division takes $B$ shifts. Each needs one trial subtraction on
  $s+2$ bits, its sign and a remainder mux, at most $50(s+2)$
  gates. Retain the low $b+1$ quotient bits, which suffice on valid
  branches. Reverse all these histories once. A tree node needs
  $50u$ for addition and reversal and $4u$ to supply separate copies
  of the left and parent masses and clear them.
* For adjacent labels $j,j+1$, form the difference of
  $c_{j+1}+r_j$ and $c_j+r_{j+1}$ to obtain signed distance $d$.
  Restrict the operation to $1\le i\le j$ for tag $i$. For
  $|d|=1$ apply a minus sign exactly on the enabled negative branch.
  For $|d|>1$ XOR the enabled negative-distance test into a fresh
  bit $f$, clear the test workspace and swap both coordinates on $f$.
  On this canonical pair compute $D'=|d|$, square it and materialize
  the $2s$-bit denominator $D'^2$. Apply $Z$ on $f$ controlled
  on the enabled nonsingleton sector, then the same sector's
  $C_1(2s,p)$ rotation targeting $f$. This is
  $R_y(2\arccos(1/D'))Z$ in the ideal calculation. Clear the
  arithmetic while the canonical records are unchanged, swap on the
  new $f$ and XOR the enabled negative-distance test from the final
  pair into $f$. Both signs and both output branches are covered.
  One square by shifted partial products and its inverse cost at
  most $2(15s^2+50s^2)$. Three evaluations of the two sums and their
  ordered differences, with at most six comparisons, two muxes and
  ten flag operations per evaluation, plus their reversals, fit
  $4000s$. The two swaps need $68s$. Input copies, phase controls
  and flag transfers fit the rest. Every position executes the full
  CORDIC template even when the enable is zero.
* Source reflection uses at most two tag comparisons and four
  word-zero tests. Combine these with the flag, apply the phase on
  predicate failure and uncompute. The target predicate is shorter.
  Tag positivity can use one zero test. Even charging one comparison
  and five zero tests in both directions, seven extra conjunctions,
  single-bit phase changes and $XZXZ$ for each iterate sign fits
  $500s$ per reflection.
* Build both corner lists by sorting records with key
  (inactive, row), carrying row, column and content. Row $i$ is
  addable exactly when $i=1$ or the preceding row is longer. It is
  removable when its length exceeds the next. Use padded zero
  neighbors. Each list fits $R$ records, including $K$ padded
  outputs. After sorting keep only the first $K$ as controls and
  reverse everything before changing $\lambda$. At that point move
  $a$ into the next right row slot, increment the corresponding
  shape word by a scan, and copy that new length into the right
  column slot. A controlled word increment can XOR the new value
  into a fresh word, swap and XOR the inverse to clear the old value.
  Apart from the two sorts each record needs fewer than 40 word
  operations in each direction including corner comparisons,
  coordinate arithmetic, copies, conditional increments and
  equality-controlled transfers. Even at $100s$ per operation this
  fits the stated $15000sR$.

One-line input costs $500s\binom n2$. At decreasing $m$ keep the
last value as the digit $i_m$ and decrement earlier values greater
than $i_m$. The inverse increments values greater than or equal to
$i_m$. This is precisely deletion of the final value and order
standardization for $t_i=(i,\ldots,m)$. Per pair use compare,
subtract a bit, copy and reverse, then swap and clean via the
inverse function. This fits $4(60+25)s+5s$. Initialization of
$S_1$ and erasure of its deterministic digit cost at most $10s$.
Clear the one-valued digit and set the first length and both row
and column pairs to one with six low-bit flips. At $n=1$ omit
both column writes and all remaining work, leaving just the length
and two row words.
Finally erase both column caches with $4S(R_n)+10000sR_n$.
Per tableau sort copies by (row, label), scan with a counter reset
at row changes, sort by label, XOR the ranks into the original
column slots and reverse both sorts and the scan. The two scans
and copies need fewer than 40 word operations per record per
direction in total. All stages retain at most linear-in-$n$
times polynomial-in-word-width history, since $K^2=O(m)$.

For coherent size $a'\le n$ the caller of `direct_core` may supply
live bits $[m\le a']$. The direct subroutine can take already encoded
digits with zero inactive slots and `one_line=False`. Mask the initial
column at each stage by the live bit in both $q$ tests, every generator
enable and all public rotation enables. On inactive stages this column
is identity on the clean inputs. The later $W^\dagger,W$ cancel because
both reflections and the iterate sign are disabled there. Mask the
endpoint update and initialization too. These extra bit controls fit
the allowances above. Only active labels contribute to the final
within-row ranks, so mask the XOR by the live bit. Shapes, digits and
rows stay zero beyond the requested size. The caller accounts for the
live mask and any rank conversion. The same fixed-width core works
in reverse with the exact physical adjoint.

## Precision

For $0<\epsilon\le 1/2$, set
$\eta=\epsilon/[4n(4\lceil\sqrt n\rceil+1)]$ and use the
[integer schedule](../../../experiments/direct_qft_precision_schedule.py)
at degree $n$ for every level, increasing the angle precision by two.

$$
 b=\max\{\lceil\log_2(2(K_n-1)(2n)^2)\rceil,
             2\lceil\log_2(16K_n/\eta)\rceil\},\qquad
 p=2+\lceil\log_2(256(n+K_n+1)/\eta)\rceil .
$$

Each active mass is at least $(2n)^{-2}$ before rounding.
The $K_n-1$ multiplications by factors at most one lose at most
$(K_n-1)2^{-b}\le (2n)^{-2}/2$ in total, preserving positivity.
The resulting state error is bounded by
$\sqrt{2K_n(K_n-1)2^{-b}}<\eta/8$. The public tag and attenuation
angles use [elementary series](exterior-resources.md#probability-rotations-and-synthesis) to error at most
$2^{-p}$ in the physical rotation angle, then nearest-grid rounding.
The flag's zero amplitude is $\sqrt m\sin(\pi/(4r+2))$.
Including the half-angle factor, every rotation has operator error
at most $2\cdot2^{-p}$. There are $m+K+D-2$ per column, so their
sum is below $\eta/8$. Amplification and the outer recurrence thus
use at most $n(4\lceil\sqrt n\rceil+1)\eta=\epsilon/4$ in clean
operator norm, plus $\epsilon/16$ for the shared gradient. Twice
this bounds the channel error, including leakage and entangled
references. When using `direct_core` inside a larger circuit, the
caller instead assigns the column budget, widths and gradient cost.
