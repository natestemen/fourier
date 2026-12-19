# Leading-pair normalization for probability rotations

18 December 2026. The [normalized implementation](../../../experiments/normalized_angles.py)
reduces the widths inside the [probability CORDIC](exterior-angle-compiler.md)
without rounding either of its integer inputs. The same rule applies
to a grid sampler, direct induction and the grid's direct children.
A public choice between the two circuits uses only precision, word
width, the constant-numerator option and the Toffoli decomposition.

## 1. Remove unnecessary root digits

Let $A,D$ be unsigned words of width at most $w$, with desired
half-angle $\phi=\arccos\sqrt{A/D}$ for $A<D$. All $A\ge D$
inputs use the identity. As before, set
$$
 m=b+3,\qquad g=b+4+\lceil\log_2(m+1)\rceil,\qquad S=2^g .
$$
Pad to $2u$ bits where $u=\lceil w/2\rceil$. Use the normalized
variant only for $u\le g+1$. For $D>0$, let $h$ be the number
of leading zero *pairs* of bits in $D$. Then
$$
 2^{2u-2}\le4^hD<2^{2u}.
$$
For $D=0$ default to $h=u-1$. On $A<D$, the common left shift of
$A$ and $D-A$ by $2h$ bits is exact in $2u$ bits. Compute the signed
difference and the live flag *before* these shifts. Invalid branches
may discard high bits of their shifted radicands and still have
the identity output.

Append $g-u+1$ zero pairs to the two shifted radicands. The original
restoring root routine produces
$$
 x=\left\lfloor 2^{g-u+1+h}\sqrt A\right\rfloor,\qquad
 y=\left\lfloor 2^{g-u+1+h}\sqrt{D-A}\right\rfloor.
$$
Each root has just $g+1$ bits, down from $g+u$. The leading-pair
test is a suffix OR over the pairs, with a one-hot indicator at
the first nonzero pair and a final indicator for the remaining
case. Its binary shift bits are parities of these indicators.
An ordinary sequence of controlled shifts by $2,4,8,\ldots$
positions implements the two shifts. When $A=1$ is public the
first root is the one-hot word $2^{g-u+1+h}$, so it needs only the
indicators and constant low zeros. The second root always uses
the shifted difference.

## 2. Precision and cleanup

For a live input the unrounded vector has exactly the original
angle and norm in $[S,2S)$. The CORDIC sign decisions, simultaneous
updates, public increments and final rounding are unchanged.
Use $g+4$ signed bits for the coordinates and $g+3$ signed bits for
the angle. Even on a masked input both roots are below $2S$, so
the gain below two and floor errors give norm less than
$2\sqrt2(2S+m)<8S$. This fits the chosen signed coordinate width.

The [angular error argument](exterior-angle-compiler.md#error-on-all-branches)
only requires initial norm at least $S$ for valid inputs. Comparing
the real trajectory with the same computed signs still gives
relative discrepancy at most $\sqrt2(m+1)/S$. Thus the integer
rotation index has the same $1.5\cdot2^{-b}$ operator error, including
both endpoint conventions. These are bounds for arbitrary target
states with a perfect gradient. The [shared gradient error](direct-clifford-cost.md#preparation-certificate)
remains a separate once-per-computation charge. All Boolean work,
including leading-pair flags, stays independent of target and gradient.
Reverse it by its physical adjoint after the controlled use. This also
permits the same [phase cancellation](direct-clifford-cost.md#one-shared-phase-gradient)
as for the original rotation.

## 3. Gate counts

Each entry counts a single controlled rotation, all arithmetic
and cleanup, including the controlled kickback and excluding gradient
preparation. The ordinary compiler charges 15 gates per CCX.
The alternative charges nine only inside read-only arithmetic
that is followed by its physical adjoint.

| Inputs | $w$ | $b$ | Ordinary, original | Ordinary, normalized | Phase cancellation, original | Phase cancellation, normalized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unit numerator | 44 | 84 | 2,023,876 | 1,659,520 | 1,513,480 | 1,242,244 |
| Both dynamic | 166 | 80 | 4,505,832 | 2,021,522 | 3,331,788 | 1,498,562 |
| Both dynamic | 160 | 84 | 4,647,352 | 2,187,538 | 3,437,956 | 1,622,458 |

The normalization adds $O(w\log(w+1))$ Boolean operations and the
remaining root and CORDIC arithmetic takes $O(b^2)$ gates. At small
widths the unshifted kernel may be cheaper. The function
**best_rotation** compares the two complete prices whenever the
normalized circuit applies. It uses the original on ties and when
$u>g+1$. The optional unit numerator must be known at compilation.

The [tests](../../../tests/test_normalized_angles.py) run the literal
reversible Boolean tapes over all seven-bit input pairs, with dirty
answer registers and explicit scratch checks. They cover odd input
widths, zero extra root pairs, unit numerators, near-endpoint ratios
at 80 and 84 bits and fallback to the earlier kernel. They compare
small finite gate lists with both the gate counter and its phase
discount. Run them with
**python -m pytest -q tests/test_normalized_angles.py**.
