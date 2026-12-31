# Smaller growth tapes for the direct Young QFT

At 10,000 boxes, saving one result every 20 growth steps gives
**4.406 trillion Toffoli-class gates** with an extra **124,614 logical
wires** for growth. Keeping every result gives 4.116 trillion gates.
Storing only the AND results and output words of those programs reduces
their workspace allowance from 230.8 million to 58.3 million wires.
The checkpoint version spends 7.0% more gates and reduces that smaller
allowance by a factor of 468.

The [integer counts](small.csv) use direct induction throughout. All
four estimates take a one-line permutation to both row words and a
partition at the same $10^{-3}$ operator-error target. The first
column uses the [previous direct implementation](../qft_optimized/induction.md).
The other three use the [phase lookup and corner edits](README.md),
changing only the time and workspace of Grow. The separate native
RRZ field in the CSV has a different external encoding.

| Boxes | Previous direct | Original Grow | Checkpoints | All results kept |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 994,666 | 550,552 | 491,752 | 325,749 |
| 20 | 3,718,762 | 2,381,993 | 2,001,833 | 1,315,877 |
| 50 | 23,855,797 | 15,865,733 | 12,462,473 | 8,494,963 |
| 100 | 106,250,231 | 74,485,416 | 56,139,816 | 39,236,166 |
| 1,000 | 20,279,533,565 | 14,157,784,818 | 10,890,980,838 | 8,945,154,707 |
| 10,000 | 9.127e12 | 4.959e12 | 4.406e12 | 4.116e12 |
| 100,000 | 4.780e15 | 3.072e15 | 2.992e15 | 2.952e15 |

These are logical gate estimates. The following figures are **additional
Grow workspace** relative to the original allocation, with one level
running at a time. The rest of the transform, including the tableau
registers and temporary lookup banks, still requires space. The table
does not estimate hardware latency, factories or error correction.

| Boxes | Steps per block | Checkpoint wires | All results with affine work reused | All original tape wires |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 2,038 | 40,351 | 104,188 |
| 20 | 1 | 3,359 | 74,438 | 229,974 |
| 50 | 2 | 5,728 | 164,142 | 585,432 |
| 100 | 3 | 8,993 | 333,417 | 1,254,156 |
| 1,000 | 9 | 31,687 | 3,936,231 | 15,569,244 |
| 10,000 | 20 | 124,614 | 58,287,274 | 230,780,619 |
| 100,000 | 56 | 497,295 | 819,450,275 | 3,243,764,610 |

## What can safely be erased?

In the [RRZ growth arithmetic](https://github.com/joelrajakumar/QFT-for-S_n-resource-estimate/blob/v1.0.0/snqft/arithmetic.py)
each of $S$ slots takes $S-1$ steps, starting from $2^F$.
The step inputs are a previous product and the incoming shape's
corner records and validity flags. Each program writes a new product
of $W=F+1$ bits. The final product, masked by the slot's validity,
gives the weight. Tail sums and angles depend only on these weights.

All the attempt rounds take place **before** the incoming shape is
updated. Grow reads the saved angles, corner records and validity
flags, leaving them unchanged. Move, Mix and the amplification
reflections may change the left tableau, digit and flag. None of
these is an input to the programs being uncomputed. The saved values
therefore remain the right ones for each branch, including in an
entangled state. Erase the angles, sums and then weights before
performing the shape update. This reasoning would fail if one tried
to reconstruct a product from the changed tableau.

## Reuse the affine workspace

Use a distinct clean wire for every Boolean node in one RRZ program.
Let $A_p$ be its AND count, $L_p$ its XOR and NOT count, and $o_p$
its output width. Copy the output, then undo just the XOR and NOT
operations in reverse order. Each such target is restored to zero
because all its earlier inputs are still available, including any
AND results. Save those ANDs and the copied output. On reversal run
the affine operations forward, skipping the saved ANDs. This
reconstructs every wire. Uncopy the output and undo the full program
in reverse dependency order using measured AND erasure with phase
correction. The construction adds Clifford gates and leaves the
Toffoli-class charge at $A_p$.

Writing $D_p=A_p+o_p$, the extra allocation at the largest level is

$$
\max_p L_p+S(S-1)D_{\rm step}+(S-2)D_{\rm sum}+S D_{\rm angle}.
$$

Every program has its own output copy. The original allocation
for the masked weights, cached angles, clean constant words and
private scratch is retained. The first tail is a copy of the final
weight and can use that same read-only weight directly. The zero
tail and initial $2^F$ can be supplied from the original work
registers and cleared before every attempt. No temporary workspace
needs to hold a copy of the mutable tableau.

## Keep only block endpoints

For block length $q$, keep one checkpoint of $W$ bits for each
consecutive block of at most $q$ steps of each slot. Include the last
block even when short. A block starts with the previous checkpoint
or the initial constant. Compute its programs with the affine reuse
above, copy the final word to the new checkpoint, then undo the whole
private block. The original masked weight writer uses the final
checkpoint. Sums and angles run on their original schedules.

After the last use unwrite the masked weights and visit each chain
backwards. Replay one block from its preceding checkpoint, XOR away
its saved endpoint and undo the block. At every stage the starting
word remains unchanged. A single private block suffices for all slots
in both directions. Count its output words even when a last word
is also copied to a checkpoint. The resulting extra allowance is

$$
S\left\lceil\frac{S-1}{q}\right\rceil W
+q D_{\rm step}+L_{\rm step}.
$$

The [counter](../../experiments/qft_qualtran/phase_small.py) minimizes
this integer expression over $1\le q<S$. At smaller levels the same
block length fits the same allowance. Each step now runs twice with
measured erasure, down from four full evaluations in the original
schedule. The savings at a level are $2S(S-1)A_{\rm step}$. The
validity mask still runs in both directions, and all repeated
attempts and controls retain their previous prices.

## Checks and reproduction

From the repository root in the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
run the following.

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.phase_small
"$d/.venv/bin/python" -m unittest discover -s tests -p 'test_qft_phase_checkpoints.py'
~~~

The [tests](../../tests/test_qft_phase_checkpoints.py) replay all three
program types, clear the affine work, reconstruct it and check all
wires after reversal. They also test all block lengths on a padded
chain, including ragged last blocks, and independently sum per-level
step costs through 100,000. The small-size estimates use the RRZ
gate-list checks through 50. The calculation remains a resource
model for the complete circuit, with fixed-angle synthesis excluded.
