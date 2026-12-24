# Approximate Givens factorizations of branching matrices

For the staircase with 16,384 addable cells, the [saved scaling sweep](data/ulv_scaling.csv)
records **923,550 plane rotations** at operator error $2.52\times10^{-4}$.
This is 0.69% of the 134,209,536 rotations in dense elimination. The
experiment measures the length of a classical factorization. It excludes
the cost of computing and applying angles coherently for a superposition
of diagrams.

## Construction

The [branching matrix](docs/a-matrices.md) has a scaled Cauchy tail.
In the hierarchically semiseparable (HSS) description, the key quantity
is the numerical rank of a block of consecutive rows against the columns
outside that block. The [ULV implementation](experiments/ulv_circuit.py)
uses these ranks to select rotations.

1. Partition the active rows and columns into blocks. Compute the singular
   values of each block row's coupling to the other blocks.
2. Rotate within the block so that the $r$ directions with singular values
   above the threshold $\delta$ carry most of the coupling.
3. Use a local QR factorization on the other rows to align them with their
   partner columns. Retire those pairs and repeat on the active rows.
4. Finish by dense elimination. Count the recorded plane rotations and
   measure $\lVert A-L^T D R^T\rVert_2$ with $D$ a sign diagonal.

This adapts the ULV approach of Chandrasekaran, Gu and Pals (2006).
Delvaux and Van Barel (2007) give earlier Givens representations for
rank-structured matrices.

The [proof draft](ulv-proof.md) bounds truncation ranks using interlacing
and dyadic Taylor expansions. Its recursion assumes that each new block
merges whole survivor groups. The numerical implementation repartitions
the active indices by size and can split a group. The draft therefore
does not certify the measured schedule. The retire-step constant also
remains to be checked. A [separate implementation](experiments/ulv_core_transforms.py)
keeps survivor groups intact. The measurements below use the original
size-based grouping.

## Recorded measurements

The scaling sweep used leaf size 32 and $\delta=10^{-4}$. The table
shows staircase rows from 73 runs over 17 sizes.

| Dimension | ULV rotations | Dense rotations | Operator error |
|---:|---:|---:|---:|
| 128 | 4,403 | 8,128 | 9.08 × 10⁻⁵ |
| 512 | 21,324 | 130,816 | 1.25 × 10⁻⁴ |
| 1,024 | 45,328 | 523,776 | 1.43 × 10⁻⁴ |
| 4,096 | 202,895 | 8,386,560 | 1.84 × 10⁻⁴ |
| 16,384 | 923,550 | 134,209,536 | 2.52 × 10⁻⁴ |

The [accuracy sweep](data/ulv_accuracy.csv) has 240 runs for three sizes,
two inputs per size, eight thresholds and five leaf sizes. Choosing the
lowest rotation count for each input and threshold gave the empirical fit
$N/(k\log_2 k)\approx 1.50+0.73\log_{10}(1/\delta)$.
The threshold controls individual truncations. The final operator error
is measured separately.

## Reproduction

Run from the repository root. The first command prints rotation counts,
errors and ranks. The next two compare against saved rows without
overwriting them. The last checks the first two lemmas of the draft.

```sh
uv run --locked python -m experiments.ulv_circuit --sizes 128 256 --ranks
uv run --locked python -m experiments.ulv_circuit --replay scaling --sizes 96 128
uv run --locked python -m experiments.ulv_circuit --replay accuracy --sizes 512
uv run --locked python -m experiments.verify_proof_lemmas
```

The CSVs are historical observations. Replays can differ in both rotation
count and error. Compare the reported values with the saved rows when
assessing changes, especially at the smallest thresholds. The largest
sizes require several dense matrices and substantial memory.
