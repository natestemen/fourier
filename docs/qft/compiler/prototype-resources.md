# Counting the small direct QFT prototype

The [degree-by-degree CSV](../../../data/prototype_resources.csv) gives logical
resources for the [original full-circuit emitter](../../../experiments/full_qft_gate_probe.py)
on canonical transversal digits. It covers all degrees from 1 through 32
at nine fractional weight bits and nine fractional angle bits. This prototype
keeps long arithmetic histories and tests them during amplitude amplification.
The counts describe this specific implementation. They do not estimate the
optimized [direct construction](direct-clifford-cost.md) or the recursive
slab algorithm.

| Degree | Persistent data | Peak logical qubits | Native Toffolis | CX after lowering |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 70,782 | 442,908 | 3,407,750 |
| 3 | 24 | 76,019 | 1,030,686 | 8,023,162 |
| 5 | 60 | 116,721 | 4,333,022 | 34,732,090 |
| 10 | 160 | 245,205 | 21,260,698 | 173,365,411 |
| 16 | 320 | 709,951 | 87,720,948 | 710,428,562 |
| 32 | 768 | 1,095,857 | 484,301,752 | 3,982,957,151 |

## Reading the numbers

- `persistent_data_qubits` counts the input digits, shape and two tableau
  registers. Each has $n$ words of $\operatorname{bitlength}(n)$ bits.
- `logical_qubits` adds the largest shared work pool over all inductions and
  boundaries, plus one fixed control when the circuit uses an unconditional
  $R_y$. Work is reused between stages. All data registers are counted even
  if some of their bits are always zero on valid inputs.
- `toffoli`, `cx`, `cry`, `ry`, `x`, `z` and `phase` count native instructions.
  The last column `finite_cx` is a separate total for a lowered program.
  Never add the native Toffolis to that total. The
  [finite lowering](../../../experiments/finite_gate_lowering.py) uses six CX
  per Toffoli and two per emitted controlled or uncontrolled rotation.
  Its one-qubit synthesis words account for no further CX. Thus, whenever
  synthesis succeeds, the exact two-qubit count for this lowering is
  $N_{\rm CX}+6N_{\rm CCX}+2(N_{R_y}+N_{\rm CR_y})$.
- Counts precede gate cancellation or routing and exclude conversion from
  one-line permutations, physical error correction and magic-state factories.

## Accuracy

Fixed arithmetic widths do **not** guarantee a common end-to-end error across
degrees. Numerical checks of all input columns gave a clean-subspace operator
error of about 0.0003932 for $S_2$ and 0.005074 for
[$S_3$](../../../data/full_qft_gate_S3_b9_c9.json). Both used Qiskit 2.3.0
and a $10^{-5}$ synthesis target per public rotation. The audits include
pruning bounds and exclude floating-point roundoff. No inference about
larger degrees' accuracy follows from these runs. The counter does not
synthesize the one-qubit words or simulate the Fourier matrix.

## Reproduction and checks

Run the [counter](../../../experiments/prototype_resources.py) from the repository
root. The command below regenerates the CSV with the default widths in Bash
or Zsh.

```sh
.venv/bin/python experiments/prototype_resources.py {1..32} > data/prototype_resources.csv
.venv/bin/python experiments/prototype_resources.py 2 3 4 --fraction-bits 7 --angle-bits 8
.venv/bin/python experiments/full_qft_gate_probe.py --degree 2
.venv/bin/python -m pytest -q tests/test_prototype_resources.py
```

The counter invokes the emitter's arithmetic, tag, generator, boundary and
predicate templates with its wire allocator. It stores only opcode tokens
within a block. The same Young generator is counted once per word width,
public position and angle precision. Each extra work bit tested in a promise
reflection adds its own wire and two live temporaries. Forming its negation
and extending the conjunction costs one X, one CX and one CCX, doubled for
uncomputation. For $r=\lceil\sqrt m\rceil$ rounds the induction uses $2r+1$
copies of the column or its adjoint, $r$ of each reflection and $r$ global
phase instructions. Earlier boundaries are counted again when the global word
width increases.

The [tests](../../../tests/test_prototype_resources.py) compare native counts
and peak qubits against emitted circuits at degrees 1, 2 and 4 with
$b=3,c=2$, including the width change at 4. They also check finite lowering
at degrees 1 and 2 and compare with the archived degree-3 audit at $b=c=9$.
Higher degrees use template counting without materializing the full circuits.
