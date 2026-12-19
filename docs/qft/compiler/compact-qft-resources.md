# Compact circuits for small symmetric groups

The [dense compiler](../../../experiments/compact_qft_resources.py) builds
explicit circuits on $q=\lceil\log_2(n!)\rceil$ qubits, the minimum width
needed to distinguish all group elements. It uses no auxiliary wires.
The [saved results](../../../data/compact_qft_resources.csv) count the
actual CX and one-qubit gates in these circuits.

| Degree | Logical qubits | CX | One-qubit gates | Operator residual |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 1 | 0 | 1 | $1.57\times10^{-16}$ |
| 3 | 3 | 18 | 33 | $2.41\times10^{-14}$ |
| 4 | 5 | 423 | 683 | $2.44\times10^{-12}$ |
| 5 | 7 | 7,289 | 11,390 | $1.45\times10^{-11}$ |

These counts assume all-to-all connectivity and unrestricted single-qubit
Euler rotations. The implementation uses a dense matrix with $4^q$ entries.
That cost limits the method to small instances. Gate counts depend on synthesis
and encoding. No CX optimality claim follows from this experiment.
The counts exclude Clifford+T synthesis and any conversion between
compact ranks and structured registers such as the transversal digits and
tableaux in the [induction prototype](prototype-resources.md).

## Basis and verification

Computational indices $0,\ldots,n!-1$ are lexicographic ranks of one-line
permutations on $1,\ldots,n$. Output indices use the ordered triples
$(\lambda,Q,R)$ from
[`fourier_basis`](../../../experiments/alternative_qft_probe.py).
The compiler reorders the columns of `fourier_reference` from transversal
word order to permutation order before synthesis. The ideal action on all
unused indices is the identity. Qiskit wire 0 carries the least significant
bit.

The $S_1$ circuit is empty and $S_2$ uses a single Hadamard. For $S_3$ through
$S_5$ the compiler applies Qiskit's `qs_decomposition` and transpiles to
`u` and `cx` with optimization level 3 and seed 0. The table used Qiskit 2.3.0
and NumPy 2.4.2. Numerical libraries and compiler versions can affect the
decomposition and counts.

For target $F$ and circuit matrix $U$, the reported residual is the spectral
norm $\|e^{-i\phi}U-F\|_2$ with
$\phi=\arg\operatorname{tr}(F^\dagger U)$. This is a floating-point check
of the full padded operator, including relative phases. A run fails if the
residual reaches $10^{-8}$. This check gives no guarantee of hardware
fidelity or accuracy after finite gate synthesis.

## Reproduce the results

From the repository root, the first command saves the counts, the second
prints an explicit three-qubit circuit, and the third runs the
[tests](../../../tests/test_compact_qft_resources.py).

```sh
.venv/bin/python experiments/compact_qft_resources.py > data/compact_qft_resources.csv
PYTHONPATH=experiments .venv/bin/python -c 'from compact_qft_resources import compile_compact_qft; print(compile_compact_qft(3))'
.venv/bin/python -m pytest -q tests/test_compact_qft_resources.py
```
