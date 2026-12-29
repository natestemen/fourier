# Hexagon submission

[Hexagon 2612.10654v1](https://hexagonmath.org/2612.10654v1) is the public record for the first version of the paper.

## Build the paper

The [manuscript](main.tex) is split into sections for editing. From the repository root, run the [build script](build.py) with Python 3 and pdfLaTeX installed.

```sh
python3 docs/qft/hexagon/build.py
```

Review `output/pdf/young-qft-hexagon.pdf` and upload `output/pdf/young-qft-hexagon.zip` at [Hexagon](https://hexagonmath.org/submit). The ZIP contains one file, `main.tex`, including the bibliography. The identical source is saved as `output/pdf/young-qft-hexagon.tex`. The [PDF](../../../output/pdf/young-qft-hexagon.pdf) is tracked in the repository. The ZIP and flattened source are generated locally.

## Title

```text
A quantum Fourier transform over $S_n$ in $\widetilde{O}(n^{3/2})$ gates
```

## Contributor and subjects

- The manuscript has no byline. [Hexagon records contributors separately](https://hexagonmath.org/about) using ORCID iDs. Confirm the contributor list before deposit.
- Suggested primary subject is Representation Theory (math.RT). A secondary subject is Data Structures and Algorithms (cs.DS).
- Suggested keywords are quantum Fourier transform, symmetric group, Young tableaux, exterior powers, and quantum circuits.

## Abstract

```text
We give a circuit for the quantum Fourier transform over $S_n$ in Young's orthogonal basis using $O(n^{3/2}\log^5(n/\epsilon))$ Clifford+$T$ gates and $O(n\log^5(n/\epsilon))$ qubits at diamond norm error $\epsilon$. For fixed error, this reduces the gate exponent from $5/2$ to $3/2$. The earlier circuit of Rajakumar, Rathore, and Zhou has a sharper space bound of $(3/2)n\log_2 n+O(n)$ qubits. Our construction groups positions and images of a permutation simultaneously. At a crossing, one set of letters transforms by the trivial character and the other by the sign character. We show that the change of basis is an exterior power of a weighted Cauchy matrix. The one-particle transforms share the computation of the weights and the routing of their lookup requests. To bound the cost of restoring both tableau indices, we also give a circuit for permuting a short interval of labels in a much larger tableau. The gate count includes all data access.
```

## AI use

The [text-generation category](https://hexagonmath.org/search?advanced=1) that best describes this draft is **Primarily AI-generated**. The manuscript includes the following disclosure.

> OpenAI's Codex was used extensively in developing the arguments, writing the manuscript, and preparing computational checks. Parts of the algebra, including the ordinary sweep and signed minor identities, have also been formalized in Lean. The proof above is a mathematical argument. The end-to-end gate and space bounds have not been formally verified, and the complete recursive circuit has not been synthesized or independently reviewed.

Answer the human-understanding question according to the contributors’ own review. The computational checks cover components of the construction. They do not establish the end-to-end bound.

## Before depositing

The parts most worth checking are the limiting argument for common contents in Theorem 3.1, the independent reflections and shared lookups in Proposition 5.1, the cancellation of the auxiliary prefix in Section 7.4, and the count of padded recursive calls in Section 8.

Review the citations and the correctness of the argument, confirm that you have authority to distribute the work, and choose the license. [Hexagon’s submission terms](https://hexagonmath.org/about) explain which parts of a published record remain public after withdrawal.

## Revising the paper

Edit the section files included by [main.tex](main.tex), then rerun the build. It compiles the combined source in a temporary directory so the PDF can be checked against the exact file in the ZIP.
