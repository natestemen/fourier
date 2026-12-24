# Repository cleanup

The [branching matrix guide](a-matrices.md) lists the retained results
and [RESULTS.md](../RESULTS.md) indexes the QFT work. The cleanup keeps
the public Python interfaces, their tests and the input tables for
replaying ULV experiments. The earlier synthesis sweeps, figures and
longer derivations remain in Git at `33b8169`.

## Remaining code organization

Start extraction with tableau enumeration and Young generators in `streaming_induction.py` (49 other experiments and 65 test files), strip operations in `pieri_stream.py` (26 and 25), then circuit primitives in `reversible_gate_ir.py` (15 and 28). Keep the independent direct-column reference in `alternative_qft_probe.py` independent of the streaming implementation. Seven GI experiments use that reference too.

Use one package-qualified import style per migrated group. Remove per-file `sys.path` edits as each group moves. Seven tests import helpers from other test files. Move those helpers to test support before moving the Hecke and endpoint tests.

**Target layout.** Keep runnable work under `experiments/`, grouped by the questions in the guides. Move one group with its tests and links at a time. Use `python -m` from the repo root for each migrated runner.

| Proposed location | First examples | Check before moving on |
|---|---|---|
| `experiments/qft/induction/` and `qft/routing/` | Streaming and direct induction, slab-free recurrence, tableau reset | Compare columns against the independent reference and rerun the recurrence tests. |
| `experiments/qft/compiler/` | Gate lowering, exterior compiler and cost runners | Compare the six CSV fixtures and saved gate counts. |
| Other `experiments/qft/` groups | Mirror the existing spin, matching, growth and reduction guides where useful | Each retained line has a distinct result, obstruction or named open problem. |
| `experiments/gi/` | Decoder and detector checks | Replay the audits with current paths and compare substantive fields separately from historical hashes. |

## Organize the writing around results

| Research line | What belongs on the active reading path |
|---|---|
| Young QFT | The [QFT guide](qft/README.md) links the [two-page note](qft/research-note/young-qft-note.tex) and the [batched manuscript](qft/hexagon/main.tex). Distinguish the [direct-induction paper](../paper.tex) and its [PDF](../output/pdf/paper.pdf) from the proposed [three-halves schedule](qft/routing/slab-free.md), the [finite comparison](qft/compiler/seed-walk-cost.md) and the [formal verification](../lean/README.md). |
| Next results | Lead with the [rounded rectangle target](qft/routing/rounded-target.md), the gate cost of [collective phases](qft/routing/cut-phase-pair.md), and end-to-end compiler validation. Keep the earlier [six-band audit](qft/routing/five-thirds-audit.md) because later proofs still use its error accounting. Review alternatives by the precise bottleneck they settle or expose. |
| Earlier proofs | Compare `simple-qft-theorem.tex` section by section with `paper.tex`. Move any unique arguments before retiring the predecessor. Keep `subcubic-qft-theorem.tex` for the distinct streaming route and `qft-optimality-audit.tex` for restricted lower bounds. |
| Graph isomorphism | Preserve this separate result line. Move the 16 root `gi-*.md` files and `amr-journal-audit.md` under `docs/gi/` with [the guide](graph-isomorphism.md) as index. Update relative links together. Keep the 29 scripts, 36 test modules and 8 audit JSONs associated with it. Several audits record literal source paths and hashes. Update replay code before any source moves. |
| Lean | Keep all 815 tracked files. All 808 modules under `lean/Fourier/` are reachable from the library and audit roots. Preserve the distinction between verified ideal identities and conditional gate bounds. Build caches are local and ignored. |

## Check each change

1. Make separate commits for deletions, evidence consolidation, dependency changes, each shared-code extraction and the documentation moves. Inspect an old file with `git show 33b8169:path/to/file`.
2. Run the focused checks in the [QFT guide](qft/README.md#checks) and compare collected test IDs. Run the full Python suite before merging. For intentional test moves, map the old assertions to their replacements. Replay affected tables in a temporary directory and compare measured fields at documented tolerances.
3. Run `tests/test_qft_docs.py` and scan plain-text filenames too. It checks the guide index for all other QFT Markdown pages, but misses unlinked TeX and backtick references. Rebuild touched manuscripts. Run `lake build` in `lean/` if the formal project changes.
4. For future experiments, put the question, result or obstruction, scope, command and evidence together in the relevant guide. If a trial contributes none of these, discard it. Remove this plan when the migration is done.
