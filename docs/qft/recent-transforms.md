# Which recent Fourier techniques help the full Young transform?

Literature and experiment notes, 30 December 2026. The target is a
uniform circuit for arbitrary superpositions of one-line permutations.
It must return both Young orthogonal indices with the right signs,
charge for coherent access and cleanup, and control the error with
a reference system. I use $D=2+\lceil\log_2(n+1)\rceil+
\lceil\log_2(1/\epsilon)\rceil$.

The most useful combination I found is a compressed classical
multipole calculation inside a quantum walk with a constant number
of batched reads per launch. It gives a proposed
[$O(n^{3/2}D^3)$ gate and $O(nD+D^2)$ space bound](compiler/three-logs.md)
from the working manuscript. The separate
[finite circuit experiments](../../data/qft_phase/README.md) cut the
lowest of three previous Toffoli-class estimates by 27.5% to 63.1%
over the five sampled sizes when retaining growth arithmetic.
Neither establishes quasilinear gate complexity for unrestricted
$S_n$. The [rounded seed argument](routing/rounded-seed.md) isolates
a narrower task that would lower the exponent.

## Search and comparison criteria

I searched arXiv titles, abstracts and full text, the Hexagon index,
and the manuscript's references. Search families included
“quantum Fourier transform symmetric group”, “quantum Fourier
transform toolbox”, “wreath products little groups”, “unitary
groups Howe transform”, “quantum Hahn Clebsch–Gordan”, “quantum
character transform”, “linear gate complexity QFT”, “exact
transducers”, “QROM T rotations”, “Taylor shift” and “sorting
networks halvers”. I followed the references to older subroutines
when their complexity affected the proposed bound. This is a
targeted review. Recent e-prints are treated as authors' claims.
The search found no construction I could verify giving a smaller
power of $n$ for the full problem under these requirements.

I separated total elementary gates, Toffoli or $T$ counts, depth,
and classical arithmetic operations. A saving in one measure needs
a cost conversion before it can improve another. I also checked what
the transform returns and which parameters can grow. A size bound
polynomial in rank and logarithmic in a spectral cutoff can be
excellent for fixed rank while still too large at rank $\sqrt n$.

## Symmetric and finite nonabelian groups

* **Transversal cancellation.** [Bruinsma, Grinko and Ozols,
  Theorems 1.1–1.2](https://arxiv.org/pdf/2608.28569#page=3)
  revisit the subgroup chain of Beals. Their choice of representatives
  gives $\widetilde O(n^3)$ gates and revises the older
  Kawano–Sekigawa analysis to $\widetilde O(n^{7/2})$. The ability
  to move a representative past its neighboring operation is
  valuable. The local signed grid in this project already implements
  that reduction at the level of matrix entries.
* **Coherent erasure.** [Rajakumar, Rathore and Zhou, Theorem 1.1
  and §4](https://arxiv.org/pdf/2612.17325#page=5) obtain
  $\widetilde O(n^{5/2})$ gates through a square-root amplification
  loop for erasing the insertion label. Our use of this principle
  is at a smaller scale. In every dyadic box take a uniform proposal
  on the next power of two and attenuate the desired component to
  amplitude $1/2$ before **one** amplification round. Use the
  adjoint on a conditional remainder. The [walk tests](compiler/prefix-launch.md)
  include a failure of the naive implementation. A clean comparison
  coin can still have an out-of-range proposal, so the overlap needs
  a separate overflow bit.
* **Grouped Young transforms.** The repository's
  [public preprint](https://hexagonmath.org/2612.10654v1)
  gives $O(n^{3/2}D^7)$ gates. Its
  [current manuscript](hexagon/main.tex) already gives
  $O(n^{3/2}D^5)$. All new asymptotic comparisons use the latter.
  At a balanced crossing a matrix can have $\Theta(\sqrt n)$
  independent sites. Even free weight calculation leaves a
  nontrivial exterior transformation on a changing subset.
* **Mackey and Clifford theory.** [Bruinsma, Posta, Stokvis,
  Grinko and Ozols](https://arxiv.org/abs/2608.28573) give a
  polylogarithmic-in-$q$ construction for $\mathrm{GL}_2(\mathbb F_q)$
  and use stabilizer transforms for wreath products. Their
  [Table 4 and Lemma 8.8](https://arxiv.org/pdf/2608.28573#page=63)
  make a transfer possible in the opposite direction. Group equal
  base irreps by stable sorting, then schedule all symmetric factors
  of comparable size together. Our [wreath calculation](routing/wreath.md)
  reduces the overhead beyond $n$ base calls from their
  $\widetilde O(n^3+n^2 L_F)$ to
  $\widetilde O(n^{3/2}+nL_F)$ with explicit index registers.
  The case of equal base labels keeps a full $S_n$ factor, so the
  method does not bootstrap a faster worst-case Young transform.
* **Central functions.** [Muchane](https://arxiv.org/abs/2610.16827)
  obtains the character transform via restriction to the center.
  [Rathore and Zhou](https://arxiv.org/abs/2610.05752) prepare
  character states by Hamiltonian evolution. A character sums the
  diagonal entries inside an irrep. Coherently returning all the
  off-diagonal entries would require additional intertwiners.
  Neither cost was used as a full-transform baseline.
* **Classical near-linearity.** [Cheng](https://arxiv.org/abs/2612.42441)
  studies straight-line programs for the group-algebra DFT over
  solvable groups and $\mathrm{SL}_2(\mathbb F_q)$. There the size
  parameter is the group order. A quasilinear count in $|G|$
  would still scale with $n!$ for the symmetric group. A sparse
  factorization would have to support coherent address generation,
  normalization and inversion to give an efficient quantum circuit.

## Continuous groups, special functions and multiplicity

[Prakash, Sureshbabu, Buts and Chakrabarti](https://arxiv.org/abs/2612.17727)
map bandlimited $SU(2)$ functions through oscillator number states.
Their Hahn and Clebsch–Gordan circuits act on large spins using
polylogarithmically many gates. [Guan and Katiyar](https://arxiv.org/abs/2612.37284)
give a direct arbitrary-spin coupling via coherent rotations and
lowest-weight preparation, including spin labels in superposition.
These provide alternatives for a rank-one recoupling with identified
basis and phase, such as the [crossed Hahn problem](recoupling/hahn-circuit.md).
The open rectangles can have multiplicity labels of growing rank.
A list of fast two-spin transforms does not specify the basis change
on those labels.

[Schmidhuber and Harrow](https://arxiv.org/abs/2612.37677)
give bandlimited $U(d)$ and $SU(d)$ transforms with gate dependence
polynomial in $d$, $\log B$ and $\log(1/\epsilon)$. The
[uniform reset](https://arxiv.org/pdf/2612.37677#page=30) and
[representation measurement](https://arxiv.org/pdf/2612.37677#page=67)
are particularly useful because the same matrix units act on every
copy. The project's [collective reset](routing/collective-reset.md)
uses this to approach highest weight in a fermionic array. What
remains in the reset registers generally depends on the input.
Discarding those registers loses coherence.

Our [rounded endpoint reduction](routing/rounded-seed.md) uses the
copy independence twice. Add short paths on both ends so the
endpoints lie on a common coarse lattice. Remove the left end with
inverse localized intertwiners. On the other end, a reset transfers
the entire unwanted history to a state prepared from known controls.
Its inverse clears that state without knowing the consumed path.
Under the [physical Bell](routing/physical-bell.md) and reset
hypotheses this costs $\widetilde O(K^{3-2\gamma})$ beyond one
rounded call on a $K$-scale array. The same cost suffices without
that call when the path is a sequence of localized segments. The
general rounded path can change distant rows in one step. A faster
circuit for those paths remains the central missing result.

## Cyclic transforms and error management

[Kayal, Mittal, Paraashar and Saurabh](https://arxiv.org/abs/2611.06341)
organize structured Fourier operations around fast multiplication.
A related use of multiplication works here even though the local
kernel is Cauchy. The [weight builder](compiler/compressed-masses.md)
packs three different polynomial translations as integer
convolutions. Its linear count of interacting boxes and the
uniform fixed-point estimates are specific to the present argument.
The construction needs only three-way Toom multiplication. It makes
no assumption about a new optimal integer multiplier.

[Mele, Eisert and Bittel](https://arxiv.org/abs/2612.35432) report
linear elementary quantum cost for an adaptive approximate Fourier
circuit on a binary register at inverse-polynomial accuracy. Their
use of small injected Choi states, decoding and recycling suggests
amortizing repeated operations. The Young cells here depend on
coherent diagram data, and an adaptive cost would require charging
any corrections on those data. The [finite comparison](../../data/qft_phase/README.md)
does allow measured uncomputation when the remaining address
registers suffice for an exact correction.

[De Hart and Jeffery, Theorem 4.1](https://arxiv.org/pdf/2612.45088#page=19)
give an exact transducer from a bounded-error approximation and a
unitary copying the ideal output basis states. For $U=F_n$ this
would require copying $F_n|g\rangle$ with a common phase. The
inexpensive [Bell factorization](reductions/average-upgrade.md)
instead produces a split whose inverse Fourier image is uniform
over $(gy,y)$. A true copy would give $(g,g)$. Those outputs
already differ for the identity element. This rules out that
particular substitution. Both an efficient copy primitive and the
cost of obtaining the requested finite-error circuit would need
proof before using the transducer claim here.

## From the search to finite circuits

[Sünderhauf](https://arxiv.org/abs/2612.24817) encodes public table
entries with sequences of $T$ and $S$ rotations. We retain both
one-hot address banks, omit constant rows separately for each output
bit, and correct a measured answer with controlled $Z$ gates on the
banks. [Gidney's temporary-AND construction](https://arxiv.org/abs/1709.06648)
lets the resource model charge only the forward AND. The resulting
[phase lookup](../../experiments/qft_phase_lookup.py) targets public
axial angles and log tables. The moving mass tables are quantum data
and still pay for reversible joins.

This distinction matters at $10^4$ letters. The
[replayed ledger](../../data/qft_phase/comparison.csv) gives a
43.6% reduction with the original growth workspace schedule and
53.2% with additional retained work. Reusing the affine workspace
lowers the extra growth allocation for the latter from 230,780,619
to 58,287,274 wires. [Saving checkpoints](../../data/qft_phase/checkpoints.md)
gives 4.406 trillion gates with 124,614 extra growth wires. Those percentages
compare logical Toffoli-class budgets at operator error $10^{-3}$.
They exclude dense Clifford corrections, physical latency and the
cost of a factory supplying non-Clifford gates. The asymptotic
space result and these finite estimates are separate tradeoffs.
