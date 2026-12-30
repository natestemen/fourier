# The D⁵ manuscript and RRZ at 100 to one million boxes

[range.csv](range.csv) uses the 78 [unmodified RRZ v1.0.0 estimates](../qft_wide/reference.csv)
at operator error $10^{-3}$. No grid-hybrid resource counts enter this
comparison. We use the [updated theorem](../../docs/qft/hexagon/main.tex)
and its [precision rule and cutoff](../../docs/qft/hexagon/bounds.tex)
at diamond error $10^{-3}$. This is a stricter accuracy allocation on our side.

The top panels divide each series by its own value at 100. For our paper
the factors are $n^{3/2}D^5$ and $nD^5$, with
$D=12+\lceil\log_2(n+1)\rceil$. For RRZ the series are the Toffoli-class
and qubit estimates. Our theorem bounds Clifford+T gates with unknown
constants. The normalized comparison only shows growth. Its vertical
separation has no interpretation as a gate or qubit saving.

Every plotted input is below $M=2^{70}$. The lower panels use one
allowed realization of the base, the [whole-column sweep](../../docs/qft/hexagon/grid.tex).
We use [PaperCall](../../experiments/qft_qualtran/paper.py) and the
`paper` allocation from the [existing count model](README.md). It
charges $n^2$ padded general exterior cells, plus matching preparation.
The theorem leaves the implementation of the base open. The counts
in this plot depend on the modeled primitives and allowances.

The [logical space estimate](../../experiments/qft_qualtran/paper_base_space.py)
keeps the root registers and takes the maximum live storage over matching,
moments, exponential arithmetic and particle launch. Stage columns each
include the shared registers. We serialize cells, keep the Horner numerator
history through reversal, and retain the scan work for one sorted join.
Local arithmetic and sorting costs use Qualtran qubit counts. The entire
circuit has no verified wire allocation. Fixed-angle synthesis and
physical error correction are excluded.

To regenerate in the [pinned environment](../qft_optimized/induction.md#reproduction-in-an-isolated-environment)
from the repository root, run

~~~sh
d=/tmp/fourier-rrz-v1-0-0
export MPLCONFIGDIR="$d/mpl"
"$d/.venv/bin/python" -m experiments.qft_qualtran.paper_range
"$d/.venv/bin/python" -m experiments.qft_qualtran.paper_range_plot
~~~

The figure is saved in `data/plots/qft-paper-range.png` and `data/plots/qft-paper-range.pdf`.
