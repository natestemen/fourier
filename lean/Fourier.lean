import Fourier.BatchRates
import Fourier.ColumnNetwork
import Fourier.DiagramWindow
import Fourier.FmmCircuit
import Fourier.FmmIntegerRange
import Fourier.FmmLaneSite
import Fourier.FmmMassRates
import Fourier.FmmSquareBypass
import Fourier.FmmSquareParallel
import Fourier.FmmTransduction
import Fourier.FmmTreeSites
import Fourier.GridCompiled
import Fourier.GridReadout
import Fourier.GridSectors
import Fourier.OpenLaneCircuit
import Fourier.OpenRadixClean
import Fourier.PaddedWindow
import Fourier.PanelVerticalCoverage
import Fourier.PermutationPreparation
import Fourier.PrimaryBoardBounds
import Fourier.PrimaryChronology
import Fourier.PrimaryNetwork
import Fourier.RibbonCuts
import Fourier.RibbonInverse
import Fourier.RibbonPadded
import Fourier.SecondaryAudit
import Fourier.TagErasure
import Fourier.WindowError

/-!
The exact two-index Young transform is `Fourier.Young.fourier`.
`Fourier.Young.Grid.Column.run_eq` realizes it by a network of singleton
crossings using only box contents for the local amplitudes.

`Fourier.Young.Cut.sweep_sum` evaluates the singleton sweeps on signed
assignments. `Fourier.DiagramWindow.PhysicalStream.recover` recovers the
exterior minor from the actual signed columns in either orientation.
`Fourier.RectangleSchedule.Geometry.sweep_ends` and `reverse_ends`
identify open rectangles with physical sweeps on the encoded subspace.
`Fourier.RectangleSchedule.UnitGrid.transform_eq` specializes the
geometric construction to ordinary permutations and tableau pairs.
`Fourier.DiagramWindow.Ribbon.exchange_vector` realizes mixed exchanges
and `Fourier.Young.Cut.Panel.Colors.table_action` computes the stable
exchange on a signed cut in compressed coordinates.

In `Fourier.RectangleSchedule.UnitGrid.Chunks`, `synchronized` proves
the ideal grouped map on every size at once, with a blank final bank.
`Tape.Passes.compiled` and `Tape.Passes.diamond_bounds` reduce the
physical result to local circuit segments and a bill for their exact
concatenation. Constructing all these segments and their bill remains
open. The binary readout at the final cut is the empty word.

`Fourier.DiagramWindow.placed_error` reduces a signed window to a
single batched particle estimate. Both antisymmetrizers use physical
gate lists, with collision and workspace bounds across all degrees.
`Fourier.Fmm.Integer.Physical.clean` computes the mass table on the
unsorted padded inputs and clears the computation scratch.
-/
