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
import Fourier.StaircaseActiveControlSeed
import Fourier.StaircaseDirectLeaf
import Fourier.StaircaseEndRegion
import Fourier.StaircaseExchangeRibbonAssembly
import Fourier.StaircaseExchangeSocketIntervals
import Fourier.StaircaseFourierCompiler
import Fourier.StaircaseFourierCount
import Fourier.StaircaseFourierFitted
import Fourier.StaircaseFourierSaveBand
import Fourier.StaircaseFourierScanner
import Fourier.StaircaseFourierStream
import Fourier.StaircaseMeetingPartners
import Fourier.StaircaseMeetingRequested
import Fourier.StaircasePortCanonical
import Fourier.StaircaseProfileLocalMenus
import Fourier.StaircaseRoutingBody
import Fourier.StaircaseStripBoxSlot
import Fourier.StaircaseSweepBandFourier
import Fourier.StaircaseSweepColumns
import Fourier.StaircaseSweepCount
import Fourier.StaircaseSweepMobileRegion
import Fourier.TagErasure
import Fourier.WindowError

/-!
The exact two-index Young transform is `Fourier.Young.fourier`.
`Fourier.Young.Grid.Column.run_eq` realizes it by a network of singleton
crossings using only box contents for the local amplitudes.

The current manuscript's goal is `Fourier.Staircase.MainTheorem`.
`Fourier.Staircase.Physical.main` reduces it to a single finite program
with timed local calls for permutations, Fourier transforms and large
exchanges. Its hypotheses are still open. The recursion uses ranked
dyadic bands, two full-width output actions and no slab factor.
The ideal compressed identity is `Fourier.Staircase.Sweep.band_fourier`.
`Fourier.Staircase.Profile.EdgeScan.Region.signed` builds the signed
sweep from endpoint conversions, shared controls and primitive
operations. `Fourier.Staircase.Transform.Timed.Dispatch.correct`
checks the common routed word given a legal schedule of these meetings.
`Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.child_expansion`
charges an exchange with a retained parent register, given ordinary
fragments, the boundary data and timed emission of its circuit words.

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
