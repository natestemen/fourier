import Fourier.BandExtraction
import Fourier.BooleanCompare
import Fourier.CliffordExecution
import Fourier.ColumnFuture
import Fourier.ColumnNetwork
import Fourier.ColumnWave
import Fourier.DiagramWindow
import Fourier.ExteriorAngles
import Fourier.ExteriorSteps
import Fourier.FrameOrder
import Fourier.FrontierRun
import Fourier.Moments
import Fourier.RibbonCompletion
import Fourier.RibbonLabels
import Fourier.RibbonMagnitude
import Fourier.RibbonScaling
import Fourier.SquareMinor
import Fourier.TagErasure
import Fourier.TraceChannel
import Fourier.WindowError

/-!
The exact two-index Young transform is `Fourier.Young.fourier`.
`Fourier.Young.Grid.Column.run_eq` realizes it by a network of singleton
crossings using only box contents for the local amplitudes.

`Fourier.Young.Cut.sweep_sum` evaluates the singleton sweeps on signed
assignments. `Fourier.DiagramWindow.PhysicalStream.recover` recovers the
exterior minor from the actual signed columns in either orientation.
`Fourier.RectangleSchedule.Geometry.closed_unitary` proves unitarity on
binary tables and pairs of signed strip chains with a common endpoint.

`Fourier.Young.Cut.batched_of_slices` and
`Fourier.TraceChannel.batched_diamond` are conditional circuit theorems.
The compiler still has to deliver verified physical steps, local cut
actions and a resource ledger for the same chronological list.
-/
