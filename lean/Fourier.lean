import Fourier.BenesPanelCircuit
import Fourier.ColumnNetwork
import Fourier.DiagramWindow
import Fourier.ExteriorSteps
import Fourier.FmmAcceptance
import Fourier.FmmMoments
import Fourier.GridCalls
import Fourier.OpenEncoder
import Fourier.PanelVerticalCoverage
import Fourier.PermutationPreparation
import Fourier.RibbonCuts
import Fourier.RibbonInverse
import Fourier.SingletonColumnLocal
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
`Fourier.RectangleSchedule.Geometry.sweep_ends` and `reverse_ends`
identify open rectangles with physical sweeps on the encoded subspace.
`Fourier.RectangleSchedule.UnitGrid.transform_eq` specializes the
geometric construction to ordinary permutations and tableau pairs.
`Fourier.DiagramWindow.Ribbon.exchange_vector` realizes mixed exchanges
and `Fourier.Young.Cut.Panel.Colors.table_action` computes the stable
exchange on a signed cut in compressed coordinates.

`Fourier.Young.Cut.batched_of_slices` and
`Fourier.TraceChannel.batched_diamond` are conditional circuit theorems.
The compiler still has to deliver verified physical steps, local cut
actions and a resource ledger for the same chronological list.
-/
