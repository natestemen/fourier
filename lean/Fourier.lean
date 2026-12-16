import Fourier.BandExtraction
import Fourier.ColumnNetwork
import Fourier.DiagramWindow
import Fourier.ExteriorAngles
import Fourier.ExteriorSteps
import Fourier.Moments
import Fourier.PieriCoefficients
import Fourier.SignedRectangle
import Fourier.StripCharacter
import Fourier.TagErasure
import Fourier.TraceChannel
import Fourier.VerticalPieri
import Fourier.WindowError

/-!
The exact two-index Young transform is `Fourier.Young.fourier`.
`Fourier.Young.Grid.Column.run_eq` realizes it by a network of singleton
crossings using only box contents for the local amplitudes.

`Fourier.Boundary.Nodes.Window.pieri_minor` and `vertical_minor` derive
both signed minors from crossings on the current diagrams.
`Fourier.RectangleSchedule.signed_rectangle` composes the resulting
operations given sector decompositions and ordered word placements.

`Fourier.Young.Cut.batched_of_slices` and
`Fourier.TraceChannel.batched_diamond` are conditional circuit theorems.
The compiler still has to deliver verified physical steps, local cut
actions and a resource ledger for the same chronological list.
-/
