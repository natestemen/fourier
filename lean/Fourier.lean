import Fourier.BandExtraction
import Fourier.ColumnNetwork
import Fourier.DiagramWindow
import Fourier.ExteriorAngles
import Fourier.ExteriorSteps
import Fourier.FrameOrder
import Fourier.Moments
import Fourier.OutputStrip
import Fourier.SignedInduction
import Fourier.SignedRectangle
import Fourier.StripCharacter
import Fourier.TagErasure
import Fourier.TraceChannel
import Fourier.WindowError
import Fourier.YoungProduct

/-!
The exact two-index Young transform is `Fourier.Young.fourier`.
`Fourier.Young.Grid.Column.run_eq` realizes it by a network of singleton
crossings using only box contents for the local amplitudes.

`Fourier.Boundary.Nodes.Window.young_minor` and `young_vertical_minor`
derive both signed minors from products of Young matrix elements.
`Fourier.DiagramWindow.signedSplit` constructs the geometric sectors.
`Fourier.RectangleSchedule.signed_rectangle` composes the windows
given sector decompositions at the cuts and ordered word placements.

`Fourier.Young.Cut.batched_of_slices` and
`Fourier.TraceChannel.batched_diamond` are conditional circuit theorems.
The compiler still has to deliver verified physical steps, local cut
actions and a resource ledger for the same chronological list.
-/
