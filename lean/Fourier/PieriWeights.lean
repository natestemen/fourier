import Fourier.PieriDetour

/-!
# Signed-strip spectator weights in physical contents

These are the magnitudes before applying the row and column phases.
The product is over cells, so no choice of an ordering enters.
-/

noncomputable section
namespace Fourier.Young.PieriWeights
open Contents PieriDetour

def rowWeight (L ν μ : YoungDiagram) (b : Cell) : ℝ :=
  alpha ν μ * ∏ d ∈ ν.cells \ L.cells, Real.sqrt (1 + 1 / (content b - content d))

def colWeight (κ L ν : YoungDiagram) (a : Cell) : ℝ :=
  (alpha κ L)⁻¹ * ∏ d ∈ ν.cells \ L.cells, Real.sqrt (1 - 1 / (content a - content d))

end Fourier.Young.PieriWeights
