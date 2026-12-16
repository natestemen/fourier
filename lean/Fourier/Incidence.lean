import Fourier.ShapeCount
import Mathlib.Data.Fintype.BigOperators

/-! Incidence between consecutive levels of the Young lattice. -/

namespace Fourier.Contents

open scoped Classical

noncomputable def inc {n : ℕ} (μ : Shape n) (ν : Shape (n+1)) : ℕ :=
  if μ.val ≤ ν.val then 1 else 0

end Fourier.Contents
