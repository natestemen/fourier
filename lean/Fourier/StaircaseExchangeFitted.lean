import Fourier.StaircaseExchangeProcessor
import Fourier.StaircaseExchangeLine

/-!
# Instantiation with the shared exterior walk

Every adapter pair has the same per-cell gate allowance, independently
of the number of shapes, sign patterns, degrees or masked sectors.
The gate and error counts below are for actual Clifford+T lists.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open Staircase.Cauchy CliffordT

variable {ι : Type} [Fintype ι] {m N t p r k h : ℕ}

def fitted (ι : Type) [Fintype ι] (D : Processor m N p r h) (t k : ℕ) : CellSpec ι m (h+t) :=
  fun {_ _} T E F g => ∃ a : (D.build T).Adapters E F,
    g = a.program ∧ a.before.length+a.after.length ≤ k

variable {U V : ι → Frame} {D : Processor m N p r h}
    {T : Row m U V} {E : Layout U (h+t)} {F : Layout V (h+t)}
    {g : Circuit (h+t)}

theorem fitted_error (h : fitted ι D t k T E F g) (x : Family U) :
    dist (eval g (code E x)) (code F (T.step x)) ≤ tol (localBits N p r)*‖code E x‖ := by
  obtain ⟨a,rfl,_⟩ := h
  exact (a.bound (tol_nonneg _) x).trans (mul_le_mul_of_nonneg_right precision_le (norm_nonneg _))

theorem fitted_price (h : fitted ι D t k T E F g) :
    g.length ≤ D.word.length+k := by
  obtain ⟨a,rfl,port⟩ := h
  rw [a.gates]
  exact Nat.add_le_add le_rfl port

variable {xs : List Array.Slot} {A : Lines m U xs V}
    {w : Array.Slot → Circuit (h+t)}

theorem chain_error (h : Chain (fitted ι D t k) w A E F) (x : Family U) :
    dist (eval (Array.emit w xs) (code E x)) (code F (A.run x)) ≤
      (xs.length*tol (localBits N p r))*‖code E x‖ :=
  h.error (fun h => fitted_error h) x

theorem chain_price (h : Chain (fitted ι D t k) w A E F) :
    ∀ s ∈ xs, (w s).length ≤ D.word.length+k :=
  h.price (fun h => fitted_price h)

end Fourier.Staircase.Exchange.OpenRun
