import Fourier.StaircaseCauchyEngine

/-!
# Invariant bits of the physical launch

The two launches preserve the execution tag and the low rank bits
between the initial exchange and the end of the uncomputation. This
argument includes arbitrary amplitudes on all dirty flag words.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel)

variable {n : ℕ} {u : Fin n} {A B : Particle.Op (Bits n)}

def Preserved (u : Fin n) (A : Particle.Op (Bits n)) :=
  ∀ x y, A y x ≠ 0 → y u = x u

theorem Preserved.ident (u : Fin n) : Preserved u 1 := by
  intro x y e
  by_cases h : y = x
  · rw [h]
  · exact (e (Matrix.one_apply_ne h)).elim

theorem Preserved.mul (a : Preserved u A) (b : Preserved u B) : Preserved u (A*B) := by
  intro x y nz
  by_contra ne
  apply nz
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro z _
  by_cases h : A y z = 0
  · rw [h,zero_mul]
  · have e : B z x = 0 := by
      by_contra f
      exact ne ((a z y h).trans (b x z f))
    rw [e,mul_zero]

theorem Preserved.adjoint (a : Preserved u A) : Preserved u Aᴴ := by
  intro x y nz
  exact (a y x (fun t => nz (by simp [t]))).symm

theorem Preserved.permute (f : Bits n → Bits n) (stable : ∀ x, f x u = x u) :
    Preserved u (atLabel f) := by
  intro x y nz
  by_cases e : y = f x
  · rw [e,stable]
  · exact (nz (if_neg e)).elim

theorem Preserved.turn {v : Fin n} (ne : u ≠ v) (θ : Bits n → ℝ) :
    Preserved u (coin v θ) := by
  intro x y nz
  by_cases e : y = x
  · rw [e]
  by_cases f : y = CliffordT.flip v x
  · rw [f,flip_other ne]
  · exact (nz (by simp [coin,e,f])).elim

namespace Wires
variable {a : Plan} {h : ℕ} (w : Wires a n) (right : Bool) (R C : Dictionary (h+1) a.d)

def ReadOnly (u : Fin n) := ∀ i : Index a, w i = u → u = w.run

theorem H_stable (outside : ∀ i, w.desc i ≠ u) : Preserved u w.H := by
  intro x y nz
  by_contra ne
  exact nz (column_outside _ _ x y u (fun ⟨i,e⟩ => outside i e) (Ne.symm ne))

variable (ro : w.ReadOnly u)

theorem permanent : w.ReadOnly w.run := fun _ _ => rfl

include ro in
theorem H_preserved : Preserved u w.H :=
  w.H_stable fun i e => (show w.desc i ≠ w.run from w.injective.ne (by simp))
    (e.trans (ro _ e))

include ro in
theorem status_ne (i : Fin 5) (n : i ≠ 0) : u ≠ w.status i := by
  intro e
  exact w.distinct n (e.symm.trans (ro _ e.symm))

include ro in
theorem partner_ne (i : Fin (a.d+1)) : u ≠ (w.route right).partner i := by
  intro e
  cases right
  · exact (show w.col i ≠ w.run from w.injective.ne (by simp)) (e.symm.trans (ro _ e.symm))
  · exact (show w.row i ≠ w.run from w.injective.ne (by simp)) (e.symm.trans (ro _ e.symm))

include ro in
theorem drive_preserved : Preserved u (w.drive right R C) := by
  have hs := w.H_preserved ro
  refine hs.adjoint.mul (Preserved.mul ?_ hs)
  refine Preserved.mul ?_ (Preserved.mul ?_ ?_)
  · apply Preserved.mul
    · apply Preserved.mul
      · exact Preserved.turn (w.status_ne ro 3 (by decide)) _
      · intro x y nz
        by_cases e : y = x
        · rw [e]
        · exact (nz (Matrix.diagonal_apply_ne _ e)).elim
    · generalize List.finRange (a.d+1) = l
      induction l with
      | nil => exact Preserved.ident _
      | cons j l ih => exact (Preserved.turn (w.partner_ne right ro j) _).mul ih
  · apply Preserved.permute
    intro x
    unfold clean controlledFlip
    split
    · rfl
    split
    · exact flip_other (w.status_ne ro 2 (by decide)) _
    · rfl
  · apply Preserved.permute
    intro x
    rw [guard,Arm.arm,mutate,set_bit]
    split
    · exact flip_other (w.status_ne ro 1 (by decide)) _
    · rfl

end Wires
end Fourier.Staircase.Cauchy
