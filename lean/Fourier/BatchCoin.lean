import Fourier.BatchColumns
import Fourier.PermutationColumns

/-!
# A computed rotation on an arbitrary retained lane

The physical exchange swaps the target with an extra zero bit.
Both rows of the resulting column use the same angle address.
This lemma fixes the negative sign for inputs whose target is one.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT CliffordT.Rotation
variable {n m k q : ℕ}

def off (bit : Bool) (a : ℝ) : ℂ :=
  if bit then -(Real.sin a : ℂ) else (Real.sin a : ℂ)

def coin (u : Fin n) (θ : Bits n → ℝ) : Matrix (Bits n) (Bits n) ℂ :=
  Matrix.of fun y x =>
    (if y = x then (Real.cos (θ x) : ℂ) else 0) +
    (if y = flip u x then off (x u) (θ x) else 0)

theorem coin_sum {H : Type} [AddCommMonoid H] [Module ℂ H]
    (u : Fin n) (θ : Bits n → ℝ) (x : Bits n) (f : Bits n → H) :
    (∑ y, coin u θ y x • f y) =
      (Real.cos (θ x) : ℂ) • f x + off (x u) (θ x) • f (flip u x) := by
  simp [coin,add_smul,ite_smul,Finset.sum_add_distrib]

private theorem flip_ne (i : Fin m) (x : Bits m) : flip i x ≠ x := by
  intro e
  have h := congrFun e i
  rw [flip_self] at h
  cases t : x i <;> simp [t] at h

theorem turned (i : Fin m) (V : Unitary (m+k+1)) (α : Bits m → ℝ)
    (clean : ∀ ψ, Clean m k ψ → Clean m k (V ψ))
    (rotate : ∀ y ψ, pair (fresh k y) (V ψ) = rot (α y) (pair (fresh k y) ψ))
    (x : Bits m) :
    Digit.exchanged k i V (Digit.ket k x false) =
      (Real.cos (α (Function.update x i false)) : ℂ) • Digit.ket k x false +
      off (x i) (α (Function.update x i false)) • Digit.ket k (flip i x) false := by
  refine Digit.sample_ext (Digit.exchanged_clean i _ clean _ (Digit.ket_clean _ _ _)) ?_ ?_
  · rw [Digit.clean_iff]
    intro w j hj hw
    have h (y : Bits m) := (Digit.clean_iff m k _).mp (Digit.ket_clean k y false) w j hj hw
    simp [h]
  intro y z
  rw [Digit.exchange_row _ _ _ _ rotate]
  have f : flip i y = x ↔ y = flip i x := by
    constructor
    · rintro rfl; simp
    · rintro rfl; simp
  have t : Function.update (flip i x) i false = Function.update x i false := by
    funext j
    by_cases e : j = i
    · subst j; rw [Function.update_self,Function.update_self]
    · rw [Function.update_of_ne e,Function.update_of_ne e,flip_other e]
  have s (a b : ℂ) (v w : State (m+k+1)) :
      Digit.sample k (a • v + b • w) y z =
        a * Digit.sample k v y z + b * Digit.sample k w y z := rfl
  rw [s]
  simp only [Digit.ket_sample,f]
  by_cases a : y = x
  · subst y
    cases z <;> simp [(flip_ne i x).symm]
  by_cases b : y = flip i x
  · subst y
    cases z <;> cases h : x i <;> simp [off,a,h,t]
  simp [a,b]

end Fourier.Exterior.Batch
