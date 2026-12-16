import Fourier.BatchPayload

/-!
# Unitarity of a lane rotation

Payload invariance is required on the entire register. In particular
the same angle is used for the forward and backward transitions of a
target pair, including on padded or disabled requests.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT

variable {n : ℕ} (u : Fin n) (θ : Bits n → ℝ)

theorem off_flip (x : Bits n) (a : ℝ) : off (flip u x u) a = -off (x u) a := by
  cases h : x u <;> simp [off,h]

theorem unit_circle (b : Bool) (a : ℝ) :
    (Real.cos a : ℂ) * Real.cos a + off b a * off b a = 1 := by
  have e : (Real.cos a : ℂ) ^ 2 + (Real.sin a : ℂ) ^ 2 = 1 := by
    exact_mod_cast Real.cos_sq_add_sin_sq a
  cases b <;> simpa [off,sq] using e

theorem coin_columns (stable : ∀ x, θ (flip u x) = θ x) :
    (coin u θ)ᴴ * coin u θ = 1 := by
  ext x y
  rw [Matrix.mul_apply]
  simp only [Matrix.conjTranspose_apply]
  have a := coin_sum u θ y (fun b => star (coin u θ b x))
  simp only [smul_eq_mul] at a
  rw [show (∑ b, star (coin u θ b x) * coin u θ b y) =
      ∑ b, coin u θ b y * star (coin u θ b x) from
        Finset.sum_congr rfl fun _ _ => mul_comm _ _,a,Matrix.one_apply]
  have ne (z : Bits n) : flip u z ≠ z := by
    intro h
    have e := congrFun h u
    cases t : z u <;> simp [t] at e
  have real (z : Bool) (a : ℝ) : star (off z a) = off z a := by
    cases z <;> simp only [off, Bool.false_eq_true, ↓reduceIte,star_neg,Complex.star_def,
      Complex.conj_ofReal]
  have diag (z : Bits n) : coin u θ z z = (Real.cos (θ z) : ℂ) := by
    rw [coin,Matrix.of_apply,if_pos rfl,if_neg (ne z).symm,add_zero]
  have alt (z : Bits n) : coin u θ (flip u z) z = off (z u) (θ z) := by
    rw [coin,Matrix.of_apply,if_neg (ne z),if_pos rfl,zero_add]
  have conj (v : ℝ) : star (v:ℂ) = (v:ℂ) := Complex.conj_ofReal _
  by_cases e : x = y
  · subst y
    rw [if_pos rfl,diag,alt,real,conj,unit_circle]
  by_cases f : x = flip u y
  · subst x
    have t := alt (flip u y)
    rw [CliffordT.flip_flip,off_flip,stable] at t
    rw [if_neg e,t,diag,star_neg,real,stable,conj]
    ring
  have d : y ≠ flip u x := fun h => f (by rw [h,CliffordT.flip_flip])
  have w : flip u y ≠ flip u x :=
    (Function.Involutive.injective (show Function.Involutive (flip u) from CliffordT.flip_flip u)).ne (Ne.symm e)
  simp only [coin,Matrix.of_apply,if_neg e,if_neg (Ne.symm e),if_neg (Ne.symm f),if_neg d,if_neg w,
    add_zero,star_zero,mul_zero]

theorem coin_rows (stable : ∀ x, θ (flip u x) = θ x) :
    coin u θ * (coin u θ)ᴴ = 1 :=
  mul_eq_one_comm.mp (coin_columns u θ stable)

end Fourier.Exterior.Batch
