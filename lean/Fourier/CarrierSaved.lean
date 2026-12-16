import Fourier.CarrierNatural

/-!
# Explicit sector amplitudes after a chunk save

The original tableau and shape are stored in an ordinary memory
coordinate. Its value selects the corresponding orbit column on
every input, without an external reference to multiplicity spaces.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents
variable {n : ℕ} {X Y : Type}
  (D : Action n X) (s : (μ : Shape n) → Tableau μ) (v : X → ℂ)

def saved : (X → ℂ) →ₗ[ℂ] Memory n → X → ℂ :=
  (shift D (save s)).comp (insert none)

theorem saved_sum (law : Law D) :
    saved D s v = ∑ a : Index n,
      scale a.1 • put (some a) (orbit D v a.2 (s a.1)) := by
  conv_lhs => rw [expand D v law,map_sum]
  apply Finset.sum_congr rfl
  intro a _
  rw [piece,map_smul]
  change _ • shift D (save s) (put none (orbit D v a.2 a.2)) = _
  rw [shift_copy D (save s) (orbit_copy D v law a.2)]
  rfl

theorem saved_none (law : Law D) : saved D s v none = 0 := by
  rw [saved_sum D s v law,Finset.sum_apply]
  apply Finset.sum_eq_zero
  intro a _
  rw [Pi.smul_apply,put,if_neg (by simp),smul_zero]

theorem saved_at (law : Law D) (a : Index n) :
    saved D s v (some a) = scale a.1 • orbit D v a.2 (s a.1) := by
  rw [saved_sum D s v law,Finset.sum_apply,Fintype.sum_eq_single a]
  · rw [Pi.smul_apply,put,if_pos rfl]
  intro b ne
  rw [Pi.smul_apply,put,if_neg (fun e => ne (Option.some.inj e.symm)),smul_zero]

end Fourier.Carrier.Circuit
