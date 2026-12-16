import Fourier.PanelRestore

/-!
# Unitarity of the central table operation

All tables in the register, including those outside the signed
horizontal code, receive a unit phase, a stable active-rank Young
action, and a bijective relabeling. The inverse requires no extra
mask or placement label.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel
open Equiv

variable {n k : ℕ} {R S ι : Type}

theorem left_inner (g : GroupN n) (x y : Label n → ℂ) :
    (∑ l, conj (left g x l) * left g y l) = ∑ l, conj (x l) * y l := by
  obtain ⟨v,rfl⟩ := (fourier n).surjective x
  obtain ⟨w,rfl⟩ := (fourier n).surjective y
  rw [← fourier_left,← fourier_left,parseval,parseval]
  exact Equiv.sum_comp (Equiv.mulLeft g⁻¹) (fun t => conj (v t) * w t)

theorem left_scale (p : GroupN n) (c : ℂ) (x : Label n → ℂ) :
    left p (c • x) = c • left p x := by
  funext l
  simp only [left,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_left_comm c]

theorem left_cancel (p : GroupN n) (x : Label n → ℂ) :
    left p⁻¹ (left p x) = x := by rw [← left_mul,inv_mul_cancel,left_one]

namespace Colors
variable (F : Colors n k ι) {L : Fin (n+k) → R} {D : Fin (n+k) → S}
  {P : Plan (n+k)} (G : Bands L P) (u : Reorder L D P.perm) [Fintype ι]

def inverse (w : F.Record D → Label n → ℂ) (T : F.Record L) :=
  ((-1 : ℂ) ^ F.parity G T) • left (F.activePlan G T).perm⁻¹ (w (F.reindex u T))

private theorem square (d : ℕ) : (-1 : ℂ)^d * (-1 : ℂ)^d = 1 := by
  rw [← sq,← pow_mul,mul_comm d,pow_mul]
  simp

theorem central_inverse (w : F.Record D → Label n → ℂ) :
    F.central G u (F.inverse G u w) = w := by
  funext t
  obtain ⟨T,rfl⟩ := (F.reindex u).surjective t
  simp only [central,inverse,Equiv.symm_apply_apply,left_scale,← left_mul,mul_inv_cancel,
    left_one,smul_smul,square,one_smul]

theorem inverse_central (v : F.Record L → Label n → ℂ) :
    F.inverse G u (F.central G u v) = v := by
  funext t
  simp only [central,inverse,Equiv.symm_apply_apply,left_scale,left_cancel,smul_smul,square,one_smul]

theorem central_inner (v w : F.Record L → Label n → ℂ) :
    (∑ U, ∑ l, conj (F.central G u v U l) * F.central G u w U l) =
      ∑ T, ∑ l, conj (v T l) * w T l := by
  rw [← Equiv.sum_comp (F.reindex u)]
  refine Finset.sum_congr rfl fun T _ => ?_
  rw [← left_inner (F.activePlan G T).perm (v T) (w T)]
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [central,Equiv.symm_apply_apply,Pi.smul_apply,smul_eq_mul,map_mul,map_pow,map_neg,map_one]
  rw [mul_mul_mul_comm,square,one_mul]

end Colors
end Fourier.Young.Cut.Panel
