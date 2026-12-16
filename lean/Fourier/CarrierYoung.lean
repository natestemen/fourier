import Fourier.CarrierTransport
import Fourier.BandAction

/-!
# Controlled Young actions and their translated copies

The carrier circuit can act directly on an ambient tableau. Only the
position of the local interval enters its group control.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Contents Young
variable {n m : ℕ} (A : Shape n)

def applyYoung (g : GroupN n) (u : Tableau A → ℂ) (T : Tableau A) : ℂ :=
  ∑ S, ((representation n).rep A g T S : ℂ) * u S

theorem applyYoung_mul (g h : GroupN n) (u : Tableau A → ℂ) :
    applyYoung A g (applyYoung A h u) = applyYoung A (g*h) u := by
  funext T
  simp only [applyYoung,(representation n).mul,Matrix.mul_apply,Complex.ofReal_sum,
    Complex.ofReal_mul,Finset.mul_sum,Finset.sum_mul,mul_assoc]
  rw [Finset.sum_comm]

theorem applyYoung_one (u : Tableau A → ℂ) : applyYoung A 1 u = u := by
  funext T
  rw [applyYoung,(representation n).one,Fintype.sum_eq_single T]
  · simp
  intro S h
  simp [Ne.symm h]

def young : Action n (Tableau A) := fun g =>
  { toFun := applyYoung A g
    invFun := applyYoung A g⁻¹
    left_inv := fun u => by rw [applyYoung_mul,inv_mul_cancel,applyYoung_one]
    right_inv := fun u => by rw [applyYoung_mul,mul_inv_cancel,applyYoung_one]
    map_add' := fun u v => by
      funext T
      simp [applyYoung,mul_add,Finset.sum_add_distrib]
    map_smul' := fun c u => by
      funext T
      simp [applyYoung,Finset.mul_sum,mul_left_comm c] }

def ket {X : Type} (x : X) : X → ℂ := fun y => if y = x then 1 else 0

theorem young_basis (g : GroupN n) (S T : Tableau A) :
    young A g (ket S) T = ((representation n).rep A g T S : ℂ) := by
  change applyYoung A _ _ _ = _
  simp [applyYoung,ket]

theorem native : Intertwines (young A) ket := by
  intro g S
  funext T
  rw [young_basis]
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
  simp [ket]

variable {B : Shape m} {A} (b : Band A B)

theorem restrict_band {X : Type} {D : Action m X} {J : Tableau B → X → ℂ}
    (h : Intertwines D J) :
    Intertwines (fun g => D (b.embed g)) (J ∘ b.fill) := by
  intro g S
  rw [Function.comp_apply,h]
  let U := Finset.univ.image b.fill
  rw [← Finset.sum_subset (Finset.subset_univ U)]
  · unfold U
    rw [Finset.sum_image b.inj_fill.injOn]
    simp only [b.entry,Function.comp_apply]
  · intro T _ hT
    have hout : T ∉ Set.range b.fill := by
      rintro ⟨i,rfl⟩
      exact hT (Finset.mem_image_of_mem _ (Finset.mem_univ _))
    rw [b.outside_zero _ _ _ hout,Complex.ofReal_zero,zero_smul]

theorem translated : Intertwines (fun g => young B (b.embed g)) (ket ∘ b.fill) :=
  restrict_band b (native B)

end Fourier.Carrier.Circuit
