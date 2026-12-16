import Fourier.GridCoordinates
import Fourier.GridVolume
import Fourier.ExteriorSteps

/-!
# A single public exterior budget for the full grouped grid

Each visit has one chronological index even if its capacity is zero.
The volume and precision bounds require no hypotheses on the number of
encounters, their dimensions, or the free size of any individual window.
-/

noncomputable section
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Layout FiniteExterior ExteriorRates DiagramWindow ExteriorSteps Hybrid
set_option exponentiation.threshold 8192

variable {n p r b : ℕ}

theorem volume_slots (sch : Schedule b) : volume b ≤ b^5 := by
  have hj : 1 ≤ J (t b) := (show 1 ≤ t b from le_trans (by decide) sch.t_min).trans sch.jt
  have hj' := Nat.pow_le_pow_left hj 2
  have hw := sch.wide
  have hh := sch.half
  have h1 : 36 ≤ b := by omega
  have h2 : M ≤ b := (Nat.le_mul_of_pos_left _ (show 0 < w b by omega)).trans sch.chunk
  have h3 : J (t b)^2 ≤ b := by omega
  have h4 := (Nat.pow_le_pow_left sch.jt 2).trans h3
  exact (volume_bound sch).trans ((Nat.mul_le_mul
    (Nat.mul_le_mul (Nat.mul_le_mul_right b (Nat.mul_le_mul h1 h2)) h4) h3).trans_eq
      (by ring))

theorem plan_modes (hb : 0 < b) :
    ((gridPlan n p r b).K : ℝ) ≤ 3 * Real.sqrt b := by
  have one : (1:ℝ) ≤ b := by exact_mod_cast hb
  have root : (1:ℝ) ≤ Real.sqrt b := Real.one_le_sqrt.mpr one
  have sq : ((Nat.sqrt (2*b) : ℕ) : ℝ)^2 ≤ 2 * (b:ℝ) := by
    exact_mod_cast (Nat.le_sqrt'.mp (le_refl (Nat.sqrt (2*b))))
  have le : ((Nat.sqrt (2*b) : ℕ) : ℝ) ≤ 2*Real.sqrt b := by
    nlinarith [Real.sq_sqrt (Nat.cast_nonneg (α := ℝ) b)]
  simp only [gridPlan,Nat.cast_add,Nat.cast_one]
  linarith

def gridFactor : ℝ := 108 * (M:ℝ)

theorem gridFactor_pos : 0 ≤ gridFactor := by unfold gridFactor; positivity

theorem visit_volume (hb : 0 < b) (sch : Schedule b) :
    Volume b b (gridFactor * layoutFactor b) (Finset.univ : Finset (Fin (volume b)))
      (fun _ => gridPlan n p r b) := by
  let C := 36 * M * (t b)^4 * J (t b)^2
  have ht : 1 ≤ t b := le_trans (by decide) sch.t_min
  have hj : 1 ≤ J (t b) := ht.trans sch.jt
  have pos : 1 ≤ C := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (by decide)
    (Nat.pow_pos (by decide))) (Nat.pow_pos ht)) (Nat.pow_pos hj)
  have cards : volume b ≤ C*b := (volume_bound sch).trans (by
    calc
      _ ≤ 36 * M * b * t b ^ 4 * J (t b)^2 := Nat.mul_le_mul_right _
        (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right ht (by decide)))
      _ = C*b := by unfold C; ring)
  rw [show gridFactor * layoutFactor b = (C:ℝ) * 3 by
    unfold gridFactor layoutFactor C
    push_cast
    ring]
  refine grid_cells hb (by exact_mod_cast pos) (by norm_num) ?_ (fun _ _ => plan_modes hb)
  rw [Finset.card_univ, Fintype.card_fin]
  exact_mod_cast cards

theorem visit_bill (prices : Prices) (hb : 0 < b) (sch : Schedule b) (hn : b ≤ 2*n)
    (hr : r ≤ b^10) :
    Local n p (gridFactor * prices.G * 8^7) (gridFactor * prices.M * 8^6)
      ⟨.grid,b⟩ b r (volume b * prices.gates (gridPlan n p r b))
      (Finset.univ.sup (fun _ : Fin (volume b) => prices.live (gridPlan n p r b))) := by
  have h := (visit_volume (n := n) (p := p) (r := r) hb sch).localBill prices .grid hb hn hr
    (fun _ _ => grid_encoding hn) gridFactor_pos le_rfl
  simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] using h

theorem visit_steps {E : Type*} [NormedAddCommGroup E]
    (ops : Fin (volume b) → Invocation E × Bool) (prices : Prices) (price : Step E → ℕ)
    (hb : 0 < b) (sch : Schedule b) (hn : b ≤ 2*n)
    (uses : ∀ i, (ops i).1.plan = gridPlan n p (b^10) b)
    (gate : ∀ i, price (lower (ops i)) ≤ prices.gates (ops i).1.plan) :
    Local n p (gridFactor * prices.G * 8^7) (gridFactor * prices.M * 8^6)
      ⟨.grid,b⟩ b (b^10) (cost price ((List.ofFn ops).map lower))
      (Finset.univ.sup (fun i => prices.live (ops i).1.plan)) ∧
    Within n p ((List.ofFn ops).map lower) (b^10) := by
  refine frame_fields ops .grid prices price hb hn le_rfl
    ((volume_slots sch).trans (Nat.pow_le_pow_right hb (by decide))) ?_ ?_ gate gridFactor_pos ?_
  · intro i
    rw [uses]
    exact Nat.le_add_right _ _
  · intro i
    rw [uses]
    exact grid_encoding hn
  · simp_rw [uses]
    exact visit_volume hb sch

end Fourier.RectangleSchedule.UnitGrid.Chunks
