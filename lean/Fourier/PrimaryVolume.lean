import Fourier.PrimaryCaps
import Fourier.PrimaryActive
import Fourier.ExteriorRates

/-!
# Padded exterior counts for a primary meeting

Index the mixed rectangle by all pairs of public capacities.
On the equal-sign branch count both virtual sweeps and reserve
the full public upper bound for the secondary program.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout Contents PanelScale Finset ExteriorRates
variable {b N n : ℕ}

def factor (b : ℕ) : ℝ := ((t b * J (t b) : ℕ) : ℝ)
def activeSlots (b : ℕ) := 2 * (J (t b))^2 * (t b)^2 * u b
def virtualSlots (m : Task b) (N : ℕ) :=
  2 * ((leftCaps m (cutWidth b N)).length + (rightCaps m (cutWidth b N)).length) * steps b N

theorem activeSlots_le (sch : Schedule b) : (activeSlots b : ℝ) ≤ 2 * factor b ^ 2 * b := by
  have h : activeSlots b ≤ 2 * (t b * J (t b))^2 * b := by
    rw [activeSlots,show 2*(J (t b))^2*(t b)^2 = 2*(t b*J (t b))^2 by ring]
    exact Nat.mul_le_mul_left _ (sch.small.trans (Nat.div_le_self _ _))
  unfold factor
  exact_mod_cast h

theorem active_program {P : Young.Cut.Panel.Plan n} (sch : Schedule b)
    (x : P.x ≤ w b) (y : P.y ≤ w b)
    (A : Secondary.Shapes P (u b) (J (t b))) :
    (Secondary.mixedProgram A (t b)).primitives ≤ activeSlots b :=
  (Secondary.mixed_actual sch x y A).2

theorem factor_one (sch : Schedule b) : 1 ≤ factor b := by
  have t1 : 1 ≤ t b := Nat.le_trans (by decide) sch.t_min
  have j1 : 1 ≤ J (t b) := t1.trans sch.jt
  exact Nat.one_le_cast.mpr (Nat.mul_pos t1 j1)

theorem count_factor (sch : Schedule b) :
    Reading.count b * (t b+1) ≤ 6 * (t b * J (t b)) := by
  have t1 : 1 ≤ t b := Nat.le_trans (by decide) sch.t_min
  have j1 : 1 ≤ J (t b) := t1.trans sch.jt
  unfold Reading.count
  calc
    _ ≤ (3*J (t b)) * (2*t b) := Nat.mul_le_mul (by omega) (by omega)
    _ = _ := by ring

theorem virtualSlots_le (deep : Deep b N) (m : Task b)
    (same : m.same (cutWidth b N) = true) :
    (virtualSlots m N : ℝ) * Z b N ≤ 24 * factor b * b * steps b N := by
  have sch := deep.schedule
  obtain ⟨p,q⟩ := same_caps m sch deep.cut_pos same
  have aux : Reading.count b * ((t b+1)*w b) ≤ 6 * (t b * J (t b)) * b := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul (count_factor sch) (Nat.div_le_self _ _)
  have bound : virtualSlots m N * cutWidth b N ≤ 24 * (t b * J (t b)) * b * steps b N := by
    rw [virtualSlots,mul_right_comm _ (steps b N),Nat.mul_assoc 2,Nat.add_mul]
    apply Nat.mul_le_mul_right
    exact (Nat.mul_le_mul_left 2 (Nat.add_le_add (p.trans aux) (q.trans aux))).trans_eq (by ring)
  apply le_trans (mul_le_mul_of_nonneg_left (Nat.le_ceil (Z b N)) (Nat.cast_nonneg _))
  unfold factor
  change (_ : ℝ) * (cutWidth b N : ℝ) ≤ _
  exact_mod_cast bound

theorem public_mass (sch : Schedule b) (deep : Deep b N) (l : Fin (t b)) (d : Strip.Orientation) :
    ((caps b (cutWidth b N) l d).sum : ℝ) ≤ (12 * factor b) * b := by
  have h : (caps b (cutWidth b N) l d).sum ≤ 12 * (t b * J (t b)) * b := by
    apply (caps_mass sch deep.cut_pos l d).trans
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul ((Nat.mul_le_mul_left _ (Nat.le_succ _)).trans
      ((count_factor sch).trans (Nat.mul_le_mul_right _ (by decide)))) (Nat.div_le_self _ _)
  unfold factor
  exact_mod_cast h

theorem public_count (deep : Deep b N) {m : ℕ}
    (e : m ≤ Reading.count b * (t b+1)*cutWidth b N) :
    (m : ℝ) ≤ (12 * factor b) * Z b N := by
  have j := e.trans (Nat.mul_le_mul_right _ (count_factor deep.schedule))
  have q : (m : ℝ) ≤ 6 * factor b * cutWidth b N := by unfold factor; exact_mod_cast j
  apply q.trans
  have h : 0 ≤ factor b := Nat.cast_nonneg _
  exact (mul_le_mul_of_nonneg_left deep.cut_price (mul_nonneg (by norm_num : (0:ℝ) ≤ 6) h)).trans_eq
    (by ring)

theorem list_mass (xs : List ℕ) : (∑ i : Fin xs.length, (xs.get i : ℝ)) = xs.sum := by
  rw [← Nat.cast_sum,← List.sum_ofFn,List.ofFn_get]

end Fourier.Primary
