import Fourier.StaircaseExchangeSync

/-!
# Charging synchronized stages

The padding factor is a universal constant since M is fixed. Every
idle slot pays for a fully controlled ordinary event, even if its
sector is inactive. Only the publicly marked positions may pay for
a full-width scan.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream

variable {n b m d s t h : ℕ} {es : List Event}

def expansion := 1 + 28*M

theorem expansion_pos : 0 < expansion := by unfold expansion;omega

theorem aligned_schedule (ok : Schedule s t es) :
    Schedule (s+(marks es).length*(s+1)) t (align s s es) := by
  refine ⟨?_,?_,?_⟩
  · rw [← List.length_map (f := Event.mark),layout_eq _ _ _ ok.length.le le_rfl,layout_length]
  · rw [align_marks];exact ok.marked
  · rw [align_cuts];exact ok.cuts

theorem aligned_size (ok : Schedule s t es) (pos : 0 < s) :
    s+(marks es).length*(s+1) ≤ s*expansion := by
  apply (Nat.add_le_add_left (Nat.mul_le_mul ok.marked
    (show s+1 ≤ 2*s by omega)) s).trans
  unfold expansion
  exact le_of_eq (by ring)

namespace Stage
variable (S : Stage n)

/-- Pointwise charges, with no count hypothesis. -/
structure Cells (b m d : ℕ) : Prop where
  first : S.first.length ≤ 4*M*b*d
  slot : ∀ e ∈ S.events, (S.localWord e).length ≤ allowance b (Primary.cutWidth b m) e*d
  last : S.last.length ≤ 4*M*b*d

theorem synced {cut : Job → Circuit n} (a : S.Cells b m d)
    (ok : Schedule s t es) (pos : 0 < s) (eq : S.events = align s s es)
    (nested : ∀ k ∈ cuts S.events, (cut k).length ≤ h) :
    (S.program cut).length ≤
      (s*Primary.cutWidth b m + 22*M*b)*(expansion*d) + t*h := by
  have sch := aligned_schedule ok
  rw [← eq] at sch
  apply (S.program_cost ⟨sch,a.first,a.slot,a.last⟩ nested).trans
  apply Nat.add_le_add_right
  rw [← Nat.mul_assoc _ expansion d]
  apply Nat.mul_le_mul_right
  rw [Nat.add_mul _ _ expansion]
  apply Nat.add_le_add
  · exact (Nat.mul_le_mul_right (Primary.cutWidth b m) (aligned_size ok pos)).trans_eq (by ring)
  · exact Nat.le_mul_of_pos_right _ expansion_pos

end Stage
end Fourier.Staircase.Exchange.Budget
