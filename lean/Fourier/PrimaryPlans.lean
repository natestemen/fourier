import Fourier.PrimaryBills
import Fourier.GridRates

/-!
# Explicit exterior plans for the three public job types

Mixed ribbons pay the two public incident remainders, open cells
pay the square-root bound after forced-wire deletion, and secondary
ribbons use the corner bound of the rounded endpoint.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout PanelScale DiagramWindow DiagramWindow.Ribbon FiniteExterior ExteriorRates
variable {b N n p r : ℕ} {m : Task b}

def ribbonPlan (n p r h : ℕ) : Plan :=
  ⟨1+h,2 + sizeBits n,slotBits n p r + sizeBits n,by omega⟩

def assign (m : Task b) (N n p r : ℕ) : Jobs m N → Plan
  | .inl (i,j) => ribbonPlan n p r ((leftCaps m (cutWidth b N)).get i +
      (rightCaps m (cutWidth b N)).get j)
  | .inr (.inl _) => gridPlan n p r N
  | .inr (.inr _) => ribbonPlan n p r (3 * cutWidth b N)

theorem assigned_prices (deep : Deep b N) (m : Task b) :
    PricesFit m N 7 (assign m N n p r) := by
  rw [PricesFit]
  split
  · constructor
    · intro i
      exact (RectangleSchedule.UnitGrid.Chunks.plan_modes deep.ambient).trans
        (mul_le_mul_of_nonneg_right (by norm_num) (Real.sqrt_nonneg _))
    · intro i
      simp only [assign,ribbonPlan,Nat.cast_add,Nat.cast_one,Nat.cast_mul,Nat.cast_ofNat]
      linarith [deep.one_z,deep.cut_price]
  · intro i j
    simp only [assign,ribbonPlan,Nat.cast_add,Nat.cast_one]
    linarith [Nat.cast_nonneg (α := ℝ) ((leftCaps m (cutWidth b N)).get i),
      Nat.cast_nonneg (α := ℝ) ((rightCaps m (cutWidth b N)).get j)]

theorem assigned_precision (i : Jobs m N) : slotBits n p r ≤ (assign m N n p r i).r := by
  rcases i with ⟨i,j⟩|i|i <;> exact Nat.le_add_right _ _

theorem cap_entry (b z i : ℕ) (d : Strip.Orientation) (j : Fin (caps b z i d).length) :
    (caps b z i d).get j ≤ z := by
  obtain ⟨_,_,h⟩ := List.mem_flatMap.mp ((caps b z i d).get_mem j)
  obtain ⟨_,_,h⟩ := List.mem_flatMap.mp h
  exact pieces_small h

theorem assigned_encoding (deep : Deep b N) (area : N ≤ 2*n) (i : Jobs m N) :
    Encoding n p r (assign m N n p r i) := by
  have upper : cutWidth b N ≤ 2*n := deep.cut_le.trans (deep.2.1.trans area)
  have ok (h : ℕ) (bound : h ≤ 6*n) : Encoding n p r (ribbonPlan n p r h) := by
    refine ⟨?_,?_,le_rfl⟩ <;> simp only [ribbonPlan,sizeBits] <;> omega
  rcases i with ⟨i,j⟩|i|i
  · exact ok _ ((Nat.add_le_add (cap_entry _ _ _ _ i) (cap_entry _ _ _ _ j)).trans (by omega))
  · exact grid_encoding area
  · exact ok _ (by omega)

theorem assigned_volume (deep : Deep b N) (m : Task b) :
    Volume b N (432 * 7 * factor b ^ 2) (jobs m N) (assign m N n p r) :=
  meeting_bill deep (by norm_num) m _ (assigned_prices deep m)

theorem assigned_open {R S : YoungDiagram} (c : Compatible R S) (area : S.card ≤ N)
    (i : Fin (virtualSlots m N)) :
    Fintype.card (window c).X ≤ (assign m N n p r (.inr (.inl i))).K :=
  (free_modes c).trans (Nat.succ_le_succ (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ area)))

theorem assigned_active {A K D : YoungDiagram} {a : ℕ} (h : Sparse N b a A)
    (thin : Thin K D) (sub : D ≤ A) (late : a ≤ K.card) (i : Fin (activeSlots b)) :
    Fintype.card (Component K D) ≤ (assign m N n p r (.inr (.inr i))).K := by
  have t := (h.ribbon thin sub late).1.trans
    (mul_le_mul_of_nonneg_left (Nat.le_ceil (Z b N)) (by norm_num : (0:ℝ) ≤ 3))
  have e : Fintype.card (Component K D) ≤ 3 * cutWidth b N := by
    unfold cutWidth
    exact_mod_cast t
  exact e.trans (Nat.le_add_left _ _)

theorem assigned_mixed {K D : YoungDiagram} (sub : K ≤ D) (i : MixedJobs m N)
    (size : D.card - K.card ≤
      (leftCaps m (cutWidth b N)).get i.1 + (rightCaps m (cutWidth b N)).get i.2) :
    Fintype.card (Component K D) ≤ (assign m N n p r (.inl i)).K :=
  ((component_bound sub).trans (min_le_left _ _)).trans (size.trans (Nat.le_add_left _ _))

end Fourier.Primary
