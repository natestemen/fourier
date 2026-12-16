import Fourier.PrimaryEndpoint
import Fourier.PrimaryScales
import Fourier.RibbonCuts

/-!
# Physical corner bounds at a rounded cut

Apply the deletion estimate to the actual rows of any intermediate
subdiagram. Deletions in rows which have vanished completely need
not be counted. The same bound controls all ribbon components and
the compressed phase sweeps, uniformly in the interior shape.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young YoungDiagram Finset DiagramWindow DiagramWindow.Ribbon
open PanelScale
variable {b N : ℕ} {D K B : YoungDiagram}

def occupied (D : YoungDiagram) := D.cells.image Prod.fst
def lengths (D : YoungDiagram) := (occupied D).image D.rowLen

theorem occupied_iff (D : YoungDiagram) (i : ℕ) : i ∈ occupied D ↔ 0 < D.rowLen i := by
  constructor
  · intro h
    obtain ⟨⟨j,k⟩,hm,rfl⟩ := mem_image.mp h
    exact (Nat.zero_le _).trans_lt (mem_iff_lt_rowLen.mp hm)
  · intro h
    exact mem_image.mpr ⟨(i,0),mem_iff_lt_rowLen.mpr h,rfl⟩

theorem sum_rows (D : YoungDiagram) (s : Finset ℕ) :
    ∑ i ∈ s, D.rowLen i = (D.cells.filter (fun a => a.1 ∈ s)).card := by
  simp_rw [rowLen_eq_card]
  exact sum_card_fiberwise_eq_card_filter D.cells s Prod.fst

theorem rows_total (D : YoungDiagram) : ∑ i ∈ occupied D, D.rowLen i = D.card := by
  rw [sum_rows,occupied,filter_true_of_mem fun a h => mem_image_of_mem Prod.fst h]

theorem rows_le (D : YoungDiagram) (s : Finset ℕ) : ∑ i ∈ s, D.rowLen i ≤ D.card := by
  rw [sum_rows]; exact card_le_card (filter_subset _ _)

theorem loss_le (sub : K ≤ B) :
    (∑ i ∈ occupied K, (B.rowLen i - K.rowLen i)) ≤ B.card - K.card := by
  have e := rows_le B (occupied K)
  rw [Finset.sum_tsub_distrib _ (fun i (_ : i ∈ occupied K) => contained.mp sub i),
    rows_total]
  exact Nat.sub_le_sub_right e _

theorem rounded_corners (deep : Deep b N) (area : D.card ≤ N)
    (sub : K ≤ rounded D (steps b N) 0)
    (near : (rounded D (steps b N) 0).card - K.card ≤ b) :
    ((lengths K).card : ℝ) ≤ 3 * Z b N := by
  let l := steps b N
  let A := rounded D l 0
  have eq (i : ℕ) : l * (D.rowLen i / l) = A.rowLen i :=
    (Nat.mul_comm _ _).trans (rounded_initial D l i).symm
  refine corners deep.pos deep.ambient deep.2.2.le (occupied K) (fun i => D.rowLen i / l)
    K.rowLen l (Nat.le_ceil _) ?_ (fun i => (occupied_iff K i).mp) ?_ ?_
  · simp_rw [eq]
    exact (rows_le A _).trans ((RectangleSchedule.Geometry.size_le
      (rounded_le _ _ _)).trans area)
  · intro i _
    rw [eq]; exact contained.mp sub i
  · simp_rw [eq]
    exact (loss_le sub).trans near

theorem drop_count (D : YoungDiagram) (J : Finset ℕ)
    (drop : ∀ i ∈ J, D.rowLen (i+1) < D.rowLen i) :
    J.card ≤ (lengths D).card := by
  apply card_le_card_of_injOn D.rowLen
  · intro i hi
    exact mem_image_of_mem _ ((occupied_iff D i).mpr ((Nat.zero_le _).trans_lt (drop i hi)))
  · intro i hi j hj eq
    rcases lt_trichotomy i j with l|e|g
    · exact ((drop i hi).not_ge (eq.le.trans (D.rowLen_anti _ _ l))).elim
    · exact e
    · exact ((drop j hj).not_ge (eq.ge.trans (D.rowLen_anti _ _ g))).elim

theorem components_le (K B : YoungDiagram) :
    Fintype.card (Component K B) ≤ (lengths B).card := by
  rw [Fintype.card_congr (OrderDual.ofDual : Component K B ≃ ↥(Ribbon.starts K B)),
    Fintype.card_coe]
  apply drop_count
  intro i hi
  exact (not_lt.mp (mt (links_iff K B i).mpr (mem_sdiff.mp hi).2)).trans_lt
    ((active_iff K B i).mp (mem_sdiff.mp hi).1)

theorem levels_le (K B : YoungDiagram) : (Sweep.levels K B).card ≤ (lengths K).card + 1 := by
  have e : Sweep.levels K B ⊆ insert 0 (lengths K) := by
    intro j hj
    obtain ⟨i,_,rfl⟩ := mem_image.mp hj
    rcases Nat.eq_zero_or_pos (K.rowLen i) with z|p
    · rw [z]; exact mem_insert_self _ _
    · exact mem_insert_of_mem (mem_image_of_mem _ ((occupied_iff K i).mpr p))
  exact (card_le_card e).trans (card_insert_le _ _)

theorem sweep_le (thin : Thin K B) :
    (Sweep.shared K B).card ≤ 4 * ((lengths K).card + 1 + (lengths B).card) := by
  rw [Nat.mul_add]
  exact (Sweep.shared_size _ _ thin).trans (Nat.add_le_add
    (Nat.mul_le_mul_left _ (levels_le _ _)) (Nat.mul_le_mul_left _ (components_le _ _)))

end Fourier.Primary
