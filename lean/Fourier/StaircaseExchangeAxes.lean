import Fourier.StaircaseSweepCode
import Fourier.StaircaseExchangeScales

/-!
# Binary labels for a virtual frontier vertex

An area-m diagram is determined by the first ceiling(sqrt m) row
lengths and column lengths. Both arrays have the same public length
and together give a fixed address for each vertex.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks CliffordT Budget

variable {m i j : ℕ} {A B : YoungDiagram}

theorem area_le (m : ℕ) : m ≤ ambient m * ambient m := by
  have upper := Nat.le_ceil (Real.sqrt (m:ℝ))
  have e := pow_le_pow_left₀ (Real.sqrt_nonneg _) upper 2
  rw [Real.sq_sqrt (by positivity),sq] at e
  exact_mod_cast e

theorem one_small (fit : A.card ≤ m) (h : (i,j) ∈ A) :
    i < ambient m ∨ j < ambient m := by
  by_contra! far
  let t := ambient m
  have cover : Finset.range (t+1) ×ˢ Finset.range (t+1) ⊆ A.cells := by
    intro z hz
    obtain ⟨u,v⟩ := Finset.mem_product.mp hz
    exact A.up_left_mem (Nat.le_trans (Nat.le_of_lt_succ (Finset.mem_range.mp u)) far.1)
      (Nat.le_trans (Nat.le_of_lt_succ (Finset.mem_range.mp v)) far.2) h
  have e := (Finset.card_le_card cover).trans fit
  rw [Finset.card_product,Finset.card_range,Nat.succ_mul,Nat.mul_succ] at e
  have f : m ≤ t*t := area_le m
  omega

abbrev vertexSize (m : ℕ) := Binary.width m (ambient m)

def axes (m : ℕ) (A : YoungDiagram) (i : Fin (ambient m)) : Cell :=
  (A.rowLen i.val,A.colLen i.val)

def shape (m : ℕ) (A : YoungDiagram) : Bits (vertexSize m) :=
  Binary.array m (ambient m) (axes m A)

theorem axes_fit (fit : A.card ≤ m) (i) : Binary.Fits m (axes m A i) := by
  change A.rowLen i.val ≤ m ∧ A.colLen i.val ≤ m
  rw [YoungDiagram.rowLen_eq_card,YoungDiagram.colLen_eq_card]
  exact ⟨(Finset.card_le_card (Finset.filter_subset _ _)).trans fit,
    (Finset.card_le_card (Finset.filter_subset _ _)).trans fit⟩

theorem subshape (fit : A.card ≤ m) (e : axes m A = axes m B) : A ≤ B := by
  apply YoungDiagram.cells_subset_iff.mp
  rintro ⟨i,j⟩ h
  change (i,j) ∈ A at h
  change (i,j) ∈ B
  rcases one_small fit h with hi|hj
  · have f : A.rowLen i = B.rowLen i := congrArg Prod.fst (congrFun e ⟨i,hi⟩)
    rwa [YoungDiagram.mem_iff_lt_rowLen,← f,← YoungDiagram.mem_iff_lt_rowLen]
  · have f : A.colLen j = B.colLen j := congrArg Prod.snd (congrFun e ⟨j,hj⟩)
    rwa [YoungDiagram.mem_iff_lt_colLen,← f,← YoungDiagram.mem_iff_lt_colLen]

theorem shape_inj (a : A.card ≤ m) (b : B.card ≤ m) (e : shape m A = shape m B) :
    A = B := by
  have f := Binary.array_inj le_rfl (axes_fit a) (axes_fit b) e
  exact le_antisymm (subshape a f) (subshape b f.symm)

end Fourier.Staircase.Exchange.OpenRun
