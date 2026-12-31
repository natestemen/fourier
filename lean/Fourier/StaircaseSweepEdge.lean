import Fourier.StaircaseSweepModes
import Fourier.CutEncoding

/-!
# A packed edge has one pair of coordinates per capacity unit

We retain the changed cells in lexicographic order. Positions after
the last change contain the blank pair. Equality of the arrays implies
equality of the next shape, even when the strip is empty.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Store
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks.Binary
open YoungDiagram Finset

variable {r q b m : ℕ} {g : Geometry} {a : Frontier} {cs : List Cell}

def change (x : g.Cut a cs) (i : ℕ) := (x.shape i).cells ∆ (x.shape (i+1)).cells

theorem change_cap (x : g.Cut a cs) (i : Fin a.length) :
    (change x i.val).card ≤ g.capacity (a.get i) := by
  have link := x.link i.val (a.get i) (List.getElem?_eq_getElem i.isLt)
  unfold change
  generalize a.get i = e at *
  cases e with
  | row k =>
    have sub := cells_subset_iff.mpr link.1.le
    rw [symmDiff_comm,symmDiff_of_le sub,card_sdiff_of_subset sub]
    change (x.shape i.val).card - (x.shape (i.val+1)).card ≤ _
    exact Nat.sub_le_iff_le_add'.mpr
      ((Nat.le_add_right _ _).trans_eq link.2)
  | col k =>
    have sub := cells_subset_iff.mpr link.1.le
    rw [symmDiff_of_le sub,card_sdiff_of_subset sub]
    change (x.shape (i.val+1)).card - (x.shape i.val).card ≤ _
    exact Nat.sub_le_iff_le_add'.mpr
      ((Nat.le_add_right _ _).trans_eq link.2)

def sorted (F : Finset Cell) : Fin F.card ≃ F :=
  (F.image toLex).orderIsoOfFin (card_image_of_injective _ toLex.injective) |>.toEquiv.trans
    { toFun := fun x => ⟨ofLex x.val,by
        obtain ⟨a,ha,eq⟩ := mem_image.mp x.property
        rw [← eq]; exact ha⟩
      invFun := fun x => ⟨toLex x.val,mem_image_of_mem _ x.property⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }

def position (F : Finset Cell) (i : ℕ) : Cell :=
  if hi : i < F.card then
    let c := (sorted F ⟨i,hi⟩).val
    (c.1+1,c.2+1)
  else (0,0)

theorem listed (F : Finset Cell) (h : F.card ≤ m) (c : Cell) :
    c ∈ F ↔ ∃ i : Fin m, position F i.val = (c.1+1,c.2+1) := by
  constructor
  · intro hc
    obtain ⟨i,hi⟩ := (sorted F).surjective ⟨c,hc⟩
    exact ⟨i.castLE h,by simp only [position,Fin.val_castLE,dif_pos i.isLt,hi]⟩
  · rintro ⟨i,hi⟩
    rw [position] at hi
    split at hi
    · next e =>
      have v : (sorted F ⟨i.val,e⟩).val = c := by simpa [Prod.ext_iff] using hi
      rw [← v]
      exact (sorted F _).property
    · simp at hi

theorem change_inside (ready : Ready r q a cs) (fit : g.rank q ≤ b) (x : g.Cut a cs)
    (i : ℕ) (c : Cell) (hc : c ∈ change x i) : c.1 < b ∧ c.2 < b := by
  have at_j (j : ℕ) (h : c ∈ x.shape j) : c.1 < b ∧ c.2 < b := by
    have a := Contents.Shape.cell_bounds (⟨x.shape j,rfl⟩ : Contents.Shape (x.shape j).card)
      (i := c.1) (j := c.2) h
    have u := (x.rank_bound ready j).trans fit
    exact ⟨a.1.trans_le u,a.2.trans_le u⟩
  rcases mem_union.mp (symmDiff_subset_union hc) with h|h
  · exact at_j i h
  · exact at_j (i+1) h

theorem change_fit (ready : Ready r q a cs) (fit : g.rank q ≤ b) (x : g.Cut a cs)
    (i j : ℕ) : Fits b (position (change x i) j) := by
  unfold position
  split
  · exact change_inside ready fit x _ _ (sorted _ _).property
  · exact ⟨Nat.zero_le _,Nat.zero_le _⟩

end Fourier.Staircase.Sweep.Store
