import Fourier.StaircaseProfileLocalRows

/-!
# Capacity and semantics of edge-local strip records
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.LocalRows
open DiagramWindow DiagramWindow.Ribbon YoungDiagram Contents Finset Peel

variable {A B : YoungDiagram} {r b : ℕ}

theorem before (cap : B.card ≤ b) (i : Fin (names (B.cells \ A.cells)).card) :
    ((names (B.cells \ A.cells)).orderIsoOfFin rfl i).val < b := by
  apply lt_of_lt_of_le _ cap
  have h : ((names (B.cells \ A.cells)).orderIsoOfFin rfl i).val ∈ active A B := by
    rw [← rows]
    exact ((names _).orderIsoOfFin rfl i).property
  exact mem_range.mp (mem_filter.mp h).1

theorem ordered (cap : B.card ≤ b) :
    StrictMono (index (B.cells \ A.cells) b) := by
  intro i j h
  rw [index,index]
  split_ifs with a c
  · exact ((names _).orderIsoOfFin rfl).strictMono (show (⟨i,a⟩ : Fin _) < ⟨j,c⟩ from h)
  · have := before (A := A) cap ⟨i,a⟩
    omega
  · omega
  · omega

theorem within (cap : B.card ≤ b) (i : Fin r) :
    index (B.cells \ A.cells) b i.val < b+r := by
  rw [index]
  split
  · exact (before cap _).trans_le (Nat.le_add_right _ _)
  · omega

theorem cover (sub : Horizontal A B) (cap : Nat.sqrt (2*B.card) ≤ r)
    {j : ℕ} (h : A.rowLen j < B.rowLen j) (b : ℕ) :
    ∃ i : Fin r, index (B.cells \ A.cells) b i.val = j := by
  let E := B.cells \ A.cells
  have room : (names E).card ≤ r := by
    rw [show names E = active A B from rows]
    exact (horizontal_records sub).trans ((min_le_right _ _).trans cap)
  have hj : j ∈ names E := by
    rw [show names E = active A B from rows]
    exact (active_iff _ _ _).mpr h
  obtain ⟨i,e⟩ := ((names E).orderIsoOfFin rfl).surjective ⟨j,hj⟩
  refine ⟨i.castLE room,?_⟩
  rw [index,dif_pos (show (i.castLE room).val < (names E).card from i.isLt)]
  exact congrArg Subtype.val e

variable (E : Finset Cell) (b : ℕ)
def lo (i : Fin r) := b+index E b i.val-last E (index E b i.val)
def hi (i : Fin r) := b+index E b i.val-first E (index E b i.val)
variable {b} (sub : Horizontal A B) (cap : B.card ≤ b)

def lines (r : ℕ) (sub : Horizontal A B) (cap : B.card ≤ b) : Lines r where
  lo := lo (B.cells \ A.cells) b
  hi := hi (B.cells \ A.cells) b
  le i := by
    rw [lo,hi,(positions sub cap i.val).1,(positions sub cap i.val).2]
    exact Nat.sub_le_sub_left (horizontal_iff.mp sub _).1 _
  gap := by
    intro i j h
    rw [lo,hi,(positions sub cap i.val).1,(positions sub cap j.val).2]
    have ij := ordered (A := A) cap (show i.val < j.val from h)
    have bound := (row_bound B (index (B.cells \ A.cells) b j.val)).trans cap
    have le := (B.rowLen_anti _ _ (Nat.succ_le_of_lt ij)).trans (horizontal_iff.mp sub _).2
    omega

theorem endpoint (i : Fin r) : (lines r sub cap).hi i < b+b+r := by
  have := within (A := A) cap i
  simp only [lines,hi]
  omega

theorem present (t : ℕ) (room : Nat.sqrt (2*B.card) ≤ r) :
    (lines r sub cap).present t ↔
      ∃ x : Cell, x ∈ B.cells \ A.cells ∧ t + x.2 = b+x.1 := by
  constructor
  · rintro ⟨i,f,g⟩
    let j := index (B.cells \ A.cells) b i.val
    change b+j-last _ j < t at f
    change t ≤ b+j-first _ j at g
    have facts : first (B.cells \ A.cells) j = A.rowLen j ∧
        last (B.cells \ A.cells) j = B.rowLen j := positions sub cap i.val
    rw [facts.2] at f
    rw [facts.1] at g
    have h := (row_bound B j).trans cap
    have u := (horizontal_iff.mp sub j).1
    refine ⟨(j,b+j-t),mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr ?_,fun ha =>
      (not_lt.mpr ?_) (mem_iff_lt_rowLen.mp ha)⟩,?_⟩ <;> dsimp only <;> omega
  · rintro ⟨⟨j,k⟩,hx,eq⟩
    have a := mem_iff_lt_rowLen.mp (mem_sdiff.mp hx).1
    have h : A.rowLen j ≤ k := le_of_not_gt fun lt =>
      (mem_sdiff.mp hx).2 (mem_iff_lt_rowLen.mpr lt)
    obtain ⟨i,e⟩ := cover sub room (h.trans_lt a) b
    have f := (row_bound B j).trans cap
    refine ⟨i,?_,?_⟩ <;>
      simp only [lines,lo,hi,e,last_at (h.trans_lt a),first_at (h.trans_lt a)] <;>
      dsimp only at eq <;> omega

end Fourier.Staircase.Profile.LocalRows
