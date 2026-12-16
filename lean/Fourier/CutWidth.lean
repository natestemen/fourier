import Fourier.GridRounds

/-!
# Live diagrams and pending matches at every singleton cut

Bounding from both ends gives the ambient size n even at an arbitrary
reachable cut. This is independent of the number of cells already
crossed or of the order of the remaining cells.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Position
open Young Strip Geometry Edge

variable {n : ℕ} {s : Orientation} (P : Position n)

theorem length : P.path.length = 2*n := by
  obtain ⟨_,_,r⟩ := P.reach
  rw [← r.perm.length_eq]
  simp [initial,rows,cols,two_mul]

theorem row_mem {i : ℕ} (h : i < n) : row i ∈ P.path := by
  obtain ⟨_,_,r⟩ := P.reach
  apply r.perm.mem_iff.mp
  simp [initial,rows,cols,h]

theorem pending_bound {c : Cell} (h : c ∈ P.pending) : c.1 < n ∧ c.2 < n := by
  obtain ⟨ds,e,_⟩ := P.reach
  exact mem_cells.mp (e.mem_iff.mpr (List.mem_append_right _ h))

variable (x : (grid s).Cut P.path P.pending)

theorem increments (i : ℕ) (hi : i < P.path.length) :
    (x.shape (i+1)).card ≤ (x.shape i).card + 1 ∧
    (x.shape i).card ≤ (x.shape (i+1)).card + 1 := by
  have h := x.link i P.path[i] (List.getElem?_eq_getElem hi)
  generalize P.path[i] = e at h
  cases e with
  | row j =>
    obtain ⟨v,h⟩ := h
    have l := size_le v.le
    change (x.shape i).card + _ = (x.shape (i+1)).card + 1 at h
    omega
  | col j =>
    obtain ⟨v,h⟩ := h
    have l := size_le v.le
    change (x.shape (i+1)).card + _ = (x.shape i).card + 1 at h
    omega

theorem size (i : ℕ) : (x.shape i).card ≤ n := by
  have left (j : ℕ) (h : j ≤ P.path.length) : (x.shape j).card ≤ j := by
    induction j with
    | zero => rw [x.start]; exact le_rfl
    | succ j ih => exact (P.increments x j h).1.trans (Nat.succ_le_succ (ih (by omega)))
  have right (j : ℕ) (h : j ≤ P.path.length) : (x.shape (P.path.length-j)).card ≤ j := by
    induction j with
    | zero => rw [Nat.sub_zero,x.finish _ le_rfl]; exact le_rfl
    | succ j ih =>
      have u := (P.increments x (P.path.length-(j+1)) (by omega)).2
      rw [show P.path.length-(j+1)+1 = P.path.length-j by omega] at u
      exact u.trans (Nat.succ_le_succ (ih (by omega)))
  have := P.length
  by_cases hi : P.path.length ≤ i
  · rw [x.finish i hi]; exact Nat.zero_le _
  have hr := right (P.path.length-i) (by omega)
  rw [Nat.sub_sub_self (by omega : i ≤ P.path.length)] at hr
  have hl := left i (by omega)
  omega

theorem inside (i : ℕ) {c : Cell} (h : c ∈ x.shape i) : c.1 < n ∧ c.2 < n := by
  have e := Contents.Shape.cell_bounds (⟨x.shape i,rfl⟩ : Contents.Shape (x.shape i).card)
    (i := c.1) (j := c.2) h
  exact ⟨e.1.trans_le (P.size x i),e.2.trans_le (P.size x i)⟩

end Fourier.RectangleSchedule.UnitGrid.Chunks.Position
