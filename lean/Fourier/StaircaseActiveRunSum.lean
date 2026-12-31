import Fourier.StaircaseActivePrice

/-!
# Querying columns of an ordered histogram

At each distinct positive height k, compare two successive row
lengths. Exactly one summand straddles a positive column height.
This reduces batched column recovery to two strict suffix sums.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Cauchy.Cuts Cauchy.Cuts.Runs Finset FiniteExterior

variable {D : YoungDiagram} {a : Plan} {A : ListAt a}

theorem height_sum (h : Move.Normal D A) :
    (∑ i, (A i).height) ≤ D.card := by
  rw [area (h.describes (a := a) rfl)]
  apply sum_le_sum
  intro i _
  by_cases pos : 0 < (A i).height
  · apply Nat.le_mul_of_pos_right
    rw [h.widths]
    exact (h.sound _ pos).2
  · simp [Nat.eq_zero_of_not_pos pos]

def tall (D : YoungDiagram) (A : ListAt a) (pre : Bool) (i : Fin (a.K-1)) :=
  D.rowLen ((A i).height-pre.toNat)

def contribution (D : YoungDiagram) (A : ListAt a) (pre : Bool) (j : ℕ) :=
  aggregate true (tall D A pre) (fun i => (A i).height) j

theorem contribution_le (h : Move.Normal D A) (pre : Bool) (j : ℕ) :
    contribution D A pre j ≤ D.card := by
  unfold contribution aggregate
  apply le_trans _ (height_sum h)
  apply sum_le_sum
  intro i _
  simp only [↓reduceIte]
  split <;> omega

theorem represented (h : Move.Normal D A) (j : ℕ) :
    (∑ i, if (A i).height = D.colLen j then (A i).height else 0) = D.colLen j := by
  by_cases pos : 0 < D.colLen j
  · have lo := (cell_iff D (D.colLen j-1) j).mpr (by omega)
    have hi := mt (cell_iff D (D.colLen j) j).mp (lt_irrefl _)
    obtain ⟨i,eq⟩ := h.find _ ⟨pos,Nat.sub_pos_of_lt (by omega)⟩
    rw [sum_eq_single i,if_pos eq,eq]
    · intro k _ ne
      exact if_neg (fun e : (A k).height = D.colLen j => ne (h.once k i (e.symm ▸ pos) (e.trans eq.symm)))
    · simp
  · rw [Nat.eq_zero_of_not_pos pos]
    apply sum_eq_zero
    intro i _
    split <;> first | assumption | rfl

theorem from_sums (h : Move.Normal D A) (j : ℕ) :
    contribution D A true j - contribution D A false j = D.colLen j := by
  have plus : contribution D A true j = contribution D A false j + D.colLen j := by
    rw [← represented h j]
    unfold contribution aggregate
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    simp only [tall,Bool.toNat_true,Bool.toNat_false,Nat.sub_zero,↓reduceIte,cell_iff]
    split_ifs <;> omega
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
