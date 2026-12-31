import Fourier.StaircaseExchangeMixed

/-!
# Run lengths and actual column counts in a middle key

A middle key either belongs to the ordinary exchange or has both
capacities at most the primary cut width. Subdivision never increases
the number of nonempty lines at such a key. The vertical count is
bounded using the saved shape, which matters when summing over keys.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j z i : ℕ} {P : Plan N} (A : Shapes P v j)

def Whole (v z i : ℕ) := z = 0 ∨ Reading.H i ≤ z ∧ Reading.V v i ≤ z

theorem split_empty (z : ℕ) : (splitLine z 0).length = 0 := by
  by_cases h : z = 0
  · simp [splitLine,h]
  · rw [splitLine,if_neg h,Primary.pieces_length,Primary.pieceCount]
    exact Nat.div_eq_of_lt (by omega)

theorem split_one {n : ℕ} (ok : z = 0 ∨ n ≤ z) : (splitLine z n).length ≤ 1 := by
  by_cases h : z = 0
  · simp only [splitLine,if_pos h];split <;> simp
  · rw [splitLine,if_neg h,Primary.pieces_length,Primary.pieceCount]
    have bound := ok.resolve_left h
    have pos : 0 < z := by omega
    exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul pos).mpr (by omega))

theorem real_bound (x : Slot) (d : Bool) (l : ℕ) :
    realLine A x d l ≤ cap v x (!d) := by
  rw [realLine]
  split
  next h =>
    let B := A x.side ⟨x.chunk,h⟩
    have fit : size (sideSize P x.side) v x.chunk ≤ v := Nat.min_le_left _ _
    cases d
    · change (Reading.block B x.band).rowLen l ≤ Reading.V v x.band
      by_contra! hh
      have m := YoungDiagram.mem_iff_lt_rowLen.mpr hh
      exact (lt_irrefl _ (Reading.inside_block B fit m).2)
    · change (Reading.block B x.band).colLen l ≤ Reading.H x.band
      by_contra! hh
      have m := YoungDiagram.mem_iff_lt_colLen.mpr hh
      exact (lt_irrefl _ (Reading.inside_block B fit m).1)
  · exact Nat.zero_le _

theorem limited {x : Slot} (h : Whole v z x.band) (d : Bool) {k : ℕ}
    (off : ∀ l, l < cap v x d → k ≤ l → realLine A x d l = 0) :
    (band A z d x).length ≤ k := by
  have aux (t : ℕ) (ht : t ≤ cap v x d) :
      ((List.range t).flatMap fun l => splitLine z (realLine A x d l)).length ≤ min k t := by
    induction t with
    | zero => simp
    | succ t ih =>
      rw [List.range_succ,List.flatMap_append,List.flatMap_singleton,List.length_append]
      have prev := ih (Nat.le_of_succ_le ht)
      by_cases hi : k ≤ t
      · rw [off _ ht hi,split_empty];omega
      · have room : z = 0 ∨ realLine A x d t ≤ z := by
          rcases h with h|⟨a,b⟩
          · exact .inl h
          right
          apply (real_bound A x d t).trans
          cases d
          · exact b
          · exact a
        have one := split_one room
        omega
  exact (aux _ le_rfl).trans (min_le_left _ _)

def cols (d : Bool) (a i : ℕ) :=
  if h : a < j then Bands.cols (A d ⟨a,h⟩) i else 0

theorem cols_le (d : Bool) (a i : ℕ) : cols A d a i ≤ Reading.V v i := by
  unfold cols
  split
  next h =>
    by_contra! bad
    have m := YoungDiagram.mem_iff_lt_rowLen.mpr bad
    exact lt_irrefl _ (Reading.inside_block (A d ⟨a,h⟩) (w := v) (min_le_left _ _) m).2
  · exact Nat.zero_le _

theorem horizontal_limit (d : Bool) (a : ℕ) (h : Whole v z i) :
    (band A z false ⟨d,a,i⟩).length ≤ Reading.H i :=
  limited A (x := ⟨d,a,i⟩) h false fun _ below above => (below.not_ge above).elim

theorem vertical_limit (d : Bool) (a : ℕ) (h : Whole v z i) :
    (band A z true ⟨d,a,i⟩).length ≤ cols A d a i := by
  apply limited A (x := ⟨d,a,i⟩) h true
  intro l _ le
  by_cases ha : a < j
  · rw [cols,dif_pos ha] at le
    simp only [realLine,dif_pos ha]
    exact Nat.eq_zero_of_not_pos (mt (Bands.col_nonempty (A d ⟨a,ha⟩)).mpr le.not_gt)
  · simp [realLine,ha]

theorem amount_middle (d e : Bool) (a : ℕ) (as : List ℕ) (i z : ℕ) :
    amount A z (groups d (a::as)) e (middle i) =
      (band A z e ⟨d,a,i⟩).length + amount A z (groups d as) e (middle i) := by
  simp [amount,groups,runs,word,rows,row,middle]

theorem height_limit (d : Bool) (as : List ℕ) (h : Whole v z i) :
    amount A z (groups d as) false (middle i) ≤ as.length * Reading.H i := by
  induction as with
  | nil => exact (Nat.zero_mul _).symm.le
  | cons a as ih =>
    rw [amount_middle,List.length_cons,Nat.succ_mul,Nat.add_comm (as.length * _)]
    exact Nat.add_le_add (horizontal_limit A d a h) ih

theorem width_limit (d : Bool) (as : List ℕ) (h : Whole v z i) :
    amount A z (groups d as) true (middle i) ≤ as.length * Reading.V v i := by
  induction as with
  | nil => exact (Nat.zero_mul _).symm.le
  | cons a as ih =>
    rw [amount_middle,List.length_cons,Nat.succ_mul,Nat.add_comm (as.length * _)]
    exact Nat.add_le_add ((vertical_limit A d a h).trans (cols_le A d a i)) ih

end Fourier.Staircase.Exchange.Mixed
