import Fourier.SecondaryStore

/-!
# The saved row-reading seed and physical subintervals

The generic bank at parameter zero uses the horizontal reading
seed on every shape. Its complete dyadic bands occupy exactly
the intervals computed by the public secondary schedule.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Chunks
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit

theorem place_covers {n : ℕ} (A : Shape n) (i : Fin n) :
    ∃ l, i ∈ Set.range (Reading.place A l) := by
  have enough (t : ℕ) (hi : i.val < Reading.offset .horizontal A.val (Reading.first t)) :
      ∃ l, i ∈ Set.range (Reading.place A l) := by
    induction t with
    | zero => simp [Reading.first,Reading.offset] at hi
    | succ t ih =>
      rw [← Reading.block_size] at hi
      by_cases h : i.val < Reading.offset .horizontal A.val (Reading.first t)
      · exact ih h
      · unfold Reading.block at hi
        refine ⟨t,⟨i.val - Reading.offset .horizontal A.val (Reading.first t),by omega⟩,?_⟩
        exact Fin.ext (Nat.add_sub_of_le (not_lt.mp h))
  exact enough n (by rw [Reading.band_end A le_rfl Nat.lt_two_pow_self];exact i.isLt)

theorem row_index {n : ℕ} (A : Shape n) : Reading.index A 0 = Reading.seed .horizontal A := by
  have d (l : ℕ) : Reading.direction (Layout.w 0) l = .horizontal := by
    have h : 0 < Reading.H l := by unfold Reading.H Reading.width;positivity
    have e : Layout.w 0 = 0 := rfl
    simp [e,Reading.direction,Reading.V,h.ne']
  apply Tableau.ext
  intro i
  obtain ⟨l,k,rfl⟩ := place_covers A i
  have eq := (Reading.chunks A (Reading.direction (Layout.w 0)) (Layout.t 0)).property l k
  rw [d,ite_self] at eq
  exact eq.trans (Reading.reference .horizontal (Reading.first l) (Reading.width l) A k).symm

variable {N j v s : ℕ} {P : Plan N} (A : Shapes P v j)

def tag (i : Key j) (l : ℕ) : Slot := ⟨i.1,i.2.val,l⟩

theorem row_loc (w : Slot → ℕ) (a : ℕ) (i : Key j) {l : ℕ} (lt : l < s) :
    Loc w (tag i l) 0 a (row i.1 i.2 (List.range s))
      (a + width w (row i.1 i.2 (List.range l))) := by
  induction s with
  | zero => omega
  | succ s ih =>
    rw [List.range_succ,show row i.1 i.2.val (List.range s ++ [s]) =
      row i.1 i.2.val (List.range s) ++ [tag i s] by simp [row,tag],loc_append]
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ lt) with he|rfl
    · exact Or.inl (ih he)
    · right;rw [Loc];exact Or.inl ⟨rfl,rfl⟩

theorem side_loc (stop : v < 2^s) (a : ℕ) (i : Key j) {l : ℕ} (lt : l < s)
    (m : ℕ) (hm : i.2.val < m) :
    Loc (volume A) (tag i l) 0 a (slots i.1 s m)
      (a + min (sideSize P i.1) (i.2.val*v) +
        Reading.offset .horizontal (A i.1 i.2).val (Reading.first l)) := by
  induction m with
  | zero => omega
  | succ m ih =>
    have eq : slots i.1 s (m+1) = slots i.1 s m ++ row i.1 m (List.range s) := by
      simp [slots,rows,List.range_succ]
    rw [eq,loc_append]
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ hm) with he|rfl
    · exact Or.inl (ih he)
    · right
      rw [side_width A stop _ i.2.isLt.le,← band_offset A i.1 i.2.isLt l]
      exact row_loc _ _ _ lt

theorem tag_loc (stop : v < 2^s) (cov : Covers P s j (volume A)) (i : Key j)
    {l : ℕ} (lt : l < s) :
    Loc (volume A) (tag i l) 0 P.a (initial false s j)
      (offset P v false i + Reading.offset .horizontal (A i.1 i.2).val (Reading.first l)) := by
  rw [initial,loc_append,offset,cov.first]
  have h := side_loc A stop (base P false i.1) i lt j i.2.isLt
  obtain ⟨d,c⟩ := i
  cases d
  · exact Or.inl h
  · right
    rw [show P.a + P.x = P.b from Nat.add_sub_of_le P.ab]
    exact h

theorem tag_start (stop : v < 2^s) (cov : Covers P s j (volume A)) (i : Key j)
    {l : ℕ} (lt : l < s) :
    start (volume A) (tag i l) P.a (initial false s j) =
      offset P v false i + Reading.offset .horizontal (A i.1 i.2).val (Reading.first l) := by
  have loc := tag_loc A stop cov i lt
  exact (start_loc loc.mem _ _ 0).unique loc (Secondary.unique _ _ _)

end Fourier.Secondary.Chunks
