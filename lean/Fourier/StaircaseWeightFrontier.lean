import Fourier.StaircaseWeightPhysical
import Fourier.SingletonColumnLocal

/-!
# Consecutive bands on the actual staircase frontier

Equality of the pending sets is enough to rule out a column interposed
between two rows of one band. This gives the exterior shuffles needed
by the local row kernel. Reflection supplies the column case.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Edge

variable {n k r u v l t : ℕ} {a : Frontier} {cs : List RectangleSchedule.Cell}

private theorem col_mem (w : Weave 0 r u v a) (i : ℕ) : col i ∈ a ↔ u ≤ i ∧ i < v := by
  induction w with
  | nil => simp
  | byRow _ _ ih => simpa using ih
  | byCol _ _ ih => simp only [List.mem_cons,Edge.col.injEq,ih]; omega

private theorem exposed (w : Weave 0 r u v a) (fit : l ≤ r)
    (full : ∀ i, l ≤ i → i < r → ∀ j, u ≤ j → j < v → Live (i,j) a) :
    ∃ q, Weave 0 l u v q ∧ a = rowList l r ++ q := by
  induction w with
  | nil =>
    have : l = 0 := by omega
    subst l
    exact ⟨[],.nil _ _,by simp [rowList]⟩
  | @byRow r u v a le w ih =>
    by_cases h : l ≤ r
    · obtain ⟨q,outer,eq⟩ := ih h (by
        intro i li ir j uj jv
        simpa [Live,show r ≠ i by omega] using full i li (by omega) j uj jv)
      exact ⟨q,outer,by rw [rowList_step h,List.cons_append,← eq]⟩
    obtain rfl : l = r+1 := by omega
    exact ⟨_,.byRow le w,by simp [rowList]⟩
  | @byCol r u v a lt w ih =>
    by_cases h : l < r
    · have impossible : Live (l,u) a := by simpa [Live] using full l le_rfl h u le_rfl lt
      have := (col_mem w u).mp impossible.endpoints.2
      omega
    obtain rfl : l = r := by omega
    exact ⟨_,.byCol lt w,by simp [rowList]⟩

def EqualReach (l t : ℕ) (a : Frontier) : Prop :=
  ∀ i, l ≤ i → i < t → ∀ h, l ≤ h → h < t → ∀ j, Live (i,j) a ↔ Live (h,j) a

theorem decompose (w : Weave 0 r u v a) (order : l ≤ t) (fit : t ≤ r)
    (same : EqualReach l t a) :
    ∃ j p q, Weave t r u j p ∧ Weave 0 l j v q ∧ a = p ++ rowList l t ++ q := by
  induction w with
  | nil =>
    have ht : t = 0 := by omega
    have hl : l = 0 := by omega
    subst t l
    exact ⟨_,[],[],.nil _ _,.nil _ _,by simp [rowList]⟩
  | @byCol r u v a lt w ih =>
    obtain ⟨j,p,q,low,high,eq⟩ := ih fit (by
      intro i li it h lh ht j
      simpa [Live] using same i li it h lh ht j)
    exact ⟨j,_,q,.byCol (lt_of_lt_of_le (Nat.lt_succ_self u) low.bounds.2) low,high,
      by simp only [List.cons_append,← eq]⟩
  | @byRow r u v a le w ih =>
    by_cases ht : t ≤ r
    · obtain ⟨j,p,q,low,high,eq⟩ := ih ht (by
        intro i li it h lh ht' j
        simpa [Live,show r ≠ i by omega,show r ≠ h by omega] using same i li it h lh ht' j)
      exact ⟨j,_,q,.byRow ht low,high,by simp only [List.cons_append,← eq]⟩
    obtain rfl : t = r+1 := by omega
    by_cases hl : l ≤ r
    · obtain ⟨q,high,eq⟩ := exposed w hl (by
        intro i li ir j uj jv
        have present := (same i li (by omega) r hl (by omega) j).mpr
          (Or.inl ⟨rfl,(col_mem w j).mpr ⟨uj,jv⟩⟩)
        simpa [Live,show r ≠ i by omega] using present)
      exact ⟨u,[],q,.nil _ _,high,by rw [List.nil_append,rowList_step hl,List.cons_append,← eq]⟩
    obtain rfl : l = r+1 := by omega
    exact ⟨u,[],_,.nil _ _,.byRow le w,by simp [rowList]⟩

theorem exterior (av : Reachable n a cs) (T : Slots n k)
    (same : EqualReach T.offset (T.offset+k) a) :
    ∃ j p q, Weave (T.offset+k) n 0 j p ∧ Weave 0 T.offset j n q ∧
      a = p ++ rowList T.offset (T.offset+k) ++ q := by
  have w : Weave 0 n 0 n a := by
    apply Weave.of_names (Nat.zero_le _) (Nat.zero_le _)
    · simpa [List.range_eq_range'] using av.shuffle.1
    · simpa [List.range_eq_range'] using av.shuffle.2.1
  exact decompose w (Nat.le_add_right _ _) T.fit same

open Young Strip

theorem common_rows (av : Reachable n a cs) (T : Slots n k)
    (same : EqualReach T.offset (T.offset+k) a) :
    ∃ j, ∃ hj : j ≤ n, ∀ (s : Orientation) (g : GroupN k),
      T.LocalAt .rows s g (T.rowBand s hj g).kernel a := by
  obtain ⟨j,p,q,lo,hi,eq⟩ := exterior av T same
  refine ⟨j,hi.bounds.2,fun s g => ?_⟩
  rw [eq]
  exact T.common_row s g hi.bounds.2 lo hi

theorem common_cols (av : Reachable n a cs) (T : Slots n k)
    (same : EqualReach T.offset (T.offset+k) (UnitGrid.turn a)) :
    ∃ j, ∃ hj : j ≤ n, ∀ (s : Orientation) (g : GroupN k),
      T.ColumnLocal s g (T.rowBand s hj g).kernel a := by
  obtain ⟨j,p,q,lo,hi,eq⟩ := exterior av.turn T same
  have eq' := congrArg UnitGrid.turn eq
  simp only [turn_turn,turn_append,turn_rowList,← List.append_assoc] at eq'
  refine ⟨j,hi.bounds.2,fun s g => ?_⟩
  rw [eq']
  exact T.common_column s g hi.bounds.2 hi.mirror lo.mirror

end Fourier.Staircase.Cut
