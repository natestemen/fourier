import Fourier.SingletonReachable

/-!
# The staircase is a legal cut of the ordinary grid

After grouping image labels by decreasing band and domain labels by
increasing band, stably separating the two triangular regions preserves
the column order within each. All inversions in that separation act on
disjoint pairs of frontier edges.
-/

namespace Fourier.Staircase.Cut
open RectangleSchedule RectangleSchedule.UnitGrid

variable {n : ℕ} {a b d : Frontier} {c t : Cell} {xs ys : List Cell}

/-- The two adjacent crossings may be reversed without changing the frontier. -/
private theorem exchange (u : Adjacent n c a b) (v : Adjacent n t b d)
    (far : vertex n c + 1 < vertex n t) : ∃ f, Adjacent n t a f ∧ Adjacent n c f d := by
  have pos := v.positions.1
  obtain ⟨f,h⟩ := Arbitrary.adjacent_of_pair (c := t) (a := a) pos
    (by rw [u.spectator (by omega) (by omega)]; exact v.positions.2.2.1)
    (by rw [u.spectator (by omega) (by omega)]; exact v.positions.2.2.2.1)
  have ne : c ≠ t := by rintro rfl; omega
  obtain ⟨_,h₁,h₂⟩ := Arbitrary.square u h ne
  exact ⟨f,h,h₁.deterministic v ▸ h₂⟩

private theorem delay_one (u : Adjacent n c a b) (p : Route n b (xs ++ ys) d)
    (far : ∀ t ∈ xs, vertex n c + 1 < vertex n t) :
    Route n a (xs ++ c::ys) d := by
  induction xs generalizing a b with
  | nil => exact .cons u p
  | cons t xs ih =>
    cases p with
    | cons v p =>
      obtain ⟨f,h₁,h₂⟩ := exchange u v (far _ List.mem_cons_self)
      exact .cons h₁ (ih h₂ p (fun _ ht => far _ (List.mem_cons_of_mem _ ht)))

private theorem partition (p : Cell → Bool) (path : Route n a xs d)
    (far : xs.Pairwise fun c t => p c = false → p t = true → vertex n c + 1 < vertex n t) :
    Route n a (xs.filter p ++ xs.filter (fun c => !p c)) d := by
  induction path with
  | nil => exact .nil _
  | @cons a b d c xs u rest ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp far
    cases h : p c with
    | true =>
      rw [List.filter_cons_of_pos h,List.filter_cons_of_neg (by simp [h])]
      exact .cons u (ih tail)
    | false =>
      rw [List.filter_cons_of_neg (by simp [h]),List.filter_cons_of_pos (by simp [h])]
      apply delay_one u (ih tail)
      intro t ht
      obtain ⟨mem,good⟩ := List.mem_filter.mp ht
      exact head _ mem h good

private theorem columns (n q : ℕ) : (cells n q).Pairwise fun c t =>
    c.1 < n ∧ t.1 < n ∧ (c.2 < t.2 ∨ (c.2 = t.2 ∧ c.1 < t.1)) := by
  induction q with
  | zero => simp [cells]
  | succ q ih =>
    rw [cells_succ,List.pairwise_append]
    refine ⟨ih,?_,?_⟩
    · rw [column,List.pairwise_map]
      exact List.pairwise_lt_range.imp_of_mem (fun hi hj lt =>
        ⟨List.mem_range.mp hi,List.mem_range.mp hj,Or.inr ⟨rfl,lt⟩⟩)
    · intro c hc t ht
      obtain ⟨hi,hj⟩ := mem_cells.mp hc
      obtain ⟨hk,e⟩ := mem_column.mp ht
      exact ⟨hi,hk,Or.inl (by omega)⟩

structure Keys (n : ℕ) where
  row : ℕ → ℕ
  col : ℕ → ℕ
  down : ∀ {i j}, i ≤ j → j < n → row j ≤ row i
  up : ∀ {i j}, i ≤ j → j < n → col i ≤ col j

namespace Keys

variable (z : Keys n)

def first (c : Cell) : Bool := decide (z.col c.2 < z.row c.1)
def before := (cells n n).filter z.first
def after := (cells n n).filter fun c => !z.first c

theorem nw {i i' j j' : ℕ} (hi : i' ≤ i) (hj : j' ≤ j) (h : (i,j) ∈ z.before) :
    (i',j') ∈ z.before := by
  obtain ⟨mem,ok⟩ := List.mem_filter.mp h
  obtain ⟨hin,hjn⟩ := mem_cells.mp mem
  refine List.mem_filter.mpr ⟨mem_cells.mpr ⟨hi.trans_lt hin,hj.trans_lt hjn⟩,?_⟩
  exact decide_eq_true ((z.up hj hjn).trans_lt ((of_decide_eq_true ok).trans_le (z.down hi hin)))

theorem route : Route n (initial n n) (z.before ++ z.after) (finalPath n n) := by
  apply partition z.first (traverse n n)
  apply (columns n n).imp_of_mem
  intro c t _ ht order early late
  obtain ⟨hc,ht',p⟩ := order
  have col := z.up (show c.2 ≤ t.2 by omega) (mem_cells.mp ht).2
  have row : t.1 < c.1 := by
    by_contra! le
    have monotone := z.down le ht'
    simp only [first,decide_eq_true_eq,decide_eq_false_iff_not] at early late
    omega
  unfold vertex
  omega

theorem all : (cells n n).Perm (z.before ++ z.after) :=
  (List.filter_append_perm z.first _).symm

/-- At the pivot we have both an actual reachable prefix and a path through
exactly the remaining cells. -/
theorem split : ∃ a, Reachable n a z.after ∧ Route n a z.after (finalPath n n) := by
  obtain ⟨a,p,q⟩ := z.route.split
  exact ⟨a,⟨z.before,z.all,p⟩,q⟩

end Keys

end Fourier.Staircase.Cut
