import Fourier.StaircaseSweepWhole

/-!
# Tiling a legal region by whole pairs of runs

The path constructor uses an available corner, removes its rectangle
and repeats on the strictly shorter singleton list. The pending table
order at the endpoints is arbitrary. No empty meeting is charged.
-/

namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid

variable {n : ℕ} {a b f : Frontier} {cs ds xs : List Cell}

inductive Plan (R : Partition n) (f : Frontier) (ds : List Cell) :
    Frontier → List Cell → Type
  | done {xs : List Cell} (eq : xs.Perm ds) : Plan R f ds f xs
  | next {xs : List Cell} (W : Tile n) (row : R.has false W.rows)
      (col : R.has true W.cols) (busy : W.cells ≠ [])
      (order : xs.Perm (W.cells ++ W.rest))
      (tail : Plan R f ds W.exit W.rest) : Plan R f ds W.entry xs

namespace Partition
variable {R : Partition n}

private theorem first (av : Reachable n a xs) (e : xs.Perm (cs ++ ds))
    (whole : R.Whole cs) (out : R.Whole ds) {i j : ℕ} (hd : (i,j) ∈ cs)
    (adj : Adjacent n (i,j) a b) :
    ∃ W : Frame n, W.entry = a ∧ R.has false W.rows ∧ R.has true W.cols ∧
      (i,j) ∈ W.cells ∧ W.cells ⊆ cs := by
  have bounds : i < n ∧ j < n := by
    obtain ⟨us,all,_⟩ := av
    exact mem_cells.mp (all.mem_iff.mpr (List.mem_append_right us
      (e.mem_iff.mpr (List.mem_append_left _ hd))))
  obtain ⟨X,hx,xi⟩ := R.cover false i bounds.1
  obtain ⟨Y,hy,yj⟩ := R.cover true j bounds.2
  have h := (whole.append out).perm e.symm
  obtain ⟨W,ha,rfl,rfl⟩ := available av X Y (h.row av hx) (h.col av hy) xi yj adj
  have hit := (W.mem_cells i j).mpr ⟨xi,yj⟩
  exact ⟨W,ha,hx,hy,hit,whole.includes W hx hy _ hit hd⟩

theorem tile (av : Reachable n a xs) (path : Route n a cs f)
    (e : xs.Perm (cs ++ ds)) (whole : R.Whole cs) (out : R.Whole ds) :
    Nonempty (Plan R f ds a xs) := by
  generalize len : cs.length = k
  induction k using Nat.strong_induction_on generalizing cs a xs with
  | h k ih =>
  cases path with
  | nil => exact ⟨.done e⟩
  | @cons a b f c cs adj p =>
    rcases c with ⟨i,j⟩
    obtain ⟨W,eq,x,y,hit,sub⟩ := first av e whole out List.mem_cons_self adj
    subst a
    have route := Route.cons adj p
    obtain ⟨ts,order,q⟩ := pull_prefix route W.route sub av.nodup
    have nd := Live.unique route av.nodup
    have rest := whole.remove order (R.whole_frame W x y) nd
    have reorder : xs.Perm (W.cells ++ (ts ++ ds)) :=
      e.trans ((order.append_right ds).trans (by rw [List.append_assoc]))
    let T : Tile n := ⟨W,ts ++ ds,av.relist reorder⟩
    have busy : W.cells ≠ [] := fun h => List.not_mem_nil (h ▸ hit)
    have shrink : ts.length < ((i,j)::cs).length := by
      have len := order.length_eq
      rw [List.length_append] at len
      have := List.length_pos_of_ne_nil busy
      omega
    obtain ⟨tail⟩ := ih ts.length (shrink.trans_eq len) T.finish q (List.Perm.refl _) rest rfl
    exact ⟨.next T x y busy reorder tail⟩

end Partition

namespace Plan
variable {R : Partition n}

def frames : {a : Frontier} → {xs : List Cell} → Plan R f ds a xs → List (Frame n)
  | _,_,.done _ => []
  | _,_,.next W _ _ _ _ tail => W.toFrame :: tail.frames

theorem used (P : Plan R f ds a xs) : xs.Perm (P.frames.flatMap Frame.cells ++ ds) := by
  induction P with
  | done h => exact h
  | next W x y busy order tail ih =>
    apply order.trans
    simp only [frames,List.flatMap_cons,List.append_assoc]
    exact ih.append_left _

theorem legal (P : Plan R f ds a xs) {W : Frame n} (h : W ∈ P.frames) :
    R.has false W.rows ∧ R.has true W.cols ∧ W.cells ≠ [] := by
  induction P with
  | done _ => simp [frames] at h
  | next T x y busy order tail ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨x,y,busy⟩
    · exact ih h

theorem exact_cells (P : Plan R f ds a xs) (e : xs.Perm (cs ++ ds)) :
    (P.frames.flatMap Frame.cells).Perm cs :=
  (List.perm_append_right_iff _).mp (P.used.symm.trans e)

end Plan
end Fourier.Staircase.Sweep
