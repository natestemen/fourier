import Fourier.StaircaseCauchyEnds

/-!
# Identifying retained endpoints

At the right end of a plateau compare the old R length to the
following S length. This tests activity. A tie is tested on the
following plateau for an output, on the old plateau for an input.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow

namespace Ends
open Rows (Room endQuery)

def live {a : Plan} (R S : YoungDiagram) (T : Table a) (right : Bool) (i : Room a) :=
  let t := tile T i
  let on := decide (S.rowLen t.hi < t.r)
  if right then on && !decide (t.s < t.r)
  else (decide (i = endQuery a) || on) && !decide (S.rowLen t.hi < R.rowLen t.hi)

def number {a : Plan} (S : YoungDiagram) (T : Table a) (o : ℕ) (right : Bool)
    (i : Room a) :=
  let t := tile T i
  (if right then t.r else S.rowLen t.hi) + o - t.hi

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan} {T : Table a}
    (h : Covers R S T)

include h in
theorem row_live (i : Room a) :
    live R S T false i = true ↔
      Active R S (tile T i).hi ∧ R.rowLen (tile T i).hi ≤ S.rowLen (tile T i).hi ∧
      ((tile T i).hi = 0 → i = endQuery a) := by
  simp only [live,Bool.false_eq_true,↓reduceIte,Bool.and_eq_true,Bool.or_eq_true,
    decide_eq_true_eq,Bool.not_eq_true',decide_eq_false_iff_not,not_lt]
  cases e : (tile T i).hi with
  | zero =>
    have z := full h i e
    simp [z,empty,Active,and_comm]
  | succ j =>
    have u := end_rows h e
    have ne : i ≠ endQuery a := fun p => by simp [p,zero,empty] at e
    simp [ne,Active,u.1]

include h in
theorem col_live (i : Room a) :
    live R S T true i = true ↔
      Active R S (tile T i).hi ∧ 0 < (tile T i).hi ∧
      R.rowLen ((tile T i).hi-1) ≤ S.rowLen ((tile T i).hi-1) := by
  simp only [live,↓reduceIte,Bool.and_eq_true,decide_eq_true_eq,
    Bool.not_eq_true',decide_eq_false_iff_not,not_lt]
  cases e : (tile T i).hi with
  | zero => simp [full h i e,empty]
  | succ j =>
    have u := end_rows h e
    simp [Active,u.1,u.2]

include h in
theorem row_exists (i : Room a) (on : live R S T false i = true) :
    ∃ x : (window c).X, key c x.val = (tile T i).hi := by
  obtain ⟨active,le,_⟩ := (row_live h i).mp on
  obtain ⟨x,hx⟩ := exists_key c active
  refine ⟨⟨x,?_⟩,hx⟩
  intro e
  obtain ⟨j,tie,hj⟩ := (marked_iff c true x).mp e
  change key c x = j at hj
  rw [← hx,hj] at le
  omega

include h in
theorem col_exists (i : Room a) (on : live R S T true i = true) :
    ∃ y : (window c).Y, key c y.val = (tile T i).hi := by
  obtain ⟨active,gt,le⟩ := (col_live h i).mp on
  obtain ⟨y,hy⟩ := exists_key c active
  refine ⟨⟨y,?_,?_⟩,hy⟩
  · intro e
    obtain ⟨j,tie,hj⟩ := (marked_iff c false y).mp e
    change key c y = j+1 at hj
    rw [← hy,hj,Nat.add_sub_cancel] at le
    omega
  · intro e
    have z : key c y = 0 := by
      have hy' : y = (nodes c).interlaced.star := (nodes c).interlaced.inputDistinct (e.trans (nodes c).interlaced.isStar.symm)
      rw [hy']
      rfl
    omega

include h in
theorem unique_slot (right : Bool) {i j : Room a} (hi : live R S T right i = true)
    (hj : live R S T right j = true) (eq : (tile T i).hi = (tile T j).hi) : i = j := by
  cases e : (tile T j).hi with
  | zero =>
    cases right with
    | false =>
      exact (((row_live h i).mp hi).2.2 (eq.trans e)).trans (((row_live h j).mp hj).2.2 e).symm
    | true => have := ((col_live h j).mp hj).2.1; omega
  | succ k => exact end_only h (eq.trans e) e

variable (w : (window c).Placement a) {o : ℕ} (offset : w.offset = (o:ℝ))
    (fit : Fits R S a.d o)

include h offset fit in
theorem row_found (x : (window c).X) :
    ∃ i, live R S T false i = true ∧ key c x.val = (tile T i).hi := by
  have ne : R.rowLen (key c x.val) ≠ S.rowLen (key c x.val) + 1 :=
    fun e => x.property ((marked_iff c true x.val).mpr ⟨_,e,rfl⟩)
  have b := (c (key c x.val)).1
  have ok : R.rowLen (key c x.val) ≤ S.rowLen (key c x.val) := by omega
  have act := key_active c x.val
  cases e : key c x.val with
  | zero =>
    refine ⟨endQuery a, (row_live h _).mpr ?_,by rw [zero]; rfl⟩
    rw [e] at ok
    exact ⟨by rw [zero]; trivial, by rw [zero]; exact ok,fun _ => rfl⟩
  | succ k =>
    have le := active_bound act
    rw [e] at act le ok
    have split := (row_cut c w offset fit x).split k e
    rw [e] at split
    obtain ⟨i,u⟩ := end_exists h le split
    exact ⟨i,(row_live h i).mpr (by rw [u]; exact ⟨act,ok,by simp⟩),u.symm⟩

include h in
theorem col_found (y : (window c).Y) :
    ∃ i, live R S T true i = true ∧ key c y.val = (tile T i).hi := by
  have act := key_active c y.val
  have le := active_bound act
  rw [ordinary_index] at le
  obtain ⟨i,u⟩ := end_exists h le (Or.inr (ordinary_drop c y).ne')
  have ne : R.rowLen (ordinaryRow c y) ≠ S.rowLen (ordinaryRow c y) + 1 :=
    fun e => y.property.1 ((marked_iff c false y.val).mpr ⟨_,e,ordinary_index c y⟩)
  have := (c (ordinaryRow c y)).1
  refine ⟨i,(col_live h i).mpr ?_,(ordinary_index c y).trans u.symm⟩
  rw [u,← ordinary_index]
  exact ⟨act,ordinary_slot c y,show R.rowLen (ordinaryRow c y) ≤ S.rowLen (ordinaryRow c y) by omega⟩

end Ends
end Cuts
end Fourier.Staircase.Cauchy
