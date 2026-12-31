import Fourier.StaircaseMeetingPartners

/-!
# Reading the exit edges from the two printed tableaux

An occupied column uses the next box of the second tableau. An
occupied row uses the first tableau in reverse order. A flat step
on either side produces the empty pair.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Contents Young Young.Cut.Panel

variable {n m : ℕ} {s : Orientation} (W : Tile n) (z : Last W s)

abbrev geometry (c : W.Segment s) := W.place.active (W.view c)
abbrev printed := W.printLabel (W.view z.1) (W.roots (W.view z.1)) z.2

theorem word_last :
    z.2 = Slice.word (W.balance (W.view z.1)) (W.thin (W.view z.1))
      (W.printLabel_at (W.view z.1) (W.roots (W.view z.1)) z.2).1.1
      (W.printLabel_at (W.view z.1) (W.roots (W.view z.1)) z.2).1.2 := by
  let Y := W.view z.1
  let T := W.roots Y
  have h := W.printLabel_at Y T z.2
  let y := Slice.word (W.balance Y) (W.thin Y) h.1.1 h.1.2
  have same : endProfile (T,z.2) = endProfile (T,y) :=
    h.2.trans (Slice.delta (W.balance Y) (W.thin Y) h.1.1 h.1.2).symm
  have e := end_orthonormal (T,z.2) (T,y)
  rw [same,end_orthonormal,if_pos rfl] at e
  exact of_not_not fun ne => one_ne_zero (e.trans (if_neg (fun q => ne (congrArg Prod.snd q))))

theorem column_shape (i : ℕ) (hi : i ≤ W.cols.size) :
    z.2.shape i = UnitGrid.path (printed W z).2.2 ((geometry W z.1).rank i) := by
  exact (congrArg (fun x => x.shape i) (word_last W z)).trans
    (Slice.word_cols _ _ _ _ hi)

theorem row_shape (i : ℕ) (hi : i ≤ W.rows.size) :
    z.2.shape (W.rows.size-i+W.cols.size) = UnitGrid.path (printed W z).2.1 (rowRank (geometry W z.1) i) := by
  exact (congrArg (fun x => x.shape (W.rows.size-i+W.cols.size)) (word_last W z)).trans
    (Slice.word_rows _ _ _ _ hi)

def atBox {A : Shape m} (X : Tableau A) (i : ℕ) : Contents.Cell :=
  if h : i < m then ((X.box ⟨i,h⟩).1+1,(X.box ⟨i,h⟩).2+1) else (0,0)

theorem unit_step {A : Shape m} (X : Tableau A) (i h : ℕ) (thin : h ≤ 1) (fit : i+h ≤ m) :
    pairSlot ((UnitGrid.path X i).cells ∆ (UnitGrid.path X (i+h)).cells) =
      if h = 0 then (0,0) else atBox X i := by
  rcases Nat.eq_zero_or_pos h with e|e
  · subst h
    simp [pairSlot];rfl
  obtain rfl : h = 1 := by omega
  have step := path_adds X fit
  have a : (UnitGrid.path X i).cells ∆ (UnitGrid.path X (i+1)).cells = {X.box ⟨i,fit⟩} := by
    rw [step.cells]
    have fresh := step.fresh
    ext c
    simp only [Finset.mem_symmDiff,Finset.mem_insert,Finset.mem_singleton]
    by_cases eq : c = X.box ⟨i,fit⟩
    · subst c
      simp [fresh]
    tauto
  simp only [a,atBox,dif_pos (show i < m from fit),pairSlot,Finset.sum_singleton,one_ne_zero,↓reduceIte]

def slot (c : W.Segment s) (j : ℕ) : Contents.Cell :=
  let g := geometry W c
  if j < W.cols.size then
    if g.capacity (.col j) = 0 then (0,0) else (0,g.rank j+1)
  else
    let i := W.rows.size+W.cols.size-(j+1)
    if g.capacity (.row i) = 0 then (0,0) else (1,rowRank g i+1)

def fetch {A : Shape m} (X Z : Tableau A) (u : Contents.Cell) : Contents.Cell :=
  if u.2 = 0 then (0,0) else
    if u.1 = 0 then atBox Z (u.2-1) else atBox X (u.2-1)

theorem late_slot (j : ℕ) (h : j < W.rows.size+W.cols.size) :
    pairSlot ((z.2.shape j).cells ∆ (z.2.shape (j+1)).cells) =
      fetch (printed W z).2.1 (printed W z).2.2 (slot W z.1 j) := by
  let g := geometry W z.1
  have thin : ∀ e, g.capacity e ≤ 1 := W.thin _
  by_cases col : j < W.cols.size
  · rw [column_shape W z j col.le,column_shape W z (j+1) col,Geometry.rank]
    have ok : g.rank j + g.capacity (.col j) ≤ W.top (W.view z.1) := g.rank_mono col
    rw [unit_step _ _ _ (thin _) ok]
    simp only [slot,if_pos col,fetch]
    split <;> simp [g]
  let i := W.rows.size+W.cols.size-(j+1)
  have p : i < W.rows.size := by unfold i;omega
  have a := row_shape W z (i+1) p
  have c := row_shape W z i p.le
  rw [show W.rows.size-(i+1)+W.cols.size = j by unfold i;omega] at a
  rw [show W.rows.size-i+W.cols.size = j+1 by unfold i;omega] at c
  rw [a,c,symmDiff_comm,rowRank]
  have ok : rowRank g i + g.capacity (.row i) ≤ W.top (W.view z.1) :=
    (rowRank_mono g p).trans_eq (W.balance _).symm
  rw [unit_step _ _ _ (thin _) ok]
  simp only [slot,if_neg col,fetch]
  split <;> simp [g,i]

def requests (c : W.Segment s) (j : Fin (frame W).path.length) : Contents.Cell :=
  if outer W j.val then (0,0) else slot W c (j.val-W.pre.length)

theorem lookup_change (j : Fin (frame W).path.length) :
    innerChanges W z.2.shape j =
      fetch (printed W z).2.1 (printed W z).2.2 (requests W z.1 j) := by
  by_cases o : outer W j.val
  · simp [innerChanges,requests,o,fetch]
  simp only [innerChanges,requests,if_neg o]
  exact late_slot W z _ (by unfold outer at o;omega)

theorem requests_fit {b : ℕ} (fit : n ≤ b) (pos : 0 < b) (c : W.Segment s)
    (j : Fin (frame W).path.length) : Binary.Fits b (requests W c j) := by
  let g := geometry W c
  have thin : ∀ e, g.capacity e ≤ 1 := W.thin _
  have le : g.rank W.cols.size ≤ b := (W.top_le _).trans fit
  have l : rowRank g W.rows.size ≤ b := (W.balance _).symm.trans_le le
  simp only [requests,slot,Binary.Fits]
  split_ifs with out col zero zero
  · exact ⟨Nat.zero_le _,Nat.zero_le _⟩
  · exact ⟨Nat.zero_le _,Nat.zero_le _⟩
  · have a := g.rank_mono (show j.val-W.pre.length+1 ≤ W.cols.size from col)
    rw [Geometry.rank] at a
    exact ⟨Nat.zero_le _,(Nat.add_le_add_left (Nat.one_le_iff_ne_zero.mpr zero) _).trans
      (a.trans le)⟩
  · exact ⟨Nat.zero_le _,Nat.zero_le _⟩
  · have a := rowRank_mono g (show W.rows.size+W.cols.size-(j.val-W.pre.length+1)+1 ≤ W.rows.size by
      unfold outer at out;omega)
    rw [rowRank] at a
    exact ⟨pos,(Nat.add_le_add_left (Nat.one_le_iff_ne_zero.mpr zero) _).trans (a.trans l)⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
