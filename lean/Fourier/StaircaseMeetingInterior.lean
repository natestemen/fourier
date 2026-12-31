import Fourier.StaircaseMeetingTagRows
import Fourier.StaircaseMeetingOverlay

/-!
# Recovering the local changes inside a singleton visit

The local path is placed at the public position of the active rectangle.
The contribution to the matching is zero on the output side and consists
of the partners in the active rectangle on the input side. Bitwise XOR
with the exterior tag separates and reassembles these two records.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip

variable {n b k : ℕ} {s : Orientation} (W : Tile n)

theorem empty_pair (b : ℕ) (j : Fin (sizeBits b + sizeBits b)) :
    Binary.pair b (0,0) j = false := by
  cases j using Fin.addCases <;>
    simp only [Binary.pair,Fin.append_left,Fin.append_right,Binary.number,Cauchy.Compact.binary_zero]

def innerChanges (x : ℕ → YoungDiagram) (i : Fin (frame W).path.length) : Cell :=
  let j := i.val-W.pre.length
  if outer W i.val then (0,0) else pairSlot ((x j).cells ∆ (x (j+1)).cells)

def innerPartner (z : First W s) (i : Fin n) :=
  let p := (first W).matching (W.before s z) i
  if internal W i.val p then p else (0,0)

def early (b : ℕ) (z : First W s) : Bits (Position.cutBits b) :=
  Fin.append (Binary.array b b (innerPartner W z)) (Binary.array b (2*b) (innerChanges W z.2.shape))

def late (b : ℕ) (z : Last W s) : Bits (Position.cutBits b) :=
  Fin.append (fun _ : Fin (Binary.width b b) => false)
    (Binary.array b (2*b) (innerChanges W z.2.shape))

theorem old_match (z : First W s) (i : Fin (Binary.width b b)) :
    (Binary.array b b (innerPartner W z) i ^^
      Binary.array b b ((frame W).matching (W.view z.1)) i) =
      Binary.array b b ((first W).matching (W.before s z)) i := by
  obtain ⟨⟨r,t⟩,rfl⟩ := finProdFinEquiv.surjective i
  by_cases h : r.val < n
  · simp only [Binary.array,Binary.field_at,dif_pos h,first_match,innerPartner,outsidePair]
    split <;> simp only [empty_pair,Bool.xor_false,Bool.false_xor]
  simp only [Binary.array,Binary.field_at,dif_neg h,empty_pair,Bool.false_xor]

theorem through_path (P : Position n) (x : LabelsAt s P) (c : W.Segment s)
    (v : ℕ → YoungDiagram)
    (same : ∀ j, bound W j → x.shape j = (W.view c).shape j)
    (inside : ∀ j, j ≤ W.rows.size+W.cols.size → x.shape (W.pre.length+j) = v j)
    (i : Fin (Binary.width b (2*b))) :
    (Binary.array b (2*b) (innerChanges W v) i ^^ Binary.array b (2*b) (changes W c) i) =
      Binary.array b (2*b) (P.changes x) i := by
  obtain ⟨⟨r,t⟩,rfl⟩ := finProdFinEquiv.surjective i
  have e : P.path.length = (frame W).path.length := P.length.trans (frame W).length.symm
  by_cases h : r.val < (frame W).path.length
  · have f : r.val < P.path.length := h.trans_eq e.symm
    by_cases o : outer W r.val
    · have l : bound W r.val := by unfold bound;unfold outer at o;omega
      have u : bound W (r.val+1) := by unfold bound;unfold outer at o;omega
      simp only [Binary.array,Binary.field_at,dif_pos f,dif_pos h,changes,innerChanges,if_pos o,
        empty_pair,Bool.false_xor,Position.changes,Position.delta,same _ l,same _ u]
    · have a : W.pre.length ≤ r.val := by unfold outer at o;omega
      have d : r.val-W.pre.length+1 ≤ W.rows.size+W.cols.size := by unfold outer at o;omega
      have left := inside _ ((Nat.le_succ _).trans d)
      have right := inside _ d
      rw [Nat.add_sub_of_le a] at left
      rw [← Nat.add_assoc,Nat.add_sub_of_le a] at right
      simp only [Binary.array,Binary.field_at,dif_pos f,dif_pos h,changes,innerChanges,if_neg o,
        empty_pair,Bool.xor_false,Position.changes,Position.delta,left,right]
  have f : ¬ r.val < P.path.length := by rwa [e]
  simp only [Binary.array,Binary.field_at,dif_neg f,dif_neg h,empty_pair,Bool.false_xor]

theorem first_inside (z : First W s) (j : ℕ) (ok : j ≤ W.rows.size + W.cols.size) :
    (W.before s z).shape (W.pre.length+j) = z.2.shape j := by
  have e := reindex_shape s W.start_frame (congrArg (· ++ W.rest) W.shift_cells)
    (W.place.put (W.view z.1) W.placed (ready_initial _ _) z.2)
  exact (congrFun e _).trans (W.place.value _ _ _ z.2 ok)

theorem last_inside (z : Last W s) (j : ℕ) (ok : j ≤ W.rows.size + W.cols.size) :
    (W.after s z).shape (W.pre.length+j) = z.2.shape j := by
  have e := reindex_shape s W.end_frame (rfl : W.rest = W.rest)
    (W.place.put (W.view z.1) W.placed (Slice.Place.end_ready _ _) z.2)
  exact (congrFun e _).trans (W.place.value _ _ _ z.2 ok)

theorem overlay_first (z : First W s) :
    CanWrite.overlay (early W b) (fun z => tag W z.1 b) z = incoming W b z := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    simp only [CanWrite.overlay,early,tag,incoming,Position.encode,Fin.append_left]
    exact old_match W z i
  | right i =>
    simp only [CanWrite.overlay,early,tag,incoming,Position.encode,Fin.append_right]
    exact through_path W (first W) (W.before s z) z.1 z.2.shape (first_same W z) (first_inside W z) i

theorem overlay_last (z : Last W s) :
    CanWrite.overlay (late W b) (fun z => tag W z.1 b) z = outgoing W b z := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    simp only [CanWrite.overlay,late,tag,outgoing,Position.encode,Fin.append_left,Bool.false_xor]
    exact congrFun (congrArg (Binary.array b b) (last_match W z).symm) i
  | right i =>
    simp only [CanWrite.overlay,late,tag,outgoing,Position.encode,Fin.append_right]
    exact through_path W (last W) (W.after s z) z.1 z.2.shape (last_same W z) (last_inside W z) i

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
