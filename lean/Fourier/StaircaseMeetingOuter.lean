import Fourier.StaircaseMeetingRelist

/-!
# The exterior tag in ordinary singleton coordinates

Take the ordinary row matching at the exit and retain exactly the
path changes outside the active interval. The left path is recovered
from its start and the right path from its end, so no internal vertex
or choice of representative is needed.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip

variable {n b : ℕ} {s : Orientation} (W : Tile n)

def frame : Position n := ⟨_,_,show Reachable n (W.place.frame (finalPath W.rows.size W.cols.size))
    W.rest from by rw [W.end_frame];exact W.finish⟩

def outer (j : ℕ) :=
  j < W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ j

variable (c : W.Segment s)

def changes (i : Fin (frame W).path.length) :=
  if outer W i.val then (frame W).changes (W.view c) i else (0,0)

theorem changes_fit (fit : n ≤ b) (i : Fin (frame W).path.length) :
    Binary.Fits b (changes W c i) := by
  unfold changes
  split
  · exact (frame W).change_fit _ fit i
  · exact ⟨Nat.zero_le _,Nat.zero_le _⟩

def tag (b : ℕ) : Bits (Position.cutBits b) :=
  Fin.append (Binary.array b b ((frame W).matching (W.view c))) (Binary.array b (2*b) (changes W c))

variable {c} {d : W.Segment s}

theorem recover (eq : changes W c = changes W d) (j : ℕ)
    (out : j ≤ W.pre.length ∨ W.pre.length+(W.rows.size+W.cols.size) ≤ j) :
    (W.view c).shape j = (W.view d).shape j := by
  let X := W.view c
  let Y := W.view d
  let P := frame W
  have step (k : ℕ) (lt : k < P.path.length) (ok : outer W k) :
      (X.shape k).cells ∆ (X.shape (k+1)).cells =
        (Y.shape k).cells ∆ (Y.shape (k+1)).cells := by
    apply pairSlot_inj (P.one_delta X k lt) (P.one_delta Y k lt)
    have f := congrFun eq ⟨k,lt⟩
    rwa [changes,changes,if_pos ok,if_pos ok] at f
  rcases out with left|right
  · induction j with
    | zero => rw [Geometry.Cut.start,Geometry.Cut.start]
    | succ k ih =>
      by_cases lt : k < P.path.length
      · have h := step k lt (Or.inl left)
        have same : X.shape k = Y.shape k := ih (by omega)
        rw [same,symmDiff_right_inj] at h
        exact YoungDiagram.ext h
      · rw [Geometry.Cut.finish _ _ (not_lt.mp lt |>.trans (Nat.le_succ _)),
          Geometry.Cut.finish _ _ (not_lt.mp lt |>.trans (Nat.le_succ _))]
  · suffices ∀ l k, P.path.length ≤ k+l →
        W.pre.length+(W.rows.size+W.cols.size) ≤ k → X.shape k = Y.shape k from
      this P.path.length j (by omega) right
    intro l
    induction l with
    | zero =>
      intro k ge _
      rw [X.finish k ge,Y.finish k ge]
    | succ l ih =>
      intro k ge high
      by_cases lt : k < P.path.length
      · have h := step k lt (Or.inr high)
        rw [ih (k+1) (by omega) (by omega),symmDiff_left_inj] at h
        exact YoungDiagram.ext h
      rw [X.finish k (not_lt.mp lt),Y.finish k (not_lt.mp lt)]

theorem tag_inj (fit : n ≤ b) : Function.Injective (fun c : W.Segment s => tag W c b) := by
  intro c d e
  obtain ⟨a,q⟩ := Binary.pieces e
  have f := Binary.array_inj fit ((frame W).match_fit (W.view c) fit)
    ((frame W).match_fit (W.view d) fit) a
  have g := Binary.array_inj ((frame W).length.trans_le (Nat.mul_le_mul_left 2 fit))
    (changes_fit W c fit) (changes_fit W d fit) q
  apply Subtype.ext
  rw [← Surround.chosen _ c,← Surround.chosen _ d]
  apply Prod.ext
  · funext i
    apply Bool.eq_iff_iff.mpr
    have l := (frame W).pending_bound (c := i.val) i.property
    have eq := pairSlot_inj ((frame W).one_partner (W.view c) l.1)
      ((frame W).one_partner (W.view d) l.1) (congrFun f ⟨_,l.1⟩)
    have hit := (frame W).partner_iff (W.view c) i
    rw [eq] at hit
    exact hit.symm.trans ((frame W).partner_iff (W.view d) i)
  · funext j
    exact recover W g j.val j.property

def label (s : Orientation) (fit : n ≤ b) : W.Segment s ↪ Bits (Position.cutBits b) :=
  ⟨fun c => tag W c b,tag_inj W fit⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
