import Fourier.SingletonLineFiber
import Fourier.SliceOutputs

/-!
# The physical run partition of a stored band

All slabs use the same public number of row or column lines. Empty
lines remain present, including an entirely empty band with zero
column bound. The resulting consecutive intervals cover exactly the
window, with no assumption of nonempty chunks or occupied positions.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Strip Contents Contents.Reading Layout Carrier.Circuit

variable {n b a i : ℕ} (W : Window n b) (c : Bool)

abbrev MemoryAt := Index (amount n (W.key c))
def spanN := (W.side c).hi - (W.side c).lo
def linesPerSlab :=
  match W.orient c with
  | .horizontal => Reading.H (W.side c).name.2
  | .vertical => V (w b) (W.side c).name.2

def runs := count b * W.linesPerSlab c

theorem side_le : (W.side c).lo ≤ (W.side c).hi := by
  cases c
  · exact W.legal.xl
  · exact W.legal.yl

theorem opposite_axes :
    W.orient false = DiagramWindow.dualSign (W.orient true) := Chunks.opposite W.task

theorem intersections_le : W.runs false * W.runs true ≤ (count b)^2 * w b := by
  unfold runs
  rw [show ∀ x y z : ℕ, x*y*(x*z) = x^2*(y*z) by intros;ring]
  apply Nat.mul_le_mul_left
  simp only [linesPerSlab,orient,side,meeting,Bool.false_eq_true,↓reduceIte]
  by_cases h : W.task.1.name.2 ≤ W.task.2.name.2
  · simp only [if_pos h]; exact intersections _ h
  · simp only [if_neg h]; rw [Nat.mul_comm];exact intersections _ (le_of_not_ge h)

variable (z : W.MemoryAt c)

def raw (r i : ℕ) :=
  let j := (W.side c).name.2
  startAt n b (W.side c).name.1 + position z.1 b j r +
    Reading.offset (W.orient c) (localSlab z.1 b j r).val i

theorem raw_first (r : ℕ) : W.raw c z r 0 =
    startAt n b (W.side c).name.1 + position z.1 b (W.side c).name.2 r := by
  simp [raw,Reading.offset]

theorem raw_next (r : ℕ) : W.raw c z r (W.linesPerSlab c) = W.raw c z (r+1) 0 := by
  let j := (W.side c).name.2.val
  let A := (localSlab z.1 b j r).val
  have full : Reading.offset (W.orient c) A (W.linesPerSlab c) = A.card := by
    apply congrArg Finset.card
    apply Finset.filter_true_of_mem
    intro x hx
    have h := slab_caps z.1 (fit n (W.key c)) (direction (w b) j)
      (mark z.1 b j r) (Reading.span z.1 b j r) (j := j) hx
    rw [linesPerSlab]
    cases W.orient c
    · exact h.2
    · exact h.1
  rw [raw_first]
  change startAt n b (W.side c).name.1 + position z.1 b j r +
    Reading.offset (W.orient c) A (W.linesPerSlab c) = _
  rw [full,Nat.add_assoc]
  exact congrArg (startAt n b (W.side c).name.1 + ·) (position_next z.1 b j r)

variable (sch : Schedule b)

theorem raw_at (r : Fin (count b)) (i : ℕ) :
    W.raw c z r i = (W.lineAt c sch z r i).offset := rfl

theorem raw_stop (r : Fin (count b)) (i : ℕ) :
    W.raw c z r (i+1) = (W.lineAt c sch z r i).offset +
      Reading.length (W.orient c) (tile z.1 (W.tag c r)).val i := by
  rw [← W.raw_at c z sch,raw,raw]
  simp only [offset_next,Nat.add_assoc]
  rfl


include sch in
theorem endpoints_raw (hz : W.file (W.key c) = some z) :
    W.raw c z 0 0 = (W.side c).lo ∧ W.raw c z (count b) 0 = (W.side c).hi := by
  obtain ⟨lo,hi⟩ := endpoints W.file c _ (W.member c)
  change W.file (c,(W.side c).name.1) = some z at hz
  simp only [boundary,hz] at lo hi
  rw [W.raw_first,W.raw_first,position_end z.1 sch (fit _ _)]
  exact ⟨lo.symm,hi.symm⟩

/-- Public run boundary relative to the start of the band. -/
def runPoint (a : ℕ) :=
  if a < W.runs c then
    W.raw c z (a / W.linesPerSlab c) (a % W.linesPerSlab c) - (W.side c).lo
  else W.spanN c

theorem point_last : W.runPoint c z (W.runs c) = W.spanN c := by simp [runPoint]

include sch in
theorem point_zero (hz : W.file (W.key c) = some z) : W.runPoint c z 0 = 0 := by
  obtain ⟨start,stop⟩ := W.endpoints_raw c z sch hz
  by_cases h : 0 < W.runs c
  · simp [runPoint,h,start]
  have zero : W.linesPerSlab c = 0 := by
    have pos : 0 < count b := by unfold count;omega
    exact Nat.eq_zero_of_not_pos (fun e => h (Nat.mul_pos pos e))
  have same (r : ℕ) : W.raw c z r 0 = (W.side c).lo := by
    induction r with
    | zero => exact start
    | succ r ih => rw [← W.raw_next c z r,zero,ih]
  rw [same] at stop
  rw [runPoint,if_neg h,spanN,stop,Nat.sub_self]

private theorem point_aux {r : ℕ} (hr : r < count b) (hi : i < W.linesPerSlab c) :
    W.runPoint c z (W.linesPerSlab c * r + i) = W.raw c z r i - (W.side c).lo := by
  have pos : 0 < W.linesPerSlab c := Nat.zero_lt_of_lt hi
  have le : W.linesPerSlab c * r + i < W.runs c := by
    rw [runs,mul_comm (count b)]
    apply lt_of_lt_of_le _ (Nat.mul_le_mul_left _ hr)
    rw [Nat.mul_succ]
    omega
  rw [runPoint,if_pos le,Nat.mul_add_div pos,Nat.div_eq_of_lt hi,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt hi]

include sch in
theorem point_at (hz : W.file (W.key c) = some z) {r : ℕ} (hr : r < count b)
    (hi : i ≤ W.linesPerSlab c) (pos : 0 < W.linesPerSlab c) :
    W.runPoint c z (W.linesPerSlab c * r + i) = W.raw c z r i - (W.side c).lo := by
  rcases hi.eq_or_lt with h|h
  · subst i
    rw [← Nat.mul_succ,W.raw_next]
    rcases (show r+1 ≤ count b from hr).eq_or_lt with e|lt
    · rw [show W.linesPerSlab c * r.succ = W.runs c by rw [runs,← e,Nat.mul_comm],
        e,W.point_last c z,(W.endpoints_raw c z sch hz).2]
      rfl
    · exact W.point_aux c z lt pos
  · exact W.point_aux c z hr h


/-- The two endpoint equations recover the very same line subgroup
as the one used by the physical carrier. -/
theorem run_line (hz : W.file (W.key c) = some z) (ha : a < W.runs c) :
    ∃ (r : Fin (count b)) (i : ℕ),
      (W.side c).lo + W.runPoint c z a = (W.lineAt c sch z r i).offset ∧
      (W.side c).lo + W.runPoint c z (a+1) = (W.lineAt c sch z r i).offset +
        Reading.length (W.orient c) (tile z.1 (W.tag c r)).val i := by
  have pos : 0 < W.linesPerSlab c := Nat.pos_of_ne_zero
    (fun h => by simp [runs,h] at ha)
  let r : Fin (count b) :=
    ⟨a / W.linesPerSlab c,(Nat.div_lt_iff_lt_mul pos).mpr ha⟩
  let i := a % W.linesPerSlab c
  have hi : i < W.linesPerSlab c := Nat.mod_lt _ pos
  have e : a = W.linesPerSlab c * r.val + i := (Nat.div_add_mod _ _).symm
  obtain ⟨lo,_⟩ := W.line_inside c sch z r hz i
  refine ⟨r,i,?_,?_⟩
  · rw [e,W.point_aux c z r.isLt hi,W.raw_at c z sch r i,Nat.add_sub_of_le lo]
  · rw [e,Nat.add_assoc,W.point_at c z sch hz r.isLt (show i+1 ≤ _ from hi) pos,
      W.raw_stop c z sch r i,Nat.add_sub_of_le (lo.trans (Nat.le_add_right _ _))]

include sch in
theorem point_mono (hz : W.file (W.key c) = some z) : Monotone (W.runPoint c z) := by
  apply monotone_nat_of_le_succ
  intro a
  by_cases ha : a < W.runs c
  · obtain ⟨r,i,l,h⟩ := W.run_line c z sch hz ha
    omega
  · simp [runPoint,ha,show ¬ a+1 < W.runs c by omega]

include sch in
theorem point_le (hz : W.file (W.key c) = some z) (ha : a ≤ W.runs c) :
    W.runPoint c z a ≤ W.spanN c :=
  (W.point_mono c z sch hz ha).trans_eq (W.point_last c z)

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
