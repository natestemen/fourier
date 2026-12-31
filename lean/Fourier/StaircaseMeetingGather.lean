import Fourier.StaircaseMeetingLate

/-!
# A single batch of lookups recovers the entire local exit

The only requests are a table selector and a one-based offset.
All requests are functions of the exterior label alone. The data
tables contain the two lists of boxes, with zero padding.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open RectangleSchedule.UnitGrid.Arbitrary Chunks Strip Contents Young Young.Cut.Panel
open Exchange.OpenRun.Padding.Active

variable {n m b d u v : ℕ} {s a : Orientation} {W : Tile n} {fit : n ≤ b}

def raw (s : Orientation) (b d : ℕ) (X : Fin m → Contents.Cell) :=
  let part := fun p => Exchange.OpenRun.Padding.Active.pack (d+1) (fun i : Fin (2*b) =>
    if h : i.val < m then Diagonal.axis s p (X ⟨i.val,h⟩) + 1 else 0)
  Fin.append (part true) (part false)

def result (X Z : Fin m → Contents.Cell) (q : Contents.Cell) : Contents.Cell :=
  let i := q.2-1
  if q.2 = 0 then (0,0) else
    if h : i < m then
      let p := if q.1 = 0 then Z ⟨i,h⟩ else X ⟨i,h⟩
      (p.1+1,p.2+1)
    else (0,0)

/-- Generic two-array fetch for arbitrary padded coordinate data. -/
def Gather (b d u : ℕ) : Prop := b < 2^(d+1) → ∀ t r : Orientation,
  let size := 2*b*(d+1)+2*b*(d+1)
  ∃ j : Boolean.Job (size+size+Binary.width b (2*b)) (Binary.width b (2*b)),
    j.size ≤ u ∧ ∀ {m k : ℕ}, m ≤ b → k ≤ 2*b →
    ∀ X Z : Fin m → Contents.Cell,
      (∀ i, (X i).1 < b ∧ (X i).2 < b) →
      (∀ i, (Z i).1 < b ∧ (Z i).2 < b) →
    ∀ Q : Fin k → Contents.Cell, (∀ i, Binary.Fits b (Q i)) →
      Port.Join.answer j (Fin.append (Fin.append (raw t b d X) (raw r b d Z))
        (Binary.array b (2*b) Q)) = Binary.array b (2*b) (fun i => result X Z (Q i))

theorem result_box {A : Shape m} (X Z : Tableau A) (q : Contents.Cell) :
    result X.box Z.box q = fetch X Z q := by
  simp only [result,fetch,atBox]
  split_ifs <;> rfl

def RequestJob (W : Tile n) (s : Orientation) (b u v : ℕ) :=
  CanWrite u v (fun c : W.Segment s => tag W c b)
    (fun c => Binary.array b (2*b) (requests W c))

theorem exit_job (fit : n ≤ b) (pos : 0 < b) (lib : Library b (sizeBits b) u)
    (room : b < 2^(d+1)) (gather : Gather b d u) (req : RequestJob W s b u v) :
    CanWrite u (1+(0+(0+v)+1)) (marked W (s := s) Sigma.fst b (highBoxes W fit a d))
      (late W b) := by
  let x := marked W (s := s) Sigma.fst b (highBoxes W fit a d)
  let data := fun z : Last W s =>
    Fin.append (raw (sign a false) b d (printed W z).2.1.box)
      (raw (sign a true) b d (printed W z).2.2.box)
  have labels : CanWrite u 0 x data := by
    have h : CanWrite u 0 x (highBoxes W fit a d) := CanWrite.refl.fst
    exact h.fst
  have tagged : CanWrite u 0 x (fun z => tag W z.1 b) := CanWrite.refl.snd
  have addresses : CanWrite u (0+v) x (fun z => Binary.array b (2*b) (requests W z.1)) :=
    tagged.follow ((show CanWrite u v _ _ from req).pre Sigma.fst)
  have zeros : CanWrite u 1 x (fun _ => blank (Binary.width b b)) :=
    CanWrite.wires lib (Nat.add_pos_right _ (positive pos)) (fun _ => .inr ⟨false,fun _ => rfl⟩)
  obtain ⟨j,size,ok⟩ := gather room (sign a false) (sign a true)
  refine zeros.append ((labels.append addresses).follow (w := 1) ⟨j,by simpa using size,fun z => ?_⟩)
  have cap := (W.top_le (W.view z.1)).trans fit
  have small (X : Tableau (printed W z).1) (i : Fin (W.top (W.view z.1))) :
      (X.box i).1 < b ∧ (X.box i).2 < b := by
    have e := Shape.cell_bounds _ (i := (X.box i).1) (j := (X.box i).2) (X.val i).property
    exact ⟨e.1.trans_le cap,e.2.trans_le cap⟩
  refine (ok cap ((frame W).length.trans_le (Nat.mul_le_mul_left 2 fit))
    _ _ (small _) (small _) _ (requests_fit W fit pos z.1)).trans ?_
  exact congrArg (Binary.array b (2*b)) (funext (fun i =>
    (result_box _ _ _).trans (lookup_change W z i).symm))

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Outside
