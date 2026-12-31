import Fourier.StaircaseMeetingDiagonal

/-!
# Padded coordinate words and the actual signed tape

Locations are one based so that both zero coordinates denote an
unused position. The sign determines which coordinate is positive
in the content difference. The key includes the high presence bit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
open RectangleSchedule.UnitGrid.Chunks Contents Strip Young.StripSeed
open Exchange.OpenRun.Padding.Active

structure Table (b : ℕ) where
  m : ℕ
  le : m ≤ b
  shape : Shape m
  entry : Tableau shape

variable {b d : ℕ} (s : Orientation)

def axis (s : Orientation) (pos : Bool) (c : Contents.Cell) : ℕ :=
  match s with
  | .vertical => if pos then c.2 else c.1
  | .horizontal => if pos then c.1 else c.2

def points (pos : Bool) (z : Table b) (j : Fin (2*b)) :=
  if h : j.val < z.m then axis s pos (z.entry.box ⟨j.val,h⟩) + 1 else 0

def labels (d : ℕ) (z : Table b) := keys s b d z.entry
def tape (d : ℕ) (z : Table b) := Binary.fields (Word.data s (2*b) d b z.entry)
def boxes (d : ℕ) (z : Table b) :=
  Fin.append (Exchange.OpenRun.Padding.Active.pack (d+1) (points s true z)) (Exchange.OpenRun.Padding.Active.pack (d+1) (points s false z))

theorem tape_eq (z : Table b) :
    tape s d z = Exchange.OpenRun.Padding.Active.pack (d+1) (labels s d z) := by
  unfold tape Exchange.OpenRun.Padding.Active.pack
  apply congrArg Binary.fields
  funext i
  simp only [Word.data,labels,keys,Word.letter,Peel.Stock.raise]
  split
  · rfl
  exact (Cauchy.Compact.binary_zero _).symm

def encode : Formula := .choose .zero .left (.minus (.plus .third .left) .right) .zero
def decode (positive : Bool) : Formula :=
  .choose .zero .left
    (.plus (.plus .right .one) (if positive then .minus .left .third else .minus .third .left))
    .zero

theorem encode_at (z : Table b) (i : Fin (2*b)) :
    encode.value (points s true z i) (points s false z i) (b+2^d) 0 0 = labels s d z i := by
  by_cases h : i.val < z.m
  · let k : Fin z.m := ⟨i.val,h⟩
    have e := (Word.letter_bound (s := s) z.le z.entry k).1
    simp only [encode,Formula.value,points,labels,keys,dif_pos h]
    have p : 0 < 2^d := Nat.two_pow_pos _
    cases s <;> simp only [k,code,axis,Bool.false_eq_true,↓reduceIte] at e ⊢ <;> split <;> omega
  simp [encode,Formula.value,points,labels,keys,h]

theorem decode_at (pos : Bool) (z : Table b) (i : Fin (2*b)) :
    (decode pos).value (labels s d z i) (rank (labels s d z) i) (b+2^d) 0 0 =
      points s pos z i := by
  by_cases h : i.val < z.m
  · let k : Fin z.m := ⟨i.val,h⟩
    have e := (Word.letter_bound (s := s) z.le z.entry k).1
    have a : rank (labels s d z) i = min (z.entry.box k).1 (z.entry.box k).2 :=
      rank_keys z.entry k s z.le
    have p : 0 < 2^d := Nat.two_pow_pos _
    rw [a]
    simp only [decode,Formula.value,points,labels,keys,dif_pos h]
    cases s <;> cases pos <;>
      simp only [k,code,axis,Formula.value,Bool.false_eq_true,↓reduceIte] at e ⊢ <;> split <;> omega
  simp [decode,Formula.value,points,labels,keys,h]

variable (large : 2*b < 2^d)
include large

theorem fit_points (pos : Bool) (z : Table b) : Fits (d+1) (points s pos z) := by
  intro i
  rw [pow_succ,points]
  split
  · next h =>
    let c := z.entry.box ⟨i.val,h⟩
    have f := Shape.cell_bounds z.shape (i := c.1) (j := c.2) (z.entry.val ⟨i.val,h⟩).property
    have := z.le
    cases s <;> cases pos <;> simp only [axis,c,Bool.false_eq_true,↓reduceIte] at f ⊢ <;> omega
  omega

theorem fit_labels (z : Table b) : Fits (d+1) (labels s d z) := by
  intro i
  rw [pow_succ,labels,keys]
  split
  · next h =>
    have := (Word.letter_bound (s := s) z.le z.entry ⟨i.val,h⟩).2
    omega
  omega

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.Diagonal
