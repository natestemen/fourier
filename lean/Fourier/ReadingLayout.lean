import Fourier.ReadingPacking

/-!
# Simultaneous slab carriers in a concrete recursive frame

Index the non-base chunk by the public bands and slab positions.
The actual intervals are consecutive, pad by empty slices and tile
the whole tableau. Each has the promised public width. Each change
of run orientation acts in the translated copy inside the same chunk.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Layout
variable {b n : ℕ} (A : Shape n)

def count (b : ℕ) := 2 * J (t b) + 1

def span (b j a : ℕ) := mark A b j (a+1) - mark A b j a

theorem advance (b j a : ℕ) : mark A b j a + span A b j a = mark A b j (a+1) :=
  Nat.add_sub_of_le (marks_mono A b j (Nat.le_succ a))

abbrev localSlab (b j a : ℕ) :=
  slabShape A (direction (w b)) j (mark A b j a) (span A b j a)

def volume (b j a : ℕ) := (localSlab A b j a).val.card

def position (b j a : ℕ) := beginAt A (direction (w b)) j (mark A b j a)

theorem position_next (b j a : ℕ) :
    position A b j a + volume A b j a = position A b j (a+1) := by
  unfold position beginAt
  rw [Nat.add_assoc]
  apply congrArg (offset .horizontal A.val (first j) + ·)
  have h := slice_card (direction (w b) j) (mark A b j a) (span A b j a) (block A j)
  rw [advance] at h
  exact h

theorem volume_le (b j a : ℕ) : volume A b j a ≤ u b := by
  have h := position_next A b j a
  unfold position beginAt at h
  have hf : cumulative A (w b) j (mark A b j (a+1)) ≤
      cumulative A (w b) j (mark A b j a) + u b := Packing.fits _ _ _ _
  unfold cumulative at hf
  omega

theorem position_start (b j : ℕ) :
    position A b j 0 = offset .horizontal A.val (first j) := by
  simp [position,beginAt,mark,Packing.cut,offset]

theorem position_end (sch : Schedule b) (fit : n ≤ w b) (j : ℕ) :
    position A b j (count b) = position A b (j+1) 0 := by
  rw [position_start,position,count,marks_all A sch fit]
  unfold beginAt
  rw [block_full A fit,block_size]

theorem position_full (sch : Schedule b) (fit : n ≤ w b) :
    position A b (t b) 0 = n := by
  rw [position_start]
  apply band_end A fit
  have hw : 0 < b := by have := sch.w_pos; have := sch.half; omega
  have h := Layout.ceilLog_cover (2*b)
  rw [Layout.t_eq hw,Nat.add_comm 1,pow_succ]
  have := sch.half
  omega

theorem public_sum (sch : Schedule b) (fit : n ≤ w b) :
    (∑ j ∈ Finset.range (t b), ∑ a ∈ Finset.range (count b), volume A b j a) = n := by
  have slabs (j k : ℕ) :
      position A b j 0 + ∑ a ∈ Finset.range k, volume A b j a = position A b j k := by
    induction k with
    | zero => simp
    | succ k ih => rw [Finset.sum_range_succ,← Nat.add_assoc,ih,position_next]
  have bands (k : ℕ) :
      (∑ j ∈ Finset.range k, ∑ a ∈ Finset.range (count b), volume A b j a) =
        position A b k 0 := by
    induction k with
    | zero => simp [position_start,first,offset]
    | succ k ih => rw [Finset.sum_range_succ,ih,slabs,position_end A sch fit]
  exact (bands _).trans (position_full A sch fit)

def index (b : ℕ) := chunk A (direction (w b)) (t b)

def carrier (b : ℕ) (j : Fin (t b)) (a : Fin (count b)) :
    Band (localSlab A b j a) A :=
  slab A (direction (w b)) j (mark A b j a) (span A b j a) j.isLt

theorem carrier_index (j : Fin (t b)) (a : Fin (count b)) :
    (carrier A b j a).fill (seed (direction (w b) j) (localSlab A b j a)) = index A b :=
  slab_reference _ _ _ _ _ _

theorem carrier_pos (j : Fin (t b)) (a : Fin (count b)) (i : Fin (volume A b j a)) :
    ((carrier A b j a).slot i).val = position A b j a + i.val :=
  (carrier A b j a).pos i

end Fourier.Contents.Reading
