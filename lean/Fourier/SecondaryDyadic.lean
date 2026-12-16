import Fourier.SecondaryProgram
import Fourier.ReadingCaps

/-!
# Two independently rounded active lists

The slot widths are the actual numbers of boxes in complete dyadic
row bands of the saved chunk shapes. Each panel starts its own chunk
counter. The final short chunk of one panel never takes boxes from
the other panel, and all later zero slots remain in the same order.
-/

noncomputable section
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents Layout
variable {N b v s j : ℕ}

def sideSize (P : Plan N) (d : Bool) := if d then P.y else P.x

def size (n v c : ℕ) := min v (n - c*v)

theorem next (n v c : ℕ) : min n (c*v) + size n v c = min n ((c+1)*v) := by
  unfold size
  rw [Nat.succ_mul]
  omega

abbrev Shapes (P : Plan N) (v j : ℕ) :=
  ∀ (d : Bool) (c : Fin j), Shape (size (sideSize P d) v c.val)

variable {P : Plan N} (A : Shapes P v j)

def volume (a : Slot) :=
  if h : a.chunk < j then (Reading.block (A a.side ⟨a.chunk,h⟩) a.band).card else 0

theorem volume_bound (a : Slot) : volume A a ≤ v := by
  unfold volume
  split
  next h =>
    exact (Reading.slice_le _ _ _ _).trans
      ((A a.side ⟨a.chunk,h⟩).property.trans_le (min_le_left _ _))
  · exact Nat.zero_le _

theorem band_offset (d : Bool) {c : ℕ} (hc : c < j) (s : ℕ) :
    width (volume A) (row d c (List.range s)) =
      Reading.offset .horizontal (A d ⟨c,hc⟩).val (Reading.first s) := by
  induction s with
  | zero => simp [row,Reading.first,Reading.offset]
  | succ s ih =>
    rw [List.range_succ,show row d c (List.range s ++ [s]) =
      row d c (List.range s) ++ [⟨d,c,s⟩] by simp [row],
      width_append,ih,width_cons,width_nil,Nat.add_zero,volume,dif_pos hc]
    exact Reading.block_size _ _

theorem side_width (stop : v < 2^s) (d : Bool) {m : ℕ} (hm : m ≤ j) :
    width (volume A) (slots d s m) = min (sideSize P d) (m*v) := by
  induction m with
  | zero => simp [slots,rows]
  | succ m ih =>
    have c : width (volume A) (row d m (List.range s)) = size (sideSize P d) v m :=
      (band_offset A d hm s).trans (Reading.band_end _ (min_le_left _ _) stop)
    have split : slots d s (m+1) = slots d s m ++ row d m (List.range s) := by
      simp [slots,rows,List.range_succ]
    rw [split,width_append,ih (by omega),c,next]

theorem covers (stop : v < 2^s) (x : P.x ≤ v*j) (y : P.y ≤ v*j) :
    Covers P s j (volume A) := by
  rw [Nat.mul_comm] at x y
  exact ⟨(side_width A stop false le_rfl).trans (min_eq_left x),
    (side_width A stop true le_rfl).trans (min_eq_left y)⟩

theorem stop (sch : Schedule b) : u b < 2^t b := by
  have half := sch.half
  have pos := sch.w_pos
  have small := sch.small
  have high := (log_bin (b := b) (by omega)).2
  have p := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.sub_le (t b) 1)
  omega

theorem layout (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (a : Shapes P (u b) (J (t b))) : Covers P (t b) (J (t b)) (volume a) :=
  covers a (stop sch) (x.trans sch.cover) (y.trans sch.cover)

theorem layout_exact (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (a : Shapes P (u b) (J (t b))) :
    (program P (t b) (J (t b)) (volume a)).perm = P.perm :=
  (layout sch x y a).exact

end Fourier.Secondary
