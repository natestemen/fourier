import Fourier.SingletonCommute

/-!
# Reading and renaming the live matching

On a geometric singleton seam a move of the deletion mask is equivalent
to renameRows every matching bit. This includes rows with no pending hit
and columns whose domain index is already processed.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Contents Young Strip

variable {N n j i t : ℕ} {s : Orientation}

def renameRows (p : GroupN N) : ℕ ≃ ℕ where
  toFun := image p
  invFun := image p⁻¹
  left_inv := by
    intro i
    rw [← image_mul,inv_mul_cancel,image]
    split <;> rfl
  right_inv := by
    intro i
    rw [← image_mul,mul_inv_cancel,image]
    split <;> rfl

theorem image_bounded (p : GroupN N) (i : ℕ) : image p i < N ↔ i < N := by
  rw [image]
  split
  · exact iff_of_true (Fin.isLt _) ‹_›
  · rfl

theorem image_fixed {p : GroupN N} {a b : ℕ} (hp : Supported p a b)
    (hi : i < a ∨ b ≤ i) : image p i = i := by
  rw [image]
  split
  · rw [hp _ hi]
  · rfl

variable (hj : j ≤ n) (X Y : State s n j)

theorem mask_eq (e : X.bits = Y.bits) : mask hj X = mask hj Y := by
  have h := encoded_delta Y hj (mask hj X,word Y)
  change future (signs s n) hj Y (mask hj X) * seamWave Y (word Y) = _ at h
  rw [← future_eq (signs s n) hj e,mask_at,wave_at,mul_one] at h
  split at h
  · rename_i eq
    exact congrArg Prod.fst eq
  · exact (one_ne_zero h).elim

theorem booked_iff (i t : ℕ) :
    booked X.bits (i,t) = 1 ↔
      j ≤ t ∧ t < n ∧ image (Young.Cut.base (mask hj X)) t = i := by
  have hn : image (Young.Cut.base (mask hj X)) t < n ↔ t < n := by
    have he := image_bounded (Young.Cut.base (mask hj X)) t
    have := total_rank s hj
    omega
  rw [booked]
  split
  · rename_i h
    have e : i < n ∧ j ≤ t ∧ t < n := remaining_mem.mp h
    simp only [ite_eq_left_iff,zero_ne_one,imp_false,not_not,marked_mask hj X,
      e.2.1,e.2.2,true_and]
  · rename_i h
    have ne : ¬ (i < n ∧ j ≤ t ∧ t < n) := fun e => h (remaining_mem.mpr e)
    omega

theorem bit_eq {cs : List RectangleSchedule.Cell} (T U : BitTable cs)
    (e : ∀ i t, booked T (i,t) = 1 ↔ booked U (i,t) = 1) : T = U := by
  funext u
  obtain ⟨⟨i,t⟩,hu⟩ := u
  have h := e i t
  rw [booked,booked,dif_pos hu,dif_pos hu] at h
  split_ifs at h <;> simp_all

theorem booked_move {p : GroupN (Total s n j)}
    (h : mask hj Y = Young.Cut.move p (mask hj X)) (i t : ℕ) :
    booked X.bits (i,t) = booked Y.bits (image p i,t) := by
  have e : booked X.bits (i,t) = 1 ↔ booked Y.bits (image p i,t) = 1 := by
    rw [booked_iff hj,booked_iff hj]
    apply and_congr_right
    intro lo
    apply and_congr_right
    intro hi
    let u : Fin (Total s n j) := ⟨t,hi.trans_eq (total_rank s hj).symm⟩
    have earlier : (grid s).rank j ≤ u.val := (rank_eq s j).le.trans lo
    rw [h,show t = u.val from rfl,image_at,image_at,Young.Cut.move_pending p _ _ earlier]
    rw [← image_at p]
    exact (renameRows p).injective.eq_iff.symm
  have bound {cs : List RectangleSchedule.Cell} (T : BitTable cs) (u : RectangleSchedule.Cell) :
      booked T u ≤ 1 := by unfold booked; split_ifs <;> omega
  have hx := bound X.bits (i,t)
  have hy := bound Y.bits (image p i,t)
  omega

theorem moved_iff {p : GroupN (Total s n j)} :
    (∀ i t, booked X.bits (i,t) = booked Y.bits (image p i,t)) ↔
      mask hj Y = Young.Cut.move p (mask hj X) := by
  refine ⟨fun h => ?_,fun e => booked_move hj X Y e⟩
  obtain ⟨Z,hz⟩ := (coordinates s hj).surjective (Young.Cut.move p (mask hj X),word Y)
  have hm : mask hj Z = Young.Cut.move p (mask hj X) := congrArg Prod.fst hz
  refine (mask_eq hj Y Z (bit_eq _ _ ?_)).trans hm
  intro i t
  obtain ⟨l,rfl⟩ := (renameRows p).surjective i
  change booked Y.bits (image p l,t) = 1 ↔ booked Z.bits (image p l,t) = 1
  rw [← h,← booked_move hj X Z hm]

end Fourier.RectangleSchedule.UnitGrid
