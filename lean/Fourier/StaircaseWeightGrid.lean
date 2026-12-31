import Fourier.StaircaseWeightArea

/-!
# Linear number of run-pair events for the entire Fourier call

There are at most 2M+1 public blocks per axis, including the last one.
This count allows empty blocks and variable sizes on both axes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading Finset

def slots (b : ℕ) := b / (b/M) + 1

theorem slots_le {b : ℕ} (big : M ≤ b) : slots b ≤ 2*M+1 := by
  have hw : 0 < b / M := Nat.div_pos big (by decide)
  have h := Nat.lt_mul_div_succ b (by decide : 0 < M)
  have half : (b/M + 1) * M ≤ (2*M) * (b/M) := by
    rw [mul_comm (2*M),← mul_assoc]
    exact Nat.mul_le_mul_right M (by omega)
  rw [mul_comm] at h
  have h' := Nat.div_mul_le_self b (b/M)
  exact Nat.add_le_add_right (Nat.le_of_mul_le_mul_right (h'.trans (h.le.trans half)) hw) _

theorem slots_width (b : ℕ) : slots b * (b/M) ≤ 2*b := by
  rw [slots,Nat.succ_mul]
  have := Nat.div_le_self b M
  have := Nat.div_mul_le_self b (b/M)
  omega

variable {b : ℕ} {x y : Fin (slots b) → ℕ}
    (X : ∀ i, Shape (x i)) (Y : ∀ j, Shape (y j))

/-- Each block pair supplies the actual crossings from both regions. -/
def gridEvents :=
  univ.sigma fun i => univ.sigma fun j => crossings (X i) (Y j) (ranks (b/M))

theorem grid_count (big : M ≤ b)
    (fx : ∀ i, x i ≤ b / M) (fy : ∀ j, y j ≤ b / M) :
    (gridEvents X Y).card ≤ 12 * (2*M + 1) * b := by
  simp only [gridEvents,card_sigma]
  calc
    _ ≤ ∑ _i : Fin (slots b), ∑ _j : Fin (slots b), 6*(b/M) := by
      refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
      apply (crossing_count _ _ _).trans
      have := fx i
      have := fy j
      omega
    _ = 6 * slots b * (slots b * (b/M)) := by
      simp only [sum_const,card_univ,Fintype.card_fin,smul_eq_mul]
      ring
    _ ≤ 6 * (2*M+1) * (2*b) := Nat.mul_le_mul
      (Nat.mul_le_mul_left _ (slots_le big)) (slots_width _)
    _ = _ := by ring

end Fourier.Staircase.Bands
