import Fourier.StaircaseExchangeMixedMerge
import Fourier.StaircaseExchangeCutBudget

/-!
# Summing the mixed cells over the entire exchange

A one-chunk insertion is charged against each chunk already present.
Reversal preserves the grid size of each job. Consequently the two
collections, the two opposite strict merges and the central ties fit
one common quadratic count of block pairs. Each pair costs linear
work in the block capacity.
-/

namespace Fourier.Staircase.Exchange.Mixed
open Contents Secondary
open Young.Cut.Panel (Plan)

variable {N v j z s k b m : ℕ} {P : Plan N} {A : Shapes P v j} {bs : List Bin}

private theorem insertion {a c t : ℕ} (old : 2*a + k*t*v ≤ k*t*t*v)
    (new : c ≤ k*t*v) : 2*(a+c) + k*(t+1)*v ≤ k*(t+1)*(t+1)*v := by
  calc
    _ = 2*a + k*t*v + 2*c + k*v := by ring
    _ ≤ k*t*t*v + 2*(k*t*v) + k*v :=
      Nat.add_le_add_right (Nat.add_le_add old (Nat.mul_le_mul_left _ new)) _
    _ = _ := by ring

theorem prepend_cost (h : Charge A z bs k) (d : Bool) (cs : List ℕ) :
    2*cost A z (prepend d bs cs) + k*cs.length*v ≤ k*cs.length*cs.length*v := by
  induction cs with
  | nil => simp [prepend,cost]
  | cons c cs ih =>
    rw [prepend,cost_append,cost_shift,List.length_cons]
    exact insertion ih (by simpa using (h d d [c] cs).1)

theorem appendFrom_cost (h : Charge A z bs k) (d : Bool) (cs : List ℕ) :
    2*cost A z (appendFrom d bs cs) + k*cs.length*v ≤ k*cs.length*cs.length*v := by
  induction cs with
  | nil => simp [appendFrom,cost]
  | cons c cs ih =>
    rw [appendFrom,cost_append,List.length_cons]
    exact insertion ih (by simpa using (h d d cs.reverse [c]).1)

theorem collect_cost (h : Charge A z bs k) (d : Bool) (cs : List ℕ) :
    cost A z (collect d bs cs) ≤ k*cs.length*cs.length*v := by
  have left := appendFrom_cost h d cs.reverse
  have right := prepend_cost h (!d) cs
  rw [List.length_reverse] at left
  rw [collect,cost_append,cost_shift]
  omega

theorem center_cost (h : Charge A z bs k) (cs : List ℕ) :
    cost A z (center (groups false cs) (groups true cs) bs) ≤
      (2*k+2)*cs.length*cs.length*v := by
  rw [center,cost_append,cost_append,cost_back]
  obtain ⟨a,d⟩ := h false true cs cs
  apply (Nat.add_le_add (Nat.add_le_add a d) (h true false cs cs).1).trans
  exact le_of_eq (by ring)

theorem sweep_cost (h : Charge A z bs k) :
    cost A z (sweep bs j) ≤ (4*k+2)*j*j*v := by
  dsimp only [sweep]
  rw [cost_append,cost_append,cost_back]
  apply (Nat.add_le_add (Nat.add_le_add (collect_cost h false _) (center_cost h _))
    (collect_cost h true _)).trans
  rw [List.length_range]
  exact le_of_eq (by ring)

theorem chunk_count (big : M ≤ b) : chunks b ≤ 2*M := by
  have hm : 0 < M := by decide
  have hv := block_pos big
  rw [chunks]
  apply (Nat.div_lt_iff_lt_mul hv).mpr
  calc
    _ < M*(blockWidth b+1) := Nat.lt_mul_div_succ b hm
    _ ≤ M*(2*blockWidth b) := Nat.mul_le_mul_left _ (by omega)
    _ = _ := by ring

theorem block_pairs (big : M ≤ b) : chunks b * chunks b * blockWidth b ≤ 4*M*b := by
  have size : chunks b * blockWidth b ≤ 2*b := by
    rw [chunks,Nat.succ_mul]
    have := Nat.div_mul_le_self b (blockWidth b)
    have : blockWidth b ≤ b := Nat.div_le_self _ _
    omega
  rw [Nat.mul_assoc]
  exact (Nat.mul_le_mul (chunk_count big) size).trans_eq (by ring)

noncomputable def primaryCost (A : Shapes P (blockWidth b) (chunks b)) (m : ℕ) :=
  cost A (Primary.cutWidth b m)
    (sweep (primary (blockWidth b) (Primary.cutWidth b m) (bands b)) (chunks b))

def activeCost (A : Shapes P (blockWidth b) (chunks b)) :=
  cost A 0 (sweep (secondary (bands b)) (chunks b))

theorem primary_cost (big : M ≤ b) (wide : b ≤ m) (A : Shapes P (blockWidth b) (chunks b)) :
    primaryCost A m ≤ 376*M*b := by
  apply (sweep_cost (primary_charge A (cut_positive big wide) (bin_separation big wide).le
    (bands b))).trans
  rw [show (4*23+2)*chunks b*chunks b*blockWidth b =
    94*(chunks b*chunks b*blockWidth b) by ring]
  exact (Nat.mul_le_mul_left _ (block_pairs big)).trans_eq (by ring)

theorem active_cost (big : M ≤ b) (A : Shapes P (blockWidth b) (chunks b)) :
    activeCost A ≤ 40*M*b := by
  apply (sweep_cost (ordinary_charge A (bands b))).trans
  rw [show (4*2+2)*chunks b*chunks b*blockWidth b =
    10*(chunks b*chunks b*blockWidth b) by ring]
  exact (Nat.mul_le_mul_left _ (block_pairs big)).trans_eq (by ring)

theorem all_mixed {n₁ n₂ : ℕ} {P₁ : Plan n₁} {P₂ : Plan n₂}
    (big : M ≤ b) (wide : b ≤ m) (A : Shapes P (blockWidth b) (chunks b))
    (B : Shapes P₁ (blockWidth b) (chunks b)) (C : Shapes P₂ (blockWidth b) (chunks b)) :
    primaryCost A m + activeCost B + activeCost C ≤ 456*M*b := by
  apply (Nat.add_le_add (Nat.add_le_add (primary_cost big wide A) (active_cost big B))
    (active_cost big C)).trans
  exact le_of_eq (by ring)

end Fourier.Staircase.Exchange.Mixed
