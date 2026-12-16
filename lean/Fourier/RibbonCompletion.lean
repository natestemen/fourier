import Fourier.RibbonOrdinary

/-!
# Completing the spectator products

The completed products on one side depend only on that midpoint and
the fixed ends. The same selected cross product occurs on both sides.
Mandatory coordinates of this product separate as well.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Finset

variable (K R S B : YoungDiagram) (N : ℕ)

def upperFactor :=
  ∏ i ∈ active S B, (∏ j ∈ range N, separation K B i j) /
    rightList B S N (distance ((high B i : ℝ) - 1))

def lowerFactor :=
  ∏ j ∈ active K R, (∏ i ∈ range (N+1), separation K B i j) /
    leftList K R N (distance (low K j))

theorem upper_pos : 0 < upperFactor K S B N :=
  prod_pos fun _ _ => div_pos (prod_pos fun _ _ => distance_pos _ _)
    (prod_pos fun _ _ => distance_pos _ _)

theorem lower_pos : 0 < lowerFactor K R B N :=
  prod_pos fun _ _ => div_pos (prod_pos fun _ _ => distance_pos _ _)
    (prod_pos fun _ _ => distance_pos _ _)

theorem complete_upper (bd : R.card ≤ N) :
    (∏ i ∈ active S B, spectator K R S B N ((high B i : ℝ)-1)) *
      pairs (active S B) (active K R) (separation K B) = upperFactor K S B N := by
  have sub : active K R ⊆ range N := (filter_subset _ _).trans (range_mono bd)
  rw [pairs,← prod_mul_distrib]
  refine prod_congr rfl fun i _ => ?_
  rw [spectator,div_mul_eq_mul_div,leftList]
  simp_rw [distance_shift]
  rw [← prod_sdiff sub (f := separation K B i)]
  rfl

theorem complete_lower (bd : B.card ≤ N+1) :
    (∏ j ∈ active K R, (spectator K R S B N (low K j))⁻¹) *
      pairs (active S B) (active K R) (separation K B) = lowerFactor K R B N := by
  have sub : active S B ⊆ range (N+1) := (filter_subset _ _).trans (range_mono bd)
  rw [pairs,prod_comm (s := active S B),← prod_mul_distrib]
  refine prod_congr rfl fun j _ => ?_
  rw [spectator,inv_div,div_mul_eq_mul_div,rightList]
  simp_rw [distance_comm (low K j)]
  rw [← prod_sdiff sub (f := fun i => separation K B i j)]
  rfl

theorem complete (bd : R.card ≤ N) (up : B.card ≤ N+1) :
    fullMagnitude K R S B N * (pairs (active S B) (active K R) (separation K B))^2 =
      upperFactor K S B N * lowerFactor K R B N := by
  rw [fullMagnitude,sq,mul_mul_mul_comm,complete_upper K R S B N bd,complete_lower K R S B N up]

def inputFixed (f : ℕ → ℕ → ℝ) :=
  pairs ((links K B).image Nat.succ) (active K R \ links K B) f

def outputFixed (f : ℕ → ℕ → ℝ) :=
  pairs (active S B) (links K B) f

def variablePairs (f : ℕ → ℕ → ℝ) :=
  pairs (active S B \ (links K B).image Nat.succ) (active K R \ links K B) f

theorem split_pairs (v : Vertical K R) (w : Horizontal K S)
    (a : Horizontal R B) (b : Vertical S B) (f : ℕ → ℕ → ℝ) :
    pairs (active S B) (active K R) f =
      outputFixed K S B f * inputFixed K R B f * variablePairs K R S B f := by
  have lp : links K B ⊆ active K R := (firstRows v a).property.2.1
  have lq : (links K B).image Nat.succ ⊆ active S B := (lastRows w b).property.2.1
  unfold outputFixed inputFixed variablePairs pairs
  rw [mul_assoc,mul_comm (∏ i ∈ (links K B).image Nat.succ, _),prod_sdiff lq,
    mul_comm,← prod_mul_distrib]
  exact (prod_congr rfl fun i _ => prod_sdiff lp).symm

theorem pairs_pos (Q P : Finset ℕ) : 0 < pairs Q P (separation K B) :=
  prod_pos fun _ _ => prod_pos fun _ _ => distance_pos _ _

theorem pairs_sq (Q P : Finset ℕ) : (pairs Q P (comparison K B))^2 = 1 := by
  simp only [pairs,← prod_pow]
  exact prod_eq_one fun _ _ => prod_eq_one fun _ _ => by unfold comparison; split <;> norm_num

end Fourier.DiagramWindow.Ribbon
