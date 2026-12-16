import Fourier.BatchUnitary

/-!
# Iterating physical layers on a common data code

All exact matrix products are one-lane products, conditional on the
retained data. Each approximate layer is charged once for its full list
of physical gates. Every intermediate state uses the same clean code.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT

variable {α ι T : Type} [Fintype α] [Fintype T] [LinearOrder α] {k q : ℕ}
  (M : ι → T → Matrix α α ℂ)

def chain : List ι → T → Matrix α α ℂ
  | [], _ => 1
  | i::l, t => M i t * chain l t

omit [Fintype T] in
theorem chain_columns (hu : ∀ i t, (M i t)ᴴ * M i t = 1) (l : List ι) (t : T) :
    (chain M l t)ᴴ * chain M l t = 1 := by
  induction l with
  | nil => simp [chain]
  | cons i l ih =>
    rw [chain,Matrix.conjTranspose_mul,Matrix.mul_assoc,← Matrix.mul_assoc (M i t)ᴴ,
      hu,Matrix.one_mul,ih]

variable (I : Port T k q α) (G : ι → Circuit q) {ε : ℝ} {P : ℕ}

theorem rollout (hu : ∀ i t, (M i t)ᴴ * M i t = 1)
    (he : ∀ i z, dist (eval (G i) (I z)) (I (mix (M i) z)) ≤ ε*‖z‖)
    (l : List ι) (z : Block T k α) :
    dist (eval (Digit.flatten G l) (I z)) (I (mix (chain M l) z)) ≤
      l.length * ε * ‖z‖ := by
  induction l with
  | nil =>
    have e : mix (chain M []) z = z := identity z
    simp [e,Digit.flatten]
  | cons i l ih =>
    have e : mix (chain M (i::l)) z = mix (M i) (mix (chain M l) z) :=
      mix_mul _ _ _
    rw [e,Digit.flatten,eval_append,List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,
      one_mul,add_mul]
    refine (dist_triangle _ (eval (G i) (I (mix (chain M l) z))) _).trans ?_
    rw [(eval (G i)).isometry.dist_eq]
    have t := he i (mix (chain M l) z)
    rw [mix_norm (chain_columns M hu l)] at t
    exact add_le_add ih t

theorem flatten_price (h : ∀ i, (G i).length ≤ P) (l : List ι) :
    (Digit.flatten G l).length ≤ l.length*P := by
  induction l with
  | nil => simp [Digit.flatten]
  | cons i l ih =>
    rw [Digit.flatten,List.length_append,List.length_cons,Nat.add_mul,Nat.one_mul]
    exact Nat.add_le_add ih (h i)

end Fourier.Exterior.Batch
