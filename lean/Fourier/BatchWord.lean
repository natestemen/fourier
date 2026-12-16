import Fourier.BatchAction

/-!
# Physical words for simultaneous lane operations

A word can use all wires jointly. Its specification is tested only at
the given clean interface, on every superposition. Reversing a word
with a square unitary reference uses the same error, even if its
physical output has leaked out of the interface.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT
variable {α β γ T : Type} [Fintype α] [Fintype β] [Fintype γ] [Fintype T]
  [LinearOrder α] [LinearOrder β] [LinearOrder γ] {k q : ℕ}

abbrev Port (T : Type) (k q : ℕ) (α : Type) [Fintype T] [Fintype α] :=
  Block T k α →ₗᵢ[ℂ] State q

def Runs (I : Port T k q α) (O : Port T k q β) (G : Circuit q) (M : Matrix β α ℂ)
    (ε : ℝ) : Prop :=
  ∀ z, dist (eval G (I z)) (O (action M z)) ≤ ε*‖z‖

variable {I : Port T k q α} {O : Port T k q β} {J : Port T k q γ}
    {G H : Circuit q} {U : Matrix β α ℂ} {V : Matrix γ β ℂ} {ε δ : ℝ}

theorem empty (I : Port T k q α) : Runs I I [] 1 0 := by
  intro z
  simp [identity]

omit [LinearOrder γ] in
theorem Runs.thenDo (g : Runs I O G U ε) (h : Runs O J H V δ) (hu : Uᴴ * U = 1) :
    Runs I J (G ++ H) (V * U) (ε+δ) := by
  intro z
  rw [eval_append,compose,add_mul]
  refine (dist_triangle _ (eval H (O (action U z))) _).trans ?_
  rw [(eval H).isometry.dist_eq]
  exact add_le_add (g z) (by simpa only [norm hu] using h (action U z))

theorem Runs.back (g : Runs I O G U ε) (hu : U * Uᴴ = 1) :
    Runs O I (reverse G) Uᴴ ε := by
  intro z
  rw [eval_reverse,← (eval G).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply,dist_comm]
  have t := g (action Uᴴ z)
  have a : (Uᴴ)ᴴ * Uᴴ = 1 := by rw [Matrix.conjTranspose_conjTranspose,hu]
  rw [← compose,hu,identity,norm a] at t
  exact t

theorem Runs.compare {V : Matrix β α ℂ} (g : Runs I O G U ε)
    (hu : Uᴴ * U = 1) (hv : Vᴴ * V = 1) (hδ : 0 ≤ δ)
    (e : ∀ x : Space α, dist (U.toEuclideanLin x) (V.toEuclideanLin x) ≤ δ*‖x‖) :
    Runs I O G V (ε + k*δ) := by
  intro z
  rw [add_mul]
  refine (dist_triangle _ (O (action U z)) _).trans (add_le_add (g z) ?_)
  rw [O.isometry.dist_eq]
  exact error hu hv hδ e z

omit [LinearOrder β] in
theorem Runs.weaken (g : Runs I O G U ε) (h : ε ≤ δ) : Runs I O G U δ :=
  fun z => (g z).trans (mul_le_mul_of_nonneg_right h (norm_nonneg _))

end Fourier.Exterior.Batch
