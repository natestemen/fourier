import Fourier.SeedBanks

/-!
# The signed preparation on superpositions of full key registers

Only the analytical comparison drops bad keys. The displayed circuit
is a unitary on every binary string, including invalid inputs.
-/

noncomputable section
open scoped Classical
namespace Fourier.CliffordT.Antisym
open Boolean.Arithmetic.Transfer Exterior Exterior.Seed
variable {h w : ℕ} {α : Type} [LinearOrder α] (e : α ↪o Codeword w)

def source (h : ℕ) :
    (Labels h w × Basis α (2^h)) ↪ Bits (wires h w) where
  toFun x := first x.1 (e ∘ Exterior.word x.2)
  inj' _ _ eq :=
    Prod.ext (first_inj eq).1 (words_inj (coded_inj e (first_inj eq).2))

def image (h : ℕ) :
    (Basis (Codeword w) (2^h) × (Fin (2^h) → α)) ↪ Bits (wires h w) where
  toFun x := second (e ∘ x.2) (Exterior.word x.1)
  inj' _ _ eq :=
    Prod.ext (words_inj (second_inj eq).2) (coded_inj e (second_inj eq).1)

theorem good_column (S : Basis (Codeword w) (2^h)) (P : Basis α (2^h))
    (σ : Equiv.Perm (Fin (2^h))) :
    eval (circuit h w) (EuclideanSpace.basisFun _ ℂ (source e h (reorder S σ,P))) =
      phase σ • EuclideanSpace.basisFun _ ℂ (image e h (S,reorder P σ)) := by
  have z := signed_transfer (sorted (OrderIso.refl (Codeword w)).toOrderEmbedding S) (sorted e P) σ
    (le_refl (2^h))
  unfold before after at z
  simp only [sorted_rows] at z
  exact z

variable [Fintype α]

theorem good_vector (x : Space (Basis α (2^h))) :
    eval (circuit h w) (Code.encode (source e h) (distinct (2^h) (2^w) x)) =
      Code.encode (image e h) (prepared (2^w) x) := by
  refine gather ((eval (circuit h w)).toLinearEquiv.toLinearMap.comp
      (Code.encode (source e h)).toLinearMap) (Code.encode (image e h)).toLinearMap ?_ x
  intro S P σ
  change eval (circuit h w) (Code.encode (source e h) (EuclideanSpace.basisFun _ ℂ _)) =
    _ • Code.encode (image e h) (EuclideanSpace.basisFun _ ℂ _)
  rw [Code.basis,Code.basis,good_column]

theorem transfer_error {p : ℕ} (fit : 2*h + 2*p ≤ w) (x : Space (Basis α (2^h))) :
    dist (eval (circuit h w) (Code.encode (source e h) (uniform (2^h) (2^w) x)))
      (Code.encode (image e h) (prepared (2^w) x)) ≤ ((2:ℝ)^p)⁻¹ * ‖x‖ := by
  rw [← good_vector, (eval _).isometry.dist_eq, (Code.encode _).isometry.dist_eq]
  exact collision_error le_rfl fit x

end Fourier.CliffordT.Antisym
