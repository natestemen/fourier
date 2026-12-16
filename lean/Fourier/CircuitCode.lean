import Fourier.SignalSource

/-!
# Encoding basis addresses on the physical bit tape

An injective logical code gives a clean subspace of the full tape.
No unitary preprocessing is hidden in this interface. The encoding
maps a basis state to the specified bit string with coefficient one,
and every unused string has amplitude zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.CliffordT.Code
open Fmm

variable {A : Type} [Fintype A] {q : ℕ} (c : A ↪ Bits q)

def entries : Matrix (Bits q) A ℂ := Matrix.of fun b i => if b = c i then 1 else 0

omit [Fintype A] in
theorem columns : (entries c)ᴴ * entries c = 1 := by
  ext i j
  simp [entries,Matrix.mul_apply,Matrix.conjTranspose_apply,apply_ite star,eq_comm,
    Matrix.one_apply,c.injective.eq_iff]

def encode : EuclideanSpace ℂ A →ₗᵢ[ℂ] State q := iso _ (columns c)

theorem present (x : EuclideanSpace ℂ A) (i : A) : encode c x (c i) = x i := by
  change (entries c *ᵥ x.ofLp) _ = _
  simp [Matrix.mulVec,dotProduct,entries,c.injective.eq_iff,ite_mul]

theorem outside (x : EuclideanSpace ℂ A) (b : Bits q) (off : b ∉ Set.range c) :
    encode c x b = 0 := by
  change (entries c *ᵥ x.ofLp) _ = _
  rw [Matrix.mulVec,dotProduct]
  apply Finset.sum_eq_zero
  intro i _
  have e : b ≠ c i := fun eq => off ⟨i,eq.symm⟩
  simp [entries,e]

theorem basis (i : A) :
    encode c (EuclideanSpace.basisFun A ℂ i) = EuclideanSpace.basisFun (Bits q) ℂ (c i) := by
  ext b
  by_cases ok : b ∈ Set.range c
  · obtain ⟨j,rfl⟩ := ok
    rw [present]
    simp [EuclideanSpace.basisFun_apply,PiLp.single_apply,c.injective.eq_iff]
  · have e : b ≠ c i := fun eq => ok ⟨i,eq.symm⟩
    rw [outside _ _ _ ok]
    simp [EuclideanSpace.basisFun_apply,e]

end Fourier.CliffordT.Code
