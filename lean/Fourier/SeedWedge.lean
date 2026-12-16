import Fourier.SeedError

/-!
# The sorted spectator and the exterior preparation

Each collision-free seed has a unique sorted set and a permutation.
After the signed transfer the full good vector factors, even with
arbitrary interference between the input subsets. Its spectator is
independent of the data alphabet and need never be prepared alone.
-/

noncomputable section
open scoped Classical
namespace Fourier.Exterior.Seed
open Equiv
variable {α : Type} [LinearOrder α] [Fintype α] {k M : ℕ}

def samples (α : Type) [LinearOrder α] (k : ℕ) :
    Basis α k × Perm (Fin k) ≃ {v : Fin k → α // Function.Injective v} := by
  refine Equiv.ofBijective (fun z => ⟨reorder z.1 z.2,reorder_injective _ _⟩) ⟨?_,?_⟩
  · rintro ⟨P,σ⟩ ⟨Q,τ⟩ eq
    obtain ⟨rfl,rfl⟩ := (reorder_eq_iff P Q σ τ).mp (congrArg Subtype.val eq)
    rfl
  · intro v
    obtain ⟨P,σ,eq⟩ := exists_reorder v.val v.property
    exact ⟨(P,σ),Subtype.ext eq.symm⟩

variable {D : Type} [AddCommMonoid D] [Module ℂ D]

omit [Module ℂ D] in
theorem sum_good (f : (Fin k → α) → D) (bad : ∀ a, ¬ Function.Injective a → f a = 0) :
    ∑ i, f i = ∑ P : Basis α k, ∑ σ : Perm (Fin k), f (reorder P σ) := by
  rw [← Fintype.sum_subtype_add_sum_subtype (fun a : Fin k → α => Function.Injective a),
    Finset.sum_eq_zero (s := (Finset.univ : Finset {a : Fin k → α // ¬ Function.Injective a}))
      (fun a _ => bad a.val a.property),add_zero,← Equiv.sum_comp (samples α k),Fintype.sum_prod_type]
  rfl

def spectator {ι : Type} [Fintype ι] (k M : ℕ) (x : Space ι) :
    Space (Basis (Fin M) k × ι) :=
  WithLp.toLp 2 fun a => ((weight k M : ℂ) / amplitude k) * x a.2

def prepared (M : ℕ) (x : Space (Basis α k)) :=
  spectator k M ((wedge α k).toEuclideanLin x)

theorem prepared_at (x : Space (Basis α k)) (S : Basis (Fin M) k)
    (P : Basis α k) (σ : Perm (Fin k)) :
    prepared M x (S,reorder P σ) = ((weight k M : ℂ)*x P)*phase σ := by
  have ne : (amplitude k : ℂ) ≠ 0 := by
    have a : 0 < (amplitude k : ℝ) := by unfold amplitude; positivity
    exact_mod_cast a.ne'
  change ((weight k M : ℂ) / amplitude k)*((wedge α k).mulVec x.ofLp (reorder P σ)) = _
  simp only [Matrix.mulVec,dotProduct,wedge_at,ite_mul,zero_mul,Finset.sum_ite_eq,
    Finset.mem_univ,↓reduceIte]
  field_simp

theorem prepared_bad (x : Space (Basis α k)) (S : Basis (Fin M) k)
    (v : Fin k → α) (hv : ¬Function.Injective v) : prepared M x (S,v) = 0 := by
  change ((weight k M : ℂ) / amplitude k)*((wedge α k).mulVec x.ofLp v) = _
  simp [Matrix.mulVec,dotProduct,wedge_repeated hv]

theorem gather (T : Space (Keys k M × Basis α k) →ₗ[ℂ] D)
    (V : Space (Basis (Fin M) k × (Fin k → α)) →ₗ[ℂ] D)
    (column : ∀ (S : Basis (Fin M) k) (P : Basis α k) (σ : Perm (Fin k)),
      T (EuclideanSpace.basisFun _ ℂ (reorder S σ,P)) =
        phase σ • V (EuclideanSpace.basisFun _ ℂ (S,reorder P σ)))
    (x : Space (Basis α k)) :
    T (distinct k M x) = V (prepared M x) := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr (distinct k M x),
    ← (EuclideanSpace.basisFun _ ℂ).sum_repr (prepared M x)]
  simp only [map_sum,map_smul,EuclideanSpace.basisFun_repr,Fintype.sum_prod_type]
  rw [sum_good _ (by
    intro a ha
    simp [distinct,ha])]
  refine Finset.sum_congr rfl fun S _ => ?_
  conv_rhs =>
    rw [sum_good _ (fun v hv => by rw [prepared_bad x S v hv,zero_smul])]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun P _ => Finset.sum_congr rfl fun σ _ => ?_
  rw [column,prepared_at,smul_smul]
  simp only [distinct,WithLp.ofLp_toLp,reorder_injective,↓reduceIte]

end Fourier.Exterior.Seed
