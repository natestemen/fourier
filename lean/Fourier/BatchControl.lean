import Fourier.BatchRatio

/-!
# A shared gate list controlled by the retained data

An individual lane may depend on the same classical dictionary as
all other lanes. First identify the columns of the exact reference
product. Apply the global synthesis estimate only after summing the
controlled columns, so there is no loss in the number of dictionaries.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT CliffordT.Rotation

variable {α β γ T : Type} [Fintype α] [Fintype β] [Fintype γ] [Fintype T]
    [LinearOrder α] [LinearOrder β] [LinearOrder γ] {k q : ℕ}

def mix (M : T → Matrix β α ℂ) (z : Block T k α) : Block T k β :=
  WithLp.toLp 2 fun i => ((tensor k (M i.1)).toEuclideanLin (fiber z i.1)) i.2

omit [Fintype T] [Fintype β] [LinearOrder β] in
theorem slice (M : T → Matrix β α ℂ) (z : Block T k α) (i : T) :
    fiber (mix M z) i = (tensor k (M i)).toEuclideanLin (fiber z i) := rfl

omit [Fintype T] [Fintype γ] [LinearOrder γ] in
theorem mix_mul (V : T → Matrix γ β ℂ) (U : T → Matrix β α ℂ) (z : Block T k α) :
    mix (fun t => V t * U t) z = mix V (mix U z) := by
  ext i
  simp only [mix,tensor_mul,apply_mul]
  rfl

omit [LinearOrder β] in
theorem mix_norm {U : T → Matrix β α ℂ} (hU : ∀ t, (U t)ᴴ * U t = 1)
    (z : Block T k α) : ‖mix U z‖ = ‖z‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp only [split_norm,slice,norm_of_columns (tensor_columns _ (hU _))]

variable {I : (T × (Fin k → α)) ↪ Bits q} {J : (T × (Fin k → β)) ↪ Bits q}

omit [LinearOrder β] in
theorem mix_columns (V : Unitary q) (M : T → Matrix β α ℂ)
    (h : ∀ t x, V (ket (I (t,x))) =
      ∑ y, tensor k (M t) y x • ket (J (t,y))) (z : Block T k α) :
    V (Code.encode I z) = Code.encode J (mix M z) := by
  conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
  conv_rhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr (mix M z)]
  simp only [map_sum,map_smul,EuclideanSpace.basisFun_repr,Fintype.sum_prod_type,Code.basis]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [← show ∀ b : Bits q, ket b = EuclideanSpace.basisFun _ ℂ b from fun _ => rfl,
    h,Finset.smul_sum,smul_smul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro y _
  rw [← Finset.sum_smul]
  congr 1
  change _ = (tensor k (M t) *ᵥ (fiber z t).ofLp) y
  exact Finset.sum_congr rfl fun x _ => mul_comm _ _

def fixed {A : Type} (E : T × A ↪ Bits q) (t : T) : Unit × A ↪ Bits q where
  toFun x := E (t,x.2)
  inj' _ _ e := Prod.ext (Subsingleton.elim _ _) (Prod.mk.inj (E.injective e)).2

theorem controlled (M : T → Matrix α α ℂ) (D : Fin k → Unitary q)
    (h : ∀ t x i, D i (ket (I (t,x))) =
      ∑ b, M t b (x i) • ket (I (t,Function.update x i b))) (z : Block T k α) :
    Digit.product D (List.finRange k).reverse (Code.encode I z) =
      Code.encode I (mix M z) := by
  refine mix_columns _ _ (fun t x => ?_) z
  have d := partial_run (I := fixed I t) (M t) D (fun _ => h t) _ (List.nodup_finRange k) () x
  simpa only [partialEntry,List.mem_finRange,↓reduceIte,tensor,Matrix.of_apply] using d

end Fourier.Exterior.Batch
