import Fourier.Batched

/-!
# Unitarity on coherent sizes with an untouched reference

Regroup the amplitudes by their retained reference value and size. The
inverse applies the inverse Fourier equivalence separately to each group.
The resulting unitary has exactly the columns used by the circuit theorem.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young
open Contents

variable {n : ℕ} {R : Type} [Fintype R] (D : Data n)

private def blocks :
    EuclideanSpace ℂ (Input n R) ≃ₗ[ℂ] EuclideanSpace ℂ (Output n R) where
  toFun x := WithLp.toLp 2 fun a =>
    qft (D.generators a.1.1) (D.dimension a.1.1) (fun g => x (⟨a.1.1,g⟩,a.2)) a.1.2
  invFun y := WithLp.toLp 2 fun a =>
    (qft (D.generators a.1.1) (D.dimension a.1.1)).symm
      (fun l => y (⟨a.1.1,l⟩,a.2)) a.1.2
  left_inv x := by
    ext ⟨⟨d,g⟩,r⟩
    let U := qft (D.generators d) (D.dimension d)
    exact congrFun (U.symm_apply_apply (fun h => x (⟨d,h⟩,r))) g
  right_inv y := by
    ext ⟨⟨d,l⟩,r⟩
    let U := qft (D.generators d) (D.dimension d)
    exact congrFun (U.apply_symm_apply (fun b => y (⟨d,b⟩,r))) l
  map_add' x y := by
    ext ⟨⟨d,l⟩,r⟩
    let U := qft (D.generators d) (D.dimension d)
    exact congrFun (map_add U (fun g => x (⟨d,g⟩,r)) (fun g => y (⟨d,g⟩,r))) l
  map_smul' c x := by
    ext ⟨⟨d,l⟩,r⟩
    let U := qft (D.generators d) (D.dimension d)
    exact congrFun (map_smul U c (fun g => x (⟨d,g⟩,r))) l

private theorem blocks_inner (x y : EuclideanSpace ℂ (Input n R)) :
    inner ℂ (blocks D x) (blocks D y) = inner ℂ x y := by
  rw [PiLp.inner_apply, PiLp.inner_apply, Fintype.sum_prod_type_right,
    Fintype.sum_prod_type_right (α₁ := Σ d : Fin (n+1), GroupN d.val)]
  apply Finset.sum_congr rfl
  intro r _
  rw [Fintype.sum_sigma, Fintype.sum_sigma]
  apply Finset.sum_congr rfl
  intro d _
  have count : (∑ μ : Shape d.val, Fintype.card (Tableau μ) ^ 2) =
      Fintype.card (GroupN d.val) := by
    simpa [GroupN, Fintype.card_perm] using D.dimension d
  simp only [RCLike.inner_apply]
  simp_rw [mul_comm _ (starRingEnd ℂ _)]
  exact Transform.parseval (Schur.ofSpectrum (D.rep d) (spectrum (D.generators d))) count
    (fun g => x (⟨d,g⟩,r)) (fun g => y (⟨d,g⟩,r))

/-- The direct sum of Young QFTs tensored with identity on the reference. -/
def unitary : EuclideanSpace ℂ (Input n R) ≃ₗᵢ[ℂ] EuclideanSpace ℂ (Output n R) :=
  (blocks D).isometryOfInner (blocks_inner D)

theorem unitary_apply (x : EuclideanSpace ℂ (Input n R))
    (d : Fin (n+1)) (l : Label d.val) (r : R) :
    unitary D x (⟨d,l⟩,r) =
      qft (D.generators d) (D.dimension d) (fun g => x (⟨d,g⟩,r)) l := rfl

theorem unitary_symm_apply (y : EuclideanSpace ℂ (Output n R))
    (d : Fin (n+1)) (g : GroupN d.val) (r : R) :
    (unitary D).symm y (⟨d,g⟩,r) =
      (qft (D.generators d) (D.dimension d)).symm (fun l => y (⟨d,l⟩,r)) g := rfl

private theorem other_sector (d e : Fin (n+1)) (r t : R)
    (g : GroupN d.val) (l : Label e.val) (diff : e ≠ d ∨ t ≠ r) :
    unitary D (EuclideanSpace.basisFun (Input n R) ℂ (⟨d,g⟩,r)) (⟨e,l⟩,t) = 0 := by
  rw [unitary_apply]
  have hz : (fun h : GroupN e.val =>
      EuclideanSpace.basisFun (Input n R) ℂ (⟨d,g⟩,r) (⟨e,h⟩,t)) = 0 := by
    funext h
    rw [EuclideanSpace.basisFun_apply, PiLp.single_apply, if_neg]
    · rfl
    · intro he
      exact diff.elim (fun hd => hd (congrArg (fun a : Input n R => a.1.1) he))
        (fun ht => ht (congrArg Prod.snd he))
  rw [hz, map_zero]
  rfl

theorem unitary_basis (a : Input n R) :
    unitary D (EuclideanSpace.basisFun (Input n R) ℂ a) = column D a := by
  obtain ⟨⟨d,g⟩,r⟩ := a
  rw [← (EuclideanSpace.basisFun (Output n R) ℂ).sum_repr (unitary D _)]
  simp only [EuclideanSpace.basisFun_repr]
  rw [Fintype.sum_prod_type_right, Finset.sum_eq_single_of_mem r (Finset.mem_univ _) _]
  · rw [Fintype.sum_sigma, Finset.sum_eq_single_of_mem d (Finset.mem_univ _) _]
    · unfold column
      apply Finset.sum_congr rfl
      intro l _
      rw [unitary_apply]
      have hs : (fun h : GroupN d.val =>
          EuclideanSpace.basisFun (Input n R) ℂ (⟨d,g⟩,r) (⟨d,h⟩,r)) =
          Pi.single g (1 : ℂ) := by
        funext h
        simp [EuclideanSpace.basisFun_apply, Pi.single_apply]
      rw [hs]
    · intro e _ he
      apply Finset.sum_eq_zero
      intro l _
      rw [other_sector D d e r r g l (.inl he), zero_smul]
  · intro t _ ht
    apply Finset.sum_eq_zero
    rintro ⟨e,l⟩ _
    rw [other_sector D d e r t g l (.inr ht), zero_smul]

/-- The column-based target in the circuit theorem is the full unitary. -/
theorem unitary_eq_target (x : EuclideanSpace ℂ (Input n R)) :
    unitary D x = target D x := by
  have he := congrArg (unitary D) ((EuclideanSpace.basisFun (Input n R) ℂ).sum_repr x)
  simpa only [map_sum, map_smul, EuclideanSpace.basisFun_repr, unitary_basis,
    target, Hybrid.byColumns] using he.symm

theorem target_inner (x y : EuclideanSpace ℂ (Input n R)) :
    inner ℂ (target D x) (target D y) = inner ℂ x y := by
  rw [← unitary_eq_target, ← unitary_eq_target]
  exact (unitary D).inner_map_map x y

theorem target_norm (x : EuclideanSpace ℂ (Input n R)) : ‖target D x‖ = ‖x‖ := by
  rw [← unitary_eq_target, LinearIsometryEquiv.norm_map]

theorem target_bijective : Function.Bijective (target D (R := R)) := by
  rw [← funext (unitary_eq_target D (R := R))]
  exact (unitary D).bijective

open Hybrid

/-- With both representation indices present, the exact image contains
every cleanly embedded output. The physical adjoint therefore approximates
the inverse on arbitrary output superpositions. -/
theorem inverse_bound {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]
    {A B ε : ℝ} {price : Step E → ℕ} {ss : List (Step E)} {p frames peak : ℕ}
    {input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] E}
    {output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] E}
    (g : Guarantee n p frames A B price ss peak ε)
    (basis : BasisProof ss input output (column D))
    (y : EuclideanSpace ℂ (Output n R)) :
    dist ((run ss).symm (output y)) (input ((unitary D).symm y)) ≤ ε/2 * ‖y‖ := by
  have bound := (basis.approx g ((unitary D).symm y)).2
  change dist ((run ss).symm (output (target D ((unitary D).symm y)))) _ ≤ _ at bound
  rwa [← unitary_eq_target, LinearIsometryEquiv.apply_symm_apply,
    LinearIsometryEquiv.norm_map] at bound

end Fourier.Young
