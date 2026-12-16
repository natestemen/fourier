import Fourier.CarrierOrbit

/-!
# Eliminate the borrowed group register

The group preparation and its adjoint here include the actual factorial
normalizations. For any lawful action, the register returns exactly to
the uniform state before unpreparation, for every input. Taking the
blank amplitude therefore loses no part of the state.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents
variable {n : ℕ} {X M : Type}

def prepare (n : ℕ) : (M → X → ℂ) →ₗ[ℂ] (M → X → GroupN n → ℂ) where
  toFun := uniform n
  map_add' u v := by funext a x g; simp [uniform,mul_add]
  map_smul' c u := by funext a x g; simp [uniform,mul_left_comm c]

def release (n : ℕ) : (M → X → GroupN n → ℂ) →ₗ[ℂ] (M → X → ℂ) where
  toFun u a x := ∑ g, flat n * u a x g
  map_add' u v := by funext a x; simp [mul_add,Finset.sum_add_distrib]
  map_smul' c u := by funext a x; simp [Finset.mul_sum,mul_left_comm c]

theorem normalized (n : ℕ) : (Fintype.card (GroupN n) : ℂ) * (flat n * flat n) = 1 := by
  have h : (n.factorial : ℝ) * ((Real.sqrt (n.factorial : ℝ))⁻¹ *
      (Real.sqrt (n.factorial : ℝ))⁻¹) = 1 := by
    rw [← mul_inv,← sq,Real.sq_sqrt (by positivity),mul_inv_cancel₀ (by positivity)]
  rw [show Fintype.card (GroupN n) = n.factorial by simp [GroupN,Fintype.card_perm], flat]
  exact_mod_cast h

theorem release_uniform (n : ℕ) (u : M → X → ℂ) :
    release n (uniform n u) = u := by
  funext a x
  change (∑ _g : GroupN n, flat n * (flat n * u a x)) = _
  rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,← mul_assoc (flat n),← mul_assoc,
      normalized,one_mul]

def reverse (π : Reindex n M) : Reindex n M := fun μ => (π μ).symm

theorem relabel_reverse (π : Reindex n M) (v : M → X → Label n → ℂ) :
    relabel (reverse π) (relabel π v) = v := by
  funext a x l
  simp [relabel,reverse]

def gate (D : Action n X) (π : Reindex n M) :
    (M → X → GroupN n → ℂ) ≃ₗ[ℂ] (M → X → GroupN n → ℂ) where
  toFun := change D π
  invFun := change D (reverse π)
  left_inv u := by
    simp only [change,LinearEquiv.apply_symm_apply,relabel_reverse,LinearEquiv.symm_apply_apply]
  right_inv u := by
    rw [change,change,LinearEquiv.apply_symm_apply,
      show relabel π (relabel (reverse π) (expose D u)) = expose D u from
        relabel_reverse (reverse π) _,LinearEquiv.symm_apply_apply]
  map_add' u v := by
    simp only [change,map_add]
    exact map_add (expose D).symm (relabel π (expose D u)) (relabel π (expose D v))
  map_smul' c u := by
    rw [change,change,LinearEquiv.map_smul,RingHom.id_apply]
    exact (expose (M := M) D).symm.map_smul c (relabel π (expose D u))

def shift (D : Action n X) (π : Reindex n M) : (M → X → ℂ) →ₗ[ℂ] (M → X → ℂ) :=
  (release n).comp ((gate D π).toLinearMap.comp (prepare n))

variable (D : Action n X) (π : Reindex n M)

def insert (a : M) : (X → ℂ) →ₗ[ℂ] (M → X → ℂ) where
  toFun := put a
  map_add' u v := by funext b; by_cases e : b = a <;> simp [put,e]
  map_smul' c u := by funext b; by_cases e : b = a <;> simp [put,e]

theorem shift_copy {μ : Shape n} {J : Tableau μ → X → ℂ} (h : Intertwines D J)
    (a : M) (j : Tableau μ) :
    shift D π (put a (J j)) = put (π μ (a,j)).1 (J (π μ (a,j)).2) := by
  change release n (change D π (uniform n (put a (J j)))) = _
  rw [change_basis _ h,release_uniform]

variable [Fintype M]

theorem copies_span {V : Type} [AddCommMonoid V] [Module ℂ V]
    (law : Law D) (L K : (M → X → ℂ) →ₗ[ℂ] V)
    (onCopy : ∀ {μ : Shape n} {J : Tableau μ → X → ℂ}, Intertwines D J →
      ∀ (a : M) (i : Tableau μ), L (put a (J i)) = K (put a (J i))) (u : M → X → ℂ) :
    L u = K u := by
  have he : u = ∑ a, insert a (u a) := by
    funext b
    rw [Finset.sum_apply,Fintype.sum_eq_single b]
    · change u b = put b (u b) b
      simp [put]
    intro a ne
    exact if_neg (Ne.symm ne)
  rw [he,map_sum,map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [expand D (u a) law,map_sum,map_sum,map_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [piece,map_smul,map_smul,map_smul]
  exact congrArg (scale r.1 • ·) (onCopy (orbit_copy D _ law r.2) a r.2)

theorem decoupled (law : Law D) (u : M → X → ℂ) :
    change D π (uniform n u) = uniform n (shift D π u) := by
  refine copies_span D law ((gate D π).toLinearMap.comp (prepare n))
    ((prepare n).comp (shift D π)) ?_ u
  intro μ J h a i
  change change D π (uniform n (put a (J i))) = uniform n (shift D π (put a (J i)))
  rw [shift_copy _ _ h,change_basis _ h]

theorem undo (law : Law D) (u : M → X → ℂ) :
    shift D (reverse π) (shift D π u) = u := by
  change release n (gate D (reverse π) (uniform n (shift D π u))) = u
  rw [← decoupled D π law]
  change release n ((gate D π).symm (gate D π (uniform n u))) = u
  rw [LinearEquiv.symm_apply_apply,release_uniform]

end Fourier.Carrier.Circuit
