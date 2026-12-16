import Fourier.CarrierCircuit

/-!
# Saving and restoring across an intertwining map

An intervening linear map may change the ambient basis and the multiplicity
space. The shifted index is restored by the actual second pair of controlled
actions and subgroup transforms. Both extractions have clean inverses.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents

variable {n : ℕ} {X Y M : Type} {μ : Shape n}

def basis (a : M) (j : Tableau μ) : M → Tableau μ → ℂ :=
  fun b i => if (b,i) = (a,j) then 1 else 0

def put (a : M) (v : X → ℂ) : M → X → ℂ := fun b => if b = a then v else 0

theorem load_basis (J : Tableau μ → X → ℂ) (a : M) (j : Tableau μ) :
    load J (basis a j) = put a (J j) := by
  funext b
  by_cases h : b = a <;> simp [load,put,basis,h,ite_smul,Prod.mk.injEq]

theorem moved_basis (π : Reindex n M) (a : M) (j : Tableau μ) :
    moved π (basis a j) = basis (π μ (a,j)).1 (π μ (a,j)).2 := by
  funext b i
  simp only [moved,basis,Prod.mk.eta,Equiv.symm_apply_eq]

theorem change_basis {D : Action n X} {J : Tableau μ → X → ℂ}
    (π : Reindex n M) (h : Intertwines D J) (a : M) (j : Tableau μ) :
    change D π (uniform n (put a (J j))) =
      uniform n (put (π μ (a,j)).1 (J (π μ (a,j)).2)) := by
  rw [← load_basis,clean D J π h,moved_basis,load_basis]

theorem save_basis {D : Action n X} {J : Tableau μ → X → ℂ}
    (s : (ν : Shape n) → Tableau ν) (h : Intertwines D J) (j : Tableau μ) :
    change D (save s) (uniform n (put none (J j))) =
      uniform n (put (some ⟨μ,j⟩) (J (s μ))) :=
  change_basis (save s) h none j

theorem restore_basis {D : Action n X} {J : Tableau μ → X → ℂ}
    (s : (ν : Shape n) → Tableau ν) (h : Intertwines D J) (j : Tableau μ) :
    change D (save s) (uniform n (put (some ⟨μ,j⟩) (J (s μ)))) =
      uniform n (put none (J j)) := by
  rw [change_basis _ h]
  simp [save,toggle]

variable {D : Action n X} {E : Action n Y} {J : Tableau μ → X → ℂ}
  (L : (X → ℂ) →ₗ[ℂ] (Y → ℂ))

def Commutes (D : Action n X) (E : Action n Y) (J : Tableau μ → X → ℂ) : Prop :=
  ∀ g i, E g (L (J i)) = L (D g (J i))

theorem carry (h : Intertwines D J) (c : Commutes L D E J) :
    Intertwines E (L ∘ J) := by
  intro g i
  simp only [Function.comp_apply,c g i,h g i,map_sum,map_smul]

def through (v : M → X → GroupN n → ℂ) : M → Y → GroupN n → ℂ :=
  fun a y g => L (fun x => v a x g) y

theorem through_uniform (u : M → X → ℂ) :
    through L (uniform n u) = uniform n (L ∘ u) := by
  funext a y g
  exact congrFun (map_smul L (flat n) (u a)) y

theorem through_load (u : M → Tableau μ → ℂ) :
    through L (uniform n (load J u)) = uniform n (load (L ∘ J) u) := by
  rw [through_uniform]
  congr 1
  funext a
  simp only [load,Function.comp_apply,map_sum,map_smul]

theorem restore (π : Reindex n M) (h : Intertwines D J) (c : Commutes L D E J)
    (u : M → Tableau μ → ℂ) :
    change E (fun ν => (π ν).symm)
      (through L (change D π (uniform n (load J u)))) =
        through L (uniform n (load J u)) := by
  rw [clean D J π h,through_load,clean E _ _ (carry L h c),through_load]
  have e : moved (fun ν => (π ν).symm) (moved π u) = u := by
    funext a i
    simp [moved]
  rw [e]

/-- The stored shape and tableau can be entangled with the other coordinates. -/
theorem save_restore (s : (ν : Shape n) → Tableau ν)
    (h : Intertwines D J) (c : Commutes L D E J)
    (u : Option (Σ ν : Shape n, Tableau ν) → Tableau μ → ℂ) :
    change E (save s) (through L (change D (save s) (uniform n (load J u)))) =
      through L (uniform n (load J u)) :=
  restore L (save s) h c u

end Fourier.Carrier.Circuit
