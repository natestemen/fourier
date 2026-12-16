import Fourier.Canonical

/-!
# The carrier circuit in ambient coordinates

Keep the full group register all the way through the inverse. The only
hypothesis on a family of copy vectors is the intertwining equation,
so spectator amplitudes and even linear combinations of copies are allowed.
No decomposition of the physical action outside these vectors is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents

variable {n : ℕ} {X M : Type}

abbrev Action (n : ℕ) (X : Type) :=
  GroupN n → (X → ℂ) ≃ₗ[ℂ] (X → ℂ)

def flat (n : ℕ) : ℂ := (((Real.sqrt (n.factorial : ℝ))⁻¹ : ℝ) : ℂ)

def uniform (n : ℕ) (u : M → X → ℂ) : M → X → GroupN n → ℂ :=
  fun a x _ => flat n * u a x

def expose (D : Action n X) :
    (M → X → GroupN n → ℂ) ≃ₗ[ℂ] (M → X → Label n → ℂ) where
  toFun u a x := fourier n fun g => D g (fun y => u a y g) x
  invFun v a x g := (D g).symm (fun y => (fourier n).symm (v a y) g) x
  left_inv u := by
    funext a x g
    simp only [LinearEquiv.symm_apply_apply]
  right_inv v := by
    funext a x
    simp only [LinearEquiv.apply_symm_apply]
  map_add' u v := by
    funext a x
    simp only [Pi.add_apply]
    rw [← map_add]
    apply congrArg (fourier n)
    funext g
    exact congrFun (map_add (D g) (fun y => u a y g) (fun y => v a y g)) x
  map_smul' c u := by
    funext a x
    simp only [Pi.smul_apply,RingHom.id_apply]
    rw [← map_smul]
    apply congrArg (fourier n)
    funext g
    exact congrFun (map_smul (D g) c (fun y => u a y g)) x

abbrev Reindex (n : ℕ) (M : Type) :=
  (μ : Shape n) → Equiv.Perm (M × Tableau μ)

def relabel (π : Reindex n M) (v : M → X → Label n → ℂ) (a : M) (x : X)
    (l : Label n) : ℂ :=
  let r := (π l.1).symm (a,l.2.2)
  v r.1 x ⟨l.1,l.2.1,r.2⟩

def change (D : Action n X) (π : Reindex n M) (u : M → X → GroupN n → ℂ) :=
  (expose D).symm (relabel π (expose D u))

variable {μ : Shape n} (D : Action n X) (J : Tableau μ → X → ℂ)

def Intertwines : Prop :=
  ∀ g i, D g (J i) = ∑ j : Tableau μ, ((representation n).rep μ g j i : ℂ) • J j

def load (u : M → Tableau μ → ℂ) : M → X → ℂ :=
  fun a => ∑ i, u a i • J i

def moved (π : Reindex n M) (u : M → Tableau μ → ℂ) (a : M) (i : Tableau μ) : ℂ :=
  let r := (π μ).symm (a,i)
  u r.1 r.2

theorem controlled (h : Intertwines D J) (u : M → Tableau μ → ℂ)
    (a : M) (x : X) (g : GroupN n) :
    D g (fun y => uniform n (load J u) a y g) x =
      ∑ j : Tableau μ, ∑ i : Tableau μ, flat n *
        ((representation n).rep μ g j i : ℂ) * J j x * u a i := by
  change D g (flat n • ∑ i, u a i • J i) x = _
  rw [Finset.sum_comm]
  simp only [map_smul,map_sum,h g,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

private theorem weight (κ : Shape n) (P Q : Tableau κ) (i j : Tableau μ) :
    (∑ g : GroupN n,
      ((Real.sqrt ((Fintype.card (Tableau κ) : ℝ) / n.factorial) *
        (representation n).rep κ g P Q : ℝ) : ℂ) *
          (flat n * ((representation n).rep μ g i j : ℂ))) =
      (entry (coefficients n) κ P Q μ i j : ℂ) := by
  rw [entry,show Fintype.card (GroupN n) = n.factorial by simp [GroupN,Fintype.card_perm],
    Complex.ofReal_mul,Complex.ofReal_sum,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro g _
  rw [flat,← Complex.ofReal_mul,← Complex.ofReal_mul,← Complex.ofReal_mul]
  apply congrArg Complex.ofReal
  rw [Real.sqrt_div (by positivity),
    show Real.sqrt (Fintype.card (Tableau κ) : ℝ) / n.factorial =
      Real.sqrt (Fintype.card (Tableau κ) : ℝ) / (Real.sqrt (n.factorial : ℝ))^2 by
        rw [Real.sq_sqrt (by positivity)]]
  change _ = _ * ((representation n).rep κ g P Q * (representation n).rep μ g i j)
  ring

theorem exposed (h : Intertwines D J) (u : M → Tableau μ → ℂ)
    (a : M) (x : X) (κ : Shape n) (P Q : Tableau κ) :
    expose D (uniform n (load J u)) a x ⟨κ,P,Q⟩ =
      ∑ i, ∑ j, (entry (coefficients n) κ P Q μ i j : ℂ) * J i x * u a j := by
  change fourier n (fun g => D g (fun y => uniform n (load J u) a y g) x) ⟨κ,P,Q⟩ = _
  rw [fourier_apply]
  simp only [controlled D J h,← weight,Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro g _
  ring

theorem extracted (h : Intertwines D J) (u : M → Tableau μ → ℂ)
    (a : M) (x : X) (P Q : Tableau μ) :
    expose D (uniform n (load J u)) a x ⟨μ,P,Q⟩ =
      (factor (Tableau (n := n)) μ : ℂ) * J P x * u a Q := by
  rw [exposed D J h,Fintype.sum_eq_single P]
  · rw [Fintype.sum_eq_single Q]
    · simp [entry_same]
    intro j hj
    simp [entry_same,Ne.symm hj]
  intro i hi
  simp [entry_same,Ne.symm hi]

theorem absent (h : Intertwines D J) (u : M → Tableau μ → ℂ)
    (a : M) (x : X) {κ : Shape n} (ne : κ ≠ μ) (P Q : Tableau κ) :
    expose D (uniform n (load J u)) a x ⟨κ,P,Q⟩ = 0 := by
  rw [exposed D J h]
  simp [entry,(coefficients n).other κ μ ne]

theorem on_image (π : Reindex n M) (h : Intertwines D J) (u : M → Tableau μ → ℂ) :
    relabel π (expose D (uniform n (load J u))) =
      expose D (uniform n (load J (moved π u))) := by
  funext a x l
  obtain ⟨κ,P,Q⟩ := l
  by_cases e : κ = μ
  · subst κ
    simp only [relabel,extracted D J h,moved]
  simp only [relabel,absent D J h _ _ _ e]

/-- After the inverse QFT and inverse controlled action the group factor
is uniform and decoupled. This holds before unpreparing that register. -/
theorem clean (π : Reindex n M) (h : Intertwines D J) (u : M → Tableau μ → ℂ) :
    change D π (uniform n (load J u)) = uniform n (load J (moved π u)) := by
  rw [change,on_image D J π h,LinearEquiv.symm_apply_apply]

end Fourier.Carrier.Circuit
