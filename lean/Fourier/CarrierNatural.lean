import Fourier.CarrierRelease

/-!
# Naturality of complete index changes

A linear map intertwining the actions before and after a crossing
also intertwines the entire save circuit, for arbitrary input amplitudes
and memory. Thus the saved register can bypass the crossing unchanged.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents

variable {n : ℕ} {X Y Z M : Type}

def parallel (M : Type) (L : (X → ℂ) →ₗ[ℂ] Y → ℂ) :
    (M → X → ℂ) →ₗ[ℂ] M → Y → ℂ where
  toFun u a := L (u a)
  map_add' u v := by funext a; exact map_add L _ _
  map_smul' c u := by funext a; exact map_smul L _ _

theorem parallel_put (L : (X → ℂ) →ₗ[ℂ] Y → ℂ) (a : M) (v : X → ℂ) :
    parallel M L (put a v) = put a (L v) := by
  funext b
  change L (put a v b) = _
  by_cases e : b = a <;> simp [put,e]

def Across (D : Action n X) (E : Action n Y) (L : (X → ℂ) →ₗ[ℂ] Y → ℂ) : Prop :=
  ∀ g v, E g (L v) = L (D g v)

variable {D : Action n X} {E : Action n Y} {F : Action n Z}
    {L : (X → ℂ) →ₗ[ℂ] Y → ℂ} {K : (Y → ℂ) →ₗ[ℂ] Z → ℂ}

theorem Across.comp (e : Across E F K) (d : Across D E L) : Across D F (K.comp L) := by
  intro g v
  rw [LinearMap.comp_apply,e,d,LinearMap.comp_apply]

theorem Across.restrict {k : ℕ} (h : Across D E L) (f : GroupN k →* GroupN n) :
    Across (fun g => D (f g)) (fun g => E (f g)) L :=
  fun g => h (f g)

theorem Across.shift_eq [Fintype M] (h : Across D E L) (law : Law D)
    (π : Reindex n M) (u : M → X → ℂ) :
    shift E π (parallel M L u) = parallel M L (shift D π u) := by
  refine copies_span D law ((shift E π).comp (parallel M L))
    ((parallel M L).comp (shift D π)) ?_ u
  intro μ J hj a i
  have c : Commutes L D E J := fun g j => h g (J j)
  rw [LinearMap.comp_apply,LinearMap.comp_apply,parallel_put,shift_copy _ _ hj,parallel_put]
  exact shift_copy E π (carry L hj c) a i

theorem Across.cancel [Fintype M] (h : Across D E L) (law : Law D)
    (π : Reindex n M) (u : M → X → ℂ) :
    shift E (reverse π) (parallel M L (shift D π u)) = parallel M L u := by
  rw [h.shift_eq law,undo D π law]

abbrev Memory (n : ℕ) := Option (Index n)

theorem Across.save_restore (h : Across D E L) (law : Law D)
    (s : (μ : Shape n) → Tableau μ) (v : X → ℂ) :
    shift E (save s) (parallel (Memory n) L (shift D (save s) (put none v))) =
      put none (L v) := by
  rw [← parallel_put]
  exact h.cancel law (save s) _

def forget (a : M) : (M → X → ℂ) →ₗ[ℂ] X → ℂ where
  toFun v := v a
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def swapIndex (D : Action n X) (π : Reindex n Unit) :
    (X → ℂ) →ₗ[ℂ] X → ℂ :=
  (forget ()).comp ((shift D π).comp (insert ()))

theorem single (D : Action n X) (π : Reindex n Unit) (v : X → ℂ) :
    put () (swapIndex D π v) = shift D π (put () v) := by
  funext a
  cases a
  rw [put,if_pos rfl]
  rfl

theorem swap_copy {μ : Shape n} {J : Tableau μ → X → ℂ} (h : Intertwines D J)
    (π : Reindex n Unit) (i : Tableau μ) :
    swapIndex D π (J i) = J (π μ ((),i)).2 := by
  change shift D π (put () (J i)) () = _
  rw [shift_copy D π h]
  exact if_pos (Subsingleton.elim _ _)

theorem Across.swap_eq (h : Across D E L) (law : Law D) (π : Reindex n Unit) (v : X → ℂ) :
    swapIndex E π (L v) = L (swapIndex D π v) := by
  have e := h.shift_eq law π (put () v)
  rw [parallel_put,← single,← single,parallel_put] at e
  have eq := congrFun e ()
  simpa [put] using eq

theorem unswap (law : Law D) (π : Reindex n Unit) (v : X → ℂ) :
    swapIndex D (reverse π) (swapIndex D π v) = v := by
  have e := undo D π law (put () v)
  rw [← single,← single] at e
  simpa [put] using congrFun e ()

end Fourier.Carrier.Circuit
