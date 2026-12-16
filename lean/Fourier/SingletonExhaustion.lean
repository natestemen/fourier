import Fourier.SingletonCompact

/-!
# Exhaustion by the compacted matrix entries

It suffices to identify entries on the nonzero support of one Young
matrix column. Their squared moduli already sum to one. This avoids
assuming that every possible physical state admits the same compacted
description, or even that a prefix can be filled in every irrep.
-/

noncomputable section
open scoped Classical ComplexConjugate Matrix
namespace Fourier.RectangleSchedule.UnitGrid

open Young Contents Strip Young.StripSeed

variable {X I : Type} [Fintype X] [Fintype I]


theorem exhaust_entries (F : X → ℂ) (w : I → ℝ) (x : I → X)
    (total : (∑ y, conj (F y) * F y) = 1) (unit : (∑ i, w i * w i) = 1)
    (entries : ∀ i, w i ≠ 0 → F (x i) = (w i : ℂ))
    (distinct : ∀ i j, w i ≠ 0 → w j ≠ 0 → x i = x j → i = j)
    (v : X → ℂ) (y : I → ℂ) (same : ∀ i, w i ≠ 0 → v (x i) = y i) :
    (∑ t, conj (F t) * v t) = ∑ i, (w i : ℂ) * y i := by
  let S := Finset.univ.filter (fun i => w i ≠ 0)
  have hit {i} (h : i ∈ S) : w i ≠ 0 := (Finset.mem_filter.mp h).2
  have inj : Set.InjOn x ↑S := fun i hi j hj => distinct i j (hit hi) (hit hj)
  have hu : ∑ t ∈ S.image x, conj (F t) * F t = 1 := by
    rw [Finset.sum_image inj,← Complex.ofReal_one,← unit,Complex.ofReal_sum,
      ← Finset.sum_filter_of_ne (p := fun i => w i ≠ 0) (f := fun i => ((w i * w i : ℝ) : ℂ))
        (fun i _ nz => fun h => nz (by simp [h]))]
    apply Finset.sum_congr rfl
    intro i hi
    simp [entries i (hit hi)]
  have loss : ∑ t ∈ (S.image x)ᶜ, Complex.normSq (F t) = 0 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_sum,Complex.ofReal_zero]
    simp_rw [← Complex.mul_conj,mul_comm (F _) (conj _)]
    exact add_right_cancel (b := ∑ t ∈ S.image x, conj (F t) * F t)
      (by rw [Finset.sum_compl_add_sum,total,zero_add,hu])
  have off : ∀ t ∈ (S.image x)ᶜ, Complex.normSq (F t) = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => Complex.normSq_nonneg _)).mp loss
  rw [← Finset.sum_subset (Finset.subset_univ (S.image x)) (f := fun t => conj (F t) * v t)
      (fun t _ h => by simp [Complex.normSq_eq_zero.mp (off t (Finset.mem_compl.mpr h))]),
    Finset.sum_image inj,← Finset.sum_filter_of_ne (p := fun i => w i ≠ 0)
      (f := fun i => (w i : ℂ) * y i) (fun i _ nz => fun h => nz (by simp [h]))]
  refine Finset.sum_congr rfl fun i hi => ?_
  simp [entries i (hit hi),same i (hit hi)]

variable {m : ℕ} {μ : Shape m}

theorem swap_norm (i j : Fin m) (T : Tableau μ) :
    (∑ S, (representation m).rep μ (Equiv.swap i j) T S *
      (representation m).rep μ (Equiv.swap i j) T S) = 1 := by
  let g : GroupN m := Equiv.swap i j
  have he : ((representation m).rep μ g * ((representation m).rep μ g)ᵀ) T T = 1 := by
    rw [← (representation _).inv,← (representation _).mul,mul_inv_cancel,
      (representation _).one,Matrix.one_apply_eq]
  exact he

theorem swap_symmetric (i j : Fin m) (T S : Tableau μ) :
    (representation m).rep μ (Equiv.swap i j) T S =
    (representation m).rep μ (Equiv.swap i j) S T := by
  have h := (representation m).inv μ (Equiv.swap i j)
  rw [Equiv.swap_inv] at h
  exact congrFun (congrFun h T) S

theorem restrict_involution (L : (X → ℂ) ≃ₗ[ℂ] (X → ℂ))
    (unit : ∀ v w, (∑ t, conj (L v t) * L w t) = ∑ x, conj (v x) * w x)
    (inv : ∀ v, L (L v) = v)
    (i j : Fin m) (T : Tableau μ) (x : Tableau μ → X)
    (entries : ∀ S, (representation m).rep μ (Equiv.swap i j) T S ≠ 0 →
      L (Pi.single (x T) 1) (x S) = ((representation m).rep μ (Equiv.swap i j) S T : ℂ))
    (inj : ∀ S R, (representation m).rep μ (Equiv.swap i j) T S ≠ 0 →
      (representation m).rep μ (Equiv.swap i j) T R ≠ 0 → x S = x R → S = R)
    (v : X → ℂ) (y : Tableau μ → ℂ)
    (eq : ∀ S, (representation m).rep μ (Equiv.swap i j) T S ≠ 0 → v (x S) = y S) :
    L v (x T) = ∑ S, ((representation m).rep μ (Equiv.swap i j) T S : ℂ) * y S := by
  let z := (Pi.single (x T) 1 : X → ℂ)
  have total : ∑ t, conj (L z t) * L z t = 1 := by
    rw [unit]
    simp [z,Pi.single_apply]
  have h := unit z (L v)
  rw [inv] at h
  have back : ∑ t, conj (z t) * L v t = L v (x T) := by simp [z,Pi.single_apply]
  rw [← back,← h]
  exact exhaust_entries _ _ _ total (swap_norm i j T)
    (fun S nz => (entries S nz).trans (congrArg Complex.ofReal (swap_symmetric i j S T))) inj v y eq

end Fourier.RectangleSchedule.UnitGrid
