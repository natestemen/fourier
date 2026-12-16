import Fourier.SingletonBand

/-!
# Skew Young matrices independent of the ambient tableau

A word of adjacent interchanges computes each interval entry from the
two restricted content words. No extension past a forbidden tableau
order contributes, because the local square root then vanishes. In
particular the same matrix works at every placement of a skew word,
with arbitrary fixed prefix and suffix.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.UnitGrid.Skew
open Contents Young Strip Word Equiv

variable {n h : ℕ} {μ : Shape n} (A : Interval n h)

def splice (w : Word.W n) (v : Word.W h) : Word.W n := Function.extend A.slot v w

theorem at_slot (w : Word.W n) (v : Word.W h) (i : Fin h) : splice A w v (A.slot i) = v i :=
  A.inj.extend_apply _ _ _

theorem off_slot (w : Word.W n) (v : Word.W h) (i : Fin n) (h : i ∉ Set.range A.slot) :
    splice A w v i = w i := Function.extend_apply' _ _ i h

theorem flip_splice (i j : Fin h) (w : Word.W n) (v : Word.W h) :
    Word.flip (A.slot i) (A.slot j) (splice A w v) = splice A w (Word.flip i j v) := by
  funext t
  by_cases e : t ∈ Set.range A.slot
  · obtain ⟨t,rfl⟩ := e
    have he : swap (A.slot i) (A.slot j) (A.slot t) = A.slot (swap i j t) := by
      simp only [swap_apply_def,A.inj.eq_iff]
      split_ifs <;> rfl
    rw [Word.flip,he,at_slot,at_slot]
    rfl
  · rw [Word.flip,swap_apply_of_ne_of_ne (fun h => e ⟨i,h.symm⟩) (fun h => e ⟨j,h.symm⟩),
      off_slot _ _ _ _ e,off_slot _ _ _ _ e]

theorem step_splice (i j : Fin h) (w : Word.W n) (f : Word.W n → ℝ) :
    (fun v => Word.step (A.slot i) (A.slot j) f (splice A w v)) =
      Word.step i j (fun v => f (splice A w v)) := by
  funext v
  simp only [Word.step,Word.gap,at_slot,flip_splice]

theorem splice_same (w : Word.W n) : splice A w (w ∘ A.slot) = w := by
  funext i
  by_cases h : i ∈ Set.range A.slot
  · obtain ⟨t,rfl⟩ := h
    exact at_slot _ _ _ _
  · exact off_slot _ _ _ _ h

/-- A single operator on short words, simultaneously valid in every
ambient skew shape and at every offset. -/
theorem lift (u : GroupN h) :
    ∃ F : (Word.W h → ℝ) → Word.W h → ℝ, ∀ {n : ℕ} (A : Interval n h) (μ : Shape n)
      (f : Word.W n → ℝ) (T : Tableau μ),
      ((representation n).rep μ (A.embed u) *ᵥ Young.restrict μ f) T =
        F (fun v => f (splice A (eigen μ T) v)) (eigen μ T ∘ A.slot) := by
  induction u using PermLift.induction with
  | one =>
    refine ⟨id,fun A μ f T => ?_⟩
    rw [map_one,(representation _).one,Matrix.one_mulVec,id,splice_same]
    rfl
  | step u i j adj ih =>
    obtain ⟨F,hF⟩ := ih
    refine ⟨fun f => F (Word.step i j f), fun A μ f T => ?_⟩
    rw [map_mul,A.embed_swap,(representation _).mul,← Matrix.mulVec_mulVec,
      representation_swap _ _ _ (A.adj i j adj),Young.action μ (A.adj i j adj),
      hF,step_splice]

def entry (u : GroupN h) (output input : Word.W h) :=
  (lift u).choose (fun w => if w = input then 1 else 0) output

def Exterior (T S : Tableau μ) : Prop :=
  ∀ i : Fin n, i ∉ Set.range A.slot → T.box i = S.box i

theorem outside (u : GroupN h) (T S : Tableau μ)
    (nz : (representation n).rep μ (A.embed u) T S ≠ 0) : Exterior A T S := by
  intro i hi
  induction u using PermLift.induction generalizing T S with
  | one =>
    rw [map_one,(representation _).one,Matrix.one_apply] at nz
    split at nz
    · subst S; rfl
    · contradiction
  | step u k l adj ih =>
    rw [map_mul,A.embed_swap,(representation _).mul,Matrix.mul_apply] at nz
    obtain ⟨R,_,hr⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
    rw [ih T R (left_ne_zero_of_mul hr)]
    by_cases h : R = S
    · rw [h]
    have g := right_ne_zero_of_mul hr
    rw [representation_swap _ _ _ (A.adj k l adj)] at g
    rw [generator_support (A.adj k l adj) R S h g i,
      swap_apply_of_ne_of_ne (fun e => hi ⟨k,e.symm⟩) (fun e => hi ⟨l,e.symm⟩)]

theorem matrix_entry (u : GroupN h) (T S : Tableau μ) :
    (representation n).rep μ (A.embed u) T S =
      if Exterior A T S then entry u (eigen μ T ∘ A.slot) (eigen μ S ∘ A.slot) else 0 := by
  split
  · rename_i ext
    have eq (v : Word.W h) : splice A (eigen μ T) v = eigen μ S ↔ v = eigen μ S ∘ A.slot := by
      constructor
      · intro e
        funext i
        rw [Function.comp_apply,← e,at_slot]
      · rintro rfl
        funext i
        by_cases h : i ∈ Set.range A.slot
        · obtain ⟨i,rfl⟩ := h
          exact at_slot _ _ _ _
        · rw [off_slot _ _ _ _ h]
          simp only [eigen,Tableau.content,ext _ h]
    have he := (lift u).choose_spec A μ (fun w => if w = eigen μ S then 1 else 0) T
    simp only [eq] at he
    rw [entry,← he]
    simp [Matrix.mulVec,dotProduct,Young.restrict,(eigen_injective μ).eq_iff]
  · rename_i e
    exact by_contra (fun nz => e (outside A u T S nz))

end Fourier.RectangleSchedule.UnitGrid.Skew
