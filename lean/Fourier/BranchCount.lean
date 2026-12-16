import Fourier.Incidence

/-!
# Restriction of standard tableaux by their last entry

Deleting the largest entry gives a tableau on one of the immediate
predecessors. Conversely, every such tableau has a unique extension to
the specified larger shape. The counting identity includes empty levels.
-/

noncomputable section
namespace Fourier.Contents
open scoped Classical

variable {n : ℕ} {μ : Shape n} {ν : Shape (n+1)}

namespace Tableau

/-- An injective list of the right length exhausts the shape. -/
private def fromList (μ : Shape n) (f : Fin n → Cell) (mem : ∀ i, f i ∈ μ.val)
    (inj : Function.Injective f) (order : ∀ i j, f i < f j → i < j) : Tableau μ := by
  let g : Fin n → ↥μ.val.cells := fun i => ⟨f i, mem i⟩
  have bij : Function.Bijective g := by
    apply (Fintype.bijective_iff_injective_and_card g).mpr
    refine ⟨fun i j h => inj (congrArg Subtype.val h), ?_⟩
    rw [Fintype.card_fin, Fintype.card_coe]
    exact μ.property.symm
  exact ⟨Equiv.ofBijective g bij, order⟩

theorem extend (T : Tableau μ) (h : μ.val ≤ ν.val) :
    ∃ U : Tableau ν, ∀ i : Fin n, U.box i.castSucc = T.box i := by
  have hs : μ.val.cells ⊂ ν.val.cells := by
    refine ⟨h, fun hr => ?_⟩
    have bad := Finset.card_le_card hr
    change ν.val.card ≤ μ.val.card at bad
    rw [ν.property, μ.property] at bad
    omega
  obtain ⟨c, hc, hc'⟩ := Finset.exists_of_ssubset hs
  have fresh (i) : c ≠ T.box i := fun hi => hc' (hi.symm ▸ (T.val i).property)
  let f : Fin (n+1) → Cell := Fin.lastCases c T.box
  have last : f (Fin.last n) = c := Fin.lastCases_last
  have prev (i : Fin n) : f i.castSucc = T.box i := Fin.lastCases_castSucc i
  have mem (i) : f i ∈ ν.val := by
    cases i using Fin.lastCases with
    | last => rw [last]; exact hc
    | cast i => rw [prev]; exact h (T.val i).property
  have inj : Function.Injective f := by
    intro i j
    cases i using Fin.lastCases <;> cases j using Fin.lastCases
    · exact fun _ => rfl
    · rw [last, prev]; exact fun e => (fresh _ e).elim
    · rw [last, prev]; exact fun e => (fresh _ e.symm).elim
    · rw [prev, prev]; exact fun e => congrArg Fin.castSucc (T.box_injective e)
  have order (i j) : f i < f j → i < j := by
    cases i using Fin.lastCases <;> cases j using Fin.lastCases
    · simp
    · rw [last, prev]
      exact fun e => (hc' (μ.val.isLowerSet e.le (T.val _).property)).elim
    · exact fun _ => Fin.castSucc_lt_last _
    · rw [prev, prev]
      exact fun e => Fin.castSucc_lt_castSucc_iff.mpr (T.property _ _ e)
  exact ⟨fromList ν f mem inj order, prev⟩

/-- The first n entries already determine a tableau of a fixed shape
of size n+1. Its remaining cell is forced by surjectivity. -/
theorem ext_prefix {S T : Tableau ν}
    (h : ∀ i : Fin n, S.box i.castSucc = T.box i.castSucc) : S = T := by
  apply ext
  intro i
  cases i using Fin.lastCases with
  | cast k => exact h k
  | last =>
    obtain ⟨j, hj⟩ := (T.mem_iff _).mp (S.val (Fin.last n)).property
    cases j using Fin.lastCases with
    | last => exact hj.symm
    | cast j => exact ((Fin.castSucc_lt_last j).ne (S.box_injective ((h j).trans hj))).elim

/-- The initial segment is itself a lower set with exactly n cells. -/
theorem restrictLast (U : Tableau ν) :
    ∃ (μ : Shape n) (T : Tableau μ), μ.val ≤ ν.val ∧
      ∀ i : Fin n, U.box i.castSucc = T.box i := by
  let f : Fin n → Cell := fun i => U.box i.castSucc
  have inj : Function.Injective f := U.box_injective.comp (Fin.castSucc_injective _)
  let A := Finset.univ.image f
  have ha : (A : Set Cell) = U.initial n := by
    ext c
    simp only [A, Finset.mem_coe, Finset.mem_image, Finset.mem_univ, true_and, initial,
      Set.mem_setOf_eq]
    exact ⟨fun ⟨i,h⟩ => ⟨i.castSucc, i.isLt, h⟩, fun ⟨i,hi,h⟩ => ⟨⟨i.val,hi⟩,h⟩⟩
  let shape : YoungDiagram := ⟨A, by rw [ha]; exact U.initial_lower n⟩
  have size : shape.card = n := by
    change (Finset.univ.image f).card = n
    rw [Finset.card_image_of_injective _ inj, Finset.card_univ, Fintype.card_fin]
  let μ : Shape n := ⟨shape, size⟩
  have mem (i) : f i ∈ μ.val := Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩
  have order (i j) (h : f i < f j) : i < j :=
    Fin.castSucc_lt_castSucc_iff.mp (U.property _ _ h)
  refine ⟨μ, fromList μ f mem inj order, ?_, fun _ => rfl⟩
  intro c hc
  change c ∈ (A : Set Cell) at hc
  rw [ha] at hc
  obtain ⟨i, _, rfl⟩ := hc
  exact (U.val i).property

end Tableau

/-- Tableau together with a proof its shape is a predecessor of ν. -/
abbrev Predecessor (ν : Shape (n+1)) :=
  Σ μ : Shape n, {_T : Tableau μ // μ.val ≤ ν.val}

private def fillLast (ν : Shape (n+1)) (a : Predecessor ν) : Tableau ν :=
  (a.2.val.extend a.2.property).choose

private theorem fillLast_box (ν : Shape (n+1)) (a : Predecessor ν) (i : Fin n) :
    (fillLast ν a).box i.castSucc = a.2.val.box i :=
  (a.2.val.extend a.2.property).choose_spec i

/-- Adding the missing cell is a bijection. -/
def branchEquiv (ν : Shape (n+1)) : Predecessor ν ≃ Tableau ν := by
  apply Equiv.ofBijective (fillLast ν)
  constructor
  · rintro ⟨μ, T, h⟩ ⟨κ, S, k⟩ eq
    have hb (i : Fin n) : T.box i = S.box i := by
      have he := congrArg (fun U : Tableau ν => U.box i.castSucc) eq
      exact (fillLast_box ν ⟨μ,T,h⟩ i).symm.trans (he.trans (fillLast_box ν ⟨κ,S,k⟩ i))
    have hs : μ = κ := by
      apply Subtype.ext
      apply SetLike.ext
      intro c
      rw [T.mem_iff, S.mem_iff]
      exact exists_congr fun i => by rw [hb i]
    subst κ
    rw [Tableau.ext hb]
  · intro U
    obtain ⟨μ, T, h, he⟩ := U.restrictLast
    exact ⟨⟨μ, T, h⟩, Tableau.ext_prefix fun i => (fillLast_box ν ⟨μ,T,h⟩ i).trans (he i).symm⟩

/-- Extending a tableau leaves the positions of all earlier cells unchanged. -/
theorem branchEquiv_box (ν : Shape (n+1)) (a : Predecessor ν) (i : Fin n) :
    (branchEquiv ν a).box i.castSucc = a.2.val.box i :=
  fillLast_box ν a i

/-- Counts branch down one level, with multiplicity one on each edge. -/
theorem branch_down (ν : Shape (n+1)) :
    Fintype.card (Tableau ν) =
      ∑ μ : Shape n, inc μ ν * Fintype.card (Tableau μ) := by
  rw [← Fintype.card_congr (branchEquiv ν)]
  unfold Predecessor
  rw [Fintype.card_sigma]
  apply Finset.sum_congr rfl
  intro μ _
  rw [Fintype.card_subtype]
  by_cases h : μ.val ≤ ν.val <;> simp [inc, h]

end Fourier.Contents
