import Fourier.DetourOverlap

/-!
# Reading a legal strip order from an extending tableau

The fixed prefix exhausts the smaller diagram. The remaining positions
therefore enumerate exactly the skew cells. In their tableau order a
comparable pair has decreasing signed contents, while an incomparable
pair has an integer content gap of magnitude at least two.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.StripSeed
open Contents Equiv Strip Triangular

variable {m n h : ℕ} {κ : Shape m} {ν : Shape n} {s : Orientation}

/-- Agreement of the entire lower tableau with the initial segment. -/
def Extends (T : Tableau κ) (U : Tableau ν) : Prop :=
  ∀ (i : Fin n) (j : Fin m), i.val = j.val → U.box i = T.box j

theorem Extends.skew_mem {T : Tableau κ} {U : Tableau ν} (pre : Extends T U)
    (i : Fin n) (hi : m ≤ i.val) : U.box i ∈ ν.val.cells \ κ.val.cells := by
  refine Finset.mem_sdiff.mpr ⟨(U.val i).property, ?_⟩
  intro hm
  obtain ⟨j,hj⟩ := (T.mem_iff _).mp hm
  let k : Fin n := ⟨j.val,by omega⟩
  have hk : k.val = j.val := rfl
  have eq := U.box_injective ((pre k j hk).trans hj)
  omega

private theorem legal_pair (v : Valid s κ.val ν.val) (U : Tableau ν)
    {i j : Fin n} (lt : i < j)
    (hi : U.box i ∈ ν.val.cells \ κ.val.cells)
    (hj : U.box j ∈ ν.val.cells \ κ.val.cells) :
    (code s (U.box j) : ℝ) - code s (U.box i) < 0 ∨
      1 < (code s (U.box j) : ℝ) - code s (U.box i) := by
  have ne := U.box_injective.ne lt.ne
  by_cases he : U.box i ≤ U.box j
  · exact Or.inl (sub_neg.mpr (Int.cast_lt.mpr (v.anti hi hj (lt_of_le_of_ne he ne))))
  have hr : ¬ U.box j ≤ U.box i := fun e =>
    lt.not_gt (U.property j i (lt_of_le_of_ne e ne.symm))
  have hn : code s (U.box j) - code s (U.box i) < 0 ∨
      1 < code s (U.box j) - code s (U.box i) := by
    simp only [Prod.le_def] at he hr
    cases s <;> simp only [code] <;> omega
  rcases hn with hn | hn
  · left
    exact_mod_cast hn
  · right
    exact_mod_cast hn

/-- Every extending tableau reads as a legal permutation of the
canonical sorted list. This also covers a suffix of length zero. -/
theorem extends_order (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ)
    (U : Tableau ν) (pre : Extends T U) :
    ∃ τ : Perm (Fin h), Legal (v.labels (length_eq κ ν len) ∘ τ) ∧
      ∀ i : Fin h, U.box ((band m n h len.ge).slot i) =
        (v.order (length_eq κ ν len) (τ i)).val := by
  let A := band m n h len.ge
  let E := v.order (length_eq κ ν len)
  let f : Fin h → ↥(ν.val.cells \ κ.val.cells) :=
    fun i => ⟨U.box (A.slot i), pre.skew_mem _ (Nat.le_add_right m i.val)⟩
  have inj : Function.Injective f := by
    intro i j he
    have hp : (f i).val = (f j).val := congrArg Subtype.val he
    exact A.inj (U.box_injective hp)
  let τ : Perm (Fin h) := Equiv.ofBijective (E.symm ∘ f)
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨E.symm.injective.comp inj, rfl⟩)
  have eq (i : Fin h) : U.box (A.slot i) = (E (τ i)).val :=
    congrArg Subtype.val (E.apply_symm_apply (f i)).symm
  refine ⟨τ, ?_, eq⟩
  intro i j lt
  have hij : A.slot i < A.slot j := Nat.add_lt_add_left lt m
  have he := legal_pair v U hij (f i).property (f j).property
  rw [eq, eq] at he
  exact he

end Fourier.Young.StripSeed
