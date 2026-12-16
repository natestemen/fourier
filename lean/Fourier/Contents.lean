import Mathlib.Combinatorics.Young.YoungDiagram
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Real.Basic

/-!
# Content sequences distinguish all standard Young tableaux

Rows and columns start at zero, so the content of a cell is still its
column minus its row. A tableau lists the cells of a mathlib Young diagram
in an order extending the product order. At each step all cells strictly
northwest of the next cell (in the product order) are already present.

The final injectivity statement matches the `separates` field of
`Fourier.Schur.Spectrum` with tableau indices and observables indexed by
`Fin n`. It makes no assumption that the two shapes are equal.
-/

namespace Fourier.Contents

abbrev Cell := ℕ × ℕ
abbrev Shape (n : ℕ) := {μ : YoungDiagram // μ.card = n}

variable {n : ℕ} {μ ν : Shape n}

/-- The entries in a standard tableau, listed from smallest to largest. -/
def Tableau (μ : Shape n) :=
  {f : Fin n ≃ ↥μ.val.cells // ∀ i j, (f i).val < (f j).val → i < j}

namespace Tableau

def box (T : Tableau μ) (i : Fin n) : Cell := (T.val i).val

theorem box_injective (T : Tableau μ) : Function.Injective T.box :=
  fun _ _ h => T.val.injective (Subtype.ext h)

theorem ext {S T : Tableau μ} (h : ∀ i, S.box i = T.box i) : S = T :=
  Subtype.ext (Equiv.ext fun i => Subtype.ext (h i))

noncomputable instance (μ : Shape n) : Fintype (Tableau μ) :=
  Fintype.ofInjective (fun T : Tableau μ => fun i => T.val i)
    (fun _ _ h => ext fun i => congrArg Subtype.val (congrFun h i))

theorem mem_iff (T : Tableau μ) (c : Cell) : c ∈ μ.val ↔ ∃ i, T.box i = c := by
  constructor
  · intro hc
    obtain ⟨i, hi⟩ := T.val.surjective ⟨c, hc⟩
    exact ⟨i, congrArg Subtype.val hi⟩
  · rintro ⟨i, rfl⟩
    exact (T.val i).property

/-- Every strict predecessor of a box was present before its insertion. -/
theorem earlier (T : Tableau μ) (i : Fin n) {c : Cell} (hc : c < T.box i) :
    ∃ j < i, T.box j = c := by
  have hm : c ∈ μ.val := μ.val.isLowerSet hc.le (T.val i).property
  obtain ⟨j, rfl⟩ := (T.mem_iff c).mp hm
  exact ⟨j, T.property j i hc, rfl⟩

def initial (T : Tableau μ) (k : ℕ) : Set Cell :=
  {c | ∃ i : Fin n, i.val < k ∧ T.box i = c}

theorem initial_empty (T : Tableau μ) : T.initial 0 = ∅ := by
  ext c
  simp [initial]

theorem initial_full (T : Tableau μ) : T.initial n = (μ.val : Set Cell) := by
  apply Set.ext
  intro c
  change (∃ i : Fin n, i.val < n ∧ T.box i = c) ↔ c ∈ μ.val
  rw [T.mem_iff]
  exact exists_congr fun i => and_iff_right i.isLt

theorem initial_lower (T : Tableau μ) (k : ℕ) : IsLowerSet (T.initial k) := by
  rintro c d h ⟨i, hi, rfl⟩
  rcases h.eq_or_lt with he | hl
  · exact ⟨i, hi, he.symm⟩
  · obtain ⟨j, hj, he⟩ := T.earlier i hl
    exact ⟨j, lt_trans (Fin.lt_def.mp hj) hi, he⟩

theorem fresh (T : Tableau μ) (i : Fin n) : T.box i ∉ T.initial i.val := by
  rintro ⟨j, hj, he⟩
  exact (ne_of_lt (Fin.lt_def.mpr hj)) (T.box_injective he)

theorem insert_step (T : Tableau μ) (i : Fin n) :
    T.initial (i.val + 1) = insert (T.box i) (T.initial i.val) := by
  apply Set.ext
  intro c
  constructor
  · rintro ⟨j, hj, rfl⟩
    rcases (Nat.lt_succ_iff.mp hj).eq_or_lt with he | hl
    · exact Or.inl (congrArg T.box (Fin.ext he))
    · exact Or.inr ⟨j, hl, rfl⟩
  · rintro (he | ⟨j, hj, he⟩)
    · exact ⟨i, Nat.lt_succ_self _, he.symm⟩
    · exact ⟨j, Nat.lt_succ_of_lt hj, he⟩

def content (T : Tableau μ) (i : Fin n) : ℤ :=
  ((T.box i).2 : ℤ) - (T.box i).1

/-- If the prefixes agree, neither new box can strictly precede the other. -/
private theorem no_predecessor (S : Tableau μ) (T : Tableau ν) {i : Fin n}
    (h : ∀ j < i, S.box j = T.box j) : ¬ S.box i < T.box i := by
  intro hl
  obtain ⟨j, hj, he⟩ := T.earlier i hl
  exact (ne_of_lt hj) (S.box_injective ((h j hj).trans he))

/-- Cells on a common diagonal are comparable. A first difference in the
chain is therefore impossible if both new boxes have the same content. -/
theorem boxes_of_contents (S : Tableau μ) (T : Tableau ν)
    (h : ∀ i, S.content i = T.content i) (i : Fin n) : S.box i = T.box i := by
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    have hd := h i
    unfold content at hd
    have hc : S.box i ≤ T.box i ∨ T.box i ≤ S.box i := by
      simp only [Prod.le_def]
      omega
    rcases hc with hle | hle
    · exact hle.eq_or_lt.resolve_right (S.no_predecessor T ih)
    · exact (hle.eq_or_lt.resolve_right (T.no_predecessor S fun j hj => (ih j hj).symm)).symm

end Tableau

/-- Real-valued observables in the signature used by the spectral criterion. -/
def eigen (μ : Shape n) (T : Tableau μ) (i : Fin n) : ℝ := T.content i

theorem separates (n : ℕ) :
    Function.Injective (fun z : Σ μ : Shape n, Tableau μ => eigen z.1 z.2) := by
  rintro ⟨μ, S⟩ ⟨ν, T⟩ he
  have hc : ∀ i, S.content i = T.content i :=
    fun i => Int.cast_injective (α := ℝ) (congrFun he i)
  have hb := S.boxes_of_contents T hc
  have hm : μ = ν := by
    apply Subtype.ext
    apply SetLike.ext
    intro c
    rw [S.mem_iff, T.mem_iff]
    exact exists_congr fun i => by rw [hb i]
  subst ν
  rw [Tableau.ext hb]

end Fourier.Contents
