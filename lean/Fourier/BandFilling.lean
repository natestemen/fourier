import Fourier.Contents
import Mathlib.Tactic.Ring

/-!
# Refilling a translated straight band

A consecutive interval of labels of a standard tableau may occupy a
translate of an entire straight diagram. Once one filling is possible,
all standard fillings are possible with the exterior fixed.
-/

namespace Fourier.Contents

/-- A consecutive carrier inside a larger tableau. The observable shift
is independent of the filling and the labels outside the band stay fixed
in the joint spectrum. -/
structure Band {n m : ℕ} (μ : Shape n) (ν : Shape m) where
  slot : Fin n → Fin m
  offset : ℕ
  pos : ∀ i, (slot i).val = offset + i.val
  fill : Tableau μ → Tableau ν
  shift : ℝ
  inside : ∀ T i, eigen ν (fill T) (slot i) = eigen μ T i + shift
  outside : ∀ S T j, j ∉ Set.range slot → eigen ν (fill S) j = eigen ν (fill T) j

noncomputable section
namespace Band
open scoped Classical

variable {n m : ℕ} {μ : Shape n} {ν : Shape m}
    {slot : Fin n → Fin m} {offset : ℕ}

/-- Ambient coordinates of a cell after a common translation. -/
def translate (row col : ℕ) (c : Cell) : Cell := (c.1 + row, c.2 + col)

private theorem translate_inj (row col : ℕ) : Function.Injective (translate row col) := by
  intro a b h
  exact Prod.ext (Nat.add_right_cancel (congrArg Prod.fst h))
    (Nat.add_right_cancel (congrArg Prod.snd h))

private theorem translate_lt (row col : ℕ) {a b : Cell} :
    translate row col a < translate row col b ↔ a < b := by
  rw [lt_iff_le_not_ge, lt_iff_le_not_ge]
  simp [translate, Prod.le_def]

private theorem slot_inj (p : ∀ i, (slot i).val = offset + i.val) : Function.Injective slot := by
  intro i k h
  have eq := congrArg Fin.val h
  rw [p i,p k] at eq
  exact Fin.ext (Nat.add_left_cancel eq)

/-- All exterior positions lie strictly before or after the whole interval. -/
private theorem exterior (p : ∀ i, (slot i).val = offset + i.val) {j : Fin m}
    (hj : j ∉ Set.range slot) : j.val < offset ∨ offset + n ≤ j.val := by
  by_contra! h
  let k : Fin n := ⟨j.val - offset, by omega⟩
  apply hj
  refine ⟨k, Fin.ext ?_⟩
  rw [p]
  dsimp [k]
  omega

variable (U : Tableau ν) (row col : ℕ)

/-- Every translated cell occurs among the n indicated positions.
Since the shape has n cells and the ambient tableau is injective, these
are all positions in the band. -/
def Covers (μ : Shape n) (slot : Fin n → Fin m) : Prop :=
  ∀ a ∈ μ.val, ∃ i, U.box (slot i) = translate row col a

private def place (slot : Fin n → Fin m) (T : Tableau μ) (j : Fin m) : Cell :=
  if h : j ∈ Set.range slot then translate row col (T.box h.choose) else U.box j

variable (p : ∀ i, (slot i).val = offset + i.val) (cover : Covers U row col μ slot)

include p in
private theorem place_inside (T : Tableau μ) (i : Fin n) :
    place U row col slot T (slot i) = translate row col (T.box i) := by
  have h : slot i ∈ Set.range slot := ⟨i,rfl⟩
  rw [place, dif_pos h, slot_inj p h.choose_spec]

private theorem place_outside (T : Tableau μ) (j : Fin m) (hj : j ∉ Set.range slot) :
    place U row col slot T j = U.box j := dif_neg hj

include cover in
private theorem locate (T : Tableau μ) (i : Fin n) :
    ∃ k, U.box (slot k) = translate row col (T.box i) :=
  cover _ (T.val i).property

include cover p in
private theorem place_mem (T : Tableau μ) (j : Fin m) : place U row col slot T j ∈ ν.val := by
  by_cases hj : j ∈ Set.range slot
  · obtain ⟨i,rfl⟩ := hj
    obtain ⟨k,hk⟩ := locate U row col cover T i
    rw [place_inside U row col p, ← hk]
    exact (U.val _).property
  rw [place_outside _ _ _ _ _ hj]
  exact (U.val _).property

include cover in
private theorem disjoint (T : Tableau μ) (i : Fin n) {j : Fin m} (hj : j ∉ Set.range slot) :
    translate row col (T.box i) ≠ U.box j := by
  obtain ⟨k,hk⟩ := locate U row col cover T i
  exact fun h => hj ⟨k, U.box_injective (hk.trans h)⟩

include cover p in
private theorem place_inj (T : Tableau μ) : Function.Injective (place U row col slot T) := by
  intro i j h
  by_cases hi : i ∈ Set.range slot
  · obtain ⟨a,rfl⟩ := hi
    rw [place_inside U row col p] at h
    by_cases hj : j ∈ Set.range slot
    · obtain ⟨b,rfl⟩ := hj
      rw [place_inside U row col p] at h
      exact congrArg slot (T.box_injective (translate_inj row col h))
    rw [place_outside _ _ _ _ _ hj] at h
    exact (disjoint U row col cover T a hj h).elim
  rw [place_outside _ _ _ _ _ hi] at h
  by_cases hj : j ∈ Set.range slot
  · obtain ⟨b,rfl⟩ := hj
    rw [place_inside U row col p] at h
    exact (disjoint U row col cover T b hi h.symm).elim
  rw [place_outside _ _ _ _ _ hj] at h
  exact U.box_injective h

include cover p in
private theorem place_order (T : Tableau μ) (i j : Fin m)
    (h : place U row col slot T i < place U row col slot T j) : i < j := by
  by_cases hi : i ∈ Set.range slot
  · obtain ⟨a,rfl⟩ := hi
    rw [place_inside U row col p] at h
    by_cases hj : j ∈ Set.range slot
    · obtain ⟨b,rfl⟩ := hj
      rw [place_inside U row col p, translate_lt] at h
      have := T.property a b h
      have := p a
      have := p b
      omega
    obtain ⟨k,hk⟩ := locate U row col cover T a
    rw [place_outside _ _ _ _ _ hj, ← hk] at h
    have lt := U.property _ _ h
    have := exterior p hj
    have := p a
    have := p k
    omega
  rw [place_outside _ _ _ _ _ hi] at h
  by_cases hj : j ∈ Set.range slot
  · obtain ⟨b,rfl⟩ := hj
    obtain ⟨k,hk⟩ := locate U row col cover T b
    rw [place_inside U row col p, ← hk] at h
    have lt := U.property _ _ h
    have := exterior p hi
    have := p b
    have := p k
    omega
  rw [place_outside _ _ _ _ _ hj] at h
  exact U.property _ _ h

private def refill (T : Tableau μ) : Tableau ν := by
  let g : Fin m → ↥ν.val.cells := fun i => ⟨place U row col slot T i, place_mem U row col p cover T i⟩
  have hg : Function.Bijective g := by
    apply (Fintype.bijective_iff_injective_and_card g).mpr
    refine ⟨fun i j h => place_inj U row col p cover T (congrArg Subtype.val h), ?_⟩
    rw [Fintype.card_fin, Fintype.card_coe]
    exact ν.property.symm
  exact ⟨Equiv.ofBijective g hg, place_order U row col p cover T⟩

/-- Every straight translated band can be refilled without disturbing
the exterior. The offset controls labels, while row and col control cells. -/
def ofTranslate : Band μ ν where
  slot := slot
  offset := offset
  pos := p
  fill := refill U row col p cover
  shift := (col : ℝ) - row
  inside := by
    intro T i
    have hb : (refill U row col p cover T).box (slot i) = translate row col (T.box i) :=
      place_inside U row col p T i
    simp only [eigen, Tableau.content, hb, translate, Nat.cast_add, Int.cast_sub,
      Int.cast_add, Int.cast_natCast]
    ring
  outside := by
    intro S T j hj
    have hb (A : Tableau μ) : (refill U row col p cover A).box j = U.box j :=
      place_outside U row col A j hj
    simp only [eigen, Tableau.content, hb]

theorem ofTranslate_inside (T : Tableau μ) (i : Fin n) :
    ((ofTranslate U row col p cover).fill T).box (slot i) = translate row col (T.box i) :=
  place_inside U row col p T i

theorem ofTranslate_outside (T : Tableau μ) (j : Fin m) (hj : j ∉ Set.range slot) :
    ((ofTranslate U row col p cover).fill T).box j = U.box j :=
  place_outside U row col T j hj

/-- A given standard reference filling also supplies the geometric premise. -/
theorem covers_of_reference (T₀ : Tableau μ)
    (h : ∀ i, U.box (slot i) = translate row col (T₀.box i)) :
    Covers U row col μ slot := by
  intro c hc
  obtain ⟨i,rfl⟩ := (T₀.mem_iff c).mp hc
  exact ⟨i,h i⟩

/-- Reusing the original filling reproduces every box of the ambient tableau. -/
theorem ofTranslate_reference (T₀ : Tableau μ)
    (h : ∀ i, U.box (slot i) = translate row col (T₀.box i)) :
    (ofTranslate U row col p cover).fill T₀ = U := by
  apply Tableau.ext
  intro j
  by_cases hj : j ∈ Set.range slot
  · obtain ⟨i,rfl⟩ := hj
    exact (ofTranslate_inside U row col p cover T₀ i).trans (h i).symm
  exact ofTranslate_outside U row col p cover T₀ j hj

include p cover in
/-- The footprint condition also reconstructs the original straight filling. -/
theorem reference_of_cover :
    ∃ T : Tableau μ, ∀ i, U.box (slot i) = translate row col (T.box i) := by
  let g : ↥μ.val.cells → Fin n := fun c => (cover c.val c.property).choose
  have cell (a : ↥μ.val.cells) : U.box (slot (g a)) = translate row col a.val :=
    (cover a.val a.property).choose_spec
  have hg : Function.Bijective g := by
    apply (Fintype.bijective_iff_injective_and_card g).mpr
    constructor
    · intro a b eq
      apply Subtype.ext
      apply translate_inj row col
      rw [← cell a, ← cell b, eq]
    · rw [Fintype.card_coe, Fintype.card_fin]
      exact μ.property
  let f : Fin n ≃ ↥μ.val.cells := (Equiv.ofBijective g hg).symm
  have pos (i : Fin n) : U.box (slot i) = translate row col (f i).val := by
    have gi : g (f i) = i := (Equiv.ofBijective g hg).apply_symm_apply i
    exact (congrArg (fun j => U.box (slot j)) gi).symm.trans (cell (f i))
  refine ⟨⟨f, ?_⟩, pos⟩
  intro i j h
  have hl : U.box (slot i) < U.box (slot j) := by
    rw [pos, pos, translate_lt]
    exact h
  have ho := U.property _ _ hl
  have := p i
  have := p j
  omega

/-- The image is exactly the set of ambient tableaux with this fixed exterior. -/
theorem ofTranslate_range (V : Tableau ν) :
    V ∈ Set.range (ofTranslate U row col p cover).fill ↔
      ∀ j, j ∉ Set.range slot → V.box j = U.box j := by
  constructor
  · rintro ⟨T,rfl⟩
    exact ofTranslate_outside U row col p cover T
  intro fixed
  have hv : Covers V row col μ slot := by
    intro c hc
    obtain ⟨i,hi⟩ := cover c hc
    obtain ⟨j,hj⟩ := (V.mem_iff (U.box (slot i))).mp (U.val _).property
    have hj' : j ∈ Set.range slot := by
      by_contra he
      rw [fixed _ he] at hj
      exact he ⟨i, (U.box_injective hj).symm⟩
    obtain ⟨k,rfl⟩ := hj'
    exact ⟨k, hj.trans hi⟩
  obtain ⟨T,ht⟩ := reference_of_cover V row col p hv
  refine ⟨T, Tableau.ext ?_⟩
  intro j
  by_cases h : j ∈ Set.range slot
  · obtain ⟨i,rfl⟩ := h
    exact (ofTranslate_inside U row col p cover T i).trans (ht i).symm
  exact (ofTranslate_outside U row col p cover T j h).trans (fixed j h).symm

end Band
end
end Fourier.Contents
