import Fourier.Incidence

/-!
# The differential identity for the Young lattice

For two distinct shapes of the same size, a common successor is forced
to be their union, and a common predecessor their intersection. On the
diagonal, every strict drop in row length gives both a removable cell
and an addable cell one row lower. The top row has one extra addition.
-/

noncomputable section
namespace Fourier.Contents

open scoped Classical
open YoungDiagram

namespace Corners

variable {n : ℕ}

/-- Consecutive comparable shapes differ by a unique cell. -/
private theorem oneBox {μ : Shape n} {ν : Shape (n+1)} (h : μ.val ≤ ν.val) :
    ∃ c : Cell, c ∉ μ.val.cells ∧ ν.val.cells = insert c μ.val.cells := by
  have hs : μ.val.cells ⊆ ν.val.cells := h
  have hd : (ν.val.cells \ μ.val.cells).card = 1 := by
    rw [Finset.card_sdiff_of_subset hs]
    change ν.val.card - μ.val.card = 1
    rw [μ.property, ν.property]
    omega
  obtain ⟨c,hc⟩ := Finset.card_eq_one.mp hd
  obtain ⟨ha,hb⟩ := Finset.mem_sdiff.mp (show c ∈ ν.val.cells \ μ.val.cells by simp [hc])
  refine ⟨c, hb, (Finset.eq_of_subset_of_card_le (Finset.insert_subset ha hs) ?_).symm⟩
  rw [Finset.card_insert_of_notMem hb]
  exact le_of_eq (ν.property.trans (congrArg Nat.succ μ.property.symm))

/-- A row whose last cell is removable. -/
abbrev Drop (μ : YoungDiagram) := {i : ℕ // μ.rowLen (i+1) < μ.rowLen i}

abbrev Lower (μ : Shape (n+1)) := {ν : Shape n // ν.val ≤ μ.val}
abbrev Upper (μ : Shape (n+1)) := {ν : Shape (n+2) // μ.val ≤ ν.val}

variable (μ : Shape (n+1))

def endCell (i : Drop μ.val) : Cell := (i.val, μ.val.rowLen i.val - 1)

theorem end_mem (i : Drop μ.val) : endCell μ i ∈ μ.val.cells := by
  apply mem_iff_lt_rowLen.mpr
  have := i.property
  omega

private theorem erase_lower (i : Drop μ.val) :
    IsLowerSet ((μ.val.cells.erase (endCell μ i)) : Set Cell) := by
  rintro ⟨s,d⟩ ⟨r,c⟩ hle hm
  obtain ⟨hne,hmem⟩ := Finset.mem_erase.mp hm
  obtain ⟨hr,hc⟩ := Prod.mk_le_mk.mp hle
  refine Finset.mem_erase.mpr ⟨?_,μ.val.up_left_mem hr hc hmem⟩
  intro eq
  have hrow : r = i.val := congrArg Prod.fst eq
  have hcol : c = μ.val.rowLen i.val - 1 := congrArg Prod.snd eq
  have hd : d < μ.val.rowLen s := mem_iff_lt_rowLen.mp hmem
  have drop := i.property
  have row : s = i.val := by
    by_contra h
    have := μ.val.rowLen_anti (i.val+1) s (by omega)
    omega
  apply hne
  unfold endCell
  rw [row] at hd
  exact Prod.ext row (by simp only; omega)

private def remove (i : Drop μ.val) : Lower μ :=
  ⟨⟨⟨μ.val.cells.erase (endCell μ i), erase_lower μ i⟩, by
      change (μ.val.cells.erase _).card = n
      rw [Finset.card_erase_of_mem (end_mem μ i)]
      exact congrArg Nat.pred μ.property⟩, Finset.erase_subset _ _⟩

private theorem remove_injective : Function.Injective (remove μ) := by
  intro i j hij
  have he : μ.val.cells.erase (endCell μ i) = μ.val.cells.erase (endCell μ j) :=
    congrArg (fun z : Lower μ => z.val.val.cells) hij
  have h : endCell μ i ∉ μ.val.cells.erase (endCell μ j) := by
    rw [← he]
    exact Finset.notMem_erase _ _
  have ce : endCell μ i = endCell μ j := by
    by_contra hn
    exact h (Finset.mem_erase.mpr ⟨hn, end_mem μ i⟩)
  exact Subtype.ext (congrArg Prod.fst ce)

private theorem remove_surjective : Function.Surjective (remove μ) := by
  intro ν
  obtain ⟨⟨r,c⟩, hc, he⟩ := oneBox ν.property
  have inside : (r,c) ∈ μ.val.cells := he.symm ▸ Finset.mem_insert_self _ _
  have hmax (s d : ℕ) (hr : r ≤ s) (hd : c ≤ d) (hne : (s,d) ≠ (r,c)) :
      ¬ d < μ.val.rowLen s := by
    intro hm
    have hmem : (s,d) ∈ μ.val.cells := mem_iff_lt_rowLen.mpr hm
    rw [he] at hmem
    exact hc (ν.val.val.up_left_mem hr hd ((Finset.mem_insert.mp hmem).resolve_left hne))
  have hright := hmax r (c+1) le_rfl (by omega) (by simp)
  have hbelow := hmax (r+1) c (by omega) le_rfl (by simp)
  have len : c < μ.val.rowLen r := mem_iff_lt_rowLen.mp inside
  let i : Drop μ.val := ⟨r, by omega⟩
  have ie : endCell μ i = (r,c) := Prod.ext rfl (by change μ.val.rowLen r - 1 = c; omega)
  refine ⟨i, Subtype.ext (Subtype.ext (YoungDiagram.ext ?_))⟩
  change μ.val.cells.erase (endCell μ i) = ν.val.val.cells
  rw [ie, he, Finset.erase_insert hc]

def newRow : Option (Drop μ.val) → ℕ
  | none => 0
  | some i => i.val + 1

private theorem newRow_injective : Function.Injective (newRow μ) := by
  rintro (_|i) (_|j) h <;> simp [newRow] at h ⊢
  exact Subtype.ext h

private theorem above (i : Option (Drop μ.val)) {r : ℕ} (hr : r < newRow μ i) :
    μ.val.rowLen (newRow μ i) < μ.val.rowLen r := by
  cases i with
  | none => exact (Nat.not_lt_zero _ hr).elim
  | some j => exact lt_of_lt_of_le j.property (μ.val.rowLen_anti r j.val (Nat.le_of_lt_succ hr))

def newCell (i : Option (Drop μ.val)) : Cell :=
  (newRow μ i, μ.val.rowLen (newRow μ i))

theorem newCell_out (i : Option (Drop μ.val)) : newCell μ i ∉ μ.val.cells := by
  simp [newCell, mem_iff_lt_rowLen]

private theorem insert_lower (i : Option (Drop μ.val)) :
    IsLowerSet (↑(insert (newCell μ i) μ.val.cells : Finset Cell) : Set Cell) := by
  rintro x ⟨r,c⟩ hle hm
  rcases Finset.mem_insert.mp hm with he | old
  · subst x
    obtain ⟨hr,hc⟩ := Prod.mk_le_mk.mp hle
    refine Finset.mem_insert.mpr ?_
    rcases hr.eq_or_lt with hr' | hr'
    · rcases hc.eq_or_lt with hc' | hc'
      · exact Or.inl (Prod.ext hr' hc')
      · exact Or.inr (mem_iff_lt_rowLen.mpr (hr'.symm ▸ hc'))
    · exact Or.inr (mem_iff_lt_rowLen.mpr (lt_of_le_of_lt hc (above μ i hr')))
  · exact Finset.mem_insert_of_mem (μ.val.isLowerSet hle old)

private def add (i : Option (Drop μ.val)) : Upper μ :=
  ⟨⟨⟨insert (newCell μ i) μ.val.cells, insert_lower μ i⟩, by
      change (insert _ μ.val.cells).card = n + 2
      rw [Finset.card_insert_of_notMem (newCell_out μ i)]
      exact congrArg Nat.succ μ.property⟩, Finset.subset_insert _ _⟩

private theorem add_injective : Function.Injective (add μ) := by
  intro i j hij
  have he : insert (newCell μ i) μ.val.cells = insert (newCell μ j) μ.val.cells :=
    congrArg (fun z : Upper μ => z.val.val.cells) hij
  have h : newCell μ i ∈ insert (newCell μ j) μ.val.cells := by
    rw [← he]
    exact Finset.mem_insert_self _ _
  have ce := (Finset.mem_insert.mp h).resolve_right (newCell_out μ i)
  exact newRow_injective μ (congrArg Prod.fst ce)

private theorem add_surjective : Function.Surjective (add μ) := by
  intro ν
  obtain ⟨⟨r,c⟩, hc, he⟩ := oneBox ν.property
  have inside : (r,c) ∈ ν.val.val.cells := he.symm ▸ Finset.mem_insert_self _ _
  have prev (s d : ℕ) (hr : s ≤ r) (hd : d ≤ c) (hne : (s,d) ≠ (r,c)) :
      d < μ.val.rowLen s := by
    have hmem : (s,d) ∈ ν.val.val.cells := ν.val.val.up_left_mem hr hd inside
    rw [he] at hmem
    exact mem_iff_lt_rowLen.mp ((Finset.mem_insert.mp hmem).resolve_left hne)
  have left : μ.val.rowLen r ≤ c := Nat.le_of_not_lt (fun h => hc (mem_iff_lt_rowLen.mpr h))
  have len : μ.val.rowLen r = c := by
    by_contra h
    exact (Nat.lt_irrefl _) (prev r (μ.val.rowLen r) le_rfl left (by simp [h]))
  have row : ∃ i, newRow μ i = r := by
    cases r with
    | zero => exact ⟨none,rfl⟩
    | succ s =>
      refine ⟨some ⟨s, ?_⟩, rfl⟩
      rw [len]
      exact prev s c (by omega) le_rfl (by simp)
  obtain ⟨i,hi⟩ := row
  refine ⟨i, Subtype.ext (Subtype.ext (YoungDiagram.ext ?_))⟩
  change insert (newCell μ i) μ.val.cells = ν.val.val.cells
  rw [newCell, hi, len, he]

/-- The removable boxes are the last cells of the strict row drops. -/
def dropEquiv : Drop μ.val ≃ Lower μ :=
  Equiv.ofBijective (remove μ) ⟨remove_injective μ, remove_surjective μ⟩

/-- The addable rows are row zero and the rows just below a strict drop. -/
def riseEquiv : Option (Drop μ.val) ≃ Upper μ :=
  Equiv.ofBijective (add μ) ⟨add_injective μ, add_surjective μ⟩

theorem drop_cells (i : Drop μ.val) :
    (dropEquiv μ i).val.val.cells = μ.val.cells.erase (endCell μ i) := rfl

theorem rise_cells (i : Option (Drop μ.val)) :
    (riseEquiv μ i).val.val.cells = insert (newCell μ i) μ.val.cells := rfl

theorem diagonal_count :
    Fintype.card (Upper μ) = Fintype.card (Lower μ) + 1 := by
  letI : Fintype (Drop μ.val) := Fintype.ofInjective _ (remove_injective μ)
  rw [← Fintype.card_congr (dropEquiv μ), ← Fintype.card_congr (riseEquiv μ),
    Fintype.card_option]

private theorem diagonal :
    (∑ κ : Shape (n+2), inc μ κ * inc μ κ) =
      (∑ ν : Shape n, inc ν μ * inc ν μ) + 1 := by
  have h := diagonal_count μ
  unfold Upper Lower at h
  rw [Fintype.card_subtype, Fintype.card_subtype, Finset.card_filter, Finset.card_filter] at h
  have idem {k : ℕ} (x : Shape k) (y : Shape (k+1)) : inc x y * inc x y = inc x y := by
    unfold inc
    split <;> decide
  simp only [idem]
  exact h

/-- A prescribed diagram occurs once at its own rank and nowhere else. -/
private theorem count_at_rank (δ : YoungDiagram) (k : ℕ) :
    (∑ κ : Shape k, if δ = κ.val then 1 else 0 : ℕ) = if δ.card = k then 1 else 0 := by
  by_cases hd : δ.card = k
  · let z : Shape k := ⟨δ,hd⟩
    rw [if_pos hd, Finset.sum_eq_single_of_mem z (Finset.mem_univ _) _]
    · exact if_pos rfl
    · intro b _ hb
      exact if_neg (fun he => hb (Subtype.ext he.symm))
  · rw [if_neg hd]
    exact Finset.sum_eq_zero fun b _ => if_neg (fun he =>
      hd ((congrArg YoungDiagram.card he).trans b.property))

private theorem off_diagonal (ν : Shape (n+1)) (hne : μ ≠ ν) :
    (∑ κ : Shape (n+2), inc μ κ * inc ν κ) =
      (∑ κ : Shape n, inc κ μ * inc κ ν) := by
  have no : ¬ ν.val ≤ μ.val := by
    intro h
    apply hne
    exact Subtype.ext (YoungDiagram.ext (Finset.eq_of_subset_of_card_le
      (cells_subset_iff.mpr h) (le_of_eq (μ.property.trans ν.property.symm)))).symm
  have join : μ.val < μ.val ⊔ ν.val :=
    lt_of_le_of_ne le_sup_left (fun h => no (le_sup_right.trans_eq h.symm))
  have meet : μ.val ⊓ ν.val < ν.val :=
    lt_of_le_of_ne inf_le_right (fun h => no (h.symm.le.trans inf_le_left))
  have uj : n+2 ≤ (μ.val ⊔ ν.val).card :=
    Nat.succ_le_of_lt (μ.property.symm.trans_lt (Finset.card_lt_card (cells_ssubset_iff.mpr join)))
  have lm : (μ.val ⊓ ν.val).card ≤ n :=
    Nat.le_of_lt_succ ((Finset.card_lt_card (cells_ssubset_iff.mpr meet)).trans_eq ν.property)
  have up (κ : Shape (n+2)) :
      inc μ κ * inc ν κ = if μ.val ⊔ ν.val = κ.val then 1 else 0 := by
    by_cases hh : μ.val ⊔ ν.val = κ.val
    · have e := sup_le_iff.mp hh.le
      simp [inc, e.1, e.2, hh]
    rw [if_neg hh]
    by_cases a : μ.val ≤ κ.val
    · have b : ¬ ν.val ≤ κ.val := fun b => hh (YoungDiagram.ext
        (Finset.eq_of_subset_of_card_le (cells_subset_iff.mpr (sup_le a b))
          (κ.property.le.trans uj)))
      simp [inc,b]
    simp [inc,a]
  have down (κ : Shape n) :
      inc κ μ * inc κ ν = if μ.val ⊓ ν.val = κ.val then 1 else 0 := by
    by_cases hh : μ.val ⊓ ν.val = κ.val
    · have e := le_inf_iff.mp hh.symm.le
      simp [inc, e.1, e.2, hh]
    rw [if_neg hh]
    by_cases a : κ.val ≤ μ.val
    · have b : ¬ κ.val ≤ ν.val := fun b => hh (YoungDiagram.ext
        (Finset.eq_of_subset_of_card_le (cells_subset_iff.mpr (le_inf a b))
          (lm.trans κ.property.symm.le))).symm
      simp [inc,b]
    simp [inc,a]
  have card : (μ.val ⊔ ν.val).card + (μ.val ⊓ ν.val).card = n+1 + (n+1) :=
    (Finset.card_union_add_card_inter μ.val.cells ν.val.cells).trans
      (congrArg₂ Nat.add μ.property ν.property)
  have iff : (μ.val ⊔ ν.val).card = n+2 ↔ (μ.val ⊓ ν.val).card = n := by omega
  simp only [up, down, count_at_rank, iff]

end Corners

/-- On consecutive ranks, the down-up operator exceeds the up-down
operator by the identity. The incidence matrices use natural entries. -/
theorem differential {n : ℕ} (μ ν : Shape (n+1)) :
    (∑ κ : Shape (n+2), inc μ κ * inc ν κ) =
      (∑ κ : Shape n, inc κ μ * inc κ ν) + (if μ = ν then 1 else 0) := by
  by_cases h : μ = ν
  · subst ν
    rw [if_pos rfl]
    exact Corners.diagonal μ
  rw [if_neg h]
  exact Corners.off_diagonal μ ν h

end Fourier.Contents
