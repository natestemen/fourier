import Fourier.StaircaseEndOrder

/-!
# Random access to one changed box from two diagrams

The ordinal in the stored lexicographic list is the number of changed
boxes in previous rows plus the offset within the current row. Zero
padding is handled by testing the total number of changed boxes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Lookup
open RectangleSchedule Sweep Finset YoungDiagram

variable {F : Finset Cell} {A B : YoungDiagram}

def prefixRows (F : Finset Cell) (i : ℕ) := F.filter (fun x => x.1 < i)

def earlier (F : Finset Cell) (x : Cell) := F.filter (fun y => toLex y < toLex x)

theorem monotone (F : Finset Cell) {i j : ℕ} (h : i ≤ j) :
    prefixRows F i ⊆ prefixRows F j :=
  fun _ e => mem_filter.mpr ⟨(mem_filter.mp e).1,(mem_filter.mp e).2.trans_le h⟩

theorem initial (F : Finset Cell) (i : Fin F.card) :
    #(earlier F (Store.sorted F i).val) = i.val := by
  have inc : StrictMono (fun j => toLex (Store.sorted F j).val) :=
    fun _ _ h => Prod.Lex.lt_iff.mpr (ordered h)
  rw [← Fin.card_Iio]
  symm
  refine card_bij (fun j _ => (Store.sorted F j).val) ?_ ?_ ?_
  · intro j hj
    exact mem_filter.mpr ⟨(Store.sorted F j).property,inc (mem_Iio.mp hj)⟩
  · exact fun _ _ _ _ e => (Store.sorted F).injective (Subtype.ext e)
  · intro x hx
    obtain ⟨mem,lt⟩ := mem_filter.mp hx
    obtain ⟨j,e⟩ := (Store.sorted F).surjective ⟨x,mem⟩
    have w : (Store.sorted F j).val = x := congrArg Subtype.val e
    rw [← w] at lt
    exact ⟨j,mem_Iio.mpr (inc.lt_iff_lt.mp lt),w⟩

theorem threshold (F : Finset Cell) (i : Fin F.card) (j : ℕ) :
    i.val < #(prefixRows F j) ↔ (Store.sorted F i).val.1 < j := by
  let x := (Store.sorted F i).val
  have mem : x ∈ F := (Store.sorted F i).property
  rw [← initial F i]
  constructor
  · intro h
    by_contra! bad
    refine (not_le.mpr h) (card_le_card ?_)
    intro y hy
    obtain ⟨m,lt⟩ := mem_filter.mp hy
    exact mem_filter.mpr ⟨m,Prod.Lex.lt_iff.mpr (Or.inl (lt.trans_le bad))⟩
  · intro h
    apply card_lt_card
    constructor
    · intro y hy
      obtain ⟨m,lt⟩ := mem_filter.mp hy
      refine mem_filter.mpr ⟨m,?_⟩
      rcases Prod.Lex.lt_iff.mp lt with a|a
      · exact a.trans h
      · exact a.1.trans_lt h
    · intro bad
      exact (lt_irrefl (toLex x)) (mem_filter.mp (bad (mem_filter.mpr ⟨mem,h⟩))).2

def within (F : Finset Cell) (x : Cell) :=
  F.filter (fun y => y.1 = x.1 ∧ y.2 < x.2)

theorem same_row {x : Cell} (hx : x ∈ B.cells \ A.cells) :
    #(within (B.cells \ A.cells) x) = x.2 - A.rowLen x.1 := by
  rw [← Nat.card_Ico]
  have hi := mem_iff_lt_rowLen.mp (mem_sdiff.mp hx).1
  apply card_bij (fun y _ => y.2)
  · rintro ⟨i,j⟩ h
    obtain ⟨m,e,lt⟩ := mem_filter.mp h
    change i = x.1 at e
    subst i
    exact mem_Ico.mpr ⟨le_of_not_gt (fun h => (mem_sdiff.mp m).2 (mem_iff_lt_rowLen.mpr h)),lt⟩
  · intro u μ v ν e
    exact Prod.ext ((mem_filter.mp μ).2.1.trans (mem_filter.mp ν).2.1.symm) e
  · intro j hj
    obtain ⟨lo,lt⟩ := mem_Ico.mp hj
    exact ⟨(x.1,j),mem_filter.mpr ⟨mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr (lt.trans hi),
      fun h => lo.not_gt (mem_iff_lt_rowLen.mp h)⟩,rfl,lt⟩,rfl⟩

theorem rank (i : Fin (B.cells \ A.cells).card) :
    let x := (Store.sorted (B.cells \ A.cells) i).val
    i.val = #(prefixRows (B.cells \ A.cells) x.1) + (x.2 - A.rowLen x.1) := by
  let F := B.cells \ A.cells
  let x := (Store.sorted F i).val
  have l : earlier F x = prefixRows F x.1 ∪ within F x := by
    ext y
    simp only [earlier,prefixRows,within,mem_union,mem_filter,Prod.Lex.lt_iff,and_or_left]
    rfl
  have sep : Disjoint (prefixRows F x.1) (within F x) := by
    refine disjoint_left.mpr fun y hy e => ?_
    exact (ne_of_lt (mem_filter.mp hy).2) (mem_filter.mp e).2.1
  have e := initial F i
  rw [l,card_union_of_disjoint sep,same_row (Store.sorted F i).property] at e
  exact e.symm

end Fourier.Staircase.Profile.EdgeScan.Lookup
