import Fourier.GridSweep

/-!
# Reversible off-diagonal grid crossings

Distinct side shapes of the same rank determine both ends of a detour.
The common predecessor is their meet and the common successor is their
join. Either end therefore reconstructs the other with no stored choice.
-/

noncomputable section
namespace Fourier.Young.Grid.Column
open Contents OneBox YoungDiagram

variable {n : ℕ} {μ σ : Shape (n+1)}

private theorem incomparable (ne : μ ≠ σ) : ¬ σ.val ≤ μ.val := by
  intro h
  exact ne (Subtype.ext (YoungDiagram.ext (Finset.eq_of_subset_of_card_le
    (cells_subset_iff.mpr h) (le_of_eq (μ.property.trans σ.property.symm)))).symm)

private theorem ranks :
    (μ.val ⊔ σ.val).card = n+2 ↔ (μ.val ⊓ σ.val).card = n := by
  have h : (μ.val ⊔ σ.val).card + (μ.val ⊓ σ.val).card = n+1 + (n+1) :=
    (Finset.card_union_add_card_inter μ.val.cells σ.val.cells).trans
      (congrArg₂ Nat.add μ.property σ.property)
  omega

theorem lower_eq (ne : μ ≠ σ) (a : Down μ) (l : a.val.val ≤ σ.val) :
    a.val.val = μ.val ⊓ σ.val := by
  have lt : μ.val ⊓ σ.val < σ.val :=
    lt_of_le_of_ne inf_le_right (fun h => incomparable ne (h.symm.le.trans inf_le_left))
  have lm : (μ.val ⊓ σ.val).card ≤ n :=
    Nat.le_of_lt_succ ((Finset.card_lt_card (cells_ssubset_iff.mpr lt)).trans_eq σ.property)
  exact YoungDiagram.ext (Finset.eq_of_subset_of_card_le
    (cells_subset_iff.mpr (le_inf a.property l)) (lm.trans_eq a.val.property.symm))

theorem upper_eq (ne : μ ≠ σ) (b : Up μ) (g : σ.val ≤ b.val.val) :
    b.val.val = μ.val ⊔ σ.val := by
  have lt : μ.val < μ.val ⊔ σ.val :=
    lt_of_le_of_ne le_sup_left (fun h => incomparable ne (le_sup_right.trans_eq h.symm))
  have uj : n+2 ≤ (μ.val ⊔ σ.val).card :=
    Nat.succ_le_of_lt (μ.property.symm.trans_lt (Finset.card_lt_card (cells_ssubset_iff.mpr lt)))
  exact (YoungDiagram.ext (Finset.eq_of_subset_of_card_le
    (cells_subset_iff.mpr (sup_le b.property g)) (b.val.property.le.trans uj))).symm

theorem detour_unique (ne : μ ≠ σ) (a : Down μ) (l : a.val.val ≤ σ.val) :
    ∃! b : Up μ, σ.val ≤ b.val.val := by
  have h : (μ.val ⊔ σ.val).card = n+2 :=
    ranks.mpr ((congrArg YoungDiagram.card (lower_eq ne a l)).symm.trans a.val.property)
  refine ⟨⟨⟨μ.val ⊔ σ.val,h⟩,le_sup_left⟩, le_sup_right, ?_⟩
  intro b g
  exact Subtype.ext (Subtype.ext (upper_eq ne b g))

theorem detour_inverse (ne : μ ≠ σ) (b : Up μ) (g : σ.val ≤ b.val.val) :
    ∃! a : Down μ, a.val.val ≤ σ.val := by
  have h : (μ.val ⊓ σ.val).card = n :=
    ranks.mp ((congrArg YoungDiagram.card (upper_eq ne b g)).symm.trans b.val.property)
  refine ⟨⟨⟨μ.val ⊓ σ.val,h⟩,inf_le_left⟩, inf_le_right, ?_⟩
  intro a l
  exact Subtype.ext (Subtype.ext (lower_eq ne a l))

/-- The off-diagonal fiber is a permutation, including when both sides
are empty. On a nonempty fiber the two formulas compute join and meet. -/
def detourEquiv (ne : μ ≠ σ) :
    {a : Down μ // a.val.val ≤ σ.val} ≃ {b : Up μ // σ.val ≤ b.val.val} where
  toFun a := ⟨⟨⟨μ.val ⊔ σ.val, ranks.mpr (by
    rw [← lower_eq ne a.val a.property, a.val.val.property])⟩, le_sup_left⟩, le_sup_right⟩
  invFun b := ⟨⟨⟨μ.val ⊓ σ.val, ranks.mp (by
    rw [← upper_eq ne b.val b.property, b.val.val.property])⟩, inf_le_left⟩, inf_le_right⟩
  left_inv a := Subtype.ext (Subtype.ext (Subtype.ext (lower_eq ne a.val a.property).symm))
  right_inv b := Subtype.ext (Subtype.ext (Subtype.ext (upper_eq ne b.val b.property).symm))

theorem detour_weight (ne : μ ≠ σ) (a : {a : Down μ // a.val.val ≤ σ.val}) :
    old ((detourEquiv ne a).val.property) ((detourEquiv ne a).property) a.val = 1 :=
  detour _ _ ne a.val a.property

end Fourier.Young.Grid.Column
