import Fourier.StaircaseSweepPublic

/-!
# Mixed-cell volume and ordinary endpoint traffic

The exact mixed-cell count is unchanged when the runs of each band
are processed together. Each endpoint letter participates in at most
one conversion per opposite block and dyadic index.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Layout
open Contents Contents.Reading Strip Bands Finset

variable {r q n b : ℕ} (X : Shape r) (Y : Shape q)

private theorem region_full (t u : ℕ) (hu : u ≤ 1) :
    (region X Y t u).card = ∑ k ∈ range t, ∑ j ∈ range t,
      if j < k+u then rows X j * cols Y k else 0 := by
  simp only [region,card_sigma,card_product,card_range]
  refine sum_congr rfl fun k hk => ?_
  have lk := mem_range.mp hk
  have small : range (k+u) = (range t).filter (· < k+u) := by
    ext i
    simp only [mem_range,mem_filter]
    omega
  rw [small,sum_filter]

theorem pair_count (t : ℕ) :
    (∑ j : Fin t, ∑ k : Fin t, (dimensions X Y j k).cells) = (crossings X Y t).card := by
  rw [Fin.sum_univ_eq_sum_range (fun j => ∑ k : Fin t, (dimensions X Y j k).cells),
    crossings,card_disjSum,region_full _ _ _ _ le_rfl,region_full _ _ _ _ (by decide)]
  conv_rhs => lhs; rw [sum_comm]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [Fin.sum_univ_eq_sum_range (fun k => (dimensions X Y j k).cells),← sum_add_distrib]
  refine sum_congr rfl fun k _ => ?_
  by_cases e : k < j
  · simp [Meeting.cells,dimensions,e,show ¬j < k+1 by omega,Nat.mul_comm]
  · simp [Meeting.cells,dimensions,e,show j < k+1 by omega]

private theorem row_area (j : ℕ) (h : 0 < rows X j) : 0 < area X j :=
  Finset.card_pos.mpr ⟨(0,0),YoungDiagram.mem_iff_lt_colLen.mpr h⟩

private theorem col_area (j : ℕ) (h : 0 < cols X j) : 0 < area X j :=
  Finset.card_pos.mpr ⟨(0,0),YoungDiagram.mem_iff_lt_rowLen.mpr h⟩

private theorem positive (j k : ℕ) (h : (dimensions X Y j k).cells ≠ 0) :
    0 < area X j ∧ 0 < area Y k := by
  have both := Nat.pos_of_mul_pos_left (Nat.pos_of_ne_zero h)
  have other := Nat.pos_of_mul_pos_right (Nat.pos_of_ne_zero h)
  by_cases e : k < j
  · simp only [dimensions,e,ite_true] at both other
    exact ⟨col_area X j other,row_area Y k both⟩
  · simp only [dimensions,e,ite_false] at both other
    exact ⟨row_area X j other,col_area Y k both⟩

theorem endpoint_sum {w : ℕ} (fit : r ≤ w) : (∑ i : Fin (ranks w), area X i) = r := by
  rw [Fin.sum_univ_eq_sum_range (area X),← List.toFinset_range,
    List.sum_toFinset _ List.nodup_range,all_areas X fit]

theorem pair_letters {w : ℕ} (fx : r ≤ w) (fy : q ≤ w) :
    (∑ j : Fin (ranks w), ∑ k : Fin (ranks w), (dimensions X Y j k).letters) =
      ranks w * (r+q) := by
  simp only [Meeting.letters,dimensions,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,
    smul_eq_mul,← mul_sum,endpoint_sum X fx,endpoint_sum Y fy]
  ring

variable (D : Layout n b)

theorem total_cells :
    (D.ledger.map Meeting.cells).sum = (gridEvents (D.shape false) (D.shape true)).card := by
  rw [D.used,List.map_map,← List.sum_toFinset _ (D.unique_pieces.map D.injective)]
  have full : ∀ i ∈ (univ : Finset (Slot b)), i ∉ (D.allPieces.map D.slot).toFinset →
      (Meeting.cells ∘ D.size) i = 0 := by
    intro i _ hi
    by_contra nz
    obtain ⟨x,y⟩ := positive (D.shape false i.1) (D.shape true i.2.1) i.2.2.1 i.2.2.2 nz
    exact hi (List.mem_toFinset.mpr (D.occupied i x y))
  rw [sum_subset (subset_univ _) full]
  simp only [Slot,Fintype.sum_prod_type,Function.comp_apply,size,pair_count,gridEvents,card_sigma]

theorem cell_bound : (D.ledger.map Meeting.cells).sum ≤ 12 * (2*M+1) * b := by
  rw [D.total_cells]
  exact grid_count _ _ D.big (fun _ => min_le_left _ _) (fun _ => min_le_left _ _)

theorem letter_bound :
    (D.ledger.map Meeting.letters).sum ≤ 4 * (2*M+1) * b * ranks (b/M) := by
  apply (D.budget Meeting.letters).trans
  simp only [Slot,Fintype.sum_prod_type,size]
  have fit (c : Bool) (i : Fin (slots b)) : Cut.Axes.count n (c,i) ≤ b/M := min_le_left _ _
  calc
    _ ≤ ∑ _i : Fin (slots b), ∑ _j : Fin (slots b), ranks (b/M) * (b/M + b/M) := by
      refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
      rw [pair_letters _ _ (fit false i) (fit true j)]
      exact Nat.mul_le_mul_left _ (Nat.add_le_add (fit false i) (fit true j))
    _ = slots b * (slots b * (b/M)) * (2*ranks (b/M)) := by
      simp only [sum_const,card_univ,Fintype.card_fin,smul_eq_mul]
      ring
    _ ≤ (2*M+1) * (2*b) * (2*ranks (b/M)) :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul (slots_le D.big) (slots_width b))
    _ = _ := by ring

end Fourier.Staircase.Sweep.Layout
