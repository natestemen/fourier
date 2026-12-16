import Fourier.RibbonRuns

/-!
# One compressed sweep for both phases

The fixed endpoint list works for every degree and every selection.
It stores at most eight times the smaller of the total length and
the square-root bound. Neither long mandatory runs nor the choice of
midpoint affects this capacity.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon.Sweep
open Contents Exterior Finset

variable (K B : YoungDiagram)

def allLow := (Ribbon.starts K B).image (low K)
def allHigh := (Ribbon.ends K B).image (lastCode B)
def shared :=
  (cuts (forcedInput K B) ∪ cuts (forcedOutput K B)) ∪
    (singletonCuts (allLow K B) ∪ singletonCuts (allHigh K B))

theorem shared_size (thin : Thin K B) :
    (shared K B).card ≤ 4 * (levels K B).card + 4 * Fintype.card (Component K B) := by
  have low := cuts_bound (forcedInput K B)
  rw [forced_left] at low
  have high := cuts_bound (forcedOutput K B)
  rw [forced_right thin] at high
  have lf := run_bound K B 0
  have hf := run_bound K B (-1)
  have a := singleton_bound (allLow K B)
  have b := singleton_bound (allHigh K B)
  have c : (allLow K B).card ≤ (Ribbon.starts K B).card := card_image_le
  have d : (allHigh K B).card ≤ (Ribbon.ends K B).card := card_image_le
  rw [← endpoint_card] at d
  rw [Fintype.card_congr (OrderDual.ofDual : Component K B ≃ ↥(Ribbon.starts K B)),Fintype.card_coe]
  unfold shared
  rw [forced_left,forced_right thin]
  exact (card_union_le _ _).trans (Nat.add_le_add
    ((card_union_le _ _).trans (by omega)) ((card_union_le _ _).trans (by omega)))

theorem input_subset : cuts (forcedInput K B) ⊆ shared K B :=
  subset_union_left.trans subset_union_left

theorem output_subset : cuts (forcedOutput K B) ⊆ shared K B :=
  subset_union_right.trans subset_union_left

variable {v : ℕ} (J I : Basis (Component K B) v)

theorem low_subset : cuts (chosenInput K B J) ⊆ shared K B := by
  refine (singleton_refines (C := allLow K B) ?_).trans (subset_union_left.trans subset_union_right)
  intro z hz
  obtain ⟨j,_,rfl⟩ := mem_image.mp hz
  exact mem_image_of_mem _ (OrderDual.ofDual j).property

theorem high_subset : cuts (chosenOutput K B I) ⊆ shared K B := by
  refine (singleton_refines (C := allHigh K B) ?_).trans (subset_union_right.trans subset_union_right)
  intro z hz
  obtain ⟨i,_,rfl⟩ := mem_image.mp hz
  exact mem_image_of_mem _ (upperRow K B i).property

def evaluate (A C : Finset ℤ) :=
  ∑ l ∈ shared K B ∩ C, contribution (shared K B) A l

theorem before_sweep :
    beforeCount K B J = evaluate K B (forcedOutput K B) (chosenInput K B J) :=
  count (output_subset K B) (low_subset K B J)

theorem after_sweep (h : ℕ) :
    afterCount K B h I =
      (h.choose 2 - v.choose 2) + evaluate K B (forcedOutput K B) (forcedInput K B) +
        evaluate K B (chosenOutput K B I) (forcedInput K B) := by
  rw [afterCount,count (output_subset K B) (input_subset K B),
    count (high_subset K B I) (input_subset K B)]
  rfl

variable {m h k : ℕ} {A : Shape m} {D : Shape (m+k+h)}

theorem capacity (R : Source .horizontal A D) :
    (shared A.val D.val).card ≤ 8 * min (h+k) (Nat.sqrt (2*(m+k+h))) := by
  have lc := (card_le_card (input_columns R.property.1 R.property.2)).trans
    (vertical_records R.property.1)
  rw [R.val.property,A.property] at lc
  have sn := Nat.sqrt_le_sqrt (show 2*(m+h) ≤ 2*(m+k+h) by omega)
  have dc := dimension R
  exact (shared_size _ _ (parameters R).1).trans (by omega)

end Fourier.DiagramWindow.Ribbon.Sweep
