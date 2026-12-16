import Fourier.RibbonSweep
import Fourier.RibbonSize

/-!
# Compressed up-step runs

Both mandatory lists are translates of the low contents on linked
rows. There is at most one run start at each vertical column, even for
a long run. The resulting bound counts columns, not individual boxes.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon.Sweep
open YoungDiagram Contents Finset

def singletonCuts (A : Finset ℤ) := A ∪ A.image (· + 1)

theorem singleton_bound (A : Finset ℤ) : (singletonCuts A).card ≤ 2*A.card := by
  rw [two_mul]
  exact (card_union_le _ _).trans (Nat.add_le_add_left card_image_le _)

theorem singleton_refines {A C : Finset ℤ} (h : A ⊆ C) : cuts A ⊆ singletonCuts C :=
  union_subset_union ((filter_subset _ _).trans h)
    (image_mono _ ((filter_subset _ _).trans h))

theorem cuts_bound (A : Finset ℤ) : (cuts A).card ≤ 2*(starts A).card := by
  let D := A.image (· + 1)
  have eq : starts A = A \ D := by
    ext i
    simp only [starts,mem_filter,mem_sdiff,D,mem_image]
    grind
  have eq' : (ends A).image (· + 1) = D \ A := by
    ext i
    simp only [ends,mem_image,mem_sdiff,D,mem_filter]
    grind
  rw [cuts,eq',eq,two_mul]
  have sz : D.card = A.card := card_image_of_injective _ (fun _ _ e => add_right_cancel e)
  exact (card_union_le _ _).trans (by rw [card_sdiff_comm sz])

variable {K R S B : YoungDiagram}

def shifted (K B : YoungDiagram) (t : ℤ) := (links K B).image (fun i => low K i + t)
def levels (K B : YoungDiagram) := (links K B).image K.rowLen

theorem forced_left : forcedInput K B = shifted K B 0 := by simp [forcedInput,shifted]

theorem forced_right (thin : Thin K B) : forcedOutput K B = shifted K B (-1) := by
  rw [forcedOutput,image_image,shifted]
  refine image_congr fun i hi => ?_
  have := (links_iff K B i).mp hi
  have := thin.2 i
  simp only [Function.comp_apply,lastCode,high,low,Nat.succ_eq_add_one]
  omega

theorem run_bound (K B : YoungDiagram) (t : ℤ) :
    (starts (shifted K B t)).card ≤ (levels K B).card := by
  let A := shifted K B t
  let U := (links K B).filter (fun i => low K i + t - 1 ∉ A)
  have name : starts A = U.image (fun i => low K i + t) := by
    ext z
    simp only [starts,U,A,shifted,mem_filter,mem_image]
    grind
  have sep (i j : ℕ) (hi : i ∈ U) (hj : j ∈ U) (lt : i < j) (same : K.rowLen i = K.rowLen j) :
      False := by
    have lj := (links_iff K B j).mp (mem_filter.mp hj).1
    have := K.rowLen_anti i (i+1) (Nat.le_succ _)
    have := K.rowLen_anti (i+1) j lt
    have := B.rowLen_anti (i+1+1) (j+1) (Nat.succ_le_succ lt)
    apply (mem_filter.mp hi).2
    refine mem_image.mpr ⟨i+1,(links_iff K B _).mpr (by omega),?_⟩
    unfold low
    omega
  have inj : Set.InjOn K.rowLen ↑U := by
    intro i hi j hj same
    rcases lt_trichotomy i j with l|e|g
    · exact (sep i j hi hj l same).elim
    · exact e
    · exact (sep j i hj hi g same.symm).elim
  change (starts A).card ≤ _
  rw [name]
  refine card_image_le.trans ?_
  rw [← card_image_iff.mpr inj]
  exact card_le_card (image_mono _ (filter_subset _ _))

theorem input_columns (v : Vertical K R) (a : Horizontal R B) :
    levels K B ⊆ active K.transpose R.transpose := by
  intro col hc
  obtain ⟨i,hi,rfl⟩ := mem_image.mp hc
  have hr := (active_iff K R i).mp ((firstRows v a).property.2.1 hi)
  have yes : (K.rowLen i,i) ∈ R.transpose := by simpa using (mem_iff_lt_rowLen.mpr hr)
  have no : (K.rowLen i,i) ∉ K.transpose := by
    rw [mem_transpose,Prod.swap_prod_mk,mem_iff_lt_rowLen]
    exact lt_irrefl _
  have y := mem_iff_lt_rowLen.mp yes
  have n := mt mem_iff_lt_rowLen.mpr no
  exact (active_iff _ _ _).mpr (by omega)

theorem output_columns (w : Horizontal K S) :
    levels K B ⊆ active S.transpose B.transpose := by
  intro col hc
  obtain ⟨i,hi,rfl⟩ := mem_image.mp hc
  have hr := (links_iff K B i).mp hi
  have yes : (K.rowLen i,i+1) ∈ B.transpose := by simpa using (mem_iff_lt_rowLen.mpr hr)
  have no : (K.rowLen i,i+1) ∉ S.transpose := by
    rw [mem_transpose,Prod.swap_prod_mk,mem_iff_lt_rowLen,not_lt]
    exact (horizontal_iff.mp w i).2
  have y := mem_iff_lt_rowLen.mp yes
  have n := mt mem_iff_lt_rowLen.mpr no
  exact (active_iff _ _ _).mpr (by omega)

end Fourier.DiagramWindow.Ribbon.Sweep
