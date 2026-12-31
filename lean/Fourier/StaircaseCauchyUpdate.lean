import Fourier.StaircaseCauchyWiring

/-!
# Writing the descriptor, coordinate and failure bits

All substitutions are equalities of whole raw words. They account
for bits outside the allocation and for every status wire.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost

namespace Wires
variable {a : Plan} {n : ℕ} (w : Wires a n)

theorem put_slot (x : Payload a) (v : Bits (g a)) :
    fill w.desc (w.pack x) v = w.pack {x with slot := v} := by
  funext j
  by_cases h : ∃ i, w i = j
  · obtain ⟨i,rfl⟩ := h
    cases i with
    | inl b => exact (fill_apply w.desc _ _ b).trans (w.rd_desc {x with slot := v} b).symm
    | inr b =>
      rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ => by have n := w.injective e; simp at n),read,read]
      rfl
  · rw [fill_outside _ _ _ _ (fun ⟨i,e⟩ => h ⟨.inl i,e⟩),outside _ _ _ h,outside _ _ _ h]

theorem put_row (x : Payload a) (v : Bits (a.d+1)) :
    fill w.row (w.pack x) v = w.pack {x with row := v} := by
  funext j
  by_cases h : ∃ i, w i = j
  · obtain ⟨i,rfl⟩ := h
    rcases i with i|i|i
    · rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ => by have n := w.injective e; simp at n),read,read]
      rfl
    · exact (fill_apply w.row _ _ i).trans (w.rd_row {x with row := v} i).symm
    · rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ => by have t := w.injective e; simp at t),
        read,read]
      rfl
  · rw [fill_outside _ _ _ _ (fun ⟨i,e⟩ => h ⟨.inr (.inl i),e⟩),outside _ _ _ h,outside _ _ _ h]

theorem put_col (x : Payload a) (v : Bits (a.d+1)) :
    fill w.col (w.pack x) v = w.pack {x with col := v} := by
  funext j
  by_cases h : ∃ i, w i = j
  · obtain ⟨i,rfl⟩ := h
    rcases i with i|i|i|i
    · rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ => by have n := w.injective e; simp at n),read,read]
      rfl
    · rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ => by have t := w.injective e; simp at t),
        read,read]
      rfl
    · exact (fill_apply w.col _ _ i).trans (w.rd_col {x with col := v} i).symm
    · rw [fill_outside _ _ _ _ (fun ⟨_,e⟩ =>
        by have n := w.injective e; simp at n),read,read]
      rfl
  · rw [fill_outside _ _ _ _ (fun ⟨i,e⟩ => h ⟨.inr (.inr (.inl i)),e⟩),
      outside _ _ _ h,outside _ _ _ h]

private theorem change_bit (x y : Payload a) (i : Fin 5)
    (slotEq : y.slot = x.slot) (r : y.row = x.row) (c : y.col = x.col)
    (u : ∀ j, (if j = i then !(field x (.inr (.inr (.inr j)))) else field x (.inr (.inr (.inr j))))
       = field y (.inr (.inr (.inr j)))) :
    CliffordT.flip (w.status i) (w.pack x) = w.pack y := by
  funext j
  by_cases h : ∃ d, w d = j
  · obtain ⟨d,rfl⟩ := h
    simp only [CliffordT.flip,read,status,w.injective.eq_iff]
    rcases d with d|d|d|d
    · simp [field,slotEq]
    · simp [field,r]
    · simp [field,c]
    · simpa using u d
  · rw [flip_other (show j ≠ w.status i from fun e => h ⟨.inr (.inr (.inr i)),e.symm⟩),outside _ _ _ h,outside _ _ _ h]

theorem toggle_enable (x : Payload a) :
    CliffordT.flip w.enable (w.pack x) = w.pack {x with enabled := !x.enabled} := by
  refine w.change_bit _ _ _ ?_ ?_ ?_ ?_ <;> try rfl
  intro j; fin_cases j <;> rfl

theorem toggle_marker (x : Payload a) :
    CliffordT.flip w.marker (w.pack x) = w.pack {x with left := !x.left} := by
  refine w.change_bit _ _ _ ?_ ?_ ?_ ?_ <;> try rfl
  intro j; fin_cases j <;> rfl

theorem toggle_target (x : Payload a) :
    CliffordT.flip w.target (w.pack x) = w.pack {x with reject := !x.reject} := by
  refine w.change_bit _ _ _ ?_ ?_ ?_ ?_ <;> try rfl
  intro j; fin_cases j <;> rfl

end Wires
end Fourier.Staircase.Cauchy
