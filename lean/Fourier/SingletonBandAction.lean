import Fourier.SingletonAgreement

/-!
# The common-reach band operator is the transported group action

This identifies the local, purely geometric kernel with the partial
Fourier action, including the zero entries. The exterior-cell identity
then transports the same kernel unchanged in either direction across
disjoint crossings of the public cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.RowBand
open Geometry Contents Young Strip

variable {s : Orientation} {n j : ℕ} (B : RowBand s n j) (X Y : State s n j)
    {A : Shape ((grid s).rank j)} {P R Q : Tableau A}

theorem entry_of_pair (hm : mask B.reach Y = Young.Cut.move B.p (mask B.reach X))
    (ex : word X = ⟨A,P,Q⟩) (ey : word Y = ⟨A,R,Q⟩) :
    action s B.reach B.p (Pi.single X 1) Y =
      ((representation _).rep A ((B.interval X).embed (B.induced X)) R P : ℂ) := by
  rw [action,hm,Young.Cut.action_at,ey,Young.Cut.left,B.induced_eq]
  have hx : coordinates s B.reach X = (mask B.reach X,⟨A,P,Q⟩) :=
    Prod.ext rfl ex
  simp only [encoded_coordinates,Pi.single_apply,Equiv.symm_apply_eq,hx]
  simp

theorem entry_ne (nz : action s B.reach B.p (Pi.single X 1) Y ≠ 0) :
    B.kernel.Agree X Y := by
  have h := nz
  rw [action,Young.Cut.action,Young.Cut.left] at h
  obtain ⟨P,_,hP⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
  have hit := right_ne_zero_of_mul hP
  rw [encoded_coordinates,Pi.single_apply] at hit
  split at hit
  · rename_i eq
    rw [Equiv.symm_apply_eq] at eq
    have hm : Young.Cut.move B.p⁻¹ (mask B.reach Y) = mask B.reach X := congrArg Prod.fst eq
    have m : mask B.reach Y = Young.Cut.move B.p (mask B.reach X) := by
      rw [← hm]
      simpa using (Young.Cut.undo B.p⁻¹ (mask B.reach Y)).1.symm
    have ex : word X = ⟨(word Y).1,P,(word Y).2.2⟩ := (congrArg Prod.snd eq).symm
    rw [B.entry_of_pair X Y m ex rfl] at nz
    exact B.agreement_of_boxes X Y m ex rfl (Skew.outside _ (B.induced X) _ _ (fun e => nz (by simp [e])))
  · contradiction

theorem kernel_entry :
    B.kernel.coeff Y X = action s B.reach B.p (Pi.single X 1) Y := by
  rw [BandKernel.coeff]
  split
  · rename_i h
    obtain ⟨A,P,R,Q,ex,ey⟩ := B.label_pair X Y h
    have hm := B.mask_move X Y h
    rw [B.entry_of_pair X Y hm ex ey,Skew.matrix_entry,if_pos (B.exterior_boxes X Y h ex ey)]
    have he := B.weight_eq X Y hm
    rw [ex,ey] at he
    exact he
  · rename_i h
    exact (not_ne_iff.mp (mt (B.entry_ne X Y) h)).symm

theorem kernel_action (v : State s n j → ℂ) :
    B.kernel.act v = action s B.reach B.p v := by
  funext y
  rw [BandKernel.act]
  simp only [kernel_entry,action,Young.Cut.action,Young.Cut.left,encoded_coordinates,
    Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  simp [Pi.single_apply]

theorem kernel_intertwine (v : GroupN (Total s n j) → ℂ) :
    B.kernel.act (partialTransform s B.reach v) =
      partialTransform s B.reach (fun u => v (B.p⁻¹ * u)) := by
  rw [kernel_action,action_intertwine]

end Fourier.RectangleSchedule.UnitGrid.RowBand
