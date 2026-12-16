import Fourier.CornerSectors
import Fourier.MovingBoundary

/-!
# Agreement between the geometric sectors and the actual streamed endpoints

The selected row at either end is determined by occurrence in the
corresponding order. This identifies the unobserved interior diagrams
without any dependence on the orders or on choices of tableaux.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open Boundary.Nodes.Window Exterior Equiv

variable {R S : YoungDiagram} {h : ℕ} (c : Compatible R S)
  (Q : (nodes c).table.normalized.Out h) (τ : Perm (Fin h))
  (P : (nodes c).table.normalized.In h) (σ : Perm (Fin h))

private theorem occurs {o : Bool} (A : Letters c o h) (ρ : Perm (Fin h)) (i : ℕ) :
    i ∈ (unpack c o A).val ↔ ∃ j, key c (reorder A.val ρ j) = i := by
  change i ∈ A.val.val.image (key c) ↔ _
  rw [← reorder_image A.val ρ, Finset.image_image]
  simp [Function.comp_def]

theorem selected_past (r : Fin (R.card+S.card+1)) :
    (selected Q τ P σ).Past h ((nodes c).x r) ↔ r.val ∈ (unpack c true Q).val := by
  rw [occurs c (o := true) Q τ]
  unfold Boundary.Nodes.Window.Past
  apply exists_congr
  intro j
  rw [and_iff_right j.isLt]
  change (nodes c).x (OrderDual.ofDual (reorder Q.val τ j)).val = (nodes c).x r ↔ _
  rw [(nodes c).xd.injective.eq_iff]
  exact Fin.ext_iff

theorem selected_remaining (i : Fin (R.card+S.card)) :
    (selected Q τ P σ).Remaining 0 ((nodes c).y i) ↔ i.val+1 ∈ (unpack c false P).val := by
  rw [occurs c (o := false) P σ]
  unfold Boundary.Nodes.Window.Remaining
  apply exists_congr
  intro j
  rw [and_iff_right (Nat.zero_le _), selected_p]
  let a := reorder P.val σ j
  change (nodes c).rawCol (OrderDual.ofDual a).val = (nodes c).rawCol i.succ ↔
    (OrderDual.ofDual a).val.val = i.succ.val
  rw [(nodes c).rawCol_inj.eq_iff, Fin.ext_iff]


variable (ok : (selected Q τ P σ).Chronology)

private theorem same {D E : YoungDiagram} (eq : ∀ i, D.rowLen i = E.rowLen i) : D = E :=
  le_antisymm (contained.mpr fun i => (eq i).le) (contained.mpr fun i => (eq i).ge)

theorem selected_initial :
    (selected Q τ P σ).oldShape ok 0 = (incoming c h P).val := by
  let w := selected Q τ P σ
  apply same
  intro i
  by_cases hi : i < R.card+S.card
  · let j : Fin (R.card+S.card) := ⟨i,hi⟩
    have act := w.old_len ok (diagram_padded c) 0 j
    have gap := valley_gap c (unpack c false P) i
    change R.rowLen i = (incoming c h P).val.rowLen i + _ at gap
    change ((w.oldShape ok 0).rowLen i : ℤ) =
      (R.rowLen i : ℤ) - i - 1 - (if w.Remaining 0 ((nodes c).y j) then 1 else 0) + i + 1 at act
    have hm : w.Remaining 0 ((nodes c).y j) ↔ i+1 ∈ (unpack c false P).val :=
      selected_remaining c Q τ P σ j
    simp only [hm] at act
    change (w.oldShape ok 0).rowLen i = _
    split_ifs at act gap <;> omega
  · have hw := (w.oldShape ok 0).rowLen_anti _ _ (le_of_not_gt hi)
    rw [w.old_tail ok] at hw
    have hk := (vertical_iff.mp (incoming c h P).property.1 i).1
    have hr := R.rowLen_anti _ _ (le_of_not_gt hi)
    rw [(padded R S).1] at hr
    change (w.oldShape ok 0).rowLen i = _
    omega

theorem selected_final :
    (selected Q τ P σ).emittedShape ok h = (outgoing c h Q).val := by
  let w := selected Q τ P σ
  apply same
  intro i
  by_cases hi : i < R.card+S.card+1
  · let r : Fin (R.card+S.card+1) := ⟨i,hi⟩
    have act := w.emitted_len ok (diagram_padded c) h r
    have gap := peak_gap c (unpack c true Q) i
    change (outgoing c h Q).val.rowLen i = _ at gap
    change ((w.emittedShape ok h).rowLen i : ℤ) =
      (S.rowLen i : ℤ) - i + (if w.Past h ((nodes c).x r) then 1 else 0) + i at act
    have hm : w.Past h ((nodes c).x r) ↔ i ∈ (unpack c true Q).val :=
      selected_past c Q τ P σ r
    simp only [hm] at act
    change (w.emittedShape ok h).rowLen i = _
    split_ifs at act gap <;> omega
  · have hw := (w.emittedShape ok h).rowLen_anti _ _ (le_of_not_gt hi)
    rw [w.emitted_tail ok] at hw
    have hk := (horizontal_iff.mp (outgoing c h Q).property.1 (R.card+S.card)).2
    rw [(padded R S).1] at hk
    have hu := (outgoing c h Q).val.rowLen_anti _ _ (le_of_not_gt hi)
    change (w.emittedShape ok h).rowLen i = _
    omega

end Fourier.DiagramWindow
