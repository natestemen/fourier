import Fourier.InputTableau

/-!
# The old chain of a signed tile

Reading an old letter advances the input tableau. A star leaves the
prefix unchanged. Thus the count of old slots before any cut gives
exactly the old diagram used in the Young matrix element.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip

open Contents Strip Young Young.StripSeed Equiv Triangular Young.PieriDetour
open OutputStrip (base physicalCell cell_adds)
open Boundary.Nodes.Window

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (DiagramWindow.orient s R) (DiagramWindow.orient s S))
  (P : (nodes c).table.normalized.In h) (len : R.card = (lower c P).card + k)
  (T : Tableau (base (lower c P))) (p : Placement k h) (σ : Perm (Fin k))
  (l : Legal ((valid c P).labels len ∘ σ))
  (Q : (nodes c).table.normalized.Out h) (τ : Perm (Fin h))
  (ok : (selected Q τ P (p.perm σ)).Chronology)

theorem step (i : Fin k) :
    Adds (DiagramWindow.orient s ((selected Q τ P (p.perm σ)).oldShape ok (p.slot i).val))
      (DiagramWindow.orient s ((selected Q τ P (p.perm σ)).oldShape ok ((p.slot i).val+1)))
      (((valid c P).order len (σ i)).val) := by
  let w := selected Q τ P (p.perm σ)
  let j := p.slot i
  let y := code (dualSign s) ((valid c P).order len (σ i)).val
  have hj : w.p j = some y := (selected_p Q τ P (p.perm σ) j y).mpr
    (slot_content c P len p σ i)
  obtain ⟨u,hu⟩ := ((nodes c).mem_Y _).mp (Finset.mem_sdiff.mp (w.input j _ hj)).1
  have hy : (valid c P).labels len (σ i) = ((nodes c).y u : ℝ) := congrArg Int.cast hu.symm
  have gap := slot_row c P len p σ i u hy
  rw [row_box c P len σ i u hy gap]
  rw [← hu] at hj
  have he := w.old_adds ok (diagram_padded c) j u hj
  have eq := w.old_len ok (diagram_padded c) j.val u
  rw [Boundary.Nodes.Window.old,Y,if_pos ((w.remaining_selected hj _).mpr le_rfl)] at eq
  change ((w.oldShape ok j.val).rowLen u.val : ℤ) =
    ((DiagramWindow.orient s R).rowLen u.val : ℤ) - u.val - 1 - 1 + u.val + 1 at eq
  have oldLen : (w.oldShape ok j.val).rowLen u.val =
      (DiagramWindow.orient s (lower c P)).rowLen u.val := by omega
  unfold Boundary.Nodes.Window.oldBox at he
  rw [oldLen] at he
  exact cell_adds s he

include len in
theorem idle (j : Fin h) (missing : ∀ i, p.slot i ≠ j) :
    (selected Q τ P (p.perm σ)).p j = none := by
  cases he : (selected Q τ P (p.perm σ)).p j with
  | none => rfl
  | some y =>
    obtain ⟨i,hi,_⟩ := (active_iff c P len p σ j y).mpr
      ((selected_p Q τ P (p.perm σ) j y).mp he)
    exact (missing i hi).elim

theorem chain (t : ℕ) (ht : t ≤ h) :
    (extension c P len T σ l).initial ((lower c P).card+p.count t) =
      (DiagramWindow.orient s ((selected Q τ P (p.perm σ)).oldShape ok t) : Set Cell) := by
  induction t with
  | zero =>
    rw [Placement.count_zero,Nat.add_zero,extension_initial,signed_initial]
  | succ t ih =>
    let j : Fin h := ⟨t,ht⟩
    change (extension c P len T σ l).initial ((lower c P).card+p.count (j.val+1)) =
      (DiagramWindow.orient s ((selected Q τ P (p.perm σ)).oldShape ok (j.val+1)) : Set Cell)
    have prev : (extension c P len T σ l).initial ((lower c P).card+p.count j.val) =
        (DiagramWindow.orient s ((selected Q τ P (p.perm σ)).oldShape ok j.val) : Set Cell) :=
      ih (by omega)
    by_cases e : ∃ i, p.slot i = j
    · obtain ⟨i,hi⟩ := e
      rw [← hi,p.count_slot] at prev
      rw [← hi,p.count_next,← Nat.add_assoc]
      let r : Fin R.card := ⟨(lower c P).card+i.val,by omega⟩
      have add := (extension c P len T σ l).insert_step r
      change (extension c P len T σ l).initial ((lower c P).card+i.val+1) =
        insert ((extension c P len T σ l).box ⟨(lower c P).card+i.val,by omega⟩)
          ((extension c P len T σ l).initial ((lower c P).card+i.val)) at add
      rw [add, extension_box, prev]
      have he := (step c P len p σ Q τ ok i).cells
      apply Set.ext
      intro d
      rw [Set.mem_insert_iff]
      exact (Finset.mem_insert.trans Iff.rfl).symm.trans
        ((congrArg (fun x : Finset Cell => d ∈ x) he).symm.to_iff)
    · push Not at e
      rw [p.count_idle j e, (selected Q τ P (p.perm σ)).star_unchanged ok j
        (idle c P len p σ Q τ j e)]
      exact prev

end Fourier.DiagramWindow.InputStrip
