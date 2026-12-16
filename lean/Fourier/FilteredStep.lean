import Fourier.DiagramStep

/-!
# Recover the filtered Pieri rule at each physical crossing

When the old shape is contained in the emitted shape, delete the
current neighboring equalities and use the resulting interlacing matrix.
Otherwise pass the very same box through with coefficient one. Both
operations are derived from the moving diagrams, including when the
active size changes between two letters.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Boundary.Nodes.Window
open SignedWindow SignedWindow.Data Equiv Exterior Triangular

variable {n h : ℕ} {b : Nodes n} (w : b.Window h) (ok : w.Chronology)

/-- The full padded table restricted to the currently active labels. -/
theorem localDeletion (pad : Padded b) (j : Fin h) :
    Deletion (w.localTable ok j) (w.localNodes ok j).table (label (w.localNodes ok j)) := by
  let c := w.localNodes ok j
  have q (r : Fin (n+1)) : (w.localTable ok j).q r = (c.x r : ℝ) := by
    have e := w.emitted_len ok pad j.val r
    rw [emitted] at e
    have e' := congrArg (fun z : ℤ => (z : ℝ)) e
    push_cast at e'
    exact (eq_sub_iff_add_eq.mpr e'.symm).symm
  have p (i : Fin n) : (w.localTable ok j).p i.succ = some (c.y i : ℝ) := by
    have e := w.old_len ok pad (j.val+1) i
    rw [old] at e
    have e' := congrArg (fun z : ℤ => (z : ℝ)) e
    push_cast at e'
    change some (((w.oldShape ok (j.val+1)).rowLen i.val : ℝ) - i.val - 1) =
      some (w.Y (j.val+1) i : ℝ)
    rw [e']
    congr 1
    ring
  refine ⟨fun _ _ he => OrderDual.ofDual.injective (Subtype.ext he),
    (strict_rows _ _).injective, padded_cols _ _, fun r => q _, ?_, ?_⟩
  · intro a
    change (w.localTable ok j).p (label c a) = c.rawCol (label c a)
    generalize label c a = t
    cases t using Fin.cases with
    | zero => rfl
    | succ i => exact p i
  · intro r hr
    have removed : r ∉ c.keep := fun he => hr ⟨OrderDual.toDual ⟨r,he⟩,rfl⟩
    cases r using Fin.cases with
    | zero => exact (removed c.keep_zero).elim
    | succ i =>
      have he := le_antisymm (c.lower i) (le_of_not_gt fun lt => removed ((c.keep_succ i).mpr lt))
      rw [q, p, he]

variable (Q : b.table.normalized.Out h) (τ : Perm (Fin h))
  (P : b.table.normalized.In h) (σ : Perm (Fin h))

theorem row_kept (good : (selected Q τ P σ).Chronology) (j : Fin h) :
    label b (reorder Q.val τ j) ∈ ((selected Q τ P σ).localNodes good j).keep := by
  let w := selected Q τ P σ
  let c := w.localNodes good j
  have eq : w.q j = b.x (label b (reorder Q.val τ j)) := rfl
  generalize label b (reorder Q.val τ j) = r at eq ⊢
  cases r using Fin.cases with
  | zero => exact c.keep_zero
  | succ i =>
    apply (c.keep_succ i).mpr
    exact lt_of_le_of_ne (c.lower i) fun e => (w.neighboring_tie good j i e).1 eq

theorem col_kept (good : (selected Q τ P σ).Chronology) (j : Fin h) :
    label b (reorder P.val σ j) ∈ ((selected Q τ P σ).localNodes good j).keep := by
  let w := selected Q τ P σ
  let c := w.localNodes good j
  generalize hx : label b (reorder P.val σ j) = r
  cases r using Fin.cases with
  | zero => exact c.keep_zero
  | succ i =>
    have eq : w.p j = some (b.y i) := by
      apply (selected_p Q τ P σ j (b.y i)).mpr
      change b.rawCol (label b (reorder P.val σ j)) = _
      rw [hx]
      rfl
    apply (c.keep_succ i).mpr
    exact lt_of_le_of_ne (c.lower i) fun e => (w.neighboring_tie good j i e).2 eq

/-- The two current coordinates after removing all temporarily blocked pairs. -/
def freeEntry (good : (selected Q τ P σ).Chronology) (j : Fin h) : ℂ :=
  let c := (selected Q τ P σ).localNodes good j
  c.table.normalized.particle
    (OrderDual.toDual ⟨_,row_kept Q τ P σ good j⟩)
    (OrderDual.toDual ⟨_,col_kept Q τ P σ good j⟩)

/-- Test containment of the two current shapes. On the active branch
the table has no forced wires, by active_free below. -/
def pieri (good : (selected Q τ P σ).Chronology) (j : Fin h) : ℂ :=
  let w := selected Q τ P σ
  if w.oldShape good (j.val+1) ≤ w.emittedShape good j.val then freeEntry Q τ P σ good j
  else 1

theorem active_free (good : (selected Q τ P σ).Chronology) (pad : Padded b) (j : Fin h)
    (incl : (selected Q τ P σ).oldShape good (j.val+1) ≤ (selected Q τ P σ).emittedShape good j.val) :
    let w := selected Q τ P σ
    DiagramWindow.Horizontal (w.oldShape good (j.val+1)) (w.emittedShape good j.val) ∧
      (w.localNodes good j).forced = ∅ := by
  let w := selected Q τ P σ
  have ne : w.p j ≠ some (w.q j) := fun e => (w.geometric_detour good pad j).mpr e incl
  exact ⟨w.active_horizontal good pad j ne, w.no_local_forced good j ne⟩

theorem crossing_eq_pieri (good : (selected Q τ P σ).Chronology) (pad : Padded b) (j : Fin h) :
    crossing Q τ P σ good j = pieri Q τ P σ good j := by
  let w := selected Q τ P σ
  let c := w.localNodes good j
  simp only [pieri]
  split
  · let r : c.Label := OrderDual.toDual ⟨_,row_kept Q τ P σ good j⟩
    let a : c.Label := OrderDual.toDual ⟨_,col_kept Q τ P σ good j⟩
    exact congrArg (fun M => M r a) (w.localDeletion good pad j).particle
  · rename_i miss
    have he := (w.geometric_detour good pad j).mp miss
    have hc := (selected_p Q τ P σ j (w.q j)).mp he
    have hq : (w.q j : ℝ) = b.table.normalized.rows Q (τ j) := selected_q Q τ P σ j
    rw [hq] at hc
    have eq : crossing Q τ P σ good j = (stepTable Q τ P σ j).normalized.particle
        (reorder Q.val τ j) (reorder P.val σ j) :=
      congrArg (fun M => M (reorder Q.val τ j) (reorder P.val σ j)) (rebuild Q τ P σ good pad j)
    rw [eq]
    unfold normalized at hc
    simp [particle, normalized, stepTable, stepInput_at, stepOutput_at, hc]

/-- The reference path formula contains only the geometric validity
test, a unit detour and the filtered matrices at active steps. -/
def pieriProduct : ℂ :=
  if g : ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t then
    ∏ j, pieri Q τ P σ ((selected Q τ P σ).chronology_iff.mpr g) j
  else 0

theorem pieri_product (pad : Padded b)
    (l : Legal (b.table.normalized.rows Q ∘ τ)) (m : OldLegal (b.table.normalized.cols P) σ) :
    b.table.stream h (reorder Q.val τ) (reorder P.val σ) = pieriProduct Q τ P σ := by
  rw [stream_product Q τ P σ pad l m, diagramProduct, pieriProduct]
  split
  · exact Finset.prod_congr rfl fun i _ => crossing_eq_pieri Q τ P σ _ pad i
  · rfl

end Fourier.Boundary.Nodes.Window
