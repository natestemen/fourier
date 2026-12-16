import Fourier.StripOrders
import Fourier.OrientedSectors
import Fourier.CutCorners

/-!
# Ordered output letters and the physical strip tableau

The output letters are the added cells in the increasing coordinate
order of the dual strip. A legal permutation therefore indexes an
actual extension of every fixed tableau of the left boundary.
On a chronological path its initial shapes at all cuts agree with
the diagrams used by the streamed Young matrix elements.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.OutputStrip
open Contents Young Young.StripSeed Young.PieriDetour Strip Equiv Exterior Triangular Boundary

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ}

/-- Return an actual cell to the untransposed diagram. -/
def physicalCell : Orientation → Cell → Cell
  | .horizontal, d => d
  | .vertical, d => d.swap

theorem cell_mem (s : Orientation) (D : YoungDiagram) (d : Cell) :
    physicalCell s d ∈ (orient s D).cells ↔ d ∈ D.cells := by
  cases s <;> simp [physicalCell, orient]

theorem cell_code (s : Orientation) (d : Cell) :
    code (dualSign s) (physicalCell s d) = (d.2 : ℤ) - d.1 := by
  cases s <;> rfl

theorem cell_adds (s : Orientation) {A B : YoungDiagram} {d : Cell} (e : Adds A B d) :
    Adds (orient s A) (orient s B) (physicalCell s d) := by
  cases s
  · exact TransposeBranch.adds e
  · exact e

def base (S : YoungDiagram) : Shape S.card := ⟨S,rfl⟩

variable (c : Compatible (orient s R) (orient s S)) (Q : (nodes c).table.normalized.Out h)

def target : Shape (S.card+h) :=
  ⟨(signedOutgoing c h Q).val,(signedOutgoing c h Q).property.2.2⟩

theorem valid : Valid (dualSign s) (base S).val (target c Q).val :=
  (signedOutgoing c h Q).property.2.1

/-- The cell represented by a retained output letter. -/
def box (a : (nodes c).Label) : Cell :=
  physicalCell s (key c a, (orient s S).rowLen (key c a))

theorem box_mem (a : (nodes c).Label) (ha : a ∈ Q.val.val) :
    box c a ∈ (target c Q).val.cells \ S.cells := by
  let d : Cell := (key c a, (orient s S).rowLen (key c a))
  change physicalCell s d ∈ (orient s (outgoing c h Q).val).cells \ S.cells
  rw [Finset.mem_sdiff, cell_mem]
  refine ⟨?_,?_⟩
  · rw [YoungDiagram.mem_cells]
    exact YoungDiagram.mem_iff_lt_rowLen.mpr
      ((outgoing_row c Q a).mp ha ▸ Nat.lt_succ_self _)
  · have hn : d ∉ (orient s S).cells := by
      simp [d, YoungDiagram.mem_iff_lt_rowLen]
    simpa only [orient_twice] using mt (cell_mem s (orient s S) d).mp hn

theorem box_code (a : (nodes c).Label) :
    (code (dualSign s) (box c a) : ℝ) = (nodes c).table.normalized.q a := by
  rw [box, cell_code]
  rfl

/-- The canonical word gauge agrees with the actual row register. -/
theorem labels :
    (valid c Q).labels (length_eq (base S) (target c Q) rfl) =
      (nodes c).table.normalized.rows Q := by
  symm
  apply sorted_of_inclusion ((nodes c).rows_increasing.comp
    (Q.val.val.orderEmbOfFin Q.val.property).strictMono) ((valid c Q).sorted _)
  intro i
  change (nodes c).table.normalized.q (word Q.val i) ∈ _
  rw [← box_code]
  exact (valid c Q).mem_labels _ (box_mem c Q _ (Q.val.val.orderEmbOfFin_mem Q.val.property i))

theorem sorted_box (i : Fin h) :
    ((valid c Q).order (length_eq (base S) (target c Q) rfl) i).val =
      box c (word Q.val i) := by
  apply (valid c Q).inj (Subtype.property _) (box_mem c Q _ (Q.val.val.orderEmbOfFin_mem Q.val.property i))
  apply Int.cast_injective (α := ℝ)
  rw [box_code]
  exact congrFun (labels c Q) i

variable (T : Tableau (base S)) (τ : Perm (Fin h))
  (legal : Legal ((nodes c).table.normalized.rows Q ∘ τ))

include legal in
theorem legal_labels :
    Legal ((valid c Q).labels (length_eq (base S) (target c Q) rfl) ∘ τ) := by
  rw [labels]
  exact legal

def extension : Tableau (target c Q) :=
  ordered (valid c Q) rfl T τ (legal_labels c Q τ legal)

theorem extension_prefix : Extends T (extension c Q T τ legal) :=
  ordered_prefix (valid c Q) rfl T τ (legal_labels c Q τ legal)

theorem extension_box (j : Fin h) :
    (extension c Q T τ legal).box ⟨S.card+j.val,by omega⟩ = box c (reorder Q.val τ j) :=
  (ordered_box (valid c Q) rfl T τ (legal_labels c Q τ legal) j).trans (sorted_box c Q (τ j))

/-- A coefficient of the physical canonical signed vector, in the
coordinate convention of the minor formula. -/
theorem coefficient :
    vector (valid c Q) rfl T (extension c Q T τ legal) =
      (dualSign s).coeff ((nodes c).table.normalized.rows Q) τ := by
  rw [extension, ordered_coeff, labels]

/-- Legal orders are in bijection with all extending tableaux,
including when the strip is empty. -/
def orders : {ρ : Perm (Fin h) // Legal ((nodes c).table.normalized.rows Q ∘ ρ)} ≃
    {U : Tableau (target c Q) // Extends T U} := by
  refine Equiv.ofBijective
    (fun ρ => ⟨extension c Q T ρ.val ρ.property,extension_prefix c Q T ρ.val ρ.property⟩) ⟨?_,?_⟩
  · intro ρ π e
    exact Subtype.ext (ordered_injective (valid c Q) rfl T
      (l := legal_labels c Q ρ.val ρ.property) (r := legal_labels c Q π.val π.property)
      (congrArg Subtype.val e))
  · intro U
    obtain ⟨ρ,l,e⟩ := ordered_surjective (valid c Q) rfl T U.val U.property
    rw [labels] at l
    exact ⟨⟨ρ,l⟩,Subtype.ext e⟩

theorem orders_apply (l : Legal ((nodes c).table.normalized.rows Q ∘ τ)) :
    (orders c Q T ⟨τ,l⟩).val = extension c Q T τ l := rfl

theorem horizontal_coefficient (c : Compatible (orient .horizontal R) (orient .horizontal S))
    (Q : (nodes c).table.normalized.Out h) (T : Tableau (base S)) (τ : Perm (Fin h))
    (l : Legal ((nodes c).table.normalized.rows Q ∘ τ)) :
    vector (valid c Q) rfl T (extension c Q T τ l) =
      V ((nodes c).table.normalized.rows Q) τ := coefficient c Q T τ l

theorem vertical_coefficient (c : Compatible (orient .vertical R) (orient .vertical S))
    (Q : (nodes c).table.normalized.Out h) (T : Tableau (base S)) (τ : Perm (Fin h))
    (l : Legal ((nodes c).table.normalized.rows Q ∘ τ)) :
    vector (valid c Q) rfl T (extension c Q T τ l) =
      root ((nodes c).table.normalized.rows Q ∘ τ) / Real.sqrt (h.factorial : ℝ) :=
  coefficient c Q T τ l

section Chain
open Boundary.Nodes.Window

variable (P : (nodes c).table.normalized.In h) (σ : Perm (Fin h))
  (ok : (selected Q τ P σ).Chronology)

/-- The cell determined from the outer endpoint alone is the cell
inserted by the actual streamed cut. Earlier letters hit other rows. -/
theorem step (j : Fin h) :
    Adds (DiagramWindow.orient s ((selected Q τ P σ).emittedShape ok j.val))
      (DiagramWindow.orient s ((selected Q τ P σ).emittedShape ok (j.val+1)))
      (box c (reorder Q.val τ j)) := by
  let w := selected Q τ P σ
  let a := reorder Q.val τ j
  let r := (OrderDual.ofDual a).val
  have e := w.emitted_adds ok (diagram_padded c) j r rfl
  have he := w.emitted_len ok (diagram_padded c) j.val r
  rw [Boundary.Nodes.Window.emitted, w.selected_x j r rfl j, if_neg (lt_irrefl _)] at he
  change ((w.emittedShape ok j.val).rowLen r.val : ℤ) =
    ((DiagramWindow.orient s S).rowLen r.val : ℤ) - r.val + 0 + r.val at he
  have len : (w.emittedShape ok j.val).rowLen r.val =
      (DiagramWindow.orient s S).rowLen r.val := by omega
  unfold Boundary.Nodes.Window.emittedBox at e
  rw [len] at e
  exact cell_adds s e

theorem extension_initial :
    (extension c Q T τ legal).initial S.card = (S : Set Cell) := by
  have pre := extension_prefix c Q T τ legal
  ext d
  change (∃ i, i.val < S.card ∧ (extension c Q T τ legal).box i = d) ↔ d ∈ (base S).val
  rw [T.mem_iff]
  constructor
  · rintro ⟨i,hi,rfl⟩
    exact ⟨⟨i.val,hi⟩,(pre i _ rfl).symm⟩
  · rintro ⟨j,rfl⟩
    exact ⟨⟨j.val,by omega⟩,j.isLt,pre _ j rfl⟩

/-- At every cut the tableau prefix has exactly the emitted shape,
in physical coordinates. This identifies the whole emitted chain. -/
theorem chain (t : ℕ) (ht : t ≤ h) :
    (extension c Q T τ legal).initial (S.card+t) =
      (DiagramWindow.orient s ((selected Q τ P σ).emittedShape ok t) : Set Cell) := by
  induction t with
  | zero =>
    rw [Nat.add_zero, extension_initial, emitted_initial c _ ok, orient_twice]
  | succ t ih =>
    let j : Fin h := ⟨t,ht⟩
    let r : Fin (S.card+h) := ⟨S.card+t,by omega⟩
    have stepU := (extension c Q T τ legal).insert_step r
    change (extension c Q T τ legal).initial (S.card+t+1) =
      insert ((extension c Q T τ legal).box ⟨S.card+j.val,by omega⟩)
        ((extension c Q T τ legal).initial (S.card+t)) at stepU
    rw [← Nat.add_assoc, stepU, extension_box, ih (by omega)]
    have he := (step c Q τ P σ ok j).cells
    apply Set.ext
    intro d
    rw [Set.mem_insert_iff]
    exact (Finset.mem_insert.trans Iff.rfl).symm.trans
      ((congrArg (fun x : Finset Cell => d ∈ x) he).symm.to_iff)

end Chain

end Fourier.DiagramWindow.OutputStrip
