import Fourier.InputOrders
import Fourier.OutputStrip

/-!
# A physical basis for the input order sum

The legal permutations of the selected columns correspond bijectively
to all star placements and all standard Young tableaux extending the
fixed lower prefix. We evaluate the physical vector on that basis.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip
open Contents Strip Young Young.StripSeed Equiv Triangular Exterior
open OutputStrip (base physicalCell cell_code cell_mem)

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (orient s R) (orient s S)) (P : (nodes c).table.normalized.In h)
  (len : R.card = (lower c P).card + k) (T : Tableau (base (lower c P)))
  (p : Placement k h) (σ : Perm (Fin k)) (l : Legal ((valid c P).labels len ∘ σ))

def extension : Tableau (base R) :=
  ordered (κ := base (lower c P)) (ν := base R) (valid c P) len T σ l

theorem extension_prefix : Extends T (extension c P len T σ l) :=
  ordered_prefix (κ := base (lower c P)) (ν := base R) (valid c P) len T σ l

theorem extension_box (i : Fin k) :
    (extension c P len T σ l).box ⟨(lower c P).card + i.val,by omega⟩ =
      ((valid c P).order len (σ i)).val :=
  ordered_box (κ := base (lower c P)) (ν := base R) (valid c P) len T σ l i

theorem coefficient :
    weight s ((nodes c).table.normalized.cols P) (p.perm σ) =
      p.weight (dualSign s) * vector (κ := base (lower c P)) (ν := base R)
        (valid c P) len T (extension c P len T σ l) := by
  rw [input_weight c P len p σ,extension,ordered_coeff]
  rfl

include len in
theorem size : h = k ∨ h = k+1 := by
  have hsize := (signedIncoming c h P).property.2.2
  change R.card = (lower c P).card + h ∨ R.card + 1 = (lower c P).card + h at hsize
  omega

def pack :
    Placement k h × {ρ : Perm (Fin k) // Legal ((valid c P).labels len ∘ ρ)} ≃
      {π : Perm (Fin h) // OldLegal ((nodes c).table.normalized.cols P) π} := by
  refine Equiv.ofBijective
    (fun u => ⟨u.1.perm u.2.val,(legal c P len u.1 u.2.val).mpr u.2.property⟩) ⟨?_,?_⟩
  · rintro ⟨a,x⟩ ⟨b,y⟩ e
    have he : (a,x.val) = (b,y.val) := Placement.injective (congrArg Subtype.val e)
    have h₁ : a = b := congrArg Prod.fst he
    have h₂ : x.val = y.val := congrArg Prod.snd he
    exact Prod.ext h₁ (Subtype.ext h₂)
  · rintro ⟨π,lπ⟩
    obtain ⟨p,σ,rfl⟩ := Placement.surjective (size c P len) π
    exact ⟨⟨p,⟨σ,(legal c P len p σ).mp lπ⟩⟩,rfl⟩

def orders :
    {π : Perm (Fin h) // OldLegal ((nodes c).table.normalized.cols P) π} ≃
      Placement k h × {U : Tableau (base R) // Extends T U} :=
  (pack c P len).symm.trans (Equiv.prodCongr (Equiv.refl _)
    (orderEquiv (κ := base (lower c P)) (ν := base R) (valid c P) len T))

theorem orders_apply :
    orders c P len T ⟨p.perm σ,(legal c P len p σ).mpr l⟩ =
      (p,⟨extension c P len T σ l,extension_prefix c P len T σ l⟩) := by
  change orders c P len T ((pack c P len) (p,⟨σ,l⟩)) = _
  rw [orders,Equiv.trans_apply,Equiv.symm_apply_apply]
  rfl

theorem extension_initial :
    (extension c P len T σ l).initial (lower c P).card = (lower c P : Set Cell) := by
  have pre := extension_prefix c P len T σ l
  ext d
  change (∃ i, i.val < (lower c P).card ∧ (extension c P len T σ l).box i = d) ↔
    d ∈ (base (lower c P)).val
  rw [T.mem_iff]
  constructor
  · rintro ⟨i,hi,rfl⟩
    exact ⟨⟨i.val,hi⟩,(pre i _ rfl).symm⟩
  · rintro ⟨j,rfl⟩
    exact ⟨⟨j.val,by omega⟩,j.isLt,pre _ j rfl⟩


theorem row_box (i : Fin k) (u : Fin ((orient s R).card+(orient s S).card))
    (hu : (valid c P).labels len (σ i) = ((nodes c).y u : ℝ))
    (gap : (orient s (lower c P)).rowLen u.val + 1 = (orient s R).rowLen u.val) :
    ((valid c P).order len (σ i)).val =
      physicalCell s (u.val,(orient s (lower c P)).rowLen u.val) := by
  let d := (u.val,(orient s (lower c P)).rowLen u.val)
  have mem : d ∈ (orient s R).cells \ (orient s (lower c P)).cells := by
    rw [Finset.mem_sdiff,YoungDiagram.mem_cells,YoungDiagram.mem_cells]
    exact ⟨YoungDiagram.mem_iff_lt_rowLen.mpr (gap ▸ Nat.lt_succ_self _),
      fun e => (lt_irrefl _) (YoungDiagram.mem_iff_lt_rowLen.mp e)⟩
  have hm : physicalCell s d ∈ R.cells \ (lower c P).cells := by
    simpa only [Finset.mem_sdiff,cell_mem,orient_twice] using
      (show physicalCell s d ∈ (orient s (orient s R)).cells \
        (orient s (orient s (lower c P))).cells by
          simpa only [Finset.mem_sdiff,cell_mem] using mem)
  apply (valid c P).inj (Subtype.property _) hm
  rw [cell_code]
  have eq : code (dualSign s) ((valid c P).order len (σ i)).val = (nodes c).y u :=
    Int.cast_injective (α := ℝ) hu
  rw [eq]
  change ((orient s R).rowLen u.val : ℤ) - u.val - 1 =
    ((orient s (lower c P)).rowLen u.val : ℤ) - u.val
  omega

include p in
theorem slot_row (i : Fin k) (u : Fin ((orient s R).card+(orient s S).card))
    (hu : (valid c P).labels len (σ i) = ((nodes c).y u : ℝ)) :
    (orient s (lower c P)).rowLen u.val + 1 = (orient s R).rowLen u.val := by
  let a := reorder P.val (p.perm σ) (p.slot i)
  have hs : (nodes c).table.p a = some ((nodes c).y u : ℝ) :=
    (slot_content c P len p σ i).trans (congrArg some hu)
  have he : (OrderDual.ofDual a).val = u.succ := (nodes c).rawCol_inj hs
  rw [orient_lower]
  exact (incoming_row c P a _ (congrArg Fin.val he)).mp
    (P.val.val.orderEmbOfFin_mem P.val.property _)

end Fourier.DiagramWindow.InputStrip
