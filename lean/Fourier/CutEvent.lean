import Fourier.PieriEvent
import Fourier.CutCorners
import Fourier.VerticalPieri

/-!
# Recover the signed Young coefficients along a selected path

The four shapes and the two actual corner cells are read from the cut.
The matrix element agrees with the physical signed coefficient on each
branch. This includes the input star and detours of either orientation.
-/

noncomputable section
namespace Fourier.Boundary.Nodes.Window
open Contents Young Young.PieriDetour Young.PieriWeights
open SignedWindow SignedWindow.Data Equiv Exterior Triangular DiagramWindow
open scoped Classical Matrix

variable {n h : ℕ} {b : Nodes n}
  (Q : b.table.normalized.Out h) (τ : Perm (Fin h))
  (P : b.table.normalized.In h) (σ : Perm (Fin h))
  (ok : (selected Q τ P σ).Chronology) (pad : Padded b) (j : Fin h)

def inputIndex := label b (reorder P.val σ j)
def outputIndex := label b (reorder Q.val τ j)

theorem input_pos :
    (selected Q τ P σ).p j =
      Fin.cases none (fun i => some (b.y i)) (inputIndex P σ j) := rfl

def inputBox : Option Cell :=
  Fin.cases none (fun i => some ((selected Q τ P σ).oldBox ok j i)) (inputIndex P σ j)

def event : PieriEvent .horizontal where
  κ := (selected Q τ P σ).oldShape ok j.val
  L := (selected Q τ P σ).oldShape ok (j.val+1)
  ν := (selected Q τ P σ).emittedShape ok j.val
  μ := (selected Q τ P σ).emittedShape ok (j.val+1)
  a := inputBox Q τ P σ ok j
  b := (selected Q τ P σ).emittedBox ok j (outputIndex Q τ j)
  input := by
    have hp := input_pos Q τ P σ j
    unfold inputBox
    generalize inputIndex P σ j = i at hp ⊢
    cases i using Fin.cases with
    | zero => exact (selected Q τ P σ).star_unchanged ok j hp
    | succ i => exact (selected Q τ P σ).old_adds ok pad j i hp
  output := (selected Q τ P σ).emitted_adds ok pad j _ rfl
  src := (selected Q τ P σ).geometric_horizontal ok _
  dst := (selected Q τ P σ).geometric_horizontal ok _

theorem event_coeff :
    ((event Q τ P σ ok pad j).coeff : ℂ) = pieri Q τ P σ ok j := by
  let x := event Q τ P σ ok pad j
  let w := selected Q τ P σ
  let r := outputIndex Q τ j
  by_cases incl : x.L ≤ x.ν
  · rw [← crossing_eq_pieri Q τ P σ ok pad j]
    have strip : DiagramWindow.Horizontal x.L x.ν := x.middle incl
    have lo : x.L.rowLen n = 0 := w.old_tail ok _
    have hi : x.ν.rowLen (n+1) = 0 := w.emitted_tail ok _
    have hr : r.val = x.b.1 := rfl
    change (x.coeff : ℂ) = (paddedTable n x.L x.ν).normalized.particle r (inputIndex P σ j)
    have ha : x.a = Fin.cases none (fun i => some (w.oldBox ok j i)) (inputIndex P σ j) := rfl
    generalize inputIndex P σ j = i at ha ⊢
    cases i using Fin.cases with
    | zero =>
      rw [x.star ha]
      exact (padded_star lo hi strip x.dst x.output r hr).symm
    | succ i =>
      change x.a = some (w.oldBox ok j i) at ha
      rw [x.active incl ha]
      exact (padded_old lo hi strip x.src x.dst (x.old_edge ha) x.output r hr i rfl).symm
  · have bad : ¬w.oldShape ok (j.val+1) ≤ w.emittedShape ok j.val := incl
    rw [x.detour incl]
    rw [pieri, if_neg bad, Complex.ofReal_one]

theorem emitted_code :
    -(selected Q τ P σ).q j = VerticalCoefficient.coord (event Q τ P σ ok pad j).b.swap := by
  apply (Int.cast_injective (α := ℝ))
  rw [Int.cast_neg, VerticalCoefficient.cast_coord, TransposeBranch.content_swap]
  exact congrArg Neg.neg ((selected Q τ P σ).emitted_content ok pad j (outputIndex Q τ j) rfl).symm

theorem old_code :
    ((selected Q τ P σ).p j).map Neg.neg =
      (event Q τ P σ ok pad j).a.map (fun c => VerticalCoefficient.coord c.swap) := by
  change _ = (inputBox Q τ P σ ok j).map _
  have hp := input_pos Q τ P σ j
  unfold inputBox
  generalize inputIndex P σ j = i at hp ⊢
  cases i using Fin.cases with
  | zero => rw [hp]; rfl
  | succ i =>
    change (selected Q τ P σ).p j = some (b.y i) at hp
    rw [hp]
    apply congrArg some
    apply (Int.cast_injective (α := ℝ))
    change ((-b.y i : ℤ) : ℝ) =
      (VerticalCoefficient.coord ((selected Q τ P σ).oldBox ok j i).swap : ℝ)
    rw [Int.cast_neg, VerticalCoefficient.cast_coord, TransposeBranch.content_swap,
      (selected Q τ P σ).old_content ok pad j i hp]

section Vertical

variable {R S : YoungDiagram} (c : Compatible R.transpose S.transpose)
  (Z : (nodes c).table.normalized.Out h) (ρ : Perm (Fin h))
  (Y : (nodes c).table.normalized.In h) (π : Perm (Fin h))
  (good : (selected Z ρ Y π).Chronology)

theorem event_vertical (t : Fin h) :
    ((event Z ρ Y π good (diagram_padded c) t).transpose.coeff : ℂ) =
      verticalPieri c Z ρ Y π good t := by
  let x := event Z ρ Y π good (diagram_padded c) t
  have hq : (vertical c).q (reorder Z.val ρ t) = VerticalCoefficient.coord x.b.swap :=
    emitted_code Z ρ Y π good (diagram_padded c) t
  have hp : (vertical c).p (reorder Y.val π t) = x.a.map (fun a => VerticalCoefficient.coord a.swap) :=
    (selected_vertical_p c Z ρ Y π t).trans (old_code Z ρ Y π good (diagram_padded c) t)
  by_cases sub : (selected Z ρ Y π).oldShape good (t.val+1) ≤ (selected Z ρ Y π).emittedShape good t.val
  · rw [x.transpose_coeff (vertical c) _ _ hq hp sub, Complex.ofReal_mul, Complex.ofReal_intCast,
      event_coeff Z ρ Y π good (diagram_padded c) t, verticalPieri, pieri, if_pos sub, if_pos sub]
    rfl
  · have miss : ¬x.transpose.L ≤ x.transpose.ν := fun e => sub (YoungDiagram.transpose_le_iff.mp e)
    rw [x.transpose.detour miss, verticalPieri, if_neg sub, Complex.ofReal_one]

end Vertical
end Fourier.Boundary.Nodes.Window
