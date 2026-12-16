import Fourier.CornerEndpoints
import Fourier.TransposeBranch
import Fourier.StripSeed
import Fourier.VerticalCoordinates

/-!
# Physical labels in either signed orientation

For a vertical crossing, transpose the two diagrams before building
the window and transpose the resulting interior shape back. The
decoration is computed from the actual boundary diagrams. A family
of such sectors can mix both orientations and arbitrary degrees.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow

open Boundary RectangleSchedule Young Young.StripSeed Strip

def dualSign : Orientation → Orientation
  | .horizontal => .vertical
  | .vertical => .horizontal

def orient : Orientation → YoungDiagram → YoungDiagram
  | .horizontal, D => D
  | .vertical, D => D.transpose

variable {s : Orientation} {R S A B : YoungDiagram} {h : ℕ}

@[simp] theorem orient_twice (s : Orientation) (D : YoungDiagram) :
    orient s (orient s D) = D := by cases s <;> simp [orient]

@[simp] theorem orient_card (s : Orientation) (D : YoungDiagram) :
    (orient s D).card = D.card := by cases s <;> simp [orient]

theorem oriented_horizontal :
    Valid s A B ↔ Horizontal (orient s A) (orient s B) := by
  cases s with
  | horizontal => rfl
  | vertical =>
    exact ⟨TransposeBranch.horizontal,
      fun v => by simpa [orient, Valid] using TransposeBranch.vertical v⟩

theorem oriented_vertical :
    Valid (dualSign s) A B ↔ Vertical (orient s A) (orient s B) := by
  cases s with
  | horizontal => rfl
  | vertical =>
    exact ⟨TransposeBranch.vertical,
      fun v => by simpa [orient, Valid, dualSign] using TransposeBranch.horizontal v⟩

abbrev SignedValley (s : Orientation) (R S : YoungDiagram) (h : ℕ) :=
  {K : YoungDiagram // Valid (dualSign s) K R ∧ Valid s K S ∧
    (R.card = K.card + h ∨ R.card+1 = K.card + h)}

abbrev SignedPeak (s : Orientation) (R S : YoungDiagram) (h : ℕ) :=
  {T : YoungDiagram // Valid s R T ∧ Valid (dualSign s) S T ∧ T.card = S.card + h}

def orientValley (s : Orientation) (R S : YoungDiagram) (h : ℕ) :
    SignedValley s R S h ≃ Valley (orient s R) (orient s S) h where
  toFun K := ⟨orient s K.val, oriented_vertical.mp K.property.1,
    oriented_horizontal.mp K.property.2.1, by simpa only [orient_card] using K.property.2.2⟩
  invFun K := ⟨orient s K.val, oriented_vertical.mpr (by rw [orient_twice]; exact K.property.1),
    oriented_horizontal.mpr (by rw [orient_twice]; exact K.property.2.1),
    by simpa only [orient_card] using K.property.2.2⟩
  left_inv K := Subtype.ext (orient_twice _ _)
  right_inv K := Subtype.ext (orient_twice _ _)

def orientPeak (s : Orientation) (R S : YoungDiagram) (h : ℕ) :
    SignedPeak s R S h ≃ Peak (orient s R) (orient s S) h where
  toFun T := ⟨orient s T.val, oriented_horizontal.mp T.property.1,
    oriented_vertical.mp T.property.2.1, by simpa only [orient_card] using T.property.2.2⟩
  invFun T := ⟨orient s T.val, oriented_horizontal.mpr (by rw [orient_twice]; exact T.property.1),
    oriented_vertical.mpr (by rw [orient_twice]; exact T.property.2.1),
    by simpa only [orient_card] using T.property.2.2⟩
  left_inv T := Subtype.ext (orient_twice _ _)
  right_inv T := Subtype.ext (orient_twice _ _)

theorem signed_valley (K : SignedValley s R S h) : Compatible (orient s R) (orient s S) :=
  valley (oriented_vertical.mp K.property.1) (oriented_horizontal.mp K.property.2.1)

theorem signed_peak (T : SignedPeak s R S h) : Compatible (orient s R) (orient s S) :=
  peak (oriented_vertical.mp T.property.2.1) (oriented_horizontal.mp T.property.1)


variable (c : Compatible (orient s R) (orient s S))

def decoration : Option (nodes c).table.normalized.Physical := by
  cases s
  · exact some (Nodes.vertical (R := R) (S := S) c)
  · exact none

def signedTile (h : ℕ) : Tile := tile c h (decoration c)

def signedIncoming (h : ℕ) : (signedTile c h).Source ≃ SignedValley s R S h :=
  (incoming c h).trans (orientValley s R S h).symm

def signedOutgoing (h : ℕ) : (signedTile c h).Target ≃ SignedPeak s R S h :=
  (outgoing c h).trans (orientPeak s R S h).symm

theorem signed_initial (Q : (nodes c).table.normalized.Out h) (τ : Equiv.Perm (Fin h))
    (P : (nodes c).table.normalized.In h) (σ : Equiv.Perm (Fin h))
    (ok : (Nodes.Window.selected Q τ P σ).Chronology) :
    orient s ((Nodes.Window.selected Q τ P σ).oldShape ok 0) = (signedIncoming c h P).val := by
  rw [selected_initial c Q τ P σ ok]
  rfl

theorem signed_final (Q : (nodes c).table.normalized.Out h) (τ : Equiv.Perm (Fin h))
    (P : (nodes c).table.normalized.In h) (σ : Equiv.Perm (Fin h))
    (ok : (Nodes.Window.selected Q τ P σ).Chronology) :
    orient s ((Nodes.Window.selected Q τ P σ).emittedShape ok h) = (signedOutgoing c h Q).val := by
  rw [selected_final c Q τ P σ ok]
  rfl

private def forgetCompatible {ι : Type} {p : ι → Prop} {D : ι → Type}
    (valid : ∀ i, D i → p i) : (Σ i : {i // p i}, D i.val) ≃ (Σ i, D i) where
  toFun a := ⟨a.1.val, a.2⟩
  invFun a := ⟨⟨a.1, valid a.1 a.2⟩, a.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The family is indexed by untouched spectator data. No compatibility
hypothesis is needed on that family. A geometric label on either side
already proves its sector is compatible. -/
def signedSplit {ι : Type} (s : ι → Orientation) (R S : ι → YoungDiagram) (h : ι → ℕ) :
    Split (Σ i, SignedValley (s i) (R i) (S i) (h i))
      (Σ i, SignedPeak (s i) (R i) (S i) (h i)) where
  Sector := {i // Compatible (orient (s i) (R i)) (orient (s i) (S i))}
  tile i := signedTile i.property (h i.val)
  incoming := (Equiv.sigmaCongrRight fun i : {i // Compatible (orient (s i) (R i)) (orient (s i) (S i))} =>
    signedIncoming i.property (h i.val)).trans
    (forgetCompatible (D := fun i => SignedValley (s i) (R i) (S i) (h i)) (fun _ => signed_valley))
  outgoing := (Equiv.sigmaCongrRight fun i : {i // Compatible (orient (s i) (R i)) (orient (s i) (S i))} =>
    signedOutgoing i.property (h i.val)).trans
    (forgetCompatible (D := fun i => SignedPeak (s i) (R i) (S i) (h i)) (fun _ => signed_peak))

end Fourier.DiagramWindow
