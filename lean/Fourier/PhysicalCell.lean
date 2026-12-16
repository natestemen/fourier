import Fourier.PhysicalStream
import Fourier.PhysicalMinor

/-!
# The physical signed cell

Contract a single representation matrix against the old strip and
the star placements. On every extending output tableau this gives
the new signed strip times the compressed tile times the incoming
column. A second contraction recovers the tile without a nonzero-entry
promise or a selected tableau order.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow.PhysicalStream
open Contents Strip Young Young.SignedInduction Young.StripSeed Young.PieriDetour
open InputStrip (Placement lower sourceVector targetVector)
open OutputStrip (base target)

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (orient s R) (orient s S))
  (P : (nodes c).table.normalized.In h) (len : R.card = (lower c P).card + k)
  (V : Tableau (base (lower c P))) (Q : (nodes c).table.normalized.Out h)
  (T : Tableau (base S)) (g : GroupN S.card)

def transfer (Y : Tableau (target c Q)) : ℂ :=
  ∑ p : Placement k h, ∑ W : Tableau (base R),
    (entry s W Y ((stream c P len p).perm g h le_rfl) : ℂ) *
      ((p.weight (dualSign s) * sourceVector c P len V W : ℝ) : ℂ)

theorem cell (Y : Tableau (target c Q)) (pre : Extends T Y) :
    transfer c P len V Q g Y =
      (targetVector c Q T Y : ℂ) * (signedTile c h).compressed Q P * (entry s V T g : ℂ) := by
  let F := Boundary.Nodes.Window.prefixes h
  exact InputStrip.scaled_minor_all c P len V Q T F (entry s V T g)
    (fun Y p W => (entry s W Y ((stream c P len p).perm g h le_rfl) : ℂ))
    (fun τ o p ρ l => (single_column c Q τ P len p ρ V l T o g F).symm) Y pre

private theorem contract {m n : ℕ} {A : Shape m} {B : Shape n} {h : ℕ}
    (v : Valid s A.val B.val) (size : n = m+h) (U : Tableau A)
    (f : Tableau B → ℂ) (z : ℂ)
    (he : ∀ Y, Extends U Y → f Y = (vector v size U Y : ℂ) * z) :
    (∑ Y, (vector v size U Y : ℂ) * f Y) = z := by
  calc
    _ = ∑ Y, ((vector v size U Y ^ 2 : ℝ) : ℂ) * z := by
      refine Finset.sum_congr rfl fun Y _ => ?_
      by_cases nz : vector v size U Y = 0
      · simp [nz]
      rw [he Y (vector_prefix v size U Y nz), Complex.ofReal_pow, sq, mul_assoc]
    _ = z := by rw [← Finset.sum_mul, ← Complex.ofReal_sum, vector_norm, Complex.ofReal_one, one_mul]

theorem projected :
    (∑ Y, (targetVector c Q T Y : ℂ) * transfer c P len V Q g Y) =
      (signedTile c h).compressed Q P * (entry s V T g : ℂ) := by
  apply contract (OutputStrip.valid c Q) rfl T
  intro Y pre
  rw [cell c P len V Q T g Y pre, mul_assoc]

theorem incoming : Valid s (base (lower c P)).val (base S).val :=
  (signedIncoming c h P).property.2.1

theorem outgoing : Valid s (base R).val (target c Q).val :=
  (signedOutgoing c h Q).property.1

def gap := S.card - (lower c P).card

theorem length_in : S.card = (lower c P).card + gap c P :=
  (Nat.add_sub_of_le (show (lower c P).card ≤ S.card from
    Finset.card_le_card (incoming c P).le)).symm

abbrev initialVector : Tableau (base S) → ℝ :=
  vector (incoming c P) (length_in c P) V

theorem recover :
    (∑ T, (initialVector c P V T : ℂ) *
      ∑ Y, (targetVector c Q T Y : ℂ) * transfer c P len V Q 1 Y) =
    (normalization (lower c P) S : ℂ) * (signedTile c h).compressed Q P := by
  apply contract (incoming c P) (length_in c P) V
  intro T _
  rw [projected, entry_valid (incoming c P) (length_in c P), SignedInduction.column, (representation _).one,
    Matrix.one_mulVec, Pi.smul_apply, smul_eq_mul, Complex.ofReal_mul]
  change _ * ((normalization (lower c P) S : ℂ) * _) = _
  ring

end Fourier.DiagramWindow.PhysicalStream
