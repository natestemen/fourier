import Fourier.StaircasePortCache
import Fourier.StaircasePortListEngine

/-!
# The same canonical shape encoding for a move and a crossing

Choose one representation for every bounded diagram. A strip
transition writes precisely the list read by the crossing processor
for that shape, regardless of the direction from which it was reached.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Exterior.Batch DiagramWindow Sweep

variable {N p r b : ℕ} (small : b ≤ 2*N)

def Canonical (T : Format N p r b) : Prop :=
  ∀ D, D.card ≤ b → Normal D (T.rows D)

include small in
theorem range (p r : ℕ) {D : YoungDiagram} (h : D.card ≤ b) :
    D.card < 2^(allocation N p r b).d :=
  lt_of_le_of_lt (by omega : D.card ≤ 3*b) (grid_range (p := p) (r := r) small)

include small in
theorem canonical (p r : ℕ) : ∃ T : Format N p r b, Canonical T := by
  have h (D : YoungDiagram) : ∃ U : ListAt (allocation N p r b), D.card ≤ b → Normal D U := by
    by_cases e : D.card ≤ b
    · obtain ⟨U,u⟩ := normal_exists (depth N p r b) (range small p r e)
        (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 e))
      exact ⟨U,fun _ => u⟩
    · exact ⟨fun _ => ⟨0,0⟩,fun w => (e w).elim⟩
  let f := fun D => (h D).choose
  have valid (D : YoungDiagram) (hD : D.card ≤ b) : Normal D (f D) := (h D).choose_spec hD
  exact ⟨⟨f,fun D e => (valid D e).describes rfl⟩,valid⟩

include small in
theorem transition {D E : YoungDiagram} {T : Format N p r b} (normal : Canonical T)
    (edge : Horizontal D E ∨ Vertical D E) (fit : E.card ≤ b) :
    let a := allocation N p r b
    ∃ F : Edges a, Grows a D E F ∧
      eval (HandOff.pass a (depth N p r b))
        (ket (HandOff.both a D E F (code a D (T.rows D)) (fun _ => false))) =
      ket (HandOff.both a D E F (fun _ => false) (code a E (T.rows E))) := by
  let a := allocation N p r b
  have room : Nat.sqrt (2*E.card) ≤ a.K-1 := Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 fit)
  have size := range small p r fit
  have present : ∃ F : Edges a, Grows a D E F := by
    rcases edge with h|h
    · exact Move.horizontal h size (room.trans (Nat.sub_le _ _))
    · exact Move.vertical h size (room.trans (Nat.sub_le _ _))
  obtain ⟨F,g⟩ := present
  exact ⟨F,g,HandOff.move (depth N p r b) (normal D (g.card.trans fit)) (normal E fit) g size room⟩

end Fourier.Staircase.Port.Lists
