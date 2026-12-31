import Fourier.StaircasePortListCost
import Fourier.StaircasePortProcessor

/-!
# A uniform convention for individual diagrams

Only the single-diagram list representation is chosen. In particular
different pairs which share an endpoint can use the very same array
for that endpoint. The public circuit is independent of this choice.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT Cauchy Cauchy.Cuts DiagramWindow Exterior.Batch Sweep

structure Format (N p r b : ℕ) where
  rows : YoungDiagram → Runs.ListAt (allocation N p r b)
  reads : ∀ D, D.card ≤ b → Runs.Describes (allocation N p r b) D (rows D)

theorem exists_format (N p r b : ℕ) : Nonempty (Format N p r b) := by
  have h (D : YoungDiagram) : ∃ U : Runs.ListAt (allocation N p r b),
      D.card ≤ b → Runs.Describes (allocation N p r b) D U := by
    by_cases e : D.card ≤ b
    · obtain ⟨U,ok⟩ := Runs.exists_list (allocation N p r b) D
        (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 e))
      exact ⟨U,fun _ => ok⟩
    · exact ⟨fun _ => ⟨0,0⟩,fun w => (e w).elim⟩
  exact ⟨⟨fun D => (h D).choose,fun D => (h D).choose_spec⟩⟩

abbrev count (N p r b : ℕ) := wires (allocation N p r b) (2*b) (depth N p r b)

variable {b N p r : ℕ} (small : b ≤ 2*N) (K : Synthesis.Routine) (F : Format N p r b)

set_option maxHeartbeats 1200000 in
def engine (S : Site b) : S.Engine N p r (count N p r b) where
  program := word _ (2*b) (depth N p r b) K
  input i x := start (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
    (S.board i small p r) (F.rows (S.endpoint i 0)) (F.rows (S.endpoint i 2)) (S.start x i.val)
  output i y := finish (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
    (S.board i small p r) (F.rows (S.endpoint i 0)) (F.rows (S.endpoint i 2)) (S.finish y i.val)
  norm i x := norm (2*b) (depth N p r b) (S.corners i) (S.cap_forced i) (S.board i small p r)
    (S.cap_degree i N p r) (F.rows (S.endpoint i 0)) (F.rows (S.endpoint i 2)) (S.start x i.val)
  acts i x := by
    rw [S.signed_step,norm (2*b) (depth N p r b) (S.corners i) (S.cap_forced i)
      (S.board i small p r) (S.cap_degree i N p r)]
    unfold count
    exact action (2*b) (depth N p r b) K (S.corners i) (S.cap_forced i)
      (S.board i small p r) (S.cap_degree i N p r) (F.rows (S.endpoint i 0)) (F.rows (S.endpoint i 2)) (S.origin i small p r)
      (S.extent (p := p) (r := r) i small) (F.reads _ (S.endpoints i).1)
      (F.reads _ (S.endpoints i).2) (S.start x i.val)

end Fourier.Staircase.Port.Lists
