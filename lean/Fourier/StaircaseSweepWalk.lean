import Fourier.StaircaseSweepDeck
import Fourier.StaircaseCauchyCoherent
import Fourier.StaircaseSweepMachine

/-!
# One literal Clifford+T list for every occupied sector of a site

The common word touches the walk and record bank. It acts identically
on the remaining registers even when distinct spectator sectors have
identical numerical records.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Site
open CliffordT Cauchy

variable {b N p t q : ℕ} (S : Site b)

/-- A common processor with explicit ports and no dependence of
the list of gates on the spectator. The width is kept abstract while
lifting the estimate to the full tape. -/
structure Engine (S : Site b) (N p t q : ℕ) where
  program : Circuit q
  input : S.Live → (S.Input → ℂ) → State q
  output : S.Live → (S.Output → ℂ) → State q
  norm : ∀ z x, ‖input z x‖ = ‖S.start x z.val‖
  acts : ∀ z x, dist (eval program (input z x)) (output z (S.crossing.layer x)) ≤
    tol (allocation N p t b).r * ‖input z x‖

def physical (small : b ≤ 2*N) (p t : ℕ) (K : Synthesis.Routine) :
    S.Engine N p t (Deck.qubits (allocation N p t b)) where
  program := Deck.word (allocation N p t b) K
  input z := S.sourceState z small p t
  output z := S.targetState z small p t
  norm z x := S.source_norm z small p t x
  acts z x := S.deck_step z small p t K x

namespace Engine
variable {S} (E : S.Engine N p t q)

def packed (x : S.Input → ℂ) :=
  ∑ z : S.Live, Control.embed (S.tag z) q (E.input z x)

def finished (y : S.Output → ℂ) :=
  ∑ z : S.Live, Control.embed (S.tag z) q (E.output z y)

def walk : Circuit (fullSize b q) := place (Control.front q (tagBits b)) E.program

theorem length : E.walk.length = E.program.length := place_length _ _

theorem walk_error (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (enough : S.todo.length ≤ bitReserve b) (x : S.Input → ℂ) :
    dist (eval E.walk (E.packed x)) (E.finished (S.crossing.layer x)) ≤
      tol (allocation N p t b).r * amplitudeNorm x := by
  let labels : S.Live ↪ Bits (tagBits b) := ⟨S.tag,S.tag_injective bal enough⟩
  let v := fun z => E.input z x
  let w := fun z => E.output z (S.crossing.layer x)
  have mass : ∑ z, ‖v z‖^2 = ∑ i, ‖x i‖^2 := by
    rw [← S.start_mass]
    exact Finset.sum_congr rfl fun i _ => congrArg (·^2) (E.norm i x)
  have e := Control.combine labels (place (Control.front q (tagBits b)) E.program)
    (fun _ => E.program) v w (fun z => Control.place_run (labels z) E.program)
    (tol_nonneg (allocation N p t b).r) (fun z => E.acts z x)
  rw [amplitudeNorm,← mass,← Control.norm_sum labels,Real.sqrt_sq (norm_nonneg _)]
  exact e

end Engine

theorem physical_cost (small : b ≤ 2*N) (p t : ℕ) (K : Synthesis.Routine) :
    (S.physical small p t K).program.length ≤
      10^36*(K.factor+1)*(allocation N p t b).K*(allocation N p t b).D^7 :=
  (Deck.resource (allocation N p t b) K).2

end Fourier.Staircase.Sweep.Site
