import Fourier.StaircasePortHardware
import Fourier.StaircaseSweepSigned

/-!
# The new processor at the actual sweep sites

Occupations and geometry are ordinary basis labels. The two exact
conversions, the seed banks, the synthesized walk, and the erasure
of all those registers are internal to one public circuit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Site
open CliffordT Cauchy DiagramWindow Exterior.Batch Port

variable {b N : ℕ} (S : Site b) (z : S.Live) (small : b ≤ 2*N) (p r : ℕ)
    (K : Synthesis.Routine)

def compact : S.Engine N p r (Port.Phase.wires (allocation N p r b)) where
  program := Port.Phase.word (allocation N p r b) K
  input i x := Port.Phase.stateIn (S.corners i) (S.cap_forced i) (S.board i small p r)
    (S.start x i.val)
  output i y := Port.Phase.stateOut (S.corners i) (S.cap_forced i) (S.board i small p r)
    (S.finish y i.val)
  norm i x := Port.Phase.norm (S.corners i) (S.cap_forced i) (S.board i small p r)
    (S.cap_degree i N p r) (S.start x i.val)
  acts i x := by
    rw [S.signed_step,Port.Phase.norm (S.corners i) (S.cap_forced i) (S.board i small p r)
      (S.cap_degree i N p r)]
    exact Port.Phase.action K (S.corners i) (S.cap_forced i) (S.board i small p r)
      (S.cap_degree i N p r) (S.start x i.val)

theorem compact_input (x : S.Input → ℂ) :
    (S.compact small p r K).input z x =
      ∑ i, x (S.crossing.incoming ⟨z.val,i⟩) • ket
        (Port.Phase.codeIn (S.corners z) (S.cap_forced z) (S.board z small p r) i) := rfl

theorem compact_output (x : S.Output → ℂ) :
    (S.compact small p r K).output z x =
      ∑ i, x (S.crossing.outgoing ⟨z.val,i⟩) • ket
        (Port.Phase.codeOut (S.corners z) (S.cap_forced z) (S.board z small p r) i) := rfl

abbrev compactWidth (N p r b : ℕ) := Port.Phase.wires (allocation N p r b)

def readIn (z : S.Live) (i : (RectangleSchedule.Geometry.physicalTile z.val).Source) :
    Bits (fullSize b (compactWidth N p r b)) :=
  Fin.append (Port.Phase.codeIn (S.corners z) (S.cap_forced z) (S.board z small p r) i) (S.tag z)

def readOut (z : S.Live) (i : (RectangleSchedule.Geometry.physicalTile z.val).Target) :
    Bits (fullSize b (compactWidth N p r b)) :=
  Fin.append (Port.Phase.codeOut (S.corners z) (S.cap_forced z) (S.board z small p r) i) (S.tag z)

def fromLabels (A B : Circuit (fullSize b (compactWidth N p r b)))
    (h : ∀ i j, eval A (ket (S.labelIn _ i j)) = ket (S.readIn small p r i j))
    (g : ∀ i j, eval B (ket (S.labelOut _ i j)) = ket (S.readOut small p r i j)) :
    Adapters (S.compact small p r K) where
  enter := A
  leave := B
  input x := by
    rw [recorded,S.sum_in,map_sum,Engine.packed]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [S.compact_input,map_sum,map_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_smul,map_smul,Control.basis]
    exact congrArg (_ • ·) (h i j)
  output y := by
    rw [recorded,S.sum_out,map_sum,Engine.finished]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [S.compact_output,map_sum,map_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [map_smul,map_smul,Control.basis]
    exact congrArg (_ • ·) (g i j)

end Fourier.Staircase.Sweep.Site
