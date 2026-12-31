import Fourier.StaircasePortTables
import Fourier.StaircasePortStandby
import Fourier.StaircaseExchangeAlphabet

/-!
# An open array driven by the same interval-controlled gate list

The idle case uses the zero-degree vacuum at the very same origin.
Both idle and active ticks use the same width and precision. The
array never needs precomputed charge bits, degree or coordinates.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Array
open CliffordT DiagramWindow Exterior.Batch Cauchy Exchange.OpenRun Sweep

variable {b N p r : ℕ} (small : b ≤ 2*N) (K : Synthesis.Routine)

structure Data (N p r b : ℕ) where
  live : ∀ S : Site b, S.Tables N p r
  dead : Cuts.Table (allocation N p r b)
  empty : Cuts.Covers ⊥ ⊥ dead

theorem choices (N p r b : ℕ) : Nonempty (Data N p r b) := by
  have h : (⊥ : YoungDiagram).card ≤ b := Nat.zero_le _
  obtain ⟨T,cov⟩ := Cuts.short_grid h h
  exact ⟨⟨fun S => (S.exists_tables N p r).some,T,cov⟩⟩

variable (D : Data N p r b)

def zero (p r : ℕ) : (window Vacuum.good).Placement (allocation N p r b) :=
  placement Vacuum.good (Nat.zero_le b) (Nat.zero_le b) small p r

def blank := Vacuum.blank (2*b) (depth N p r b) (zero small p r) D.dead

set_option maxHeartbeats 1200000 in
def processor : Processor b N p r (crossingWidth N p r b) where
  word := Cross.word _ (2*b) (depth N p r b) K
  engine S := S.intervals small K (D.live S)
  common _ := rfl
  blank := ket (blank small D)
  unit := (EuclideanSpace.basisFun _ ℂ).norm_eq_one _
  idle := by
    unfold crossingWidth blank
    exact Vacuum.idle (2*b) (depth N p r b) (zero small p r) D.dead K rfl
      (Cuts.fits_grid (R := ⊥) (S := ⊥) p r (Nat.zero_le b) (Nat.zero_le b) small) D.empty

def labels : Alphabet (processor small K D) where
  empty := blank small D
  blank := rfl
  first S z i := Cross.codeIn (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) ((D.live S).rows z) i
  last S z i := Cross.codeOut (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) ((D.live S).rows z) i
  start S z x := Cross.input (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) ((D.live S).rows z) (S.start x z.val)
  finish S z x := Cross.output (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) ((D.live S).rows z) (S.finish x z.val)

end Fourier.Staircase.Port.Array
