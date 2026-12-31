import Fourier.StaircasePortListIdle

/-!
# Shared processor on two independent shape lists

The wire count and the word cover the orientation bit, both shape
lists and the full saved computation. The interface is shared by the
moving sweep and the padded open rectangles of the exchange.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT Exterior.Batch Cauchy Sweep Exchange.OpenRun

variable {b N p r : ℕ} (small : b ≤ 2*N) (K : Synthesis.Routine) (F : Format N p r b)

def processor : Processor b N p r (Lists.count N p r b) where
  word := Lists.word _ (2*b) (depth N p r b) K
  engine := engine small K F
  common _ := rfl
  blank := ket (blank small F)
  unit := (EuclideanSpace.basisFun _ ℂ).norm_eq_one _
  idle := by
    unfold Lists.count
    exact idle small K F

def labels : Alphabet (processor small K F) where
  empty := blank small F
  blank := rfl
  first S z i := source (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) (F.rows (S.endpoint z 0)) (F.rows (S.endpoint z 2)) i
  last S z i := target (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) (F.rows (S.endpoint z 0)) (F.rows (S.endpoint z 2)) i
  start S z x := input (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) (F.rows (S.endpoint z 0)) (F.rows (S.endpoint z 2)) (S.start x z.val)
  finish S z x := output (2*b) (depth N p r b) (S.corners z) (S.cap_forced z)
    (S.board z small p r) (F.rows (S.endpoint z 0)) (F.rows (S.endpoint z 2)) (S.finish x z.val)

theorem gates : (processor small K F).word.length ≤
    10^40*(K.factor+1)*(allocation N p r b).K*(allocation N p r b).D^7 :=
  Lists.length _ (2*b) (depth N p r b) K

end Fourier.Staircase.Port.Lists
