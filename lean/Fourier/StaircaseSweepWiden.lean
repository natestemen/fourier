import Fourier.StaircaseSweepJourney

/-!
# Sharing the crossing processor with the endpoint circuits

The additional bank is clean at each processor call. Placing the word
on its original wires therefore leaves both the error and the number
of gates unchanged. The two conversions may use the additional bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT Cauchy Exterior.Batch Exchange.OpenRun

variable {b N p t m n : ℕ} (P : Processor b N p t m) (h : m ≤ n)

theorem lift_distance (G : Circuit m) (u v : State m) :
    dist (eval (place (Source.wires h) G) (Source.embed h u)) (Source.embed h v) =
      dist (eval G u) v := by
  rw [Source.run,(Source.embed h).isometry.dist_eq]

def widened : Processor b N p t n where
  word := place (Source.wires h) P.word
  engine S := {
    program := place (Source.wires h) P.word
    input i x := Source.embed h ((P.engine S).input i x)
    output i y := Source.embed h ((P.engine S).output i y)
    norm i x := by rw [LinearIsometry.norm_map,(P.engine S).norm]
    acts i x := by
      rw [lift_distance,LinearIsometry.norm_map,← P.common S]
      exact (P.engine S).acts i x }
  common _ := rfl
  blank := Source.embed h P.blank
  unit := by rw [LinearIsometry.norm_map,P.unit]
  idle := (lift_distance h P.word P.blank P.blank).trans_le P.idle

theorem same_length : (widened P h).word.length = P.word.length := place_length _ _

variable {P} (B : Alphabet P)

def widen : Alphabet (widened P h) where
  empty := Source.pad h B.empty
  blank := by
    change Source.embed h P.blank = _
    rw [B.blank]
    exact Source.embed_basis h _
  first S z i := Source.pad h (B.first S z i)
  last S z i := Source.pad h (B.last S z i)
  start S z x := by
    change Source.embed h ((P.engine S).input z x) = _
    rw [B.start,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,ket,Source.embed_basis]
  finish S z y := by
    change Source.embed h ((P.engine S).output z y) = _
    rw [B.finish,map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,ket,Source.embed_basis]

end Fourier.Staircase.Sweep.Mobile
