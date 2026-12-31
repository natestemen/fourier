import Fourier.StaircaseExchangeRibbonColumns
import Fourier.StaircaseExchangeRibbonPhase

/-!
# From Boolean evaluations to the signed midpoint superposition

One loading program is used on every term. Its conditions concern
only the two bit strings and the parity at each midpoint.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Contents Exterior Exterior.Batch FiniteExterior Staircase.Cauchy DiagramWindow.Ribbon

variable {I : Type} [Fintype I] {n t : ℕ}

def sampled (raw : I → Bits n) (x : Space I) := ∑ i, x i • ket (raw i)

theorem read_sum (A : Signed (n+t)) (tag : Bits t)
    (raw : I → Bits (n+t)) (data : I → Bits n) (fee : I → ℕ)
    (test : ∀ i, A.Computes (raw i) (Fin.append (data i) tag) (fee i)) (x : Space I) :
    eval A.program (sampled raw x) =
      Control.embed tag n (∑ i, x i • ((-1:ℂ)^fee i • ket (data i))) := by
  rw [sampled,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,map_smul,map_smul,Control.basis,A.run (test i)]

variable {a : Plan} (L : Synthesis.Routine) (A : Signed (dualSize a+t)) (tag : Bits t)

def twin (a : Plan) := Fin.append (Ribbon.vacuum a) (Ribbon.vacuum a)

theorem read_idle (raw : Bits (dualSize a+t))
    (test : A.Computes raw (Fin.append (twin a) tag) 0) (z : ℂ) :
    eval A.program (z • ket raw) = Control.embed tag (dualSize a)
      (z • (signal L a).port false (Idle.standby (enough a))) := by
  change _ = Control.embed _ _ (z • Duplex.pair (Idle.standby (enough a)) (Idle.standby (enough a)))
  rw [map_smul,map_smul,A.run test,pow_zero,one_smul,Idle.basis,Duplex.basis,Control.basis]
  rfl

namespace Ribbon
variable {m k h v N : ℕ} {K : Shape m} {B : Shape (m+k+h)} (H : Ribbon a K B v N)

def sourceTest (d : Bool) (raw : Source .horizontal K B → Bits (dualSize a+t)) :=
  ∀ i, A.Computes (raw i) (Fin.append (Duplex.bind d (vacuum a)
    (payload H.geometry H.degree (inLabels H.thin H.deg i))) tag)
      (beforeCount K.val B.val (inLabels H.thin H.deg i))

def targetTest (d : Bool) (raw : Target .horizontal K B → Bits (dualSize a+t)) :=
  ∀ i, A.Computes (raw i) (Fin.append (Duplex.bind d (vacuum a)
    (payload H.geometry H.degree (outLabels H.thin H.deg i))) tag)
      (afterCount K.val B.val h (outLabels H.thin H.deg i))

theorem source_read {d : Bool} {raw : Source .horizontal K B → Bits (dualSize a+t)}
    (test : H.sourceTest A tag d raw) (x : Space (Source .horizontal K B)) :
    eval A.program (sampled raw x) =
      Control.embed tag (dualSize a) ((signal L a).port d (H.enter x)) := by
  rw [H.packed_in]
  exact read_sum A tag raw _ _ test x

theorem target_read {d : Bool} {raw : Target .horizontal K B → Bits (dualSize a+t)}
    (test : H.targetTest A tag d raw) (x : Space (Target .horizontal K B)) :
    eval A.program (sampled raw x) =
      Control.embed tag (dualSize a) ((signal L a).port d (H.leave x)) := by
  rw [H.packed_out]
  exact read_sum A tag raw _ _ test x

end Ribbon
end Fourier.Staircase.Exchange.Hardware
