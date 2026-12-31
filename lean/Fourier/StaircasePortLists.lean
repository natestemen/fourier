import Fourier.StaircasePortCrossCost
import Fourier.StaircaseCauchyRunJob

/-!
# A crossing on independent lists of row breaks

The input contains a mask, an orientation bit and two independently
encoded shapes. Internally the same fixed word builds the common
refinement, the signed coordinates and the charge tables. The outer
conjugation is removed by a distance equality on the full state space.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Lists
open CliffordT Cauchy Cauchy.Cuts Exterior.Batch

variable (a : FiniteExterior.Plan) (o : ℕ) (hd : 0 < a.d) (K : Synthesis.Routine)

abbrev saved := (Join.job (geometryJob a o) (pairJob a o hd)
  (Phase.spare a) (Plateau.pin a)).size

abbrev extra := Compact.bits a + Phase.aux a + Phase.spare a

abbrev bank := Compact.work a + extra a + saved a o hd

def pad := Compact.Place.room (Compact.work a) (extra a) (saved a o hd)

abbrev wires := bank a o hd + Cuts.extra a + (Runs.job a).size + Runs.bits a

def word : Circuit (wires a o hd) :=
  Compact.Place.wrap (bank a o hd) (Runs.job a) (Cross.word a o hd K)

def put (x : Bits (Runs.bits a)) : State (Compact.work a) →ₗᵢ[ℂ] State (wires a o hd) :=
  (Compact.Place.free (bank a o hd) (Cuts.extra a) (Runs.job a).size x).comp
    (Source.embed (pad a o hd))

def label (x : Bits (Runs.bits a)) (z : Bits (Compact.work a)) : Bits (wires a o hd) :=
  Fin.append (Source.pad (Compact.Place.room (bank a o hd) (Cuts.extra a) (Runs.job a).size)
    (Source.pad (pad a o hd) z)) x

theorem column (x : Bits (Runs.bits a)) (z : Bits (Compact.work a)) :
    put a o hd x (ket z) = ket (label a o hd x z) := by
  rw [put,LinearIsometry.coe_comp,Function.comp_apply,ket,Source.embed_basis]
  exact Compact.Place.free_basis _ _ _ _

set_option maxHeartbeats 1400000 in
theorem distance (x : Bits (Runs.bits a)) (v : Bool) (T : Cuts.Table a)
    (read : (Runs.job a).program.answer (Runs.job a).output x = profile a v T)
    (z y : State (Compact.work a)) :
    dist (eval (word a o hd K) (put a o hd x z)) (put a o hd x y) =
      dist (eval (Cross.word a o hd K) (Plateau.load (geometryJob a o) o hd v T z))
        (Plateau.load (geometryJob a o) o hd v T y) := by
  have e := Compact.Place.distance (bank a o hd) (Runs.job a) x (Cross.word a o hd K)
    (Source.embed (pad a o hd) z) (Source.embed (pad a o hd) y)
  rw [read] at e
  unfold word put wires Cross.wires Plateau.wires Join.width
  unfold Plateau.load Join.bulk
  unfold Compact.Place.free pad bank saved extra at e ⊢
  simp only [LinearIsometry.coe_comp,Function.comp_apply] at e ⊢
  exact e

end Fourier.Staircase.Port.Lists
