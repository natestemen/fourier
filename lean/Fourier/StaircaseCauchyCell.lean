import Fourier.StaircaseCauchyCompactPrice
import Fourier.StaircaseSweepBasis

/-!
# The compressed signed cell on its compact input

The physical input and output columns respectively contain the
input and output occupancy words, followed by clean work and the
same compact geometry. All phases remain the explicit signed
monomial phases of the sweep.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open DiagramWindow
open Sweep.Marks (phaseIn phaseOut core)

variable {R T : YoungDiagram} (c : Compatible R T) {a : Plan} {h : ℕ}
    (v : Option (window c).Physical) (le : Fintype.card (window c).Forced ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)

def physicalIn (x : Exterior.Space ((window c).In h)) : State (qubits a) :=
  port a (signed c w) (Sweep.Marks.load c v le w (Deck.capacity a) hk x)

def physicalOut (x : Exterior.Space ((window c).Out h)) : State (qubits a) :=
  port a (signed c w) (Sweep.Marks.unload c v le w (Deck.capacity a) hk x)

theorem physicalIn_norm (x : Exterior.Space ((window c).In h)) :
    ‖physicalIn c v le w hk x‖ = ‖x‖ := by
  rw [physicalIn,LinearIsometry.norm_map,Sweep.Marks.load_norm]

theorem physicalOut_norm (x : Exterior.Space ((window c).Out h)) :
    ‖physicalOut c v le w hk x‖ = ‖x‖ := by
  rw [physicalOut,LinearIsometry.norm_map,Sweep.Marks.unload_norm]

theorem signed_ready : (task a).program.answer (task a).output (signed c w) = Deck.record c w := by
  letI : LinearOrder (Option (window c).Y) := (inferInstance : LinearOrder (WithTop (window c).Y))
  have t : Terminal (window c).Y :=
    terminal (fun _ _ h => WithTop.coe_lt_coe.mpr h) (fun _ => WithTop.coe_lt_top _)
  exact ready (Deck.geometry c w) t

theorem signed_distance (K : Synthesis.Routine) (x y : State (Deck.working a)) :
    dist (eval (word a K) (port a (signed c w) x)) (port a (signed c w) y) =
      dist (eval (Deck.word a K) (Control.embed (Deck.record c w) (Deck.working a) x))
        (Control.embed (Deck.record c w) (Deck.working a) y) := by
  have e := Place.distance (Deck.working a) (task a) (signed c w) (Deck.word a K) x y
  rw [signed_ready c w] at e
  unfold word port qubits work Deck.qubits
  exact e

theorem concrete (K : Synthesis.Routine) (x : Exterior.Space ((window c).In h)) :
    dist (eval (word a K) (physicalIn c v le w hk x))
      (physicalOut c v le w hk ((core c h v).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  rw [physicalIn,physicalOut,signed_distance]
  have e := Sweep.Marks.concrete c v le w hk K x
  unfold Sweep.Marks.physicalIn Sweep.Marks.physicalOut at e
  exact e

def bitsIn (i : (window c).In h) : Bits (qubits a) :=
  Fin.append (Source.pad (room a) (Sweep.Marks.raw (Deck.capacity a) (input_cap c w) hk
    ((window c).freeIn (windowNodes c) (windowWeights c) le i))) (signed c w)

def bitsOut (i : (window c).Out h) : Bits (qubits a) :=
  Fin.append (Source.pad (room a) (Sweep.Marks.raw (Deck.capacity a) w.size hk
    ((window c).freeOut (windowNodes c) le i))) (signed c w)

open Sweep.Marks (sign_basis rank_basis sector_smul)

theorem column_in (i : (window c).In h) :
    physicalIn c v le w hk (EuclideanSpace.basisFun _ ℂ i) =
      phaseIn c v le i • ket (bitsIn c le w hk i) := by
  rw [physicalIn,Sweep.Marks.load,DiagramWindow.entry,sign_basis,map_smul,sourceRank,rank_basis,
    sector_smul,sector_smul,Sweep.Marks.sector_basis,map_smul,map_smul,smul_smul,← ket,port_basis]
  rfl

theorem column_out (i : (window c).Out h) :
    physicalOut c v le w hk (EuclideanSpace.basisFun _ ℂ i) =
      phaseOut c v le i • ket (bitsOut c le w hk i) := by
  rw [physicalOut,Sweep.Marks.unload,DiagramWindow.exit,sign_basis,map_smul,targetRank,rank_basis,
    sector_smul,sector_smul,Sweep.Marks.sector_basis,map_smul,map_smul,smul_smul,← ket,port_basis]
  rfl

theorem expand_in (x : Exterior.Space ((window c).In h)) :
    physicalIn c v le w hk x =
      ∑ i, x i • phaseIn c v le i • ket (bitsIn c le w hk i) := by
  have e : physicalIn c v le w hk x =
      ∑ i, x i • physicalIn c v le w hk (EuclideanSpace.basisFun _ ℂ i) := by
    conv => lhs; rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
    simp only [physicalIn,Sweep.Marks.load,DiagramWindow.entry,Antisym.sector,map_sum,map_smul]
    rfl
  simp only [e,column_in]

theorem expand_out (x : Exterior.Space ((window c).Out h)) :
    physicalOut c v le w hk x =
      ∑ i, x i • phaseOut c v le i • ket (bitsOut c le w hk i) := by
  have e : physicalOut c v le w hk x =
      ∑ i, x i • physicalOut c v le w hk (EuclideanSpace.basisFun _ ℂ i) := by
    conv => lhs; rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
    simp only [physicalOut,Sweep.Marks.unload,DiagramWindow.exit,Antisym.sector,map_sum,map_smul]
    rfl
  simp only [e,column_out]

end Compact
end Fourier.Staircase.Cauchy
